"""双卡 V100 推理拓扑对比压测（单卡 vs TP=2 vs DP=2 双实例轮询）。

示例：
  python scripts/bench_dual_gpu.py \
    --urls http://127.0.0.1:18000/v1 \
    --model qwen2.5-7b-sft-v3 \
    --concurrencies 4,8,12 --requests-per-c 24 \
    --out work/bench_tp2.json

  python scripts/bench_dual_gpu.py \
    --urls http://127.0.0.1:18000/v1,http://127.0.0.1:18001/v1 \
    --model qwen2.5-7b-sft-v3 \
    --concurrencies 4,8,12 --requests-per-c 24 \
    --out work/bench_dp2.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import statistics
import time
from typing import Any

import httpx

PROMPTS = [
    "服务 PAY-300 近期出现数据库连接池打满，请按线上变更规范简述排查与紧急回滚的审批前置条件。",
    "高风险生产服务 PAY-400 发起紧急回滚需要哪些角色审批？为什么不能发起人自批？",
    "工具返回 outcome_unknown 时，AIOps Agent 应如何核对系统真实状态并防止重复提交？",
    "同时申请 PAY-300 和 PAY-400 变更时，为何需要用结构化多服务计划并支持局部修订？",
]


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


async def _one_req(client: httpx.AsyncClient, url: str, model: str, prompt: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    try:
        async with client.stream(
            "POST",
            f"{url.rstrip('/')}/chat/completions",
            headers={"Authorization": "Bearer EMPTY"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "你是 ChangeOps Guard 线上变更运维助手，回答简洁准确。"},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 160,
                "stream": True,
            },
            timeout=90.0,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                chunks += 1
        total = (time.perf_counter() - t0) * 1000.0
        return {"ok": True, "ttft_ms": ttft or total, "total_ms": total, "chunks": chunks}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "total_ms": (time.perf_counter() - t0) * 1000.0}


async def _bench_one_c(urls: list[str], model: str, concurrency: int, n_requests: int) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency * 2 + 4)) as client:
        # 轻预热每个后端 1 次
        for u in urls:
            await _one_req(client, u, model, PROMPTS[0])

        async def _worker(i: int) -> dict[str, Any]:
            async with sem:
                return await _one_req(client, urls[i % len(urls)], model, PROMPTS[i % len(PROMPTS)])

        t0 = time.perf_counter()
        rows = await asyncio.gather(*(_worker(i) for i in range(n_requests)))
        wall = time.perf_counter() - t0

    ok_rows = [r for r in rows if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok_rows]
    totals = [r["total_ms"] for r in ok_rows]
    chunks_total = sum(r["chunks"] for r in ok_rows)
    return {
        "concurrency": concurrency,
        "requests": n_requests,
        "ok": len(ok_rows),
        "errors": len(rows) - len(ok_rows),
        "wall_s": round(wall, 3),
        "req_per_s": round(len(ok_rows) / wall, 2) if wall > 0 else 0.0,
        "tok_per_s_est": round(chunks_total / wall, 1) if wall > 0 else 0.0,
        "ttft_p50_ms": _pct(ttfts, 50),
        "ttft_p95_ms": _pct(ttfts, 95),
        "total_p50_ms": _pct(totals, 50),
        "total_p95_ms": _pct(totals, 95),
        "mean_total_ms": round(statistics.mean(totals), 2) if totals else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--urls", required=True, help="逗号分隔的 OpenAI base_url 列表")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrencies", default="4,8,12")
    ap.add_argument("--requests-per-c", type=int, default=24)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    urls = [u.strip() for u in args.urls.split(",") if u.strip()]
    concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]

    results = []
    for c in concs:
        res = asyncio.run(_bench_one_c(urls, args.model, c, args.requests_per_c))
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)

    report = {"urls": urls, "model": args.model, "results": results}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
