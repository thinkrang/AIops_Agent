"""基于两阶段难负例挖掘 + Listwise Cross-Entropy 微调领域重排模型 bge-reranker-base。

设计原则：
1. 严格零泄漏：复用 train_embedding.build_corpus_and_pairs，显式排除 evaluation/eval_dataset.py 全部评测问句与历史。
2. 对齐线上游候选分布：联合微调后的领域向量模型（bge-small-zh-changeops）语义 Top-K 与词法重叠 Top-K 挖掘每条查询的
   Hard Negatives，直接覆盖 hybrid_retrieval 送给 CrossEncoder 的最易混淆同构文档（如 runbook_svc_*、2025 vs 2026）。
3. Listwise Softmax Cross-Entropy 损失（同 FlagEmbedding Reranker 范式）：每组 (1 正例 + K 难负例) 直接优化正例相对排位，
   比逐点 BCE 更贴合 Top-K 精排目标；导出标准 HuggingFace SequenceClassification 权重，可直接被 retrieval.py 的
   sentence_transformers.CrossEncoder 加载。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import time
from typing import Any

from training.train_embedding import build_corpus_and_pairs, cls_pool_normalize


def _simple_tokens(text: str) -> set[str]:
    """轻量词/字符二元组集合，用于零依赖挖掘词法高重叠难负例。"""
    text = text.lower()
    words = set(re.findall(r"[a-z0-9_-]{2,}", text))
    zh = re.findall(r"[\u4e00-\u9fff]+", text)
    for seg in zh:
        if len(seg) <= 2:
            words.add(seg)
        else:
            for i in range(len(seg) - 1):
                words.add(seg[i : i + 2])
    return words


def mine_lexical_hard_negatives(
    docs: list[dict[str, str]],
    pairs: list[dict[str, Any]],
    *,
    k: int = 2,
) -> list[list[int]]:
    """为每条查询挖掘词法二元组重合度最高的非正例文档索引。"""
    doc_toks = [_simple_tokens(d["text"]) for d in docs]
    result: list[list[int]] = []
    for p in pairs:
        q_toks = _simple_tokens(p["query"])
        pos_idx = p["pos_idx"]
        scored = []
        for idx, dtok in enumerate(doc_toks):
            if idx == pos_idx:
                continue
            inter = len(q_toks & dtok)
            if inter > 0:
                score = inter / (len(q_toks) + 1e-6)
                scored.append((score, idx))
        scored.sort(reverse=True)
        result.append([idx for _, idx in scored[:k]])
    return result


def listwise_rerank_loss(logits, group_size: int):
    """Listwise Cross-Entropy：每组第 0 个为正例，后 group_size-1 个为难负例。

    logits: (B * group_size,) 或 (B * group_size, 1)
    """
    import torch
    import torch.nn.functional as F

    flat = logits.view(-1, group_size)
    labels = torch.zeros(flat.size(0), dtype=torch.long, device=flat.device)
    return F.cross_entropy(flat, labels)


def train_reranker(args: argparse.Namespace) -> None:
    import torch
    from transformers import (
        AutoModel,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    from evaluation.eval_dataset import DATASET

    t0 = time.time()
    forbidden = {item["question"] for item in DATASET}
    for item in DATASET:
        for h in item.get("history") or []:
            forbidden.add(h)

    docs, pairs = build_corpus_and_pairs(
        Path(args.knowledge_dir),
        forbidden_queries=forbidden,
        seed=args.seed,
    )
    print(f"已构造语料 {len(docs)} 篇、零泄漏重排训练查询 {len(pairs)} 条", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. 上游双路难负例挖掘：语义向量 Top-K + 词法高重叠 Top-K
    print(f"正在使用上游向量模型 {args.retriever_model} + 词法重叠挖掘难负例...", flush=True)
    ret_tok = AutoTokenizer.from_pretrained(args.retriever_model, trust_remote_code=True)
    ret_model = AutoModel.from_pretrained(args.retriever_model, trust_remote_code=True).to(device)
    ret_model.eval()

    @torch.no_grad()
    def _encode(texts: list[str], batch_size: int = 64) -> torch.Tensor:
        outs = []
        for i in range(0, len(texts), batch_size):
            enc = ret_tok(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            out = ret_model(**enc)
            outs.append(cls_pool_normalize(out.last_hidden_state).cpu())
        return torch.cat(outs, dim=0)

    doc_embs = _encode([d["text"] for d in docs])
    q_embs = _encode([p["query"] for p in pairs])
    sim_mat = torch.matmul(q_embs, doc_embs.T)

    # 释放向量模型显存，为 CrossEncoder 腾出空间
    del ret_model, ret_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lex_negs = mine_lexical_hard_negatives(docs, pairs, k=args.hard_negs)
    rng = random.Random(args.seed)
    all_doc_idxs = list(range(len(docs)))

    for i, p in enumerate(pairs):
        sim_mat[i, p["pos_idx"]] = -1e9
        vec_topk = torch.topk(sim_mat[i], k=min(args.hard_negs, len(docs) - 1)).indices.tolist()
        # 交替融合语义难负例与词法难负例，严格去重且排除正例
        merged: list[int] = []
        for a, b in zip(vec_topk, lex_negs[i] + vec_topk):
            for cand in (a, b):
                if cand != p["pos_idx"] and cand not in merged:
                    merged.append(cand)
                if len(merged) >= args.hard_negs:
                    break
            if len(merged) >= args.hard_negs:
                break
        while len(merged) < args.hard_negs:
            cand = rng.choice(all_doc_idxs)
            if cand != p["pos_idx"] and cand not in merged:
                merged.append(cand)
        p["hard_neg_idxs"] = merged[: args.hard_negs]

    # 2. 加载 CrossEncoder 基座并执行 Listwise CE 微调（AMP FP16，V100 约 2~3 分钟）
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=1,
        trust_remote_code=True,
    ).to(device)

    group_size = 1 + args.hard_negs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, (len(pairs) + args.batch_size - 1) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.1)),
        num_training_steps=total_steps,
    )
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"开始微调 Reranker: epochs={args.epochs}, batch={args.batch_size} groups "
        f"({args.batch_size * group_size} pairs/step), hard_negs={args.hard_negs}, lr={args.lr}",
        flush=True,
    )
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(pairs)
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, len(pairs), args.batch_size):
            batch = pairs[i : i + args.batch_size]
            q_list: list[str] = []
            d_list: list[str] = []
            for p in batch:
                q_list.append(p["query"])
                d_list.append(docs[p["pos_idx"]]["text"])
                for nid in p["hard_neg_idxs"]:
                    q_list.append(p["query"])
                    d_list.append(docs[nid]["text"])

            enc = tokenizer(
                q_list,
                d_list,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
                loss = listwise_rerank_loss(logits, group_size=group_size)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            ep_loss += float(loss.item())
            n_batches += 1

        print(f"  Epoch {ep}/{args.epochs} | listwise_loss={ep_loss / max(1, n_batches):.4f}", flush=True)

    # 3. 导出标准 HuggingFace CrossEncoder 目录
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    elapsed = time.time() - t0
    meta = {
        "base_model": args.base_model,
        "retriever_model": args.retriever_model,
        "num_docs": len(docs),
        "num_pairs": len(pairs),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hard_negs": args.hard_negs,
        "lr": args.lr,
        "elapsed_sec": round(elapsed, 2),
    }
    (out_dir / "changeops_reranker_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"微调完成，耗时 {elapsed:.1f}s，模型已保存至 {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard-negative Listwise CE fine-tuning for bge-reranker-base")
    parser.add_argument("--base-model", default="/data1/models/bge-reranker-base")
    parser.add_argument("--retriever-model", default="/data1/models/bge-small-zh-changeops")
    parser.add_argument("--knowledge-dir", default="knowledge")
    parser.add_argument("--output-dir", default="/data1/models/bge-reranker-base-changeops")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hard-negs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    train_reranker(args)


if __name__ == "__main__":
    main()
