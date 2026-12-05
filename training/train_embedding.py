"""基于难负例对比学习（InfoNCE + Hard Negatives）微调领域向量模型 bge-small-zh-v1.5。

设计原则：
1. 严格零泄漏：从 knowledge/ 文档标题、条款与实体自监督构造查询，并显式过滤 evaluation/eval_dataset.py 中所有评测问句。
2. 真实难负例挖掘：先用基座 bge-small-zh-v1.5 编码全部文档，为每条查询挖掘 Top-K 语义最相近的错位同构文档
   （例如 2025 vs 2026 版本冲突、runbook_svc_004 vs runbook_svc_019 同构卡片）作为 Hard Negatives。
3. 标准 CLS Pooling + L2 Normalize + InfoNCE（in-batch + hard negatives，tau=0.05），导出完整兼容
   SentenceTransformer / HuggingFaceEmbeddings 的模型目录，可直接通过 AGENT_EMBEDDING_MODEL 接入 rag.py。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import shutil
from typing import Any


def build_corpus_and_pairs(
    knowledge_dir: Path,
    *,
    forbidden_queries: set[str] | None = None,
    seed: int = 20261205,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """从 knowledge/ 文档自监督生成 (query, pos_idx) 训练对，严格排除评测集问句。"""
    forbidden = {q.strip() for q in (forbidden_queries or set()) if q.strip()}
    files = sorted(p for p in knowledge_dir.rglob("*.txt") if p.is_file())
    docs: list[dict[str, str]] = []
    for p in files:
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            docs.append({"source": p.name, "text": text})

    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    def _add(q: str, doc_idx: int) -> None:
        q = re.sub(r"\s+", " ", q).strip()
        if not q or len(q) < 6 or q in forbidden or q in seen_q:
            return
        seen_q.add(q)
        pairs.append({"query": q, "pos_idx": doc_idx, "source": docs[doc_idx]["source"]})

    for idx, d in enumerate(docs):
        src = d["source"]
        text = d["text"]
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        title = lines[0] if lines else src
        body = " ".join(lines[1:]) if len(lines) > 1 else text

        # 1. 标题与文件名主题查询
        _add(f"请查询《{title}》的核心运维要求与处理规则。", idx)
        _add(f"文档 {title} 里有哪些关键阈值或操作约束？", idx)

        # 2. 服务编号 / 组件标识精确匹配查询（解决同构 runbook_svc_* 混淆）
        svc_num = re.search(r"服务编号\s*(\d+)", text)
        svc_code = re.search(r"(SVC-\d+|PAY-\d+|TRD-\d+)", text)
        if svc_num:
            num = svc_num.group(1)
            _add(f"服务编号{num}的运行参数、QPS限制和回滚恢复要求是什么？", idx)
            _add(f"查一下编号{num}对应的服务卡片和变更前核对项。", idx)
        if svc_code:
            code = svc_code.group(1)
            _add(f"{code} 的等级、并发配置及变更前检查步骤是什么？", idx)

        # 3. 年份/版本敏感查询（解决 2025 vs 2026 同名规范冲突）
        year_m = re.search(r"(202[456])", src + " " + title)
        if year_m:
            yr = year_m.group(1)
            _add(f"{yr}年关于{title}的最新生效条款是什么？", idx)

        # 4. 从正文中抽取 2~3 个自然子句构造语义改写查询
        clauses = [c.strip() for c in re.split(r"[。；\n]", body) if len(c.strip()) >= 14]
        rng.shuffle(clauses)
        for c in clauses[:3]:
            # 去掉序号前缀，保留关键片段构造查询
            clean_c = re.sub(r"^\d+[\.、\s]+", "", c)[:42]
            _add(f"运维场景涉及「{clean_c}」时应遵循哪条规范？", idx)

    rng.shuffle(pairs)
    return docs, pairs


def cls_pool_normalize(last_hidden_state, attention_mask=None):
    """BGE-zh 标准 CLS 池化 + L2 归一化。"""
    import torch.nn.functional as F

    cls_emb = last_hidden_state[:, 0]
    return F.normalize(cls_emb, p=2, dim=-1)


def info_nce_with_hard_negatives(q_emb, pos_emb, hard_neg_emb, *, temperature: float = 0.05):
    """结合批内负例（B-1）与挖掘难负例（B*K）的 InfoNCE 对比损失。

    q_emb: (B, D), pos_emb: (B, D), hard_neg_emb: (B, K, D)
    """
    import torch
    import torch.nn.functional as F

    # 1. 批内相似度矩阵 (B, B)，对角线为正例
    in_batch_logits = torch.matmul(q_emb, pos_emb.T) / temperature
    # 2. 每条查询对应自身 K 个难负例的相似度 (B, K)
    hard_logits = torch.bmm(hard_neg_emb, q_emb.unsqueeze(-1)).squeeze(-1) / temperature
    logits = torch.cat([in_batch_logits, hard_logits], dim=1)
    labels = torch.arange(q_emb.size(0), device=q_emb.device)
    return F.cross_entropy(logits, labels)


def train_bge(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    from evaluation.eval_dataset import DATASET

    forbidden = {item["question"] for item in DATASET}
    for item in DATASET:
        for h in item.get("history") or []:
            forbidden.add(h)

    docs, pairs = build_corpus_and_pairs(Path(args.knowledge_dir), forbidden_queries=forbidden, seed=args.seed)
    print(f"已构造语料 {len(docs)} 篇、零泄漏训练查询 {len(pairs)} 条", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.base_model, trust_remote_code=True).to(device)

    @torch.no_grad()
    def _encode_texts(texts: list[str], batch_size: int = 64) -> torch.Tensor:
        model.eval()
        outs = []
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            outs.append(cls_pool_normalize(out.last_hidden_state).cpu())
        return torch.cat(outs, dim=0)

    # 1. 用基座 BGE 离线挖掘每条查询的 Top-K 难负例
    print("正在使用基座 BGE 挖掘 Top-K 难负例...", flush=True)
    doc_embs = _encode_texts([d["text"] for d in docs])
    q_embs = _encode_texts([p["query"] for p in pairs])
    sim_mat = torch.matmul(q_embs, doc_embs.T)
    for i, p in enumerate(pairs):
        sim_mat[i, p["pos_idx"]] = -1e9
        topk = torch.topk(sim_mat[i], k=min(args.hard_negs, len(docs) - 1)).indices.tolist()
        p["hard_neg_idxs"] = topk

    # 2. InfoNCE + Hard Negatives 微调（24M 小模型，FP32/AMP 几十秒跑完）
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, (len(pairs) + args.batch_size - 1) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    rng = random.Random(args.seed)
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(pairs)
        rng.shuffle(order)
        ep_loss = 0.0
        ep_batches = 0
        for i in range(0, len(order), args.batch_size):
            batch = order[i : i + args.batch_size]
            if len(batch) < 2:
                continue
            q_texts = [b["query"] for b in batch]
            pos_texts = [docs[b["pos_idx"]]["text"] for b in batch]
            k = len(batch[0]["hard_neg_idxs"])
            neg_texts = [docs[nid]["text"] for b in batch for nid in b["hard_neg_idxs"]]

            q_enc = tokenizer(q_texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            p_enc = tokenizer(pos_texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(device)
            n_enc = tokenizer(neg_texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                q_vec = cls_pool_normalize(model(**q_enc).last_hidden_state)
                p_vec = cls_pool_normalize(model(**p_enc).last_hidden_state)
                n_vec = cls_pool_normalize(model(**n_enc).last_hidden_state).view(len(batch), k, -1)
                loss = info_nce_with_hard_negatives(q_vec, p_vec, n_vec, temperature=args.temperature)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            ep_loss += float(loss.detach().item())
            ep_batches += 1
            step += 1
        print(
            json.dumps({"epoch": ep, "loss": round(ep_loss / max(1, ep_batches), 4), "lr": scheduler.get_last_lr()[0]}),
            flush=True,
        )

    # 3. 导出为 SentenceTransformer / HuggingFaceEmbeddings 完全兼容的目录
    out_dir = Path(args.output_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(args.base_model, out_dir)
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    print(f"已导出微调领域向量模型至：{out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="/data1/models/bge-small-zh-v1.5")
    ap.add_argument("--knowledge-dir", default="knowledge")
    ap.add_argument("--output-dir", default="/data1/models/bge-small-zh-changeops")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--hard-negs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--seed", type=int, default=20261205)
    train_bge(ap.parse_args())


if __name__ == "__main__":
    main()
