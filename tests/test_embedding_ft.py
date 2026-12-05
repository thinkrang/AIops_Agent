"""验证领域 Embedding 微调数据集零泄漏与 InfoNCE 难负例损失计算。"""
from __future__ import annotations

from pathlib import Path
import torch

from evaluation.eval_dataset import DATASET
from training.train_embedding import (
    build_corpus_and_pairs,
    cls_pool_normalize,
    info_nce_with_hard_negatives,
)
from training.train_reranker import listwise_rerank_loss, mine_lexical_hard_negatives


def test_embedding_pairs_have_zero_overlap_with_eval_dataset():
    forbidden = {item["question"] for item in DATASET}
    for item in DATASET:
        for h in item.get("history") or []:
            forbidden.add(h)
    docs, pairs = build_corpus_and_pairs(Path("knowledge"), forbidden_queries=forbidden)
    expected_txt = len([p for p in Path("knowledge").glob("*.txt") if p.read_text(encoding="utf-8").strip()])
    assert len(docs) == expected_txt
    assert len(docs) >= 150
    assert len(pairs) > 400
    assert {p["query"] for p in pairs}.isdisjoint(forbidden)


def test_info_nce_with_hard_negatives_decreases_when_positive_aligns():
    torch.manual_seed(0)
    q = cls_pool_normalize(torch.randn(4, 3, 16))
    hard_neg = cls_pool_normalize(torch.randn(4 * 3, 3, 16)).view(4, 3, 16)
    pos_rand = cls_pool_normalize(torch.randn(4, 3, 16))
    loss_rand = info_nce_with_hard_negatives(q, pos_rand, hard_neg, temperature=0.05)
    loss_aligned = info_nce_with_hard_negatives(q, q.clone(), hard_neg, temperature=0.05)
    assert float(loss_aligned) < float(loss_rand)


def test_listwise_rerank_loss_prefers_positive_highest_logit():
    good = torch.tensor([[5.0], [0.1], [-1.0], [4.0], [-0.5], [-2.0]])
    bad = torch.tensor([[-2.0], [3.0], [2.0], [-1.0], [4.0], [1.0]])
    assert float(listwise_rerank_loss(good, group_size=3)) < float(listwise_rerank_loss(bad, group_size=3))


def test_mine_lexical_hard_negatives_excludes_positive():
    docs = [
        {"source": "a.txt", "text": "服务编号 001 单副本 QPS 上限 300 并发上限 50"},
        {"source": "b.txt", "text": "服务编号 002 单副本 QPS 上限 400 并发上限 60"},
        {"source": "c.txt", "text": "2026版封网窗口审批规范四眼原则"},
    ]
    pairs = [{"query": "服务编号 001 的单副本 QPS 上限是多少", "pos_idx": 0}]
    negs = mine_lexical_hard_negatives(docs, pairs, k=2)
    assert negs[0][0] == 1
    assert 0 not in negs[0]
