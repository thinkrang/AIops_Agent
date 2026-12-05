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
