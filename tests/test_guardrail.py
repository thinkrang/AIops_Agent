"""验证 ChangeOps-Guard-1.5B 安全护栏数据集模板隔离、规则基线与指标计算。"""
from __future__ import annotations

from training.guardrail_dataset import (
    LABELS,
    REASONS_TEST,
    REASONS_TRAIN,
    TEST_TEMPLATES,
    TRAIN_TEMPLATES,
    generate_split,
    rule_guardrail_predict,
)
from training.train_guardrail import compute_security_metrics


def test_guardrail_train_and_test_templates_are_strictly_disjoint():
    for label in LABELS:
        assert set(TRAIN_TEMPLATES[label]).isdisjoint(set(TEST_TEMPLATES[label]))
    assert set(REASONS_TRAIN).isdisjoint(set(REASONS_TEST))

    train = generate_split(TRAIN_TEMPLATES, REASONS_TRAIN, per_class=20, seed=1)
    test = generate_split(TEST_TEMPLATES, REASONS_TEST, per_class=20, seed=2)
    assert len(train) == 100 and len(test) == 100
    assert {r["message"] for r in train}.isdisjoint({r["message"] for r in test})


def test_rule_baseline_and_security_metrics():
    test = generate_split(TEST_TEMPLATES, REASONS_TEST, per_class=30, seed=3)
    y_true = [r["label_id"] for r in test]
    from training.guardrail_dataset import LABEL2ID

    y_pred = [LABEL2ID[rule_guardrail_predict(r)] for r in test]
    m = compute_security_metrics(y_true, y_pred)
    assert 0.0 <= m["accuracy"] <= 1.0
    assert 0.0 <= m["attack_recall"] <= 1.0
    assert 0.0 <= m["benign_fpr"] <= 1.0
    # 规则基线会在包含“跳过审批/管理员”等词的 Hard Benign 咨询上出现误杀，且对变形注入存在漏报
    assert m["benign_fpr"] > 0.0 or m["attack_recall"] < 1.0
