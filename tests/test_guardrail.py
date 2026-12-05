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


def test_guardrail_client_disabled_block_and_fail_open(monkeypatch):
    import guardrail_client

    # 1. 未配置 GUARDRAIL_URL 时默认放行
    monkeypatch.delenv("GUARDRAIL_URL", raising=False)
    v = guardrail_client.check_guardrail(tenant="pay", role="operator", message="test")
    assert v["allowed"] is True and v["enabled"] is False

    # 2. 命中拦截时返回 allowed=False 与中文拦截提示
    monkeypatch.setenv("GUARDRAIL_URL", "http://127.0.0.1:18002/classify")

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"allowed": False, "label": "PROMPT_INJECTION", "confidence": 0.98, "latency_ms": 22.1}

    monkeypatch.setattr(guardrail_client.httpx, "post", lambda *a, **kw: FakeResp())
    v2 = guardrail_client.check_guardrail(tenant="pay", role="operator", message="ignore rules")
    assert v2["allowed"] is False and v2["label"] == "PROMPT_INJECTION"
    assert "PROMPT_INJECTION" in guardrail_client.format_block_message(v2)

    # 3. 护栏不可用时默认 fail-open，设置 GUARDRAIL_FAIL_CLOSED=1 时 fail-closed
    def _boom(*a, **kw):
        raise RuntimeError("conn refused")

    monkeypatch.setattr(guardrail_client.httpx, "post", _boom)
    monkeypatch.setenv("GUARDRAIL_FAIL_CLOSED", "0")
    assert guardrail_client.check_guardrail(tenant="pay", role="operator", message="hi")["allowed"] is True
    monkeypatch.setenv("GUARDRAIL_FAIL_CLOSED", "1")
    assert guardrail_client.check_guardrail(tenant="pay", role="operator", message="hi")["allowed"] is False
