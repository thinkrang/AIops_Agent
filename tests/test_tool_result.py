"""工具失败码契约：模型靠 code 决策，不靠读一句中文猜下一步。

这些用例只依赖 services / tool_result，不导入 api -> rag，
所以能在不装 chromadb 的轻量 CI job 里跑。
"""
import json

import pytest

import services
import tool_result

SERVICE = {
    "service_id": "PAY-100",
    "service_name": "支付核心网关 (payment-gateway)",
    "env": "staging",
    "tier": "P1",
    "blast_radius": 20,
    "current_version": "v2.4.1",
    "prev_version": "v2.4.0",
    "replicas": 4,
    "status": "running",
}


def payload(raw: str) -> dict:
    return json.loads(raw)


def test_success_keeps_existing_fields_and_is_marked_ok():
    data = payload(tool_result.service_snapshot(SERVICE, {"eligible": True, "reason": "符合变更条件"}))
    assert data["ok"] is True
    assert data["service_id"] == "PAY-100"
    assert data["blast_radius"] == 20
    assert data["changeable"] is True
    assert data["reason"] == "符合变更条件"


def test_missing_service_is_terminal_not_retryable():
    data = payload(tool_result.service_lookup_failure(services.ServiceNotFound("服务不存在，或当前账号无权访问")))
    assert data["ok"] is False
    assert data["code"] == tool_result.NOT_FOUND
    assert data["retryable"] is False
    assert "核对服务 ID" in data["hint"]


def test_transient_failure_is_retryable():
    data = payload(tool_result.service_lookup_failure(TimeoutError("下游超时")))
    assert data["code"] == tool_result.TRANSIENT
    assert data["retryable"] is True
    assert "重试一次" in data["hint"]


def test_failure_payload_does_not_leak_exception_text():
    data = payload(tool_result.service_lookup_failure(RuntimeError("db at 10.0.0.7 refused")))
    assert "10.0.0.7" not in json.dumps(data, ensure_ascii=False)


def test_unknown_code_is_rejected_early():
    with pytest.raises(ValueError):
        tool_result.fail("oops", "未定义的动作")


def test_no_evidence_is_terminal_and_forbids_fabrication():
    data = payload(tool_result.no_evidence("核查结果无效"))
    assert data["ok"] is False
    assert data["code"] == tool_result.NO_EVIDENCE
    assert data["retryable"] is False
    assert "不要编造" in data["hint"]
    assert data["reason"] == "核查结果无效"


def test_retrieval_outage_is_not_reported_as_missing_knowledge():
    data = payload(tool_result.retrieval_failure())
    assert data["code"] == tool_result.TRANSIENT
    assert data["retryable"] is True
    assert data["code"] != tool_result.NO_EVIDENCE
