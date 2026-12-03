"""人工审批的 HTTP 端到端测试（需要真实大模型）。

需要验证真实链路时显式跑：
    pytest -m llm
"""

import json
import uuid

import pytest

import tickets

pytestmark = pytest.mark.llm

CHANGE_REQUEST = "我要申请服务回滚，服务编号 {service}，核心接口报错上升，请帮我提交变更申请。"


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for frame in text.split("\n\n"):
        if not frame.strip():
            continue
        name = "message"
        data_lines = []
        for line in frame.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            try:
                events.append((name, json.loads("\n".join(data_lines))))
            except json.JSONDecodeError:
                pass
    return events


def answer_of(events: list[tuple[str, dict]]) -> str:
    return "".join(d.get("text", "") for k, d in events if k == "token")


def test_interrupt_then_approve(client):
    """提出变更 → 中断 → 批准 → 工单 executed。"""
    tid = "llm_" + uuid.uuid4().hex[:10]
    service_id = "PAY-100"

    try:
        r = client.post("/chat/stream", json={
            "thread_id": tid,
            "message": CHANGE_REQUEST.format(service=service_id),
        })
        events = parse_sse(r.text)
        kinds = [k for k, _ in events]

        assert "interrupt" in kinds, f"没有触发审批中断，事件序列：{kinds}"
        assert "done" not in kinds

        interrupt = next(d for k, d in events if k == "interrupt")
        assert interrupt["actions"][0]["name"] == "create_change_request"
        approval_id = interrupt["actions"][0]["approval_id"]

        assert tickets.find_executed(
            service_id, tenant_id="pay", requester_id="pay-lead"
        ) is None

        pending = tickets.find_pending(
            tid, tenant_id="pay", requester_id="pay-lead"
        )
        assert pending is not None
        assert pending["status"] == tickets.PENDING

        r2 = client.post("/chat/resume", json={
            "thread_id": tid,
            "approval_id": approval_id,
            "decision": "approve",
        })
        events2 = parse_sse(r2.text)
        assert answer_of(events2), "批准后应该有回答"

        executed = tickets.find_executed(
            service_id, tenant_id="pay", requester_id="pay-lead"
        )
        assert executed is not None
        assert executed["status"] == tickets.EXECUTED
        assert executed["execution_ref"]
        assert executed["decision"] == "approve"

        r3 = client.post("/chat/resume", json={
            "thread_id": tid,
            "approval_id": approval_id,
            "decision": "approve",
        })
        assert r3.status_code == 409

        assert len([
            t
            for t in tickets.list_tickets(
                200, tenant_id="pay", requester_id="pay-lead"
            )
            if t["service_id"] == service_id
        ]) == 1

    finally:
        client.delete(f"/sessions/{tid}")


def test_interrupt_then_reject(client):
    """拒绝路径：工单 rejected，工具不执行。"""
    tid = "llm_" + uuid.uuid4().hex[:10]
    service_id = "PAY-200"

    try:
        r = client.post("/chat/stream", json={
            "thread_id": tid,
            "message": CHANGE_REQUEST.format(service=service_id),
        })
        events = parse_sse(r.text)
        if not any(k == "interrupt" for k, _ in events):
            pytest.skip("本次模型没有触发写操作（可能先去查 Runbook 了），跳过")
        interrupt = next(d for k, d in events if k == "interrupt")
        approval_id = interrupt["actions"][0]["approval_id"]

        r2 = client.post("/chat/resume", json={
            "thread_id": tid,
            "approval_id": approval_id,
            "decision": "reject",
            "message": "需要补充监控错误率证据",
        })
        assert r2.status_code == 200
        assert answer_of(parse_sse(r2.text)), "拒绝后模型应该给出回应"

        assert tickets.find_executed(
            service_id, tenant_id="pay", requester_id="pay-lead"
        ) is None

        rejected = [
            t for t in tickets.list_tickets(
                200, tenant_id="pay", requester_id="pay-lead"
            )
            if t["service_id"] == service_id and t["status"] == tickets.REJECTED
        ]
        assert rejected, "拒绝后应有一条 rejected 工单"
        assert rejected[0]["decision"] == "reject"

    finally:
        client.delete(f"/sessions/{tid}")
