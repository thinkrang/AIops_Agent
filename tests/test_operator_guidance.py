from datetime import datetime, timezone

import change_flow
import operator_guidance
import services
import snapshot_verify as incidents
from auth import User
from conftest import parse_sse
from test_task_http import script, task_api


def test_changing_incident_evidence_replaces_previous_instruction():
    branch = {
        "incident_id": "INC-200",
        "help_url": "/incident-center?incident=INC-200",
        "needs_recheck": False,
        "facts": {"case_status": "resolved", "case_outcome": "eligible_to_rollback"},
    }
    trigger, = operator_guidance.project(None, None, branch)
    assert trigger["code"] == "incident_trigger_rollback"
    assert trigger["link_label"] == "查看复核结论"
    stale, = operator_guidance.project(None, None, dict(branch, needs_recheck=True, facts=None))
    assert stale["code"] == "incident_recheck"
    waiting, = operator_guidance.project(None, None, dict(branch, facts={"case_status": "pending"}))
    assert waiting["code"] == "incident_wait_review"


def test_stale_approval_cannot_offer_confirmation():
    task = dict(thread_id="sid", service_id="PAY-300", ticket_id="old-approval", status="executed")
    action = dict(
        name="create_change_request",
        scope_thread_id="sid",
        approval_id="old-approval",
        args={"service_id": "PAY-300"},
        risk={"required_role": "operator"},
    )
    step, = operator_guidance.project(task, None, None, [action])
    assert step["code"] == "change_executed" and "approval_id" not in step


def test_sse_and_refresh_use_ticket_and_incident_state(task_api):
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage

    api, client, _, model = task_api
    login = client.post("/auth/login", json={"username": "pay-dev", "password": "demo1234"})
    client.headers["Authorization"] = "Bearer " + login.json()["access_token"]
    sid = client.post("/sessions", json={}).json()["id"]
    incidents.seed_demo()
    user = User("pay-dev", "研发", "pay", frozenset({"operator"}))
    incidents.submit(user, "INC-200", "测试", cluster_code="AZ1", observed_at=datetime.now(timezone.utc))
    api.app.state.change_graph = change_flow.build(api.app.state.memory)
    api.app.state.agent = create_agent(
        model=model,
        checkpointer=api.app.state.memory,
        tools=[api.request_service_change, api.observe_incident_branch, api.withdraw_change_request],
    )
    script(
        model,
        ("request_service_change", {"service_id": "PAY-300", "reason": "延迟毛刺"}),
        ("observe_incident_branch", {"incident_id": "INC-200"}),
    )
    model.responses[-1] = AIMessage(content="请确认变更，告警快照等待复核。")
    response = client.post(
        "/chat/stream",
        json={"thread_id": sid, "message": "申请 PAY-300 回滚，延迟毛刺。查 INC-200 复核进度。"},
    )
    events = parse_sse(response.text)
    assert not any(kind == "error" for kind, _ in events), events
    assert any(kind == "token" and "等待复核" in data["text"] for kind, data in events)
    interrupt, = [data for kind, data in events if kind == "interrupt"]
    change, incident = interrupt["next_steps"]
    approval_id = interrupt["actions"][0]["approval_id"]
    assert (change["code"], change["approval_id"]) == ("change_operator_confirm", approval_id)
    assert incident["code"] == "incident_wait_review"
    assert client.get(f"/sessions/{sid}/messages").json()["next_steps"] == interrupt["next_steps"]
    assert services.get_service(user, "PAY-300")["status"] == "running"

    script(model, ("withdraw_change_request", {"approval_id": approval_id}))
    response = client.post("/chat/stream", json={"thread_id": sid, "message": "撤回 PAY-300，保留告警复核。"})
    done, = [data for kind, data in parse_sse(response.text) if kind == "done"]
    assert [step["code"] for step in done["next_steps"]] == ["change_withdrawn", "incident_wait_review"]
    assert client.get(f"/sessions/{sid}/messages").json()["pending"] == []
    assert (
        client.post(
            "/chat/resume",
            json={"thread_id": sid, "approval_id": approval_id, "decision": "approve"},
        ).status_code
        == 409
    )
