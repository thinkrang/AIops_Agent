"""Production chat tools + actual ASGI/graph/checkpoints + two-task approvals."""
import json
import time

import pytest

import db
import orchestrator
import plan_store
import services
import tickets
from conftest import parse_sse
from evaluation.plan_eval import fixed_plan_tool
from planning import change_plan
from test_task_http import task_api, script
from test_detached_tasks import detached_api, say


@pytest.fixture
def plan_api(detached_api):
    from langchain.agents import create_agent
    api, client, sid, model = detached_api
    api.app.state.agent = create_agent(
        model=model,
        tools=[
            api.create_change_plan,
            api.get_change_plan,
            api.edit_change_plan_task,
            api.update_change_task,
            api.submit_change_request,
        ],
        checkpointer=api.app.state.memory,
    )
    token = client.post("/auth/login", json={"username": "pay-dev", "password": "demo1234"}).json()["access_token"]
    client.headers["Authorization"] = "Bearer " + token
    sid = client.post("/sessions", json={}).json()["id"]
    return api, client, sid, model


def submit(env):
    api, client, sid, model = env
    draft = change_plan("两笔变更", [
        dict(key="a", service_id="PAY-300", reason="延迟毛刺", intent="apply"),
        dict(key="b", service_id="PAY-400", reason="核心接口报错", intent="apply"),
    ])
    script(model, ("create_change_plan", {"draft": draft.model_dump()}))
    events = say(client, sid, "PAY-300 延迟毛刺，PAY-400 核心接口报错，都申请回滚")
    event = next(v for k, v in events if k == "interrupt")
    assert len(event["actions"]) == 2
    assert event["change_plan"]["status"] == "waiting_approval"
    assert all(a["task_id"] and a["scope_thread_id"] != sid for a in event["actions"])
    return {a["args"]["service_id"]: a for a in event["actions"]}


def test_chat_multi_plan_approvals_and_original_conversation_receipts(plan_api):
    api, client, sid, model = plan_api
    actions = submit(plan_api)
    assert client.post("/chat/resume", json={"thread_id": sid, "approval_id": actions["PAY-400"]["approval_id"], "decision": "approve"}).status_code == 403
    response = client.post("/chat/resume", json={"thread_id": sid, "approval_id": actions["PAY-300"]["approval_id"], "decision": "approve"})
    assert response.status_code == 200 and not any(k == "error" for k, v in parse_sse(response.text)), response.text
    snap = client.get(f"/sessions/{sid}/messages").json()
    assert len(snap["pending"]) == 1
    assert snap["pending"][0]["approval_id"] == actions["PAY-400"]["approval_id"]
    script(model, ("get_change_plan", {}))
    say(client, sid, "先查一下处理进度")
    token = client.post("/auth/login", json={"username": "pay-lead", "password": "demo1234"}).json()["access_token"]
    result = client.post(
        f"/tickets/{actions['PAY-400']['approval_id']}/decision",
        json={"decision": "approve"},
        headers={"Authorization": "Bearer " + token},
    )
    assert result.status_code == 200 and result.json()["session_synced"], result.text
    snap = client.get(f"/sessions/{sid}/messages").json()
    assert snap["change_plan"]["status"] == "completed"
    assert not snap["pending"]
    for task in snap["change_plan"]["tasks"]:
        assert task["state"]["execution_ref"] in json.dumps(snap["messages"])
    events = client.get(f"/sessions/{sid}/plan/events").json()["events"]
    assert events and all(e["plan_id"] == snap["change_plan"]["id"] for e in events)


def test_http_replan_revokes_only_one_and_closes_its_checkpoint(plan_api):
    api, client, sid, model = plan_api
    actions = submit(plan_api)
    high = actions["PAY-400"]
    response = client.patch(f"/sessions/{sid}/plan/tasks/{high['task_id']}", json={"expected_revision": 1, "reason": "线程池打满"})
    assert response.status_code == 200, response.text
    assert tickets.get_ticket(high["approval_id"])["status"] == "rejected"
    assert not api.app.state.change_graph.get_state(api.change_flow.config(high["approval_id"])).next
    assert tickets.get_ticket(actions["PAY-300"]["approval_id"])["status"] == "pending_approval"
    assert client.post("/chat/resume", json={"thread_id": sid, "approval_id": high["approval_id"], "decision": "approve"}).status_code == 409
    assert client.patch(f"/sessions/{sid}/plan/tasks/{high['task_id']}", json={"expected_revision": 1, "cancel": True}).status_code == 409
    snap = client.get(f"/sessions/{sid}/plan").json()
    assert len(snap["pending"]) == 2


def test_task_and_plan_endpoints_enforce_session_ownership(plan_api):
    api, client, sid, model = plan_api
    actions = submit(plan_api)
    other_sid = client.post("/sessions", json={}).json()["id"]
    assert client.patch(f"/sessions/{other_sid}/plan/tasks/{actions['PAY-300']['task_id']}", json={"expected_revision": 1, "cancel": True}).status_code == 409
    token = client.post("/auth/login", json={"username": "trade-dev", "password": "demo1234"}).json()["access_token"]
    headers = {"Authorization": "Bearer " + token}
    for suffix in ("plan", "plan/events", "messages"):
        assert client.get(f"/sessions/{sid}/{suffix}", headers=headers).status_code in {403, 404}
    assert client.post("/chat/resume", json={"thread_id": other_sid, "approval_id": actions["PAY-300"]["approval_id"], "decision": "approve"}).status_code == 409


def test_legacy_tools_do_not_overwrite_multi_task_plan(plan_api):
    api, client, sid, model = plan_api
    actions = submit(plan_api)
    script(model, ("update_change_task", {"expected_revision": 0, "service_id": "PAY-300", "reason": "误修改", "intent": "apply"}))
    say(client, sid, "查看状态")
    plan = client.get(f"/sessions/{sid}/plan").json()
    assert all(t["state"]["revision"] == 1 for t in plan["tasks"])
    assert client.patch(f"/sessions/{sid}/change-task", json={"expected_revision": 0, "cancel": True}).status_code == 409


def test_approved_branch_can_resume_when_sibling_still_pending(plan_api):
    api, client, sid, model = plan_api
    actions = submit(plan_api)
    user = api.authenticate("pay-dev", "demo1234")
    api.change_service.decide(user, approval_id=actions["PAY-300"]["approval_id"], decision="approve")
    response = client.post("/chat/resume", json={"thread_id": sid, "approval_id": actions["PAY-300"]["approval_id"], "decision": "approve"})
    assert response.status_code == 200 and not any(k == "error" for k, v in parse_sse(response.text)), response.text
    assert tickets.get_ticket(actions["PAY-300"]["approval_id"])["status"] == "executed"
    assert tickets.get_ticket(actions["PAY-400"]["approval_id"])["status"] == "pending_approval"


def test_cannot_delete_session_until_all_live_tickets_are_resolved(plan_api):
    api, client, sid, _ = plan_api
    actions = submit(plan_api)
    low, high = actions["PAY-300"], actions["PAY-400"]
    assert client.delete(f"/sessions/{sid}").status_code == 409
    for action in (low, high):
        result = client.patch(
            f"/sessions/{sid}/plan/tasks/{action['task_id']}",
            json={"expected_revision": 1, "cancel": True},
        )
        assert result.status_code == 200, result.text
        assert tickets.get_ticket(action["approval_id"])["status"] == tickets.REJECTED
    assert client.delete(f"/sessions/{sid}").status_code == 200
    assert client.get(f"/sessions/{sid}/messages").status_code == 404
    assert client.delete(f"/sessions/{sid}").status_code == 200


@pytest.mark.parametrize("interruption", ["after_approval", "after_gateway", "after_ticket"])
def test_recovery_projects_one_durable_receipt(plan_api, interruption):
    api, client, sid, _ = plan_api
    actions = submit(plan_api)
    ticket = tickets.get_ticket(actions["PAY-300"]["approval_id"])
    user = api.authenticate("pay-dev", "demo1234")
    api.change_service.decide(user, approval_id=ticket["id"], decision="approve")
    if interruption == "after_gateway":
        claimed = tickets.acquire_execution(
            ticket["thread_id"],
            tenant_id=ticket["tenant_id"],
            requester_id=ticket["requester_id"],
            service_id=ticket["service_id"],
            payload_hash=ticket["payload_hash"],
        )
        assert claimed["status"] == tickets.EXECUTING
        services.execute_change(
            user=user,
            service_id=ticket["service_id"],
            blast_radius=ticket["blast_radius"],
            idempotency_key=ticket["id"],
            action_type=ticket["action_type"],
        )
    elif interruption == "after_ticket":
        assert api.change_service.execute_for_ticket(ticket)["status"] == tickets.EXECUTED
    if interruption != "after_ticket":
        assert client.delete(f"/sessions/{sid}").status_code == 409

    for _ in range(2):
        orchestrator.recover_once()
        result = tickets.get_ticket(ticket["id"])
        assert result["status"] == tickets.EXECUTED
        history = client.get(f"/sessions/{sid}/messages").json()
        assert sum(result["execution_ref"] in m.get("text", "") for m in history["messages"]) == 1
        assert tickets.get_ticket(actions["PAY-400"]["approval_id"])["status"] == tickets.PENDING
    with db.session(services.SERVICES_DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0] == 1


def test_close_fences_a_step_claimed_before_the_delete(plan_api):
    api, client, sid, _ = plan_api
    user = api.authenticate("pay-dev", "demo1234")
    draft = change_plan("一笔变更", [dict(key="a", service_id="PAY-300", reason="延迟毛刺", intent="apply")])
    plan_store.create(user, sid, draft)
    orchestrator.run(user, sid, max_waves=2)
    claim, = orchestrator._claim(user, sid, now=time.time())
    assert claim["action"] == "request_change"
    assert client.delete(f"/sessions/{sid}").status_code == 200
    orchestrator._run_step(user, claim)
    assert not tickets.list_tickets(requester_id=user.username, tenant_id=user.tenant_id)


def test_fixed_baseline_uses_same_plan_and_approval_services(plan_api):
    from langchain.agents import create_agent

    api, client, sid, model = plan_api
    fixed = fixed_plan_tool(api.create_change_plan)
    api.app.state.agent = create_agent(model=model, tools=[fixed], checkpointer=api.app.state.memory)
    script(model, (fixed.name, {"batch": {"goal": "两笔变更", "tasks": [
        {"key": "a", "service_id": "PAY-300", "reason": "延迟毛刺", "intent": "apply"},
        {"key": "b", "service_id": "PAY-400", "reason": "核心接口报错", "intent": "apply"},
    ]}}))
    events = say(client, sid, "请申请两笔变更")
    interrupt = next(value for kind, value in events if kind == "interrupt")
    assert {a["args"]["service_id"] for a in interrupt["actions"]} == {"PAY-300", "PAY-400"}
    assert interrupt["change_plan"]["status"] == "waiting_approval"
