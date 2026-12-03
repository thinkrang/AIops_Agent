"""Real ASGI + LangGraph HITL + SQLite; scripted model, no paid API.

Only retrieval/index adapters are replaced here. Task tools, authorization,
approval, change execution and checkpoint restore all use production code.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

import auth
import db
import services
import tickets
from conftest import parse_sse


@pytest.fixture
def task_api(tmp_path, monkeypatch):
    # Import an isolated copy: never replace api used by the other test suites.
    from fastapi.testclient import TestClient
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langchain.agents import create_agent
    from langchain.agents.middleware import HumanInTheLoopMiddleware

    for name, attrs in {
        "rag": dict(delete_knowledge_document=lambda *a, **k: None,
                    format_evidence=lambda x: "", get_vector_store=lambda: None,
                    list_knowledge_documents=lambda **k: [], search_knowledge=lambda x: ""),
        "retrieval": dict(DEFAULT_STRATEGY="hybrid", retrieve=lambda *a, **k: []),
        "evidence": dict(cited_evidence=lambda *a: [], verify_evidence=lambda *a: types.SimpleNamespace(
            sufficient=False, quote="", missing="未调用检索")),
        "tasks": dict(get_task_status=lambda x: {}, submit_index_task=lambda *a, **k: {}),
    }.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("task_test_api", Path(__file__).resolve().parents[1] / "api.py")
    api = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, api)
    spec.loader.exec_module(api)
    monkeypatch.setattr(tickets, "DB_PATH", tmp_path / "tickets.sqlite")
    monkeypatch.setattr(services, "SERVICES_DB", tmp_path / "services.sqlite")
    monkeypatch.setattr(auth, "USER_DB", tmp_path / "auth.sqlite")
    api.SESSION_DB = tmp_path / "sessions.sqlite"
    api.MEMORY_DB = tmp_path / "memory.sqlite"
    auth.init_auth_db(seed_demo_users=True)
    tickets.init_tickets_table()
    services.init_service_db()
    api.init_session_db()

    class ScriptedModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    model = ScriptedModel(responses=[AIMessage(content="已处理")])
    with SqliteSaver.from_conn_string(str(api.MEMORY_DB)) as memory:
        api.app.state.agent = create_agent(
            model=model, tools=[api.get_change_task, api.update_change_task, api.create_change_request],
            middleware=[HumanInTheLoopMiddleware(interrupt_on={"create_change_request": True})],
            checkpointer=memory,
        )
        api.app.state.memory = memory
        client = TestClient(api.app)
        token = client.post("/auth/login", json={"username": "pay-lead", "password": "demo1234"}).json()["access_token"]
        client.headers["Authorization"] = "Bearer " + token
        sid = client.post("/sessions", json={}).json()["id"]
        yield api, client, sid, model
        client.close()
    db.release_all()


def script(model, *calls):
    from langchain_core.messages import AIMessage
    model.i = 0
    model.responses = [AIMessage(content="", tool_calls=[{
        "name": name, "args": args, "id": f"call_{i}", "type": "tool_call"
    }]) for i, (name, args) in enumerate(calls)] + [AIMessage(content="处理已完成")]


def test_chat_can_check_incident_without_creating_a_case(task_api):
    from langchain.agents import create_agent
    import snapshot_verify as incidents

    api, client, _, model = task_api
    incidents.seed_demo()
    auth_response = client.post("/auth/login", json={"username": "pay-dev", "password": "demo1234"})
    client.headers["Authorization"] = "Bearer " + auth_response.json()["access_token"]
    sid = client.post("/sessions", json={}).json()["id"]
    page = client.get("/incident-center")
    assert page.status_code == 200 and "应急快照核验" in page.text
    api.app.state.agent = create_agent(model=model, tools=[api.check_incident_snapshot],
                                       checkpointer=api.app.state.memory)
    script(model, ("check_incident_snapshot", {"incident_id": "INC-200", "cluster_code": "AZ1"}))
    response = client.post("/chat/stream", json={"thread_id": sid, "message": "为什么 INC-200 状态不一致？"})
    assert response.status_code == 200
    history = client.get(f"/sessions/{sid}/messages").json()["messages"]
    result = next(m for m in history if m["role"] == "tool_result")
    checked = api.json.loads(result["text"])
    assert checked["reason_code"] == "status_mismatch" and checked["incident"]["policy_version"] == "ops-sla-v2"
    assert checked["cluster"]["next_step"] == "submit_verification"
    assert checked["help_url"].startswith("/incident-center?incident=INC-200&cluster=AZ1")
    assert client.get("/verifications").json() == {"cases": []}
    assert not tickets.list_tickets()


def pending(client, sid, model, service="PAY-100", revision=1):
    script(model, ("create_change_request", dict(service_id=service, reason="核心接口报错", task_revision=revision)))
    events = parse_sse(client.post("/chat/stream", json={"thread_id": sid, "message": "请提交"}).text)
    assert not any(k == "error" for k, _ in events), events
    return next(d["actions"][0] for k, d in events if k == "interrupt")


def start_task(client, sid):
    r = client.patch(f"/sessions/{sid}/change-task", json={
        "expected_revision": 0, "service_id": "PAY-100", "reason": "核心接口报错", "intent": "apply",
    })
    assert r.status_code == 200, r.text
    return r.json()


def test_real_graph_approve_executes_once_and_closes_tool_calls(task_api):
    api, client, sid, model = task_api
    start_task(client, sid)
    action = pending(client, sid, model)
    r = client.post("/chat/resume", json={"thread_id": sid, "approval_id": action["approval_id"], "decision": "approve"})
    assert not any(k == "error" for k, _ in parse_sse(r.text)), r.text
    final = client.get(f"/sessions/{sid}/change-task").json()
    assert final["status"] == "executed" and final["execution_ref"]
    with db.session(services.SERVICES_DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0] == 1
    config = {"configurable": {"thread_id": sid}}
    assert not api.app.state.agent.get_state(config).next
    assert client.post("/chat/resume", json={"thread_id": sid, "approval_id": action["approval_id"], "decision": "approve"}).status_code == 409


def test_edit_pending_rejects_old_approval_and_recovers_real_graph(task_api):
    api, client, sid, model = task_api
    start_task(client, sid)
    old = pending(client, sid, model)
    assert client.patch(f"/sessions/{sid}/change-task", json={"expected_revision": 1, "service_id": "PAY-200"}).json()["missing_fields"] == ["reason"]
    assert client.post("/chat/resume", json={"thread_id": sid, "approval_id": old["approval_id"], "decision": "approve"}).status_code == 409
    from langchain_core.messages import AIMessage
    model.i = 0
    model.responses = [
        AIMessage(content="旧申请已作废"),
        AIMessage(content="", tool_calls=[dict(name="update_change_task", args={"expected_revision": 2, "reason": "延迟毛刺"}, id="new-reason", type="tool_call")]),
        AIMessage(content="请确认新申请"),
    ]
    r = client.post("/chat/stream", json={"thread_id": sid, "message": "新服务原因是延迟毛刺"})
    events = parse_sse(r.text)
    assert any(k == "done" for k, _ in events) and not any(k == "error" for k, _ in events), events
    task = client.get(f"/sessions/{sid}/change-task").json()
    assert (task["service_id"], task["reason"], task["revision"]) == ("PAY-200", "延迟毛刺", 3)
    assert tickets.get_ticket(old["approval_id"])["status"] == "rejected"
    assert not api.app.state.agent.get_state({"configurable": {"thread_id": sid}}).next


def test_http_task_revision_ownership_and_extra_fields(task_api):
    api, client, sid, model = task_api
    start_task(client, sid)
    assert client.patch(f"/sessions/{sid}/change-task", json={"expected_revision": 0, "cancel": True}).status_code == 409
    assert client.patch(f"/sessions/{sid}/change-task", json={"expected_revision": 1, "tenant": "trade"}).status_code == 422
    token = client.post("/auth/login", json={"username": "trade-dev", "password": "demo1234"}).json()["access_token"]
    headers = {"Authorization": "Bearer " + token}
    assert client.get(f"/sessions/{sid}/change-task", headers=headers).status_code == 404
    assert client.patch(f"/sessions/{sid}/change-task", headers=headers, json={"expected_revision": 1, "cancel": True}).status_code == 404


def test_task_tools_can_fill_slots_with_real_graph(task_api):
    api, client, sid, model = task_api
    script(model, ("get_change_task", {}), ("update_change_task", dict(expected_revision=0, intent="apply")))
    client.post("/chat/stream", json={"thread_id": sid, "message": "我要回滚"})
    task = client.get(f"/sessions/{sid}/change-task").json()
    assert task["status"] == "collecting" and task["missing_fields"] == ["service_id", "reason"]
    script(model, ("update_change_task", dict(expected_revision=1, service_id="PAY-100", reason="核心接口报错")))
    client.post("/chat/stream", json={"thread_id": sid, "message": "PAY-100，核心接口报错"})
    assert client.get(f"/sessions/{sid}/change-task").json()["status"] == "ready"


def test_new_graph_cannot_skip_task_registration(task_api):
    api, client, sid, model = task_api
    action = pending(client, sid, model)
    assert not action.get("approval_id") and action["blocked_reason"]
    with db.session(tickets.DB_PATH) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_tickets").fetchone()[0] == 0


def test_cancel_survives_failed_graph_repair_and_can_retry(task_api, monkeypatch):
    api, client, sid, model = task_api
    start_task(client, sid)
    old = pending(client, sid, model)
    assert client.patch(f"/sessions/{sid}/change-task", json={"expected_revision": 1, "cancel": True}).status_code == 200
    agent = api.app.state.agent

    class BrokenRestore:
        get_state = agent.get_state

        def invoke(self, *args, **kwargs):
            raise TimeoutError("模拟恢复中网络失败")

    monkeypatch.setattr(api.app.state, "agent", BrokenRestore())
    r = client.post("/chat/stream", json={"thread_id": sid, "message": "继续咨询"})
    assert any(k == "error" for k, _ in parse_sse(r.text))
    assert client.get(f"/sessions/{sid}/change-task").json()["status"] == "cancelled"
    assert tickets.get_ticket(old["approval_id"])["status"] == "rejected"
    monkeypatch.setattr(api.app.state, "agent", agent)
    from langchain_core.messages import AIMessage
    model.i = 0
    model.responses = [AIMessage(content="旧操作已关闭"), AIMessage(content="请问需要咨询什么")]
    r = client.post("/chat/stream", json={"thread_id": sid, "message": "继续咨询"})
    assert any(k == "done" for k, _ in parse_sse(r.text))
    assert not agent.get_state({"configurable": {"thread_id": sid}}).next


def test_synchronous_chat_recovers_changed_task_too(task_api):
    api, client, sid, model = task_api
    start_task(client, sid)
    old = pending(client, sid, model)
    client.patch(f"/sessions/{sid}/change-task", json={"expected_revision": 1, "cancel": True})
    from langchain_core.messages import AIMessage
    model.i = 0
    model.responses = [AIMessage(content="旧操作已关闭"), AIMessage(content="现在可以继续咨询")]
    r = client.post("/chat", json={"thread_id": sid, "message": "继续咨询"})
    assert r.status_code == 200 and r.json()["answer"] == "现在可以继续咨询"
    assert tickets.get_ticket(old["approval_id"])["status"] == "rejected"


def test_old_graph_cannot_approve_new_ticket_for_same_payload(task_api):
    api, client, sid, model = task_api
    start_task(client, sid)
    old = pending(client, sid, model)
    client.patch(f"/sessions/{sid}/change-task", json={"expected_revision": 1, "reason": "延迟毛刺"})
    client.patch(f"/sessions/{sid}/change-task", json={"expected_revision": 2, "reason": "核心接口报错"})
    user = auth.User("pay-lead", "值班主管", "pay", frozenset({"operator"}))
    import change_service
    new, _ = change_service.prepare_ticket(user, thread_id=sid, service_id="PAY-100", reason="核心接口报错", task_revision=3)
    assert new["task_revision"] == 3
    r = client.post("/chat/resume", json={"thread_id": sid, "approval_id": new["id"], "decision": "approve"})
    assert r.status_code == 409
    assert tickets.get_ticket(old["approval_id"])["status"] == "rejected"


def test_execution_tool_rejects_stale_task_revision(task_api):
    api, client, sid, model = task_api
    start_task(client, sid)
    client.patch(f"/sessions/{sid}/change-task", json={"expected_revision": 1, "reason": "延迟毛刺"})
    config = {"configurable": {"thread_id": sid, "tenant": "pay", "user_id": "pay-lead", "roles": ["operator"]}}
    response = api.create_change_request.invoke({"service_id": "PAY-100", "reason": "核心接口报错", "task_revision": 1}, config=config)
    assert "未执行" in response
    with db.session(services.SERVICES_DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0] == 0


def test_http_queue_filters_before_limit_and_preserves_audit_view(task_api):
    api, client, sid, model = task_api
    target = tickets.create_ticket(thread_id="old", service_id="queue-old", tenant_id="pay",
                                    requester_id="pay-dev", required_role="approver")
    for i in range(4):
        tickets.create_ticket(thread_id=f"own{i}", service_id=f"own{i}", tenant_id="pay",
                              requester_id="pay-lead", required_role="approver")
        tickets.create_ticket(thread_id=f"low{i}", service_id=f"low{i}", tenant_id="pay",
                              requester_id="pay-dev", required_role="operator")
        tickets.create_ticket(thread_id=f"other{i}", service_id=f"other{i}", tenant_id="trade",
                              requester_id="trade-dev", required_role="approver")
    response = client.get("/tickets?actionable_only=true&limit=1")
    assert response.status_code == 200
    assert [t["id"] for t in response.json()["tickets"]] == [target["id"]]
    assert len(client.get("/tickets").json()["tickets"]) == 9
    token = client.post("/auth/login", json={"username": "pay-dev", "password": "demo1234"}).json()["access_token"]
    assert client.get("/tickets?actionable_only=true", headers={"Authorization": "Bearer " + token}).status_code == 403


def test_http_pending_filter_precedes_limit(task_api):
    api, client, sid, model = task_api
    target = tickets.create_ticket(thread_id=sid, service_id="queue-target", tenant_id="pay",
                                    requester_id="pay-lead")
    for i in range(4):
        done = tickets.create_ticket(thread_id=f"history{i}", service_id=f"history{i}",
                                     tenant_id="pay", requester_id="pay-lead")
        tickets.reject_ticket(done["id"])
    assert client.get("/tickets?pending_only=true&limit=1").json()["tickets"][0]["id"] == target["id"]


def test_legacy_high_risk_card_can_reject_but_not_self_approve(task_api):
    api, client, sid, model = task_api
    task = client.patch(f"/sessions/{sid}/change-task", json={
        "expected_revision": 0, "service_id": "PAY-500", "reason": "核心接口报错", "intent": "apply",
    }).json()
    action = pending(client, sid, model, service="PAY-500", revision=task["revision"])
    payload = dict(thread_id=sid, approval_id=action["approval_id"], decision="approve")
    assert client.post("/chat/resume", json=payload).status_code == 403
    payload["decision"] = "reject"
    response = client.post("/chat/resume", json=payload)
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert not any(k == "error" for k, _ in events), events
    assert tickets.get_ticket(action["approval_id"])["status"] == tickets.REJECTED
    with db.session(services.SERVICES_DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0] == 0
