"""聊天 SSE 协议与审批流程测试。

用 FakeAgent 替换真实 Agent，所以不调大模型、不花钱、结果确定。
测的是"协议对不对"：事件顺序、事件内容、异常分支。
"""

from auth import User
import change_service
from conftest import token_chunks, tool_message


def _prepare_pending(sid: str, service_id: str = "PAY-100", reason: str = "核心接口报错"):
    user = User(
        "pay-lead",
        "PAY 值班主管",
        "pay",
        frozenset({"operator", "approver"}),
    )
    ticket, _ = change_service.prepare_ticket(
        user,
        thread_id=sid,
        service_id=service_id,
        reason=reason,
    )
    return ticket


def _post_stream(client, sid, message="测试问题"):
    return client.post("/chat/stream", json={"thread_id": sid, "message": message})


def test_stream_emits_status_tokens_done(client, fake_agent, session_id, sse):
    fake_agent.script = token_chunks("你好")

    events = sse(_post_stream(client, session_id).text)
    kinds = [k for k, _ in events]

    assert kinds[0] == "status"
    assert kinds[-1] == "done"
    assert kinds.count("token") == 2

    answer = "".join(d.get("text", "") for k, d in events if k == "token")
    assert answer == "你好"


def test_stream_emits_tool_event(client, fake_agent, session_id, sse):
    fake_agent.script = [tool_message("search_runbook", "检索到的内容")] + token_chunks("答")

    events = sse(_post_stream(client, session_id).text)
    tools = [d for k, d in events if k == "tool"]

    assert len(tools) == 1
    assert tools[0]["name"] == "search_runbook"
    assert "检索到的内容" in tools[0]["text"]


def test_done_carries_thread_id_and_title(client, fake_agent, session_id, sse):
    fake_agent.script = token_chunks("好")

    events = sse(_post_stream(client, session_id, "这是标题来源").text)
    done = [d for k, d in events if k == "done"][0]

    assert done["thread_id"] == session_id
    assert done["title"] == "这是标题来源"


def test_stream_emits_interrupt_instead_of_done(client, fake_agent, session_id, sse):
    fake_agent.script = token_chunks("准备提交")
    ticket = _prepare_pending(session_id)
    fake_agent.pending[session_id] = [
        {
            "name": "create_change_request",
            "args": {"service_id": "PAY-100", "reason": "核心接口报错"},
            "description": "需要审批",
        }
    ]

    events = sse(_post_stream(client, session_id).text)
    kinds = [k for k, _ in events]

    assert "interrupt" in kinds
    assert "done" not in kinds

    payload = [d for k, d in events if k == "interrupt"][0]
    assert payload["thread_id"] == session_id
    assert payload["actions"][0]["name"] == "create_change_request"
    assert payload["actions"][0]["approval_id"] == ticket["id"]
    assert payload["actions"][0]["args"]["service_id"] == "PAY-100"


def test_pending_survives_page_reload(client, fake_agent, session_id):
    fake_agent.pending[session_id] = [
        {
            "name": "create_change_request",
            "args": {"service_id": "PAY-100", "reason": "核心接口报错"},
            "description": "d",
        }
    ]
    _prepare_pending(session_id)

    body = client.get(f"/sessions/{session_id}/messages").json()
    assert len(body["pending"]) == 1
    assert body["pending"][0]["args"]["service_id"] == "PAY-100"


def test_resume_without_pending_returns_409(client, fake_agent, session_id):
    fake_agent.pending.pop(session_id, None)

    r = client.post(
        "/chat/resume",
        json={
            "thread_id": session_id,
            "approval_id": "not-a-pending-record",
            "decision": "approve",
        },
    )
    assert r.status_code == 409


def test_resume_approve_streams_answer(client, fake_agent, session_id, sse):
    fake_agent.pending[session_id] = [
        {
            "name": "create_change_request",
            "args": {"service_id": "PAY-100", "reason": "核心接口报错"},
            "description": "d",
        }
    ]
    ticket = _prepare_pending(session_id)
    fake_agent.script = token_chunks("已提交")

    r = client.post(
        "/chat/resume",
        json={
            "thread_id": session_id,
            "approval_id": ticket["id"],
            "decision": "approve",
        },
    )
    assert r.status_code == 200

    events = sse(r.text)
    answer = "".join(d.get("text", "") for k, d in events if k == "token")
    assert answer == "已提交"


def test_resume_reject_is_accepted(client, fake_agent, session_id, sse):
    fake_agent.pending[session_id] = [
        {
            "name": "create_change_request",
            "args": {"service_id": "PAY-100", "reason": "核心接口报错"},
            "description": "d",
        }
    ]
    ticket = _prepare_pending(session_id)
    fake_agent.script = token_chunks("好的")

    r = client.post("/chat/resume", json={
        "thread_id": session_id,
        "approval_id": ticket["id"],
        "decision": "reject",
        "message": "信息不全",
    })
    assert r.status_code == 200

    events = sse(r.text)
    answer = "".join(d.get("text", "") for k, d in events if k == "token")
    assert answer == "好的"


def test_resume_rejects_invalid_decision(client, session_id):
    r = client.post(
        "/chat/resume",
        json={
            "thread_id": session_id,
            "approval_id": "not-a-pending-record",
            "decision": "maybe",
        },
    )
    assert r.status_code == 422


def test_chat_rejects_illegal_thread_id(client):
    r = client.post("/chat/stream", json={"thread_id": "../../etc/passwd", "message": "x"})
    assert r.status_code == 422


def test_chat_rejects_empty_message(client, session_id):
    r = client.post("/chat/stream", json={"thread_id": session_id, "message": ""})
    assert r.status_code == 422


def test_chat_rejects_overlong_message(client, session_id):
    r = client.post("/chat/stream", json={"thread_id": session_id, "message": "x" * 2001})
    assert r.status_code == 422
