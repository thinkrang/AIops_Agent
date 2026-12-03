"""MCP 工具的鉴权边界与写操作语义（不依赖 MCP SDK）。"""
import json

import pytest

import auth
import db
import mcp_tools
import services
import tickets


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(tickets, "DB_PATH", tmp_path / "tickets.sqlite")
    monkeypatch.setattr(services, "SERVICES_DB", tmp_path / "services.sqlite")
    monkeypatch.setattr(auth, "USER_DB", tmp_path / "auth.sqlite")
    tickets.init_tickets_table()
    services.init_service_db()
    auth.init_auth_db(seed_demo_users=True)
    return tmp_path


def token_for(username: str) -> str:
    user = auth.authenticate(username, "demo1234")
    assert user is not None
    return auth.create_access_token(user)


def payload(raw: str) -> dict:
    return json.loads(raw)


def test_missing_or_malformed_token_is_rejected(env):
    with pytest.raises(PermissionError):
        mcp_tools.user_from_headers(None)
    with pytest.raises(PermissionError):
        mcp_tools.user_from_headers({"authorization": "Basic abc"})
    with pytest.raises(PermissionError):
        mcp_tools.user_from_headers({"authorization": "Bearer not-a-token"})


def test_tenant_comes_from_token_not_from_client(env):
    user = mcp_tools.user_from_headers({"Authorization": f"Bearer {token_for('pay-lead')}"})
    assert user.username == "pay-lead"
    assert user.tenant_id == "pay"


def test_service_lookup_is_scoped_to_token_tenant(env):
    trade = mcp_tools.user_from_headers({"authorization": f"Bearer {token_for('trade-dev')}"})
    data = payload(mcp_tools.get_service_info(trade, "PAY-100"))
    assert data["ok"] is False
    assert data["code"] == "not_found"
    assert data["retryable"] is False


def test_prepare_change_creates_pending_ticket_without_executing(env):
    user = mcp_tools.user_from_headers({"authorization": f"Bearer {token_for('pay-lead')}"})
    data = payload(mcp_tools.prepare_change(user, "PAY-100", "核心接口报错"))
    assert data["ok"] is True
    assert data["status"] == "pending_approval"
    assert data["approval_id"]

    with db.session(services.SERVICES_DB) as conn:
        executed = conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0]
    assert executed == 0, "MCP 写操作不能绕过审批直接变更线上服务"

    with db.session(tickets.DB_PATH) as conn:
        status = conn.execute(
            "SELECT status FROM change_tickets WHERE id=?", (data["approval_id"],)
        ).fetchone()[0]
    assert status == "pending_approval"


def test_unknown_service_is_reported_as_not_found(env):
    user = mcp_tools.user_from_headers({"authorization": f"Bearer {token_for('pay-lead')}"})
    data = payload(mcp_tools.prepare_change(user, "PAY-999", "核心接口报错"))
    assert data["code"] == "not_found"
    assert data["retryable"] is False


def test_default_thread_is_stable_and_url_safe(env):
    user = mcp_tools.user_from_headers({"authorization": f"Bearer {token_for('pay-lead')}"})
    assert mcp_tools.default_thread(user) == mcp_tools.default_thread(user)
    assert mcp_tools.default_thread(user) == "mcp-pay-lead"


def test_two_mcp_requests_keep_independent_pending_approvals(env):
    user = auth.authenticate("pay-lead", "demo1234")
    first = payload(mcp_tools.prepare_change(user, "PAY-100", "核心接口报错"))
    second = payload(mcp_tools.prepare_change(user, "PAY-200", "延迟毛刺"))
    assert first["task_id"] != second["task_id"]
    assert tickets.get_ticket(first["approval_id"])["status"] == "pending_approval"
    assert payload(mcp_tools.prepare_change(user, "PAY-100", "核心接口报错"))["approval_id"] == first["approval_id"]
    assert len(payload(mcp_tools.get_change_task(user))["tasks"]) == 2
    changed = payload(mcp_tools.prepare_change(user, "PAY-100", "线程池打满", first["task_id"]))
    assert changed["code"] == "conflict"
    changed = payload(
        mcp_tools.prepare_change(user, "PAY-100", "线程池打满", first["task_id"], first["task_revision"])
    )
    assert changed["ok"] and changed["approval_id"] != first["approval_id"]
    assert tickets.get_ticket(second["approval_id"])["status"] == "pending_approval"
