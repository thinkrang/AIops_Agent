"""Durable conversational change-task state, separate from message history.

Task edits and pending-ticket invalidation share one SQLite transaction. The
revision is an optimistic lock, not an authorization token. User/tenant always
come from the authenticated server context.
"""
from __future__ import annotations

import json
from contextlib import nullcontext
from datetime import datetime

import db
import services
import tickets
from auth import User


class TaskConflict(ValueError):
    pass


def init_schema(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS change_tasks (
            tenant_id TEXT NOT NULL, requester_id TEXT NOT NULL,
            thread_id TEXT NOT NULL, revision INTEGER NOT NULL,
            service_id TEXT NOT NULL, action_type TEXT NOT NULL DEFAULT 'rollback',
            reason TEXT NOT NULL,
            intent TEXT NOT NULL, cancelled INTEGER NOT NULL DEFAULT 0,
            ticket_id TEXT, updated_at TEXT NOT NULL,
            PRIMARY KEY (tenant_id, requester_id, thread_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS change_task_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tenant_id TEXT NOT NULL, requester_id TEXT NOT NULL,
            thread_id TEXT NOT NULL, revision INTEGER NOT NULL,
            snapshot TEXT NOT NULL, created_at TEXT NOT NULL
        )
    """)


def _scope(user: User, thread_id: str) -> tuple:
    if not user.username or not user.tenant_id or not thread_id:
        raise TaskConflict("缺少已认证的任务归属")
    return user.tenant_id, user.username, thread_id


def _read(conn, scope: tuple) -> dict | None:
    row = conn.execute(
        "SELECT * FROM change_tasks WHERE tenant_id=? AND requester_id=? AND thread_id=?",
        scope,
    ).fetchone()
    return dict(row) if row else None


def get(user: User, thread_id: str, *, _conn=None) -> dict:
    scope = _scope(user, thread_id)
    with (nullcontext(_conn) if _conn is not None else db.session(tickets.DB_PATH)) as conn:
        task = _read(conn, scope) or dict(
            zip(("tenant_id", "requester_id", "thread_id"), scope),
            revision=0, service_id="", action_type="rollback", reason="", intent="consult",
            cancelled=0, ticket_id=None, updated_at=None,
        )
        ticket = conn.execute(
            "SELECT status, execution_ref, required_role, action_type FROM change_tickets WHERE id=? AND tenant_id=? AND requester_id=?",
            (task["ticket_id"], user.tenant_id, user.username),
        ).fetchone() if task["ticket_id"] else None
    task["missing_fields"] = [k for k in ("service_id", "reason") if not task[k]]
    task["status"] = (
        "cancelled" if task["cancelled"] else ticket["status"] if ticket else
        "consulting" if task["intent"] == "consult" else
        "collecting" if task["missing_fields"] else "ready"
    )
    task["execution_ref"] = ticket["execution_ref"] if ticket else None
    task["required_role"] = ticket["required_role"] if ticket else None
    task["next_action"] = (
        "complete" if task["status"] == "executed" else
        "await_approver" if task["status"] == "pending_approval" and task["required_role"] == "approver" else
        "await_operator" if task["status"] == "pending_approval" else
        "await_execution" if task["status"] in ("approved", "executing") else
        "ask_service" if task["status"] == "collecting" and not task["service_id"] else
        "ask_reason" if task["status"] == "collecting" else
        "submit_for_approval" if task["status"] == "ready" else "consult"
    )
    return task


def update(
    user: User,
    thread_id: str,
    *,
    expected_revision: int,
    service_id: str | None = None,
    action_type: str | None = None,
    reason: str | None = None,
    intent: str | None = None,
    cancel: bool = False,
    source: str = "service",
    turn_id: str | None = None,
    _conn=None,
) -> dict:
    scope = _scope(user, thread_id)
    if expected_revision < 0 or intent not in (None, "consult", "apply"):
        raise TaskConflict("任务版本或意图无效")
    if action_type is not None:
        action_type = action_type.strip().lower()
        if action_type not in services.VALID_ACTION_TYPES:
            raise TaskConflict(f"不支持的变更动作类型：{action_type}")
    if service_id is not None:
        service_id = service_id.strip().upper()
        if len(service_id) > 64:
            raise TaskConflict("服务标识过长")
        if service_id:
            services.get_service(user, service_id)
    if reason is not None:
        reason = " ".join(reason.split())
        if len(reason) > 500:
            raise TaskConflict("变更原因过长")
    with (nullcontext(_conn) if _conn is not None else db.session(tickets.DB_PATH)) as conn:
        if _conn is None:
            conn.execute("BEGIN IMMEDIATE")
        old = _read(conn, scope)
        revision = old["revision"] if old else 0
        if expected_revision != revision:
            raise TaskConflict("任务已变化，请重新读取后再修改")
        current = old or dict(
            service_id="", action_type="rollback", reason="", intent="consult", cancelled=0
        )
        new_service = current["service_id"] if service_id is None else service_id
        changed_service = new_service != current["service_id"]
        new_action = current.get("action_type", "rollback") if action_type is None else action_type
        new_reason = reason if reason is not None else ("" if changed_service else current["reason"])
        new_intent = intent or current["intent"]
        cancelled = int(cancel or (current["cancelled"] and intent != "apply"))
        values = (new_service, new_action, new_reason, new_intent, cancelled)
        if old and values == (
            current["service_id"],
            current.get("action_type", "rollback"),
            current["reason"],
            current["intent"],
            current["cancelled"],
        ):
            return get(user, thread_id, _conn=conn)
        active = conn.execute(
            """
            SELECT status FROM change_tickets
            WHERE tenant_id=? AND requester_id=? AND thread_id=?
              AND status IN ('approved', 'executing') LIMIT 1
            """,
            scope,
        ).fetchone()
        if active:
            raise TaskConflict("变更已批准或正在执行，不能修改或撤回")
        if cancel and old and old.get("ticket_id"):
            completed = conn.execute(
                "SELECT 1 FROM change_tickets WHERE id=? AND status='executed'",
                (old["ticket_id"],),
            ).fetchone()
            if completed:
                raise TaskConflict("变更已经执行完成，不能撤回")
        now = datetime.now().isoformat(timespec="seconds")
        conn.execute(
            """
            UPDATE change_tickets SET status='rejected', decision='reject',
                decision_reason=?, operator=?, updated_at=?
            WHERE tenant_id=? AND requester_id=? AND thread_id=? AND status='pending_approval'
            """,
            ("发起人撤回任务" if cancel else "任务已修改，原审批失效", user.username, now, *scope),
        )
        conn.execute(
            """
            INSERT INTO change_tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
            ON CONFLICT(tenant_id, requester_id, thread_id) DO UPDATE SET
                revision=excluded.revision, service_id=excluded.service_id,
                action_type=excluded.action_type, reason=excluded.reason,
                intent=excluded.intent, cancelled=excluded.cancelled,
                ticket_id=NULL, updated_at=excluded.updated_at
            """,
            (*scope, revision + 1, *values, now),
        )
        conn.execute(
            """
            INSERT INTO change_task_events
            (tenant_id, requester_id, thread_id, revision, snapshot, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                *scope,
                revision + 1,
                json.dumps(
                    dict(
                        service_id=new_service,
                        action_type=new_action,
                        reason=new_reason,
                        intent=new_intent,
                        cancelled=cancelled,
                        source=source,
                        turn_id=turn_id,
                    ),
                    ensure_ascii=False,
                ),
                now,
            ),
        )
        result = get(user, thread_id, _conn=conn)
    return result


def history(user: User, thread_id: str, *, after: int = 0, limit: int = 50) -> list[dict]:
    with db.session(tickets.DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT id, revision, snapshot, created_at FROM change_task_events
            WHERE tenant_id=? AND requester_id=? AND thread_id=? AND id>?
            ORDER BY id LIMIT ?
            """,
            (*_scope(user, thread_id), after, min(max(limit, 1), 100)),
        ).fetchall()
    return [
        dict(
            id=r["id"],
            revision=r["revision"],
            snapshot=json.loads(r["snapshot"]),
            created_at=r["created_at"],
        )
        for r in rows
    ]


def guard_action(
    conn,
    *,
    tenant_id: str,
    requester_id: str,
    thread_id: str,
    service_id: str,
    action_type: str = "rollback",
    reason: str,
    task_revision: int | None,
) -> dict | None:
    """Called INSIDE ticket creation's write transaction; legacy callers allowed."""
    task = _read(conn, (tenant_id, requester_id, thread_id))
    if task is None:
        if task_revision is not None:
            raise TaskConflict("任务不存在，请先登记变更信息")
        return None
    if task_revision != task["revision"]:
        raise TaskConflict("任务版本已变化，请重新读取并确认")
    if task["cancelled"] or task["intent"] != "apply":
        raise TaskConflict("当前任务已取消或仅为咨询，不能创建审批")
    if not task["reason"] or not task["service_id"]:
        raise TaskConflict("服务标识和变更原因尚未补全")
    if (
        task["service_id"] != service_id
        or task.get("action_type", "rollback") != action_type
        or task["reason"] != " ".join(reason.split())
    ):
        raise TaskConflict("拟执行动作与当前任务信息不一致")
    return task


def bind_ticket(conn, task: dict | None, ticket_id: str) -> None:
    if task:
        conn.execute(
            "UPDATE change_tickets SET task_revision=? WHERE id=?",
            (task["revision"], ticket_id),
        )
        conn.execute(
            """
            UPDATE change_tasks SET ticket_id=?
            WHERE tenant_id=? AND requester_id=? AND thread_id=? AND revision=?
            """,
            (
                ticket_id,
                task["tenant_id"],
                task["requester_id"],
                task["thread_id"],
                task["revision"],
            ),
        )
