"""变更与应急处置工单的状态机与持久化。

状态机
------
    pending_approval ──approve──> approved ──抢占──> executing ──成功──> executed
            │                        │                     │
            └──────reject──> rejected └────失败─────────────> failed

业务规则用**部分唯一索引**表达：同一个服务可以有多次被拒绝的记录，
但同一租户、同一操作人、同一服务与变更类型只能有一张 executed 的工单。
这比在代码里判重更可靠 —— 并发场景下代码判重有竞态，数据库约束没有。
"""

import sqlite3
import threading
import uuid
from contextlib import nullcontext
from datetime import datetime, timedelta

import db
from settings import DATA_DIR, ensure_data_dir

DB_PATH = DATA_DIR / "tickets.sqlite"

PENDING = "pending_approval"
APPROVED = "approved"
EXECUTING = "executing"
EXECUTED = "executed"
REJECTED = "rejected"
FAILED = "failed"

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    PENDING: {APPROVED, REJECTED},
    APPROVED: {EXECUTING, FAILED},
    EXECUTING: {EXECUTED, FAILED},
    EXECUTED: set(),
    REJECTED: set(),
    FAILED: set(),
}

_lock = threading.Lock()


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


_ADDED_COLUMNS = {
    "approval_protocol": "TEXT NOT NULL DEFAULT 'legacy'",
    "task_revision": "INTEGER",
    "action_type": "TEXT NOT NULL DEFAULT 'rollback'",
    "risk_tier": "TEXT NOT NULL DEFAULT 'low'",
    "risk_reasons": "TEXT NOT NULL DEFAULT '[]'",
    "required_role": "TEXT NOT NULL DEFAULT 'operator'",
    "rule_version": "TEXT NOT NULL DEFAULT ''",
    "attempts": "INTEGER NOT NULL DEFAULT 0",
}


def _ensure_columns(conn: sqlite3.Connection) -> None:
    existing = {
        row["name"] for row in conn.execute("PRAGMA table_info(change_tickets)")
    }
    for name, ddl in _ADDED_COLUMNS.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE change_tickets ADD COLUMN {name} {ddl}")


def init_tickets_table() -> None:
    ensure_data_dir()
    db.enable_wal(DB_PATH)
    db.hold(DB_PATH)
    with _lock, db.session(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS change_tickets (
                id              TEXT PRIMARY KEY,
                thread_id       TEXT NOT NULL,
                tenant_id       TEXT NOT NULL DEFAULT 'public',
                requester_id    TEXT NOT NULL DEFAULT 'legacy',
                service_id      TEXT NOT NULL,
                action_type     TEXT NOT NULL DEFAULT 'rollback',
                blast_radius    INTEGER NOT NULL DEFAULT 0,
                reason          TEXT,
                payload_hash    TEXT NOT NULL DEFAULT '',
                status          TEXT NOT NULL,
                decision        TEXT,
                decision_reason TEXT,
                operator        TEXT,
                approved_by     TEXT,
                approved_at     TEXT,
                execution_ref   TEXT,
                execution_id    TEXT,
                last_error      TEXT,
                risk_tier       TEXT NOT NULL DEFAULT 'low',
                risk_reasons    TEXT NOT NULL DEFAULT '[]',
                required_role   TEXT NOT NULL DEFAULT 'operator',
                rule_version    TEXT NOT NULL DEFAULT '',
                attempts        INTEGER NOT NULL DEFAULT 0,
                created_at      TEXT NOT NULL,
                updated_at      TEXT NOT NULL
            )
            """
        )
        conn.execute("DROP INDEX IF EXISTS idx_ticket_executed_service")
        conn.execute(
            """
            CREATE UNIQUE INDEX idx_ticket_executed_service
            ON change_tickets(tenant_id, requester_id, service_id, action_type)
            WHERE status = 'executed'
            """
        )
        _ensure_columns(conn)
        from change_tasks import init_schema
        init_schema(conn)
        from long_memory import init_schema as init_memory_schema
        init_memory_schema(conn)
        from plan_store import init_schema as init_plan_schema
        init_plan_schema(conn)
        from snapshot_verify import init_schema as init_verify_schema
        init_verify_schema(conn)
        from mixed_incident import init_schema as init_mixed_schema
        init_mixed_schema(conn)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ticket_thread ON change_tickets(thread_id)"
        )
        conn.execute("""CREATE TABLE IF NOT EXISTS closed_ops_conversations (
            tenant_id TEXT NOT NULL, requester_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
            PRIMARY KEY (tenant_id, requester_id, conversation_id)
        )""")
        conn.execute("""CREATE INDEX IF NOT EXISTS idx_closed_ops_conversation
            ON closed_ops_conversations(conversation_id)""")
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_ticket_active_action
            ON change_tickets(
                tenant_id, requester_id, thread_id, service_id, payload_hash
            )
            WHERE status IN ('pending_approval', 'approved', 'executing')
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_ticket_owner
            ON change_tickets(tenant_id, requester_id, created_at DESC)
            """
        )


def _row_to_dict(row: sqlite3.Row) -> dict:
    return {k: row[k] for k in row.keys()}


def conversation_closed(conn, tenant_id, requester_id, conversation_id) -> bool:
    return conn.execute(
        """SELECT 1 FROM closed_ops_conversations
        WHERE tenant_id=? AND requester_id=? AND conversation_id=?""",
        (tenant_id, requester_id, conversation_id),
    ).fetchone() is not None


def closed_conversation_ids() -> set[str]:
    with db.session(DB_PATH) as conn:
        return {
            row[0]
            for row in conn.execute("SELECT conversation_id FROM closed_ops_conversations")
        }


def scoped_conversation_tickets(conn, tenant_id, requester_id, conversation_id, statuses):
    marks = ",".join("?" for _ in statuses)
    return conn.execute(
        f"""SELECT * FROM change_tickets
        WHERE tenant_id=? AND requester_id=? AND (thread_id=? OR thread_id IN (
            SELECT b.scope_thread_id FROM agent_plan_tasks b JOIN agent_plans p ON p.id=b.plan_id
            WHERE p.tenant_id=? AND p.requester_id=? AND p.conversation_id=?))
        AND status IN ({marks}) ORDER BY updated_at, rowid""",
        (tenant_id, requester_id, conversation_id, tenant_id, requester_id, conversation_id, *statuses),
    ).fetchall()


def close_conversation(
    tenant_id: str,
    requester_id: str,
    conversation_id: str,
    *,
    path=None,
    apply: bool = True,
) -> bool:
    """Fence new tickets before removing chat data from the separate session DB."""
    with db.session(path if path is not None else DB_PATH) as conn:
        if apply:
            conn.execute("BEGIN IMMEDIATE")
        if scoped_conversation_tickets(
            conn, tenant_id, requester_id, conversation_id, (PENDING, APPROVED, EXECUTING)
        ):
            return False
        if apply:
            conn.execute(
                "INSERT OR IGNORE INTO closed_ops_conversations VALUES (?, ?, ?)",
                (tenant_id, requester_id, conversation_id),
            )
        return True


def conversation_receipts(tenant_id: str, requester_id: str, conversation_id: str) -> list[dict]:
    """One durable receipt per terminal detached ticket, independent of checkpoint writes."""
    with db.session(DB_PATH) as conn:
        return [
            dict(row)
            for row in scoped_conversation_tickets(
                conn, tenant_id, requester_id, conversation_id, (EXECUTED, REJECTED, FAILED)
            )
            if row["approval_protocol"] == "detached"
        ]


def _transition(
    conn: sqlite3.Connection,
    ticket_id: str,
    target: str,
    *,
    expected: str,
    scope: dict | None = None,
    **fields,
) -> bool:
    """Atomically move a ticket from ``expected`` to ``target``."""
    row = conn.execute(
        "SELECT status FROM change_tickets WHERE id = ?", (ticket_id,)
    ).fetchone()

    if row is None:
        return False

    current = row["status"]
    if current != expected or target not in ALLOWED_TRANSITIONS.get(current, set()):
        return False

    fields["status"] = target
    fields["updated_at"] = _now()

    assignments = ", ".join(f"{k} = ?" for k in fields)
    scope = scope or {}
    scope_sql = "".join(f" AND {key} = ?" for key in scope)
    params = list(fields.values()) + [ticket_id, expected] + list(scope.values())

    cursor = conn.execute(
        f"""
        UPDATE change_tickets
        SET {assignments}
        WHERE id = ? AND status = ?{scope_sql}
        """,
        params,
    )
    return cursor.rowcount == 1


def create_ticket(
    thread_id: str,
    service_id: str,
    reason: str = "",
    operator: str = "local-user",
    *,
    tenant_id: str = "public",
    requester_id: str | None = None,
    action_type: str = "rollback",
    payload_hash: str = "",
    blast_radius: int = 0,
    risk_tier: str = "low",
    risk_reasons: str = "[]",
    required_role: str = "operator",
    rule_version: str = "",
    task_revision: int | None = None,
    approval_protocol: str = "legacy",
    _conn=None,
) -> dict:
    """Create one active ticket for an exact action payload."""
    ticket_id = uuid.uuid4().hex[:16]
    now = _now()
    requester_id = requester_id or operator

    with (_lock if _conn is None else nullcontext()), (
        db.session(DB_PATH) if _conn is None else nullcontext(_conn)
    ) as conn:
        if _conn is None:
            conn.execute("BEGIN IMMEDIATE")
        from change_tasks import TaskConflict, bind_ticket, guard_action

        parent = conn.execute(
            """SELECT p.conversation_id FROM agent_plan_tasks b
            JOIN agent_plans p ON p.id=b.plan_id WHERE b.scope_thread_id=?
            AND p.tenant_id=? AND p.requester_id=?""",
            (thread_id, tenant_id, requester_id),
        ).fetchone()
        if conversation_closed(
            conn, tenant_id, requester_id, parent[0] if parent else thread_id
        ):
            raise TaskConflict("会话已关闭，不能提交新的变更申请")
        task = guard_action(
            conn,
            tenant_id=tenant_id,
            requester_id=requester_id,
            thread_id=thread_id,
            service_id=service_id,
            action_type=action_type,
            reason=reason,
            task_revision=task_revision,
        )
        existing = conn.execute(
            """
            SELECT * FROM change_tickets
            WHERE tenant_id = ? AND requester_id = ? AND thread_id = ?
              AND service_id = ? AND payload_hash = ?
              AND status IN (?, ?, ?)
            ORDER BY created_at DESC, rowid DESC LIMIT 1
            """,
            (
                tenant_id,
                requester_id,
                thread_id,
                service_id,
                payload_hash,
                PENDING,
                APPROVED,
                EXECUTING,
            ),
        ).fetchone()
        if existing:
            bind_ticket(conn, task, existing["id"])
            return _row_to_dict(
                conn.execute(
                    "SELECT * FROM change_tickets WHERE id=?", (existing["id"],)
                ).fetchone()
            )
        try:
            conn.execute(
                """
                INSERT INTO change_tickets
                    (id, thread_id, tenant_id, requester_id, service_id, action_type,
                     blast_radius, reason, payload_hash, status, decision,
                     operator, execution_ref, risk_tier, risk_reasons,
                     required_role, rule_version, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    thread_id,
                    tenant_id,
                    requester_id,
                    service_id,
                    action_type,
                    blast_radius,
                    reason,
                    payload_hash,
                    PENDING,
                    operator,
                    risk_tier,
                    risk_reasons,
                    required_role,
                    rule_version,
                    now,
                    now,
                ),
            )
        except sqlite3.IntegrityError:
            raced = conn.execute(
                """
                SELECT * FROM change_tickets
                WHERE tenant_id = ? AND requester_id = ? AND thread_id = ?
                  AND service_id = ? AND payload_hash = ?
                  AND status IN (?, ?, ?)
                ORDER BY created_at DESC, rowid DESC LIMIT 1
                """,
                (
                    tenant_id,
                    requester_id,
                    thread_id,
                    service_id,
                    payload_hash,
                    PENDING,
                    APPROVED,
                    EXECUTING,
                ),
            ).fetchone()
            if raced:
                bind_ticket(conn, task, raced["id"])
                return _row_to_dict(
                    conn.execute(
                        "SELECT * FROM change_tickets WHERE id=?", (raced["id"],)
                    ).fetchone()
                )
            raise
        bind_ticket(conn, task, ticket_id)
        conn.execute(
            "UPDATE change_tickets SET approval_protocol=? WHERE id=?",
            (approval_protocol, ticket_id),
        )
        row = conn.execute(
            "SELECT * FROM change_tickets WHERE id = ?", (ticket_id,)
        ).fetchone()

    return _row_to_dict(row)


def approve_ticket(
    ticket_id: str,
    operator: str = "local-user",
    *,
    tenant_id: str | None = None,
    requester_id: str | None = None,
) -> bool:
    with _lock, db.session(DB_PATH) as conn:
        scope = {}
        if tenant_id is not None:
            scope["tenant_id"] = tenant_id
        if requester_id is not None:
            scope["requester_id"] = requester_id
        return _transition(
            conn,
            ticket_id,
            APPROVED,
            expected=PENDING,
            scope=scope,
            decision="approve",
            operator=operator,
            approved_by=operator,
            approved_at=_now(),
        )


def reject_ticket(
    ticket_id: str,
    reason: str = "",
    operator: str = "local-user",
    *,
    tenant_id: str | None = None,
    requester_id: str | None = None,
) -> bool:
    with _lock, db.session(DB_PATH) as conn:
        scope = {}
        if tenant_id is not None:
            scope["tenant_id"] = tenant_id
        if requester_id is not None:
            scope["requester_id"] = requester_id
        return _transition(
            conn,
            ticket_id,
            REJECTED,
            expected=PENDING,
            scope=scope,
            decision="reject",
            operator=operator,
            approved_by=operator,
            approved_at=_now(),
            decision_reason=reason or None,
        )


def mark_executed(
    ticket_id: str,
    execution_ref: str,
    *,
    execution_id: str | None = None,
) -> bool:
    with _lock, db.session(DB_PATH) as conn:
        return _transition(
            conn,
            ticket_id,
            EXECUTED,
            expected=EXECUTING,
            execution_ref=execution_ref,
            execution_id=execution_id,
            last_error=None,
        )


MAX_EXECUTION_ATTEMPTS = 3


def record_attempt(ticket_id: str, error: str = "") -> dict:
    """Record a transient execution error without immediately failing the ticket."""
    now = _now()
    with _lock, db.session(DB_PATH) as conn:
        conn.execute(
            """
            UPDATE change_tickets
            SET attempts = attempts + 1, last_error = ?, updated_at = ?
            WHERE id = ? AND status IN (?, ?)
            """,
            (error[:500], now, ticket_id, APPROVED, EXECUTING),
        )
        row = conn.execute(
            "SELECT * FROM change_tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
        if row is None:
            return {}
        current = _row_to_dict(row)
        if current["attempts"] >= MAX_EXECUTION_ATTEMPTS:
            _transition(
                conn,
                ticket_id,
                FAILED,
                expected=current["status"],
                last_error=(
                    f"重试 {current['attempts']} 次仍失败，需人工 SRE 介入：{error[:200]}"
                ),
            )
            row = conn.execute(
                "SELECT * FROM change_tickets WHERE id = ?", (ticket_id,)
            ).fetchone()
            return _row_to_dict(row) if row else {}
        return current


def mark_failed(ticket_id: str, error: str = "") -> bool:
    with _lock, db.session(DB_PATH) as conn:
        cursor = conn.execute(
            """
            UPDATE change_tickets
            SET status = ?, last_error = ?, updated_at = ?
            WHERE id = ? AND status IN (?, ?)
            """,
            (
                FAILED,
                error or "变更执行失败",
                _now(),
                ticket_id,
                APPROVED,
                EXECUTING,
            ),
        )
        return cursor.rowcount == 1


def find_pending(
    thread_id: str,
    *,
    tenant_id: str | None = None,
    requester_id: str | None = None,
) -> dict | None:
    clauses = ["thread_id = ?", "status = ?"]
    params: list[str] = [thread_id, PENDING]
    if tenant_id is not None:
        clauses.append("tenant_id = ?")
        params.append(tenant_id)
    if requester_id is not None:
        clauses.append("requester_id = ?")
        params.append(requester_id)
    with _lock, db.session(DB_PATH) as conn:
        row = conn.execute(
            f"""
            SELECT * FROM change_tickets
            WHERE {' AND '.join(clauses)}
            ORDER BY created_at DESC, rowid DESC LIMIT 1
            """,
            params,
        ).fetchone()
    return _row_to_dict(row) if row else None


def has_executed(
    service_id: str,
    *,
    tenant_id: str | None = None,
    requester_id: str | None = None,
    action_type: str | None = None,
) -> bool:
    return (
        find_executed(
            service_id,
            tenant_id=tenant_id,
            requester_id=requester_id,
            action_type=action_type,
        )
        is not None
    )


def find_executed(
    service_id: str,
    *,
    tenant_id: str | None = None,
    requester_id: str | None = None,
    action_type: str | None = None,
) -> dict | None:
    clauses = ["service_id = ?", "status = ?"]
    params: list[str] = [service_id, EXECUTED]
    if tenant_id is not None:
        clauses.append("tenant_id = ?")
        params.append(tenant_id)
    if requester_id is not None:
        clauses.append("requester_id = ?")
        params.append(requester_id)
    if action_type is not None:
        clauses.append("action_type = ?")
        params.append(action_type)
    with _lock, db.session(DB_PATH) as conn:
        row = conn.execute(
            f"""
            SELECT * FROM change_tickets
            WHERE {' AND '.join(clauses)}
            ORDER BY created_at DESC, rowid DESC LIMIT 1
            """,
            params,
        ).fetchone()
    return _row_to_dict(row) if row else None


def count_recent_executed(
    *,
    tenant_id: str,
    requester_id: str,
    hours: int = 24,
    _conn=None,
) -> int:
    since = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    with (_lock if _conn is None else nullcontext()), (
        db.session(DB_PATH) if _conn is None else nullcontext(_conn)
    ) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n FROM change_tickets
            WHERE tenant_id = ? AND requester_id = ?
              AND status = ? AND updated_at >= ?
            """,
            (tenant_id, requester_id, EXECUTED, since),
        ).fetchone()
    return int(row["n"]) if row else 0


def list_tickets(
    limit: int = 50,
    *,
    tenant_id: str | None = None,
    requester_id: str | None = None,
    status: str | None = None,
    required_role: str | None = None,
    exclude_requester_id: str | None = None,
) -> list[dict]:
    clauses = []
    params: list[str | int] = []
    if tenant_id is not None:
        clauses.append("tenant_id = ?")
        params.append(tenant_id)
    if requester_id is not None:
        clauses.append("requester_id = ?")
        params.append(requester_id)
    for column, value in (("status", status), ("required_role", required_role)):
        if value is not None:
            clauses.append(f"{column} = ?")
            params.append(value)
    if exclude_requester_id is not None:
        clauses.append("requester_id != ?")
        params.append(exclude_requester_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with _lock, db.session(DB_PATH) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM change_tickets
            {where}
            ORDER BY created_at DESC, rowid DESC LIMIT ?
            """,
            params,
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_ticket(
    ticket_id: str,
    *,
    tenant_id: str | None = None,
    requester_id: str | None = None,
) -> dict | None:
    clauses = ["id = ?"]
    params: list[str] = [ticket_id]
    if tenant_id is not None:
        clauses.append("tenant_id = ?")
        params.append(tenant_id)
    if requester_id is not None:
        clauses.append("requester_id = ?")
        params.append(requester_id)
    with _lock, db.session(DB_PATH) as conn:
        row = conn.execute(
            f"SELECT * FROM change_tickets WHERE {' AND '.join(clauses)}",
            params,
        ).fetchone()
    return _row_to_dict(row) if row else None


def find_pending_for_action(
    thread_id: str,
    *,
    tenant_id: str,
    requester_id: str,
    service_id: str,
    payload_hash: str,
) -> dict | None:
    with _lock, db.session(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT * FROM change_tickets
            WHERE thread_id = ? AND tenant_id = ? AND requester_id = ?
              AND service_id = ? AND payload_hash = ?
              AND status IN (?, ?, ?)
            ORDER BY created_at DESC, rowid DESC LIMIT 1
            """,
            (
                thread_id,
                tenant_id,
                requester_id,
                service_id,
                payload_hash,
                PENDING,
                APPROVED,
                EXECUTING,
            ),
        ).fetchone()
    return _row_to_dict(row) if row else None


def find_action_ticket(
    thread_id: str,
    *,
    tenant_id: str,
    requester_id: str,
    service_id: str,
    payload_hash: str,
) -> dict | None:
    with _lock, db.session(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT * FROM change_tickets
            WHERE thread_id = ? AND tenant_id = ? AND requester_id = ?
              AND service_id = ? AND payload_hash = ?
            ORDER BY created_at DESC, rowid DESC LIMIT 1
            """,
            (
                thread_id,
                tenant_id,
                requester_id,
                service_id,
                payload_hash,
            ),
        ).fetchone()
    return _row_to_dict(row) if row else None


def acquire_execution(
    thread_id: str,
    *,
    tenant_id: str,
    requester_id: str,
    service_id: str,
    payload_hash: str,
) -> dict | None:
    with _lock, db.session(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT * FROM change_tickets
            WHERE thread_id = ? AND tenant_id = ? AND requester_id = ?
              AND service_id = ? AND payload_hash = ?
              AND status IN (?, ?, ?)
            ORDER BY created_at DESC, rowid DESC LIMIT 1
            """,
            (
                thread_id,
                tenant_id,
                requester_id,
                service_id,
                payload_hash,
                APPROVED,
                EXECUTING,
                EXECUTED,
            ),
        ).fetchone()
        if row is None:
            return None
        ticket = _row_to_dict(row)
        if ticket["status"] == APPROVED:
            changed = _transition(
                conn,
                ticket["id"],
                EXECUTING,
                expected=APPROVED,
                scope={
                    "tenant_id": tenant_id,
                    "requester_id": requester_id,
                },
            )
            if not changed:
                return None
            refreshed = conn.execute(
                "SELECT * FROM change_tickets WHERE id = ?", (ticket["id"],)
            ).fetchone()
            return _row_to_dict(refreshed)
        return ticket


def list_recoverable(limit: int = 100) -> list[dict]:
    """Approved/executing tickets that can be safely reconciled."""
    with _lock, db.session(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT * FROM change_tickets
            WHERE status IN (?, ?)
            ORDER BY updated_at ASC
            LIMIT ?
            """,
            (APPROVED, EXECUTING, limit),
        ).fetchall()
    return [_row_to_dict(row) for row in rows]
