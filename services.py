"""Service inventory, change eligibility policy, and idempotent change execution gateway.

In a real deployment the methods that cross a transaction boundary would call
the deployment orchestrator / K8s / IAM APIs and retain the same idempotency-key
contract. Keeping the boundary explicit makes the Agent unable to invent a
service or mutate a service that does not belong to the authenticated tenant/owner.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timedelta

import db
from auth import User
from settings import DATA_DIR, ensure_data_dir

SERVICES_DB = DATA_DIR / "services.sqlite"

VALID_ACTION_TYPES = frozenset({"rollback", "scale_out", "traffic_shift", "jit_db_read"})


class ServiceNotFound(ValueError):
    pass


class ChangeDenied(ValueError):
    pass


def _now() -> datetime:
    return datetime.now()


def _fmt(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


def init_service_db(*, seed_demo: bool = True) -> None:
    ensure_data_dir()
    db.enable_wal(SERVICES_DB)
    db.hold(SERVICES_DB)
    with db.session(SERVICES_DB) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS services (
                service_id       TEXT PRIMARY KEY,
                tenant_id        TEXT NOT NULL,
                user_id          TEXT NOT NULL,
                service_name     TEXT NOT NULL,
                env              TEXT NOT NULL,
                tier             TEXT NOT NULL,
                blast_radius     INTEGER NOT NULL,
                current_version  TEXT NOT NULL,
                prev_version     TEXT NOT NULL,
                replicas         INTEGER NOT NULL DEFAULT 4,
                status           TEXT NOT NULL,
                deployed_at      TEXT,
                freeze_window_at TEXT,
                created_at       TEXT NOT NULL,
                updated_at       TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS change_executions (
                idempotency_key  TEXT PRIMARY KEY,
                service_id       TEXT NOT NULL,
                tenant_id        TEXT NOT NULL,
                user_id          TEXT NOT NULL,
                action_type      TEXT NOT NULL DEFAULT 'rollback',
                blast_radius     INTEGER NOT NULL,
                execution_ref    TEXT NOT NULL UNIQUE,
                created_at       TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_services_owner
            ON services(tenant_id, user_id, created_at DESC)
            """
        )
        if seed_demo:
            _seed_demo_services(conn)


def _seed_demo_services(conn: sqlite3.Connection) -> None:
    now = _now()
    # (service_id, tenant_id, user_id, service_name, env, tier, blast_radius,
    #  current_version, prev_version, replicas, status, deployed_days_ago, freeze_hours_from_now)
    samples = [
        ("PAY-100", "pay", "pay-lead", "支付网关预览服务", "staging", "P2", 20, "v2.4.1", "v2.4.0", 4, "running", 1, 144),
        ("PAY-200", "pay", "pay-lead", "支付异步对账服务", "staging", "P2", 15, "v1.9.2", "v1.9.1", 4, "running", 2, 120),
        ("PAY-300", "pay", "pay-dev", "订单通知异步 Worker", "staging", "P2", 10, "v3.1.0", "v3.0.9", 4, "running", 1, 144),
        ("TRD-100", "trade", "trade-dev", "交易撮合网关", "staging", "P2", 20, "v4.0.2", "v4.0.1", 4, "running", 1, 144),
        # 风险分级演示数据：
        # PAY-400 归 pay-dev，prod/P0 且影响半径 100 → 触发 R1 高爆炸半径，需 pay-lead / pay-approver 审批
        # PAY-500 归 pay-lead，距封网窗口不足 24 小时（仅剩 12 小时）→ 触发 R2 临近封网，
        #         发起人自己批准会被四眼原则拒绝 (403)
        ("PAY-400", "pay", "pay-dev", "核心支付路由引擎", "prod", "P0", 100, "v5.2.0", "v5.1.9", 12, "running", 1, 144),
        # PAY-600 同样是 pay-dev 的核心生产服务，专供端到端验收用
        ("PAY-600", "pay", "pay-dev", "账务核心记账服务", "prod", "P0", 120, "v6.0.1", "v6.0.0", 16, "running", 1, 144),
        ("PAY-500", "pay", "pay-lead", "清结算批处理服务", "staging", "P1", 30, "v2.8.0", "v2.7.9", 6, "running", 6, 12),
        ("PAY-900", "pay", "pay-lead", "已下线旧版网关", "staging", "P2", 10, "v1.0.0", "v0.9.9", 0, "decommissioned", None, None),
    ]
    for (
        service_id,
        tenant_id,
        user_id,
        service_name,
        env,
        tier,
        blast_radius,
        current_version,
        prev_version,
        replicas,
        status,
        deployed_days_ago,
        freeze_hours,
    ) in samples:
        deployed_at = (
            now - timedelta(days=deployed_days_ago)
            if deployed_days_ago is not None
            else None
        )
        freeze_window_at = (
            now + timedelta(hours=freeze_hours)
            if freeze_hours is not None
            else None
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO services
                (service_id, tenant_id, user_id, service_name, env, tier, blast_radius,
                 current_version, prev_version, replicas, status,
                 deployed_at, freeze_window_at, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                service_id,
                tenant_id,
                user_id,
                service_name,
                env,
                tier,
                blast_radius,
                current_version,
                prev_version,
                replicas,
                status,
                _fmt(deployed_at) if deployed_at else None,
                _fmt(freeze_window_at) if freeze_window_at else None,
                _fmt(now),
                _fmt(now),
            ),
        )


def _row_to_dict(row: sqlite3.Row) -> dict:
    return {key: row[key] for key in row.keys()}


def get_service(user: User, service_id: str) -> dict:
    with db.session(SERVICES_DB) as conn:
        row = conn.execute(
            """
            SELECT * FROM services
            WHERE service_id = ? AND tenant_id = ? AND user_id = ?
            """,
            (service_id, user.tenant_id, user.username),
        ).fetchone()
    if row is None:
        raise ServiceNotFound("服务不存在，或当前账号无权操作该服务")
    return _row_to_dict(row)


def list_services(user: User) -> list[dict]:
    with db.session(SERVICES_DB) as conn:
        if user.is_admin:
            rows = conn.execute(
                "SELECT * FROM services ORDER BY created_at DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM services
                WHERE tenant_id = ? AND user_id = ?
                ORDER BY created_at DESC
                """,
                (user.tenant_id, user.username),
            ).fetchall()
    return [_row_to_dict(row) for row in rows]


def change_policy(service: dict, action_type: str = "rollback") -> dict:
    """Return a deterministic eligibility decision for changing the service."""
    if action_type not in VALID_ACTION_TYPES:
        return {
            "eligible": False,
            "reason": f"不支持的变更类型 {action_type}",
            "code": "unsupported_action",
        }
    if service["status"] == "rolled_back" and action_type == "rollback":
        return {
            "eligible": False,
            "reason": "该服务已完成最近一次紧急回滚",
            "code": "already_executed",
        }
    if service["status"] not in ("running", "rolled_back"):
        return {
            "eligible": False,
            "reason": f"服务当前状态为 {service['status']}，不允许执行线上变更",
            "code": "invalid_service_status",
        }
    if service["status"] == "rolled_back" and action_type != "jit_db_read":
        return {
            "eligible": False,
            "reason": "该服务已处于回滚状态，请先核验状态再发起新的变更",
            "code": "already_executed",
        }
    freeze_at = service.get("freeze_window_at")
    if freeze_at and datetime.strptime(freeze_at, "%Y-%m-%d %H:%M:%S") < _now():
        return {
            "eligible": False,
            "reason": "已进入封网冻结期，常规自主变更已禁止，请走紧急人工通道",
            "code": "freeze_window_locked",
        }
    return {
        "eligible": True,
        "reason": "服务归属当前业务线责任人，运行状态正常且不在封网锁定期",
        "code": "eligible",
    }


def execute_change(
    *,
    user: User,
    service_id: str,
    blast_radius: int,
    idempotency_key: str,
    action_type: str = "rollback",
) -> dict:
    """Execute a service change or JIT access grant at most once for an idempotency key.

    The final idempotency guarantee is the primary key on
    ``change_executions.idempotency_key``. A retry returns the original result,
    which covers a process crash after the downstream gateway call but before the
    ticket state is updated.
    """
    conn = db.connect(SERVICES_DB)
    try:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT * FROM change_executions WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing:
            conn.commit()
            return _row_to_dict(existing)

        service = conn.execute(
            """
            SELECT * FROM services
            WHERE service_id = ? AND tenant_id = ? AND user_id = ?
            """,
            (service_id, user.tenant_id, user.username),
        ).fetchone()
        if service is None:
            raise ServiceNotFound("服务不存在，或当前账号无权操作该服务")

        svc_dict = _row_to_dict(service)
        decision = change_policy(svc_dict, action_type=action_type)
        if not decision["eligible"]:
            raise ChangeDenied(decision["reason"])
        if int(svc_dict["blast_radius"]) != int(blast_radius):
            raise ChangeDenied("审批影响半径与当前服务状态不一致")

        prefix = "JIT" if action_type == "jit_db_read" else "CHG"
        execution_ref = prefix + uuid.uuid4().hex[:16].upper()
        now = _fmt(_now())
        conn.execute(
            """
            INSERT INTO change_executions
                (idempotency_key, service_id, tenant_id, user_id,
                 action_type, blast_radius, execution_ref, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                idempotency_key,
                service_id,
                user.tenant_id,
                user.username,
                action_type,
                blast_radius,
                execution_ref,
                now,
            ),
        )
        if action_type == "rollback":
            conn.execute(
                """
                UPDATE services
                SET status = 'rolled_back',
                    current_version = prev_version,
                    updated_at = ?
                WHERE service_id = ?
                """,
                (now, service_id),
            )
        elif action_type == "scale_out":
            conn.execute(
                "UPDATE services SET replicas = replicas + 4, updated_at = ? WHERE service_id = ?",
                (now, service_id),
            )
        else:
            conn.execute(
                "UPDATE services SET updated_at = ? WHERE service_id = ?",
                (now, service_id),
            )
        conn.commit()
        return {
            "idempotency_key": idempotency_key,
            "service_id": service_id,
            "tenant_id": user.tenant_id,
            "user_id": user.username,
            "action_type": action_type,
            "blast_radius": blast_radius,
            "execution_ref": execution_ref,
            "created_at": now,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def find_execution(idempotency_key: str) -> dict | None:
    with db.session(SERVICES_DB) as conn:
        row = conn.execute(
            "SELECT * FROM change_executions WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
    return _row_to_dict(row) if row else None
