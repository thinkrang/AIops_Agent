"""Incident snapshot evidence and verification workflow for ChangeOps Guard."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

import db
import tickets
from auth import User
from snapshot_policy import (
    ACTIVE_POLICY,
    evaluate_snapshot,
    initial_verification_result,
    parse_aware_datetime,
)


class NotFound(ValueError):
    pass


class Forbidden(PermissionError):
    pass


class Conflict(ValueError):
    pass


REVIEW_OUTCOMES = {"eligible_to_rollback", "self_healed_supported", "insufficient_evidence"}
SERVICE_TZ = timezone(timedelta(hours=8))


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def init_schema(conn: sqlite3.Connection):
    conn.execute("""CREATE TABLE IF NOT EXISTS monitored_incidents (
        tenant_id TEXT NOT NULL, incident_id TEXT NOT NULL, owner_id TEXT NOT NULL,
        title TEXT NOT NULL, window_ends_at TEXT NOT NULL, policy_version TEXT NOT NULL,
        PRIMARY KEY(tenant_id, incident_id))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS incident_evidence (
        tenant_id TEXT NOT NULL, incident_id TEXT NOT NULL, source TEXT NOT NULL,
        record_id TEXT NOT NULL, status TEXT NOT NULL, deploy_ref TEXT, recovered_at TEXT,
        PRIMARY KEY(tenant_id, incident_id, source))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS incident_verifications (
        id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, owner_id TEXT NOT NULL, incident_id TEXT NOT NULL,
        claim TEXT NOT NULL, revision INTEGER NOT NULL, status TEXT NOT NULL, outcome TEXT,
        assessment TEXT NOT NULL, reviewer_id TEXT, resolution_note TEXT,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
        UNIQUE(tenant_id, incident_id))""")
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_incident_review
        ON incident_verifications(tenant_id, status, created_at, id)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS incident_verification_events (
        id INTEGER PRIMARY KEY, case_id TEXT NOT NULL, revision INTEGER NOT NULL,
        actor_id TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL, created_at TEXT NOT NULL)""")
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_incident_events
        ON incident_verification_events(case_id, id)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS service_clusters (
        tenant_id TEXT NOT NULL, incident_id TEXT NOT NULL, cluster_code TEXT NOT NULL,
        cluster_name TEXT NOT NULL, starts_minute INTEGER NOT NULL, ends_minute INTEGER NOT NULL,
        approval_required INTEGER NOT NULL,
        PRIMARY KEY(tenant_id, incident_id, cluster_code))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS maintenance_windows (
        tenant_id TEXT NOT NULL, incident_id TEXT NOT NULL, cluster_code TEXT NOT NULL,
        window_id TEXT NOT NULL, starts_at TEXT NOT NULL, ends_at TEXT NOT NULL, status TEXT NOT NULL,
        PRIMARY KEY(tenant_id, incident_id, window_id))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS cmdb_deploy_events (
        tenant_id TEXT NOT NULL, event_id TEXT NOT NULL, incident_id TEXT NOT NULL,
        source_version INTEGER NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL,
        received_at TEXT NOT NULL, PRIMARY KEY(tenant_id, event_id))""")
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_cmdb_deploy_version
        ON cmdb_deploy_events(tenant_id, incident_id, source_version DESC)
        WHERE status='applied'""")


def seed_demo():
    """Insert sample monitored incidents once. Subsequent launches leave evidence intact."""
    now = _now()
    future = (now + timedelta(days=30)).isoformat()
    past = (now - timedelta(days=1)).isoformat()
    recovered_at = (now - timedelta(hours=1)).isoformat()
    samples = [
        ("pay", "INC-100", "pay-dev", "订单中心 P1 延迟抖动", future, "ops-sla-v1", "degraded", "degraded"),
        ("pay", "INC-200", "pay-dev", "支付核心错误率飙升", future, ACTIVE_POLICY, "recovered", "degraded"),
        ("pay", "INC-300", "pay-dev", "风控服务偶发超时", future, ACTIVE_POLICY, "recovered", "recovered"),
        ("pay", "INC-400", "pay-dev", "对账任务积压告警", future, ACTIVE_POLICY, "degraded", None),
        ("pay", "INC-500", "pay-dev", "历史灰度超时告警", past, ACTIVE_POLICY, "degraded", "degraded"),
        ("trade", "INC-200", "trade-dev", "交易网关响应超时", future, ACTIVE_POLICY, "degraded", "degraded"),
    ]
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for tenant, incident_id, owner, title, expiry, version, monitoring, cmdb in samples:
            created = conn.execute(
                "INSERT OR IGNORE INTO monitored_incidents VALUES (?, ?, ?, ?, ?, ?)",
                (tenant, incident_id, owner, title, expiry, version),
            ).rowcount
            if not created:
                continue
            for source, status in (("monitoring", monitoring), ("cmdb", cmdb)):
                if status is None:
                    continue
                ref = f"DEPLOY-{incident_id}" if status == "recovered" else None
                timestamp = recovered_at if ref else None
                conn.execute(
                    "INSERT INTO incident_evidence VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (tenant, incident_id, source, f"{source}-{incident_id}", status, ref, timestamp),
                )
        conn.executemany(
            "INSERT OR IGNORE INTO service_clusters VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("pay", "INC-100", "AZ1", "华东可用区 A", 600, 1200, 0),
                ("pay", "INC-100", "AZ2", "华北可用区 B", 660, 1260, 1),
                ("pay", "INC-200", "AZ1", "华东可用区 A", 0, 1440, 0),
                ("pay", "INC-300", "AZ2", "华北可用区 B", 600, 1260, 1),
                ("pay", "INC-400", "AZ1", "华东可用区 A", 0, 1440, 0),
                ("pay", "INC-500", "AZ1", "华东可用区 A", 600, 1200, 0),
                ("trade", "INC-200", "TRD-AZ1", "交易专用可用区", 600, 1200, 0),
            ],
        )


def _incident(conn, user: User, incident_id: str):
    row = conn.execute(
        """SELECT incident_id, title, window_ends_at, policy_version FROM monitored_incidents
        WHERE tenant_id=? AND owner_id=? AND incident_id=?""",
        (user.tenant_id, user.username, incident_id.strip().upper()),
    ).fetchone()
    if not row:
        raise NotFound("告警事件不存在或不属于当前账号")
    return dict(row)


def list_incidents(user: User) -> list[dict]:
    with db.session(tickets.DB_PATH) as conn:
        return [
            dict(row)
            for row in conn.execute(
                """SELECT incident_id, title, window_ends_at FROM monitored_incidents
                WHERE tenant_id=? AND owner_id=? ORDER BY incident_id LIMIT 100""",
                (user.tenant_id, user.username),
            )
        ]


def _assessment(conn, tenant, incident, now):
    evidence = [
        dict(row)
        for row in conn.execute(
            """SELECT source, record_id, status, deploy_ref, recovered_at
            FROM incident_evidence WHERE tenant_id=? AND incident_id=? ORDER BY source""",
            (tenant, incident["incident_id"]),
        )
    ]
    recommendation, reason_code = evaluate_snapshot(incident, evidence, now)
    return {
        "incident": incident,
        "evidence": evidence,
        "recommendation": recommendation,
        "reason_code": reason_code,
    }


def inspect(user: User, incident_id: str) -> dict:
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN")
        return _assessment(conn, user.tenant_id, _incident(conn, user, incident_id), _now())


def _hours(minute):
    hour, rest = divmod(minute, 60)
    return f"{hour:02d}:{rest:02d}"


def _cluster(conn, tenant, assessment, cluster_code, observed_at):
    incident = assessment["incident"]
    rows = conn.execute(
        """SELECT cluster_code, cluster_name, starts_minute, ends_minute, approval_required
        FROM service_clusters WHERE tenant_id=? AND incident_id=? ORDER BY cluster_code""",
        (tenant, incident["incident_id"]),
    ).fetchall()
    clusters = [
        {
            "code": row["cluster_code"],
            "name": row["cluster_name"],
            "window": f'{_hours(row["starts_minute"])}–{_hours(row["ends_minute"])}',
            "approval_required": bool(row["approval_required"]),
        }
        for row in rows
    ]
    result = {
        "cluster_code": cluster_code,
        "observed_at": observed_at.isoformat(),
        "clusters": clusters,
        "maintenance_window": None,
    }
    cluster = next((row for row in rows if row["cluster_code"] == cluster_code), None)
    if cluster and cluster["approval_required"]:
        windows = conn.execute(
            """SELECT window_id, starts_at, ends_at FROM maintenance_windows
            WHERE tenant_id=? AND incident_id=? AND cluster_code=? AND status='confirmed'
            ORDER BY window_id""",
            (tenant, incident["incident_id"], cluster_code),
        )
        result["maintenance_window"] = next(
            (
                dict(row)
                for row in windows
                if parse_aware_datetime(row["starts_at"])
                <= observed_at
                < parse_aware_datetime(row["ends_at"])
            ),
            None,
        )
    reason = assessment["reason_code"]
    if reason == "matching_recovery":
        return dict(result, next_step="review_recovery")
    if reason == "window_expired":
        return dict(result, next_step="check_expired_window")
    if reason != "degraded_and_actionable":
        return dict(result, next_step="submit_verification")
    if observed_at >= parse_aware_datetime(incident["window_ends_at"]):
        return dict(result, next_step="check_expired_window")
    if not cluster_code:
        return dict(result, next_step="choose_cluster")
    if not rows:
        return dict(result, next_step="verify_cluster_terms")
    if cluster is None:
        return dict(result, next_step="change_cluster")
    local_time = observed_at.astimezone(SERVICE_TZ)
    minute = local_time.hour * 60 + local_time.minute
    if not cluster["starts_minute"] <= minute < cluster["ends_minute"]:
        return dict(result, next_step="change_time")
    if cluster["approval_required"] and result["maintenance_window"] is None:
        return dict(result, next_step="confirm_maintenance")
    return dict(result, next_step="eligible_at_cluster")


def inspect_cluster(
    user: User, incident_id: str, cluster_code: str | None, observed_at: datetime | None
) -> dict:
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN")
        now = _now()
        assessment = _assessment(conn, user.tenant_id, _incident(conn, user, incident_id), now)
        return dict(
            assessment,
            cluster=_cluster(conn, user.tenant_id, assessment, cluster_code, observed_at or now),
        )


def workflow_source(conn, user: User, incident_id: str) -> tuple[dict, dict | None, dict]:
    """Read ownership and the upstream revisions in the caller's transaction."""
    incident = _incident(conn, user, incident_id)
    source = conn.execute(
        """SELECT MAX(source_version) FROM cmdb_deploy_events
        WHERE tenant_id=? AND incident_id=? AND status='applied'""",
        (user.tenant_id, incident_id),
    ).fetchone()
    case = conn.execute(
        """SELECT * FROM incident_verifications
        WHERE tenant_id=? AND owner_id=? AND incident_id=?""",
        (user.tenant_id, user.username, incident_id),
    ).fetchone()
    version = {
        "cmdb": source[0] or 0,
        "case": case["revision"] if case else None,
        "policy": incident["policy_version"],
        "expired": parse_aware_datetime(incident["window_ends_at"]) <= _now(),
    }
    return incident, _item(case) if case else None, version


def observe_for_plan(
    conn, user: User, incident: dict, cluster_code: str | None, observed_at: datetime | None
) -> dict:
    now = _now()
    assessment = _assessment(conn, user.tenant_id, incident, now)
    cluster = (
        _cluster(conn, user.tenant_id, assessment, cluster_code, observed_at)
        if cluster_code and observed_at
        else None
    )
    if (
        cluster
        and cluster_code != "OTHER"
        and not any(item["code"] == cluster_code for item in cluster["clusters"])
    ):
        raise ValueError("目标可用区与该告警可核验的集群不匹配")
    return {
        "reason_code": assessment["reason_code"],
        "cluster_step": cluster["next_step"] if cluster else None,
    }


def _item(row):
    item = dict(row)
    item["assessment"] = json.loads(item["assessment"])
    return item


def _event(conn, item, actor_id, kind, detail, now):
    conn.execute(
        """INSERT INTO incident_verification_events(case_id, revision, actor_id, kind, detail, created_at)
        VALUES (?, ?, ?, ?, ?, ?)""",
        (item["id"], item["revision"], actor_id, kind, json.dumps(detail, ensure_ascii=False), now.isoformat()),
    )


def submit(
    user: User,
    incident_id: str,
    claim: str,
    *,
    cluster_code: str | None = None,
    observed_at: datetime | None = None,
) -> dict:
    claim = claim.strip()
    if not 1 <= len(claim) <= 500:
        raise ValueError("请填写 1 到 500 字的核验说明")
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN IMMEDIATE")
        incident = _incident(conn, user, incident_id)
        existing = conn.execute(
            "SELECT * FROM incident_verifications WHERE tenant_id=? AND incident_id=?",
            (user.tenant_id, incident["incident_id"]),
        ).fetchone()
        if existing:
            if existing["owner_id"] != user.username:
                raise Conflict("该告警事件已有历史核验单，请联系值班 SRE 复核")
            return _item(existing)
        now = _now()
        assessment = _assessment(conn, user.tenant_id, incident, now)
        cluster = (
            _cluster(conn, user.tenant_id, assessment, cluster_code, observed_at or now)
            if cluster_code
            else None
        )
        status, outcome = initial_verification_result(
            assessment["recommendation"], has_cluster_context=cluster is not None
        )
        case_id = uuid.uuid4().hex
        conn.execute(
            """INSERT INTO incident_verifications
            (id, tenant_id, owner_id, incident_id, claim, revision, status, outcome, assessment, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)""",
            (
                case_id,
                user.tenant_id,
                user.username,
                incident["incident_id"],
                claim,
                status,
                outcome,
                json.dumps(assessment, ensure_ascii=False),
                now.isoformat(),
                now.isoformat(),
            ),
        )
        item = _item(
            conn.execute("SELECT * FROM incident_verifications WHERE id=?", (case_id,)).fetchone()
        )
        event = {"assessment": assessment, "status": status, "outcome": outcome}
        if cluster:
            event["cluster"] = cluster
        _event(conn, item, user.username, "case_submitted", event, now)
        return item


def _get(conn, user: User, case_id: str):
    row = conn.execute(
        "SELECT * FROM incident_verifications WHERE id=? AND tenant_id=?",
        (case_id, user.tenant_id),
    ).fetchone()
    if not row or (row["owner_id"] != user.username and not user.has_role("approver")):
        raise NotFound("核验单不存在")
    return _item(row)


def detail(user: User, case_id: str) -> dict:
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN")
        item = _get(conn, user, case_id)
        item["events"] = [
            dict(row)
            for row in conn.execute(
                """SELECT revision, actor_id, kind, detail, created_at
                FROM incident_verification_events WHERE case_id=? ORDER BY id""",
                (case_id,),
            )
        ]
        for event in item["events"]:
            event["detail"] = json.loads(event["detail"])
        return item


def list_cases(user: User, *, queue: bool = False) -> list[dict]:
    if queue and not user.has_role("approver"):
        raise Forbidden("需要审批员权限")
    scope = "owner_id!=? AND status IN ('pending_review','pending_recheck')" if queue else "owner_id=?"
    order = "created_at ASC, id ASC" if queue else "created_at DESC, id DESC"
    with db.session(tickets.DB_PATH) as conn:
        return [
            _item(row)
            for row in conn.execute(
                f"""SELECT * FROM incident_verifications
                WHERE tenant_id=? AND {scope} ORDER BY {order} LIMIT 100""",
                (user.tenant_id, user.username),
            )
        ]


def review(
    user: User,
    case_id: str,
    expected_revision: int,
    *,
    outcome: str | None = None,
    note: str = "",
) -> dict:
    """Refresh pending evidence, or record a human SRE decision using that version."""
    if not user.has_role("approver"):
        raise Forbidden("需要 SRE/主管审批员权限")
    note = note.strip()
    if outcome is not None and (outcome not in REVIEW_OUTCOMES or not 1 <= len(note) <= 500):
        raise ValueError("请选择有效结论，并填写 1 到 500 字的复核依据")
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN IMMEDIATE")
        item = _get(conn, user, case_id)
        if item["owner_id"] == user.username:
            raise Forbidden("发起人不能复核自己的应急核验单")
        if item["status"] not in {"pending_review", "pending_recheck"} or item["revision"] != expected_revision:
            raise Conflict("核验单已更新，请重新打开")
        now = _now()
        owner = User(item["owner_id"], "", user.tenant_id, frozenset())
        incident = _incident(conn, owner, item["incident_id"])
        assessment = _assessment(conn, user.tenant_id, incident, now)
        if outcome is None:
            if item["assessment"] == assessment:
                return item
            item["assessment"] = assessment
            kind, event = "evidence_refreshed", {"assessment": assessment}
        else:
            if item["assessment"] != assessment:
                raise Conflict("监控或 CMDB 现场状态已变化，请先重新核查再提交结论")
            item.update(
                status="resolved",
                outcome=outcome,
                reviewer_id=user.username,
                resolution_note=note,
            )
            kind, event = "review_resolved", {"outcome": outcome, "note": note}
        _save_review(conn, item, user.username, kind, event, now)
        return item


def _save_review(conn, item, actor_id, kind, event, now):
    item["revision"] += 1
    item["updated_at"] = now.isoformat()
    conn.execute(
        """UPDATE incident_verifications SET revision=?, status=?, outcome=?, assessment=?,
        reviewer_id=?, resolution_note=?, updated_at=? WHERE id=?""",
        (
            item["revision"],
            item["status"],
            item["outcome"],
            json.dumps(item["assessment"], ensure_ascii=False),
            item["reviewer_id"],
            item["resolution_note"],
            item["updated_at"],
            item["id"],
        ),
    )
    _event(conn, item, actor_id, kind, event, now)


def ingest_cmdb_evidence(tenant: str, event_id: str, payload: dict) -> dict:
    """Atomically accept one CMDB source version and recheck just its affected case."""
    incident_id, source_version = payload["incident_id"], payload["source_version"]
    normalized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN IMMEDIATE")
        prior = conn.execute(
            """SELECT payload FROM cmdb_deploy_events
            WHERE tenant_id=? AND event_id=?""",
            (tenant, event_id),
        ).fetchone()
        if prior:
            if prior["payload"] != normalized:
                raise Conflict("同一事件编号的内容发生变化")
            return {"status": "duplicate", "case_rechecked": False}
        incident = conn.execute(
            """SELECT incident_id, title, window_ends_at, policy_version FROM monitored_incidents
            WHERE tenant_id=? AND incident_id=?""",
            (tenant, incident_id),
        ).fetchone()
        if not incident:
            raise NotFound("告警事件不存在")
        latest = conn.execute(
            """SELECT source_version, payload FROM cmdb_deploy_events
            WHERE tenant_id=? AND incident_id=? AND status='applied'
            ORDER BY source_version DESC LIMIT 1""",
            (tenant, incident_id),
        ).fetchone()
        if latest and source_version == latest["source_version"] and normalized != latest["payload"]:
            raise Conflict("同一来源版本的内容发生变化")
        skipped = latest and source_version <= latest["source_version"]
        status = "ignored_old_version" if skipped else "applied"
        now = _now()
        conn.execute(
            "INSERT INTO cmdb_deploy_events VALUES (?, ?, ?, ?, ?, ?, ?)",
            (tenant, event_id, incident_id, source_version, normalized, status, now.isoformat()),
        )
        if skipped:
            return {"status": status, "case_rechecked": False}
        conn.execute(
            """INSERT INTO incident_evidence VALUES (?, ?, 'cmdb', ?, ?, ?, ?)
            ON CONFLICT(tenant_id, incident_id, source) DO UPDATE SET
                record_id=excluded.record_id, status=excluded.status,
                deploy_ref=excluded.deploy_ref, recovered_at=excluded.recovered_at""",
            (
                tenant,
                incident_id,
                payload["record_id"],
                payload["status"],
                payload["deploy_ref"],
                payload["recovered_at"],
            ),
        )
        row = conn.execute(
            "SELECT * FROM incident_verifications WHERE tenant_id=? AND incident_id=?",
            (tenant, incident_id),
        ).fetchone()
        if not row:
            return {"status": status, "case_rechecked": False}
        item = _item(row)
        assessment = _assessment(conn, tenant, dict(incident), now)
        if item["assessment"] == assessment:
            return {"status": status, "case_rechecked": False}
        item["assessment"] = assessment
        event = {
            "assessment": assessment,
            "event_id": event_id,
            "source_version": source_version,
        }
        if item["status"] == "resolved":
            event["previous_resolution"] = {
                key: item[key] for key in ("outcome", "reviewer_id", "resolution_note")
            }
            item.update(status="pending_recheck", outcome=None, reviewer_id=None, resolution_note=None)
        _save_review(conn, item, "cmdb", "cmdb_evidence_rechecked", event, now)
        return {"status": status, "case_rechecked": True}
