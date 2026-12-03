"""The incident snapshot branch of a mixed request. Service changes use their existing workflow."""
import json
import re
from datetime import timezone
from urllib.parse import urlencode

import db
import snapshot_verify as incidents
import tickets
from snapshot_policy import parse_aware_datetime

INSTRUCTIONS = (
    "同一请求同时核查线上告警快照和提交服务变更/提权时，使用 observe_incident_branch 建立独立告警核查分支；"
    "普通服务变更仍走原变更流程，可以先推进到相应确认或审批，不等待告警核查。"
    "变更任务快照为空表示这次申请尚未登记；从本轮用户原话提取已给的服务 ID 和原因。"
    "明确给出的服务 ID（如 PAY-300）先用 get_service_info 校验，查不到或指代不明才追问。"
    "标明是告警事件编号（如 INC-200）的只给快照核查工具，不当作服务变更 ID 查询。"
    "按变更工单的 required_role 说明下一步：operator 必须由本人在确认卡片操作，approver 等主管/SRE 审批，只有 executed 才表示变更已生效。"
    "继续告警分支时先 get_incident_branch，快照过期或用户补充集群/时间时再 observe，"
    "带当前 revision，不要重复提交已知的集群资料。"
    "告警分支尚未建立且用户已给事件编号时，先用事件编号观察事实。集群或观测时间不明可以留空，观察后再决定是否需要追问。"
    "读取工具返回的 decision；已记录就直接使用，待选择时按 next_step 和 revision 调用 choose_incident_step。"
    "仅追问 required_fields。"
    "快照核查结果与人工 SRE 复核结论分别说明。guide_verification 和查看进展用返回链接，由用户确认提交。"
)


class StepConflict(incidents.Conflict):
    def __init__(self, state):
        super().__init__("该步骤不符合当前现场证据；按返回的 next_step 继续")
        self.state = state


def init_schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS mixed_incident_branches (
        tenant_id TEXT NOT NULL, owner_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
        incident_id TEXT NOT NULL, cluster_code TEXT, observed_at TEXT, revision INTEGER NOT NULL,
        upstream TEXT NOT NULL, facts TEXT NOT NULL, decision TEXT,
        PRIMARY KEY(tenant_id, owner_id, conversation_id))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS mixed_incident_events (
        id INTEGER PRIMARY KEY, tenant_id TEXT NOT NULL, owner_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
        revision INTEGER NOT NULL, request_id TEXT NOT NULL, action TEXT NOT NULL, upstream TEXT NOT NULL)""")


def _scope(user, sid):
    if not user.tenant_id or not user.username or not sid:
        raise incidents.Conflict("缺少已认证的会话")
    return user.tenant_id, user.username, sid


def _read(conn, scope):
    row = conn.execute(
        """SELECT incident_id, cluster_code, observed_at, revision, upstream, facts, decision
        FROM mixed_incident_branches WHERE tenant_id=? AND owner_id=? AND conversation_id=?""",
        scope,
    ).fetchone()
    if not row:
        return None
    return dict(row, upstream=json.loads(row["upstream"]), facts=json.loads(row["facts"]))


def _view(row, *, stale=False):
    query = {"incident": row["incident_id"]}
    if row["cluster_code"] and row["observed_at"]:
        query.update(cluster=row["cluster_code"], observed=row["observed_at"])
    return dict(
        row,
        facts=None if stale else row["facts"],
        decision=None if stale else row["decision"],
        needs_recheck=stale,
        help_url="/incident-center?" + urlencode(query),
    )


def get(user, sid):
    scope = _scope(user, sid)
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN")
        row = _read(conn, scope)
        if row:
            _, _, version = incidents.workflow_source(conn, user, row["incident_id"])
            return _view(row, stale=version != row["upstream"])
        return None


def observe(
    user,
    sid,
    incident_id,
    *,
    cluster_code=None,
    observed_at=None,
    expected_revision=None,
    request_id="",
):
    scope = _scope(user, sid)
    incident_id = incident_id.strip().upper()
    cluster_code = cluster_code.strip().upper() if cluster_code else None
    if not 1 <= len(incident_id) <= 64 or (
        cluster_code and not re.fullmatch(r"[A-Z0-9_-]{1,32}", cluster_code)
    ):
        raise ValueError("请核对告警事件编号或集群可用区编号")
    if observed_at is not None:
        observed_at = parse_aware_datetime(observed_at).astimezone(timezone.utc).isoformat()
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN IMMEDIATE")
        if tickets.conversation_closed(conn, *scope):
            raise incidents.Conflict("会话已关闭")
        old = _read(conn, scope)
        if old and old["incident_id"] != incident_id:
            raise incidents.Conflict("当前告警核查分支已绑定其他事件")
        if old:
            cluster_code = cluster_code or old["cluster_code"]
            observed_at = observed_at or old["observed_at"]
        revision = old["revision"] if old else 0
        changed = old and (cluster_code, observed_at) != (old["cluster_code"], old["observed_at"])
        if (expected_revision is not None and expected_revision != revision) or (
            changed and expected_revision is None
        ):
            raise incidents.Conflict("告警分支版本已变化，请先读取当前状态")
        incident, case, version = incidents.workflow_source(conn, user, incident_id)
        if old and not changed and version == old["upstream"]:
            if old["decision"] is None and route(old["facts"]) == "explain":
                _save_decision(conn, scope, old, "explain", request_id)
            return _view(old)
        if case:
            facts = {
                "reason_code": case["assessment"]["reason_code"],
                "case_status": case["status"],
                "case_id": case["id"],
                "case_outcome": case["outcome"],
            }
        else:
            facts = incidents.observe_for_plan(
                conn,
                user,
                incident,
                cluster_code,
                parse_aware_datetime(observed_at) if observed_at else None,
            )
            facts["missing"] = [
                field
                for field, value in (("cluster_code", cluster_code), ("observed_at", observed_at))
                if not value
            ]
        decision = "explain" if route(facts) == "explain" else None
        row = dict(
            incident_id=incident_id,
            cluster_code=cluster_code,
            observed_at=observed_at,
            revision=revision + 1,
            upstream=version,
            facts=facts,
            decision=decision,
        )
        conn.execute(
            """INSERT INTO mixed_incident_branches
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, owner_id, conversation_id) DO UPDATE SET
            cluster_code=excluded.cluster_code, observed_at=excluded.observed_at,
            revision=excluded.revision, upstream=excluded.upstream,
            facts=excluded.facts, decision=excluded.decision""",
            (
                *scope,
                incident_id,
                cluster_code,
                observed_at,
                row["revision"],
                json.dumps(version),
                json.dumps(facts),
                decision,
            ),
        )
        _event(conn, scope, row, request_id, "observe")
        if decision:
            _event(conn, scope, row, request_id, decision)
        return _view(row)


def route(facts):
    """Allow a step only when the current incident facts satisfy its prerequisites."""
    if facts.get("case_status"):
        return "report_review" if facts["case_status"] == "resolved" else "wait_review"
    if facts["reason_code"] in {"matching_recovery", "window_expired"}:
        return "explain"
    if facts["missing"]:
        return "ask_cluster"
    return "guide_verification" if facts["cluster_step"] == "submit_verification" else "explain"


def agent_view(state):
    """Expose business facts and required inputs without internal storage counters."""
    view = {
        key: state[key]
        for key in (
            "incident_id",
            "revision",
            "decision",
            "needs_recheck",
            "help_url",
            "cluster_code",
            "observed_at",
        )
    }
    if state["needs_recheck"]:
        return dict(view, next_step="observe", required_fields=[])
    facts = state["facts"]
    step = route(facts)
    reason = facts["reason_code"]
    view.update(
        next_step=step,
        required_fields=facts["missing"] if step == "ask_cluster" else [],
        reason_code=reason,
    )
    if facts.get("cluster_step"):
        view["cluster_step"] = facts["cluster_step"]
    if reason == "matching_recovery":
        view["snapshot_finding"] = "监控快照与 CMDB 部署流水吻合，当前显示已自愈恢复，无需补充可用区资料。"
    elif reason == "window_expired":
        view["snapshot_finding"] = "应急核查时间窗已过期。"
    if facts.get("case_status"):
        view.update(
            case_status=facts["case_status"],
            case_id=facts["case_id"],
            case_outcome=facts["case_outcome"],
        )
        if facts["case_outcome"] == "eligible_to_rollback":
            view["operator_next_action"] = "请联系值班 SRE 或提交对应服务回滚单。链接用于查看复核结论；目前尚未执行回滚。"
    return view


def choose(user, sid, expected_revision, action, *, request_id=""):
    scope = _scope(user, sid)
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = _read(conn, scope)
        if tickets.conversation_closed(conn, *scope) or not row or row["revision"] != expected_revision:
            raise incidents.Conflict("告警分支版本已变化，请先读取当前状态")
        _, _, version = incidents.workflow_source(conn, user, row["incident_id"])
        if version != row["upstream"]:
            raise incidents.Conflict("现场快照或核验状态已更新，请重新观察告警分支")
        if action != route(row["facts"]):
            raise StepConflict(agent_view(_view(row)))
        if row["decision"] is None:
            _save_decision(conn, scope, row, action, request_id)
        return _view(row)


def _save_decision(conn, scope, row, action, request_id):
    row.update(decision=action, revision=row["revision"] + 1)
    conn.execute(
        """UPDATE mixed_incident_branches SET decision=?, revision=?
        WHERE tenant_id=? AND owner_id=? AND conversation_id=?""",
        (action, row["revision"], *scope),
    )
    _event(conn, scope, row, request_id, action)


def _event(conn, scope, row, request_id, action):
    conn.execute(
        """INSERT INTO mixed_incident_events
        (tenant_id, owner_id, conversation_id, revision, request_id, action, upstream)
        VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (*scope, row["revision"], request_id, action, json.dumps(row["upstream"])),
    )
