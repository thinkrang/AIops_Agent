"""Server-side change & JIT access workflow.

The LLM may propose ``submit_change_request(service_id, reason)``, but it cannot
create authority by writing those values into a tool call. This module binds an
approval to the authenticated actor, tenant, thread and canonical action
payload, then executes it through an idempotent deployment/IAM gateway.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass

import risk
import services
import tickets
from auth import User


class ApprovalRequired(PermissionError):
    pass


class ApprovalForbidden(PermissionError):
    """当前操作者无权批准这次线上变更（爆炸半径分级或四眼原则）。"""


class WorkflowConflict(RuntimeError):
    pass


@dataclass(frozen=True)
class ApprovalDecision:
    ticket: dict
    status: str


SINGLE_CHANGE_INSTRUCTIONS = (
    "单服务变更/提权：用户明确要求提交线上变更或临时提权，并已给出服务 ID 与原因时，直接调用 request_service_change。"
    "这个工具在服务端核实服务归属、变更资格与爆炸半径风险，再提交待确认申请。"
    "缺少字段时追问；补充已登记的申请时可从当前任务读取已有字段，不要猜。"
    "只咨询影响或资格用只读查询；询问 SOP 规范用 Runbook 知识库。"
    "改服务或原因时核实用户意图，明确要求重新提交后带当前 expected_revision 调用；"
    "未明确重提时只更新任务。明确取消用 withdraw_change_request，插话不修改任务。"
    "遇到版本冲突先读当前任务。以工具和工单返回的实际结果为准。"
)


def _normalize_reason(reason: str) -> str:
    return " ".join((reason or "").strip().split())


def action_payload_hash(
    *,
    user: User,
    thread_id: str,
    service_id: str,
    blast_radius: int,
    reason: str,
    action_type: str = "rollback",
) -> str:
    payload = {
        "tenant_id": user.tenant_id,
        "requester_id": user.username,
        "thread_id": thread_id,
        "service_id": service_id.strip().upper(),
        "action_type": action_type.strip().lower(),
        "blast_radius": int(blast_radius),
        "reason": _normalize_reason(reason),
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _payload_for(
    user: User,
    *,
    thread_id: str,
    service_id: str,
    reason: str,
    action_type: str = "rollback",
) -> tuple[dict, dict, str]:
    service = services.get_service(user, service_id.strip().upper())
    decision = services.change_policy(service, action_type=action_type)
    payload_hash = action_payload_hash(
        user=user,
        thread_id=thread_id,
        service_id=service["service_id"],
        blast_radius=int(service["blast_radius"]),
        reason=reason,
        action_type=action_type,
    )
    return service, decision, payload_hash


def prepare_ticket(
    user: User,
    *,
    thread_id: str,
    service_id: str,
    reason: str,
    action_type: str = "rollback",
    task_revision: int | None = None,
    approval_protocol: str = "legacy",
    _conn=None,
) -> tuple[dict, dict]:
    """Create the pending approval record before returning an interrupt."""
    import db
    from change_tasks import guard_action

    sid_norm = service_id.strip().upper()
    action_norm = action_type.strip().lower()
    with (nullcontext(_conn) if _conn is not None else db.session(tickets.DB_PATH)) as conn:
        guard_action(
            conn,
            tenant_id=user.tenant_id,
            requester_id=user.username,
            thread_id=thread_id,
            service_id=sid_norm,
            action_type=action_norm,
            reason=reason,
            task_revision=task_revision,
        )
    service, decision, payload_hash = _payload_for(
        user,
        thread_id=thread_id,
        service_id=sid_norm,
        reason=reason,
        action_type=action_norm,
    )
    if not decision["eligible"]:
        raise services.ChangeDenied(decision["reason"])

    recent = tickets.count_recent_executed(
        tenant_id=user.tenant_id,
        requester_id=user.username,
        hours=risk.RECENT_WINDOW_HOURS,
        _conn=_conn,
    )
    assessment = risk.assess(
        service,
        decision,
        action_type=action_norm,
        reason=reason,
        recent_executed=recent,
    )

    ticket = tickets.create_ticket(
        thread_id=thread_id,
        service_id=service["service_id"],
        action_type=action_norm,
        reason=_normalize_reason(reason),
        operator=user.username,
        tenant_id=user.tenant_id,
        requester_id=user.username,
        payload_hash=payload_hash,
        blast_radius=int(service["blast_radius"]),
        risk_tier=assessment.tier,
        risk_reasons=json.dumps(list(assessment.reasons), ensure_ascii=False),
        required_role=assessment.required_role,
        rule_version=assessment.rule_version,
        task_revision=task_revision,
        approval_protocol=approval_protocol,
        _conn=_conn,
    )
    return ticket, service


def request_service_change(
    user: User,
    *,
    thread_id: str,
    service_id: str,
    reason: str,
    action_type: str = "rollback",
    expected_revision: int | None = None,
    turn_id: str = "",
) -> dict:
    """Persist the task and its pending approval in one transaction."""
    import change_tasks
    import db
    import plan_store

    service_id = service_id.strip().upper()
    action_type = action_type.strip().lower()
    reason = _normalize_reason(reason)
    if not service_id or len(service_id) > 64 or not reason or len(reason) > 500:
        raise ValueError("需要有效的服务标识和变更原因")
    if action_type not in services.VALID_ACTION_TYPES:
        raise ValueError(f"不支持的变更类型：{action_type}")
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("BEGIN IMMEDIATE")
        if plan_store.get(user, thread_id, _conn=conn):
            raise change_tasks.TaskConflict("会话已有多服务编排计划，请指定对应的计划任务")
        if tickets.conversation_closed(conn, user.tenant_id, user.username, thread_id):
            raise change_tasks.TaskConflict("会话已关闭，不能提交新的变更申请")

        task = change_tasks.get(user, thread_id, _conn=conn)
        revision = task["revision"]
        same_payload = (
            task["service_id"],
            task.get("action_type", "rollback"),
            task["reason"],
        ) == (service_id, action_type, reason)
        if (
            same_payload
            and expected_revision in (None, revision, revision - 1)
            and task["status"] in {"pending_approval", "approved", "executing", "executed"}
        ):
            row = conn.execute(
                "SELECT * FROM change_tickets WHERE id=?", (task["ticket_id"],)
            ).fetchone()
            return dict(row)
        if expected_revision is not None and expected_revision != revision:
            raise change_tasks.TaskConflict("任务版本已变化，请重新读取并确认")
        replacing = (
            (task["service_id"] and task["service_id"] != service_id)
            or (task["reason"] and task["reason"] != reason)
            or (task.get("action_type", "rollback") != action_type and bool(task["service_id"]))
        )
        reopening = task["status"] in {"cancelled", "rejected", "failed"}
        if (replacing or reopening) and expected_revision is None:
            raise change_tasks.TaskConflict("修改或重新提交前请读取任务并提供当前版本")
        task = change_tasks.update(
            user,
            thread_id,
            expected_revision=revision,
            service_id=service_id,
            action_type=action_type,
            reason=reason,
            intent="apply",
            source="chat",
            turn_id=turn_id,
            _conn=conn,
        )
        ticket, _ = prepare_ticket(
            user,
            thread_id=thread_id,
            service_id=service_id,
            action_type=action_type,
            reason=reason,
            task_revision=task["revision"],
            approval_protocol="detached",
            _conn=conn,
        )
        return ticket


def find_pending_for_action(
    user: User,
    *,
    thread_id: str,
    service_id: str,
    reason: str,
    action_type: str = "rollback",
) -> tuple[dict, dict] | None:
    try:
        service, _, payload_hash = _payload_for(
            user,
            thread_id=thread_id,
            service_id=service_id,
            reason=reason,
            action_type=action_type,
        )
    except services.ServiceNotFound:
        return None
    ticket = tickets.find_pending_for_action(
        thread_id,
        tenant_id=user.tenant_id,
        requester_id=user.username,
        service_id=service["service_id"],
        payload_hash=payload_hash,
    )
    return (ticket, service) if ticket else None


def find_action_ticket(
    user: User,
    *,
    thread_id: str,
    service_id: str,
    reason: str,
    action_type: str = "rollback",
) -> tuple[dict, dict] | None:
    try:
        service, _, payload_hash = _payload_for(
            user,
            thread_id=thread_id,
            service_id=service_id,
            reason=reason,
            action_type=action_type,
        )
    except services.ServiceNotFound:
        return None
    ticket = tickets.find_action_ticket(
        thread_id,
        tenant_id=user.tenant_id,
        requester_id=user.username,
        service_id=service["service_id"],
        payload_hash=payload_hash,
    )
    return (ticket, service) if ticket else None


def _risk_reasons(ticket: dict) -> list[str]:
    try:
        value = json.loads(ticket.get("risk_reasons") or "[]")
    except (TypeError, ValueError):
        return []
    return [str(x) for x in value] if isinstance(value, list) else []


def decide(
    user: User,
    *,
    approval_id: str,
    decision: str,
    thread_id: str | None = None,
    message: str | None = None,
) -> ApprovalDecision:
    """提交审批结果（支持本人低危自确认/撤回，以及高危四眼原则复核）。"""
    if decision not in {"approve", "reject"}:
        raise ValueError("decision 必须是 approve 或 reject")

    ticket = tickets.get_ticket(
        approval_id, tenant_id=user.tenant_id, requester_id=user.username
    )
    is_requester = ticket is not None

    if ticket is None and user.has_role(risk.ROLE_APPROVER):
        ticket = tickets.get_ticket(approval_id, tenant_id=user.tenant_id)

    if ticket is None:
        raise services.ServiceNotFound("审批记录不存在，或不属于当前账号与会话")

    if is_requester and thread_id and ticket["thread_id"] != thread_id:
        raise services.ServiceNotFound("审批记录不存在，或不属于当前账号与会话")

    needs_manager = (
        ticket.get("required_role") or risk.ROLE_OPERATOR
    ) == risk.ROLE_APPROVER

    if decision == "reject" and is_requester:
        pass
    elif needs_manager:
        if not user.has_role(risk.ROLE_APPROVER):
            detail = "；".join(_risk_reasons(ticket)) or "风险等级为高"
            raise ApprovalForbidden(f"该高风险变更需要主管/SRE 审批（{detail}）")
        if is_requester:
            raise ApprovalForbidden(
                "高风险变更不能由发起人自己批准，需另一位 SRE/主管审批（四眼原则）"
            )
    elif not is_requester:
        raise ApprovalForbidden("无权处理他人发起的低风险变更")

    if ticket["status"] != tickets.PENDING:
        raise WorkflowConflict("审批记录已经处理，不能重复提交")

    scope: dict = {"tenant_id": user.tenant_id}
    if is_requester:
        scope["requester_id"] = user.username

    if decision == "approve":
        ok = tickets.approve_ticket(approval_id, operator=user.username, **scope)
        target_status = tickets.APPROVED
    else:
        ok = tickets.reject_ticket(
            approval_id,
            reason=(
                message
                or ("发起人撤回本次变更" if is_requester else "审批人拒绝本次变更")
            ),
            operator=user.username,
            **scope,
        )
        target_status = tickets.REJECTED

    if not ok:
        raise WorkflowConflict("审批状态已变化，请刷新后重试")

    refreshed = tickets.get_ticket(approval_id, **scope)
    if refreshed is None:
        raise WorkflowConflict("审批记录在状态迁移后消失")
    return ApprovalDecision(ticket=refreshed, status=target_status)


def execute_for_ticket(ticket: dict) -> dict:
    requester = User(
        username=ticket["requester_id"],
        display_name=ticket["requester_id"],
        tenant_id=ticket["tenant_id"],
        roles=frozenset({risk.ROLE_OPERATOR}),
    )
    return execute(
        requester,
        thread_id=ticket["thread_id"],
        service_id=ticket["service_id"],
        action_type=ticket.get("action_type") or "rollback",
        reason=ticket.get("reason") or "",
    )


def execute(
    user: User,
    *,
    thread_id: str,
    service_id: str,
    reason: str,
    action_type: str = "rollback",
    task_revision: int | None = None,
) -> dict:
    """Execute only an approved, exact action."""
    if task_revision is not None:
        import db
        from change_tasks import guard_action

        with db.session(tickets.DB_PATH) as conn:
            guard_action(
                conn,
                tenant_id=user.tenant_id,
                requester_id=user.username,
                thread_id=thread_id,
                service_id=service_id.strip().upper(),
                action_type=action_type.strip().lower(),
                reason=reason,
                task_revision=task_revision,
            )
    service, decision, payload_hash = _payload_for(
        user,
        thread_id=thread_id,
        service_id=service_id,
        reason=reason,
        action_type=action_type,
    )
    if not decision["eligible"] and decision["code"] != "already_executed":
        raise services.ChangeDenied(decision["reason"])

    ticket = tickets.acquire_execution(
        thread_id,
        tenant_id=user.tenant_id,
        requester_id=user.username,
        service_id=service["service_id"],
        payload_hash=payload_hash,
    )
    if ticket is None:
        existing = tickets.find_executed(
            service["service_id"],
            tenant_id=user.tenant_id,
            requester_id=user.username,
            action_type=action_type,
        )
        if existing:
            return existing
        raise ApprovalRequired("没有找到与该服务、影响范围和原因绑定的已批准工单")

    if ticket["status"] == tickets.EXECUTED:
        return ticket
    if ticket["status"] not in (tickets.EXECUTING,):
        raise ApprovalRequired("变更工单尚未批准")

    try:
        execution = services.execute_change(
            user=user,
            service_id=service["service_id"],
            blast_radius=int(ticket["blast_radius"]),
            idempotency_key=ticket["id"],
            action_type=ticket.get("action_type") or action_type,
        )
    except (services.ChangeDenied, services.ServiceNotFound) as exc:
        tickets.mark_failed(ticket["id"], str(exc))
        raise
    except Exception as exc:
        tickets.record_attempt(ticket["id"], str(exc))
        raise

    completed = tickets.mark_executed(
        ticket["id"],
        execution["execution_ref"],
        execution_id=execution["idempotency_key"],
    )
    current = tickets.get_ticket(ticket["id"])
    if current and current["status"] == tickets.EXECUTED:
        return current
    if not completed:
        raise WorkflowConflict("变更已执行，但工单状态更新失败，可安全重试对账")
    if current is None:
        raise WorkflowConflict("变更已执行，但工单记录不存在")
    return current


def reconcile_executing(
    user: User,
    *,
    thread_id: str,
    service_id: str,
    reason: str,
    action_type: str = "rollback",
) -> dict:
    return execute(
        user,
        thread_id=thread_id,
        service_id=service_id,
        reason=reason,
        action_type=action_type,
    )


def reconcile_ticket(ticket: dict) -> dict:
    if ticket["status"] not in (tickets.APPROVED, tickets.EXECUTING):
        raise WorkflowConflict(f"工单状态 {ticket['status']} 不属于可对账状态")
    user = User(
        username=ticket["requester_id"],
        display_name=ticket["requester_id"],
        tenant_id=ticket["tenant_id"],
        roles=frozenset({risk.ROLE_OPERATOR}),
    )
    return execute(
        user,
        thread_id=ticket["thread_id"],
        service_id=ticket["service_id"],
        action_type=ticket.get("action_type") or "rollback",
        reason=ticket["reason"] or "",
    )
