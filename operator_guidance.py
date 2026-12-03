"""Operator actions projected from authenticated workflow state."""

import mixed_incident

REPLY_INSTRUCTIONS = (
    "服务变更和告警快照分别说明当前状态与下一步。低风险变更由本人确认时只需要本人确认，"
    "不要再加主管环节；高风险变更就告知等待 SRE/主管审批；只有 executed 才表示变更已生效。"
    "告警快照待复核只引导查看进展。复核支持回滚时引导发起服务回滚，工作台链接只查看结论，"
    "当前尚未执行回滚；不要让用户用无关服务的确认卡替代当前告警处置。"
)


def project(change_task, change_plan, incident_branch, pending_actions=()):
    steps = []
    tasks = [change_task] + [branch["state"] for branch in (change_plan or {}).get("tasks", [])]
    by_scope = {task["thread_id"]: task for task in tasks if task and task.get("thread_id")}
    for action in pending_actions:
        service_id = (action.get("args") or {}).get("service_id")
        approval_id = action.get("approval_id")
        role = (action.get("risk") or {}).get("required_role")
        if (
            action.get("name") != "create_change_request"
            or action.get("blocked_reason")
            or not service_id
            or not approval_id
            or role not in {"operator", "approver"}
        ):
            continue
        task = by_scope.get(action.get("scope_thread_id"))
        if task and (task.get("ticket_id") != approval_id or task["status"] != "pending_approval"):
            continue
        if role == "operator":
            steps.append(
                dict(
                    kind="change",
                    code="change_operator_confirm",
                    entity_id=service_id,
                    text="核对服务标识、动作与原因，然后由你在变更确认卡片上确认执行。",
                    approval_id=approval_id,
                )
            )
        else:
            steps.append(
                dict(
                    kind="change",
                    code="change_await_approver",
                    entity_id=service_id,
                    text="高风险变更单已提交，等待 SRE/主管审批。",
                )
            )

    for task in tasks:
        if not task or not task.get("service_id"):
            continue
        terminal = {
            "approved": ("change_processing", "变更已获批准，正在执行中。"),
            "executing": ("change_processing", "变更执行中。"),
            "executed": ("change_executed", "变更已执行生效，可查看执行流水号。"),
            "cancelled": ("change_withdrawn", "变更申请已撤回。"),
            "rejected": ("change_rejected", "本次变更申请未获批准。"),
            "failed": ("change_failed", "本次变更执行未完成，请联系值班 SRE 核实。"),
        }.get(task["status"])
        if terminal:
            code, message = terminal
            steps.append(
                dict(kind="change", code=code, entity_id=task["service_id"], text=message)
            )

    if incident_branch:
        steps.append(_incident_step(incident_branch))
    return steps


def _incident_step(branch):
    step = dict(kind="incident", entity_id=branch["incident_id"])
    if branch["needs_recheck"]:
        return dict(
            step,
            code="incident_recheck",
            text="告警监控或 CMDB 现场证据已更新，请重新查看当前结果。",
            href=branch["help_url"],
            link_label="重新查看",
        )
    facts = branch["facts"]
    action = mixed_incident.route(facts)
    if action == "ask_cluster":
        labels = {"cluster_code": "可用区编号", "observed_at": "观测时间"}
        fields = "和".join(labels[field] for field in facts["missing"])
        return dict(
            step,
            code="incident_supply_cluster",
            text=f"请补充{fields}，以便核查现场恢复状态。",
        )
    if action == "guide_verification":
        return dict(
            step,
            code="incident_submit_verification",
            text="请在应急核验台核对双边现场记录并提交核验单。",
            href=branch["help_url"],
            link_label="核对并提交核验",
        )
    if action == "wait_review":
        return dict(
            step,
            code="incident_wait_review",
            text="应急核验单已提交，等待 SRE 人工复核。",
            href=branch["help_url"],
            link_label="查看核验进展",
        )
    if action == "report_review":
        if facts.get("case_outcome") == "eligible_to_rollback":
            return dict(
                step,
                code="incident_trigger_rollback",
                text="复核支持执行紧急回滚，目前尚未回滚。请提交对应服务回滚单。",
                href=branch["help_url"],
                link_label="查看复核结论",
            )
        return dict(
            step,
            code="incident_view_resolution",
            text="人工复核已完成，可查看结论。",
            href=branch["help_url"],
            link_label="查看复核结论",
        )
    return dict(
        step,
        code="incident_explain",
        text="告警快照核查已完成，可查看详情。",
        href=branch["help_url"],
        link_label="查看核查结果",
    )
