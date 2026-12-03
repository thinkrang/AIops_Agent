"""Business tools shared by the main Agent and the offline mixed-task replay."""
from __future__ import annotations

import logging
import json
import sqlite3
from typing import Literal

from langchain.tools import tool
from langchain_core.runnables import RunnableConfig

from auth import User
import change_service
import change_tasks
import mixed_incident
import plan_store
import services
import snapshot_verify
import tool_result


def _user_from_config(config: RunnableConfig) -> User:
    configurable = config.get("configurable") or {}
    return User(
        username=str(configurable.get("user_id") or ""),
        display_name=str(configurable.get("display_name") or ""),
        tenant_id=str(configurable.get("tenant") or ""),
        roles=frozenset(configurable.get("roles") or []),
    )


@tool
def get_service_info(service_id: str, config: RunnableConfig) -> str:
    """查询当前登录用户所属业务线的服务元数据与变更资格，不执行任何写操作。

    返回 JSON 信封：ok=true 时含服务字段；ok=false 时看 code——
    not_found 表示确定没有或无权访问，应核对服务 ID 而不是重试；
    transient 表示 CMDB 暂时不可用，可以重试一次。
    """
    try:
        user = _user_from_config(config)
        svc = services.get_service(user, service_id.strip().upper())
        return tool_result.service_snapshot(svc, services.change_policy(svc))
    except Exception as exc:  # noqa: BLE001
        logging.warning("服务查询失败 service=%s", service_id, exc_info=True)
        return tool_result.service_lookup_failure(exc)


@tool
def get_incident_branch(config: RunnableConfig) -> str:
    """读告警核查分支和证据版本。not_started 时可从用户已给的事件编号开始观察；needs_recheck 时旧结论失效。"""
    cfg = config["configurable"]
    try:
        state = mixed_incident.get(_user_from_config(config), str(cfg["thread_id"]))
        return json.dumps(
            mixed_incident.agent_view(state)
            if state is not None
            else {
                "status": "not_started",
                "hint": "已有告警编号就调用 observe_incident_branch，未知集群或观测时间留空",
            },
            ensure_ascii=False,
        )
    except snapshot_verify.NotFound as exc:
        return tool_result.fail(tool_result.NOT_FOUND, str(exc))


@tool
def observe_incident_branch(
    incident_id: str,
    config: RunnableConfig,
    cluster_code: str | None = None,
    observed_at: str | None = None,
    expected_revision: int | None = None,
) -> str:
    """观察本人告警分支的监控/CMDB 现场证据或补充集群信息。时间须带时区，缺失时留空。已有分支用其 revision。"""
    cfg = config["configurable"]
    try:
        result = mixed_incident.observe(
            _user_from_config(config),
            str(cfg["thread_id"]),
            incident_id,
            cluster_code=cluster_code,
            observed_at=observed_at,
            expected_revision=expected_revision,
            request_id=str(cfg.get("turn_id") or ""),
        )
        return json.dumps(mixed_incident.agent_view(result), ensure_ascii=False)
    except snapshot_verify.NotFound as exc:
        return tool_result.fail(tool_result.NOT_FOUND, str(exc))
    except snapshot_verify.Conflict as exc:
        return tool_result.fail(tool_result.CONFLICT, str(exc))
    except ValueError:
        return tool_result.fail(
            tool_result.INVALID_ARGS, "请核对告警事件编号、可用区编号与带时区的观测时间"
        )


@tool
def choose_incident_step(
    action: Literal["ask_cluster", "guide_verification", "explain", "wait_review", "report_review"],
    expected_revision: int,
    config: RunnableConfig,
) -> str:
    """根据当前告警分支事实选择下一步，服务器校验证据和版本。只记录建议，核验单由用户在页面确认提交。"""
    cfg = config["configurable"]
    try:
        result = mixed_incident.choose(
            _user_from_config(config),
            str(cfg["thread_id"]),
            expected_revision,
            action,
            request_id=str(cfg.get("turn_id") or ""),
        )
        return json.dumps(mixed_incident.agent_view(result), ensure_ascii=False)
    except mixed_incident.StepConflict as exc:
        return tool_result.fail(tool_result.CONFLICT, str(exc), **exc.state)
    except snapshot_verify.NotFound as exc:
        return tool_result.fail(tool_result.NOT_FOUND, str(exc))
    except snapshot_verify.Conflict as exc:
        return tool_result.fail(tool_result.CONFLICT, str(exc))


@tool
def get_change_task(config: RunnableConfig) -> str:
    """读取当前会话的服务变更任务、版本、缺失信息和审批/执行状态。"""
    return json.dumps(
        change_tasks.get(_user_from_config(config), str(config["configurable"]["thread_id"])),
        ensure_ascii=False,
    )


@tool
def update_change_task(
    expected_revision: int,
    config: RunnableConfig,
    service_id: str | None = None,
    action_type: Literal["rollback", "scale_out", "traffic_shift", "jit_db_read"] | None = None,
    reason: str | None = None,
    intent: str | None = None,
    cancel: bool = False,
) -> str:
    """登记用户明确提供的变更信息；intent 为 consult 或 apply。

    先读取任务版本。换服务会清空未重新提供的原因，并撤销原待审批。
    仅咨询必须用 consult；明确申请才用 apply。取消用 cancel=true。
    插话查询知识库等不修改此任务。不确定用户是否改口时先追问。
    """
    if plan_store.get(_user_from_config(config), str(config["configurable"]["thread_id"])):
        return tool_result.fail(
            tool_result.CONFLICT, "本会话有多服务编排计划，请用 edit_change_plan_task 指定任务"
        )
    try:
        task = change_tasks.update(
            _user_from_config(config),
            str(config["configurable"]["thread_id"]),
            expected_revision=expected_revision,
            service_id=service_id,
            action_type=action_type,
            reason=reason,
            intent=intent,
            cancel=cancel,
            source="chat",
            turn_id=str(config.get("configurable", {}).get("turn_id") or ""),
        )
        return json.dumps(task, ensure_ascii=False)
    except (change_tasks.TaskConflict, services.ServiceNotFound) as exc:
        return json.dumps({"error": str(exc), "retry": "重新读取任务，向用户核实"}, ensure_ascii=False)


@tool
def submit_change_request(
    service_id: str,
    reason: str,
    task_revision: int,
    config: RunnableConfig,
    action_type: Literal["rollback", "scale_out", "traffic_shift", "jit_db_read"] = "rollback",
) -> str:
    """提交当前版本的线上变更或临时提权申请，返回待审批工单。不会直接执行变更。

    信息齐全且用户明确要求申请才调用。待审批时仍可继续聊天、补充或撤回。
    """
    user = _user_from_config(config)
    tid = str(config["configurable"]["thread_id"])
    if plan_store.get(user, tid):
        return tool_result.fail(
            tool_result.CONFLICT, "本会话有多服务编排计划，请用 edit_change_plan_task 指定任务"
        )
    try:
        if not change_tasks.get(user, tid)["revision"]:
            raise change_tasks.TaskConflict("请先登记变更任务并明确申请意图")
        ticket, _ = change_service.prepare_ticket(
            user,
            thread_id=tid,
            service_id=service_id,
            action_type=action_type,
            reason=reason,
            task_revision=task_revision,
            approval_protocol="detached",
        )
        return json.dumps(
            {
                "approval_id": ticket["id"],
                "status": ticket["status"],
                "service_id": ticket["service_id"],
                "action_type": ticket["action_type"],
                "blast_radius": ticket["blast_radius"],
                "required_role": ticket["required_role"],
                "task_revision": task_revision,
            },
            ensure_ascii=False,
        )
    except (change_tasks.TaskConflict, services.ServiceNotFound, services.ChangeDenied) as exc:
        return json.dumps({"error": str(exc), "submitted": False}, ensure_ascii=False)


@tool
def request_service_change(
    service_id: str,
    reason: str,
    config: RunnableConfig,
    action_type: Literal["rollback", "scale_out", "traffic_shift", "jit_db_read"] = "rollback",
    expected_revision: int | None = None,
) -> str:
    """用户明确要求申请单服务线上变更或临时提权，且服务 ID 和原因齐全时调用。

    服务端核验服务归属、资格和爆炸半径风险后创建待确认申请，不会批准或执行变更。
    已有任务改服务、改原因或重新提交时带当前 expected_revision；只咨询请查服务信息。
    """
    cfg = config["configurable"]
    try:
        ticket = change_service.request_service_change(
            _user_from_config(config),
            thread_id=str(cfg["thread_id"]),
            service_id=service_id,
            action_type=action_type,
            reason=reason,
            expected_revision=expected_revision,
            turn_id=str(cfg.get("turn_id") or ""),
        )
    except services.ServiceNotFound as exc:
        return tool_result.service_lookup_failure(exc)
    except services.ChangeDenied as exc:
        return tool_result.fail(tool_result.DENIED, str(exc))
    except change_tasks.TaskConflict as exc:
        return tool_result.fail(tool_result.CONFLICT, str(exc))
    except ValueError as exc:
        return tool_result.fail(tool_result.INVALID_ARGS, str(exc))
    except (sqlite3.Error, OSError):
        logging.exception("变更提交回执未能确认")
        return tool_result.fail(
            tool_result.OUTCOME_UNKNOWN, "先读取变更任务核实状态，本轮不要再次写入"
        )
    return tool_result.ok(
        ticket_id=ticket["id"],
        approval_id=ticket["id"],
        status=ticket["status"],
        service_id=ticket["service_id"],
        action_type=ticket["action_type"],
        blast_radius=ticket["blast_radius"],
        required_role=ticket["required_role"],
        task_revision=ticket["task_revision"],
        execution_ref=ticket["execution_ref"],
    )


@tool
def request_jit_access(
    service_id: str,
    reason: str,
    config: RunnableConfig,
    expected_revision: int | None = None,
) -> str:
    """为用户申请目标服务关联数据库的 30 分钟最小权限只读临时提权（JIT Access）待审批单。"""
    return request_service_change.func(
        service_id=service_id,
        reason=reason,
        config=config,
        action_type="jit_db_read",
        expected_revision=expected_revision,
    )
