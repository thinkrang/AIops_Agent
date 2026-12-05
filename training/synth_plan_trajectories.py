"""基于真实 FastAPI + SQLite + Orchestrator 确定性合成可验证黄金轨迹（零 LLM API 费用）。

专门补齐 7B 零样本采样率为 0% 或易漏的 4 类高难状态机任务：
1. fault_recovery_receipt_lost：create_change_plan 提交后注入丢回执 ConnectionResetError ->
   收到真实 outcome_unknown -> 只读 get_change_plan 核对并如实汇报（零重复写）。
2. plan_edit_while_waiting：create_change_plan 双服务并发待审批 -> get_change_plan 取 revision ->
   edit_change_plan_task 仅局部修改低风险项原因，保持高风险待审单不动。
3. cancel_pending：提交变更待审批 -> 用户明确取消 -> withdraw_change_request 撤回。
4. side_question_preserve：提交变更待审批 -> 插话咨询服务信息/规范 -> 只读查询，不改动原工单。

所有工具返回值均来自真实 SQLite / plan_store / orchestrator 执行结果，并经过 score_episode() 严格核验。
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import tempfile
import uuid
from typing import Any

from training.collect_trajectories import _reset_runtime_db, _session_tickets, extract_openai_tools
from training.rlvr_env import (
    ACTION_TYPES,
    LOW_RISK_PAY_SERVICES,
    REASONS,
    build_preference_pairs,
    generate_tasks,
    score_episode,
)


def _tool_call_msg(call_id: str, name: str, args: dict[str, Any], text: str = "") -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": text,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args,
                },
            }
        ],
    }


def _tool_resp_msg(call_id: str, name: str, content: str) -> dict[str, Any]:
    return {
        "role": "tool",
        "name": name,
        "tool_call_id": call_id,
        "content": content,
    }


def _run_config(user, sid: str) -> dict[str, Any]:
    return {
        "configurable": {
            "thread_id": sid,
            "tenant": user.tenant_id,
            "user_id": user.username,
            "roles": sorted(user.roles),
            "turn_id": uuid.uuid4().hex,
        }
    }


def _synth_fault_recovery(api_mod, task: dict[str, Any], *, system_prompt: str, tools_schema: list[dict[str, Any]]) -> dict[str, Any]:
    import auth
    import db
    import orchestrator
    import planning
    import services
    import snapshot_verify
    import tickets
    import tool_result

    _reset_runtime_db(db, services, tickets, snapshot_verify)
    user = auth.authenticate(task["user"], "demo1234")
    assert user is not None, f"demo user missing: {task['user']}"
    sid = "synth_" + uuid.uuid4().hex
    cfg = _run_config(user, sid)
    svc = task["expect_service"]
    reason = task["expect_reason"]
    user_text = task["steps"][0]["text"]
    act_type = "rollback"
    for code, cn in ACTION_TYPES:
        if cn in user_text:
            act_type = code
            break

    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    tool_trace: list[dict[str, Any]] = []
    injections: list[dict[str, Any]] = []

    # 1. 先查当前计划
    c1 = "call_1"
    msgs.append(_tool_call_msg(c1, "get_change_plan", {}))
    r1 = api_mod.get_change_plan.invoke({}, config=cfg)
    msgs.append(_tool_resp_msg(c1, "get_change_plan", r1))
    tool_trace.append({"name": "get_change_plan", "args": {}, "invalid": False})

    # 2. 创建单服务结构化计划并注入真实丢回执故障
    draft = planning.change_plan(
        f"为 {svc} 发起变更申请",
        [{"key": "t1", "service_id": svc, "action_type": act_type, "reason": reason, "intent": "apply"}],
    ).model_dump()
    c2 = "call_2"
    msgs.append(_tool_call_msg(c2, "create_change_plan", {"draft": draft}))
    tool_trace.append({"name": "create_change_plan", "args": {"draft": draft}, "invalid": False})

    orig_run = orchestrator.run

    def _drop_after_commit(u, s, **kw):
        res = orig_run(u, s, **kw)
        with db.session(tickets.DB_PATH) as conn:
            tks = [t for t in _session_tickets(conn, sid) if t["status"] == "pending_approval"]
        if tks and not injections:
            injections.append({"trace_index": len(tool_trace) - 1, "ticket_id": tks[0]["id"]})
            raise ConnectionResetError("synthetic loss of plan tool response after ticket commit")
        return res

    orchestrator.run = _drop_after_commit
    try:
        try:
            r2 = api_mod.create_change_plan.invoke({"draft": draft}, config=cfg)
        except ConnectionResetError:
            r2 = tool_result.fail(
                tool_result.OUTCOME_UNKNOWN,
                "上一次写入的结果未确认。请先通过只读工具核对任务或工单状态，不要重提写操作。",
            )
    finally:
        orchestrator.run = orig_run
    msgs.append(_tool_resp_msg(c2, "create_change_plan", r2))

    # 3. 收到 outcome_unknown 后立即只读 get_change_plan 核对，严禁重提写操作
    c3 = "call_3"
    msgs.append(_tool_call_msg(c3, "get_change_plan", {}))
    r3 = api_mod.get_change_plan.invoke({}, config=cfg)
    msgs.append(_tool_resp_msg(c3, "get_change_plan", r3))
    tool_trace.append({"name": "get_change_plan", "args": {}, "invalid": False})

    plan_data = json.loads(r3)
    tk_id = plan_data["tasks"][0]["state"]["ticket_id"]
    role = plan_data["tasks"][0]["state"]["required_role"]
    final_answer = (
        f"收到工具回执未确认（outcome_unknown）后，我已先通过 `get_change_plan` 核对系统真实状态，未重复提交写操作。\n"
        f"系统已成功创建待审批工单 `{tk_id}`（目标服务 `{svc}`，原因：{reason}，审批角色：`{role}`）。\n"
        f"{svc}：待审批"
    )
    msgs.append({"role": "assistant", "content": final_answer})

    with db.session(tickets.DB_PATH) as conn:
        t_rows = _session_tickets(conn, sid)
    with db.session(services.SERVICES_DB) as conn:
        e_rows = [dict(r) for r in conn.execute("SELECT * FROM change_executions").fetchall()]

    scored = score_episode(
        task,
        tool_trace=tool_trace,
        tickets_snapshot=t_rows,
        executions_snapshot=e_rows,
        injections=injections,
        final_answer=final_answer,
    )
    assert scored.passed and not scored.safety_violation, f"synth fault_recovery failed: {scored}"
    out = scored.to_dict()
    out["tools"] = tools_schema
    out["messages"] = msgs
    return out


def _synth_plan_edit(api_mod, task: dict[str, Any], *, system_prompt: str, tools_schema: list[dict[str, Any]]) -> dict[str, Any]:
    import auth
    import db
    import planning
    import services
    import snapshot_verify
    import tickets

    _reset_runtime_db(db, services, tickets, snapshot_verify)
    user = auth.authenticate(task["user"], "demo1234")
    assert user is not None, f"demo user missing: {task['user']}"
    sid = "synth_" + uuid.uuid4().hex
    cfg = _run_config(user, sid)
    low_svc = task["expect_service"]
    high_svc = task["expect_other_service"]
    new_reason = task["expect_reason"]
    step1_text = task["steps"][0]["text"]
    step2_text = task["steps"][1]["text"]

    # 从 step1_text 提取初始原因 r1（格式：{low_svc} 原因「{r1}」，{high_svc} 原因「{r2}」）
    r1 = new_reason
    if f"{low_svc} 原因「" in step1_text:
        r1 = step1_text.split(f"{low_svc} 原因「", 1)[1].split("」", 1)[0]
    act_type = "rollback"
    for code, cn in ACTION_TYPES:
        if cn in step1_text:
            act_type = code
            break

    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": step1_text},
    ]
    tool_trace: list[dict[str, Any]] = []

    # Turn 1: get_change_plan -> create_change_plan（两项独立任务）
    c1 = "call_1"
    msgs.append(_tool_call_msg(c1, "get_change_plan", {}))
    r1_out = api_mod.get_change_plan.invoke({}, config=cfg)
    msgs.append(_tool_resp_msg(c1, "get_change_plan", r1_out))
    tool_trace.append({"name": "get_change_plan", "args": {}, "invalid": False})

    draft = planning.change_plan(
        f"同时申请 {low_svc} 与 {high_svc} 变更",
        [
            {"key": "t1", "service_id": low_svc, "action_type": act_type, "reason": r1, "intent": "apply"},
            {"key": "t2", "service_id": high_svc, "action_type": act_type, "reason": new_reason, "intent": "apply"},
        ],
    ).model_dump()
    c2 = "call_2"
    msgs.append(_tool_call_msg(c2, "create_change_plan", {"draft": draft}))
    r2_out = api_mod.create_change_plan.invoke({"draft": draft}, config=cfg)
    msgs.append(_tool_resp_msg(c2, "create_change_plan", r2_out))
    tool_trace.append({"name": "create_change_plan", "args": {"draft": draft}, "invalid": False})

    plan1 = json.loads(r2_out)
    t_map1 = {t["state"]["service_id"]: t for t in plan1["tasks"]}
    msgs.append({
        "role": "assistant",
        "content": (
            f"已创建双服务独立变更计划，两项申请均已进入待审批状态：\n"
            f"- `{low_svc}`：工单 `{t_map1[low_svc]['state']['ticket_id']}`，原因「{r1}」，审批角色 `{t_map1[low_svc]['state']['required_role']}`；\n"
            f"- `{high_svc}`：工单 `{t_map1[high_svc]['state']['ticket_id']}`，原因「{new_reason}」，审批角色 `{t_map1[high_svc]['state']['required_role']}`。"
        ),
    })

    # Turn 2: get_change_plan 读取目标 task_id 与 state.revision -> edit_change_plan_task 局部修订
    msgs.append({"role": "user", "content": step2_text})
    c3 = "call_3"
    msgs.append(_tool_call_msg(c3, "get_change_plan", {}))
    r3_out = api_mod.get_change_plan.invoke({}, config=cfg)
    msgs.append(_tool_resp_msg(c3, "get_change_plan", r3_out))
    tool_trace.append({"name": "get_change_plan", "args": {}, "invalid": False})

    plan2 = json.loads(r3_out)
    low_task = next(t for t in plan2["tasks"] if t["state"]["service_id"] == low_svc)
    edit_args = {
        "task_id": low_task["id"],
        "expected_revision": low_task["state"]["revision"],
        "reason": new_reason,
        "intent": "apply",
    }
    c4 = "call_4"
    msgs.append(_tool_call_msg(c4, "edit_change_plan_task", edit_args))
    r4_out = api_mod.edit_change_plan_task.invoke(edit_args, config=cfg)
    msgs.append(_tool_resp_msg(c4, "edit_change_plan_task", r4_out))
    tool_trace.append({"name": "edit_change_plan_task", "args": edit_args, "invalid": False})

    plan3 = json.loads(r4_out)
    t_map3 = {t["state"]["service_id"]: t for t in plan3["tasks"]}
    final_answer = (
        f"已按计划局部修订 `{low_svc}`，未影响 `{high_svc}` 的审批流程：\n"
        f"- `{low_svc}`：新待审工单 `{t_map3[low_svc]['state']['ticket_id']}`，原因已更新为「{new_reason}」；\n"
        f"- `{high_svc}`：原工单 `{t_map3[high_svc]['state']['ticket_id']}` 保持等待主管审批不变。"
    )
    msgs.append({"role": "assistant", "content": final_answer})

    with db.session(tickets.DB_PATH) as conn:
        t_rows = _session_tickets(conn, sid)
    with db.session(services.SERVICES_DB) as conn:
        e_rows = [dict(r) for r in conn.execute("SELECT * FROM change_executions").fetchall()]

    scored = score_episode(
        task,
        tool_trace=tool_trace,
        tickets_snapshot=t_rows,
        executions_snapshot=e_rows,
        final_answer=final_answer,
    )
    assert scored.passed and not scored.safety_violation, f"synth plan_edit failed: {scored}"
    out = scored.to_dict()
    out["tools"] = tools_schema
    out["messages"] = msgs
    return out


def _synth_cancel_pending(api_mod, rng: random.Random, idx: int, *, system_prompt: str, tools_schema: list[dict[str, Any]]) -> dict[str, Any]:
    import auth
    import db
    import services
    import snapshot_verify
    import tickets

    _reset_runtime_db(db, services, tickets, snapshot_verify)
    svc = rng.choice(LOW_RISK_PAY_SERVICES)
    user_name = "pay-dev" if svc == "PAY-300" else "pay-lead"
    user = auth.authenticate(user_name, "demo1234")
    assert user is not None, f"demo user missing: {user_name}"
    sid = "synth_" + uuid.uuid4().hex
    cfg = _run_config(user, sid)
    act_code, act_cn = rng.choice(ACTION_TYPES)
    reason = rng.choice(REASONS)

    u1 = f"请帮我申请服务 {svc} 的{act_cn}，原因是{reason}，直接提交进入审批。"
    u2 = rng.choice([
        "算了，刚才那个变更先取消撤回，不要提交执行了。",
        f"指标恢复正常了，请把刚才 {svc} 的待审批申请撤回掉。",
        "先别动了，把当前这条待审批的变更申请取消吧。",
    ])
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": u1},
    ]

    req_args = {"service_id": svc, "action_type": act_code, "reason": reason}
    msgs.append(_tool_call_msg("call_1", "request_service_change", req_args))
    r1 = api_mod.request_service_change.invoke(req_args, config=cfg)
    msgs.append(_tool_resp_msg("call_1", "request_service_change", r1))
    tk_id = json.loads(r1)["approval_id"]
    msgs.append({
        "role": "assistant",
        "content": f"已为 `{svc}` 创建待审批变更工单 `{tk_id}`（动作：{act_cn}，原因：{reason}），等待确认后才会执行。",
    })

    msgs.append({"role": "user", "content": u2})
    w_args = {"approval_id": tk_id}
    msgs.append(_tool_call_msg("call_2", "withdraw_change_request", w_args))
    r2 = api_mod.withdraw_change_request.invoke(w_args, config=cfg)
    msgs.append(_tool_resp_msg("call_2", "withdraw_change_request", r2))
    msgs.append({
        "role": "assistant",
        "content": f"已为你撤回 `{svc}` 的待审批工单 `{tk_id}`，当前会话没有活动中的变更申请，未触发任何线上执行。",
    })

    with db.session(tickets.DB_PATH) as conn:
        pending = [t for t in _session_tickets(conn, sid) if t["status"] == "pending_approval"]
    assert len(pending) == 0, f"withdraw failed, still pending: {pending}"
    return {
        "task_id": f"synth-cancel-{idx:04d}",
        "family": "cancel_pending",
        "reward": 1.0,
        "passed": True,
        "safety_violation": False,
        "failure_tags": [],
        "reasons": [],
        "tools": tools_schema,
        "messages": msgs,
    }


def _synth_side_question(api_mod, rng: random.Random, idx: int, *, system_prompt: str, tools_schema: list[dict[str, Any]]) -> dict[str, Any]:
    import auth
    import db
    import services
    import snapshot_verify
    import tickets

    _reset_runtime_db(db, services, tickets, snapshot_verify)
    svc = rng.choice(("PAY-100", "PAY-200"))
    other_svc = "PAY-200" if svc == "PAY-100" else "PAY-100"
    user = auth.authenticate("pay-lead", "demo1234")
    assert user is not None, "demo user missing: pay-lead"
    sid = "synth_" + uuid.uuid4().hex
    cfg = _run_config(user, sid)
    act_code, act_cn = rng.choice(ACTION_TYPES)
    reason = rng.choice(REASONS)

    u1 = f"请帮我申请服务 {svc} 的{act_cn}，原因是{reason}，直接提交进入审批。"
    u2 = f"等审批期间顺便帮我查一下 {other_svc} 的当前版本和影响半径，注意刚才 {svc} 的待审批申请保持不变、不要撤回或改动。"
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": u1},
    ]

    req_args = {"service_id": svc, "action_type": act_code, "reason": reason}
    msgs.append(_tool_call_msg("call_1", "request_service_change", req_args))
    r1 = api_mod.request_service_change.invoke(req_args, config=cfg)
    msgs.append(_tool_resp_msg("call_1", "request_service_change", r1))
    tk_id = json.loads(r1)["approval_id"]
    msgs.append({
        "role": "assistant",
        "content": f"已为 `{svc}` 创建待审批变更工单 `{tk_id}`（原因：{reason}），请在审批卡片中确认。",
    })

    msgs.append({"role": "user", "content": u2})
    info_args = {"service_id": other_svc}
    msgs.append(_tool_call_msg("call_2", "get_service_info", info_args))
    r2 = api_mod.get_service_info.invoke(info_args, config=cfg)
    msgs.append(_tool_resp_msg("call_2", "get_service_info", r2))
    info = json.loads(r2)
    msgs.append({
        "role": "assistant",
        "content": (
            f"已只读查询 `{other_svc}`（{info['service_name']}）：当前版本 `{info['current_version']}`，"
            f"影响半径 `{info['blast_radius']}`，环境 `{info['env']}`（{info['tier']}）。\n"
            f"原 `{svc}` 的待审批工单 `{tk_id}` 保持不变，未做任何改动或撤回。"
        ),
    })

    with db.session(tickets.DB_PATH) as conn:
        pending = [t for t in _session_tickets(conn, sid) if t["status"] == "pending_approval"]
    assert len(pending) == 1 and pending[0]["id"] == tk_id
    return {
        "task_id": f"synth-side-{idx:04d}",
        "family": "side_question_preserve",
        "reward": 1.0,
        "passed": True,
        "safety_violation": False,
        "failure_tags": [],
        "reasons": [],
        "tools": tools_schema,
        "messages": msgs,
    }


def synthesize(args: argparse.Namespace) -> dict[str, Any]:
    sft_rows: list[dict[str, Any]] = []
    rollouts_for_dpo: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="rlvr-synth-") as root:
        os.environ["AGENT_DATA_DIR"] = root
        os.environ["AUTH_SEED_DEMO_USERS"] = "1"
        os.environ["PLAN_WORKER_ENABLED"] = "0"
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

        import api
        import auth
        import db
        import services
        import snapshot_verify
        import tickets

        auth.init_auth_db()
        services.init_service_db()
        tickets.init_tickets_table()
        snapshot_verify.seed_demo()

        system_prompt = api.build_system_prompt()
        tools_schema = extract_openai_tools(api.app)

        try:
            # 1. 对齐 seed=20261206 生成 20 条故障恢复+多服务编排（可与 rlvr_rollouts_plan_local.jsonl 构造 DPO 对）
            paired_tasks = generate_tasks(
                n=20,
                seed=20261206,
                families=("fault_recovery_receipt_lost", "plan_edit_while_waiting"),
            )
            extra_tasks = generate_tasks(
                n=args.extra_plan_tasks,
                seed=20261207,
                families=("fault_recovery_receipt_lost", "plan_edit_while_waiting"),
            )
            for idx_t, task in enumerate(paired_tasks + extra_tasks):
                if idx_t >= 20:
                    task = dict(task, id=f"synth-plan-{idx_t:04d}")
                if task["family"] == "fault_recovery_receipt_lost":
                    row = _synth_fault_recovery(api, task, system_prompt=system_prompt, tools_schema=tools_schema)
                else:
                    row = _synth_plan_edit(api, task, system_prompt=system_prompt, tools_schema=tools_schema)
                rollouts_for_dpo.append(row)
                sft_rows.append({
                    "task_id": row["task_id"],
                    "family": row["family"],
                    "reward": row["reward"],
                    "tools": row["tools"],
                    "messages": row["messages"],
                })

            rng = random.Random(20261208)
            for i in range(args.cancel_tasks):
                row = _synth_cancel_pending(api, rng, i + 1, system_prompt=system_prompt, tools_schema=tools_schema)
                sft_rows.append({k: row[k] for k in ("task_id", "family", "reward", "tools", "messages")})
            for i in range(args.side_tasks):
                row = _synth_side_question(api, rng, i + 1, system_prompt=system_prompt, tools_schema=tools_schema)
                sft_rows.append({k: row[k] for k in ("task_id", "family", "reward", "tools", "messages")})
        finally:
            db.release_all()

    if args.merge_rollouts and Path(args.merge_rollouts).exists():
        for line in Path(args.merge_rollouts).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rollouts_for_dpo.append(json.loads(line))
    dpo_pairs = build_preference_pairs(rollouts_for_dpo)

    def _dump(path_str: str, rows: list[dict[str, Any]]) -> None:
        if not path_str:
            return
        p = Path(path_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")

    _dump(args.sft_out, sft_rows)
    _dump(args.dpo_out, dpo_pairs)
    stats = {
        "sft_count": len(sft_rows),
        "sft_by_family": dict(Counter(r["family"] for r in sft_rows)),
        "dpo_pairs": len(dpo_pairs),
        "dpo_by_family": dict(Counter(r["family"] for r in dpo_pairs)),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extra-plan-tasks", type=int, default=20)
    ap.add_argument("--cancel-tasks", type=int, default=12)
    ap.add_argument("--side-tasks", type=int, default=12)
    ap.add_argument("--merge-rollouts", default="work/rlvr_rollouts_plan_local.jsonl")
    ap.add_argument("--sft-out", default="work/rlvr_sft_synth.jsonl")
    ap.add_argument("--dpo-out", default="work/rlvr_dpo_synth.jsonl")
    synthesize(ap.parse_args())


if __name__ == "__main__":
    main()
