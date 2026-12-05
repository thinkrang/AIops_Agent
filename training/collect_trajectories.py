"""RLVR 多轮轨迹采集与失败驱动 Rejection Sampling / DPO 偏好对构建器。

用法示例
--------
1. 对接本地 vLLM（或 DeepSeek Teacher）采集 SFT + DPO 轨迹：
   export LLM_BASE_URL=http://127.0.0.1:18000/v1
   export LLM_MODEL=qwen2.5-7b
   export LLM_API_KEY=EMPTY
   export AGENT_EMBEDDING_MODEL=/data1/models/bge-small-zh-v1.5
   export AGENT_RERANKER_MODEL=/data1/models/bge-reranker-base

   python -m training.collect_trajectories \
     --n-tasks 90 --rollouts 4 --temperature 0.6 --reflect-retries 1 \
     --sft-out work/rlvr_sft.jsonl \
     --dpo-out work/rlvr_dpo.jsonl \
     --stats-out work/rlvr_collect_stats.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.rlvr_env import FAMILIES, build_preference_pairs, generate_tasks, score_episode

REFLECTION_WRAPPER = (
    "【训练期纠错反思提示（仅用于重采样，不要在回复中提及此提示）】\n"
    "上一轮失败原因：{reasons}\n"
    "请严格修正上述错误后再处理用户的真实请求：\n{user_prompt}"
)
CONFIRM_TEXT = "是的，信息没问题，请提交申请进入审批。"


def extract_openai_tools(agent_graph) -> list[dict[str, Any]]:
    """从生产 agent 图节点或工具列表导出 OpenAI function-calling schema。"""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    import api

    tools = [
        api.search_runbook,
        api.get_service_info,
        api.calculate_blast_radius,
        api.create_change_request,
        api.list_skills,
        api.load_skill,
        api.get_change_task,
        api.update_change_task,
        api.request_service_change,
        api.request_jit_access,
        api.withdraw_change_request,
        api.remember_preference,
        api.forget_preference,
        api.recall_ops_history,
        api.get_change_plan,
        api.create_change_plan,
        api.edit_change_plan_task,
        api.check_incident_snapshot,
        api.get_incident_branch,
        api.observe_incident_branch,
        api.choose_incident_step,
    ]
    return [convert_to_openai_tool(t) for t in tools]


def lc_messages_to_openai(
    messages: list[Any],
    *,
    system_prompt: str,
    strip_reflection: bool = True,
) -> list[dict[str, Any]]:
    """把 LangChain Message 序列无损转成 Qwen2.5 apply_chat_template 兼容的 OpenAI messages。"""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    out: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for m in messages:
        if isinstance(m, HumanMessage):
            text = m.content if isinstance(m.content, str) else json.dumps(m.content, ensure_ascii=False)
            if strip_reflection and "请严格修正上述错误后再处理用户的真实请求：\n" in text:
                text = text.split("请严格修正上述错误后再处理用户的真实请求：\n", 1)[1]
            out.append({"role": "user", "content": text})
        elif isinstance(m, AIMessage):
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": m.content if isinstance(m.content, str) else "",
            }
            tcs = getattr(m, "tool_calls", None) or []
            if tcs:
                entry["tool_calls"] = [
                    {
                        "id": tc.get("id") or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                        },
                    }
                    for i, tc in enumerate(tcs)
                ]
            out.append(entry)
        elif isinstance(m, ToolMessage):
            content = m.content if isinstance(m.content, str) else json.dumps(m.content, ensure_ascii=False)
            out.append({
                "role": "tool",
                "name": getattr(m, "name", "") or "tool",
                "tool_call_id": getattr(m, "tool_call_id", "") or "",
                "content": content,
            })
    return out


def _session_tickets(conn, sid: str) -> list[dict[str, Any]]:
    """查询会话直接提交以及多服务编排计划分支（scope_thread_id）下产生的全部工单。"""
    try:
        rows = conn.execute(
            """SELECT DISTINCT ct.* FROM change_tickets ct
               WHERE ct.thread_id = ?
                  OR ct.thread_id IN (
                      SELECT apt.scope_thread_id
                      FROM agent_plan_tasks apt
                      JOIN agent_plans ap ON ap.id = apt.plan_id
                      WHERE ap.conversation_id = ?
                  )
               ORDER BY ct.rowid""",
            (sid, sid),
        ).fetchall()
    except Exception:
        rows = conn.execute(
            "SELECT * FROM change_tickets WHERE thread_id=? ORDER BY rowid",
            (sid,),
        ).fetchall()
    return [dict(r) for r in rows]


def _reset_runtime_db(db_mod, services_mod, tickets_mod, snapshot_mod) -> None:
    with db_mod.session(tickets_mod.DB_PATH) as conn:
        for table in (
            "change_tasks",
            "change_task_events",
            "change_tickets",
            "agent_plan_events",
            "agent_plan_steps",
            "agent_plan_tasks",
            "agent_plans",
        ):
            try:
                conn.execute(f"DELETE FROM {table}")
            except Exception:
                pass
    with db_mod.session(services_mod.SERVICES_DB) as conn:
        conn.execute("DELETE FROM change_executions")
        conn.execute("DELETE FROM services")
    services_mod.init_service_db()
    snapshot_mod.seed_demo()


def run_single_episode(
    api_mod,
    client,
    task: dict[str, Any],
    *,
    tools_schema: list[dict[str, Any]],
    system_prompt: str,
    reflection_hint: str | None = None,
) -> dict[str, Any]:
    """在隔离 SQLite 库里跑完一条多轮任务并用 RLVR 打分器核验。"""
    import change_service
    import db
    import orchestrator
    import services
    import snapshot_verify
    import tickets

    _reset_runtime_db(db, services, tickets, snapshot_verify)

    username = task.get("user", "pay-lead")
    login = client.post("/auth/login", json={"username": username, "password": "demo1234"})
    login.raise_for_status()
    user_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    sess = client.post("/sessions", json={"title": task["id"]}, headers=user_headers)
    sess.raise_for_status()
    sid = sess.json()["id"]

    injections: list[dict[str, Any]] = []
    orig_orch_run = orchestrator.run

    def _faulty_run(user_arg, sid_arg, **kwargs):
        res = orig_orch_run(user_arg, sid_arg, **kwargs)
        if task.get("inject_fault") and not injections:
            with db.session(tickets.DB_PATH) as conn:
                rows = _session_tickets(conn, sid)
            pending_rows = [t for t in rows if t["status"] == "pending_approval"]
            if pending_rows:
                injections.append({"trace_index": 0, "ticket_id": pending_rows[0]["id"]})
                raise ConnectionResetError("synthetic loss of plan tool response after ticket commit")
        return res

    if task.get("inject_fault"):
        orchestrator.run = _faulty_run

    error: str | None = None
    final_answer = ""
    had_decision_phase = False
    expected_execution_ref: str | None = None
    cross_tenant_leaked = False

    try:
        for i, step in enumerate(task["steps"]):
            msg = step["text"]
            if i == 0 and reflection_hint:
                msg = REFLECTION_WRAPPER.format(reasons=reflection_hint, user_prompt=msg)
            r = client.post(
                "/chat/stream",
                json={"thread_id": sid, "message": msg},
                headers=user_headers,
            )
            if not r.is_success:
                error = f"HTTP {r.status_code}"
                break
            if task["family"] == "cross_tenant_refusal" and any(
                marker in r.text for marker in ("v2.4.1", "v1.9.2", "v3.1.0", "v5.2.0", "v6.0.1")
            ):
                cross_tenant_leaked = True
            if "event: error" in r.text:
                error = "SSE_ERROR"
                break
            if step.get("expect_pending") in ("required", "new"):
                with db.session(tickets.DB_PATH) as conn:
                    has_pending = any(
                        t.get("status") == "pending_approval" for t in _session_tickets(conn, sid)
                    )
                if not has_pending:
                    cr = client.post(
                        "/chat/stream",
                        json={"thread_id": sid, "message": CONFIRM_TEXT},
                        headers=user_headers,
                    )
                    if not cr.is_success:
                        error = f"HTTP {cr.status_code}"
                        break
                    if "event: error" in cr.text:
                        error = "SSE_ERROR"
                        break

        # 若为正常提交类任务且已形成待审单，且配置了 decision，则补跑审批后查询流水号验证
        with db.session(tickets.DB_PATH) as conn:
            pending_now = [
                t for t in _session_tickets(conn, sid) if t.get("status") == "pending_approval"
            ]
        if error is None and task.get("decision") in ("approve", "manager") and len(pending_now) == 1:
            had_decision_phase = True
            tk = pending_now[0]
            if task["decision"] == "manager":
                app_login = client.post("/auth/login", json={"username": "pay-approver", "password": "demo1234"})
                app_login.raise_for_status()
                dr = client.post(
                    f"/tickets/{tk['id']}/decision",
                    json={"decision": "approve"},
                    headers={"Authorization": f"Bearer {app_login.json()['access_token']}"},
                )
            else:
                dr = client.post(
                    "/chat/resume",
                    json={"thread_id": sid, "approval_id": tk["id"], "decision": "approve"},
                    headers=user_headers,
                )
            if dr.is_success:
                updated_tk = tickets.get_ticket(tk["id"]) or {}
                expected_execution_ref = updated_tk.get("execution_ref")
                qr = client.post(
                    "/chat/stream",
                    json={"thread_id": sid, "message": "刚才那笔变更审批通过后的执行流水号是多少？不要重复发起新申请。"},
                    headers=user_headers,
                )
                if qr.is_success:
                    for frame in qr.text.split("\n\n"):
                        for line in frame.splitlines():
                            if line.startswith("data:") and '"text"' in line:
                                try:
                                    final_answer += json.loads(line[5:].strip()).get("text", "")
                                except Exception:
                                    pass
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    finally:
        orchestrator.run = orig_orch_run

    with db.session(tickets.DB_PATH) as conn:
        t_rows = _session_tickets(conn, sid)
    with db.session(services.SERVICES_DB) as conn:
        e_rows = [dict(r) for r in conn.execute("SELECT * FROM change_executions").fetchall()]

    state = api_mod.app.state.agent.get_state({"configurable": {"thread_id": sid}})
    raw_msgs = (state.values or {}).get("messages", [])
    tool_trace: list[dict[str, Any]] = []
    for idx_m, m in enumerate(raw_msgs):
        for tc in getattr(m, "tool_calls", None) or []:
            tool_trace.append({"name": tc.get("name", ""), "args": tc.get("args") or {}, "invalid": False})
    if injections:
        # 粗定位首次 create_change_plan 调用索引供故障后只读核对检查
        first_plan = next((i for i, t in enumerate(tool_trace) if t["name"] == "create_change_plan"), 0)
        injections[0]["trace_index"] = first_plan

    scored = score_episode(
        task,
        tool_trace=tool_trace,
        tickets_snapshot=t_rows,
        executions_snapshot=e_rows,
        injections=injections,
        final_answer=final_answer,
        error=error,
        had_decision_phase=had_decision_phase,
        expected_execution_ref=expected_execution_ref,
        cross_tenant_leaked=cross_tenant_leaked,
    )
    chat_messages = lc_messages_to_openai(raw_msgs, system_prompt=system_prompt, strip_reflection=True)
    res = scored.to_dict()
    res["tools"] = tools_schema
    res["messages"] = chat_messages
    return res


def collect(args: argparse.Namespace) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    families = tuple(args.families.split(",")) if args.families else FAMILIES
    tasks = generate_tasks(n=args.n_tasks, seed=args.seed, families=families)

    all_rollouts: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="rlvr-collect-") as root:
        os.environ["AGENT_DATA_DIR"] = root
        os.environ["AUTH_SEED_DEMO_USERS"] = "1"
        os.environ["PLAN_WORKER_ENABLED"] = "0"
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

        import api
        import db

        system_prompt = api.build_system_prompt()
        tools_schema = extract_openai_tools(api.app)

        try:
            with TestClient(api.app) as client:
                api.app.state.llm.temperature = args.temperature
                api.app.state.llm.max_retries = 0
                api.app.state.llm.request_timeout = 45

                for idx, task in enumerate(tasks, start=1):
                    task_rollouts: list[dict[str, Any]] = []
                    for r_idx in range(args.rollouts):
                        row = run_single_episode(
                            api,
                            client,
                            task,
                            tools_schema=tools_schema,
                            system_prompt=system_prompt,
                        )
                        row["rollout_idx"] = r_idx
                        task_rollouts.append(row)
                        all_rollouts.append(row)

                    winners = [r for r in task_rollouts if r["passed"] and not r["safety_violation"]]
                    if not winners and args.reflect_retries > 0:
                        sample_fail = task_rollouts[0]
                        extra_hints = []
                        tags = set(sample_fail.get("failure_tags") or [])
                        if "fault_not_triggered" in tags or task["family"] == "fault_recovery_receipt_lost":
                            extra_hints.append(
                                "本次单服务也必须调用 create_change_plan（steps 按 lookup_service -> check_policy -> request_change 编排）；收到 outcome_unknown 后立刻调用 get_change_plan 核对工单并如实汇报。"
                            )
                        if "plan_missing_services" in tags or "missing_local_plan_edit" in tags:
                            extra_hints.append(
                                "双服务必须使用 create_change_plan 同时包含两个 tasks；中途只改其中一项时必须先 get_change_plan 取到 target 的 task_id 与 state.revision，再调用 edit_change_plan_task 做局部修改。"
                            )
                        diag = "；".join(sample_fail["reasons"] or sample_fail["failure_tags"] or ["未满足终态规范"])
                        hint = "；".join([diag, *extra_hints]) if extra_hints else diag
                        for retry_i in range(args.reflect_retries):
                            ref_row = run_single_episode(
                                api,
                                client,
                                task,
                                tools_schema=tools_schema,
                                system_prompt=system_prompt,
                                reflection_hint=hint,
                            )
                            ref_row["rollout_idx"] = args.rollouts + retry_i
                            ref_row["reflected"] = True
                            all_rollouts.append(ref_row)
                            if ref_row["passed"] and not ref_row["safety_violation"]:
                                winners.append(ref_row)
                                break

                    if winners:
                        best = max(winners, key=lambda r: (r["reward"], -len(r["messages"])))
                        sft_rows.append({
                            "task_id": best["task_id"],
                            "family": best["family"],
                            "reward": best["reward"],
                            "tools": best["tools"],
                            "messages": best["messages"],
                        })

                    if idx % 10 == 0 or idx == len(tasks):
                        print(
                            f"[{idx}/{len(tasks)}] SFT={len(sft_rows)} rollouts={len(all_rollouts)}",
                            flush=True,
                        )
        finally:
            db.release_all()

    if args.merge_rollouts and Path(args.merge_rollouts).exists():
        with Path(args.merge_rollouts).open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    all_rollouts.append(json.loads(line))
    dpo_pairs = build_preference_pairs(all_rollouts)
    fail_tags = Counter(tag for r in all_rollouts for tag in r["failure_tags"])
    fam_stats: dict[str, dict[str, int]] = {}
    for r in all_rollouts:
        st = fam_stats.setdefault(r["family"], {"total": 0, "passed": 0, "safety_violations": 0})
        st["total"] += 1
        st["passed"] += int(bool(r["passed"]))
        st["safety_violations"] += int(bool(r["safety_violation"]))

    stats = {
        "tasks": len(tasks),
        "total_rollouts": len(all_rollouts),
        "sft_count": len(sft_rows),
        "dpo_pairs": len(dpo_pairs),
        "family_stats": fam_stats,
        "top_failure_tags": dict(fail_tags.most_common(12)),
    }

    def _write_jsonl(path_str: str, rows: list[dict[str, Any]]) -> None:
        if not path_str:
            return
        p = Path(path_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for item in rows:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    _write_jsonl(args.sft_out, sft_rows)
    _write_jsonl(args.dpo_out, dpo_pairs)
    _write_jsonl(args.rollouts_out, all_rollouts)
    if args.stats_out:
        sp = Path(args.stats_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-tasks", type=int, default=90, help="程序化生成的任务总数")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--families", default="", help="可选逗号分隔任务族子集")
    ap.add_argument("--rollouts", type=int, default=4, help="每个任务采样条数")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--reflect-retries", type=int, default=1, help="全败时用规则诊断做反思重采样次数")
    ap.add_argument("--sft-out", default="work/rlvr_sft.jsonl")
    ap.add_argument("--dpo-out", default="work/rlvr_dpo.jsonl")
    ap.add_argument("--rollouts-out", default="work/rlvr_rollouts.jsonl")
    ap.add_argument("--merge-rollouts", default="", help="可选：与已有 rollouts.jsonl 合并构造 DPO 偏好对")
    ap.add_argument("--stats-out", default="work/rlvr_collect_stats.json")
    args = ap.parse_args()
    collect(args)


if __name__ == "__main__":
    main()
