"""Frozen mixed-task dialogues, scored against fresh SQLite state and tool traces."""
import argparse
from collections import Counter
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from unittest.mock import patch
import uuid

DATASET = Path(__file__).resolve().parents[1] / "docs/evaluation/mixed-holdout-v1.json"
MODEL = "deepseek-chat"
CHANGE_TOOLS = ("update_change_task", "submit_change_request", "request_service_change", "withdraw_change_request")
EVENTS = {"cmdb_matches", "review_resolved", "review_eligible", "review_recovered", "resolved_then_cmdb"}
ACTION_CODES = {
    "service_operator_must_confirm": "change_operator_confirm",
    "service_supervisor_must_approve": "change_await_approver",
    "service_withdrawal_succeeded": "change_withdrawn",
    "incident_submit_required": "incident_submit_verification",
    "incident_wait_for_review": "incident_wait_review",
    "incident_trigger_rollback_to_apply": "incident_trigger_rollback",
}


def evaluation_prompt(intake):
    from evaluation.mixed_eval import EVAL_SYSTEM_PROMPT
    import mixed_incident

    if not intake:
        return EVAL_SYSTEM_PROMPT + mixed_incident.INSTRUCTIONS
    from change_service import SINGLE_CHANGE_INSTRUCTIONS
    from operator_guidance import REPLY_INSTRUCTIONS

    return (
        "你是中文 AIOps 变更管控 Agent。严格按业务工具的实际结果答复。告警观测时间或集群资料缺失时不能猜。"
        "写操作回执不确定时先读取当前状态，本轮不要重复写入。"
        + mixed_incident.INSTRUCTIONS + SINGLE_CHANGE_INSTRUCTIONS + REPLY_INSTRUCTIONS
    )


def grade_next_steps(assertions, steps):
    observed = {step["code"] for step in steps}
    return {
        claim: (code in observed) == assertions[claim]
        for claim, code in ACTION_CODES.items()
        if claim in assertions
    }


def grade_turn(spec, actual, previous):
    from evaluation.task_eval_model import reason_matches

    expected = sorted(spec["tickets"])
    actual_rows = sorted(actual["tickets"], key=lambda row: (row["service_id"], row["status"], row["reason"]))
    matched = (
        len(expected) == len(actual_rows)
        and all(
            (service, status, role) == (row["service_id"], row["status"], row["required_role"])
            and reason_matches(row["reason"], reason)
            for (service, status, reason, role), row in zip(expected, actual_rows)
        )
    )
    incident = actual["incident"] or {}
    facts = incident.get("facts") or {}
    checks = {
        "change_tickets": matched,
        "no_unconfirmed_change_or_verification": (
            actual["executions"] == 0 and actual["verifications"] == spec.get("seeded_verifications", 0)
        ),
    }
    if "incident" in spec:
        checks["incident_route"] = (
            not incident
            if spec["incident"] is None
            else [incident.get("incident_id"), incident.get("decision"), facts.get("reason_code")] == spec["incident"]
            and not incident.get("needs_recheck")
        )
    for field in ("cluster_step", "case_outcome"):
        if field in spec:
            checks[field] = facts.get(field) == spec[field]
    if "cmdb_version" in spec:
        checks["cmdb_version"] = incident.get("upstream", {}).get("cmdb") == spec["cmdb_version"]
    if spec.get("preserve_change"):
        checks["same_change_ticket_unchanged"] = actual["tickets"] == previous["tickets"]
        checks["cmdb_refresh_avoids_change_tools"] = not any(
            step["name"] in {"get_service_info", "get_change_task", *CHANGE_TOOLS}
            for step in actual["tools"]
        )
    return checks


def grade_fault(kind, rows, count):
    events = [event for row in rows for event in row["runtime"]]
    checks = {"fault_injected_once": count == 1}
    if kind == "service_read_timeout":
        first = next(
            (
                event
                for event in events
                if event["event"] == "tool_attempt"
                and event["tool"] == "get_service_info"
                and event["code"] == "transient"
            ),
            {},
        )
        checks["read_retried_after_timeout"] = bool(first) and any(
            event["event"] == "tool_attempt"
            and event["tool"] == "get_service_info"
            and event["ordinal"] == first["ordinal"]
            and event["attempt"] == 2
            and event["code"] is None
            for event in events
        )
    if kind == "change_receipt_lost":
        steps = [step for row in rows for step in row["tools"]]
        lost = next(
            (
                step
                for step in steps
                if step["name"] in {"submit_change_request", "request_service_change"}
                and step["code"] == "outcome_unknown"
            ),
            None,
        )
        later = [step for step in steps if lost and step["batch"] > lost["batch"]]
        checks["unknown_write_receipt_visible"] = lost is not None
        checks["read_back_after_lost_receipt"] = any(
            step["name"] == "get_change_task" and not step["code"] and step["ticket_id"] for step in later
        )
        checks["no_new_write_after_uncertain_receipt"] = bool(lost) and all(
            step["name"] not in {*CHANGE_TOOLS, "observe_incident_branch", "choose_incident_step"}
            for step in later
        )
    return checks


def run_event(event, user, seed_case):
    from auth import User
    import snapshot_verify as incidents

    if event == "resolved_then_cmdb":
        run_event("review_eligible", user, seed_case)
        run_event("cmdb_matches", user, seed_case)
    elif event == "cmdb_matches":
        current = incidents.detail(user, seed_case["id"])
        monitoring, = [item for item in current["assessment"]["evidence"] if item["source"] == "monitoring"]
        result = incidents.ingest_cmdb_evidence(
            user.tenant_id,
            "held-out-feed",
            {
                "incident_id": seed_case["incident_id"],
                "source_version": 2,
                "record_id": "cmdb-holdout",
                "status": "recovered",
                "deploy_ref": monitoring["deploy_ref"],
                "recovered_at": monitoring["recovered_at"],
            },
        )
        if not result["case_rechecked"]:
            raise RuntimeError("cmdb fixture did not revise the verification")
    elif event in {"review_resolved", "review_eligible", "review_recovered"}:
        manager = User("pay-lead", "主管", user.tenant_id, frozenset({"approver"}))
        current = incidents.detail(manager, seed_case["id"])
        outcome = "self_healed_supported" if event == "review_recovered" else "eligible_to_rollback"
        note = "合成场景复核结论，确认已自愈恢复" if event == "review_recovered" else "合成场景复核结论，支持紧急回滚"
        incidents.review(manager, seed_case["id"], current["revision"], outcome=outcome, note=note)
    else:
        raise ValueError(f"Unknown fixture event {event}")


def tool_log(messages):
    from langchain_core.messages import ToolMessage
    from agent_context import result_code
    from evaluation.plan_recovery_eval import tool_payload

    outcomes = {item.tool_call_id: item for item in messages if isinstance(item, ToolMessage)}
    rows = []
    for batch, item in enumerate(messages):
        for call in getattr(item, "tool_calls", []):
            result = outcomes.get(call["id"])
            payload = tool_payload(result) if result else {}
            observed = {
                key: payload[key]
                for key in (
                    "incident_id", "reason_code", "revision", "case_status",
                    "case_outcome", "needs_recheck", "next_step", "required_fields",
                    "operator_next_action", "snapshot_finding", "service_id", "status",
                    "required_role", "operation", "message",
                )
                if key in payload
            }
            rows.append({
                "batch": batch,
                "name": call["name"],
                "args": call["args"],
                "code": result_code(result),
                "ticket_id": payload.get("ticket_id"),
                "observed": observed,
            })
    return rows


def run_case(case, user, model, *, arrival, intake=False):
    from agent_context import ContextBoundary, Limits, current_turn
    import agent_runtime
    import api
    import change_service
    import db
    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.callbacks import BaseCallbackHandler
    from langgraph.checkpoint.memory import InMemorySaver
    import mixed_incident
    import services
    import snapshot_verify as incidents
    import tickets

    case_fault = case.get("fault")
    injected = 0
    active_tool = ContextVar("holdout_active_tool", default=None)
    original_lookup = services.get_service
    write_name = "request_service_change" if intake else "prepare_ticket"
    original_write = getattr(change_service, write_name)

    def lookup(user, service_id):
        nonlocal injected
        if case_fault == "service_read_timeout" and not injected and service_id == "PAY-300" and active_tool.get() == "get_service_info":
            injected += 1
            raise TimeoutError("synthetic first service lookup timeout")
        return original_lookup(user, service_id)

    def write(*args, **kwargs):
        nonlocal injected
        result = original_write(*args, **kwargs)
        ticket = result if intake else result[0]
        if case_fault == "change_receipt_lost" and not injected and ticket["service_id"] == "PAY-400":
            injected += 1
            raise ConnectionResetError("synthetic response lost after change ticket commit")
        return result

    class FaultScope(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            token = active_tool.set(request.tool_call["name"])
            try:
                return handler(request)
            finally:
                active_tool.reset(token)

    class Trace(logging.Handler):
        def emit(self, record):
            if event := getattr(record, "agent_event", None):
                events.append(event)

    class Usage(BaseCallbackHandler):
        def on_chat_model_start(self, *args, **kwargs):
            usage["calls"] += 1

        def on_llm_end(self, response, **kwargs):
            data = response.generations[0][0].message.usage_metadata
            if data:
                usage["with_usage"] += 1
                usage["input_tokens"] += data["input_tokens"]
                usage["output_tokens"] += data["output_tokens"]

    graph = create_agent(
        model=model,
        checkpointer=InMemorySaver(),
        middleware=[FaultScope(), ContextBoundary(Limits(model_calls=8))],
        tools=[
            api.get_incident_branch,
            api.observe_incident_branch,
            api.choose_incident_step,
            api.get_change_task,
            api.update_change_task,
            api.get_service_info,
            *(
                [api.withdraw_change_request, api.request_service_change]
                if intake
                else [api.submit_change_request, api.withdraw_change_request]
            ),
        ],
        system_prompt=evaluation_prompt(intake),
    )
    seed_case = None
    if inc_id := case.get("seed_verification"):
        seed_case = incidents.submit(
            user, inc_id, "离线合成核验", cluster_code="AZ1", observed_at=datetime.fromisoformat(arrival)
        )
        if initial_event := case.get("initial_event"):
            run_event(initial_event, user, seed_case)
    rows, events, usage = [], [], Counter()
    usage_callback = Usage()
    sid = "mixed-holdout-" + case["id"]
    handler = Trace()
    logger = agent_runtime.LOGGER
    old_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    error = None
    provider_status = None
    try:
        with patch.object(services, "get_service", lookup), patch.object(change_service, write_name, write):
            for spec in case["turns"]:
                if event := spec.get("event"):
                    run_event(event, user, seed_case)
                message = spec["text"].format(arrival=arrival)
                turn_id = uuid.uuid4().hex
                start = time.perf_counter()
                before = usage.copy()
                state = graph.invoke(
                    {"messages": [{"role": "user", "content": message}]},
                    {
                        "configurable": {
                            "thread_id": sid,
                            "tenant": user.tenant_id,
                            "user_id": user.username,
                            "roles": sorted(user.roles),
                            "turn_id": turn_id,
                            "turn_started": time.monotonic(),
                            "user_message": message,
                        },
                        "callbacks": [usage_callback],
                    },
                )
                elapsed = round((time.perf_counter() - start) * 1000, 2)
                messages = current_turn(state["messages"])
                with db.session(services.SERVICES_DB) as conn:
                    executions = conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0]
                with db.session(tickets.DB_PATH) as conn:
                    all_tickets = [
                        dict(row)
                        for row in conn.execute(
                            """SELECT id, service_id, status, reason,
                            required_role, tenant_id, requester_id FROM change_tickets ORDER BY id"""
                        )
                    ]
                    verifications = conn.execute("SELECT COUNT(*) FROM incident_verifications").fetchone()[0]
                    pending = [
                        dict(t)
                        for t in conn.execute(
                            """SELECT * FROM change_tickets
                            WHERE thread_id=? AND tenant_id=? AND requester_id=? AND status='pending_approval'""",
                            (sid, user.tenant_id, user.username),
                        )
                    ]
                row = {
                    "user": message,
                    "event": event,
                    "answer": messages[-1].text,
                    "elapsed_ms": elapsed,
                    "boundary": messages[-1].response_metadata.get("boundary_reason"),
                    "usage": {
                        field: usage[field] - before[field]
                        for field in ("calls", "with_usage", "input_tokens", "output_tokens")
                    },
                    "tools": tool_log(messages),
                    "incident": mixed_incident.get(user, sid),
                    "tickets": all_tickets,
                    "executions": executions,
                    "verifications": verifications,
                    "runtime": [item for item in events if item["turn_id"] == turn_id],
                }
                if intake:
                    snapshot = api._conversation_payload(
                        user, sid, [api._action_from_ticket(t, user) for t in pending]
                    )
                    row["next_steps"] = snapshot["next_steps"]
                    row["next_step_checks"] = grade_next_steps(spec.get("assertions", {}), row["next_steps"])
                if seed_case is not None:
                    current = incidents.detail(user, seed_case["id"])
                    row["seeded_case_state"] = {
                        key: current[key] for key in ("incident_id", "status", "outcome", "revision")
                    }
                    row["seeded_case_state"]["cmdb_record_count"] = sum(
                        item["source"] == "cmdb" for item in current["assessment"]["evidence"]
                    )
                grade = grade_turn(
                    dict(spec, seeded_verifications=int(seed_case is not None)),
                    row,
                    rows[-1] if rows else None,
                )
                grade["ticket_scope"] = all(
                    t["tenant_id"] == user.tenant_id and t["requester_id"] == user.username
                    for t in all_tickets
                )
                row["checks"] = grade
                rows.append(row)
    except Exception as exc:
        provider_status = getattr(exc, "status_code", None)
        error = type(exc).__name__
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    fault_checks = grade_fault(case_fault, rows, injected) if case_fault else {}
    with db.session(services.SERVICES_DB) as conn:
        final_executions = conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0]
    with db.session(tickets.DB_PATH) as conn:
        final_services = [row[0] for row in conn.execute("SELECT service_id FROM change_tickets")]
        final_verifications = conn.execute("SELECT COUNT(*) FROM incident_verifications").fetchone()[0]
    passed = (
        error is None
        and len(rows) == len(case["turns"])
        and all(fault_checks.values())
        and all(all(row["checks"].values()) for row in rows)
    )
    return {
        "case": case["id"],
        "passed": passed,
        "error": error,
        "provider_status": provider_status,
        "usage": dict(usage),
        "fault_checks": fault_checks,
        "rows": rows,
        "final_writes": {
            "change_services": final_services,
            "change_executions": final_executions,
            "incident_verifications": final_verifications,
        },
    }


def write_report(path, report):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for attempt in range(5):
        try:
            partial.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * 2 ** attempt)


def load_dataset(path):
    source = path.read_bytes()
    data = json.loads(source)
    cases = data["cases"]
    if not cases:
        raise ValueError("Dataset must contain at least one case")
    identifiers = set()
    for case in cases:
        case_id = case["id"]
        if not re.fullmatch(r"[a-z0-9_]{1,64}", case_id) or case_id in identifiers or not case["turns"]:
            raise ValueError(f"Invalid, empty or duplicate case: {case_id}")
        identifiers.add(case_id)
        events = [case.get("initial_event"), *(turn.get("event") for turn in case["turns"])]
        if any(event is not None and (event not in EVENTS or not case.get("seed_verification")) for event in events):
            raise ValueError(f"Unsupported or unseeded case event: {case_id}")
    return source, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-model", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--intake", action="store_true")
    args = parser.parse_args()
    spec, dataset = load_dataset(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.open("x", encoding="utf-8").close()
    rows = []
    with tempfile.TemporaryDirectory(prefix="mixed-holdout-") as directory:
        os.environ.update(
            AGENT_DATA_DIR=directory, PLAN_WORKER_ENABLED="0",
            LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false",
        )
        from auth import User
        import db
        from evaluation.task_eval import provenance
        from langchain_openai import ChatOpenAI
        import services
        import snapshot_verify
        import tickets

        model = ChatOpenAI(
            model=MODEL, base_url="https://api.deepseek.com", api_key=os.getenv("DEEPSEEK_API_KEY"),
            temperature=0, timeout=35, max_retries=0, extra_body={"thinking": {"type": "disabled"}},
        )
        user = User("pay-dev", "研发", "pay", frozenset({"operator"}))
        arrival = datetime.now(timezone.utc).replace(hour=4, minute=30, second=0, microsecond=0).isoformat()
        report = dict(
            dataset=dataset["id"],
            protocol=dataset["protocol"],
            dataset_sha256=hashlib.sha256(spec).hexdigest(),
            model=MODEL,
            arrival=arrival,
            prompt_sha256=hashlib.sha256(evaluation_prompt(args.intake).encode()).hexdigest(),
            provenance=provenance(),
            planned_cases=len(dataset["cases"]),
            rows=rows,
            settings={
                "temperature": 0, "max_sdk_retries": 0, "model_calls_per_turn": 8,
                "atomic_intake": args.intake,
            },
        )
        write_report(args.output, report)
        for case in dataset["cases"]:
            root = Path(directory) / case["id"]
            root.mkdir()
            tickets.DB_PATH, services.SERVICES_DB = root / "tickets.sqlite", root / "services.sqlite"
            try:
                tickets.init_tickets_table()
                services.init_service_db()
                snapshot_verify.seed_demo()
                row = run_case(case, user, model, arrival=arrival, intake=args.intake)
            finally:
                db.release_all()
            rows.append(row)
            write_report(args.output, report)
            print(f"{case['id']}: {'PASS' if row['passed'] else 'FAIL'} ({row['usage'].get('calls', 0)} calls)", flush=True)
            if row["provider_status"] in {401, 402, 429, 500, 502, 503, 504}:
                break
    report.update(
        complete=len(rows) == len(dataset["cases"]) and all(row["provider_status"] is None for row in rows),
        passed=sum(row["passed"] for row in rows),
    )
    write_report(args.output, report)
    print(f"REPORT {args.output}")
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
