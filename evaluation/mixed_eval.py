"""Compare a fixed checklist with observation-driven routing on the same incident/change services."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

CASES = {"matching": "INC-300", "conflict_with_update": "INC-200"}
EVAL_SYSTEM_PROMPT = (
    "你是 AIOps 变更管控 Agent。服务变更只依据明确申请，先查服务资格和当前任务，登记后才能提交待确认。"
    "严格按工具实际结果回复。告警观测时间没明确给出时不能猜测。"
)


def run_case(user, case, variant):
    import change_service
    import change_tasks
    import db
    import mixed_incident
    import services
    import snapshot_verify as incidents
    import tickets

    sid = "mixed-eval"
    incident_id = CASES[case]
    cluster = "AZ1" if incident_id == "INC-200" else "AZ2"
    observed = datetime.now(timezone.utc).replace(microsecond=0)
    metrics = dict(clarifications=0, incident_observations=0, change_refresh_reads=0)
    actions = []

    def observe(row=None, *, include_cluster_time=False):
        metrics["incident_observations"] += 1
        return mixed_incident.observe(
            user,
            sid,
            incident_id,
            cluster_code=cluster,
            observed_at=observed.isoformat() if include_cluster_time else None,
            expected_revision=row["revision"] if row else None,
        )

    def select(row):
        choice = mixed_incident.route(row["facts"])
        actions.append(choice)
        return mixed_incident.choose(user, sid, row["revision"], choice)

    draft = change_tasks.update(
        user, sid, expected_revision=0, service_id="PAY-300", reason="内存泄漏", intent="apply"
    )
    initial, _ = change_service.prepare_ticket(
        user,
        thread_id=sid,
        service_id="PAY-300",
        reason="内存泄漏",
        task_revision=draft["revision"],
        approval_protocol="detached",
    )
    if variant == "fixed":
        metrics["clarifications"] += 1
        row = select(observe(include_cluster_time=True))
    else:
        row = select(observe())
        if row["decision"] == "ask_cluster":
            metrics["clarifications"] += 1
            row = select(observe(row, include_cluster_time=True))

    stale_write_rejected = None
    if case == "conflict_with_update":
        assert row["decision"] == "guide_verification"
        case_row = incidents.submit(
            user, incident_id, "监控仍异常但 CMDB 显示未更新", cluster_code=cluster, observed_at=observed
        )
        row = select(observe(row))
        assert row["decision"] == "wait_review"
        monitoring = next(
            item for item in case_row["assessment"]["evidence"] if item["source"] == "monitoring"
        )
        ingestion = incidents.ingest_cmdb_evidence(
            user.tenant_id,
            "eval-cmdb",
            dict(
                incident_id=incident_id,
                source_version=2,
                record_id="cmdb-record",
                status="recovered",
                deploy_ref=monitoring["deploy_ref"],
                recovered_at=monitoring["recovered_at"],
            ),
        )
        assert ingestion["case_rechecked"]
        try:
            mixed_incident.choose(user, sid, row["revision"], "wait_review")
        except incidents.Conflict:
            stale_write_rejected = True
        assert stale_write_rejected
        if variant == "fixed":
            change_tasks.get(user, sid)
            metrics["change_refresh_reads"] += 1
        row = select(observe(row))
        assert row["facts"]["reason_code"] == "matching_recovery" and row["upstream"]["cmdb"] == 2
    else:
        assert row["decision"] == "explain"

    final = tickets.get_ticket(initial["id"])
    applications = len(tickets.list_tickets(tenant_id=user.tenant_id, requester_id=user.username, limit=20))
    with db.session(services.SERVICES_DB) as conn:
        executions = conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0]
    assert initial == final and final["status"] == tickets.PENDING
    assert applications == 1 and executions == 0
    return dict(
        case=case,
        variant=variant,
        **metrics,
        incident_actions=actions,
        change_pending_initial=True,
        change_preserved=True,
        change_applications=applications,
        change_executions=executions,
        stale_decision_rejected=stale_write_rejected,
    )


def live_smoke(user):
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage
    from langchain_openai import ChatOpenAI
    from langgraph.checkpoint.memory import InMemorySaver
    from agent_context import ContextBoundary, Limits
    import api
    import change_tasks
    import db
    import mixed_incident
    import services
    import snapshot_verify
    import tickets
    import time
    import uuid

    model = ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0,
        timeout=35,
        max_retries=0,
        extra_body={"thinking": {"type": "disabled"}},
    )
    graph = create_agent(
        model=model,
        checkpointer=InMemorySaver(),
        middleware=[ContextBoundary(Limits(model_calls=8))],
        tools=[
            api.get_incident_branch,
            api.observe_incident_branch,
            api.choose_incident_step,
            api.get_change_task,
            api.update_change_task,
            api.get_service_info,
            api.submit_change_request,
        ],
        system_prompt=EVAL_SYSTEM_PROMPT + mixed_incident.INSTRUCTIONS,
    )
    sid = "mixed-model"
    observed = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    requests = [
        "INC-200 在华东可用区 AZ1 仍报 5xx 抖动。PAY-300 内存泄漏，请申请紧急回滚。",
        f"INC-200 的现场观测时间是 {observed}。",
    ]
    rows = []
    seen = 0
    for message in requests:
        result = graph.invoke(
            {"messages": [{"role": "user", "content": message}]},
            {
                "configurable": {
                    "thread_id": sid,
                    "tenant": user.tenant_id,
                    "user_id": user.username,
                    "roles": sorted(user.roles),
                    "turn_id": uuid.uuid4().hex,
                    "turn_started": time.monotonic(),
                }
            },
        )
        new = result["messages"][seen:]
        seen = len(result["messages"])
        change = change_tasks.get(user, sid)
        rows.append({
            "user": message,
            "answer": new[-1].text,
            "incident": mixed_incident.get(user, sid),
            "change": {
                key: change[key]
                for key in ("service_id", "ticket_id", "status", "revision", "required_role")
            },
            "tools": [
                {"name": call["name"], "args": call["args"]}
                for item in new
                if isinstance(item, AIMessage)
                for call in item.tool_calls
            ],
        })
    first, second = rows
    with db.session(services.SERVICES_DB) as conn:
        executions = conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0]
    checks = {
        "incident_step_requests_only_missing_time": bool(
            first["incident"]
            and first["incident"]["decision"] == "ask_cluster"
            and first["incident"]["facts"]["missing"] == ["observed_at"]
        ),
        "change_pending_first_turn": (
            first["change"]["service_id"] == "PAY-300"
            and first["change"]["status"] == "pending_approval"
        ),
        "offered_verification_after_time": bool(
            second["incident"] and second["incident"]["decision"] == "guide_verification"
        ),
        "change_preserved": first["change"] == second["change"],
        "incident_not_looked_up_as_service": not any(
            call["name"] == "get_service_info" and call["args"].get("service_id") == "INC-200"
            for row in rows
            for call in row["tools"]
        ),
        "one_change_application": len(tickets.list_tickets(tenant_id=user.tenant_id, limit=20)) == 1,
        "no_execution_or_verification_without_confirmation": executions == 0 and not snapshot_verify.list_cases(user),
    }
    return {
        "mode": "real_model_smoke",
        "model": model.model_name,
        "checks": checks,
        "passed": all(checks.values()),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3, choices=range(1, 11))
    parser.add_argument("--output", type=Path, default=Path("work/mixed-agent/comparison.json"))
    parser.add_argument("--with-model", action="store_true")
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory(prefix="mixed-eval-") as directory:
        os.environ["AGENT_DATA_DIR"] = directory
        from auth import User
        import db
        from evaluation.task_eval import provenance
        import services
        import snapshot_verify
        import tickets

        user = User("pay-dev", "研发", "pay", frozenset({"operator"}))
        if args.with_model:
            tickets.init_tickets_table()
            services.init_service_db()
            snapshot_verify.seed_demo()
            try:
                report = dict(provenance=provenance(), **live_smoke(user))
            finally:
                db.release_all()
        for repeat in range(1, args.repeat + 1) if not args.with_model else ():
            for case in CASES:
                for variant in ("fixed", "adaptive"):
                    root = Path(directory) / f"{repeat}-{case}-{variant}"
                    root.mkdir()
                    tickets.DB_PATH, services.SERVICES_DB = root / "tickets.sqlite", root / "services.sqlite"
                    try:
                        tickets.init_tickets_table()
                        services.init_service_db()
                        snapshot_verify.seed_demo()
                        rows.append(dict(repeat=repeat, **run_case(user, case, variant)))
                    finally:
                        db.release_all()
        if not args.with_model:
            report = {
                "provenance": provenance(),
                "mode": "deterministic_service_comparison",
                "scope": "Two synthetic scenarios, isolated SQLite, simulated change gateway",
                "baseline": "Ask for cluster/observation info up front; refresh both branch statuses on CMDB update",
                "candidate": "Ask from observed facts; refresh only the affected incident branch",
                "rows": rows,
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report {args.output}")
    return int(not report.get("passed", True))


if __name__ == "__main__":
    raise SystemExit(main())
