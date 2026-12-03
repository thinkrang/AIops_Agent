"""An operator chat can advance an incident snapshot verification and an independent service change."""
from datetime import datetime, timezone
import json

import pytest
from langchain.agents import create_agent

from agent_context import ContextBoundary
from auth import User
import change_service
import change_tasks
import db
import mixed_incident
import services
import snapshot_verify as incidents
import tickets
from test_detached_tasks import detached_api, say
from test_task_http import script, task_api


@pytest.fixture
def mixed_api(detached_api):
    api, client, _, model = detached_api
    incidents.seed_demo()
    token = client.post("/auth/login", json={"username": "pay-dev", "password": "demo1234"}).json()["access_token"]
    client.headers["Authorization"] = "Bearer " + token
    sid = client.post("/sessions", json={}).json()["id"]
    api.app.state.agent = create_agent(
        model=model,
        checkpointer=api.app.state.memory,
        middleware=[ContextBoundary()],
        tools=[
            api.get_incident_branch,
            api.observe_incident_branch,
            api.choose_incident_step,
            api.get_change_task,
            api.update_change_task,
            api.submit_change_request,
        ],
    )
    return api, client, sid, model


def test_mixed_chat_progresses_change_and_only_refreshes_incident(mixed_api):
    api, client, sid, model = mixed_api
    user = api.authenticate("pay-dev", "demo1234")
    script(
        model,
        ("get_incident_branch", {}),
        ("observe_incident_branch", {"incident_id": "INC-200", "cluster_code": "AZ1"}),
        ("choose_incident_step", {"action": "ask_cluster", "expected_revision": 1}),
        ("update_change_task", {"service_id": "PAY-300", "reason": "延迟毛刺", "intent": "apply", "expected_revision": 0}),
        ("submit_change_request", {"service_id": "PAY-300", "reason": "延迟毛刺", "task_revision": 1}),
    )
    events = say(client, sid, "INC-200 在可用区 AZ1 告警。PAY-300 延迟毛刺，请申请回滚")
    assert any(kind == "tool" and "not_started" in payload["text"] for kind, payload in events)
    approval = next(payload["actions"][0] for kind, payload in events if kind == "interrupt")
    initial = mixed_incident.get(user, sid)
    assert initial["facts"]["missing"] == ["observed_at"] and initial["decision"] == "ask_cluster"
    assert tickets.get_ticket(approval["approval_id"])["status"] == tickets.PENDING

    observed_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    script(
        model,
        ("get_incident_branch", {}),
        ("observe_incident_branch", {"incident_id": "INC-200", "observed_at": observed_at, "expected_revision": 2}),
        ("choose_incident_step", {"action": "guide_verification", "expected_revision": 3}),
    )
    say(client, sid, f"异常观测时间是 {observed_at}")
    branch = mixed_incident.get(user, sid)
    assert branch["decision"] == "guide_verification" and branch["observed_at"] == observed_at
    assert "cluster=AZ1" in branch["help_url"]
    assert not incidents.list_cases(user)

    submitted = client.post(
        "/verifications",
        json={"incident_id": "INC-200", "claim": "集群探针仍异常", "observed_at": observed_at, "cluster_code": "AZ1"},
    ).json()
    script(
        model,
        ("get_incident_branch", {}),
        ("observe_incident_branch", {"incident_id": "INC-200", "expected_revision": 4}),
        ("choose_incident_step", {"action": "wait_review", "expected_revision": 5}),
    )
    say(client, sid, "核验单提交了，看看状态")
    current = mixed_incident.get(user, sid)
    assert current["facts"]["case_status"] == "pending_review" and current["decision"] == "wait_review"
    assert current["facts"]["case_id"] == submitted["id"]
    response = client.post("/chat/resume", json={"thread_id": sid, "approval_id": approval["approval_id"], "decision": "approve"})
    assert response.status_code == 200
    original = tickets.get_ticket(approval["approval_id"])
    assert original["status"] == tickets.EXECUTED

    monitoring = next(item for item in incidents.inspect(user, "INC-200")["evidence"] if item["source"] == "monitoring")
    outcome = incidents.ingest_cmdb_evidence(
        "pay",
        "cmdb-update",
        dict(
            incident_id="INC-200",
            source_version=1,
            record_id="cmdb-inc200",
            status="recovered",
            deploy_ref=monitoring["deploy_ref"],
            recovered_at=monitoring["recovered_at"],
        ),
    )
    assert outcome["case_rechecked"]
    stale = mixed_incident.get(user, sid)
    assert stale["needs_recheck"] and stale["facts"] is None and stale["decision"] is None
    with pytest.raises(incidents.Conflict, match="请重新观察"):
        mixed_incident.choose(user, sid, current["revision"], "wait_review")
    script(
        model,
        ("get_incident_branch", {}),
        ("observe_incident_branch", {"incident_id": "INC-200", "expected_revision": 6}),
        ("choose_incident_step", {"action": "wait_review", "expected_revision": 7}),
    )
    say(client, sid, "CMDB 补传了，看看告警现在怎么处理")
    snapshot = client.get(f"/sessions/{sid}/messages").json()["incident_branch"]
    assert snapshot["upstream"]["cmdb"] == 1
    assert snapshot["facts"]["reason_code"] == "matching_recovery"
    reviewer = api.authenticate("pay-lead", "demo1234")
    current_case = incidents.detail(reviewer, submitted["id"])
    incidents.review(reviewer, current_case["id"], current_case["revision"],
                     outcome="self_healed_supported", note="已核对 CMDB 补传记录")
    script(
        model,
        ("get_incident_branch", {}),
        ("observe_incident_branch", {"incident_id": "INC-200", "expected_revision": 8}),
        ("choose_incident_step", {"action": "report_review", "expected_revision": 9}),
    )
    say(client, sid, "现在有复核结论了吗")
    assert mixed_incident.get(user, sid)["facts"]["case_outcome"] == "self_healed_supported"
    assert mixed_incident.get(user, sid)["decision"] == "report_review"
    assert tickets.get_ticket(approval["approval_id"]) == original
    with db.session(services.SERVICES_DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0] == 1
    with db.session(tickets.DB_PATH) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_tickets").fetchone()[0] == 1


def test_mixed_incident_scope_prerequisites_and_idempotence(mixed_api):
    api, _, sid, _ = mixed_api
    dev = api.authenticate("pay-dev", "demo1234")
    other = User("pay-other", "", "pay", frozenset({"operator"}))
    row = mixed_incident.observe(dev, sid, "INC-300")
    assert row["facts"]["reason_code"] == "matching_recovery"
    with pytest.raises(incidents.Conflict):
        mixed_incident.choose(dev, sid, row["revision"], "guide_verification")
    with pytest.raises(incidents.NotFound):
        mixed_incident.observe(other, sid, "INC-300")
    assert mixed_incident.get(other, sid) is None
    done = mixed_incident.choose(dev, sid, row["revision"], "explain")
    assert mixed_incident.observe(dev, sid, "INC-300") == done
    assert mixed_incident.choose(dev, sid, done["revision"], "explain") == done
    assert not incidents.list_cases(dev)


def test_model_contract_distinguishes_required_inputs_and_evidence_versions(mixed_api):
    api, _, sid, _ = mixed_api
    user = api.authenticate("pay-dev", "demo1234")
    config = {"configurable": {"thread_id": sid, "tenant": user.tenant_id, "user_id": user.username, "roles": ["operator"]}}
    state = json.loads(api.observe_incident_branch.invoke({"incident_id": "INC-300"}, config=config))
    assert state["next_step"] == state["decision"] == "explain" and state["required_fields"] == []
    assert mixed_incident.get(user, sid)["decision"] == "explain"
    assert "自愈恢复" in state["snapshot_finding"] and "upstream" not in state and "facts" not in state
    bad_choice = json.loads(api.choose_incident_step.invoke(
        {"action": "ask_cluster", "expected_revision": state["revision"]}, config=config))
    assert bad_choice["code"] == "conflict" and bad_choice["next_step"] == "explain"
    assert bad_choice["required_fields"] == [] and bad_choice["decision"] == "explain"
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("UPDATE mixed_incident_branches SET decision=NULL WHERE conversation_id=?", (sid,))
    recovered = mixed_incident.observe(user, sid, "INC-300", expected_revision=state["revision"])
    assert recovered["decision"] == "explain" and recovered["revision"] == state["revision"] + 1
    assert mixed_incident.observe(user, sid, "INC-300") == recovered

    second_sid = "other-incident-session"
    case = incidents.submit(user, "INC-400", "集群异常需核验", cluster_code="AZ1")
    reviewer = api.authenticate("pay-lead", "demo1234")
    incidents.review(reviewer, case["id"], case["revision"],
                     outcome="eligible_to_rollback", note="支持发起回滚")
    resolved = mixed_incident.agent_view(mixed_incident.observe(user, second_sid, "INC-400"))
    assert resolved["next_step"] == "report_review" and resolved["required_fields"] == []
    assert "回滚" in resolved["operator_next_action"] and "尚未执行回滚" in resolved["operator_next_action"]
    assert "upstream" not in resolved


def test_withdrawal_tool_reports_success_separately_from_ticket_storage_state(mixed_api):
    api, _, sid, _ = mixed_api
    user = api.authenticate("pay-dev", "demo1234")
    draft = change_tasks.update(user, sid, expected_revision=0, service_id="PAY-300", reason="延迟毛刺", intent="apply")
    ticket, _ = change_service.prepare_ticket(
        user, thread_id=sid, service_id="PAY-300", reason="延迟毛刺",
        task_revision=draft["revision"], approval_protocol="detached",
    )
    config = {"configurable": {"thread_id": sid, "tenant": user.tenant_id, "user_id": user.username, "roles": ["operator"]}}
    result = json.loads(api.withdraw_change_request.invoke({"approval_id": ticket["id"]}, config=config))
    assert result["ok"] is True and result["status"] == "withdrawn"
    assert tickets.get_ticket(ticket["id"])["status"] == tickets.REJECTED
    assert change_tasks.get(user, sid)["status"] == "cancelled"
    duplicate = json.loads(api.withdraw_change_request.invoke({"approval_id": ticket["id"]}, config=config))
    assert duplicate["ok"] is False and duplicate["code"] == "conflict"
