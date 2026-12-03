"""Authenticated HTTP, rule boundaries and concurrent review using real SQLite."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import hashlib
import hmac
import json
import time
from urllib.parse import urlencode

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import db
import snapshot_verify as incidents
import tickets
from auth import User, create_access_token
from verification_api import router

OPERATOR = User("pay-dev", "研发", "pay", frozenset({"operator"}))
REVIEWER = User("pay-lead", "主管", "pay", frozenset({"approver"}))
REVIEWER_2 = User("pay-approver", "审批员", "pay", frozenset({"approver"}))
OUTSIDER = User("trade-dev", "外租户", "trade", frozenset({"operator", "approver"}))


@pytest.fixture
def snapshot_db(tmp_path, monkeypatch):
    monkeypatch.setattr(tickets, "DB_PATH", tmp_path / "tickets.sqlite")
    tickets.init_tickets_table()
    incidents.seed_demo()
    yield
    db.release_all()


def headers(user):
    return {"Authorization": "Bearer " + create_access_token(user)}


def cluster_url(incident, cluster, observed):
    return f"/incidents/{incident}/cluster-check?" + urlencode({"cluster_code": cluster, "observed_at": observed})


def send_event(client, event, tenant="pay", *, signing_tenant=None, key="pay-demo-key"):
    stamp = str(int(time.time()))
    payload = json.dumps(event).encode()
    signed = f"{signing_tenant or tenant}.{stamp}.".encode() + payload
    signature = hmac.new(key.encode(), signed, hashlib.sha256).hexdigest()
    return client.post(f"/cmdb-evidence/{tenant}/webhook", content=payload, headers={
        "X-Ops-Timestamp": stamp, "X-Ops-Signature": signature,
    })


def test_cluster_guidance_and_maintenance_window_belong_to_selected_cluster(snapshot_db):
    app = FastAPI()
    app.include_router(router)
    daytime = incidents._now().astimezone(incidents.SERVICE_TZ).replace(hour=13)
    evening = daytime.replace(hour=22, minute=0, second=0)
    with TestClient(app, headers=headers(OPERATOR)) as client:
        def step(cluster, when):
            response = client.get(cluster_url("INC-100", cluster, when))
            assert response.status_code == 200, response.text
            return response.json()["cluster"]["next_step"]

        assert step("OTHER", daytime) == "change_cluster"
        assert step("AZ1", evening) == "change_time"
        assert step("AZ1", daytime) == "eligible_at_cluster"
        assert step("AZ2", daytime) == "confirm_maintenance"
        with db.session(tickets.DB_PATH) as conn:
            conn.execute(
                "INSERT INTO maintenance_windows VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("pay", "INC-100", "AZ2", "MW-100", (daytime - timedelta(minutes=10)).isoformat(),
                 (daytime + timedelta(minutes=30)).isoformat(), "confirmed"),
            )
        assert step("AZ2", daytime) == "eligible_at_cluster"
        assert step("AZ2", daytime + timedelta(minutes=30)) == "confirm_maintenance"
        assert client.get(cluster_url("INC-100", "AZ2", "2026-01-01T13:00")).status_code == 422
        assert client.get(cluster_url("INC-100", "AZ2", daytime), headers=headers(OUTSIDER)).status_code == 404
        assert client.get("/verifications").json() == {"cases": []}
        response = client.post("/verifications", json={
            "incident_id": "INC-100", "cluster_code": "AZ2", "observed_at": daytime.isoformat(), "claim": "节点调度异常",
        })
        assert response.json()["status"] == "pending_review"
        detail = client.get("/verifications/" + response.json()["id"]).json()
        assert detail["events"][0]["detail"]["cluster"]["maintenance_window"]["window_id"] == "MW-100"


def test_late_cmdb_event_rechecks_only_affected_case(snapshot_db, monkeypatch):
    monkeypatch.setenv("OPS_CMDB_KEYS", '{"pay":"pay-demo-key","trade":"trade-demo-key"}')
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        dev, reviewer = headers(OPERATOR), headers(REVIEWER)
        when = incidents._now().isoformat()
        in_cluster = client.get(cluster_url("INC-200", "AZ1", when), headers=dev).json()
        assert in_cluster["cluster"]["next_step"] == "submit_verification"
        assert client.get("/verifications", headers=dev).json() == {"cases": []}
        case = client.post("/verifications", headers=dev, json={
            "incident_id": "INC-200", "cluster_code": "AZ1", "observed_at": when,
            "claim": "监控已恢复但 CMDB 仍报降级",
        }).json()
        unrelated = incidents.submit(OPERATOR, "INC-400", "缺少 CMDB 快照")
        same_number_other_tenant = incidents.submit(OUTSIDER, "INC-200", "核对我的告警")
        monitoring = next(row for row in in_cluster["evidence"] if row["source"] == "monitoring")
        event = {
            "event_id": "late-v2", "incident_id": "INC-200", "source_version": 2,
            "record_id": "cmdb-200-corrected", "status": "recovered",
            "deploy_ref": monitoring["deploy_ref"], "recovered_at": monitoring["recovered_at"],
        }
        assert send_event(client, event, tenant="trade", signing_tenant="pay", key="trade-demo-key").status_code == 401
        assert send_event(client, event, key="wrong").status_code == 401
        assert send_event(client, event).json() == {"status": "applied", "case_rechecked": True}
        assert send_event(client, event).json() == {"status": "duplicate", "case_rechecked": False}
        assert send_event(client, dict(event, record_id="tampered")).status_code == 409
        assert send_event(client, dict(event, event_id="same-version", record_id="different")).status_code == 409
        older = {
            "event_id": "late-v1", "incident_id": "INC-200", "source_version": 1,
            "record_id": "cmdb-200-old", "status": "degraded",
        }
        assert send_event(client, older).json() == {"status": "ignored_old_version", "case_rechecked": False}
        assert incidents.detail(OPERATOR, unrelated["id"])["revision"] == 1
        assert incidents.detail(OUTSIDER, same_number_other_tenant["id"])["revision"] == 1
        path = "/verifications/" + case["id"]
        decision = {"expected_revision": 1, "outcome": "self_healed_supported", "note": "已复核补传流水"}
        assert client.post(path + "/decision", headers=reviewer, json=decision).status_code == 409
        detail = client.get(path, headers=dev).json()
        assert detail["revision"] == 2 and detail["assessment"]["reason_code"] == "matching_recovery"
        assert detail["events"][0]["detail"]["cluster"]["cluster_code"] == "AZ1"
        assert [e["kind"] for e in detail["events"]] == ["case_submitted", "cmdb_evidence_rechecked"]
        assert client.post(path + "/decision", headers=reviewer, json=dict(decision, expected_revision=2)).status_code == 200
        assert client.get(path, headers=dev).json()["outcome"] == "self_healed_supported"
        assert send_event(client, dict(older, event_id="corrected-v3", source_version=3)).json()["case_rechecked"]
        reopened = client.get(path, headers=dev).json()
        assert reopened["status"] == "pending_recheck" and reopened["outcome"] is None
        assert reopened["events"][3]["detail"]["previous_resolution"]["outcome"] == "self_healed_supported"
        assert reopened["events"][2]["detail"]["outcome"] == "self_healed_supported"
        queue = client.get("/verifications?queue=true", headers=reviewer).json()["cases"]
        assert {row["id"] for row in queue} == {case["id"], unrelated["id"]}


def test_http_workflow(snapshot_db):
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        body = {"incident_id": "INC-200", "claim": "集群报错未自愈，需复核快照。"}
        assert client.get("/incidents").status_code == 401
        assert client.get("/incidents/INC-100/assessment", headers=headers(OUTSIDER)).status_code == 404
        dev, reviewer = headers(OPERATOR), headers(REVIEWER)
        assessment = client.get("/incidents/INC-200/assessment", headers=dev).json()
        assert assessment["recommendation"] == "manual_review"
        assert assessment["reason_code"] == "status_mismatch"
        response = client.post("/verifications", headers=dev, json=body)
        assert response.status_code == 200, response.text
        case = response.json()
        assert case["status"] == "pending_review" and case["outcome"] is None
        assert client.post("/verifications", headers=dev, json=body).json()["id"] == case["id"]
        path = "/verifications/" + case["id"]
        decision = {"expected_revision": 1, "outcome": "eligible_to_rollback", "note": "已确认仍持续报错"}
        assert client.get(path, headers=headers(OUTSIDER)).status_code == 404
        assert client.post(path + "/decision", headers=headers(OUTSIDER), json=decision).status_code == 404
        assert client.post(path + "/decision", headers=dev, json=decision).status_code == 403
        assert client.get("/verifications?queue=true", headers=dev).status_code == 403
        assert client.get("/verifications?queue=true", headers=reviewer).json()["cases"][0]["id"] == case["id"]
        resolved = client.post(path + "/decision", headers=reviewer, json=decision)
        assert resolved.status_code == 200, resolved.text
        assert client.post(path + "/decision", headers=reviewer, json=decision).status_code == 409
        assert client.get("/verifications?queue=true", headers=reviewer).json()["cases"] == []
        detail = client.get(path, headers=dev).json()
        assert detail["outcome"] == "eligible_to_rollback" and detail["reviewer_id"] == REVIEWER.username
        assert [e["kind"] for e in detail["events"]] == ["case_submitted", "review_resolved"]
        assert detail["events"][0]["detail"]["assessment"]["incident"]["policy_version"] == "ops-sla-v2"
        incidents.seed_demo()
        assert client.get(path, headers=dev).json() == detail
        assert client.get("/incidents/INC-200/assessment", headers=headers(OUTSIDER)).json()["reason_code"] == "degraded_and_actionable"
    with db.session(tickets.DB_PATH) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_tickets").fetchone()[0] == 0


@pytest.mark.parametrize(("incident_id", "reason", "status"), [
    ("INC-100", "degraded_and_actionable", "resolved"),
    ("INC-300", "matching_recovery", "pending_review"),
    ("INC-400", "missing_source", "pending_review"),
    ("INC-500", "window_expired", "pending_review"),
])
def test_disputed_or_incomplete_evidence_stays_reviewable(snapshot_db, incident_id, reason, status):
    case = incidents.submit(OPERATOR, incident_id, "集群错误率仍高")
    assert case["assessment"]["reason_code"] == reason
    assert case["status"] == status
    assert case["outcome"] == ("eligible_to_rollback" if status == "resolved" else None)


def test_versioned_policy_uses_the_incidents_rule(snapshot_db):
    monitoring = next(r for r in incidents.inspect(OPERATOR, "INC-300")["evidence"] if r["source"] == "monitoring")
    cmdb_time = datetime.fromisoformat(monitoring["recovered_at"]) + timedelta(minutes=3)
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("""UPDATE incident_evidence SET recovered_at=? WHERE tenant_id='pay'
            AND incident_id='INC-300' AND source='cmdb'""", (cmdb_time.isoformat(),))
    assert incidents.inspect(OPERATOR, "INC-300")["reason_code"] == "recovery_time_mismatch"
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("UPDATE monitored_incidents SET policy_version='ops-sla-v1' WHERE tenant_id='pay' AND incident_id='INC-300'")
    assert incidents.inspect(OPERATOR, "INC-300")["reason_code"] == "matching_recovery"


def test_old_evidence_cannot_be_approved_and_refresh_is_audited(snapshot_db):
    case = incidents.submit(OPERATOR, "INC-200", "复核异常")
    with db.session(tickets.DB_PATH) as conn:
        conn.execute("""UPDATE incident_evidence SET status='degraded', deploy_ref=NULL, recovered_at=NULL
            WHERE tenant_id='pay' AND incident_id='INC-200' AND source='monitoring'""")
    with pytest.raises(incidents.Conflict, match="现场状态已变化"):
        incidents.review(REVIEWER, case["id"], 1, outcome="self_healed_supported", note="看了旧记录")
    refreshed = incidents.review(REVIEWER, case["id"], 1)
    assert refreshed["revision"] == 2 and refreshed["assessment"]["reason_code"] == "degraded_and_actionable"
    assert incidents.review(REVIEWER, case["id"], 2)["revision"] == 2
    with pytest.raises(incidents.Conflict):
        incidents.review(REVIEWER, case["id"], 1, outcome="eligible_to_rollback", note="旧版本")
    incidents.review(REVIEWER, case["id"], 2, outcome="eligible_to_rollback", note="双方均显示降级")
    events = incidents.detail(OPERATOR, case["id"])["events"]
    assert [e["revision"] for e in events] == [1, 2, 3]
    assert events[0]["detail"]["assessment"]["reason_code"] == "status_mismatch"
    assert events[1]["detail"]["assessment"]["reason_code"] == "degraded_and_actionable"


def test_review_is_same_tenant_non_owner_and_only_one_reviewer_wins(snapshot_db):
    case = incidents.submit(OPERATOR, "INC-400", "CMDB 未补齐部署事件")
    operator_approver = User(OPERATOR.username, "", OPERATOR.tenant_id, frozenset({"approver"}))
    assert incidents.list_cases(operator_approver, queue=True) == []
    with pytest.raises(incidents.Forbidden):
        incidents.review(operator_approver, case["id"], 1, outcome="eligible_to_rollback", note="本人")

    def attempt(actor):
        try:
            incidents.review(actor, case["id"], 1, outcome="insufficient_evidence", note="仍缺 CMDB 记录")
            return "resolved"
        except incidents.Conflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, (REVIEWER, REVIEWER_2))) == ["conflict", "resolved"]
    assert [e["kind"] for e in incidents.detail(OPERATOR, case["id"])["events"]].count("review_resolved") == 1
