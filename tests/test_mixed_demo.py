"""Check the public offline replay routes against actual business state."""
import hashlib
import hmac
import json
import time

from fastapi.testclient import TestClient

import db
import services
from scripts.run_ops_demo import build_app
import snapshot_verify as incidents
import tickets
from test_task_http import task_api


def test_browser_replay_preserves_the_original_change(task_api, monkeypatch):
    api, _, _, _ = task_api
    incidents.seed_demo()
    monkeypatch.setenv("OPS_CMDB_KEYS", '{"pay":"demo-key"}')
    with TestClient(build_app(8765, "demo-key", mixed=True), base_url="http://127.0.0.1") as client:
        assert "脚本模型回放" in client.get("/").text
        assert client.get("/demo/mixed").json()["next"] == "start"
        assert client.post("/demo/mixed", json={"action": "arrival"}).status_code == 409

        def step(action):
            response = client.post("/demo/mixed", json={"action": action})
            assert response.status_code == 200, response.text
            return response.json()

        initial = step("start")
        assert initial["incident"]["required_fields"] == ["observed_at"]
        assert initial["change"]["status"] == tickets.PENDING
        ticket = tickets.get_ticket(initial["change"]["ticket_id"])
        assert step("start") == initial

        arrived = step("arrival")
        assert arrived["incident"]["decision"] == "guide_verification"
        assert "observed=" in arrived["incident"]["help_url"]
        assert not arrived["incident"].get("case_id")

        submitted = step("submit")
        assert submitted["incident"]["case_status"] == "pending_review"
        assert client.post("/demo/mixed", json={"action": "refresh"}).status_code == 409

        operator = api.authenticate("pay-dev", "demo1234")
        monitoring = next(
            row for row in incidents.inspect(operator, "INC-200")["evidence"] if row["source"] == "monitoring"
        )
        event = json.dumps({
            "event_id": "test-cmdb-2",
            "incident_id": "INC-200",
            "source_version": 2,
            "record_id": "cmdb-test",
            "status": "recovered",
            "deploy_ref": monitoring["deploy_ref"],
            "recovered_at": monitoring["recovered_at"],
        }).encode("utf-8")
        stamp = str(int(time.time()))
        signature = hmac.new(b"demo-key", f"pay.{stamp}.".encode() + event, hashlib.sha256).hexdigest()
        response = client.post(
            "/cmdb-evidence/pay/webhook",
            content=event,
            headers={
                "X-Ops-Timestamp": stamp,
                "X-Ops-Signature": signature,
                "Content-Type": "application/json",
            },
        )
        assert response.json()["case_rechecked"] is True
        assert client.get("/demo/mixed").json()["incident"]["needs_recheck"] is True

        final = step("refresh")
        assert final["incident"]["reason_code"] == "matching_recovery"
        assert final["next"] is None and final["change"] == initial["change"]
        assert any(item["code"] == "conflict" for item in final["trace"][-1]["tools"])
        assert tickets.get_ticket(ticket["id"]) == ticket
        with db.session(services.SERVICES_DB) as conn:
            assert conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0] == 0
