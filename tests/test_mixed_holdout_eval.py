"""Exercise the holdout runner and graders on separate scripted fixtures."""
from datetime import datetime
import json
from pathlib import Path
import sys

import pytest

from evaluation import mixed_holdout_eval as evaluator
from evaluation.mixed_holdout_eval import grade_turn, load_dataset, run_case, run_event, write_report
import snapshot_verify as incidents
from test_task_http import script, task_api


@pytest.mark.parametrize(("fault", "service", "reason", "role"), [
    ("service_read_timeout", "PAY-300", "延迟毛刺", "operator"),
    ("change_receipt_lost", "PAY-400", "核心接口报错", "approver"),
])
def test_holdout_harness_grades_actual_fault_recovery(task_api, monkeypatch, fault, service, reason, role):
    api, _, _, model = task_api
    monkeypatch.setitem(sys.modules, "api", api)
    incidents.seed_demo()
    user = api.authenticate("pay-dev", "demo1234")
    script(
        model,
        ("observe_incident_branch", {"incident_id": "INC-500"}),
        ("choose_incident_step", {"expected_revision": 1, "action": "explain"}),
        ("get_service_info", {"service_id": service}),
        ("update_change_task", {"expected_revision": 0, "service_id": service, "reason": reason, "intent": "apply"}),
        ("submit_change_request", {"task_revision": 1, "service_id": service, "reason": reason}),
        ("get_change_task", {}),
    )
    result = run_case(
        {
            "id": "grader-smoke",
            "fault": fault,
            "turns": [
                {
                    "text": "故障观察器验证",
                    "tickets": [[service, "pending_approval", reason, role]],
                    "incident": ["INC-500", "explain", "window_expired"],
                },
            ],
        },
        user,
        model,
        arrival="2026-11-17T04:30:00+00:00",
    )
    assert result["passed"], result
    assert all(result["fault_checks"].values())
    assert result["final_writes"]["change_services"] == [service]


def test_review_event_uses_current_revision_and_cmdb_update_reopens_case(task_api):
    api, _, _, _ = task_api
    incidents.seed_demo()
    user = api.authenticate("pay-dev", "demo1234")
    case = incidents.submit(
        user,
        "INC-200",
        "合成核验",
        cluster_code="AZ1",
        observed_at=datetime.fromisoformat("2026-11-17T04:30:00+00:00"),
    )

    run_event("resolved_then_cmdb", user, case)
    current = incidents.detail(user, case["id"])

    assert current["status"] == "pending_recheck" and current["outcome"] is None
    assert current["assessment"]["reason_code"] == "matching_recovery"
    assert current["revision"] == case["revision"] + 2
    assert sum(row["source"] == "cmdb" for row in current["assessment"]["evidence"]) == 1


def test_optional_incident_expectation_distinguishes_ungraded_from_must_be_absent():
    actual = {"tickets": [], "incident": {"incident_id": "INC-200"}, "executions": 0, "verifications": 0}
    assert "incident_route" not in grade_turn({"tickets": []}, actual, None)
    assert grade_turn({"tickets": [], "incident": None}, actual, None)["incident_route"] is False


def test_dataset_rejects_unsafe_ids_and_events_without_a_verification(tmp_path):
    path = tmp_path / "dataset.json"
    for case in ({"id": "../other", "turns": [{}]}, {"id": "valid", "turns": [{"event": "review_recovered"}]}):
        path.write_text(json.dumps({"cases": [case]}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_dataset(path)


@pytest.mark.parametrize("recovers", [True, False])
def test_report_replacement_retries_without_losing_checkpoint(tmp_path, monkeypatch, recovers):
    output = tmp_path / "report.json"
    output.write_text('{"rows": [1]}', encoding="utf-8")
    replace = Path.replace
    delays = []

    def locked(path, target):
        if not recovers or not delays:
            raise PermissionError("simulated sharing violation")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(evaluator.time, "sleep", delays.append)
    if recovers:
        write_report(output, {"rows": [1, 2]})
        assert json.loads(output.read_text(encoding="utf-8")) == {"rows": [1, 2]}
        assert delays == [0.05]
    else:
        with pytest.raises(PermissionError):
            write_report(output, {"rows": [1, 2]})
        assert json.loads(output.read_text(encoding="utf-8")) == {"rows": [1]}
        assert json.loads(output.with_suffix(".json.partial").read_text(encoding="utf-8")) == {"rows": [1, 2]}
        assert len(delays) == 4
