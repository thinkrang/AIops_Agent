from concurrent.futures import ThreadPoolExecutor

import pytest

import change_service
import change_tasks
import db
import services
import tickets
from auth import User
from test_change_workflow import workflow


USER = User("pay-dev", "研发", "pay", frozenset({"operator"}))


def intake(service_id="PAY-400", reason="核心接口 5xx 暴增", **kwargs):
    return change_service.request_service_change(
        USER, thread_id="intake", service_id=service_id, reason=reason, **kwargs,
    )


def test_concurrent_intake_returns_one_pending_approval(workflow):
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(lambda _: intake(), range(8)))
    assert len({row["id"] for row in rows}) == 1
    assert {row["status"] for row in rows} == {"pending_approval"}
    assert {row["required_role"] for row in rows} == {"approver"}
    assert len(change_tasks.history(USER, "intake")) == 1
    assert intake(expected_revision=0)["id"] == rows[0]["id"]
    with db.session(services.SERVICES_DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0] == 0
    with pytest.raises(change_service.ApprovalForbidden):
        change_service.decide(USER, approval_id=rows[0]["id"], thread_id="intake", decision="approve")


def test_wrong_owner_and_ineligible_service_leave_no_draft(workflow):
    with pytest.raises(services.ServiceNotFound):
        intake("PAY-100")
    with db.session(services.SERVICES_DB) as conn:
        conn.execute("UPDATE services SET freeze_window_at='2000-01-01 00:00:00' WHERE service_id='PAY-300'")
    with pytest.raises(services.ChangeDenied, match="封网冻结期"):
        intake("PAY-300")
    assert change_tasks.get(USER, "intake")["revision"] == 0
    assert change_tasks.history(USER, "intake") == []
    assert tickets.list_tickets() == []


def test_failed_correction_keeps_old_approval_and_revision(workflow, monkeypatch):
    old = intake()
    with pytest.raises(change_tasks.TaskConflict):
        intake("PAY-300", "延迟毛刺")
    create = tickets.create_ticket

    def fail_after_insert(*args, **kwargs):
        create(*args, **kwargs)
        raise OSError("simulated failure before commit")

    with monkeypatch.context() as patch:
        patch.setattr(tickets, "create_ticket", fail_after_insert)
        with pytest.raises(OSError):
            intake("PAY-300", "延迟毛刺", expected_revision=1)
    assert change_tasks.get(USER, "intake")["ticket_id"] == old["id"]
    assert tickets.get_ticket(old["id"])["status"] == "pending_approval"
    assert len(tickets.list_tickets()) == 1
    new = intake("PAY-300", "延迟毛刺", expected_revision=1)
    assert new["required_role"] == "operator" and new["task_revision"] == 2
    assert intake("PAY-300", "延迟毛刺", expected_revision=1)["id"] == new["id"]
    assert tickets.get_ticket(old["id"])["status"] == "rejected"
    with pytest.raises(change_tasks.TaskConflict):
        intake("PAY-400", expected_revision=1)
