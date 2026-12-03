import json
import os
import subprocess
import sys

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

import change_flow
import change_service
import change_tasks
import db
import services
import tickets
from auth import User


@pytest.fixture
def flow_db(tmp_path, monkeypatch):
    monkeypatch.setattr(tickets, "DB_PATH", tmp_path / "tickets.sqlite")
    monkeypatch.setattr(services, "SERVICES_DB", tmp_path / "services.sqlite")
    tickets.init_tickets_table()
    services.init_service_db()
    user = User("pay-lead", "值班主管", "pay", frozenset({"operator"}))
    change_tasks.update(user, "conversation", expected_revision=0, service_id="PAY-100", reason="核心接口报错", intent="apply")
    ticket, _ = change_service.prepare_ticket(user, thread_id="conversation", service_id="PAY-100", reason="核心接口报错", task_revision=1, approval_protocol="detached")
    yield user, ticket, tmp_path / "flow.sqlite"
    db.release_all()


def test_real_process_restart_resumes_approved_workflow(flow_db):
    user, ticket, memory_path = flow_db
    with SqliteSaver.from_conn_string(str(memory_path)) as saver:
        graph = change_flow.build(saver)
        change_flow.settle(graph, ticket)
        assert graph.get_state(change_flow.config(ticket["id"])).next
    change_service.decide(user, approval_id=ticket["id"], thread_id="conversation", decision="approve")
    env = dict(os.environ, AGENT_DATA_DIR=str(memory_path.parent), PYTHONIOENCODING="utf-8")
    code = """
import json, sys
from langgraph.checkpoint.sqlite import SqliteSaver
import change_flow, tickets
with SqliteSaver.from_conn_string(sys.argv[1]) as saver:
    graph = change_flow.build(saver)
    ticket = change_flow.settle(graph, tickets.get_ticket(sys.argv[2]))
    print(json.dumps(dict(status=ticket['status'], execution_ref=ticket['execution_ref'], pending=bool(graph.get_state(change_flow.config(ticket['id'])).next))))
"""
    proc = subprocess.run([sys.executable, "-c", code, str(memory_path), ticket["id"]],
                          env=env, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["status"] == "executed" and result["execution_ref"] and not result["pending"]
    with db.session(services.SERVICES_DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0] == 1


def test_lost_result_then_checkpoint_reopen_does_not_repeat_change(flow_db, monkeypatch):
    user, ticket, memory_path = flow_db
    with SqliteSaver.from_conn_string(str(memory_path)) as saver:
        graph = change_flow.build(saver)
        change_flow.settle(graph, ticket)
        change_service.decide(user, approval_id=ticket["id"], thread_id="conversation", decision="approve")

        def crash(*args, **kwargs):
            raise OSError("下游成功、工单完成前退出")

        with monkeypatch.context() as patch:
            patch.setattr(tickets, "mark_executed", crash)
            with pytest.raises(OSError):
                change_flow.settle(graph, tickets.get_ticket(ticket["id"]))
        assert tickets.get_ticket(ticket["id"])["status"] == "executing"
    with SqliteSaver.from_conn_string(str(memory_path)) as saver:
        graph = change_flow.build(saver)
        final = change_flow.settle(graph, tickets.get_ticket(ticket["id"]))
        assert final["status"] == "executed"
        assert not graph.get_state(change_flow.config(ticket["id"])).next
    with db.session(services.SERVICES_DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0] == 1
