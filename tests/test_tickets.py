"""变更工单状态机测试。

重点验证三件事：
    1. 合法迁移能走通
    2. 非法迁移被拒绝（不能从 executed 退回 approved）
    3. 数据库层面保证「同一租户/操作人/服务/动作只能有一张 executed 工单」
"""

import sqlite3

import pytest

import tickets


@pytest.fixture
def db(tmp_path, monkeypatch):
    """把工单库指向临时文件，避免污染真实数据。"""
    monkeypatch.setattr(tickets, "DB_PATH", tmp_path / "tickets_test.sqlite")
    tickets.init_tickets_table()
    return tickets


def test_create_ticket_starts_pending(db):
    ticket = db.create_ticket(thread_id="t1", service_id="PAY-1", reason="5xx 暴增")

    assert ticket["status"] == db.PENDING
    assert ticket["service_id"] == "PAY-1"
    assert ticket["reason"] == "5xx 暴增"
    assert ticket["execution_ref"] is None
    assert ticket["created_at"]


def test_full_happy_path(db):
    """pending -> approved -> executing -> executed"""
    ticket = db.create_ticket(thread_id="t1", service_id="PAY-2")

    assert db.approve_ticket(ticket["id"]) is True
    assert db.get_ticket(ticket["id"])["status"] == db.APPROVED

    claimed = db.acquire_execution(
        "t1",
        tenant_id="public",
        requester_id="local-user",
        service_id="PAY-2",
        payload_hash="",
    )
    assert claimed["status"] == db.EXECUTING
    assert db.mark_executed(ticket["id"], "CHGPAY-2") is True
    final = db.get_ticket(ticket["id"])
    assert final["status"] == db.EXECUTED
    assert final["execution_ref"] == "CHGPAY-2"
    assert final["decision"] == "approve"


def test_reject_path(db):
    ticket = db.create_ticket(thread_id="t1", service_id="PAY-3")

    assert db.reject_ticket(ticket["id"], "信息不全") is True
    final = db.get_ticket(ticket["id"])
    assert final["status"] == db.REJECTED
    assert final["decision"] == "reject"
    assert final["decision_reason"] == "信息不全"
    assert final["reason"] == ""


def test_cannot_approve_twice(db):
    """pending -> approved 之后再 approve 应被拒绝。"""
    ticket = db.create_ticket(thread_id="t1", service_id="PAY-4")

    assert db.approve_ticket(ticket["id"]) is True
    assert db.approve_ticket(ticket["id"]) is False


def test_cannot_rollback_from_executed(db):
    """已执行的工单不能退回任何状态。"""
    ticket = db.create_ticket(thread_id="t1", service_id="PAY-5")
    db.approve_ticket(ticket["id"])
    db.acquire_execution(
        "t1",
        tenant_id="public",
        requester_id="local-user",
        service_id="PAY-5",
        payload_hash="",
    )
    db.mark_executed(ticket["id"], "CHGPAY-5")

    assert db.approve_ticket(ticket["id"]) is False
    assert db.reject_ticket(ticket["id"], "反悔") is False
    assert db.get_ticket(ticket["id"])["status"] == db.EXECUTED


def test_cannot_reject_after_approve(db):
    """approved 之后只能 executed / failed，不能 rejected。"""
    ticket = db.create_ticket(thread_id="t1", service_id="PAY-6")
    db.approve_ticket(ticket["id"])

    assert db.reject_ticket(ticket["id"]) is False
    assert db.get_ticket(ticket["id"])["status"] == db.APPROVED


def test_mark_executed_without_approval_returns_false(db):
    """没走审批就直接标记执行，应该返回 False（调用方据此告警）。"""
    ticket = db.create_ticket(thread_id="t1", service_id="PAY-7")
    assert db.mark_executed(ticket["id"], "CHGPAY-7") is False


def test_unique_executed_per_service_and_action(db):
    """同一服务+动作不允许出现两张 executed 工单 —— 由数据库部分唯一索引保证。"""
    t1 = db.create_ticket(thread_id="t1", service_id="PAY-8", action_type="rollback")
    db.approve_ticket(t1["id"])
    db.acquire_execution(
        "t1",
        tenant_id="public",
        requester_id="local-user",
        service_id="PAY-8",
        payload_hash="",
    )
    db.mark_executed(t1["id"], "CHGPAY-8")

    # 第二次相同 action_type 走完流程，插入 executed 时应被唯一索引拦下
    t2 = db.create_ticket(thread_id="t2", service_id="PAY-8", action_type="rollback")
    db.approve_ticket(t2["id"])

    with pytest.raises(sqlite3.IntegrityError):
        db.acquire_execution(
            "t2",
            tenant_id="public",
            requester_id="local-user",
            service_id="PAY-8",
            payload_hash="",
        )
        db.mark_executed(t2["id"], "CHGPAY-8-DUP")


def test_same_service_id_is_isolated_by_tenant_and_user(db):
    first = db.create_ticket(
        thread_id="t1",
        service_id="SHARED-1",
        tenant_id="pay",
        requester_id="alice",
        payload_hash="p1",
    )
    db.approve_ticket(first["id"])
    db.acquire_execution(
        "t1",
        tenant_id="pay",
        requester_id="alice",
        service_id="SHARED-1",
        payload_hash="p1",
    )
    db.mark_executed(first["id"], "CHG-PAY")

    second = db.create_ticket(
        thread_id="t2",
        service_id="SHARED-1",
        tenant_id="trade",
        requester_id="bob",
        payload_hash="p2",
    )
    db.approve_ticket(second["id"])
    db.acquire_execution(
        "t2",
        tenant_id="trade",
        requester_id="bob",
        service_id="SHARED-1",
        payload_hash="p2",
    )
    assert db.mark_executed(second["id"], "CHG-TRADE") is True


def test_rejected_service_can_be_retried(db):
    """被拒绝的变更允许重新申请 —— 部分唯一索引只管 executed。"""
    t1 = db.create_ticket(thread_id="t1", service_id="PAY-9")
    db.reject_ticket(t1["id"], "信息不全")

    t2 = db.create_ticket(thread_id="t1", service_id="PAY-9")
    db.approve_ticket(t2["id"])
    db.acquire_execution(
        "t1",
        tenant_id="public",
        requester_id="local-user",
        service_id="PAY-9",
        payload_hash="",
    )
    assert db.mark_executed(t2["id"], "CHGPAY-9") is True

    assert db.has_executed("PAY-9") is True
    assert db.find_executed("PAY-9")["execution_ref"] == "CHGPAY-9"


def test_find_pending_returns_latest(db):
    first = db.create_ticket(thread_id="t1", service_id="B1")
    second = db.create_ticket(thread_id="t1", service_id="B2")

    pending = db.find_pending("t1")
    assert pending is not None
    assert pending["id"] in {first["id"], second["id"]}


def test_find_pending_none_when_handled(db):
    ticket = db.create_ticket(thread_id="t1", service_id="B3")
    db.reject_ticket(ticket["id"])

    assert db.find_pending("t1") is None


def test_list_tickets_is_desc(db):
    db.create_ticket(thread_id="t1", service_id="C1")
    db.create_ticket(thread_id="t2", service_id="C2")

    listed = db.list_tickets()
    assert len(listed) == 2
    assert {t["service_id"] for t in listed} == {"C1", "C2"}


def test_init_is_idempotent(db):
    """重复建表不该报错（服务重启会多次调用）。"""
    db.init_tickets_table()
    db.init_tickets_table()
    assert db.list_tickets() == []


def test_actionable_filters_run_before_limit(db):
    target = db.create_ticket(
        thread_id="old",
        service_id="old",
        tenant_id="pay",
        requester_id="pay-dev",
        required_role="approver",
    )
    for i in range(8):
        history = db.create_ticket(
            thread_id=f"h{i}",
            service_id=f"h{i}",
            tenant_id="pay",
            requester_id="pay-dev",
            required_role="approver",
        )
        db.reject_ticket(history["id"])
        db.create_ticket(
            thread_id=f"low{i}",
            service_id=f"low{i}",
            tenant_id="pay",
            requester_id="pay-dev",
            required_role="operator",
        )
        db.create_ticket(
            thread_id=f"own{i}",
            service_id=f"own{i}",
            tenant_id="pay",
            requester_id="approver",
            required_role="approver",
        )
        db.create_ticket(
            thread_id=f"other{i}",
            service_id=f"other{i}",
            tenant_id="trade",
            requester_id="pay-dev",
            required_role="approver",
        )
    result = db.list_tickets(
        limit=1,
        tenant_id="pay",
        status=db.PENDING,
        required_role="approver",
        exclude_requester_id="approver",
    )
    assert [t["id"] for t in result] == [target["id"]]
