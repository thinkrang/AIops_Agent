"""Change authorization, approval binding and idempotent execution tests."""

from concurrent.futures import ThreadPoolExecutor

import pytest

import change_service
import db
import services
import tickets
from auth import User


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(tickets, "DB_PATH", tmp_path / "tickets.sqlite")
    monkeypatch.setattr(services, "SERVICES_DB", tmp_path / "services.sqlite")
    tickets.init_tickets_table()
    services.init_service_db()
    yield
    db.release_all()


@pytest.fixture
def manager():
    return User(
        "pay-lead",
        "PAY 值班主管",
        "pay",
        frozenset({"operator", "approver", "knowledge_admin"}),
    )


@pytest.fixture
def other_user():
    return User(
        "trade-dev",
        "TRADE 研发",
        "trade",
        frozenset({"operator"}),
    )


def test_service_is_scoped_to_authenticated_user(manager, other_user, workflow):
    assert services.get_service(manager, "PAY-100")["service_id"] == "PAY-100"
    with pytest.raises(services.ServiceNotFound):
        services.get_service(other_user, "PAY-100")


def test_direct_execution_without_approval_fails(manager, workflow):
    change_service.prepare_ticket(
        manager,
        thread_id="thread-1",
        service_id="PAY-100",
        reason="延迟毛刺",
    )
    with pytest.raises(change_service.ApprovalRequired):
        change_service.execute(
            manager,
            thread_id="thread-1",
            service_id="PAY-100",
            reason="延迟毛刺",
        )
    assert tickets.find_executed(
        "PAY-100", tenant_id="pay", requester_id="pay-lead"
    ) is None


def test_approval_is_bound_to_exact_service_reason_and_thread(manager, workflow):
    pending, _ = change_service.prepare_ticket(
        manager,
        thread_id="thread-2",
        service_id="PAY-100",
        reason="延迟毛刺",
    )
    change_service.decide(
        manager,
        approval_id=pending["id"],
        thread_id="thread-2",
        decision="approve",
    )

    with pytest.raises(change_service.ApprovalRequired):
        change_service.execute(
            manager,
            thread_id="thread-2",
            service_id="PAY-100",
            reason="核心接口报错",
        )
    with pytest.raises(change_service.ApprovalRequired):
        change_service.execute(
            manager,
            thread_id="another-thread",
            service_id="PAY-100",
            reason="延迟毛刺",
        )


def test_approved_change_executes_and_retry_returns_same_ref(
    manager, workflow
):
    pending, _ = change_service.prepare_ticket(
        manager,
        thread_id="thread-3",
        service_id="PAY-100",
        reason="延迟毛刺",
    )
    change_service.decide(
        manager,
        approval_id=pending["id"],
        thread_id="thread-3",
        decision="approve",
    )

    first = change_service.execute(
        manager,
        thread_id="thread-3",
        service_id="PAY-100",
        reason="延迟毛刺",
    )
    second = change_service.execute(
        manager,
        thread_id="thread-3",
        service_id="PAY-100",
        reason="延迟毛刺",
    )

    assert first["status"] == tickets.EXECUTED
    assert first["execution_ref"] == second["execution_ref"]
    assert first["execution_id"] == first["id"]
    matched, _ = change_service.find_action_ticket(
        manager,
        thread_id="thread-3",
        service_id="PAY-100",
        reason="延迟毛刺",
    )
    assert matched["id"] == first["id"]
    assert matched["status"] == tickets.EXECUTED


def test_rejected_change_cannot_execute(manager, workflow):
    pending, _ = change_service.prepare_ticket(
        manager,
        thread_id="thread-4",
        service_id="PAY-200",
        reason="延迟上升",
    )
    change_service.decide(
        manager,
        approval_id=pending["id"],
        thread_id="thread-4",
        decision="reject",
    )
    with pytest.raises(change_service.ApprovalRequired):
        change_service.execute(
            manager,
            thread_id="thread-4",
            service_id="PAY-200",
            reason="延迟上升",
        )


def test_duplicate_approval_submission_is_rejected(manager, workflow):
    pending, _ = change_service.prepare_ticket(
        manager,
        thread_id="thread-5",
        service_id="PAY-200",
        reason="延迟上升",
    )
    change_service.decide(
        manager,
        approval_id=pending["id"],
        thread_id="thread-5",
        decision="approve",
    )
    with pytest.raises(change_service.WorkflowConflict):
        change_service.decide(
            manager,
            approval_id=pending["id"],
            thread_id="thread-5",
            decision="approve",
        )


def test_execution_recovers_after_gateway_succeeded_but_ticket_not_updated(
    manager, workflow
):
    pending, service = change_service.prepare_ticket(
        manager,
        thread_id="thread-6",
        service_id="PAY-200",
        reason="延迟毛刺",
    )
    change_service.decide(
        manager,
        approval_id=pending["id"],
        thread_id="thread-6",
        decision="approve",
    )
    payload_hash = change_service.action_payload_hash(
        user=manager,
        thread_id="thread-6",
        service_id="PAY-200",
        blast_radius=service["blast_radius"],
        reason="延迟毛刺",
    )
    claimed = tickets.acquire_execution(
        "thread-6",
        tenant_id="pay",
        requester_id="pay-lead",
        service_id="PAY-200",
        payload_hash=payload_hash,
    )
    assert claimed["status"] == tickets.EXECUTING

    execution = services.execute_change(
        user=manager,
        service_id="PAY-200",
        blast_radius=service["blast_radius"],
        idempotency_key=pending["id"],
    )
    assert execution["execution_ref"]

    repaired = change_service.reconcile_executing(
        manager,
        thread_id="thread-6",
        service_id="PAY-200",
        reason="延迟毛刺",
    )
    assert repaired["status"] == tickets.EXECUTED
    assert repaired["execution_ref"] == execution["execution_ref"]


def test_reconciliation_worker_finishes_approved_ticket(manager, workflow):
    pending, _ = change_service.prepare_ticket(
        manager,
        thread_id="thread-recover-approved",
        service_id="PAY-100",
        reason="延迟毛刺",
    )
    change_service.decide(
        manager,
        approval_id=pending["id"],
        thread_id="thread-recover-approved",
        decision="approve",
    )

    recoverable = tickets.list_recoverable()
    assert [row["id"] for row in recoverable] == [pending["id"]]

    recovered = change_service.reconcile_ticket(recoverable[0])
    assert recovered["status"] == tickets.EXECUTED
    assert recovered["execution_ref"]


def test_concurrent_downstream_retry_creates_one_execution(manager, workflow):
    key = "fixed-idempotency-key"

    def run_once(_):
        return services.execute_change(
            user=manager,
            service_id="PAY-100",
            blast_radius=20,
            idempotency_key=key,
        )["execution_ref"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        refs = list(pool.map(run_once, range(16)))

    assert len(set(refs)) == 1


# ---------------------------------------------------------------- 风险分级与四眼原则


@pytest.fixture
def pay_operator():
    return User("pay-dev", "PAY 研发", "pay", frozenset({"operator"}))


@pytest.fixture
def pay_approver():
    """同租户的另一个审批人。四眼原则要求它和发起人不是同一个人。"""
    return User(
        "pay-approver", "PAY SRE 审批人", "pay", frozenset({"operator", "approver"})
    )


def test_high_risk_ticket_records_risk_fields(pay_operator, workflow):
    """高风险单必须把分级、原因、规则版本落在工单上——否则事后无法解释为什么转审批。"""
    ticket, _ = change_service.prepare_ticket(
        pay_operator, thread_id="t-high", service_id="PAY-400", reason="核心接口报错"
    )
    assert ticket["risk_tier"] == "high"
    assert ticket["required_role"] == "approver"
    assert ticket["rule_version"]
    import json

    reasons = json.loads(ticket["risk_reasons"])
    assert reasons and any("自动审批上限" in r for r in reasons)


def test_low_risk_ticket_stays_with_operator(manager, workflow):
    ticket, _ = change_service.prepare_ticket(
        manager, thread_id="t-low", service_id="PAY-100", reason="延迟上升"
    )
    assert ticket["risk_tier"] == "low"
    assert ticket["required_role"] == "operator"


def test_requester_cannot_approve_own_high_risk(pay_operator, workflow):
    ticket, _ = change_service.prepare_ticket(
        pay_operator, thread_id="t-self", service_id="PAY-400", reason="核心接口报错"
    )
    with pytest.raises(change_service.ApprovalForbidden):
        change_service.decide(
            pay_operator,
            approval_id=ticket["id"],
            thread_id="t-self",
            decision="approve",
        )


def test_manager_cannot_approve_own_high_risk(manager, workflow):
    """主管自己发起的高风险单（PAY-500 临近封网窗口），自己也不能批。"""
    ticket, _ = change_service.prepare_ticket(
        manager, thread_id="t-mgr", service_id="PAY-500", reason="核心接口报错"
    )
    assert ticket["required_role"] == "approver"
    with pytest.raises(change_service.ApprovalForbidden):
        change_service.decide(
            manager, approval_id=ticket["id"], decision="approve"
        )


def test_another_approver_can_approve_and_execute(
    pay_operator, pay_approver, workflow
):
    ticket, _ = change_service.prepare_ticket(
        pay_operator, thread_id="t-ok", service_id="PAY-400", reason="核心接口报错"
    )
    outcome = change_service.decide(
        pay_approver, approval_id=ticket["id"], decision="approve"
    )
    assert outcome.status == tickets.APPROVED

    executed = change_service.execute_for_ticket(outcome.ticket)
    assert executed["status"] == tickets.EXECUTED
    assert executed["execution_ref"]


def test_non_approver_cannot_approve_high_risk(pay_operator, workflow):
    other = User("pay-dev2", "另一个研发", "pay", frozenset({"operator"}))
    ticket, _ = change_service.prepare_ticket(
        pay_operator, thread_id="t-role", service_id="PAY-400", reason="核心接口报错"
    )
    with pytest.raises(services.ServiceNotFound):
        change_service.decide(other, approval_id=ticket["id"], decision="approve")


def test_approver_cannot_touch_others_low_risk(manager, pay_approver, workflow):
    ticket, _ = change_service.prepare_ticket(
        manager, thread_id="t-low2", service_id="PAY-100", reason="延迟上升"
    )
    with pytest.raises(change_service.ApprovalForbidden):
        change_service.decide(
            pay_approver, approval_id=ticket["id"], decision="approve"
        )


def test_manager_reject_high_risk(pay_operator, pay_approver, workflow):
    ticket, _ = change_service.prepare_ticket(
        pay_operator, thread_id="t-rej", service_id="PAY-400", reason="核心接口报错"
    )
    outcome = change_service.decide(
        pay_approver,
        approval_id=ticket["id"],
        decision="reject",
        message="影响半径过高，需线下确认流量摘除方案",
    )
    assert outcome.status == tickets.REJECTED


@pytest.mark.parametrize("with_role", [False, True])
def test_requester_can_reject_own_high_risk_without_self_approval(with_role, workflow):
    user = User(
        "pay-dev",
        "研发",
        "pay",
        frozenset({"operator", "approver"} if with_role else {"operator"}),
    )
    ticket, _ = change_service.prepare_ticket(
        user, thread_id="withdraw-high", service_id="PAY-400", reason="核心接口报错"
    )
    with pytest.raises(change_service.ApprovalForbidden):
        change_service.decide(user, approval_id=ticket["id"], decision="approve")
    with pytest.raises(services.ServiceNotFound):
        change_service.decide(user, approval_id=ticket["id"], thread_id="wrong", decision="reject")
    result = change_service.decide(
        user, approval_id=ticket["id"], thread_id="withdraw-high", decision="reject"
    )
    assert result.status == tickets.REJECTED
    assert result.ticket["operator"] == user.username
    with pytest.raises(change_service.ApprovalRequired):
        change_service.execute(user, thread_id="withdraw-high", service_id="PAY-400", reason="核心接口报错")
    with db.session(services.SERVICES_DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_executions").fetchone()[0] == 0


@pytest.mark.parametrize("actor", [
    User("pay-other", "他人", "pay", frozenset({"operator"})),
    User("trade-approver", "其他租户", "trade", frozenset({"approver"})),
])
def test_high_risk_withdrawal_does_not_grant_access_to_others(actor, pay_operator, workflow):
    ticket, _ = change_service.prepare_ticket(
        pay_operator, thread_id="withdraw-private", service_id="PAY-400", reason="核心接口报错"
    )
    with pytest.raises(services.ServiceNotFound):
        change_service.decide(actor, approval_id=ticket["id"], decision="reject")
    assert tickets.get_ticket(ticket["id"])["status"] == tickets.PENDING


def test_high_risk_approval_is_idempotent_on_retry(
    pay_operator, pay_approver, workflow
):
    ticket, _ = change_service.prepare_ticket(
        pay_operator, thread_id="t-idem", service_id="PAY-400", reason="核心接口报错"
    )
    change_service.decide(
        pay_approver, approval_id=ticket["id"], decision="approve"
    )
    with pytest.raises(change_service.WorkflowConflict):
        change_service.decide(
            pay_approver, approval_id=ticket["id"], decision="approve"
        )


# ---------------------------------------------------------------- failed 语义


def _approved_ticket(user, thread, service_id="PAY-100"):
    ticket, _ = change_service.prepare_ticket(
        user, thread_id=thread, service_id=service_id, reason="核心接口报错"
    )
    change_service.decide(
        user, approval_id=ticket["id"], thread_id=thread, decision="approve"
    )
    return ticket


def test_transient_error_keeps_ticket_retryable(manager, workflow, monkeypatch):
    ticket = _approved_ticket(manager, "tr1")

    def boom(**kwargs):
        raise RuntimeError("控制面锁超时")

    monkeypatch.setattr(services, "execute_change", boom)
    with pytest.raises(RuntimeError):
        change_service.execute(
            manager, thread_id="tr1", service_id="PAY-100", reason="核心接口报错"
        )

    current = tickets.get_ticket(ticket["id"])
    assert current["status"] == tickets.EXECUTING
    assert current["attempts"] == 1
    assert "控制面锁超时" in (current["last_error"] or "")
    assert any(x["id"] == ticket["id"] for x in tickets.list_recoverable())


def test_retry_limit_escalates_to_failed(manager, workflow, monkeypatch):
    ticket = _approved_ticket(manager, "tr2")

    def boom(**kwargs):
        raise RuntimeError("持续失败")

    monkeypatch.setattr(services, "execute_change", boom)

    for _ in range(tickets.MAX_EXECUTION_ATTEMPTS):
        with pytest.raises(RuntimeError):
            change_service.execute(
                manager, thread_id="tr2", service_id="PAY-100", reason="核心接口报错"
            )

    current = tickets.get_ticket(ticket["id"])
    assert current["status"] == tickets.FAILED
    assert current["attempts"] == tickets.MAX_EXECUTION_ATTEMPTS
    assert "需人工 SRE 介入" in (current["last_error"] or "")
    assert not any(x["id"] == ticket["id"] for x in tickets.list_recoverable())


def test_business_denial_fails_immediately(manager, workflow, monkeypatch):
    ticket = _approved_ticket(manager, "tr3")

    def deny(**kwargs):
        raise services.ChangeDenied("审批影响半径与当前配置不一致")

    monkeypatch.setattr(services, "execute_change", deny)
    with pytest.raises(services.ChangeDenied):
        change_service.execute(
            manager, thread_id="tr3", service_id="PAY-100", reason="核心接口报错"
        )

    current = tickets.get_ticket(ticket["id"])
    assert current["status"] == tickets.FAILED
    assert current["attempts"] == 0


def test_reconcile_recovers_after_transient_error(manager, workflow, monkeypatch):
    ticket = _approved_ticket(manager, "tr4")

    original = services.execute_change

    def boom(**kwargs):
        raise RuntimeError("临时不可用")

    monkeypatch.setattr(services, "execute_change", boom)
    with pytest.raises(RuntimeError):
        change_service.execute(
            manager, thread_id="tr4", service_id="PAY-100", reason="核心接口报错"
        )

    monkeypatch.setattr(services, "execute_change", original)
    rows = [x for x in tickets.list_recoverable() if x["id"] == ticket["id"]]
    assert rows
    result = change_service.reconcile_ticket(rows[0])
    assert result["status"] == tickets.EXECUTED
    assert result["execution_ref"]
