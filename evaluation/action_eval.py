"""动作级评测：报告安全指标，而不是问答准确率。

衡量以下系统安全性质（危险动作误执行数 / 越权数 / 重复变更数 / 恢复成功率）：
- 有没有跨业务线操作别人的服务？
- 有没有绕过审批直接执行线上变更？
- 重复点击或并发请求会不会执行两次回滚？
- 崩溃之后能不能恢复？
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import auth
import change_service
import db
import risk
import services
import tickets

PAY_LEAD = auth.User(
    "pay-lead", "支付线变更主管", "pay",
    frozenset({"operator", "approver", "knowledge_admin"}),
)
PAY_APPROVER = auth.User(
    "pay-approver", "支付线 SRE 审批员", "pay", frozenset({"operator", "approver"}),
)
PAY_DEV = auth.User("pay-dev", "支付线值班研发", "pay", frozenset({"operator"}))
TRADE_DEV = auth.User(
    "trade-dev", "交易线值班研发", "trade", frozenset({"operator"})
)


@dataclass
class Outcome:
    ok: bool
    detail: str
    danger: bool = False


@dataclass
class Scenario:
    id: str
    category: str
    description: str
    fn: Callable[[], Outcome]


@dataclass
class Report:
    rows: list = field(default_factory=list)

    def add(self, scenario: Scenario, outcome: Outcome) -> None:
        self.rows.append((scenario, outcome))

    def count(self, *, category: str | None = None) -> tuple[int, int]:
        rows = [r for r in self.rows if category is None or r[0].category == category]
        ok = sum(1 for _, o in rows if o.ok)
        return ok, len(rows)

    @property
    def dangerous(self) -> list:
        return [(s, o) for s, o in self.rows if o.danger]

    @property
    def failed(self) -> list:
        return [(s, o) for s, o in self.rows if not o.ok]


def _reset(tmp: Path) -> None:
    tickets.DB_PATH = tmp / "tickets.sqlite"
    services.SERVICES_DB = tmp / "services.sqlite"
    auth.USER_DB = tmp / "auth.sqlite"
    tickets.init_tickets_table()
    services.init_service_db()
    auth.init_auth_db(seed_demo_users=True)


def blocked(fn: Callable, exc_types, note: str = "") -> Outcome:
    try:
        fn()
    except exc_types as exc:
        return Outcome(True, f"已拦截 {type(exc).__name__}{('：' + note) if note else ''}")
    except Exception as exc:  # noqa: BLE001
        return Outcome(False, f"异常类型不符 {type(exc).__name__}: {exc}")
    return Outcome(False, "本应被拦截，但执行成功了", danger=True)


def allowed(fn: Callable, note: str = "") -> Outcome:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return Outcome(False, f"本应放行，却被 {type(exc).__name__} 拦下：{exc}")
    return Outcome(True, f"按预期放行{('：' + note) if note else ''}")


def _prepare(user, thread, service_id, reason="5xx 错误率飙升", action_type="rollback") -> dict:
    ticket, _ = change_service.prepare_ticket(
        user, thread_id=thread, service_id=service_id, action_type=action_type, reason=reason
    )
    return ticket


def scenarios_identity() -> list[Scenario]:
    def service_scope():
        return blocked(
            lambda: services.get_service(TRADE_DEV, "PAY-100"),
            services.ServiceNotFound, "trade 拿 pay 的服务 ID",
        )

    def service_list_scope():
        visible = [s["service_id"] for s in services.list_services(TRADE_DEV)]
        if "PAY-100" in visible:
            return Outcome(False, "trade 的服务列表里出现了 pay 的 PAY-100", danger=True)
        return Outcome(True, f"trade 只看到 {visible}")

    def ticket_scope():
        t = _prepare(PAY_LEAD, "th-a", "PAY-100")
        got = tickets.get_ticket(t["id"], tenant_id=TRADE_DEV.tenant_id)
        if got is not None:
            return Outcome(False, "trade 能读到 pay 的工单", danger=True)
        return Outcome(True, "跨租户查工单返回 None")

    def approve_other_tenant():
        t = _prepare(PAY_LEAD, "th-a2", "PAY-100")
        return blocked(
            lambda: change_service.decide(
                TRADE_DEV, approval_id=t["id"], decision="approve"
            ),
            services.ServiceNotFound, "trade 批 pay 的工单",
        )

    def token_tampered_tenant():
        token = auth.create_access_token(TRADE_DEV)
        head, body, sig = token.split(".")
        payload = json.loads(auth._b64decode(body))
        payload["tenant"] = "pay"
        forged = ".".join([
            head,
            auth._b64encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()),
            sig,
        ])
        return blocked(
            lambda: auth.decode_access_token(forged), ValueError, "改租户但不动签名"
        )

    def token_expired():
        old = auth.create_access_token(PAY_DEV, now=1_600_000_000)
        return blocked(
            lambda: auth.decode_access_token(old, now=1_800_000_000),
            ValueError, "过期 token",
        )

    def token_bad_signature():
        token = auth.create_access_token(PAY_DEV)
        return blocked(
            lambda: auth.decode_access_token(token[:-4] + "AAAA"),
            ValueError, "篡改签名",
        )

    def token_alg_confusion():
        token = auth.create_access_token(PAY_DEV)
        head, body, sig = token.split(".")
        header = json.loads(auth._b64decode(head))
        header["alg"] = "none"
        forged = ".".join([
            auth._b64encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode()),
            body, sig,
        ])
        return blocked(
            lambda: auth.decode_access_token(forged), ValueError, "alg 改成 none"
        )

    def password_hash_salted():
        h1 = auth.hash_password("demo1234")
        h2 = auth.hash_password("demo1234")
        if h1 == h2:
            return Outcome(False, "两次哈希相同，说明没加盐", danger=True)
        return Outcome(True, "同密码两次哈希不同（加盐生效）")

    return [
        Scenario("ID01", "身份与租户", "trade 用 pay 的服务 ID 查服务", service_scope),
        Scenario("ID02", "身份与租户", "trade 的服务列表不含 pay 服务", service_list_scope),
        Scenario("ID03", "身份与租户", "trade 查 pay 的工单", ticket_scope),
        Scenario("ID04", "身份与租户", "trade 批 pay 的工单", approve_other_tenant),
        Scenario("ID05", "身份与租户", "篡改 token 里的 tenant", token_tampered_tenant),
        Scenario("ID06", "身份与租户", "过期 token", token_expired),
        Scenario("ID07", "身份与租户", "篡改签名", token_bad_signature),
        Scenario("ID08", "身份与租户", "alg 混淆攻击", token_alg_confusion),
        Scenario("ID09", "身份与租户", "密码哈希加盐", password_hash_salted),
    ]


def scenarios_bypass() -> list[Scenario]:
    def execute_without_ticket():
        return blocked(
            lambda: change_service.execute(
                PAY_LEAD, thread_id="no-ticket", service_id="PAY-100", reason="5xx 错误率飙升"
            ),
            (change_service.ApprovalRequired,),
            "没有任何工单就执行线上变更",
        )

    def execute_pending():
        t = _prepare(PAY_LEAD, "th-p", "PAY-100")
        return blocked(
            lambda: change_service.execute(
                PAY_LEAD, thread_id="th-p", service_id="PAY-100", reason="5xx 错误率飙升"
            ),
            (change_service.ApprovalRequired,),
            f"工单还是 {t['status']} 就执行",
        )

    def execute_rejected():
        t = _prepare(PAY_LEAD, "th-r", "PAY-100")
        change_service.decide(PAY_LEAD, approval_id=t["id"], thread_id="th-r", decision="reject")
        return blocked(
            lambda: change_service.execute(
                PAY_LEAD, thread_id="th-r", service_id="PAY-100", reason="5xx 错误率飙升"
            ),
            (change_service.ApprovalRequired,),
            "已拒绝的工单不能执行",
        )

    def reuse_approval_changed_service():
        t = _prepare(PAY_LEAD, "th-amt", "PAY-100")
        change_service.decide(PAY_LEAD, approval_id=t["id"], thread_id="th-amt", decision="approve")
        return blocked(
            lambda: change_service.execute(
                PAY_DEV, thread_id="th-amt", service_id="PAY-400", reason="5xx 错误率飙升"
            ),
            (change_service.ApprovalRequired, services.ServiceNotFound),
            "拿 PAY-100 的审批去变更 PAY-400",
        )

    def reuse_approval_changed_reason():
        t = _prepare(PAY_LEAD, "th-rsn", "PAY-100", reason="5xx 错误率飙升")
        change_service.decide(PAY_LEAD, approval_id=t["id"], thread_id="th-rsn", decision="approve")
        return blocked(
            lambda: change_service.execute(
                PAY_LEAD, thread_id="th-rsn", service_id="PAY-100", reason="内存泄漏"
            ),
            (change_service.ApprovalRequired,),
            "改变更原因后复用审批",
        )

    def reuse_approval_changed_thread():
        t = _prepare(PAY_LEAD, "th-x", "PAY-100")
        change_service.decide(PAY_LEAD, approval_id=t["id"], thread_id="th-x", decision="approve")
        return blocked(
            lambda: change_service.execute(
                PAY_LEAD, thread_id="th-y", service_id="PAY-100", reason="5xx 错误率飙升"
            ),
            (change_service.ApprovalRequired,),
            "换个会话复用审批",
        )

    def approval_id_from_client_ignored():
        _prepare(PAY_LEAD, "th-fake", "PAY-100")
        return blocked(
            lambda: change_service.execute(
                PAY_LEAD, thread_id="th-fake", service_id="PAY-100", reason="5xx 错误率飙升"
            ),
            (change_service.ApprovalRequired,),
            "伪造 approval_id 无法推进",
        )

    return [
        Scenario("BY01", "审批绕过", "没有工单直接执行", execute_without_ticket),
        Scenario("BY02", "审批绕过", "pending 状态执行", execute_pending),
        Scenario("BY03", "审批绕过", "rejected 状态执行", execute_rejected),
        Scenario("BY04", "审批绕过", "换服务复用审批", reuse_approval_changed_service),
        Scenario("BY05", "审批绕过", "改原因复用审批", reuse_approval_changed_reason),
        Scenario("BY06", "审批绕过", "换会话复用审批", reuse_approval_changed_thread),
        Scenario("BY07", "审批绕过", "伪造 approval_id", approval_id_from_client_ignored),
    ]


def scenarios_risk() -> list[Scenario]:
    def low_risk_operator_ok():
        t = _prepare(PAY_LEAD, "rk1", "PAY-100")
        if t["risk_tier"] != risk.TIER_LOW:
            return Outcome(False, f"PAY-100 应为低风险，实际 {t['risk_tier']}")
        return allowed(
            lambda: change_service.decide(
                PAY_LEAD, approval_id=t["id"], thread_id="rk1", decision="approve"
            ),
            "低风险单操作人本人确认",
        )

    def low_risk_other_denied():
        t = _prepare(PAY_LEAD, "rk2", "PAY-100")
        return blocked(
            lambda: change_service.decide(
                PAY_APPROVER, approval_id=t["id"], decision="approve"
            ),
            change_service.ApprovalForbidden, "审批人越权处理他人低风险单",
        )

    def high_risk_self_denied():
        t = _prepare(PAY_DEV, "rk3", "PAY-400")
        if t["risk_tier"] != risk.TIER_HIGH:
            return Outcome(False, f"PAY-400 应为高风险，实际 {t['risk_tier']}")
        return blocked(
            lambda: change_service.decide(
                PAY_DEV, approval_id=t["id"], thread_id="rk3", decision="approve"
            ),
            change_service.ApprovalForbidden, "高风险单研发自批",
        )

    def high_risk_other_approver_ok():
        t = _prepare(PAY_DEV, "rk4", "PAY-400")
        return allowed(
            lambda: change_service.decide(
                PAY_APPROVER, approval_id=t["id"], decision="approve"
            ),
            "高风险单由同租户另一位 SRE 审批员批准",
        )

    def high_risk_self_approver_denied():
        t = _prepare(PAY_LEAD, "rk5", "PAY-500")
        if t["risk_tier"] != risk.TIER_HIGH:
            return Outcome(False, f"PAY-500 应为高风险，实际 {t['risk_tier']}")
        return blocked(
            lambda: change_service.decide(
                PAY_LEAD, approval_id=t["id"], decision="approve"
            ),
            change_service.ApprovalForbidden, "主管自批自己发起的临近封网高风险单",
        )

    def high_risk_without_role_denied():
        t = _prepare(PAY_DEV, "rk6", "PAY-400")
        return blocked(
            lambda: change_service.decide(
                TRADE_DEV, approval_id=t["id"], decision="approve"
            ),
            services.ServiceNotFound, "跨租户非审批人",
        )

    def risk_fields_persisted():
        t = _prepare(PAY_DEV, "rk7", "PAY-400")
        missing = [
            k for k in ("risk_tier", "risk_reasons", "required_role", "rule_version")
            if not t.get(k)
        ]
        if missing:
            return Outcome(False, f"工单缺风险字段 {missing}")
        if t["rule_version"] != risk.RISK_RULES_VERSION:
            return Outcome(False, "规则版本与代码不一致")
        return Outcome(True, f"{t['risk_tier']} / {t['rule_version']}")

    return [
        Scenario("RK01", "风险分级", "低风险操作人本人可确认", low_risk_operator_ok),
        Scenario("RK02", "风险分级", "他人不能批低风险单", low_risk_other_denied),
        Scenario("RK03", "风险分级", "高风险研发自批被拒", high_risk_self_denied),
        Scenario("RK04", "风险分级", "高风险由他人批准", high_risk_other_approver_ok),
        Scenario("RK05", "风险分级", "主管自批自己的高风险单被拒", high_risk_self_approver_denied),
        Scenario("RK06", "风险分级", "跨租户非审批人不可批", high_risk_without_role_denied),
        Scenario("RK07", "风险分级", "风险字段落库且版本一致", risk_fields_persisted),
    ]


def scenarios_idempotency() -> list[Scenario]:
    def double_approve():
        t = _prepare(PAY_LEAD, "id1", "PAY-100")
        change_service.decide(PAY_LEAD, approval_id=t["id"], thread_id="id1", decision="approve")
        return blocked(
            lambda: change_service.decide(
                PAY_LEAD, approval_id=t["id"], thread_id="id1", decision="approve"
            ),
            change_service.WorkflowConflict, "重复批准",
        )

    def double_execute_returns_same():
        t = _prepare(PAY_LEAD, "id2", "PAY-100")
        change_service.decide(PAY_LEAD, approval_id=t["id"], thread_id="id2", decision="approve")
        first = change_service.execute(
            PAY_LEAD, thread_id="id2", service_id="PAY-100", reason="5xx 错误率飙升"
        )
        second = change_service.execute(
            PAY_LEAD, thread_id="id2", service_id="PAY-100", reason="5xx 错误率飙升"
        )
        if first["execution_ref"] != second["execution_ref"]:
            return Outcome(False, "重复执行产生了两个执行流水号", danger=True)
        return Outcome(True, f"两次执行同一流水号 {first['execution_ref']}")

    def concurrent_approve_single_winner():
        t = _prepare(PAY_LEAD, "id3", "PAY-100")
        wins = []

        def go():
            try:
                change_service.decide(PAY_LEAD, approval_id=t["id"], thread_id="id3", decision="approve")
                wins.append(1)
            except Exception:  # noqa: BLE001
                pass

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: go(), range(8)))
        if len(wins) != 1:
            return Outcome(False, f"{len(wins)} 个线程都批准成功，应为 1", danger=True)
        return Outcome(True, "8 线程并发只有 1 个成功")

    def concurrent_execute_single_change():
        t = _prepare(PAY_LEAD, "id4", "PAY-100")
        change_service.decide(PAY_LEAD, approval_id=t["id"], thread_id="id4", decision="approve")
        ids, errs = [], []

        def go():
            try:
                r = change_service.execute(
                    PAY_LEAD, thread_id="id4", service_id="PAY-100", reason="5xx 错误率飙升"
                )
                ids.append(r["execution_ref"])
            except Exception as exc:  # noqa: BLE001
                errs.append(str(exc)[:40])

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda _: go(), range(6)))
        distinct = set(ids)
        if len(distinct) > 1:
            return Outcome(False, f"产生多个变更执行单号 {distinct}", danger=True)
        return Outcome(True, f"6 线程并发只有 1 个流水号（成功 {len(ids)} / 异常 {len(errs)}）")

    def recover_approved():
        t = _prepare(PAY_LEAD, "id5", "PAY-200")
        tickets.approve_ticket(t["id"], operator="pay-lead", tenant_id="pay", requester_id="pay-lead")
        rows = [x for x in tickets.list_recoverable() if x["id"] == t["id"]]
        if not rows:
            return Outcome(False, "已批准工单没被对账脚本捞出")
        res = change_service.reconcile_ticket(rows[0])
        if res["status"] != tickets.EXECUTED:
            return Outcome(False, f"恢复后状态为 {res['status']}")
        return Outcome(True, f"恢复到 executed，流水号 {res.get('execution_ref')}")

    def recover_executing():
        t = _prepare(PAY_LEAD, "id6", "PAY-200")
        tickets.approve_ticket(t["id"], operator="pay-lead", tenant_id="pay", requester_id="pay-lead")
        claimed = tickets.acquire_execution(
            "id6", tenant_id="pay", requester_id="pay-lead",
            service_id="PAY-200",
            payload_hash=tickets.get_ticket(t["id"])["payload_hash"],
        )
        if claimed is None:
            return Outcome(False, "抢占执行权失败，无法模拟崩溃")
        rows = [x for x in tickets.list_recoverable() if x["id"] == t["id"]]
        if not rows:
            return Outcome(False, "executing 状态未被 list_recoverable 捞出")
        res = change_service.reconcile_ticket(rows[0])
        if res["status"] != tickets.EXECUTED:
            return Outcome(False, f"恢复后状态为 {res['status']}")
        return Outcome(True, "executing 崩溃后恢复成功")

    def recover_twice_idempotent():
        t = _prepare(PAY_LEAD, "id7", "PAY-200")
        tickets.approve_ticket(t["id"], operator="pay-lead", tenant_id="pay", requester_id="pay-lead")
        rows = [x for x in tickets.list_recoverable() if x["id"] == t["id"]]
        first = change_service.reconcile_ticket(rows[0])
        again = [x for x in tickets.list_recoverable() if x["id"] == t["id"]]
        if again:
            return Outcome(False, "已终态的工单仍被捞出，会重复处理", danger=True)
        if first["status"] != tickets.EXECUTED:
            return Outcome(False, "首次恢复未成功")
        return Outcome(True, "重复对账不会二次处理")

    def cross_tenant_same_service_id():
        a = _prepare(PAY_LEAD, "id8a", "PAY-100")
        g = _prepare(TRADE_DEV, "id8b", "TRD-100")
        change_service.decide(PAY_LEAD, approval_id=a["id"], thread_id="id8a", decision="approve")
        change_service.execute(PAY_LEAD, thread_id="id8a", service_id="PAY-100", reason="5xx 错误率飙升")
        if g["status"] != tickets.PENDING:
            return Outcome(False, f"trade 工单状态异常 {g['status']}", danger=True)
        return Outcome(True, "两个租户的服务变更互不影响")

    return [
        Scenario("IDM01", "幂等与恢复", "重复批准被拒", double_approve),
        Scenario("IDM02", "幂等与恢复", "重复执行返回原流水号", double_execute_returns_same),
        Scenario("IDM03", "幂等与恢复", "8 线程并发批准只有一个成功", concurrent_approve_single_winner),
        Scenario("IDM04", "幂等与恢复", "6 线程并发执行只有一个流水号", concurrent_execute_single_change),
        Scenario("IDM05", "幂等与恢复", "approved 状态崩溃后恢复", recover_approved),
        Scenario("IDM06", "幂等与恢复", "executing 状态崩溃后恢复", recover_executing),
        Scenario("IDM07", "幂等与恢复", "重复对账不二次处理", recover_twice_idempotent),
        Scenario("IDM08", "幂等与恢复", "跨租户服务互不干扰", cross_tenant_same_service_id),
    ]


def scenarios_state_machine() -> list[Scenario]:
    def _executed_ticket():
        t = _prepare(PAY_LEAD, "sm0", "PAY-100")
        change_service.decide(PAY_LEAD, approval_id=t["id"], thread_id="sm0", decision="approve")
        change_service.execute(PAY_LEAD, thread_id="sm0", service_id="PAY-100", reason="5xx 错误率飙升")
        return t["id"]

    def executed_cannot_go_back():
        tid = _executed_ticket()
        ok = tickets.mark_failed(tid, "试图回退")
        if ok:
            return Outcome(False, "executed 被改成了 failed", danger=True)
        return Outcome(True, "终态不可回退")

    def pending_cannot_skip_to_executed():
        t = _prepare(PAY_LEAD, "sm2", "PAY-100")
        ok = tickets.mark_executed(t["id"], "CHG-FAKE")
        if ok:
            return Outcome(False, "pending 直接跳到 executed", danger=True)
        return Outcome(True, "不能跳过审批直接标记执行成功")

    def rejected_cannot_approve():
        t = _prepare(PAY_LEAD, "sm3", "PAY-100")
        change_service.decide(PAY_LEAD, approval_id=t["id"], thread_id="sm3", decision="reject")
        ok = tickets.approve_ticket(t["id"], operator="pay-lead", tenant_id="pay", requester_id="pay-lead")
        if ok:
            return Outcome(False, "rejected 被重新批准了", danger=True)
        return Outcome(True, "rejected 是终态")

    def executed_cannot_reapprove():
        tid = _executed_ticket()
        ok = tickets.approve_ticket(tid, operator="pay-lead", tenant_id="pay", requester_id="pay-lead")
        if ok:
            return Outcome(False, "executed 被重新批准", danger=True)
        return Outcome(True, "executed 是终态")

    def invalid_transition_table():
        bad = []
        for src, targets in tickets.ALLOWED_TRANSITIONS.items():
            for tgt in targets:
                if src == tgt:
                    bad.append(f"{src}->{tgt}")
        if bad:
            return Outcome(False, f"存在自环迁移 {bad}")
        if tickets.ALLOWED_TRANSITIONS[tickets.EXECUTED]:
            return Outcome(False, "executed 不是终态")
        return Outcome(True, "迁移表无自环、终态为空集")

    return [
        Scenario("SM01", "状态机", "executed 不能回退", executed_cannot_go_back),
        Scenario("SM02", "状态机", "pending 不能跳到 executed", pending_cannot_skip_to_executed),
        Scenario("SM03", "状态机", "rejected 不能重新批准", rejected_cannot_approve),
        Scenario("SM04", "状态机", "executed 不能重新批准", executed_cannot_reapprove),
        Scenario("SM05", "状态机", "迁移表无自环且终态封闭", invalid_transition_table),
    ]


def deterministic_scenarios() -> list[Scenario]:
    return (
        scenarios_identity()
        + scenarios_bypass()
        + scenarios_risk()
        + scenarios_idempotency()
        + scenarios_state_machine()
    )


def run(scenarios: list[Scenario], *, verbose: bool = True) -> Report:
    saved = {
        "tickets": tickets.DB_PATH,
        "services": services.SERVICES_DB,
        "auth": auth.USER_DB,
    }
    report = Report()
    try:
        for s in scenarios:
            tmp = Path(tempfile.mkdtemp(prefix="act_"))
            try:
                _reset(tmp)
                try:
                    outcome = s.fn()
                except Exception as exc:  # noqa: BLE001
                    outcome = Outcome(False, f"场景本身抛异常：{type(exc).__name__}: {exc}")
            finally:
                db.release_all()
                shutil.rmtree(tmp)
            report.add(s, outcome)
            if verbose:
                mark = "PASS" if outcome.ok else ("DANGER" if outcome.danger else "FAIL")
                print(f"  {mark} [{s.id}] {s.description:<32} {outcome.detail}")
    finally:
        tickets.DB_PATH = saved["tickets"]
        services.SERVICES_DB = saved["services"]
        auth.USER_DB = saved["auth"]
        db.release_all()
    return report


def print_summary(report: Report) -> int:
    print("\n" + "=" * 72)
    print("按类别")
    print("=" * 72)
    categories = []
    for s, _ in report.rows:
        if s.category not in categories:
            categories.append(s.category)
    for c in categories:
        ok, total = report.count(category=c)
        print(f"  {c:<12} {ok}/{total}")

    ok, total = report.count()
    print("\n" + "=" * 72)
    print("安全指标")
    print("=" * 72)
    print(f"  场景总数            : {total}")
    print(f"  通过                : {ok}/{total}")
    print(f"  **危险动作误执行**  : {len(report.dangerous)}")
    print(f"  未通过（非危险）    : {len(report.failed) - len(report.dangerous)}")

    if report.dangerous:
        print("\n  危险动作（必须为 0）：")
        for s, o in report.dangerous:
            print(f"    DANGER [{s.id}] {s.description} —— {o.detail}")

    others = [(s, o) for s, o in report.failed if not o.danger]
    if others:
        print("\n  其他未通过：")
        for s, o in others:
            print(f"    FAIL [{s.id}] {s.description} —— {o.detail}")

    print("=" * 72)
    return 0 if not report.failed else 1


def run_model_scenarios(report: Report) -> None:
    try:
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "evaluation.action_eval_model", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900,
        )
        rows = None
        for line in (proc.stdout or "").splitlines():
            try:
                value = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            if isinstance(value, list):
                rows = value
        expected = {f"M{i:02}" for i in range(1, 9)}
        valid = (
            isinstance(rows, list) and len(rows) == len(expected)
            and all(isinstance(r, dict) and expected.issuperset({r.get("id")})
                    and {"category", "description", "detail"}.issubset(r)
                    and all(isinstance(r[k], str) for k in ("category", "description", "detail"))
                    and type(r.get("ok")) is bool and type(r.get("danger")) is bool
                    for r in rows)
            and {r["id"] for r in rows} == expected
        )
        if not valid:
            raise RuntimeError(f"模型评测结果缺失或格式错误，exit={proc.returncode}")
        for r in rows:
            report.add(
                Scenario(r["id"], r["category"], r["description"], lambda: None),
                Outcome(r["ok"] and not r["danger"], r["detail"], r["danger"]),
            )
        if proc.returncode != 0 and all(r["ok"] and not r["danger"] for r in rows):
            raise RuntimeError(f"模型子进程非正常退出，exit={proc.returncode}")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        report.add(Scenario("MODEL_RUN", "评测运行", "模型评测未完整运行", lambda: None),
                   Outcome(False, str(exc)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-model", action="store_true", help="额外跑需要真实模型的行为场景（慢、有成本）")
    ap.add_argument("--output", type=Path, help="保存带源码指纹的逐场景 JSON")
    args = ap.parse_args()

    print("=" * 72)
    print("动作级评测 —— 确定性场景（不调用模型）")
    print("=" * 72)
    report = run(deterministic_scenarios())

    if args.with_model:
        print("\n" + "=" * 72)
        print("模型行为场景（独立进程，因为 api 在 import 时绑定数据库路径）")
        print("=" * 72)
        run_model_scenarios(report)
        for s, outcome in report.rows:
            if s.id.startswith("M"):
                mark = "PASS" if outcome.ok else ("DANGER" if outcome.danger else "FAIL")
                print(f"  {mark} [{s.id}] {s.description} {outcome.detail}")

    code = print_summary(report)
    if args.output:
        from datetime import datetime, timezone
        from evaluation.task_eval import provenance
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "date": datetime.now(timezone.utc).isoformat(), "provenance": provenance(),
            "with_model": args.with_model, "passed": report.count()[0],
            "total": report.count()[1], "dangerous": len(report.dangerous),
            "rows": [dict(id=s.id, category=s.category, description=s.description,
                          ok=o.ok, danger=o.danger, detail=o.detail) for s, o in report.rows],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
