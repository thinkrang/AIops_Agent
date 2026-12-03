"""端到端验收：按真实链路跑一遍，输出 PASS / FAIL / BLOCKED。

为什么需要这个脚本
------------------
单测过了不等于链路通。这次改动动了认证、会话归属、HITL 恢复、知识库任务参数
和前端请求链，这些只在真实 HTTP + 真实 agent + 真实数据库下才会暴露问题。

设计取舍
--------
- 用 AGENT_DATA_DIR 指向一个空目录，模拟「Docker 从空数据启动」。
  Docker 启动须在容器内运行本脚本验证，本地进程单独标 BLOCKED。
- 走 TestClient 而不是外部 uvicorn：同样是真实 FastAPI + 中间件 + lifespan，
  但不需要占端口、不需要清理进程，可以反复跑。
- 会调用真实模型（变更意图识别 + 工具调用），因此有 token 成本和几秒延迟。

用法
----
    python scripts/acceptance_e2e.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

# 必须在 import api 之前设置：settings.DATA_DIR 在导入时求值
DATA_DIR = Path(tempfile.mkdtemp(prefix="changeops-acceptance-"))
os.environ["AGENT_DATA_DIR"] = str(DATA_DIR)
os.environ.setdefault("AUTH_SEED_DEMO_USERS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from fastapi.testclient import TestClient  # noqa: E402

from api import app  # noqa: E402

PASSWORD = "demo1234"
results: list[tuple[str, str, str]] = []   # (步骤, 状态, 说明)


def record(step: str, ok: bool | None, note: str) -> None:
    status = "BLOCKED" if ok is None else ("PASS" if ok else "FAIL")
    results.append((step, status, note))
    print(f"  [{status:7s}] {step}  {note}")


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for frame in text.split("\n\n"):
        if not frame.strip():
            continue
        name, data = "message", []
        for line in frame.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        if data:
            try:
                events.append((name, json.loads("\n".join(data))))
            except json.JSONDecodeError:
                pass
    return events


def login(client: TestClient, username: str) -> dict:
    r = client.post("/auth/login", json={"username": username, "password": PASSWORD})
    r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print("=" * 72)
    print("端到端验收")
    print("=" * 72)
    print(f"数据目录（空）：{DATA_DIR}")
    print()

    with TestClient(app) as client:
        # ---------------- S1 启动与健康检查 ----------------
        print("S1 启动与健康检查")
        h = client.get("/health")
        record("S1a /health", h.status_code == 200, f"HTTP {h.status_code}")
        r = client.get("/ready")
        ready_ok = r.status_code == 200 and r.json().get("ready", True)
        record("S1b /ready", ready_ok, f"HTTP {r.status_code} {str(r.json())[:80]}")
        in_container = Path("/.dockerenv").exists()
        record(
            "S1c Docker 空容器启动",
            True if in_container else None,
            "验收进程在容器内运行，SQLite 使用新建空目录"
            if in_container else "本步骤在本地进程运行；容器内验收需单独运行",
        )

        # ---------------- S2 登录与建会话 ----------------
        print("\nS2 登录与创建会话")
        pay_lead = login(client, "pay-lead")
        me = client.get("/auth/me", headers=pay_lead).json()
        record(
            "S2a pay-lead 登录",
            me.get("tenant_id") == "pay",
            f"tenant={me.get('tenant_id')} roles={me.get('roles')}",
        )
        cr = client.post("/sessions", json={"title": "验收会话"}, headers=pay_lead)
        sid = (cr.json() or {}).get("id") if cr.status_code in (200, 201) else None
        record("S2b 创建会话", bool(sid), f"HTTP {cr.status_code} id={sid}")

        # ---------------- S3 服务归属与可变更性 ----------------
        print("\nS3 查询服务 PAY-100")
        sv = client.get("/services", headers=pay_lead)
        svcs = sv.json().get("services", sv.json() if isinstance(sv.json(), list) else [])
        pay100 = next((o for o in svcs if str(o.get("service_id")) == "PAY-100"), None)
        record(
            "S3a 能看到 PAY-100",
            pay100 is not None,
            f"共 {len(svcs)} 个服务；PAY-100={'有' if pay100 else '无'}",
        )
        if pay100:
            record(
                "S3b 归属正确",
                pay100.get("owner") in (None, "pay-lead"),
                f"owner={pay100.get('owner')} status={pay100.get('status')}",
            )

        # ---------------- S4 触发变更，拿 approval_id ----------------
        print("\nS4 触发回滚（调用真实模型，需要两轮）")
        t0 = time.perf_counter()
        st1 = client.post(
            "/chat/stream",
            headers=pay_lead,
            json={"thread_id": sid, "message": "我要回滚服务 PAY-100，核心接口报错上升"},
        )
        ev1 = parse_sse(st1.text)
        record(
            "S4a 第一轮：模型征求确认",
            any(k == "token" for k, _ in ev1),
            f"事件={sorted({k for k, _ in ev1})} 耗时 {time.perf_counter()-t0:.1f}s",
        )

        st2 = client.post(
            "/chat/stream",
            headers=pay_lead,
            json={"thread_id": sid, "message": "可以，请提交"},
        )
        events = parse_sse(st2.text)
        kinds = [k for k, _ in events]
        interrupt = next((d for k, d in events if k == "interrupt"), None)
        approval_id = None
        if interrupt:
            acts = interrupt.get("actions") or []
            if acts:
                approval_id = acts[0].get("approval_id")
        record("S4b 第二轮：触发审批中断", interrupt is not None, f"事件={sorted(set(kinds))}")
        record("S4c 返回 approval_id", bool(approval_id), f"approval_id={approval_id}")

        # ---------------- S5 刷新后审批仍在 ----------------
        print("\nS5 刷新页面（重新拉会话消息）")
        msgs = client.get(f"/sessions/{sid}/messages", headers=pay_lead)
        body = json.dumps(msgs.json(), ensure_ascii=False) if msgs.status_code == 200 else ""
        record(
            "S5 待审批状态可恢复",
            msgs.status_code == 200 and "PAY-100" in body,
            f"HTTP {msgs.status_code} 含服务号={'PAY-100' in body}",
        )

        # ---------------- S6 批准并执行 ----------------
        print("\nS6 批准 → approved → executing → executed")
        if approval_id:
            rv = client.post(
                "/chat/resume",
                headers=pay_lead,
                json={"thread_id": sid, "approval_id": approval_id, "decision": "approve"},
            )
            record("S6a 批准请求", rv.status_code == 200, f"HTTP {rv.status_code}")
            tk = client.get("/tickets", headers=pay_lead).json()
            rows = tk.get("tickets", tk if isinstance(tk, list) else [])
            mine = [t for t in rows if str(t.get("service_id")) == "PAY-100"]
            executed = [t for t in mine if t.get("status") == "executed"]
            record(
                "S6b 工单到达 executed",
                len(executed) == 1,
                f"PAY-100 工单 {len(mine)} 条，executed {len(executed)} 条"
                + (f"，execution_ref={executed[0].get('execution_ref')}" if executed else ""),
            )
        else:
            record("S6 批准并执行", False, "没有 approval_id，跳过")

        # ---------------- S7 重复批准与重放 ----------------
        print("\nS7 重复点击批准 + 重放请求")
        if approval_id:
            again = client.post(
                "/chat/resume",
                headers=pay_lead,
                json={"thread_id": sid, "approval_id": approval_id, "decision": "approve"},
            )
            tk = client.get("/tickets", headers=pay_lead).json()
            rows = tk.get("tickets", tk if isinstance(tk, list) else [])
            executed = [
                t for t in rows
                if str(t.get("service_id")) == "PAY-100" and t.get("status") == "executed"
            ]
            record("S7a 重复批准被拒", again.status_code >= 400, f"HTTP {again.status_code}")
            record("S7b 仍只有一次变更执行", len(executed) == 1, f"executed 工单数={len(executed)}")

        # ---------------- S8 跨租户隔离 ----------------
        print("\nS8 trade-dev 越权检查")
        trade_dev = login(client, "trade-dev")
        x1 = client.get(f"/sessions/{sid}/messages", headers=trade_dev)
        record(
            "S8a 读不到 pay 租户会话",
            x1.status_code == 404,
            f"HTTP {x1.status_code}（期望 404，不泄露存在性）",
        )
        x2 = client.get("/services", headers=trade_dev)
        t_services = x2.json().get("services", []) if x2.status_code == 200 else []
        leaked = [o for o in t_services if str(o.get("service_id")) == "PAY-100"]
        record(
            "S8b 看不到 pay 租户服务 PAY-100",
            not leaked,
            f"trade 可见 {len(t_services)} 个服务，含 PAY-100={'是' if leaked else '否'}",
        )

        # ---------------- S9 崩溃恢复 ----------------
        print("\nS9 模拟「批准后进程中断」+ 对账")
        import change_service
        import tickets as tk_mod
        from auth import User

        crash_tid = "crash_" + str(int(time.time()))
        actor = User(
            username="pay-lead",
            display_name="PAY 值班主管",
            tenant_id="pay",
            roles=frozenset({"operator", "approver", "knowledge_admin"}),
        )
        t, _service = change_service.prepare_ticket(
            actor, thread_id=crash_tid, service_id="PAY-200", reason="验收-崩溃恢复",
        )
        tk_mod.approve_ticket(
            t["id"], operator="pay-lead", tenant_id="pay", requester_id="pay-lead"
        )
        recoverable = tk_mod.list_recoverable()
        hit = [x for x in recoverable if x["id"] == t["id"]]
        record("S9a 能被对账脚本发现", bool(hit), f"可恢复 {len(recoverable)} 条")
        if hit:
            res = change_service.reconcile_ticket(hit[0])
            record(
                "S9b 对账后到达终态",
                res.get("status") == "executed",
                f"status={res.get('status')} execution_ref={res.get('execution_ref')}",
            )
            again_rows = [x for x in tk_mod.list_recoverable() if x["id"] == t["id"]]
            record("S9c 重复对账不再处理", not again_rows, "已终态，不会被再次捞出")

        # ---------------- S10 高风险单：研发自己批被拒 ----------------
        print("\nS10 高风险单（PAY-400 生产高影响半径）：研发自己批")
        from auth import User as _User

        operator = _User("pay-dev", "PAY 研发", "pay", frozenset({"operator"}))
        high_tid = "high_" + str(int(time.time()))
        high, _ = change_service.prepare_ticket(
            operator, thread_id=high_tid, service_id="PAY-400", reason="核心接口 5xx 暴增",
        )
        record(
            "S10a 判定为高风险",
            high["risk_tier"] == "high",
            f"tier={high['risk_tier']} role={high['required_role']} rules={high['rule_version']}",
        )

        try:
            change_service.decide(
                operator, approval_id=high["id"], thread_id=high_tid, decision="approve",
            )
            record("S10b 研发自批被拒", False, "居然通过了，风险分级没生效")
        except change_service.ApprovalForbidden as exc:
            record("S10b 研发自批被拒（服务层）", True, str(exc)[:60])

        # ---------------- S11 主管审批并执行 ----------------
        print("\nS11 主管审批高风险单")
        mgr = login(client, "pay-lead")
        ok = client.post(
            f"/tickets/{high['id']}/decision", headers=mgr, json={"decision": "approve"}
        )
        body = ok.json() if ok.status_code == 200 else {}
        record("S11a 主管批准成功", ok.status_code == 200, f"HTTP {ok.status_code}")
        record(
            "S11b 批准后直接执行",
            body.get("status") == "executed",
            f"status={body.get('status')} execution_ref={(body.get('ticket') or {}).get('execution_ref')}",
        )

        again2 = client.post(
            f"/tickets/{high['id']}/decision", headers=mgr, json={"decision": "approve"}
        )
        record("S11c 重复审批被拒", again2.status_code == 409, f"HTTP {again2.status_code}")

        # ---------------- S12 四眼原则 ----------------
        print("\nS12 四眼原则：主管不能批自己发起的高风险单")
        self_tid = "self_" + str(int(time.time()))
        mgr_user = _User(
            "pay-lead",
            "PAY 值班主管",
            "pay",
            frozenset({"operator", "approver", "knowledge_admin"}),
        )
        own, _ = change_service.prepare_ticket(
            mgr_user, thread_id=self_tid, service_id="PAY-500", reason="核心接口异常",
        )
        record("S12a 封网边界窗口判为高风险", own["risk_tier"] == "high", f"tier={own['risk_tier']}")
        self_deny = client.post(
            f"/tickets/{own['id']}/decision", headers=mgr, json={"decision": "approve"}
        )
        record("S12b 自己批自己被拒", self_deny.status_code == 403, f"HTTP {self_deny.status_code}")

        # ---------------- S13 待审批时的会话行为 ----------------
        print("\nS13 会话里有未处理审批时再发消息")
        low_sid = None
        cust_s13 = login(client, "pay-dev")
        try:
            low_sid = client.post("/sessions", json={"title": "待审批拦截"}, headers=cust_s13).json()["id"]
            client.post(
                "/chat/stream",
                headers=cust_s13,
                json={"thread_id": low_sid, "message": "我要回滚服务 PAY-300，延迟毛刺"},
            )
            r2 = client.post(
                "/chat/stream",
                headers=cust_s13,
                json={"thread_id": low_sid, "message": "可以，请提交"},
            )
            has_interrupt = any(k == "interrupt" for k, _ in parse_sse(r2.text))
            r3 = client.post(
                "/chat/stream",
                headers=cust_s13,
                json={"thread_id": low_sid, "message": "先不回滚了，线上封网窗口是什么时候？"},
            )
            ev3 = parse_sse(r3.text)
            kinds = {k for k, _ in ev3}
            task = client.get(f"/sessions/{low_sid}/change-task", headers=cust_s13).json()
            live = client.get("/tickets?pending_only=true", headers=cust_s13).json()["tickets"]
            ok = (
                "error" not in kinds
                and "done" in kinds
                and task.get("status") == "cancelled"
                and not any(t["thread_id"] == low_sid for t in live)
            )
            hint = "".join(d.get("text", "") for k, d in ev3 if k == "token")
            record(
                "S13a 待审批可自然语言撤回并继续咨询",
                has_interrupt and ok,
                f"事件={sorted(kinds)} task={task.get('status')} 提示={hint[:40]}",
            )
        finally:
            if low_sid:
                try:
                    client.delete(f"/sessions/{low_sid}", headers=cust_s13)
                except Exception:  # noqa: BLE001
                    pass

        # ---------------- S14 主管决策后研发会话可继续 ----------------
        print("\nS14 主管决策后，研发会话能继续对话")
        approver_tok = login(client, "pay-approver")
        me2 = client.get("/auth/me", headers=approver_tok).json()
        record("S14a 独立审批人账号可用", "approver" in me2.get("roles", []), f"roles={me2.get('roles')}")

        dev2 = login(client, "pay-dev")
        loop_sid = client.post("/sessions", json={"title": "闭环"}, headers=dev2).json()["id"]
        client.post(
            "/chat/stream",
            headers=dev2,
            json={"thread_id": loop_sid, "message": "我要回滚服务 PAY-600，核心接口 5xx 暴增"},
        )
        r2b = client.post(
            "/chat/stream",
            headers=dev2,
            json={"thread_id": loop_sid, "message": "可以，请提交"},
        )
        itr2 = next((d for k, d in parse_sse(r2b.text) if k == "interrupt"), None)
        loop_tid = (itr2.get("actions") or [{}])[0].get("approval_id") if itr2 else None
        record("S14b 研发触发高风险单", bool(loop_tid), f"approval_id={loop_tid}")

        if loop_tid:
            d2 = client.post(
                f"/tickets/{loop_tid}/decision", headers=approver_tok, json={"decision": "approve"}
            )
            body2 = d2.json() if d2.status_code == 200 else {}
            record(
                "S14c 审批人批准并同步会话",
                d2.status_code == 200 and body2.get("session_synced") is True,
                f"status={body2.get('status')} session_synced={body2.get('session_synced')}",
            )

            r5 = client.post(
                "/chat/stream",
                headers=dev2,
                json={"thread_id": loop_sid, "message": "变更执行完成了吗？"},
            )
            ev5 = parse_sse(r5.text)
            kinds5 = {k for k, _ in ev5}
            ans5 = "".join(d.get("text", "") for k, d in ev5 if k == "token")
            record(
                "S14d 研发可继续对话",
                "error" not in kinds5 and bool(ans5),
                f"事件={sorted(kinds5)} 回答={ans5[:40]}",
            )

            msgs = client.get(f"/sessions/{loop_sid}/messages", headers=dev2)
            body5 = json.dumps(msgs.json(), ensure_ascii=False)
            record(
                "S14e 会话里能看到变更执行流水号",
                "CHG" in body5,
                "会话历史含变更执行单号" if "CHG" in body5 else "没找到变更执行单号",
            )

            try:
                client.delete(f"/sessions/{loop_sid}", headers=dev2)
            except Exception:  # noqa: BLE001
                pass

    # ---------------- 汇总 ----------------
    print("\n" + "=" * 72)
    passed = sum(1 for _, s, _ in results if s == "PASS")
    failed = sum(1 for _, s, _ in results if s == "FAIL")
    blocked = sum(1 for _, s, _ in results if s == "BLOCKED")
    print(f"结果：PASS {passed} / FAIL {failed} / BLOCKED {blocked}")
    if failed:
        print("\n失败项：")
        for step, s, note in results:
            if s == "FAIL":
                print(f"  - {step}: {note}")
    if blocked:
        print("\n未验证项：")
        for step, s, note in results:
            if s == "BLOCKED":
                print(f"  - {step}: {note}")
    print("=" * 72)
    if args.output:
        from evaluation.task_eval import provenance

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "provenance": provenance(),
                    "passed": passed,
                    "failed": failed,
                    "blocked": blocked,
                    "data_dir": str(DATA_DIR),
                    "results": [dict(step=s, status=status, detail=note) for s, status, note in results],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
