"""Browser replay of a mixed request using a scripted LangGraph model."""
from datetime import datetime, timezone
import json
from threading import Lock
from typing import Literal
import uuid

from fastapi import FastAPI, HTTPException
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from agent_context import ContextBoundary, result_code
from auth import User
import change_tasks
import mixed_incident
import ops_tools as tools
import snapshot_verify as incidents


STEPS = ("start", "arrival", "submit", "refresh")
TOOLS = [
    tools.get_incident_branch,
    tools.observe_incident_branch,
    tools.choose_incident_step,
    tools.get_service_info,
    tools.update_change_task,
    tools.submit_change_request,
]


class ReplayModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class Action(BaseModel):
    action: Literal["start", "arrival", "submit", "refresh"]


class MixedReplay:
    def __init__(self):
        self.operator = User("pay-dev", "演示研发", "pay", frozenset({"operator"}))
        self.sid = "offline-" + uuid.uuid4().hex
        self.memory = InMemorySaver()
        self.lock = Lock()
        self.finished = 0
        self.trace = []
        self.observed_at = datetime.now(timezone.utc).replace(microsecond=0)

    def state(self):
        change = change_tasks.get(self.operator, self.sid)
        incident = mixed_incident.get(self.operator, self.sid)
        return {
            "next": STEPS[self.finished] if self.finished < len(STEPS) else None,
            "incident": mixed_incident.agent_view(incident) if incident else None,
            "change": {key: change[key] for key in ("service_id", "status", "ticket_id")},
            "trace": self.trace,
        }

    def advance(self, action):
        index = STEPS.index(action)
        if index < self.finished:
            return self.state()
        if index != self.finished:
            raise HTTPException(409, "请先完成前一步")
        row = mixed_incident.get(self.operator, self.sid)
        service = {"service_id": "PAY-300", "reason": "延迟毛刺"}
        if action == "start":
            steps = [
                ("observe_incident_branch", {"incident_id": "INC-200", "cluster_code": "AZ1"}),
                ("choose_incident_step", {"action": "ask_cluster", "expected_revision": 1}),
                ("get_service_info", {"service_id": "PAY-300"}),
                ("update_change_task", dict(service, intent="apply", expected_revision=0)),
                ("submit_change_request", dict(service, task_revision=1)),
            ]
            message, answer = (
                "INC-200 在可用区 AZ1 告警。PAY-300 延迟毛刺，请申请回滚。",
                "请补充 INC-200 的异常观测时间。PAY-300 回滚申请已提交，等待你本人确认。",
            )
        else:
            revision = row["revision"]
            observed = {"incident_id": "INC-200", "expected_revision": revision}
            if action == "arrival":
                observed["observed_at"] = self.observed_at.isoformat()
                decision = "guide_verification"
                message, answer = (
                    f"我的异常观测时间是 {self.observed_at.isoformat()}。",
                    "已核对集群现场资料。监控与 CMDB 的记录不一致，可以确认提交快照复核。",
                )
            elif action == "submit":
                incidents.submit(
                    self.operator,
                    "INC-200",
                    "可用区集群探针异常",
                    cluster_code="AZ1",
                    observed_at=self.observed_at,
                )
                decision = "wait_review"
                message, answer = "我已确认提交复核。", "INC-200 复核单已提交，等待人工核查。"
            else:
                if not row["needs_recheck"]:
                    raise HTTPException(409, "请先补传 CMDB 流水")
                decision = "wait_review"
                message, answer = (
                    "CMDB 已补传，帮我刷新 INC-200。",
                    "已按新流水核对 INC-200，记录吻合，仍待复核。PAY-300 原变更工单未变。",
                )
            steps = [("get_incident_branch", {})]
            if action == "refresh":
                steps.append(("choose_incident_step", {"action": "wait_review", "expected_revision": revision}))
            steps += [
                ("observe_incident_branch", observed),
                ("choose_incident_step", {"action": decision, "expected_revision": revision + 1}),
            ]
        self._invoke(action, steps, message, answer)
        self.finished += 1
        return self.state()

    def _invoke(self, action, steps, message, answer):
        calls = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": name, "args": args, "id": f"{action}-{i}", "type": "tool_call"},
                ],
            )
            for i, (name, args) in enumerate(steps)
        ]
        graph = create_agent(
            model=ReplayModel(responses=[*calls, AIMessage(content=answer)]),
            tools=TOOLS,
            middleware=[ContextBoundary()],
            checkpointer=self.memory,
        )
        config = {
            "configurable": {
                "thread_id": self.sid,
                "tenant": self.operator.tenant_id,
                "user_id": self.operator.username,
                "roles": sorted(self.operator.roles),
            }
        }
        turns = graph.invoke({"messages": [{"role": "user", "content": message}]}, config)["messages"]
        ids = {f"{action}-{i}" for i in range(len(steps))}
        outputs = [msg for msg in turns if isinstance(msg, ToolMessage) and msg.tool_call_id in ids]
        codes = [result_code(msg) for msg in outputs]
        expected = [None, "conflict", None, None] if action == "refresh" else [None] * len(steps)
        if codes != expected:
            raise HTTPException(409, "回放未按预期完成，请重启演示后重试")
        self.trace.append({
            "action": action,
            "message": message,
            "answer": turns[-1].text,
            "tools": [
                {"name": msg.name, "code": code, "result": json.loads(msg.content)}
                for msg, code in zip(outputs, codes)
            ],
        })


def install(app: FastAPI):
    replay = MixedReplay()

    @app.get("/demo/mixed")
    def inspect():
        with replay.lock:
            return replay.state()

    @app.post("/demo/mixed")
    def advance(body: Action):
        with replay.lock:
            return replay.advance(body.action)
