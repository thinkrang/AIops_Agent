"""A durable approval/execution graph independent of the conversation graph.

Checkpoint resumes are control flow, never authority. Only server-owned ticket
state can authorize the side effect. Replaying the graph reuses the ticket's
downstream idempotency key.
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import change_service
import tickets
from session_guard import conversation_lock


class ChangeState(TypedDict, total=False):
    ticket_id: str
    status: str
    execution_ref: str | None


def config(ticket_id: str) -> dict:
    return {"configurable": {"thread_id": "change_" + ticket_id}}


def _ticket(state):
    ticket = tickets.get_ticket(state["ticket_id"])
    if ticket is None:
        raise change_service.WorkflowConflict("变更工单不存在")
    return ticket


def build(checkpointer):
    def review(state: ChangeState):
        ticket = _ticket(state)
        if ticket["status"] == tickets.PENDING:
            interrupt({
                "approval_id": ticket["id"],
                "service_id": ticket["service_id"],
                "action_type": ticket.get("action_type", "rollback"),
                "blast_radius": ticket["blast_radius"],
                "task_revision": ticket.get("task_revision"),
            })
            ticket = _ticket(state)
            if ticket["status"] == tickets.PENDING:
                raise change_service.ApprovalRequired("流程恢复不能替代服务端审批")
        return {"status": ticket["status"], "execution_ref": ticket.get("execution_ref")}

    def execute(state: ChangeState):
        ticket = change_service.execute_for_ticket(_ticket(state))
        return {"status": ticket["status"], "execution_ref": ticket.get("execution_ref")}

    graph = StateGraph(ChangeState)
    graph.add_node("review", review)
    graph.add_node("execute", execute)
    graph.add_edge(START, "review")
    graph.add_conditional_edges(
        "review",
        lambda s: "execute" if s["status"] in (tickets.APPROVED, tickets.EXECUTING) else END,
    )
    graph.add_edge("execute", END)
    return graph.compile(checkpointer=checkpointer)


def settle(graph, ticket: dict) -> dict:
    """Start/resume from database truth, including crash-before-checkpoint."""
    with conversation_lock("execution:" + ticket["id"]):
        return _settle(graph, ticket)


def _settle(graph, ticket: dict) -> dict:
    cfg = config(ticket["id"])
    snap = graph.get_state(cfg)
    if not snap.values:
        graph.invoke({"ticket_id": ticket["id"]}, config=cfg)
    elif ticket["status"] != tickets.PENDING:
        if snap.next:
            paused = any(task.interrupts for task in snap.tasks)
            graph.invoke(Command(resume=True) if paused else None, config=cfg)
        elif (snap.values or {}).get("status") != ticket["status"]:
            graph.invoke({"ticket_id": ticket["id"]}, config=cfg)
    return tickets.get_ticket(ticket["id"])
