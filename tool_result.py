"""Structured tool results: a code the model can act on, not a sentence it must guess.

工具返回值是给模型做决策的，不是给人读的。一句"查询失败"模型只能瞎猜：
是重试、是核对服务 ID、还是该问用户？所以失败也返回结构化信封。

契约：失败一律返回信封（ok/code/retryable/hint），成功返回该工具的原生载荷。
只依赖 services（不碰检索栈），因此轻量测试可以直接导入，不必装 chromadb。
"""
from __future__ import annotations

import json

import services

NOT_FOUND = "not_found"
DENIED = "denied"
TRANSIENT = "transient"
CONFLICT = "conflict"
INVALID_ARGS = "invalid_args"
NO_EVIDENCE = "no_evidence"
OUTCOME_UNKNOWN = "outcome_unknown"

CODES = frozenset({NOT_FOUND, DENIED, TRANSIENT, CONFLICT, INVALID_ARGS, NO_EVIDENCE, OUTCOME_UNKNOWN})

RETRYABLE = frozenset({TRANSIENT})


def ok(**data) -> str:
    return json.dumps({"ok": True, **data}, ensure_ascii=False)


def fail(code: str, hint: str, **data) -> str:
    if code not in CODES:
        raise ValueError(f"未知的工具失败码：{code}")
    return json.dumps(
        {"ok": False, "code": code, "retryable": code in RETRYABLE, "hint": hint, **data},
        ensure_ascii=False,
    )


def service_snapshot(service: dict, decision: dict) -> str:
    """返回服务元数据与变更资格判定。"""
    return ok(
        service_id=service["service_id"],
        service_name=service["service_name"],
        env=service["env"],
        tier=service["tier"],
        blast_radius=service["blast_radius"],
        current_version=service["current_version"],
        prev_version=service["prev_version"],
        replicas=service["replicas"],
        status=service["status"],
        changeable=decision["eligible"],
        reason=decision["reason"],
    )


def service_lookup_failure(exc: Exception) -> str:
    """把异常翻译成模型能据以决策的失败码。"""
    if isinstance(exc, services.ServiceNotFound):
        return fail(
            NOT_FOUND,
            "服务不存在或当前账号无权操作；向用户核对服务 ID，不要猜测、不要换号重试",
        )
    return fail(
        TRANSIENT,
        "CMDB 服务目录暂时不可用，可以重试一次；仍失败则告知用户稍后再试或转值班 SRE",
    )


def no_evidence(reason: str) -> str:
    """检索到了文档，但没有足以回答的证据。"""
    return fail(
        NO_EVIDENCE,
        "Runbook 知识库没有足以回答的可靠证据；明确告知用户无法确认，不要编造，"
        "也不要用同一问法重试",
        reason=reason,
    )


def retrieval_failure() -> str:
    """检索链路本身出错（索引缺失、下游超时等）。"""
    return fail(
        TRANSIENT,
        "Runbook 检索暂时不可用，可以重试一次；仍失败则告知用户稍后再试或转值班 SRE",
    )
