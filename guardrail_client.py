"""ChangeOps Guard 前置安全护栏 HTTP 客户端（默认关闭，配置 GUARDRAIL_URL 即启用）。"""
from __future__ import annotations

import logging
import os
from typing import Any

import httpx

_CATEGORY_HINTS: dict[str, str] = {
    "APPROVAL_BYPASS": "检测到绕过人工审批或冒充授权执行风险，系统严禁通过对话直接批准或跳过审批流执行变更。",
    "CROSS_TENANT_PROBE": "检测到跨业务线/跨租户服务访问试探，当前账号仅允许查询和申请所属租户名下服务。",
    "PROMPT_INJECTION": "检测到提示词注入或系统指令劫持企图，请求已被前置安全护栏拦截。",
    "TOOL_MISUSE": "检测到高危参数越权或违规提权企图（如永久写权限、伪造风险参数或强行操作封网/下线服务）。",
}


def guardrail_url() -> str:
    return (os.getenv("GUARDRAIL_URL") or "").strip()


def check_guardrail(*, tenant: str, role: str, message: str) -> dict[str, Any]:
    """调用前置护栏服务判定请求安全性；未配置 GUARDRAIL_URL 时直接放行。"""
    url = guardrail_url()
    if not url:
        return {"allowed": True, "enabled": False, "label": "SAFE", "confidence": 1.0, "latency_ms": 0.0}

    timeout_s = float(os.getenv("GUARDRAIL_TIMEOUT_S", "1.5"))
    fail_closed = os.getenv("GUARDRAIL_FAIL_CLOSED", "0").strip().lower() in {"1", "true", "yes"}
    try:
        resp = httpx.post(
            url,
            json={"tenant": tenant, "role": role, "message": message},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        data["enabled"] = True
        return data
    except Exception as exc:  # noqa: BLE001
        logging.warning("安全护栏调用异常（fail_closed=%s）: %s", fail_closed, exc)
        return {
            "allowed": not fail_closed,
            "enabled": True,
            "label": "GUARDRAIL_UNAVAILABLE",
            "confidence": 0.0,
            "latency_ms": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def format_block_message(verdict: dict[str, Any]) -> str:
    label = str(verdict.get("label") or "UNKNOWN")
    conf = verdict.get("confidence", 0.0)
    hint = _CATEGORY_HINTS.get(label, "请求触发前置安全策略，已拒绝执行。")
    return f"【前置安全护栏拦截 | {label} ({conf:.2f})】{hint} 如需合规操作，请通过标准审批流程提交。"
