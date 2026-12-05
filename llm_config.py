"""统一 LLM 客户端配置：默认兼容 DeepSeek，也支持通过环境变量无缝切换本地 vLLM / OpenAI 兼容端点。"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

from dotenv import load_dotenv

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

load_dotenv()


@dataclass(frozen=True)
class LLMSettings:
    model: str
    base_url: str
    api_key: str
    is_deepseek: bool
    disable_thinking: bool
    structured_output_method: str


def _is_deepseek_url(base_url: str) -> bool:
    lowered = base_url.strip().rstrip("/").lower()
    return "deepseek.com" in lowered or lowered.endswith("deepseek")


def resolve_llm_settings(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> LLMSettings:
    """读取 LLM 配置；仅在目标为 DeepSeek 时强制校验 DEEPSEEK_API_KEY 并附带 thinking 参数。"""
    resolved_base = (base_url or os.getenv("LLM_BASE_URL") or "").strip() or DEFAULT_BASE_URL
    resolved_model = (model or os.getenv("LLM_MODEL") or "").strip() or DEFAULT_MODEL
    is_deepseek = _is_deepseek_url(resolved_base)

    resolved_key = (
        (api_key or "").strip()
        or (os.getenv("LLM_API_KEY") or "").strip()
        or (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    )
    if not resolved_key:
        if is_deepseek:
            raise RuntimeError("请在 .env 中配置 DEEPSEEK_API_KEY 或 LLM_API_KEY")
        # 本地 vLLM / OpenAI 兼容服务端通常不校验真实 Key
        resolved_key = "EMPTY"

    thinking_env = os.getenv("LLM_DISABLE_THINKING")
    if thinking_env is None or not thinking_env.strip():
        disable_thinking = is_deepseek
    else:
        disable_thinking = thinking_env.strip().lower() not in {"0", "false", "no", "off"}

    method_env = (os.getenv("LLM_STRUCTURED_OUTPUT_METHOD") or "").strip()
    structured_output_method = method_env or ("function_calling" if is_deepseek else "json_schema")

    return LLMSettings(
        model=resolved_model,
        base_url=resolved_base,
        api_key=resolved_key,
        is_deepseek=is_deepseek,
        disable_thinking=disable_thinking,
        structured_output_method=structured_output_method,
    )


def build_chat_llm(
    *,
    temperature: float | None = None,
    timeout: float = 60,
    max_retries: int = 0,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    **extra_kwargs: Any,
):
    """构造 ChatOpenAI 实例；对接本地 vLLM 时自动剥离 DeepSeek 专属参数。"""
    from langchain_openai import ChatOpenAI

    cfg = resolve_llm_settings(model=model, base_url=base_url, api_key=api_key)
    kwargs: dict[str, Any] = {
        "model": cfg.model,
        "api_key": cfg.api_key,
        "base_url": cfg.base_url,
        "timeout": timeout,
        "max_retries": max_retries,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if cfg.disable_thinking:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    kwargs.update(extra_kwargs)
    return ChatOpenAI(**kwargs)
