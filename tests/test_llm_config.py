"""验证统一 LLM 配置层对 DeepSeek 与本地 vLLM 的兼容性。"""
from __future__ import annotations

import pytest

import llm_config
from scripts.bench_vllm import _parse_prefix_metrics, build_shared_system_prompt


def test_default_resolves_deepseek_and_requires_key(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("LLM_DISABLE_THINKING", raising=False)

    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        llm_config.resolve_llm_settings()

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-demo")
    cfg = llm_config.resolve_llm_settings()
    assert cfg.base_url == "https://api.deepseek.com"
    assert cfg.model == "deepseek-chat"
    assert cfg.api_key == "sk-demo"
    assert cfg.is_deepseek is True
    assert cfg.disable_thinking is True


def test_local_vllm_defaults_empty_key_and_disables_deepseek_extra_body(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5-7b")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("LLM_DISABLE_THINKING", raising=False)

    cfg = llm_config.resolve_llm_settings()
    assert cfg.base_url == "http://127.0.0.1:8000/v1"
    assert cfg.model == "qwen2.5-7b"
    assert cfg.api_key == "EMPTY"
    assert cfg.is_deepseek is False
    assert cfg.disable_thinking is False

    llm = llm_config.build_chat_llm(temperature=0)
    assert llm.model_name == "qwen2.5-7b"
    assert not llm.extra_body


def test_parse_vllm_prefix_metrics_v0_and_v1():
    sample = (
        "# HELP vllm:gpu_prefix_cache_hits_total Hits\n"
        'vllm:gpu_prefix_cache_hits_total{model_name="qwen2.5-7b"} 1200.0\n'
        'vllm:gpu_prefix_cache_queries_total{model_name="qwen2.5-7b"} 1600.0\n'
    )
    parsed = _parse_prefix_metrics(sample)
    assert parsed["hits"] == 1200.0
    assert parsed["queries"] == 1600.0


def test_bench_shared_system_prompt_builds_cleanly():
    prompt = build_shared_system_prompt()
    assert "ChangeOps Guard" in prompt
    assert len(prompt) > 300
