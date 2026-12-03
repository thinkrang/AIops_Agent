"""多租户权限过滤测试。

核心要验证的不是"能过滤"，而是**"过滤发生在检索前"**：
同一句问题，不同租户拿到的第一条结果必须是各自可见的文档，
而不是先取全量 top-k 再筛掉（那样候选池会被别人的数据占满）。
"""

import pytest

from rag import (
    DEFAULT_TENANT,
    debug_retrieval,
    tenant_filter,
    tenant_from_filename,
    visible_tenants,
)

PAY_DOC = "tenant_pay_sla_policy.txt"
TRADE_DOC = "tenant_trade_sla_policy.txt"


# ---------------------------------------------------------------- 纯函数


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("tenant_pay_sla_policy.txt", "pay"),
        ("tenant_trade_sla_policy.txt", "trade"),
        ("tenant_PAY_upper.txt", "pay"),
        ("service_catalog.txt", DEFAULT_TENANT),
        ("change_policy.txt", DEFAULT_TENANT),
        ("tenant_.txt", DEFAULT_TENANT),
    ],
)
def test_tenant_from_filename(filename, expected):
    assert tenant_from_filename(filename) == expected


def test_visible_tenants_includes_public():
    """自己的租户必须能同时看到公共文档，否则连核心服务目录都查不到。"""
    assert set(visible_tenants("pay")) == {"pay", DEFAULT_TENANT}
    assert visible_tenants(None) == [DEFAULT_TENANT]
    assert visible_tenants(DEFAULT_TENANT) == [DEFAULT_TENANT]


def test_tenant_filter_shape():
    assert tenant_filter(None) == {"tenant": DEFAULT_TENANT}
    condition = tenant_filter("pay")
    assert condition["tenant"]["$in"] == ["pay", DEFAULT_TENANT]


# ---------------------------------------------------------------- 检索行为


def test_pay_sees_own_doc_not_trade():
    results = debug_retrieval("专属变更与容灾协议有效期到什么时候", top_k=5, tenant="pay")

    sources = [r["source"] for r in results]
    assert PAY_DOC in sources
    assert TRADE_DOC not in sources
    assert sources[0] == PAY_DOC


def test_trade_sees_own_doc_not_pay():
    results = debug_retrieval("专属变更与容灾协议有效期到什么时候", top_k=5, tenant="trade")

    sources = [r["source"] for r in results]
    assert TRADE_DOC in sources
    assert PAY_DOC not in sources
    assert sources[0] == TRADE_DOC


def test_public_user_sees_neither_tenant_doc():
    results = debug_retrieval("专属变更与容灾协议有效期到什么时候", top_k=5, tenant=None)

    sources = [r["source"] for r in results]
    assert PAY_DOC not in sources
    assert TRADE_DOC not in sources
    assert any("change_policy" in s or "release_policy" in s or "service_catalog" in s for s in sources)


def test_tenant_does_not_starve_public_docs():
    results = debug_retrieval("支付网关 PAY-100 回滚 SLA 是多少", top_k=3, tenant="pay")
    tenants = [r["tenant"] for r in results]
    assert DEFAULT_TENANT in tenants


def test_retrieval_respects_top_k_with_filter():
    results = debug_retrieval("回滚 SLA", top_k=2, tenant="pay")
    assert len(results) <= 2
    assert [r["rank"] for r in results] == list(range(1, len(results) + 1))


# ---------------------------------------------------------------- 策略层租户隔离


@pytest.mark.parametrize("strategy", ["vector", "bm25", "hybrid"])
def test_strategy_layer_respects_tenant(strategy):
    from retrieval import retrieve

    for tenant, own, other in [
        ("pay", PAY_DOC, TRADE_DOC),
        ("trade", TRADE_DOC, PAY_DOC),
    ]:
        results = retrieve("专属变更与容灾协议有效期到什么时候", top_k=5, strategy=strategy, tenant=tenant)

        sources = [r["source"] for r in results]

        assert own in sources, f"{strategy} 在 {tenant} 下没召回自己的 SLA 文档"
        assert other not in sources, f"{strategy} 在 {tenant} 下召回了 {other} —— 跨租户泄露"


@pytest.mark.parametrize("strategy", ["vector", "bm25", "hybrid"])
def test_strategy_layer_hides_tenant_docs_from_public(strategy):
    from retrieval import retrieve

    results = retrieve("专属变更与容灾协议有效期到什么时候", top_k=5, strategy=strategy, tenant=None)
    sources = [r["source"] for r in results]

    assert PAY_DOC not in sources
    assert TRADE_DOC not in sources
    assert sources, f"{strategy} 在公共视角下一条都没返回"


def test_bm25_tenant_filter_truncates_after_filtering():
    from retrieval import bm25_retrieval

    results = bm25_retrieval("回滚 SLA 封网 JIT 容灾", top_k=10, tenant="pay")
    assert results
    for item in results:
        assert item.get("tenant") in visible_tenants("pay")
