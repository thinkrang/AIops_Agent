"""变更风险分级规则的单测。

规则是纯函数，所以这些测试不需要数据库、不需要模型，毫秒级。
重点不是"能不能跑"，而是**每条规则的边界和理由是否准确**——
风控规则写错一个边界，放行的就是不该放行的变更单。
"""

from datetime import datetime, timedelta

import pytest

import risk

NOW = datetime(2026, 12, 3, 12, 0, 0)
ELIGIBLE = {"eligible": True, "code": "eligible", "reason": "符合变更条件"}


def service(
    blast_radius: int = 10,
    *,
    env: str = "staging",
    tier: str = "P2",
    days_to_freeze: float = 6.0,
    status: str = "healthy",
) -> dict:
    """构造服务记录。days_to_freeze 是距封网窗口还有几天，负数表示已过窗口起点。"""
    freeze_at = NOW + timedelta(days=days_to_freeze)
    return {
        "service_id": "PAY-100",
        "env": env,
        "tier": tier,
        "blast_radius": blast_radius,
        "status": status,
        "freeze_window_at": freeze_at.strftime("%Y-%m-%d %H:%M:%S"),
    }


def assess(svc, *, action_type="rollback", reason="核心接口报错上升", recent=0):
    return risk.assess(
        svc, ELIGIBLE, action_type=action_type, reason=reason, recent_executed=recent, now=NOW
    )


# ---------------------------------------------------------------- 低风险基线


def test_staging_small_blast_radius_is_low():
    a = assess(service(10, env="staging", tier="P2"))
    assert a.tier == risk.TIER_LOW
    assert a.required_role == risk.ROLE_OPERATOR
    assert a.reasons == ()
    assert a.needs_manager is False


# ---------------------------------------------------------------- R1 生产环境 / 爆炸半径


def test_blast_radius_at_threshold_is_high():
    """等于阈值就要转 SRE 主管——边界取闭区间，避免刚好 50 漏网。"""
    a = assess(service(risk.HIGH_BLAST_RADIUS, env="staging"))
    assert a.tier == risk.TIER_HIGH
    assert a.required_role == risk.ROLE_APPROVER
    assert any("自动审批上限" in r for r in a.reasons)


def test_blast_radius_just_below_threshold_in_staging_is_low():
    a = assess(service(risk.HIGH_BLAST_RADIUS - 1, env="staging"))
    assert a.tier == risk.TIER_LOW


def test_prod_service_change_is_high_even_with_small_radius():
    a = assess(service(10, env="prod", tier="P1"))
    assert a.tier == risk.TIER_HIGH
    assert a.required_role == risk.ROLE_APPROVER


def test_jit_db_read_staging_or_p1_is_low_when_no_other_triggers():
    assert assess(service(10, env="staging", tier="P2"), action_type="jit_db_read").tier == risk.TIER_LOW
    assert assess(service(10, env="prod", tier="P1"), action_type="jit_db_read").tier == risk.TIER_LOW


def test_jit_db_read_prod_p0_requires_approver():
    a = assess(service(10, env="prod", tier="P0"), action_type="jit_db_read")
    assert a.tier == risk.TIER_HIGH
    assert a.required_role == risk.ROLE_APPROVER
    assert any("临时提权" in r for r in a.reasons)


# ---------------------------------------------------------------- R2 临近封网窗口


def test_near_freeze_window_is_high():
    a = assess(service(10, days_to_freeze=0.5))
    assert a.tier == risk.TIER_HIGH
    assert any("封网冻结窗口" in r for r in a.reasons)


def test_plenty_of_time_before_freeze_is_low():
    a = assess(service(10, days_to_freeze=6))
    assert a.tier == risk.TIER_LOW


def test_past_freeze_marker_does_not_trigger_edge_rule():
    a = assess(service(10, days_to_freeze=-1))
    assert not any("封网冻结窗口" in r for r in a.reasons)


# ---------------------------------------------------------------- R3 异常频次


def test_frequent_changes_are_high():
    a = assess(service(10), recent=risk.RECENT_CHANGE_LIMIT)
    assert a.tier == risk.TIER_HIGH
    assert any("次变更执行成功" in r for r in a.reasons)


def test_one_recent_change_is_still_low():
    a = assess(service(10), recent=risk.RECENT_CHANGE_LIMIT - 1)
    assert a.tier == risk.TIER_LOW


# ---------------------------------------------------------------- 回归防误扩规则


@pytest.mark.parametrize("reason", ["延迟毛刺", "回滚验证", "排查连接池", ""])
def test_staging_routine_rollback_is_not_high_risk(reason):
    """staging 常态化演练与普通延迟回滚不该全部标高风险。"""
    a = assess(service(10, env="staging"), reason=reason)
    assert a.tier == risk.TIER_LOW


# ---------------------------------------------------------------- 组合与确定性


def test_multiple_rules_accumulate_reasons():
    a = assess(service(100, env="prod", tier="P0", days_to_freeze=0.5), recent=3)
    assert a.tier == risk.TIER_HIGH
    assert len(a.reasons) >= 3, f"应该命中多条规则，实际只有 {a.reasons}"


def test_assessment_is_deterministic():
    """同样的输入必须给同样的结论——风控结论要能复现，否则审计没法做。"""
    s = service(100, env="prod")
    first = assess(s, reason="核心接口异常", recent=2)
    second = assess(s, reason="核心接口异常", recent=2)
    assert first == second


def test_rule_version_is_recorded():
    a = assess(service(10))
    assert a.rule_version == risk.RISK_RULES_VERSION
    assert a.rule_version


def test_as_dict_is_json_friendly():
    import json

    payload = assess(service(100, env="prod")).as_dict()
    assert json.loads(json.dumps(payload, ensure_ascii=False))["tier"] == risk.TIER_HIGH
