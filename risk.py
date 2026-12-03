"""变更风险与爆炸半径分级：确定性规则引擎。

为什么不用模型判断风险
----------------------
风控决策必须**可复现、可审计、可回滚**。如果用 LLM 判断"这次线上变更风险高不高"：

- 同一服务的两次变更评估可能给出不同结论，事故复盘时无法解释；
- 调一次模型要几百毫秒，而这条判断是纯规则与算术；
- 规则变了无法追溯——你只能翻 prompt 历史，翻不到"当时为什么放行"。

所以这里是纯函数：给定服务元数据 + 变更资格判定 + 变更类型 + 近期变更频次，
输出确定的分级结果。每条规则带稳定说明，记录在工单上，事后可以逐条复核。

`RISK_RULES_VERSION` 随规则变化递增。工单里存下这个版本号，
就能回答"这张变更单是按哪一版规则批的"。

一条被删掉的规则（留个记录）
----------------------------
最初曾考虑第四条：「所有回滚操作一律标为高风险」。
但跑压测立刻暴露问题：**staging 环境与非核心 P2 服务日常高频验证回滚**，
如果连测试环境都要找 SRE 主管双人审批，审批队列会被正常联调塞满，导致真正
的高危生产变更被淹没——分级就白做了。

风险规则的门槛不是"看起来严格"，而是"能不能把高爆炸半径异常从日常操作里挑出来"。
所以保留 staging 低危自确认，高危聚焦在生产核心、高影响面、临近封网和高频抖动。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

# 规则版本：任何阈值或规则变化都必须改这个值
RISK_RULES_VERSION = "2026-12-03.1"

TIER_LOW = "low"
TIER_HIGH = "high"

ROLE_OPERATOR = "operator"
ROLE_APPROVER = "approver"

# 爆炸半径阈值：受影响实例/权重达到 50 视为高影响变更
HIGH_BLAST_RADIUS = 50

# 距封网窗口开始不足 24 小时：变更仍被允许，但属于边界窗口，
# 需要 SRE/主管双人复核确认是否避让。
WINDOW_EDGE_HOURS = 24

# 同一操作人 24 小时内已执行变更达到这个数量，视为高频抖动风险
RECENT_CHANGE_LIMIT = 2
RECENT_WINDOW_HOURS = 24


@dataclass(frozen=True)
class RiskAssessment:
    tier: str
    required_role: str
    reasons: tuple[str, ...]
    rule_version: str

    @property
    def needs_manager(self) -> bool:
        return self.required_role == ROLE_APPROVER

    def as_dict(self) -> dict:
        return {
            "tier": self.tier,
            "required_role": self.required_role,
            "reasons": list(self.reasons),
            "rule_version": self.rule_version,
        }


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def assess(
    service: dict,
    decision: dict,
    *,
    action_type: str = "rollback",
    reason: str = "",
    recent_executed: int = 0,
    now: datetime | None = None,
) -> RiskAssessment:
    """评估单次服务变更或提权的风险等级。

    参数
    ----
    service           服务记录（含 env / tier / blast_radius / freeze_window_at）
    decision          services.change_policy() 的返回值
    action_type       变更类型（rollback / scale_out / traffic_shift / jit_db_read）
    reason            用户填写的变更/排障原因
    recent_executed   该操作人近 RECENT_WINDOW_HOURS 小时内已执行成功的变更笔数
    now               便于测试注入固定时间
    """
    now = now or datetime.now()
    reasons: list[str] = []

    env = str(service.get("env") or "staging").lower()
    tier = str(service.get("tier") or "P2").upper()
    blast_radius = int(service.get("blast_radius") or 0)

    # R1 生产核心 / 高爆炸半径
    if action_type != "jit_db_read" and (
        env == "prod" or blast_radius >= HIGH_BLAST_RADIUS
    ):
        reasons.append(
            f"目标环境为 {env}（{tier}），影响半径 {blast_radius} 达到或超过自动审批上限 {HIGH_BLAST_RADIUS}"
        )
    elif action_type == "jit_db_read" and env == "prod" and tier == "P0":
        reasons.append("涉及 prod P0 核心库临时提权，需安全/SRE 主管复核")

    # R2 临近封网窗口：仍在允许变更期内，但离封网很近
    freeze_at = _parse(service.get("freeze_window_at"))
    if freeze_at is not None:
        remaining = freeze_at - now
        if timedelta(0) < remaining <= timedelta(hours=WINDOW_EDGE_HOURS):
            hours = remaining.total_seconds() / 3600
            reasons.append(f"距封网冻结窗口仅剩 {hours:.1f} 小时，属高敏变更窗口")

    # R3 异常频次：短期内连续变更同一租户服务（防雪崩抖动）
    if recent_executed >= RECENT_CHANGE_LIMIT:
        reasons.append(
            f"近 {RECENT_WINDOW_HOURS} 小时已有 {recent_executed} 次变更执行成功，触发频次风控"
        )

    if reasons:
        return RiskAssessment(
            tier=TIER_HIGH,
            required_role=ROLE_APPROVER,
            reasons=tuple(reasons),
            rule_version=RISK_RULES_VERSION,
        )
    return RiskAssessment(
        tier=TIER_LOW,
        required_role=ROLE_OPERATOR,
        reasons=(),
        rule_version=RISK_RULES_VERSION,
    )
