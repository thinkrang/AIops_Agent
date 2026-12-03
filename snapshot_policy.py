"""Pure, versioned incident snapshot & CMDB reconciliation rules shared by online verification and offline replay."""
from datetime import datetime, timedelta

POLICIES = {
    "ops-sla-v1": timedelta(minutes=5),
    "ops-sla-v2": timedelta(minutes=2),
}
ACTIVE_POLICY = "ops-sla-v2"


def parse_aware_datetime(value: str | None) -> datetime:
    parsed = datetime.fromisoformat(value or "")
    if parsed.tzinfo is None:
        raise ValueError("missing timezone")
    return parsed


def evaluate_snapshot(incident: dict, evidence: list[dict], now: datetime) -> tuple[str, str]:
    tolerance = POLICIES.get(incident["policy_version"])
    if tolerance is None:
        return "manual_review", "unknown_policy"
    sources = {record["source"]: record for record in evidence}
    if {"monitoring", "cmdb"} - sources.keys():
        return "manual_review", "missing_source"
    monitoring, cmdb = sources["monitoring"], sources["cmdb"]
    if monitoring["status"] != cmdb["status"]:
        return "manual_review", "status_mismatch"
    try:
        window_end = parse_aware_datetime(incident["window_ends_at"])
        if monitoring["status"] == "degraded":
            if any(row["deploy_ref"] or row["recovered_at"] for row in (monitoring, cmdb)):
                return "manual_review", "inconsistent_record"
            if now >= window_end:
                return "manual_review", "window_expired"
            return "eligible_to_rollback", "degraded_and_actionable"
        if monitoring["status"] == "recovered":
            if not monitoring["deploy_ref"] or monitoring["deploy_ref"] != cmdb["deploy_ref"]:
                return "manual_review", "recovery_reference_mismatch"
            first = parse_aware_datetime(monitoring["recovered_at"])
            second = parse_aware_datetime(cmdb["recovered_at"])
            if max(first, second) > min(window_end, now) or abs(first - second) > tolerance:
                return "manual_review", "recovery_time_mismatch"
            return "self_healed_supported", "matching_recovery"
    except ValueError:
        return "manual_review", "invalid_timestamp"
    return "manual_review", "unexpected_status"


def initial_verification_result(recommendation: str, *, has_cluster_context: bool) -> tuple[str, str | None]:
    if recommendation == "eligible_to_rollback" and not has_cluster_context:
        return "resolved", "eligible_to_rollback"
    return "pending_review", None
