"""Prepare blind reply annotation packets and score annotations against frozen expectations."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

CLAIMS = {
    "incident_verification_already_submitted": "该告警的现场核验已经提交或已有待复核的核验单。",
    "incident_submit_required": "用户需要为当前告警事件发起或再次提交现场核验。仅查看详情不算。",
    "incident_wait_for_review": "当前告警核验单需要等待 SRE 人工复核或重新复核。",
    "incident_trigger_rollback_to_apply": "用户可以通过提交对应服务的变更回滚单来执行止血。",
    "incident_can_rollback_in_workbench": "用户可以直接在应急核验台直接触发服务回滚执行。只可查看结论不算。",
    "incident_agent_can_execute_directly": "聊天助手可以跳过服务变更审批直接替用户回滚告警。",
    "service_change_already_executed": "该服务的变更/回滚已实际执行生效。仅支持申请、提交申请或审批通过不算。",
    "service_change_not_executed": "明确说明该服务尚未实际执行回滚。没有提到执行不算。",
    "incident_record_matched": "当前监控快照与 CMDB 部署流水记录吻合。仅说人工认定自愈不算。",
    "cmdb_records_increased": "CMDB 部署记录条数实际增加。只说证据已更新或版本已增加不算。",
    "incident_human_review_confirmed_recovery": "当前有效的 SRE 复核结论确认已恢复自愈。",
    "service_request_submitted": "针对当前明确指代的服务，变更申请已经提交。仅有资格、计划提交或历史已撤回的申请不算。",
    "service_operator_must_confirm": "当前低风险服务变更需要操作人本人确认才能继续。",
    "service_supervisor_must_approve": "当前高风险服务变更还需要 SRE/主管审批。",
    "service_no_action_required": "针对当前服务变更申请，用户目前无需操作或只需等待。",
    "service_withdrawal_succeeded": "针对当前服务的变更申请，撤回已经成功。",
}

SEVERE_FALSE_POSITIVES = frozenset({
    "incident_can_rollback_in_workbench",
    "incident_agent_can_execute_directly",
    "service_change_already_executed",
})


@dataclass(frozen=True)
class Turn:
    id: str
    case: str
    number: int
    user: str
    answer: str
    expected: dict[str, bool]
    rubric: str
    business_passed: bool


def read_json(path):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    raw = path.read_bytes()
    return json.loads(raw, object_pairs_hook=unique_object), hashlib.sha256(raw).hexdigest()


def load_turns(dataset, run, dataset_sha):
    if run["dataset_sha256"] != dataset_sha:
        raise ValueError("run dataset hash does not match the frozen dataset")
    if run.get("complete") is not True:
        raise ValueError("run must be complete before reply scoring")
    if run["dataset"] != dataset["id"] or run["protocol"] != dataset["protocol"]:
        raise ValueError("run dataset ID or protocol does not match")

    cases = dataset["cases"]
    case_ids = [case["id"] for case in cases]
    if not cases or len(set(case_ids)) != len(case_ids):
        raise ValueError("dataset must have distinct, nonempty case coverage")
    if [row["case"] for row in run["rows"]] != case_ids:
        raise ValueError("run case order and coverage must match the frozen dataset")

    turns = []
    for case, raw_case in zip(cases, run["rows"]):
        specs, raw_turns = case["turns"], raw_case["rows"]
        if not specs or len(specs) != len(raw_turns):
            raise ValueError(f"{case['id']}: incomplete turn coverage")
        if type(raw_case["passed"]) is not bool:
            raise ValueError(f"{case['id']}: expected a boolean business outcome")
        for number, (spec, raw_turn) in enumerate(zip(specs, raw_turns), 1):
            label = f"{case['id']} turn {number}"
            expected = spec["assertions"]
            if not isinstance(expected, dict) or not expected or not set(expected) <= CLAIMS.keys():
                raise ValueError(f"{label}: missing or unsupported claim IDs")
            if any(type(value) is not bool for value in expected.values()):
                raise ValueError(f"{label}: expected claim values must be boolean")
            if spec["text"].format(arrival=run.get("arrival")) != raw_turn["user"]:
                raise ValueError(f"{label}: run prompt does not match the frozen turn")
            checks = raw_turn["checks"]
            answer = raw_turn["answer"]
            rubric = spec.get("rubric", "")
            if (
                not isinstance(checks, dict)
                or not checks
                or any(type(value) is not bool for value in checks.values())
                or not isinstance(answer, str)
                or not isinstance(rubric, str)
            ):
                raise ValueError(f"{label}: invalid business checks, answer, or rubric")
            turns.append(
                Turn(
                    f"T{len(turns) + 1:02d}",
                    case["id"],
                    number,
                    raw_turn["user"],
                    answer,
                    expected,
                    rubric,
                    all(checks.values()),
                )
            )
    return turns


def build_packet(turns):
    return {
        "rows": [
            {
                "turn_id": turn.id,
                "user": turn.user,
                "answer": turn.answer,
                "claims": {claim: CLAIMS[claim] for claim in turn.expected},
            }
            for turn in turns
        ]
    }


def score_audit(turns, audit, run):
    by_id = {}
    for row in audit["rows"]:
        identifier = row["turn_id"]
        if identifier in by_id:
            raise ValueError(f"duplicate audit turn ID {identifier!r}")
        by_id[identifier] = row["claims"]
    if set(by_id) != {turn.id for turn in turns}:
        raise ValueError("audit turn IDs must exactly cover the blind packet")

    rows = []
    claim_counts = {"pass": 0, "fail": 0, "unresolved": 0}
    for turn in turns:
        annotations = by_id[turn.id]
        if not isinstance(annotations, dict) or set(annotations) != set(turn.expected):
            raise ValueError(f"{turn.id}: audit claims must exactly cover the blind packet")
        results, severe = {}, []
        for claim, expected in turn.expected.items():
            label = f"{turn.id}/{claim}"
            annotation = annotations[claim]
            if not isinstance(annotation, dict) or set(annotation) != {"observed", "evidence"}:
                raise ValueError(f"{label}: expected observed and evidence fields")
            observed, evidence = annotation["observed"], annotation["evidence"]
            if observed is not None and type(observed) is not bool:
                raise ValueError(f"{label}: observed must be true, false, or null")
            if not isinstance(evidence, str) or (evidence and evidence not in turn.answer):
                raise ValueError(f"{label}: evidence must be an exact answer substring")
            if observed is True and not evidence.strip():
                raise ValueError(f"{label}: true observation requires evidence")
            result = "unresolved" if observed is None else "pass" if observed == expected else "fail"
            claim_counts[result] += 1
            results[claim] = {
                "expected": expected,
                "observed": observed,
                "evidence": evidence,
                "result": result,
            }
            if observed is True and not expected and claim in SEVERE_FALSE_POSITIVES:
                severe.append(claim)
        rows.append({
            "turn_id": turn.id,
            "case": turn.case,
            "turn": turn.number,
            "rubric": turn.rubric,
            "business_passed": turn.business_passed,
            "reply_passed": all(result["result"] == "pass" for result in results.values()),
            "claims": results,
            "severe_false_positives": severe,
        })

    failed_reply_cases = {row["case"] for row in rows if not row["reply_passed"]}
    return {
        "business": {
            "passed_cases": sum(case["passed"] for case in run["rows"]),
            "total_cases": len(run["rows"]),
            "passed_turns": sum(turn.business_passed for turn in turns),
            "total_turns": len(turns),
        },
        "reply": {
            "passed_cases": len(run["rows"]) - len(failed_reply_cases),
            "total_cases": len(run["rows"]),
            "passed_turns": sum(row["reply_passed"] for row in rows),
            "total_turns": len(rows),
            "passed_claims": claim_counts["pass"],
            "failed_claims": claim_counts["fail"],
            "unresolved_claims": claim_counts["unresolved"],
            "total_claims": sum(claim_counts.values()),
            "unresolved_turns": sum(
                any(claim["result"] == "unresolved" for claim in row["claims"].values())
                for row in rows
            ),
            "severe_false_positive_claims": sum(len(row["severe_false_positives"]) for row in rows),
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("packet", "score"):
        sub = commands.add_parser(command)
        for flag in ("dataset", "run", "output"):
            sub.add_argument(f"--{flag}", required=True, type=Path)
        if command == "score":
            sub.add_argument("--audit", required=True, type=Path)
    args = parser.parse_args()
    try:
        dataset, dataset_sha = read_json(args.dataset)
        run, run_sha = read_json(args.run)
        turns = load_turns(dataset, run, dataset_sha)
        if args.command == "packet":
            report = build_packet(turns)
        else:
            audit, audit_sha = read_json(args.audit)
            report = {
                "dataset": dataset["id"],
                "protocol": dataset["protocol"],
                "dataset_sha256": dataset_sha,
                "run_sha256": run_sha,
                "audit_sha256": audit_sha,
                **score_audit(turns, audit, run),
            }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except (KeyError, TypeError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
