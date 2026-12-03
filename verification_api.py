"""Authenticated HTTP entry points for incident snapshot verification."""
from datetime import timezone
from typing import Annotated, Literal
import hashlib
import hmac
import json
import os
import time

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

import snapshot_verify as incidents
from auth import CurrentUser

router = APIRouter()
ClusterCode = Annotated[str, Field(min_length=1, max_length=32, pattern=r"^[A-Z0-9_-]+$")]


class RequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SubmitRequest(RequestBody):
    incident_id: str = Field(min_length=1, max_length=64)
    claim: str = Field(min_length=1, max_length=500)
    cluster_code: ClusterCode | None = None
    observed_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def require_cluster_for_observation(self):
        if self.observed_at is not None and self.cluster_code is None:
            raise ValueError("填写观测时间时需提供集群可用区")
        return self


class ReviewVersion(RequestBody):
    expected_revision: int = Field(ge=1, strict=True)


class ReviewRequest(ReviewVersion):
    outcome: Literal["eligible_to_rollback", "self_healed_supported", "insufficient_evidence"]
    note: str = Field(min_length=1, max_length=500)


class CmdbEvent(RequestBody):
    event_id: str = Field(min_length=1, max_length=100)
    incident_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Z0-9_-]+$")
    source_version: int = Field(ge=1, le=2**63 - 1, strict=True)
    record_id: str = Field(min_length=1, max_length=100)
    status: Literal["degraded", "recovered"]
    deploy_ref: str | None = Field(default=None, min_length=1, max_length=100)
    recovered_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_recovery(self):
        if self.status == "recovered":
            if not self.deploy_ref or self.recovered_at is None:
                raise ValueError("已恢复必须提供发布流水号和恢复时间")
            self.recovered_at = self.recovered_at.astimezone(timezone.utc)
        elif self.deploy_ref is not None or self.recovered_at is not None:
            raise ValueError("异常状态不能带恢复流水或时间")
        return self


@router.get("/incidents")
def list_owned_incidents(user: CurrentUser):
    return {"incidents": incidents.list_incidents(user)}


@router.get("/incidents/{incident_id}/assessment")
def inspect_owned_incident(incident_id: str, user: CurrentUser):
    try:
        return incidents.inspect(user, incident_id)
    except incidents.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/incidents/{incident_id}/cluster-check")
def check_cluster(
    incident_id: str,
    user: CurrentUser,
    cluster_code: Annotated[ClusterCode | None, Query()] = None,
    observed_at: AwareDatetime | None = None,
):
    try:
        return incidents.inspect_cluster(user, incident_id, cluster_code, observed_at)
    except incidents.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/verifications")
def list_verifications(user: CurrentUser, queue: bool = False):
    try:
        return {"cases": incidents.list_cases(user, queue=queue)}
    except incidents.Forbidden as exc:
        raise HTTPException(403, str(exc)) from exc


@router.post("/verifications")
def submit_verification(body: SubmitRequest, user: CurrentUser):
    try:
        return incidents.submit(
            user,
            body.incident_id,
            body.claim,
            cluster_code=body.cluster_code,
            observed_at=body.observed_at,
        )
    except incidents.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except incidents.Conflict as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/verifications/{case_id}")
def verification_detail(case_id: str, user: CurrentUser):
    try:
        return incidents.detail(user, case_id)
    except incidents.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc


def _review(user, case_id, revision, **kwargs):
    try:
        return incidents.review(user, case_id, revision, **kwargs)
    except incidents.Forbidden as exc:
        raise HTTPException(403, str(exc)) from exc
    except incidents.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except incidents.Conflict as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/verifications/{case_id}/recheck")
def refresh_evidence(case_id: str, body: ReviewVersion, user: CurrentUser):
    return _review(user, case_id, body.expected_revision)


@router.post("/verifications/{case_id}/decision")
def decide_verification(case_id: str, body: ReviewRequest, user: CurrentUser):
    return _review(
        user, case_id, body.expected_revision, outcome=body.outcome, note=body.note
    )


@router.post("/cmdb-evidence/{tenant}/webhook")
async def cmdb_evidence(tenant: str, request: Request):
    """Receive a tenant-scoped, HMAC-signed CMDB deployment event."""
    from starlette.concurrency import run_in_threadpool

    try:
        keys = json.loads(os.environ.get("OPS_CMDB_KEYS", "{}"))
        key = keys.get(tenant) if isinstance(keys, dict) else None
        stamp = request.headers.get("X-Ops-Timestamp", "")
        signature = request.headers.get("X-Ops-Signature", "").lower()
        if not isinstance(key, str) or not key or abs(int(time.time()) - int(stamp)) > 300:
            raise ValueError
    except ValueError as exc:
        raise HTTPException(401, "CMDB 事件认证失败") from exc
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 8192:
            raise HTTPException(413, "CMDB 事件过大")
        raw.extend(chunk)
    expected = hmac.new(key.encode(), f"{tenant}.{stamp}.".encode() + raw, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected.encode(), signature.encode()):
        raise HTTPException(401, "CMDB 事件认证失败")
    try:
        event = CmdbEvent.model_validate_json(raw)
    except ValidationError as exc:
        raise HTTPException(422, "CMDB 记录格式不合法") from exc
    try:
        payload = event.model_dump(mode="json", exclude={"event_id"})
        return await run_in_threadpool(
            incidents.ingest_cmdb_evidence, tenant, event.event_id, payload
        )
    except incidents.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except incidents.Conflict as exc:
        raise HTTPException(409, str(exc)) from exc
