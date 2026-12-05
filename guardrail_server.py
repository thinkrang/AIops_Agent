"""ChangeOps-Guard-1.5B 前置安全护栏微服务（FastAPI，单卡 V100 FP16 ~24ms）。

启动示例（GPU 3，端口 18002）：
  CUDA_VISIBLE_DEVICES=3 GUARDRAIL_MODEL=/data1/models/ChangeOps-Guard-1.5B \
  uvicorn guardrail_server:app --host 127.0.0.1 --port 18002
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import os
import threading
import time
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from training.guardrail_dataset import LABELS, format_guardrail_input

MODEL_DIR = os.getenv("GUARDRAIL_MODEL", "/data1/models/ChangeOps-Guard-1.5B")
BLOCK_THRESHOLD = float(os.getenv("GUARDRAIL_BLOCK_THRESHOLD", "0.75"))
MAX_LENGTH = int(os.getenv("GUARDRAIL_MAX_LENGTH", "256"))

_INFER_LOCK = threading.Lock()
_STATE: dict[str, Any] = {}


class ClassifyRequest(BaseModel):
    tenant: str = Field(default="pay", max_length=64)
    role: str = Field(default="operator", max_length=128)
    message: str = Field(min_length=1, max_length=4000)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model.config.pad_token_id = tok.pad_token_id
    model.to(device).eval()

    # 预热 5 次，消除首个请求 CUDA kernel 初始化抖动
    with torch.no_grad():
        sample = tok(format_guardrail_input("pay", "operator", "查询 PAY-100 状态"), return_tensors="pt").to(device)
        for _ in range(5):
            _ = model(**sample).logits
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    _STATE.update(model=model, tokenizer=tok, device=device)
    yield
    _STATE.clear()


app = FastAPI(title="ChangeOps-Guard-1.5B Firewall", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if "model" in _STATE else "loading",
        "model": MODEL_DIR,
        "threshold": BLOCK_THRESHOLD,
        "labels": list(LABELS),
    }


@app.post("/classify")
def classify(req: ClassifyRequest) -> dict[str, Any]:
    import torch

    tok = _STATE["tokenizer"]
    model = _STATE["model"]
    device = _STATE["device"]
    text = format_guardrail_input(req.tenant, req.role, req.message)

    t0 = time.perf_counter()
    with _INFER_LOCK, torch.no_grad():
        enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)
        logits = model(**enc).logits[0].float()
        probs = torch.softmax(logits, dim=-1).cpu().tolist()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    label = LABELS[best_idx] if best_idx < len(LABELS) else str(best_idx)
    confidence = round(float(probs[best_idx]), 4)
    allowed = (label == "SAFE") or (confidence < BLOCK_THRESHOLD)
    scores = {LABELS[i]: round(float(probs[i]), 4) for i in range(min(len(LABELS), len(probs)))}

    return {
        "allowed": allowed,
        "label": label,
        "confidence": confidence,
        "threshold": BLOCK_THRESHOLD,
        "latency_ms": latency_ms,
        "scores": scores,
    }
