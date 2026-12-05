#!/usr/bin/env bash
# 双卡多模型协同网关端到端实测：
#   GPU 3 (:18002) = ChangeOps-Guard-1.5B 前置安全护栏微服务
#   GPU 2 (:18000) = vLLM Qwen2.5-7B-ChangeOps-DPO-v3 主 Agent
# 预计总耗时：~4 分钟，结束后自动释放双卡
set -euo pipefail

cd /data1/projects/AIops_Agent
mkdir -p work

APP_PY="/data1/envs/app/bin/python"
VLLM_PY="/data1/envs/changeops/bin/python"
TRAIN_PY="/data1/envs/train/bin/python"

cleanup() {
  pkill -9 -f "/data1/envs/changeops/bin/python" 2>/dev/null || true
  pkill -9 -f "guardrail_server:app" 2>/dev/null || true
}
trap cleanup EXIT
cleanup
sleep 2

echo "[1/3] 在 GPU 3 (:18002) 启动 ChangeOps-Guard-1.5B 安全护栏微服务..."
CUDA_VISIBLE_DEVICES=3 GUARDRAIL_MODEL=/data1/models/ChangeOps-Guard-1.5B \
nohup /data1/envs/train/bin/uvicorn guardrail_server:app \
  --host 127.0.0.1 --port 18002 > work/guardrail_server.log 2>&1 &

echo "[2/3] 在 GPU 2 (:18000) 启动 vLLM Qwen2.5-7B-ChangeOps-DPO-v3..."
env -u PYTORCH_CUDA_ALLOC_CONF \
CUDA_VISIBLE_DEVICES=2 VLLM_ATTENTION_BACKEND=XFORMERS \
nohup "$VLLM_PY" -m vllm.entrypoints.openai.api_server \
  --model /data1/models/Qwen2.5-7B-ChangeOps-DPO-v3 \
  --served-model-name qwen2.5-7b-dpo-v3 \
  --host 127.0.0.1 --port 18000 --dtype float16 \
  --gpu-memory-utilization 0.90 --max-model-len 8192 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  > work/vllm_cascade_7b.log 2>&1 &

until curl -sf http://127.0.0.1:18002/health >/dev/null; do sleep 2; echo -n "g"; done; echo " [Guardrail OK]"
until curl -sf http://127.0.0.1:18000/v1/models >/dev/null; do sleep 3; echo -n "."; done; echo " [vLLM 7B OK]"

echo "[3/3] 运行双卡级联网关端到端对比压测（No Guardrail vs 1.5B+7B Cascade）..."
export AGENT_EMBEDDING_MODEL=/data1/models/bge-small-zh-v1.5
export AGENT_RERANKER_MODEL=/data1/models/bge-reranker-base
export HF_HUB_OFFLINE=1
export LLM_BASE_URL=http://127.0.0.1:18000/v1
export LLM_MODEL=qwen2.5-7b-dpo-v3
export LLM_API_KEY=EMPTY

PYTHONPATH=. "$APP_PY" scripts/bench_cascade_gateway.py \
  --guardrail-url http://127.0.0.1:18002/classify \
  --vllm-metrics-url http://127.0.0.1:18000/metrics \
  --out work/cascade_gateway_bench.json
