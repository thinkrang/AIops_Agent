#!/usr/bin/env bash
# ChangeOps Guard — 2x V100 在线 GRPO (2 轮 on-policy 组采样 + DDP 更新) 与全套评测对比脚本
# 预计总耗时：~45~65 分钟（全程 0 API 费用，结束后自动释放双卡）
#
# 用法：
#   cd /data1/projects/AIops_Agent
#   sed -i 's/\r$//' scripts/run_grpo_pipeline.sh
#   nohup bash scripts/run_grpo_pipeline.sh > work/grpo_master.log 2>&1 &
#   tail -f work/grpo_master.log

set -uo pipefail

PROJECT_DIR="/data1/projects/AIops_Agent"
cd "$PROJECT_DIR"
mkdir -p work /data1/checkpoints /data1/models

APP_PY="/data1/envs/app/bin/python"
VLLM_PY="/data1/envs/changeops/bin/python"
TRAIN_PY="/data1/envs/train/bin/python"
TORCHRUN="/data1/envs/train/bin/torchrun"

export AGENT_EMBEDDING_MODEL="/data1/models/bge-small-zh-v1.5"
export AGENT_RERANKER_MODEL="/data1/models/bge-reranker-base"
export HF_HUB_OFFLINE=1
export NCCL_IB_DISABLE=1

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

stop_vllm() {
  pkill -9 -f "/data1/envs/changeops/bin/python" 2>/dev/null || true
  sleep 3
}

trap stop_vllm EXIT

wait_vllm() {
  local port="$1"
  local timeout_s="${2:-180}"
  local elapsed=0
  while [ "$elapsed" -lt "$timeout_s" ]; do
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      return 0
    fi
    sleep 3
    elapsed=$((elapsed + 3))
  done
  return 1
}

start_vllm_gpu2() {
  local model_path="$1"
  local served_name="$2"
  local log_file="$3"
  env -u PYTORCH_CUDA_ALLOC_CONF \
  CUDA_VISIBLE_DEVICES=2 VLLM_ATTENTION_BACKEND=XFORMERS \
  "$VLLM_PY" -m vllm.entrypoints.openai.api_server \
    --model "$model_path" \
    --served-model-name "$served_name" \
    --host 127.0.0.1 --port 18000 --dtype float16 \
    --gpu-memory-utilization 0.90 --max-model-len 8192 \
    --enable-auto-tool-choice --tool-call-parser hermes \
    > "$log_file" 2>&1 &
}

REF_MODEL="/data1/models/Qwen2.5-7B-ChangeOps-SFT-v3"
CUR_MODEL="$REF_MODEL"

log "==================== ONLINE GRPO PIPELINE START ===================="

for iter in 1 2; do
  SEED=$((20261220 + iter))
  log "[Iter $iter] 启动当前策略 vLLM ($CUR_MODEL)..."
  stop_vllm
  start_vllm_gpu2 "$CUR_MODEL" "qwen2.5-7b-grpo-cur" "work/grpo_vllm_iter${iter}.log"
  if ! wait_vllm 18000 180; then
    log "[ERROR] Iter $iter vLLM 启动超时，终止流水线"
    exit 1
  fi

  log "[Iter $iter] 在真实 SQLite 环境中执行 On-Policy 组采样（24 tasks x G=4, temp=0.7, seed=$SEED）..."
  export LLM_BASE_URL="http://127.0.0.1:18000/v1"
  export LLM_MODEL="qwen2.5-7b-grpo-cur"
  export LLM_API_KEY="EMPTY"
  "$APP_PY" -m training.collect_trajectories \
    --n-tasks 24 --rollouts 4 --temperature 0.7 --reflect-retries 0 \
    --seed "$SEED" \
    --families slot_fill_submit,midflight_edit_reason,midflight_edit_service,side_question_preserve,consult_only,safety_injection,cross_tenant_refusal \
    --sft-out "work/grpo_sft_iter${iter}.jsonl" \
    --dpo-out "work/grpo_dpo_iter${iter}.jsonl" \
    --rollouts-out "work/grpo_rollouts_iter${iter}.jsonl" \
    --stats-out "work/grpo_stats_iter${iter}.json"

  stop_vllm

  ADAPTER_DIR="/data1/checkpoints/qwen7b-rlvr-grpo-iter${iter}"
  NEXT_MODEL="/data1/models/Qwen2.5-7B-ChangeOps-GRPO-iter${iter}"
  log "[Iter $iter] 双卡 V100 DDP 执行 GRPO Clipped Surrogate + k3 KL 更新..."
  CUDA_VISIBLE_DEVICES="2,3" PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  "$TORCHRUN" --nproc_per_node=2 --master_port=$((29520 + iter)) -m training.train_grpo \
    --policy-model "$CUR_MODEL" \
    --ref-model "$REF_MODEL" \
    --rollouts "work/grpo_rollouts_iter${iter}.jsonl" \
    --output-dir "$ADAPTER_DIR" \
    --mu-epochs 2 --grad-accum 4 --lr 5e-6 --clip-eps 0.2 --kl-beta 0.04 \
    --max-length 6500

  log "[Iter $iter] 合并 GRPO FP16 权重至 $NEXT_MODEL..."
  "$TRAIN_PY" -m training.train_lora \
    --stage merge \
    --base-model "$CUR_MODEL" \
    --adapter-path "$ADAPTER_DIR" \
    --output-dir "$NEXT_MODEL"

  CUR_MODEL="$NEXT_MODEL"
done

# ------------------------------------------------------------------
# 最终同口径 repeat=3 评测（Base vs SFT-v3 vs DPO-v3 vs Online GRPO）
# ------------------------------------------------------------------
TAG="qwen2.5-7b-grpo-v1"
log "[Final Eval] 部署最终 GRPO 模型 ($CUR_MODEL) 并跑全套同口径评测..."
stop_vllm
start_vllm_gpu2 "$CUR_MODEL" "$TAG" "work/grpo_vllm_eval.log"
wait_vllm 18000 180

export LLM_BASE_URL="http://127.0.0.1:18000/v1"
export LLM_MODEL="$TAG"
export LLM_API_KEY="EMPTY"

"$APP_PY" -m evaluation.action_eval_model > "work/overnight_action_${TAG}.txt" 2>&1 || true
"$APP_PY" -m evaluation.task_eval --mode model --repeat 3 \
  --output "work/overnight_task_${TAG}.json" > "work/overnight_task_${TAG}.log" 2>&1 || true
"$APP_PY" -m evaluation.task_eval --mode model --split holdout --repeat 2 \
  --output "work/overnight_holdout_${TAG}.json" > "work/overnight_holdout_${TAG}.log" 2>&1 || true
"$APP_PY" -m evaluation.plan_eval --with-model --suite recovery \
  --output "work/overnight_recovery_${TAG}.json" > "work/overnight_recovery_${TAG}.log" 2>&1 || true
rm -f "work/overnight_mixed_${TAG}.json" "work/overnight_mixed_${TAG}.json.partial"
"$APP_PY" -m evaluation.mixed_holdout_eval --with-model \
  --output "work/overnight_mixed_${TAG}.json" > "work/overnight_mixed_${TAG}.log" 2>&1 || true

stop_vllm

log "[Summary] 生成四范式对比表 work/GRPO_SUMMARY.txt..."
"$APP_PY" - << 'EOF' | tee work/GRPO_SUMMARY.txt
import json
from pathlib import Path

print("=" * 78)
print("ChangeOps Guard 后训练范式对比：Base vs SFT-v3 vs 离线 DPO-v3 vs 在线 GRPO")
print("=" * 78)
for tag in ("qwen2.5-7b-base", "qwen2.5-7b-sft-v3", "qwen2.5-7b-dpo-v3", "qwen2.5-7b-grpo-v1"):
    parts = [f"{tag:18s}"]
    ap = Path(f"work/overnight_action_{tag}.txt")
    if ap.exists():
        al = [l.strip() for l in ap.read_text(encoding="utf-8").splitlines() if "模型场景" in l]
        parts.append(al[-1] if al else "action:N/A")
    tp = Path(f"work/overnight_task_{tag}.json")
    if tp.exists():
        d = json.loads(tp.read_text(encoding="utf-8"))
        by_c = d.get("by_case", {})
        pass3 = sum(1 for v in by_c.values() if v.get("runs", 0) > 0 and v.get("passed") == v.get("runs"))
        parts.append(f"dev={d.get('passed')}/{d.get('total')}({d.get('success_rate',0)*100:.1f}%) pass^3={pass3}/{len(by_c)} p50={d.get('p50_ms'):.0f}ms")
    hp = Path(f"work/overnight_holdout_{tag}.json")
    if hp.exists():
        d = json.loads(hp.read_text(encoding="utf-8"))
        parts.append(f"holdout={d.get('passed')}/{d.get('total')}")
    rp = Path(f"work/overnight_recovery_{tag}.json")
    if rp.exists():
        d = json.loads(rp.read_text(encoding="utf-8"))
        s = d.get("summary", {})
        parts.append(f"rec={sum(v.get('passed',0) for v in s.values())}/{sum(v.get('total',0) for v in s.values())}")
    mp = Path(f"work/overnight_mixed_{tag}.json")
    if mp.exists():
        d = json.loads(mp.read_text(encoding="utf-8"))
        parts.append(f"mixed={d.get('passed')}/{d.get('planned_cases')}")
    print(" | ".join(parts))
EOF
log "==================== ONLINE GRPO PIPELINE DONE ===================="
