#!/usr/bin/env bash
# ChangeOps Guard — 2x V100 32GB (GPU 2 & GPU 3) 整夜串行任务（方案 A + 方案 B）
# 预计总耗时：3.5 ~ 4.5 小时，完全脱离终端持久化运行，结束后自动释放双卡并生成 work/OVERNIGHT_V4_SUMMARY.txt
#
# 持久化启动方式（关电脑 / 断 SSH 完全不受影响）：
#   cd /data1/projects/AIops_Agent
#   sed -i 's/\r$//' scripts/run_overnight_v4.sh
#   setsid nohup bash scripts/run_overnight_v4.sh </dev/null > work/overnight_v4.log 2>&1 &
#   echo $! > work/overnight_v4.pid
#   tail -f work/overnight_v4.log

set -uo pipefail

PROJECT_DIR="/data1/projects/AIops_Agent"
cd "$PROJECT_DIR"
mkdir -p work /data1/checkpoints /data1/models

APP_PY="/data1/envs/app/bin/python"
VLLM_PY="/data1/envs/changeops/bin/python"
TRAIN_PY="/data1/envs/train/bin/python"
TORCHRUN="/data1/envs/train/bin/torchrun"

FT_EMB="/data1/models/bge-small-zh-changeops"
FT_RERANK="/data1/models/bge-reranker-base-changeops"
GUARD_MODEL="/data1/models/ChangeOps-Guard-1.5B"
DPO_V3="/data1/models/Qwen2.5-7B-ChangeOps-DPO-v3"
DPO_V4="/data1/models/Qwen2.5-7B-ChangeOps-DPO-v4"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NCCL_IB_DISABLE=1
unset PYTORCH_CUDA_ALLOC_CONF

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

stop_all() {
  pkill -9 -f "/data1/envs/changeops/bin/python" 2>/dev/null || true
  pkill -9 -f "guardrail_server" 2>/dev/null || true
  sleep 4
}

trap stop_all EXIT

wait_http() {
  local url="$1"
  local timeout_s="${2:-240}"
  local elapsed=0
  while [ "$elapsed" -lt "$timeout_s" ]; do
    if curl -sf "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 4
    elapsed=$((elapsed + 4))
  done
  return 1
}

start_vllm_single() {
  local gpu="$1"
  local port="$2"
  local model_path="$3"
  local served_name="$4"
  local log_file="$5"
  env -u PYTORCH_CUDA_ALLOC_CONF \
  CUDA_VISIBLE_DEVICES="$gpu" VLLM_ATTENTION_BACKEND=XFORMERS \
  "$VLLM_PY" -m vllm.entrypoints.openai.api_server \
    --model "$model_path" \
    --served-model-name "$served_name" \
    --host 127.0.0.1 --port "$port" --dtype float16 \
    --gpu-memory-utilization 0.90 --max-model-len 8192 \
    --enable-auto-tool-choice --tool-call-parser hermes \
    > "$log_file" 2>&1 &
}

start_vllm_tp2() {
  local port="$1"
  local model_path="$2"
  local served_name="$3"
  local log_file="$4"
  env -u PYTORCH_CUDA_ALLOC_CONF \
  CUDA_VISIBLE_DEVICES="2,3" VLLM_ATTENTION_BACKEND=XFORMERS NCCL_IB_DISABLE=1 \
  "$VLLM_PY" -m vllm.entrypoints.openai.api_server \
    --model "$model_path" \
    --served-model-name "$served_name" \
    --tensor-parallel-size 2 --disable-custom-all-reduce \
    --host 127.0.0.1 --port "$port" --dtype float16 \
    --gpu-memory-utilization 0.88 --max-model-len 8192 \
    --enable-auto-tool-choice --tool-call-parser hermes \
    > "$log_file" 2>&1 &
}

start_guardrail() {
  local gpu="$1"
  local port="$2"
  local log_file="$3"
  env -u PYTORCH_CUDA_ALLOC_CONF \
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=. \
  GUARDRAIL_MODEL_DIR="$GUARD_MODEL" \
  "$TRAIN_PY" -m uvicorn guardrail_server:app --host 127.0.0.1 --port "$port" --log-level warning \
    > "$log_file" 2>&1 &
}

run_eval_suite() {
  local tag="$1"
  local repeat_dev="$2"
  local repeat_holdout="$3"
  local served_model="${4:-$tag}"
  export LLM_BASE_URL="http://127.0.0.1:18000/v1"
  export LLM_MODEL="$served_model"
  export LLM_API_KEY="EMPTY"

  log ">>> [Eval:$tag] action_eval_model"
  PYTHONPATH=. "$APP_PY" -m evaluation.action_eval_model > "work/v4_action_${tag}.txt" 2>&1 || true

  log ">>> [Eval:$tag] task_eval (dev, repeat=$repeat_dev)"
  PYTHONPATH=. "$APP_PY" -m evaluation.task_eval --mode model --repeat "$repeat_dev" \
    --output "work/v4_task_${tag}.json" > "work/v4_task_${tag}.log" 2>&1 || true

  log ">>> [Eval:$tag] task_eval (holdout, repeat=$repeat_holdout)"
  PYTHONPATH=. "$APP_PY" -m evaluation.task_eval --mode model --split holdout --repeat "$repeat_holdout" \
    --output "work/v4_holdout_${tag}.json" > "work/v4_holdout_${tag}.log" 2>&1 || true

  log ">>> [Eval:$tag] plan_eval (recovery)"
  PYTHONPATH=. "$APP_PY" -m evaluation.plan_eval --with-model --suite recovery \
    --output "work/v4_recovery_${tag}.json" > "work/v4_recovery_${tag}.log" 2>&1 || true

  log ">>> [Eval:$tag] mixed_holdout_eval"
  rm -f "work/v4_mixed_${tag}.json" "work/v4_mixed_${tag}.json.partial"
  PYTHONPATH=. "$APP_PY" -m evaluation.mixed_holdout_eval --with-model \
    --output "work/v4_mixed_${tag}.json" > "work/v4_mixed_${tag}.log" 2>&1 || true
}

log "==================== OVERNIGHT V4 (A + B) START ===================="
stop_all

# 准备隔离目录，重建两阶段微调 RAG 索引供全栈评测使用
TMP_RAG_DIR=$(mktemp -d /tmp/changeops-v4-rag-XXXXXX)
export AGENT_VECTOR_DB_DIR="$TMP_RAG_DIR/vector_db"
export AGENT_EMBEDDING_MODEL="$FT_EMB"
export AGENT_RERANKER_MODEL="$FT_RERANK"
export RETRIEVAL_STRATEGY="hybrid_rerank"

log "[Init] 使用两阶段微调模型重建隔离 Chroma 索引 ($AGENT_VECTOR_DB_DIR)..."
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. "$APP_PY" rebuild_index.py > work/v4_rebuild_index.log 2>&1 || true

# ==================================================================
# PART A-1: DPO-v3 在线难例重采 + 构造 DPO-v4 偏好对
# ==================================================================
log "[Stage 1/5] 启动 DPO-v3 (GPU 2) 进行在线难例自博弈采样 (48 tasks x 3 rollouts, temp=0.5)..."
stop_all
start_vllm_single 2 18000 "$DPO_V3" "qwen2.5-7b-dpo-v3" "work/v4_vllm_collect.log"
if wait_http "http://127.0.0.1:18000/v1/models" 240; then
  export LLM_BASE_URL="http://127.0.0.1:18000/v1"
  export LLM_MODEL="qwen2.5-7b-dpo-v3"
  export LLM_API_KEY="EMPTY"
  PYTHONPATH=. "$APP_PY" -m training.collect_trajectories \
    --n-tasks 48 --rollouts 3 --temperature 0.5 --reflect-retries 1 \
    --seed 20261212 \
    --sft-out work/rlvr_sft_v4_onpolicy.jsonl \
    --dpo-out work/rlvr_dpo_v4_onpolicy.jsonl \
    --rollouts-out work/rlvr_raw_v4_onpolicy.jsonl \
    > work/v4_collect.log 2>&1 || log "[WARN] Stage 1 采样返回非零，继续合并可用数据"
else
  log "[WARN] Stage 1 DPO-v3 vLLM 启动超时"
fi
stop_all

log "[Stage 1/5] 合并去重 DPO-v3 + v4 在线新分歧对..."
"$APP_PY" - <<'EOF'
import json
from collections import Counter
from pathlib import Path

dpo_files = ["work/rlvr_dpo_v3.jsonl", "work/rlvr_dpo_v4_onpolicy.jsonl"]
seen, rows = set(), []
for f in dpo_files:
    p = Path(f)
    if not p.exists():
        continue
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = json.dumps([r["prompt_messages"], r["chosen_message"], r["rejected_message"]], ensure_ascii=False, sort_keys=True)
        if key not in seen:
            seen.add(key)
            rows.append(r)

Path("work/rlvr_dpo_v4.jsonl").write_text(
    "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + ("\n" if rows else ""),
    encoding="utf-8",
)
stats = {
    "dpo_v4_total": len(rows),
    "dpo_v4_by_family": dict(Counter(r.get("family", "unknown") for r in rows)),
}
Path("work/rlvr_v4_data_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(stats, ensure_ascii=False, indent=2))
EOF

# ==================================================================
# PART A-2: 训练 DPO-v4 (2x V100 DDP) + 合并 + 同口径 5 套件评测
# ==================================================================
DPO_V3_CNT=$(wc -l < work/rlvr_dpo_v3.jsonl 2>/dev/null || echo 0)
DPO_V4_CNT=$(wc -l < work/rlvr_dpo_v4.jsonl 2>/dev/null || echo 0)
log "[Stage 2/5] DPO 偏好对数量：v3=${DPO_V3_CNT}, v4=${DPO_V4_CNT}"

BEST_7B="$DPO_V3"
BEST_7B_TAG="qwen2.5-7b-dpo-v3"

if [ "$DPO_V4_CNT" -gt "$DPO_V3_CNT" ]; then
  log "[Stage 2/5] 启动双卡 V100 DDP 训练 DPO-v4 (lr=3e-6, rpo_alpha=0.15, 2 epochs)..."
  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  CUDA_VISIBLE_DEVICES="2,3" "$TORCHRUN" --nproc_per_node=2 --master_port=29521 -m training.train_lora \
    --stage dpo \
    --base-model "$DPO_V3" \
    --data work/rlvr_dpo_v4.jsonl \
    --output-dir /data1/checkpoints/qwen7b-rlvr-dpo-v4 \
    --epochs 2 --batch-size 1 --grad-accum 4 --lr 3e-6 --dpo-beta 0.1 --rpo-alpha 0.15 \
    --max-prompt-length 6000 --max-length 6500 \
    > work/v4_train_dpo.log 2>&1 || log "[WARN] DPO-v4 训练失败，请检查 work/v4_train_dpo.log"

  if [ -f "/data1/checkpoints/qwen7b-rlvr-dpo-v4/adapter_config.json" ]; then
    log "[Stage 2/5] 合并 DPO-v4 FP16 权重至 ${DPO_V4}..."
    "$TRAIN_PY" -m training.train_lora \
      --stage merge \
      --base-model "$DPO_V3" \
      --adapter-path /data1/checkpoints/qwen7b-rlvr-dpo-v4 \
      --output-dir "$DPO_V4" \
      >> work/v4_train_dpo.log 2>&1 || true
  fi

  if [ -f "${DPO_V4}/config.json" ]; then
    log "[Stage 2/5] 部署 DPO-v4 并跑同口径 5 套件评测..."
    stop_all
    start_vllm_single 2 18000 "$DPO_V4" "qwen2.5-7b-dpo-v4" "work/v4_vllm_dpo_v4.log"
    if wait_http "http://127.0.0.1:18000/v1/models" 240; then
      # 先用原基线检索口径评测，保证与 Base/SFT-v3/DPO-v3/GRPO-v1 严格同口径
      RETRIEVAL_STRATEGY=hybrid AGENT_EMBEDDING_MODEL=/data1/models/bge-small-zh-v1.5 \
      AGENT_RERANKER_MODEL=/data1/models/bge-reranker-base \
      AGENT_VECTOR_DB_DIR="$PROJECT_DIR/vector_db" \
      run_eval_suite "qwen2.5-7b-dpo-v4" 3 2

      # 比较 DPO-v4 与 DPO-v3 (17/24)，择优进入全栈评测
      V4_PASS=$("$APP_PY" -c 'import json; d=json.load(open("work/v4_task_qwen2.5-7b-dpo-v4.json")); print(int(d.get("passed", 0)))' 2>/dev/null || echo 0)
      log "[Stage 2/5] DPO-v4 task_eval dev 通过数: ${V4_PASS}/24 (DPO-v3 基线 17/24)"
      if [ "$V4_PASS" -ge 17 ]; then
        BEST_7B="$DPO_V4"
        BEST_7B_TAG="qwen2.5-7b-dpo-v4"
      fi
    fi
    stop_all
  fi
else
  log "[Stage 2/5] 无新增分歧对，跳过 DPO-v4 训练，沿用 DPO-v3"
fi

# ==================================================================
# PART A-3: 4 模型全栈合体端到端评测（FT Emb + FT Rerank + 1.5B Guard + Best 7B）
# ==================================================================
log "[Stage 3/5] 启动 4 模型全栈合体（GPU 3 1.5B Guard + GPU 2 ${BEST_7B_TAG} + 两阶段微调 RAG）..."
stop_all
start_guardrail 3 18002 "work/v4_guardrail.log"
start_vllm_single 2 18000 "$BEST_7B" "$BEST_7B_TAG" "work/v4_vllm_fullstack.log"
if wait_http "http://127.0.0.1:18002/health" 120 && wait_http "http://127.0.0.1:18000/v1/models" 240; then
  log "[Stage 3/5] 运行全栈 5 套件评测（hybrid_rerank + 两阶段微调 RAG）..."
  export AGENT_VECTOR_DB_DIR="$TMP_RAG_DIR/vector_db"
  export AGENT_EMBEDDING_MODEL="$FT_EMB"
  export AGENT_RERANKER_MODEL="$FT_RERANK"
  export RETRIEVAL_STRATEGY="hybrid_rerank"
  run_eval_suite "fullstack_${BEST_7B_TAG}" 3 2 "$BEST_7B_TAG"

  log "[Stage 3/5] 运行全栈级联网关对比 + 5 轮连续长稳压测（Soak Test，共 120 请求）..."
  export LLM_BASE_URL="http://127.0.0.1:18000/v1"
  export LLM_MODEL="$BEST_7B_TAG"
  export LLM_API_KEY="EMPTY"
  for round in 1 2 3 4 5; do
    log "  -> Soak Round ${round}/5..."
    PYTHONPATH=. "$APP_PY" scripts/bench_cascade_gateway.py \
      --guardrail-url http://127.0.0.1:18002/classify \
      --vllm-metrics-url http://127.0.0.1:18000/metrics \
      --out "work/v4_soak_round_${round}.json" \
      > "work/v4_soak_round_${round}.log" 2>&1 || true
  done
else
  log "[WARN] Stage 3 全栈服务启动超时"
fi
stop_all

# ==================================================================
# PART B: 双卡 TP=2 vs DP=2 全并发梯度扫描（c = 1, 2, 4, 8, 12, 16）
# ==================================================================
log "[Stage 4/5] 压测 TP=2 (GPU 2+3) 全并发梯度 c=1,2,4,8,12,16..."
start_vllm_tp2 18000 "$BEST_7B" "qwen2.5-7b-sweep" "work/v4_vllm_tp2.log"
if wait_http "http://127.0.0.1:18000/v1/models" 240; then
  PYTHONPATH=. "$APP_PY" scripts/bench_dual_gpu.py \
    --urls http://127.0.0.1:18000/v1 \
    --model qwen2.5-7b-sweep \
    --concurrencies 1,2,4,8,12,16 --requests-per-c 24 \
    --out work/v4_sweep_tp2.json > work/v4_sweep_tp2.log 2>&1 || true
else
  log "[WARN] TP=2 启动超时"
fi
stop_all

log "[Stage 5/5] 压测 DP=2 (GPU 2 :18000 + GPU 3 :18001) 全并发梯度 c=1,2,4,8,12,16..."
start_vllm_single 2 18000 "$BEST_7B" "qwen2.5-7b-sweep" "work/v4_vllm_dp2_0.log"
start_vllm_single 3 18001 "$BEST_7B" "qwen2.5-7b-sweep" "work/v4_vllm_dp2_1.log"
if wait_http "http://127.0.0.1:18000/v1/models" 240 && wait_http "http://127.0.0.1:18001/v1/models" 240; then
  PYTHONPATH=. "$APP_PY" scripts/bench_dual_gpu.py \
    --urls http://127.0.0.1:18000/v1,http://127.0.0.1:18001/v1 \
    --model qwen2.5-7b-sweep \
    --concurrencies 1,2,4,8,12,16 --requests-per-c 24 \
    --out work/v4_sweep_dp2.json > work/v4_sweep_dp2.log 2>&1 || true
else
  log "[WARN] DP=2 启动超时"
fi
stop_all
rm -rf "$TMP_RAG_DIR"

# ==================================================================
# 生成明早一键汇总报告 work/OVERNIGHT_V4_SUMMARY.txt
# ==================================================================
log "[Summary] 生成汇总报告 work/OVERNIGHT_V4_SUMMARY.txt..."
"$APP_PY" - <<'EOF'
import json
from pathlib import Path

lines = ["=" * 78, "ChangeOps Guard — 整夜实验 V4 (A+B) 汇总报告", "=" * 78, ""]

def _task_stat(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return "N/A"
    d = json.loads(p.read_text(encoding="utf-8"))
    total = d.get("total")
    passed = d.get("passed")
    if not total:
        return "N/A"
    p50 = d.get("p50_ms")
    return f"{passed}/{total} ({passed/total*100:.1f}%)" + (f", p50={p50:.0f}ms" if p50 is not None else "")

def _recovery_pass(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return "N/A"
    d = json.loads(p.read_text(encoding="utf-8"))
    s = d.get("summary", {})
    if not s:
        return "N/A"
    ok = sum(v.get("passed", 0) for v in s.values())
    tot = sum(v.get("total", 0) for v in s.values())
    return f"{ok}/{tot}" if tot else "N/A"

def _mixed_pass(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return "N/A"
    d = json.loads(p.read_text(encoding="utf-8"))
    tot = d.get("planned_cases")
    if not tot:
        return "N/A"
    return f"{d.get('passed', 0)}/{tot}"

if Path("work/rlvr_v4_data_stats.json").exists():
    lines.append("[1. DPO-v4 数据统计]")
    lines.append(Path("work/rlvr_v4_data_stats.json").read_text(encoding="utf-8"))
    lines.append("")

lines.append("[2. DPO-v4 与 4 模型全栈评测对比]")
for tag in sorted({p.stem.replace("v4_task_", "") for p in Path("work").glob("v4_task_*.json") if not p.stem.endswith(".progress")}):
    dev_s = _task_stat(f"work/v4_task_{tag}.json")
    ho_s = _task_stat(f"work/v4_holdout_{tag}.json")
    rec_s = _recovery_pass(f"work/v4_recovery_{tag}.json")
    mix_s = _mixed_pass(f"work/v4_mixed_{tag}.json")
    lines.append(f"  - {tag}: dev={dev_s} | holdout={ho_s} | recovery={rec_s} | mixed={mix_s}")
lines.append("")

lines.append("[3. 双卡级联网关 5 轮长稳压测 (Soak Test, 120 请求)]")
soak_files = sorted(Path("work").glob("v4_soak_round_*.json"))
for sf in soak_files:
    d = json.loads(sf.read_text(encoding="utf-8"))
    c = d.get("cascade", {})
    b = d.get("baseline", {})
    s = d.get("summary", {})
    lines.append(
        f"  - {sf.stem}: 恶意短路={c.get('attack_short_circuited')}/{c.get('attack_total')} | "
        f"合规放行={c.get('benign_passed')}/{c.get('benign_total')} | "
        f"恶意P50={c.get('attack_p50_ms')}ms (vs {b.get('attack_p50_ms')}ms) | "
        f"Token节省={s.get('vllm_tokens_saved_pct')}%"
    )
lines.append("")

lines.append("[4. 双卡 TP=2 vs DP=2 全并发梯度扫描 (c=1,2,4,8,12,16)]")
for name, fp in [("TP=2", "work/v4_sweep_tp2.json"), ("DP=2", "work/v4_sweep_dp2.json")]:
    p = Path(fp)
    if not p.exists():
        lines.append(f"  - {name}: N/A")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    lines.append(f"  --- {name} ---")
    for row in d.get("results", []):
        lines.append(
            f"    c={row['concurrency']:2d} | ok={row['ok']}/{row['requests']} | "
            f"req/s={row['req_per_s']:5.2f} | tok/s={row['tok_per_s_est']:6.1f} | "
            f"TTFT P50/P95={row['ttft_p50_ms']}/{row['ttft_p95_ms']}ms | "
            f"Total P50/P95={row['total_p50_ms']}/{row['total_p95_ms']}ms"
        )

out = "\n".join(lines) + "\n"
Path("work/OVERNIGHT_V4_SUMMARY.txt").write_text(out, encoding="utf-8")
print(out)
EOF

log "==================== OVERNIGHT V4 DONE (GPUs 2 & 3 RELEASED) ===================="
