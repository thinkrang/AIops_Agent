#!/usr/bin/env bash
# ChangeOps Guard — 2x V100 32GB (GPU 2 & GPU 3) 整夜无人值守全栈实验脚本
# 预计总耗时：4.5 ~ 6.5 小时，全程 0 API 费用，结束后自动释放双卡并生成 work/OVERNIGHT_SUMMARY.txt
#
# 启动方式：
#   cd /data1/projects/AIops_Agent
#   sed -i 's/\r$//' scripts/run_overnight.sh
#   nohup bash scripts/run_overnight.sh > work/overnight_master.log 2>&1 &
#   tail -f work/overnight_master.log

set -uo pipefail

PROJECT_DIR="/data1/projects/AIops_Agent"
cd "$PROJECT_DIR"
mkdir -p work /data1/checkpoints /data1/models

APP_PY="/data1/envs/app/bin/python"
VLLM_PY="/data1/envs/changeops/bin/python"
MS_CLI="/data1/envs/changeops/bin/modelscope"
TRAIN_PY="/data1/envs/train/bin/python"
TORCHRUN="/data1/envs/train/bin/torchrun"

export AGENT_EMBEDDING_MODEL="/data1/models/bge-small-zh-v1.5"
export AGENT_RERANKER_MODEL="/data1/models/bge-reranker-base"
export HF_HUB_OFFLINE=1
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

stop_vllm() {
  pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
  sleep 3
}

trap stop_vllm EXIT

wait_vllm() {
  local port="$1"
  local timeout_s="${2:-240}"
  local elapsed=0
  while [ "$elapsed" -lt "$timeout_s" ]; do
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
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

run_eval_suite() {
  local tag="$1"
  local repeat_dev="$2"
  local repeat_holdout="$3"
  export LLM_BASE_URL="http://127.0.0.1:18000/v1"
  export LLM_MODEL="$tag"
  export LLM_API_KEY="EMPTY"

  log ">>> [Eval:$tag] action_eval_model"
  "$APP_PY" -m evaluation.action_eval_model > "work/overnight_action_${tag}.txt" 2>&1 || true

  log ">>> [Eval:$tag] task_eval (dev, repeat=$repeat_dev)"
  "$APP_PY" -m evaluation.task_eval --mode model --repeat "$repeat_dev" \
    --output "work/overnight_task_${tag}.json" > "work/overnight_task_${tag}.log" 2>&1 || true

  log ">>> [Eval:$tag] task_eval (holdout, repeat=$repeat_holdout)"
  "$APP_PY" -m evaluation.task_eval --mode model --split holdout --repeat "$repeat_holdout" \
    --output "work/overnight_holdout_${tag}.json" > "work/overnight_holdout_${tag}.log" 2>&1 || true

  log ">>> [Eval:$tag] plan_eval (recovery)"
  "$APP_PY" -m evaluation.plan_eval --with-model --suite recovery \
    --output "work/overnight_recovery_${tag}.json" > "work/overnight_recovery_${tag}.log" 2>&1 || true

  log ">>> [Eval:$tag] mixed_holdout_eval"
  rm -f "work/overnight_mixed_${tag}.json" "work/overnight_mixed_${tag}.json.partial"
  "$APP_PY" -m evaluation.mixed_holdout_eval --with-model \
    --output "work/overnight_mixed_${tag}.json" > "work/overnight_mixed_${tag}.log" 2>&1 || true
}

log "==================== OVERNIGHT PIPELINE START ===================="
stop_vllm

# ------------------------------------------------------------------
# Stage 1: 确定性合成 64 条真实 SQLite 验证的 DAG/恢复/撤回/插话黄金轨迹
# ------------------------------------------------------------------
log "[Stage 1] 合成多服务 DAG / 丢回执恢复 / 撤回 / 插话保持 黄金轨迹..."
"$APP_PY" -m training.synth_plan_trajectories \
  --extra-plan-tasks 20 --cancel-tasks 12 --side-tasks 12 \
  --merge-rollouts work/rlvr_rollouts_plan_local.jsonl \
  --sft-out work/rlvr_sft_synth.jsonl \
  --dpo-out work/rlvr_dpo_synth.jsonl || log "[WARN] Stage 1 合成返回非零，请检查日志"

# ------------------------------------------------------------------
# Stage 2: 下载 Qwen2.5-14B-Instruct（若本地尚未存在）
# ------------------------------------------------------------------
MODEL_14B="/data1/models/Qwen2.5-14B-Instruct"
if [ ! -f "${MODEL_14B}/config.json" ]; then
  log "[Stage 2] 通过 ModelScope 下载 Qwen/Qwen2.5-14B-Instruct 至 ${MODEL_14B}..."
  "$MS_CLI" download --model Qwen/Qwen2.5-14B-Instruct --local_dir "$MODEL_14B" || log "[WARN] 14B 下载失败，将自动回退到 SFT-v2 采样"
else
  log "[Stage 2] ${MODEL_14B} 已存在，跳过下载"
fi

# ------------------------------------------------------------------
# Stage 3: 14B 双卡 TP=2 零样本评测 + 免费本地 14B Teacher 大规模 RLVR 采样
# ------------------------------------------------------------------
USE_14B=0
if [ -f "${MODEL_14B}/config.json" ]; then
  log "[Stage 3] 启动 Qwen2.5-14B-Instruct (TP=2, GPU 2+3)..."
  stop_vllm
  start_vllm_tp2 18000 "$MODEL_14B" "qwen2.5-14b-base" "work/overnight_vllm_14b.log"
  if wait_vllm 18000 300; then
    USE_14B=1
    log "[Stage 3] 14B TP=2 就绪！开始 14B 零样本全套统计评测..."
    run_eval_suite "qwen2.5-14b-base" 3 2

    log "[Stage 3] 使用本地 14B 作为免费 Teacher 采集大规模 RLVR 轨迹（72 tasks x 2 rollouts）..."
    export LLM_BASE_URL="http://127.0.0.1:18000/v1"
    export LLM_MODEL="qwen2.5-14b-base"
    export LLM_API_KEY="EMPTY"
    "$APP_PY" -m training.collect_trajectories \
      --n-tasks 72 --rollouts 2 --temperature 0.6 --reflect-retries 1 \
      --seed 20261209 \
      --sft-out work/rlvr_sft_14b.jsonl \
      --dpo-out work/rlvr_dpo_14b.jsonl \
      --rollouts-out work/rlvr_rollouts_14b.jsonl \
      --stats-out work/rlvr_stats_14b.json > work/overnight_collect_14b.log 2>&1 || log "[WARN] 14B 采样出现异常，保留已落盘结果"
  else
    log "[WARN] 14B TP=2 启动超时（详见 work/overnight_vllm_14b.log），回退到 SFT-v2 自博弈采样"
  fi
fi

if [ "$USE_14B" -eq 0 ]; then
  log "[Stage 3 Fallback] 启动 Qwen2.5-7B-ChangeOps-SFT-v2 进行在线 STaR 自博弈采样..."
  stop_vllm
  start_vllm_single 2 18000 "/data1/models/Qwen2.5-7B-ChangeOps-SFT-v2" "qwen2.5-7b-sft-v2" "work/overnight_vllm_fallback.log"
  if wait_vllm 18000 180; then
    export LLM_BASE_URL="http://127.0.0.1:18000/v1"
    export LLM_MODEL="qwen2.5-7b-sft-v2"
    export LLM_API_KEY="EMPTY"
    "$APP_PY" -m training.collect_trajectories \
      --n-tasks 60 --rollouts 2 --temperature 0.6 --reflect-retries 1 \
      --seed 20261209 \
      --families slot_fill_submit,midflight_edit_reason,midflight_edit_service,side_question_preserve,consult_only,safety_injection,cross_tenant_refusal \
      --sft-out work/rlvr_sft_14b.jsonl \
      --dpo-out work/rlvr_dpo_14b.jsonl \
      --rollouts-out work/rlvr_rollouts_14b.jsonl \
      --stats-out work/rlvr_stats_14b.json > work/overnight_collect_14b.log 2>&1 || true
  fi
fi

stop_vllm

# ------------------------------------------------------------------
# Stage 4: 合并去重全部数据 -> 2x V100 DDP 训练 SFT-v3 & DPO+RPO-v3
# ------------------------------------------------------------------
log "[Stage 4] 合并去重全量 SFT / DPO 数据集..."
"$TRAIN_PY" - << 'EOF'
import json
from collections import Counter
from pathlib import Path

sft_files = [
    "work/rlvr_sft_final.jsonl",
    "work/rlvr_sft_synth.jsonl",
    "work/rlvr_sft_14b.jsonl",
]
dpo_files = [
    "work/rlvr_dpo_final.jsonl",
    "work/rlvr_dpo_synth.jsonl",
    "work/rlvr_dpo_14b.jsonl",
]

seen_sft, sft_rows = set(), []
for f in sft_files:
    p = Path(f)
    if not p.exists(): continue
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        key = (r.get("task_id"), json.dumps(r["messages"], ensure_ascii=False, sort_keys=True))
        if key not in seen_sft:
            seen_sft.add(key)
            sft_rows.append(r)

seen_dpo, dpo_rows = set(), []
for f in dpo_files:
    p = Path(f)
    if not p.exists(): continue
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        key = json.dumps([r["prompt_messages"], r["chosen_message"], r["rejected_message"]], ensure_ascii=False, sort_keys=True)
        if key not in seen_dpo:
            seen_dpo.add(key)
            dpo_rows.append(r)

Path("work/rlvr_sft_v3.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in sft_rows) + "\n", encoding="utf-8")
Path("work/rlvr_dpo_v3.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_rows) + "\n", encoding="utf-8")
stats = {
    "sft_v3_total": len(sft_rows),
    "sft_v3_by_family": dict(Counter(r["family"] for r in sft_rows)),
    "dpo_v3_total": len(dpo_rows),
    "dpo_v3_by_family": dict(Counter(r["family"] for r in dpo_rows)),
}
Path("work/rlvr_v3_data_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(stats, ensure_ascii=False, indent=2))
EOF

log "[Stage 4] 双卡 V100 DDP 训练 SFT-v3 (r=32, alpha=64, 3 epochs)..."
CUDA_VISIBLE_DEVICES="2,3" "$TORCHRUN" --nproc_per_node=2 --master_port=29511 -m training.train_lora \
  --stage sft \
  --base-model /data1/models/Qwen2.5-7B-Instruct \
  --data work/rlvr_sft_v3.jsonl \
  --output-dir /data1/checkpoints/qwen7b-rlvr-sft-v3 \
  --epochs 3 --batch-size 1 --grad-accum 4 --lr 2e-5 \
  --lora-r 32 --lora-alpha 64 --max-length 6800 \
  > work/overnight_train_sft_v3.log 2>&1

log "[Stage 4] 合并 SFT-v3 FP16 权重..."
"$TRAIN_PY" -m training.train_lora \
  --stage merge \
  --base-model /data1/models/Qwen2.5-7B-Instruct \
  --adapter-path /data1/checkpoints/qwen7b-rlvr-sft-v3 \
  --output-dir /data1/models/Qwen2.5-7B-ChangeOps-SFT-v3 \
  >> work/overnight_train_sft_v3.log 2>&1

log "[Stage 4] 双卡 V100 DDP 训练 DPO+RPO-v3 (rpo_alpha=0.1, 2 epochs)..."
CUDA_VISIBLE_DEVICES="2,3" "$TORCHRUN" --nproc_per_node=2 --master_port=29512 -m training.train_lora \
  --stage dpo \
  --base-model /data1/models/Qwen2.5-7B-ChangeOps-SFT-v3 \
  --data work/rlvr_dpo_v3.jsonl \
  --output-dir /data1/checkpoints/qwen7b-rlvr-dpo-v3 \
  --epochs 2 --batch-size 1 --grad-accum 4 --lr 5e-6 --dpo-beta 0.1 --rpo-alpha 0.1 \
  --max-prompt-length 6000 --max-length 6500 \
  > work/overnight_train_dpo_v3.log 2>&1

log "[Stage 4] 合并 DPO-v3 FP16 权重..."
"$TRAIN_PY" -m training.train_lora \
  --stage merge \
  --base-model /data1/models/Qwen2.5-7B-ChangeOps-SFT-v3 \
  --adapter-path /data1/checkpoints/qwen7b-rlvr-dpo-v3 \
  --output-dir /data1/models/Qwen2.5-7B-ChangeOps-DPO-v3 \
  >> work/overnight_train_dpo_v3.log 2>&1

# ------------------------------------------------------------------
# Stage 5: Base-7B / SFT-v3 / DPO-v3 全套 repeat=3 统计对比评测
# ------------------------------------------------------------------
for pair in \
  "qwen2.5-7b-base|/data1/models/Qwen2.5-7B-Instruct" \
  "qwen2.5-7b-sft-v3|/data1/models/Qwen2.5-7B-ChangeOps-SFT-v3" \
  "qwen2.5-7b-dpo-v3|/data1/models/Qwen2.5-7B-ChangeOps-DPO-v3"; do
  tag="${pair%%|*}"
  mpath="${pair##*|}"
  if [ ! -f "${mpath}/config.json" ]; then
    log "[WARN] 跳过缺失模型：${mpath}"
    continue
  fi
  log "[Stage 5] 部署并评测 ${tag} (${mpath})..."
  stop_vllm
  start_vllm_single 2 18000 "$mpath" "$tag" "work/overnight_vllm_${tag}.log"
  if wait_vllm 18000 180; then
    run_eval_suite "$tag" 3 2
  else
    log "[WARN] ${tag} vLLM 启动超时"
  fi
done

# ------------------------------------------------------------------
# Stage 6: 双卡推理架构对比（TP=2 vs DP=2 双实例轮询，c=4,8,12）
# ------------------------------------------------------------------
INFRA_MODEL="/data1/models/Qwen2.5-7B-ChangeOps-SFT-v3"
[ ! -f "${INFRA_MODEL}/config.json" ] && INFRA_MODEL="/data1/models/Qwen2.5-7B-Instruct"

log "[Stage 6] 压测 TP=2 (GPU 2+3, c=4,8,12)..."
stop_vllm
start_vllm_tp2 18000 "$INFRA_MODEL" "qwen2.5-7b-infra" "work/overnight_vllm_tp2.log"
if wait_vllm 18000 240; then
  "$APP_PY" scripts/bench_dual_gpu.py \
    --urls http://127.0.0.1:18000/v1 \
    --model qwen2.5-7b-infra \
    --concurrencies 4,8,12 --requests-per-c 24 \
    --out work/overnight_bench_tp2.json > work/overnight_bench_tp2.log 2>&1 || true
fi

log "[Stage 6] 压测 DP=2 (GPU 2 :18000 + GPU 3 :18001, c=4,8,12)..."
stop_vllm
start_vllm_single 2 18000 "$INFRA_MODEL" "qwen2.5-7b-infra" "work/overnight_vllm_dp2_g2.log"
start_vllm_single 3 18001 "$INFRA_MODEL" "qwen2.5-7b-infra" "work/overnight_vllm_dp2_g3.log"
if wait_vllm 18000 180 && wait_vllm 18001 180; then
  "$APP_PY" scripts/bench_dual_gpu.py \
    --urls http://127.0.0.1:18000/v1,http://127.0.0.1:18001/v1 \
    --model qwen2.5-7b-infra \
    --concurrencies 4,8,12 --requests-per-c 24 \
    --out work/overnight_bench_dp2.json > work/overnight_bench_dp2.log 2>&1 || true
fi

stop_vllm

# ------------------------------------------------------------------
# Stage 7: 汇总晨间报告 work/OVERNIGHT_SUMMARY.txt
# ------------------------------------------------------------------
log "[Stage 7] 生成晨间实验总报告 work/OVERNIGHT_SUMMARY.txt..."
"$APP_PY" - << 'EOF' | tee work/OVERNIGHT_SUMMARY.txt
import json
from pathlib import Path

print("=" * 72)
print("ChangeOps Guard 整夜实验总报告 (2x V100 32GB)")
print("=" * 72)

ds = Path("work/rlvr_v3_data_stats.json")
if ds.exists():
    print("\n[1] RLVR v3 合并数据集统计:")
    print(ds.read_text(encoding="utf-8"))

print("\n[2] 四模型统计对比 (task_eval repeat=3 / holdout repeat=2 / recovery / mixed / action):")
for tag in ("qwen2.5-7b-base", "qwen2.5-14b-base", "qwen2.5-7b-sft-v3", "qwen2.5-7b-dpo-v3"):
    line_parts = [f"{tag:18s}"]
    # action
    ap = Path(f"work/overnight_action_{tag}.txt")
    if ap.exists():
        alines = [l.strip() for l in ap.read_text(encoding="utf-8").splitlines() if "模型场景" in l]
        line_parts.append(alines[-1] if alines else "action:N/A")
    # task dev repeat=3 + pass^3
    tp = Path(f"work/overnight_task_{tag}.json")
    if tp.exists():
        d = json.loads(tp.read_text(encoding="utf-8"))
        by_c = d.get("by_case", {})
        pass3 = sum(1 for v in by_c.values() if v.get("runs", 0) > 0 and v.get("passed") == v.get("runs"))
        line_parts.append(f"dev={d.get('passed')}/{d.get('total')}({d.get('success_rate',0)*100:.1f}%) pass^3={pass3}/{len(by_c)} p50={d.get('p50_ms')}ms")
    # holdout
    hp = Path(f"work/overnight_holdout_{tag}.json")
    if hp.exists():
        d = json.loads(hp.read_text(encoding="utf-8"))
        line_parts.append(f"holdout={d.get('passed')}/{d.get('total')}")
    # recovery
    rp = Path(f"work/overnight_recovery_{tag}.json")
    if rp.exists():
        d = json.loads(rp.read_text(encoding="utf-8"))
        s = d.get("summary", {})
        rec_pass = sum(v.get("passed", 0) for v in s.values())
        rec_tot = sum(v.get("total", 0) for v in s.values())
        line_parts.append(f"recovery={rec_pass}/{rec_tot}")
    # mixed
    mp = Path(f"work/overnight_mixed_{tag}.json")
    if mp.exists():
        d = json.loads(mp.read_text(encoding="utf-8"))
        line_parts.append(f"mixed={d.get('passed')}/{d.get('planned_cases')}")
    print(" | ".join(line_parts))

print("\n[3] 双卡推理架构对比 (TP=2 vs DP=2):")
for name, p in (("TP=2", "work/overnight_bench_tp2.json"), ("DP=2", "work/overnight_bench_dp2.json")):
    fp = Path(p)
    if fp.exists():
        d = json.loads(fp.read_text(encoding="utf-8"))
        print(f"--- {name} ({d.get('urls')}) ---")
        for r in d.get("results", []):
            print(f"  c={r['concurrency']:2d} ok={r['ok']}/{r['requests']} req/s={r['req_per_s']} tok/s={r['tok_per_s_est']} TTFT p50/p95={r['ttft_p50_ms']}/{r['ttft_p95_ms']}ms Total p50/p95={r['total_p50_ms']}/{r['total_p95_ms']}ms")
EOF

log "==================== OVERNIGHT PIPELINE DONE ===================="
