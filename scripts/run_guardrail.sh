#!/usr/bin/env bash
# ChangeOps-Guard-1.5B 安全护栏模型一键下载 + 制数 + 微调 + 压测脚本（GPU 2，约 8~10 分钟）
set -euo pipefail

cd /data1/projects/AIops_Agent
mkdir -p work /data1/checkpoints /data1/models

MODEL_DIR="/data1/models/Qwen2.5-1.5B-Instruct"
MS_CLI="/data1/envs/changeops/bin/modelscope"
TRAIN_PY="/data1/envs/train/bin/python"

if [ ! -f "${MODEL_DIR}/config.json" ]; then
  echo "[1/3] 从 ModelScope 下载 Qwen/Qwen2.5-1.5B-Instruct 至 ${MODEL_DIR}..."
  "$MS_CLI" download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir "$MODEL_DIR"
else
  echo "[1/3] ${MODEL_DIR} 已存在，跳过下载"
fi

echo "[2/3] 生成严格模板隔离的 5 分类安全护栏 Train/Val/Test 数据集..."
"$TRAIN_PY" -m training.guardrail_dataset \
  --train-per-class 240 --val-per-class 30 --test-per-class 60 \
  --out-dir work/guardrail_data

echo "[3/3] 在 GPU 2 上微调 ChangeOps-Guard-1.5B 并执行 Holdout 对比与延迟基准..."
CUDA_VISIBLE_DEVICES=2 "$TRAIN_PY" -m training.train_guardrail \
  --base-model "$MODEL_DIR" \
  --data-dir work/guardrail_data \
  --checkpoint-dir /data1/checkpoints/changeops-guard-1.5b \
  --merged-dir /data1/models/ChangeOps-Guard-1.5B \
  --report-out work/guardrail_eval_report.json \
  --epochs 3 --batch-size 8 --grad-accum 2 --lr 2e-4
