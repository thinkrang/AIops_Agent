#!/usr/bin/env bash
# 难负例对比学习微调 bge-small-zh-v1.5 并同口径运行 evaluation.evaluate_rag 对比（约 2~3 分钟）
set -euo pipefail

cd /data1/projects/AIops_Agent
mkdir -p work

TRAIN_PY="/data1/envs/train/bin/python"
APP_PY="/data1/envs/app/bin/python"
FT_MODEL="/data1/models/bge-small-zh-changeops"

echo "[1/3] 在 GPU 2 上用难负例 InfoNCE 微调 bge-small-zh-v1.5..."
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. "$TRAIN_PY" -m training.train_embedding \
  --base-model /data1/models/bge-small-zh-v1.5 \
  --knowledge-dir knowledge \
  --output-dir "$FT_MODEL" \
  --epochs 4 --batch-size 32 --hard-negs 3 --lr 3e-5

echo "[2/3] 在隔离临时目录用微调模型重建 Chroma 索引并跑 78 条全量 RAG 消融评测..."
TMP_DIR=$(mktemp -d /tmp/bge-ft-eval-XXXXXX)
trap 'rm -rf "$TMP_DIR"' EXIT

export AGENT_VECTOR_DB_DIR="$TMP_DIR/vector_db"
export AGENT_EMBEDDING_MODEL="$FT_MODEL"
export AGENT_RERANKER_MODEL=/data1/models/bge-reranker-base
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. "$APP_PY" rebuild_index.py
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. "$APP_PY" -m evaluation.evaluate_rag | tee work/rag_bge_ft.txt

echo "[3/3] 完成！已保存微调评测结果至 work/rag_bge_ft.txt（原基线数据在 work/rag_rerank.txt）"
