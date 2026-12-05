#!/usr/bin/env bash
# 难负例 Listwise CE 微调 bge-reranker-base 并同口径运行两阶段微调 RAG 评测（约 3~4 分钟）
set -euo pipefail

cd /data1/projects/AIops_Agent
mkdir -p work

TRAIN_PY="/data1/envs/train/bin/python"
APP_PY="/data1/envs/app/bin/python"
FT_EMB="/data1/models/bge-small-zh-changeops"
FT_RERANK="/data1/models/bge-reranker-base-changeops"

echo "[1/3] 在 GPU 2 上用双路难负例 + Listwise CE 微调 bge-reranker-base..."
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. "$TRAIN_PY" -m training.train_reranker \
  --base-model /data1/models/bge-reranker-base \
  --retriever-model "$FT_EMB" \
  --knowledge-dir knowledge \
  --output-dir "$FT_RERANK" \
  --epochs 3 --batch-size 8 --hard-negs 4 --lr 2e-5 --max-length 384

echo "[2/3] 在隔离临时目录加载 FT Embedding + FT Reranker 跑 78 条全量 RAG 消融评测..."
TMP_DIR=$(mktemp -d /tmp/bge-rerank-ft-XXXXXX)
trap 'rm -rf "$TMP_DIR"' EXIT

export AGENT_VECTOR_DB_DIR="$TMP_DIR/vector_db"
export AGENT_EMBEDDING_MODEL="$FT_EMB"
export AGENT_RERANKER_MODEL="$FT_RERANK"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. "$APP_PY" rebuild_index.py
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. "$APP_PY" -m evaluation.evaluate_rag | tee work/rag_two_stage_ft.txt

echo "[3/3] 完成！已保存两阶段微调评测结果至 work/rag_two_stage_ft.txt"
head -n 30 work/rag_two_stage_ft.txt
