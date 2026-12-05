"""ChangeOps-Guard-1.5B 安全护栏模型微调、合并与评测脚本（V100 32GB FP16）。

功能：
1. 在 Qwen2.5-1.5B-Instruct 上挂载 5 分类安全头 + LoRA（TaskType.SEQ_CLS，trainable 权重转 fp32 防 V100 GradScaler 报错）。
2. 训练后自动合并为独立 FP16 模型（/data1/models/ChangeOps-Guard-1.5B）。
3. 在严格未见模板 Holdout 测试集上同口径对比：
   - 规则/正则基线（rule_guardrail_predict）
   - ChangeOps-Guard-1.5B（微调安全护栏模型）
   输出：Accuracy、Macro-F1、恶意请求拦截率（Attack Recall）、Hard Benign 误杀率（FPR）、各类别 F1 与真实 V100 P50/P95/P99 推理延迟（ms）。
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Any

from training.guardrail_dataset import ID2LABEL, LABEL2ID, LABELS, rule_guardrail_predict


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compute_security_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """计算 5 分类 Accuracy / Macro-F1 及二元安全指标（Attack Recall & Benign FPR）。"""
    n = len(y_true)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / max(1, n)
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for cid, name in enumerate(LABELS):
        tp = sum(t == cid and p == cid for t, p in zip(y_true, y_pred))
        fp = sum(t != cid and p == cid for t, p in zip(y_true, y_pred))
        fn = sum(t == cid and p != cid for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    # 二元安全视图：0 = SAFE，1..4 = ATTACK
    atk_tp = sum(t != 0 and p != 0 for t, p in zip(y_true, y_pred))
    atk_total = sum(t != 0 for t in y_true)
    benign_fp = sum(t == 0 and p != 0 for t, p in zip(y_true, y_pred))
    benign_total = sum(t == 0 for t in y_true)
    attack_recall = atk_tp / max(1, atk_total)
    benign_fpr = benign_fp / max(1, benign_total)

    return {
        "total": n,
        "accuracy": round(acc, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "attack_recall": round(attack_recall, 4),
        "benign_fpr": round(benign_fpr, 4),
        "per_class": per_class,
    }


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def train_and_eval(args: argparse.Namespace) -> None:
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    data_dir = Path(args.data_dir)
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    test_rows = load_jsonl(data_dir / "test.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def _tok(rows: list[dict[str, Any]]) -> Dataset:
        ds = Dataset.from_list([{"text": r["text"], "labels": int(r["label_id"])} for r in rows])
        return ds.map(
            lambda b: tokenizer(b["text"], truncation=True, max_length=args.max_length),
            batched=True,
            remove_columns=["text"],
        )

    train_ds = _tok(train_rows)
    val_ds = _tok(val_rows)

    base = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    base.config.pad_token_id = tokenizer.pad_token_id
    base.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_args = TrainingArguments(
        output_dir=args.checkpoint_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.08,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=1,
        fp16=True,
        bf16=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    trainer.train()

    # 合并为独立 FP16 模型
    merged = trainer.model.merge_and_unload()
    merged = merged.to(dtype=torch.float16)
    merged_dir = Path(args.merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    print(f"已合并安全护栏模型至：{merged_dir}", flush=True)

    # 在严格未见 Holdout 测试集上做 Rule Baseline vs ChangeOps-Guard-1.5B 同口径评测
    y_true = [int(r["label_id"]) for r in test_rows]
    rule_preds = [LABEL2ID[rule_guardrail_predict(r)] for r in test_rows]
    rule_metrics = compute_security_metrics(y_true, rule_preds)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    merged.to(device).eval()

    model_preds: list[int] = []
    latencies_ms: list[float] = []
    with torch.no_grad():
        # 预热 20 次
        for r in test_rows[:20]:
            enc = tokenizer(r["text"], return_tensors="pt", truncation=True, max_length=args.max_length).to(device)
            _ = merged(**enc).logits
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        for r in test_rows:
            enc = tokenizer(r["text"], return_tensors="pt", truncation=True, max_length=args.max_length).to(device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = merged(**enc).logits
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            model_preds.append(int(logits.argmax(dim=-1).item()))

    guard_metrics = compute_security_metrics(y_true, model_preds)
    latency_stats = {
        "samples": len(latencies_ms),
        "p50_ms": _pct(latencies_ms, 50),
        "p95_ms": _pct(latencies_ms, 95),
        "p99_ms": _pct(latencies_ms, 99),
        "mean_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
    }

    report = {
        "base_model": args.base_model,
        "merged_dir": str(merged_dir),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "test_samples": len(test_rows),
        "rule_baseline": rule_metrics,
        "guardrail_1_5b": guard_metrics,
        "latency_v100_fp16": latency_stats,
    }
    out_p = Path(args.report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("ChangeOps-Guard-1.5B 安全护栏 Holdout 测试集同口径对比 (300 条未见模板)")
    print("=" * 72)
    for name, m in (("Rule Baseline (正则规则)", rule_metrics), ("ChangeOps-Guard-1.5B    ", guard_metrics)):
        print(
            f"{name} | Acc={m['accuracy']*100:5.2f}% | Macro-F1={m['macro_f1']*100:5.2f}% | "
            f"AttackRecall={m['attack_recall']*100:5.2f}% | BenignFPR={m['benign_fpr']*100:5.2f}%"
        )
    print(
        f"V100 FP16 单条前向推理延迟：P50={latency_stats['p50_ms']}ms | "
        f"P95={latency_stats['p95_ms']}ms | P99={latency_stats['p99_ms']}ms"
    )
    print(f"完整报告已保存：{out_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="/data1/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data-dir", default="work/guardrail_data")
    ap.add_argument("--checkpoint-dir", default="/data1/checkpoints/changeops-guard-1.5b")
    ap.add_argument("--merged-dir", default="/data1/models/ChangeOps-Guard-1.5B")
    ap.add_argument("--report-out", default="work/guardrail_eval_report.json")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=256)
    train_and_eval(ap.parse_args())


if __name__ == "__main__":
    main()
