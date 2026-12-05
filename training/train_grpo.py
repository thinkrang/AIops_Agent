"""2× V100 32GB (Volta SM 7.0) 多轮 Tool-Calling 在线 GRPO (Group Relative Policy Optimization) 训练脚本。

核心设计（DeepSeek-R1 / DeepSeekMath 风格 RLVR）：
1. 输入为当前策略在真实 SQLite 环境中按组采样的 rollouts JSONL（每个 task_id 含 G 条轨迹及其确定性奖励 reward）。
2. 按 task_id 分组计算组内相对优势 A_i = (r_i - mean) / (std + eps)，自动跳过零方差组（动态过滤）。
3. 仅对 assistant 轮次（工具调用与自然语言回复，排除 system / user / tool 返回）切片计算逐 token log-prob，
   彻底规避 4.5k~6.5k 长序列全词表 log_softmax 的 5+ GiB OOM 峰值。
4. 采用 Clipped Surrogate + Schulman k3 无偏非负 KL 惩罚：
   L = -mean_t [ min(rho_t * A_i, clip(rho_t, 1-eps, 1+eps) * A_i) - beta_kl * (exp(d_t) - d_t - 1) ]
   其中 d_t = log_pi_ref_t - log_pi_theta_t。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import json
import math
import os
from pathlib import Path
import random
from typing import Any

from training.train_lora import _make_lora_config, build_assistant_masked_sample, load_jsonl


def compute_group_advantages(
    rollouts: list[dict[str, Any]],
    *,
    min_std: float = 1e-6,
) -> list[dict[str, Any]]:
    """按 task_id 计算组内相对优势并过滤无方差组，返回带 advantage 字段的有效轨迹。"""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rollouts:
        if r.get("messages"):
            groups[str(r["task_id"])].append(r)

    selected: list[dict[str, Any]] = []
    for tid, items in groups.items():
        if len(items) < 2:
            continue
        rewards = [float(x.get("reward", 0.0)) for x in items]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        if std_r < min_std:
            continue
        for x, r in zip(items, rewards):
            row = dict(x)
            row["advantage"] = (r - mean_r) / (std_r + 1e-8)
            row["group_mean_reward"] = mean_r
            row["group_std_reward"] = std_r
            selected.append(row)
    return selected


def assistant_token_logps(model, input_ids, labels):
    """仅对 labels != -100 的 assistant token 切片计算逐 token log-prob，返回 1D 张量 (K,)。"""
    import torch.nn.functional as F

    outputs = model(input_ids=input_ids, use_cache=False)
    shift_logits = outputs.logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    valid_logits = shift_logits[valid_mask]
    valid_labels = shift_labels[valid_mask]
    del outputs, shift_logits
    return -F.cross_entropy(valid_logits.float(), valid_labels, reduction="none")


def grpo_token_loss(
    pi_logps,
    old_logps,
    ref_logps,
    advantage: float,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
):
    """计算单条轨迹的 GRPO Clipped Surrogate + Schulman k3 KL 损失及监控指标。"""
    import torch

    log_ratio = torch.clamp(pi_logps - old_logps, -10.0, 10.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    adv = float(advantage)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_obj = torch.minimum(surr1, surr2)

    # Schulman k3 无偏非负 KL 估计：exp(ref - pi) - (ref - pi) - 1 >= 0
    kl_delta = torch.clamp(ref_logps - pi_logps, -10.0, 10.0)
    kl_per_tok = torch.exp(kl_delta) - kl_delta - 1.0

    loss = -(pg_obj - kl_beta * kl_per_tok).mean()
    with torch.no_grad():
        clip_frac = float(((ratio > 1.0 + clip_eps) | (ratio < 1.0 - clip_eps)).float().mean().item())
        mean_kl = float(kl_per_tok.mean().item())
    return loss, mean_kl, clip_frac


def run_grpo(args: argparse.Namespace) -> None:
    from peft import get_peft_model
    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.policy_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rollouts = load_jsonl(args.rollouts)
    grouped = compute_group_advantages(raw_rollouts)
    if not grouped:
        raise RuntimeError(f"没有存在奖励方差的有效 GRPO 任务组：{args.rollouts}")

    samples: list[dict[str, Any]] = []
    for row in grouped:
        enc = build_assistant_masked_sample(
            tokenizer,
            row["messages"],
            row.get("tools") or [],
            max_length=args.max_length,
        )
        if any(x != -100 for x in enc["labels"][1:]):
            samples.append({
                "task_id": row["task_id"],
                "family": row.get("family", ""),
                "reward": float(row.get("reward", 0.0)),
                "advantage": float(row["advantage"]),
                "input_ids": enc["input_ids"],
                "labels": enc["labels"],
            })
    if not samples:
        raise RuntimeError("编码后没有有效的 GRPO 训练样本")

    if rank == 0:
        avg_r = sum(s["reward"] for s in samples) / len(samples)
        pos_n = sum(1 for s in samples if s["advantage"] > 0)
        print(
            json.dumps({
                "event": "grpo_dataset_ready",
                "raw_rollouts": len(raw_rollouts),
                "active_samples": len(samples),
                "positive_adv": pos_n,
                "negative_adv": len(samples) - pos_n,
                "mean_reward": round(avg_r, 4),
            }),
            flush=True,
        )

    # 1. 加载当前策略基座并预计算 old_logps（若 ref_model == policy_model，则 ref_logps 与 old_logps 同步复用）
    model = AutoModelForCausalLM.from_pretrained(
        args.policy_model,
        torch_dtype=torch.float16,
        device_map={"": local_rank} if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    model.eval()
    with torch.no_grad():
        for s in samples:
            ids = torch.tensor([s["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([s["labels"]], dtype=torch.long, device=device)
            lp = assistant_token_logps(model, ids, lbl).cpu()
            s["old_logps"] = lp
            s["ref_logps"] = lp

    # 若指定了独立的固定参考模型（如 SFT-v3），单独预计算 ref_logps 后立即释放显存
    if args.ref_model and Path(args.ref_model).resolve() != Path(args.policy_model).resolve():
        ref_m = AutoModelForCausalLM.from_pretrained(
            args.ref_model,
            torch_dtype=torch.float16,
            device_map={"": local_rank} if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        ref_m.eval()
        with torch.no_grad():
            for s in samples:
                ids = torch.tensor([s["input_ids"]], dtype=torch.long, device=device)
                lbl = torch.tensor([s["labels"]], dtype=torch.long, device=device)
                s["ref_logps"] = assistant_token_logps(ref_m, ids, lbl).cpu()
        del ref_m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model = get_peft_model(model, _make_lora_config(args))
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    if rank == 0:
        model.print_trainable_parameters()

    if world_size > 1:
        pad_n = (-len(samples)) % world_size
        sharded = (samples + samples[:pad_n])[rank::world_size]
        train_model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
    else:
        sharded = samples
        train_model = model

    trainable = [p for p in train_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    epochs_int = max(1, int(math.ceil(args.mu_epochs)))
    total_micro = len(sharded) * epochs_int
    total_steps = max(1, math.ceil(total_micro / max(1, args.grad_accum)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.05 * total_steps)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    train_model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    acc_loss = acc_kl = acc_clip = 0.0
    acc_n = 0

    for epoch in range(epochs_int):
        rng = random.Random(1024 + epoch)
        order = list(sharded)
        rng.shuffle(order)
        for micro_idx, s in enumerate(order, start=1):
            is_sync = (micro_idx % args.grad_accum == 0) or (micro_idx == len(order))
            sync_ctx = (
                train_model.no_sync()
                if (world_size > 1 and not is_sync)
                else contextlib.nullcontext()
            )
            ids = torch.tensor([s["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([s["labels"]], dtype=torch.long, device=device)
            old_lp = s["old_logps"].to(device)
            ref_lp = s["ref_logps"].to(device)

            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                    pi_lp = assistant_token_logps(train_model, ids, lbl)
                loss, kl_val, clip_val = grpo_token_loss(
                    pi_lp,
                    old_lp,
                    ref_lp,
                    s["advantage"],
                    clip_eps=args.clip_eps,
                    kl_beta=args.kl_beta,
                )
                scaler.scale(loss / args.grad_accum).backward()

            acc_loss += float(loss.detach().item())
            acc_kl += kl_val
            acc_clip += clip_val
            acc_n += 1

            if is_sync:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_step += 1
                if rank == 0:
                    print(
                        json.dumps({
                            "step": f"{opt_step}/{total_steps}",
                            "epoch": round(epoch + micro_idx / len(order), 2),
                            "loss": round(acc_loss / acc_n, 4),
                            "kl": round(acc_kl / acc_n, 5),
                            "clip_frac": round(acc_clip / acc_n, 4),
                            "lr": scheduler.get_last_lr()[0],
                        }),
                        flush=True,
                    )
                acc_loss = acc_kl = acc_clip = 0.0
                acc_n = 0

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        print(f"已保存 GRPO LoRA 权重至：{out}", flush=True)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy-model", required=True, help="当前轮次 rollout 所用的合并策略模型路径")
    ap.add_argument("--ref-model", default="", help="可选固定 KL 参考模型路径（留空则以 policy-model 为参考）")
    ap.add_argument("--rollouts", required=True, help="collect_trajectories 导出的组采样 rollouts.jsonl")
    ap.add_argument("--output-dir", required=True, help="GRPO LoRA 输出目录")
    ap.add_argument("--mu-epochs", type=int, default=2, help="每轮 on-policy batch 的 GRPO 内循环轮数")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--max-length", type=int, default=6500)
    run_grpo(ap.parse_args())


if __name__ == "__main__":
    main()
