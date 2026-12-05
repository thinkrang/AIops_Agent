"""2× V100 32GB (Volta SM 7.0) LoRA SFT / DPO / 权重合并脚本。

硬件安全约束
------------
- V100 不支持 bf16 与 FlashAttention-2：严格使用 fp16=True、bf16=False 与 PyTorch SDPA。
- 32GB 显存预算：FP16 基座约 14.2GB + LoRA 参数与优化器 < 1GB + gradient checkpointing
  激活约 5~8GB，单卡或双卡 DDP（accelerate/torchrun）均控制在 22~25GB/卡 以内。
- 仅在 assistant 回复与工具调用片段计算 SFT 损失（system / user / tool 返回置 -100）。

用法示例
--------
1. LoRA SFT：
   CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 -m training.train_lora \
     --stage sft \
     --base-model /data1/models/Qwen2.5-7B-Instruct \
     --data work/rlvr_sft.jsonl \
     --output-dir /data1/checkpoints/qwen7b-rlvr-sft

2. 基于 SFT 权重继续跑 Rejection Sampling LoRA DPO：
   CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 -m training.train_lora \
     --stage dpo \
     --base-model /data1/models/Qwen2.5-7B-Instruct \
     --adapter-path /data1/checkpoints/qwen7b-rlvr-sft \
     --data work/rlvr_dpo.jsonl \
     --output-dir /data1/checkpoints/qwen7b-rlvr-dpo

3. 合并 LoRA 到 FP16 模型供 vLLM 评测（单卡/CPU 几十秒完成）：
   python -m training.train_lora \
     --stage merge \
     --base-model /data1/models/Qwen2.5-7B-Instruct \
     --adapter-path /data1/checkpoints/qwen7b-rlvr-dpo \
     --output-dir /data1/models/Qwen2.5-7B-ChangeOps-DPO
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将 OpenAI 线格式里的字符串化 tool_calls.function.arguments 还原为 dict。

    Qwen2.5 chat_template 会对 tool_call.arguments 执行 `| tojson`；若传入 JSON 字符串会被
    二次转义成 `"{\\"service_id\\": ...}"`，导致 vLLM hermes 解析器拒收工具调用。
    """
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        item = dict(msg)
        tcs = msg.get("tool_calls")
        if tcs:
            new_tcs = []
            for tc in tcs:
                tc_copy = dict(tc)
                fn = tc.get("function")
                if isinstance(fn, dict):
                    fn_copy = dict(fn)
                    raw_args = fn_copy.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args)
                            if isinstance(parsed, dict):
                                fn_copy["arguments"] = parsed
                        except ValueError:
                            pass
                    tc_copy["function"] = fn_copy
                new_tcs.append(tc_copy)
            item["tool_calls"] = new_tcs
        normalized.append(item)
    return normalized


def build_assistant_masked_sample(
    tokenizer,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    max_length: int,
) -> dict[str, list[int]]:
    """使用 Qwen2.5 原生 chat_template 编码并精确只对 assistant 轮次计损失。"""
    clean_messages = normalize_messages_for_template(messages)
    full_ids: list[int] = tokenizer.apply_chat_template(
        clean_messages,
        tools=tools or None,
        tokenize=True,
        add_generation_prompt=False,
    )
    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]

    im_start_ids = tokenizer.encode("<|im_start|>", add_special_tokens=False)
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    asst_hdr = im_start_ids + tokenizer.encode("assistant\n", add_special_tokens=False)
    im_end_id = im_end_ids[0] if im_end_ids else tokenizer.eos_token_id

    labels = [-100] * len(full_ids)
    i = 0
    hdr_len = len(asst_hdr)
    while i <= len(full_ids) - hdr_len:
        if full_ids[i : i + hdr_len] == asst_hdr:
            j = i + hdr_len
            while j < len(full_ids) and full_ids[j] != im_end_id:
                labels[j] = full_ids[j]
                j += 1
            if j < len(full_ids) and full_ids[j] == im_end_id:
                labels[j] = full_ids[j]  # 监督学习在 <|im_end|> 正确停止
                j += 1
            i = j
        else:
            i += 1

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def format_dpo_record(
    tokenizer,
    row: dict[str, Any],
) -> dict[str, str]:
    """用统一 chat_template 切分出包含 tools 声明的 prompt 与 chosen/rejected 补全。"""
    tools = row.get("tools") or None
    prompt_msgs = normalize_messages_for_template(row["prompt_messages"])
    chosen_msg = normalize_messages_for_template([row["chosen_message"]])[0]
    rejected_msg = normalize_messages_for_template([row["rejected_message"]])[0]
    prompt_str = tokenizer.apply_chat_template(
        prompt_msgs,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
    )
    chosen_full = tokenizer.apply_chat_template(
        prompt_msgs + [chosen_msg],
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    rejected_full = tokenizer.apply_chat_template(
        prompt_msgs + [rejected_msg],
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {
        "prompt": prompt_str,
        "chosen": chosen_full[len(prompt_str) :],
        "rejected": rejected_full[len(prompt_str) :],
    }


def build_dpo_token_sample(
    tokenizer,
    row: dict[str, Any],
    *,
    max_prompt_length: int,
    max_length: int,
) -> dict[str, Any] | None:
    """编码 DPO 样本并记录 completion 起始偏移，仅对补全段算 logp 以避免全序列 softmax OOM。"""
    rec = format_dpo_record(tokenizer, row)
    prompt_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
    chosen_full = tokenizer.encode(rec["prompt"] + rec["chosen"], add_special_tokens=False)
    rejected_full = tokenizer.encode(rec["prompt"] + rec["rejected"], add_special_tokens=False)

    def _align(full_ids: list[int]) -> tuple[list[int], int] | None:
        start = 0
        limit = min(len(prompt_ids), len(full_ids))
        while start < limit and prompt_ids[start] == full_ids[start]:
            start += 1
        if start == 0 or start >= len(full_ids):
            return None
        if len(full_ids) > max_length:
            # 优先保留完整 completion 与后端对话，从最前面截断多余系统声明前仅当确实超长
            trim = len(full_ids) - max_length
            if trim >= start - 1:
                return None
            full_ids = full_ids[trim:]
            start -= trim
        if start > max_prompt_length and len(full_ids) <= max_length:
            pass
        return full_ids, start

    c_res = _align(chosen_full)
    r_res = _align(rejected_full)
    if c_res is None or r_res is None:
        return None
    return {
        "chosen_ids": c_res[0],
        "chosen_start": c_res[1],
        "rejected_ids": r_res[0],
        "rejected_start": r_res[1],
    }


def sequence_completion_logp(
    model,
    input_ids,
    start_idx: int,
):
    """仅对 completion token [start_idx:] 计算总 log-prob，规避全长度 log_softmax 显存峰值。"""
    import torch.nn.functional as F

    outputs = model(input_ids=input_ids, use_cache=False)
    seq_len = input_ids.size(1)
    comp_logits = outputs.logits[:, start_idx - 1 : seq_len - 1, :]
    comp_labels = input_ids[:, start_idx:seq_len]
    del outputs
    return -F.cross_entropy(
        comp_logits.reshape(-1, comp_logits.size(-1)).float(),
        comp_labels.reshape(-1),
        reduction="sum",
    )


def _causal_padding_collator(pad_token_id: int):
    import torch

    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_token_id] * pad)
            attention_mask.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def _make_lora_config(args: argparse.Namespace):
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )


def run_sft(args: argparse.Namespace) -> None:
    import os
    from datasets import Dataset
    from peft import PeftModel, get_peft_model
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw = load_jsonl(args.data)
    if not raw:
        raise RuntimeError(f"SFT 数据为空：{args.data}")

    samples = [
        build_assistant_masked_sample(
            tokenizer, row["messages"], row.get("tools") or [], max_length=args.max_length
        )
        for row in raw
    ]
    # 过滤全被截断没有 assistant 标签的异常样本
    samples = [s for s in samples if any(x != -100 for x in s["labels"])]
    dataset = Dataset.from_list(samples)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_map = {"": local_rank} if "LOCAL_RANK" in os.environ else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()

    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=True)
    else:
        model = get_peft_model(model, _make_lora_config(args))
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=_causal_padding_collator(tokenizer.pad_token_id),
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


def run_dpo(args: argparse.Namespace) -> None:
    import math
    import os
    from peft import PeftModel, get_peft_model
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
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

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw = load_jsonl(args.data)
    if not raw:
        raise RuntimeError(f"DPO 偏好对数据为空：{args.data}")

    samples = [
        s
        for r in raw
        if (s := build_dpo_token_sample(
            tokenizer,
            r,
            max_prompt_length=args.max_prompt_length,
            max_length=args.max_length,
        )) is not None
    ]
    if not samples:
        raise RuntimeError("编码后没有有效的 DPO 样本，请检查 --max-length")

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map={"": local_rank} if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if args.adapter_path:
        sft_peft = PeftModel.from_pretrained(model, args.adapter_path)
        model = sft_peft.merge_and_unload()
    model = get_peft_model(model, _make_lora_config(args))
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    if rank == 0:
        model.print_trainable_parameters()

    # 预计算全量 reference log-probs，训练期免除 ref 前向并将峰值显存压到 22GB 内
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        for s in samples:
            c_ids = torch.tensor([s["chosen_ids"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([s["rejected_ids"]], dtype=torch.long, device=device)
            s["ref_chosen_logp"] = float(sequence_completion_logp(model, c_ids, s["chosen_start"]).item())
            s["ref_rejected_logp"] = float(sequence_completion_logp(model, r_ids, s["rejected_start"]).item())
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if world_size > 1:
        # 对齐分片条数避免 DDP 各 rank 步数不一致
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
    epochs_int = max(1, int(math.ceil(args.epochs)))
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
    acc_loss = acc_margin = acc_acc = 0.0
    acc_count = 0

    for epoch in range(epochs_int):
        rng = __import__("random").Random(42 + epoch)
        order = list(sharded)
        rng.shuffle(order)
        for micro_idx, s in enumerate(order, start=1):
            is_sync = (micro_idx % args.grad_accum == 0) or (micro_idx == len(order))
            c_ids = torch.tensor([s["chosen_ids"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([s["rejected_ids"]], dtype=torch.long, device=device)

            # 先无梯度求标量权重 w = beta * sigmoid(-u)，再分别反向 chosen/rejected；
            # 数学梯度与联合 -logsigmoid(u) 完全等价，且避免 DDP 二次前向冲突与双倍显存峰值
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                    pi_c_val = float(sequence_completion_logp(train_model, c_ids, s["chosen_start"]).item())
                    pi_r_val = float(sequence_completion_logp(train_model, r_ids, s["rejected_start"]).item())
            margin = args.dpo_beta * ((pi_c_val - s["ref_chosen_logp"]) - (pi_r_val - s["ref_rejected_logp"]))
            w = args.dpo_beta / (1.0 + math.exp(max(-50.0, min(50.0, margin))))
            chosen_len = max(1, len(s["chosen_ids"]) - s["chosen_start"])
            nll_coeff = args.rpo_alpha / chosen_len
            dpo_loss_val = math.log1p(math.exp(-margin)) if margin >= 0 else (-margin + math.log1p(math.exp(margin)))
            loss_val = dpo_loss_val - nll_coeff * pi_c_val

            no_sync_ctx = train_model.no_sync() if world_size > 1 else __import__("contextlib").nullcontext()
            with no_sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                    pi_c = sequence_completion_logp(train_model, c_ids, s["chosen_start"])
                scaler.scale((-(w + nll_coeff) / args.grad_accum) * pi_c).backward()
                del pi_c

            sync_ctx = (
                train_model.no_sync()
                if (world_size > 1 and not is_sync)
                else __import__("contextlib").nullcontext()
            )
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                    pi_r = sequence_completion_logp(train_model, r_ids, s["rejected_start"])
                scaler.scale((w / args.grad_accum) * pi_r).backward()
                del pi_r

            acc_loss += loss_val
            acc_margin += margin
            acc_acc += float(margin > 0.0)
            acc_count += 1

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
                        json.dumps(
                            {
                                "step": f"{opt_step}/{total_steps}",
                                "epoch": round(epoch + micro_idx / len(order), 2),
                                "loss": round(acc_loss / acc_count, 4),
                                "reward_margin": round(acc_margin / acc_count, 4),
                                "reward_acc": round(acc_acc / acc_count, 4),
                                "lr": scheduler.get_last_lr()[0],
                            }
                        ),
                        flush=True,
                    )
                acc_loss = acc_margin = acc_acc = 0.0
                acc_count = 0

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        print(f"已保存 DPO LoRA 权重至：{out}", flush=True)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


def run_merge(args: argparse.Namespace) -> None:
    from peft import PeftModel
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not args.adapter_path:
        raise RuntimeError("merge 阶段必须传入 --adapter-path")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base, args.adapter_path)
    merged = peft_model.merge_and_unload()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    print(f"已合并 FP16 权重至：{out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["sft", "dpo", "merge"], required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter-path", default="")
    ap.add_argument("--data", default="")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--dpo-beta", type=float, default=0.1)
    ap.add_argument("--rpo-alpha", type=float, default=0.1, help="DPO 正例 NLL 锚定权重，防止小样本策略坍塌")
    ap.add_argument("--max-prompt-length", type=int, default=2200)
    ap.add_argument("--max-length", type=int, default=3072)
    args = ap.parse_args()

    if args.stage == "sft":
        run_sft(args)
    elif args.stage == "dpo":
        run_dpo(args)
    else:
        run_merge(args)


if __name__ == "__main__":
    main()
