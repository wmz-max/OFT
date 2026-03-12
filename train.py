import argparse
import json
import os
import shutil
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
from peft import OFTConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from src.data import DataCollatorForCausalSFT, SFTClassificationDataset, load_imdb_splits
from src.eval_utils import evaluate_dataset
from src.utils import ensure_dir, save_json, set_seed


class LossHistoryCallback(TrainerCallback):
    def __init__(self):
        self.history: List[Dict] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        if "loss" in logs:
            self.history.append({"step": int(state.global_step), "loss": float(logs["loss"])})


def parse_args():
    parser = argparse.ArgumentParser()
    # 修改为你的本地路径
    parser.add_argument("--model_name", type=str, default="/home/tao/cuda/oft_qwen_project/qwen2.5")  # 修改为本地路径
    parser.add_argument("--output_dir", type=str, default="outputs/qwen2.5-1.5b-oft-imdb")
    parser.add_argument("--train_size", type=int, default=8000)
    parser.add_argument("--eval_size", type=int, default=1000)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--num_train_epochs", type=float, default=2.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--eval_before_after", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--oft_block_size", type=int, default=0)
    parser.add_argument("--module_dropout", type=float, default=0.0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def plot_loss_curve(history: List[Dict], path: str):
    if not history:
        return
    ensure_dir(os.path.dirname(path))
    plt.figure(figsize=(7, 4.5))
    plt.plot([x["step"] for x in history], [x["loss"] for x in history])
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("Training loss curve")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.output_dir)

    # 如果输出目录已经存在，删除它
    if os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)

    # 从本地路径加载 tokenizer 和 model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map="auto",
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # 选择 r 或者 oft_block_size，不能同时选择
    peft_config_kwargs = dict(
        task_type=TaskType.CAUSAL_LM,
        target_modules=args.target_modules,
        module_dropout=args.module_dropout,
    )

    # 只允许选择一个：r 或者 oft_block_size，不能同时使用
    if args.oft_block_size > 0:
        # 使用 oft_block_size
        peft_config_kwargs["oft_block_size"] = args.oft_block_size
    elif args.r > 0:
        # 使用 r
        peft_config_kwargs["r"] = args.r
    else:
        # 如果都没有传值，给出一个合理的默认值
        peft_config_kwargs["r"] = 8  # 默认 r 为 8

    # 创建 PEFT 配置
    peft_config = OFTConfig(**peft_config_kwargs)
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 加载 IMDb 数据集
    train_raw, eval_raw = load_imdb_splits(args.train_size, args.eval_size, args.seed)
    train_ds = SFTClassificationDataset(train_raw, tokenizer, args.max_length)
    collator = DataCollatorForCausalSFT(tokenizer=tokenizer)

    callback = LossHistoryCallback()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to="none",
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    # 训练前评估
    if args.eval_before_after:
        before_metrics = evaluate_dataset(model, tokenizer, eval_raw, str(model.device), max_samples=min(200, args.eval_size))
        save_json(before_metrics, os.path.join(args.output_dir, "metrics_before.json"))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
        callbacks=[callback],
    )

    # 开始训练
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    save_json({"loss_history": callback.history}, os.path.join(args.output_dir, "loss_history.json"))
    plot_loss_curve(callback.history, os.path.join(args.output_dir, "loss_curve.png"))

    after_metrics = evaluate_dataset(model, tokenizer, eval_raw, str(model.device), max_samples=args.eval_size)
    save_json(after_metrics, os.path.join(args.output_dir, "metrics_after.json"))

    summary = {
        "model_name": args.model_name,
        "train_size": args.train_size,
        "eval_size": args.eval_size,
        "max_length": args.max_length,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "target_modules": args.target_modules,
        "oft_rank": args.r if args.oft_block_size == 0 else None,
        "oft_block_size": args.oft_block_size if args.oft_block_size > 0 else None,
        "final_accuracy": after_metrics["accuracy"],
    }
    save_json(summary, os.path.join(args.output_dir, "run_summary.json"))

    with open(os.path.join(args.output_dir, "run_summary.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(summary, indent=2, ensure_ascii=False))

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()