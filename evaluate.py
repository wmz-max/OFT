import argparse
import os

import torch
from datasets import load_dataset
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

from src.eval_utils import evaluate_dataset
from src.utils import save_json


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_dir", type=str, required=True)
    parser.add_argument("--eval_size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoPeftModelForCausalLM.from_pretrained(
        args.adapter_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map="auto",
    )
    model.eval()

    ds = load_dataset("imdb")["test"].shuffle(seed=args.seed).select(range(args.eval_size))
    metrics = evaluate_dataset(model, tokenizer, ds, str(model.device), max_samples=args.eval_size)

    output_file = args.output_file or os.path.join(args.adapter_dir, "metrics_eval_recomputed.json")
    save_json(metrics, output_file)
    print(metrics["accuracy"])


if __name__ == "__main__":
    main()
