import argparse
import json

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.eval_utils import predict_sentiment


EXAMPLES = [
    "This movie was surprisingly heartfelt, well acted, and consistently entertaining.",
    "I regret watching this. The script was weak, the pacing was awful, and the ending made no sense.",
    "The cinematography was good, but the story was boring and I almost fell asleep.",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter_dir", type=str, required=True)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)

    base_tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if base_tok.pad_token is None:
        base_tok.pad_token = base_tok.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map="auto",
    )
    base_model.eval()

    ft_tok = AutoTokenizer.from_pretrained(args.adapter_dir, trust_remote_code=True)
    if ft_tok.pad_token is None:
        ft_tok.pad_token = ft_tok.eos_token

    ft_model = AutoPeftModelForCausalLM.from_pretrained(
        args.adapter_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map="auto",
    )
    ft_model.eval()

    rows = []
    for text in EXAMPLES:
        base_pred, base_scores = predict_sentiment(base_model, base_tok, text, str(base_model.device))
        ft_pred, ft_scores = predict_sentiment(ft_model, ft_tok, text, str(ft_model.device))
        rows.append(
            {
                "text": text,
                "base_pred": base_pred,
                "base_scores": base_scores,
                "ft_pred": ft_pred,
                "ft_scores": ft_scores,
            }
        )

    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
