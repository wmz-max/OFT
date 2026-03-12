from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from .prompts import LABEL_MAP, build_prompt


@torch.no_grad()
def score_candidate_sequence(model, tokenizer, prompt: str, candidate: str, device: str) -> float:
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    candidate_ids = tokenizer(candidate, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

    full_ids = torch.cat([prompt_ids, candidate_ids], dim=1)
    outputs = model(full_ids)
    logits = outputs.logits[:, :-1, :]
    target = full_ids[:, 1:]

    prompt_len = prompt_ids.shape[1]
    candidate_target = target[:, prompt_len - 1 :]
    candidate_logits = logits[:, prompt_len - 1 :]

    log_probs = F.log_softmax(candidate_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, candidate_target.unsqueeze(-1)).squeeze(-1)
    return float(token_log_probs.sum().item())


@torch.no_grad()
def predict_sentiment(model, tokenizer, review_text: str, device: str) -> Tuple[str, Dict[str, float]]:
    prompt = build_prompt(review_text)
    candidates = ["negative", "positive"]
    scores = {
        cand: score_candidate_sequence(model, tokenizer, prompt, cand, device)
        for cand in candidates
    }
    pred = max(scores.items(), key=lambda x: x[1])[0]
    return pred, scores


@torch.no_grad()
def evaluate_dataset(model, tokenizer, dataset, device: str, max_samples: int = None):
    total = 0
    correct = 0
    rows: List[Dict] = []

    n = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    for i in range(n):
        item = dataset[i]
        pred_text, scores = predict_sentiment(model, tokenizer, item["text"], device)
        gold_text = LABEL_MAP[int(item["label"])]
        is_correct = int(pred_text == gold_text)
        total += 1
        correct += is_correct
        rows.append(
            {
                "idx": i,
                "gold": gold_text,
                "pred": pred_text,
                "correct": bool(is_correct),
                "score_negative": scores["negative"],
                "score_positive": scores["positive"],
                "text": item["text"][:600].replace("\n", " "),
            }
        )

    return {
        "accuracy": correct / total if total else 0.0,
        "num_samples": total,
        "predictions": rows,
    }
