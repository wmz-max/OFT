from dataclasses import dataclass
from typing import Dict, List

import torch
from datasets import load_dataset

from .prompts import build_example


class SFTClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, hf_dataset, tokenizer, max_length: int):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        item = self.dataset[idx]
        prompt, target = build_example(
            review_text=item["text"],
            label=int(item["label"]),
            eos_token=self.tokenizer.eos_token or "",
        )

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        target_ids = self.tokenizer(target, add_special_tokens=False)["input_ids"]

        input_ids = prompt_ids + target_ids
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(prompt_ids) + target_ids

        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            attention_mask = attention_mask[: self.max_length]
            labels = labels[: self.max_length]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "text": item["text"],
            "gold_label": int(item["label"]),
        }


@dataclass
class DataCollatorForCausalSFT:
    tokenizer: any

    def __call__(self, features):
        batch_input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
        batch_attention = [torch.tensor(f["attention_mask"], dtype=torch.long) for f in features]
        batch_labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]

        input_ids = torch.nn.utils.rnn.pad_sequence(
            batch_input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            batch_attention,
            batch_first=True,
            padding_value=0,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            batch_labels,
            batch_first=True,
            padding_value=-100,
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def load_imdb_splits(train_size: int, eval_size: int, seed: int):
    ds = load_dataset("imdb")
    train_ds = ds["train"].shuffle(seed=seed).select(range(train_size))
    eval_ds = ds["test"].shuffle(seed=seed).select(range(eval_size))
    return train_ds, eval_ds
