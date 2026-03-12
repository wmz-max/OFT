from typing import Tuple

LABEL_MAP = {0: "negative", 1: "positive"}

SYSTEM_PROMPT = (
    "You are a sentiment classification assistant. "
    "Read the movie review and output exactly one label: positive or negative."
)


def build_prompt(review_text: str) -> str:
    review_text = review_text.strip().replace("\n", " ")
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nReview: {review_text}\n"
        "Answer with one word only.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def build_example(review_text: str, label: int, eos_token: str) -> Tuple[str, str]:
    prompt = build_prompt(review_text)
    target = LABEL_MAP[int(label)] + eos_token
    return prompt, target
