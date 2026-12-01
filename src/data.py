"""Load the JSONL splits into Hugging Face datasets in TRL's conversational formats."""
import json

from datasets import Dataset

from src.schema import build_messages


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sft_dataset(path: str) -> Dataset:
    """prompt/completion pairs; the loss is computed on the completion only."""
    rows = read_jsonl(path)
    return Dataset.from_list([
        {"prompt": build_messages(r["invoice"]),
         "completion": [{"role": "assistant", "content": r["gold"]}]}
        for r in rows
    ])


def rl_dataset(path: str) -> Dataset:
    """prompt plus the gold column, which TRL passes to the reward functions."""
    rows = read_jsonl(path)
    return Dataset.from_list([{"prompt": build_messages(r["invoice"]), "gold": r["gold"]} for r in rows])
