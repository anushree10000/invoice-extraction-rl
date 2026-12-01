"""Evaluate a model on the held-out test set with the same validators used as rewards.

python -m src.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --name base
python -m src.evaluate --model runs/sft/merged --name sft
python -m src.evaluate --model runs/grpo/merged --name grpo
python -m src.evaluate --report     # prints the before/after table from results/
"""
import argparse
import json
from pathlib import Path

from src.data import read_jsonl
from src.rewards import arithmetic_score, field_matches, format_score, parse
from src.schema import FIELDS, build_messages


def score(preds: list[str], golds: list[str]) -> dict:
    n = len(preds)
    per_field = {k: 0 for k in FIELDS}
    exact = valid = consistent = 0
    for p, g in zip(preds, golds):
        valid += format_score(p) == 1.0
        consistent += arithmetic_score(p) == 1.0
        obj = parse(p)
        if obj is None:
            continue
        m = field_matches(obj, json.loads(g))
        for k, ok in m.items():
            per_field[k] += ok
        exact += all(m.values())
    return {
        "n": n,
        "valid_json": round(valid / n, 4),
        "exact_match": round(exact / n, 4),
        "field_accuracy": round(sum(per_field.values()) / (n * len(FIELDS)), 4),
        "arithmetic_consistency": round(consistent / n, 4),
        "per_field": {k: round(v / n, 4) for k, v in per_field.items()},
    }


def generate(model_path: str, rows: list[dict], batch: int = 16) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(dev).eval()
    outs = []
    for i in range(0, len(rows), batch):
        prompts = [tok.apply_chat_template(build_messages(r["invoice"]), tokenize=False, add_generation_prompt=True)
                   for r in rows[i:i + batch]]
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"{min(i + batch, len(rows))}/{len(rows)}", end="\r")
    return outs


def report(results_dir: str = "results") -> str:
    rows = []
    for name in ["base", "sft", "grpo"]:
        f = Path(results_dir) / f"{name}.json"
        if f.exists():
            m = json.loads(f.read_text())["metrics"]
            rows.append(f"| {name} | {m['valid_json']:.1%} | {m['field_accuracy']:.1%} | "
                        f"{m['exact_match']:.1%} | {m['arithmetic_consistency']:.1%} |")
    head = "| model | valid JSON | field accuracy | exact match | arithmetic consistent |\n|---|---|---|---|---|"
    return "\n".join([head] + rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--name")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        print(report(a.out))
        return
    rows = read_jsonl(a.test)
    if a.limit:
        rows = rows[:a.limit]
    preds = generate(a.model, rows)
    metrics = score(preds, [r["gold"] for r in rows])
    Path(a.out).mkdir(exist_ok=True)
    samples = [{"invoice": r["invoice"], "gold": r["gold"], "pred": p} for r, p in zip(rows[:20], preds[:20])]
    Path(a.out, f"{a.name}.json").write_text(json.dumps({"model": a.model, "metrics": metrics, "samples": samples}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
