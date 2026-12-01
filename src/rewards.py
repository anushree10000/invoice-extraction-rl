"""Programmatic validators used both as GRPO reward functions and as eval metrics.

A program, not a model, scores every output:
  format_reward      1.0 if the reply is one JSON object with exactly the expected keys
  field_reward       fraction of fields that match the gold answer
  arithmetic_reward  1.0 if subtotal + tax == total (the model's own numbers are consistent)
"""
import json
import re

from src.schema import FIELDS, NUMERIC

_JSON_RE = re.compile(r"\{.*\}", re.S)


def completion_text(c) -> str:
    """GRPO passes plain strings or chat-style [{'role':..., 'content':...}] lists."""
    if isinstance(c, list):
        return c[-1]["content"] if c else ""
    return c


def parse(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_RE.search(text)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return obj if isinstance(obj, dict) else None


def _to_num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", v)
        return float(m.group(0).replace(",", "")) if m else None
    return None


def field_matches(pred: dict, gold: dict) -> dict:
    out = {}
    for k in FIELDS:
        p, g = pred.get(k), gold[k]
        if k in NUMERIC:
            pn = _to_num(p)
            out[k] = pn is not None and abs(pn - float(g)) < 0.01
        else:
            out[k] = isinstance(p, str) and p.strip().lower() == str(g).strip().lower()
    return out


def format_score(text: str) -> float:
    obj = parse(text)
    if obj is None:
        return 0.0
    return 1.0 if set(obj) == set(FIELDS) else 0.5


def field_score(text: str, gold_json: str) -> float:
    obj = parse(text)
    if obj is None:
        return 0.0
    m = field_matches(obj, json.loads(gold_json))
    return sum(m.values()) / len(m)


def arithmetic_score(text: str) -> float:
    obj = parse(text)
    if obj is None:
        return 0.0
    s, t, tot = (_to_num(obj.get(k)) for k in ("subtotal", "tax", "total"))
    if None in (s, t, tot):
        return 0.0
    return 1.0 if abs(s + t - tot) < 0.011 else 0.0


# ---- GRPO reward-function signatures: (completions, **dataset_columns) -> list[float]
def format_reward(completions, **kwargs):
    return [format_score(completion_text(c)) for c in completions]


def field_reward(completions, gold, **kwargs):
    return [field_score(completion_text(c), g) for c, g in zip(completions, gold)]


def arithmetic_reward(completions, **kwargs):
    return [arithmetic_score(completion_text(c)) for c in completions]
