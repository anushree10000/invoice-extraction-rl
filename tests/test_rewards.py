import json

from src.evaluate import score
from src.rewards import arithmetic_reward, field_reward, format_reward, parse

GOLD = json.dumps({"vendor": "Kaveri Grid Services", "invoice_number": "INV-2025-00123", "invoice_date": "2025-03-04",
                   "currency": "INR", "subtotal": 1000.0, "tax": 180.0, "total": 1180.0})


def test_perfect_answer_gets_full_reward():
    assert format_reward([GOLD]) == [1.0]
    assert field_reward([GOLD], gold=[GOLD]) == [1.0]
    assert arithmetic_reward([GOLD]) == [1.0]


def test_chat_style_completions_are_supported():
    c = [[{"role": "assistant", "content": GOLD}]]
    assert field_reward(c, gold=[GOLD]) == [1.0]


def test_garbage_scores_zero():
    assert format_reward(["no json here"]) == [0.0]
    assert field_reward(["no json here"], gold=[GOLD]) == [0.0]
    assert arithmetic_reward(["{bad json"]) == [0.0]


def test_partial_and_inconsistent_answers():
    pred = json.loads(GOLD) | {"total": 1200.0}
    s = json.dumps(pred)
    assert abs(field_reward([s], gold=[GOLD])[0] - 6 / 7) < 1e-9
    assert arithmetic_reward([s]) == [0.0]


def test_missing_key_gets_half_format_credit():
    pred = json.loads(GOLD)
    pred.pop("tax")
    assert format_reward([json.dumps(pred)]) == [0.5]


def test_parse_handles_code_fences_and_string_numbers():
    s = "```json\n" + json.dumps(json.loads(GOLD) | {"total": "Rs. 1,180.00"}) + "\n```"
    assert parse(s) is not None
    assert field_reward([s], gold=[GOLD]) == [1.0]


def test_score_metrics():
    m = score([GOLD, "oops"], [GOLD, GOLD])
    assert m["valid_json"] == 0.5 and m["exact_match"] == 0.5 and m["field_accuracy"] == 0.5
