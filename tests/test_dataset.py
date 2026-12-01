import json
import random

from data.make_dataset import make_example
from src.rewards import arithmetic_score
from src.schema import FIELDS


def test_examples_are_consistent_and_complete():
    rng = random.Random(1)
    for _ in range(300):
        ex = make_example(rng)
        gold = json.loads(ex["gold"])
        assert set(gold) == set(FIELDS)
        assert arithmetic_score(ex["gold"]) == 1.0
        assert gold["invoice_number"] in ex["invoice"]
        assert gold["vendor"].lower() in ex["invoice"].lower()


def test_generation_is_reproducible():
    a = [make_example(random.Random(5)) for _ in range(3)]
    b = [make_example(random.Random(5)) for _ in range(3)]
    assert a == b
