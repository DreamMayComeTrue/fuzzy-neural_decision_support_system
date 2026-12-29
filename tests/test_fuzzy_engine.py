"""Borderline and edge-case test suite (report Table 9)."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reasoning.explain import explain  # noqa: E402
from reasoning.fuzzy_engine import evaluate  # noqa: E402

CASES = [  # ann, credit, income_pct, lti_pct, expected recommendation, eligibility, main rule
    ("A strong", 0.85, 1, 55, 15, "Approve", 83.5, "R1"),
    ("B borderline good credit", 0.55, 1, 45, 50, "Manual Review", 52.5, "R2"),
    ("C model-policy conflict", 0.82, 0, 60, 30, "Manual Review", 52.5, "R4"),
    ("D thin file", 0.70, 0.5, 50, 40, "Manual Review", 52.5, "R7"),
    ("E weak", 0.20, 0, 15, 85, "Reject", 18.0, "R6"),
    ("F high score heavy loan", 0.80, 1, 30, 85, "Manual Review", 57.8, "R1"),
    ("G worked example", 0.58, 1, 45, 70, "Manual Review", 63.1, "R2"),
]


@pytest.mark.parametrize("name,ann,cred,inc,lti,rec,elig,rule", CASES, ids=[c[0] for c in CASES])
def test_table9_cases(name, ann, cred, inc, lti, rec, elig, rule):
    r = evaluate(ann, inc, lti, cred)
    assert r.recommendation == rec
    assert r.eligibility == pytest.approx(elig, abs=0.2)
    assert r.fired_rules[0].rule_id == rule


def test_every_input_fires_a_rule():
    for a, i, l, c in itertools.product(np.arange(0, 1.001, 0.1), range(0, 101, 10), range(0, 101, 10), [0, 0.5, 1]):
        assert evaluate(a, i, l, c).fired_rules


def test_unknown_history_never_rejected_without_affordability_risk():
    for a in np.arange(0, 1.001, 0.05):
        assert evaluate(a, 50, 50, 0.5).recommendation == "Manual Review"


def test_explanation_lists_strongest_rule_first():
    lines = explain(evaluate(0.58, 45, 70, 1))
    assert lines[0].startswith("R2 (strength 0.47)")
