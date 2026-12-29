"""Mamdani fuzzy inference system (report Section 4.4, Tables 5 and 6).

Income and Loan-to-Income are fuzzified on their training-set percentile rank (0-100).
Credit History uses crisp codes: Bad = 0, Unknown = 0.5, Good = 1.
"""
from dataclasses import dataclass, field

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

import config

ann = ctrl.Antecedent(np.arange(0, 1.001, 0.01), "ann")
income = ctrl.Antecedent(np.arange(0, 101, 1), "income")
lti = ctrl.Antecedent(np.arange(0, 101, 1), "lti")
credit = ctrl.Antecedent(np.arange(0, 1.001, 0.01), "credit")
elig = ctrl.Consequent(np.arange(0, 101, 1), "elig", defuzzify_method="centroid")
VARS = {"ann": ann, "income": income, "lti": lti, "credit": credit, "elig": elig}

MF = {
    "ann": {"Low": ("trap", [0, 0, 0.30, 0.45]), "Medium": ("tri", [0.35, 0.50, 0.65]), "High": ("trap", [0.55, 0.70, 1, 1])},
    "income": {"Low": ("trap", [0, 0, 20, 40]), "Moderate": ("tri", [25, 50, 75]), "High": ("trap", [60, 80, 100, 100])},
    "lti": {"Low": ("trap", [0, 0, 20, 40]), "Medium": ("tri", [25, 50, 75]), "High": ("trap", [60, 80, 100, 100])},
    "credit": {"Bad": ("tri", [0, 0, 0.25]), "Unknown": ("tri", [0.25, 0.5, 0.75]), "Good": ("tri", [0.75, 1, 1])},
    "elig": {"Low": ("trap", [0, 0, 25, 45]), "Medium": ("tri", [35, 52.5, 70]), "High": ("trap", [60, 75, 100, 100])},
}
for _v, _terms in MF.items():
    for _t, (_kind, _p) in _terms.items():
        VARS[_v][_t] = fuzz.trapmf(VARS[_v].universe, _p) if _kind == "trap" else fuzz.trimf(VARS[_v].universe, _p)

LABEL = {"ann": "ANN Score", "income": "Income", "lti": "Loan-to-Income", "credit": "Credit History", "elig": "Eligibility"}

# (id, antecedents, consequent, group)
RULES = [
    ("R1", [("credit", "Good"), ("ann", "High")], "High", "Core"),
    ("R2", [("credit", "Good"), ("ann", "Medium")], "Medium", "Core"),
    ("R3", [("credit", "Good"), ("ann", "Low")], "Medium", "Disagreement"),
    ("R4", [("credit", "Bad"), ("ann", "High")], "Medium", "Disagreement"),
    ("R5", [("credit", "Bad"), ("ann", "Medium")], "Low", "Core"),
    ("R6", [("credit", "Bad"), ("ann", "Low")], "Low", "Core"),
    ("R7", [("credit", "Unknown"), ("ann", "High")], "Medium", "Unknown history"),
    ("R8", [("credit", "Unknown"), ("ann", "Medium")], "Medium", "Unknown history"),
    ("R9", [("credit", "Unknown"), ("ann", "Low")], "Medium", "Unknown history"),
    ("R10", [("credit", "Good"), ("income", "Moderate"), ("lti", "Low")], "High", "Affordability"),
    ("R11", [("credit", "Good"), ("income", "High"), ("lti", "Low")], "High", "Affordability"),
    ("R12", [("income", "Low"), ("lti", "High")], "Low", "Affordability"),
    ("R13", [("ann", "Low"), ("lti", "High")], "Low", "Affordability"),
    ("R14", [("credit", "Good"), ("ann", "High"), ("lti", "High")], "Medium", "Affordability"),
]


def rule_text(rule) -> str:
    ants = " AND ".join(f"{LABEL[v]} is {t}" for v, t in rule[1])
    return f"IF {ants} THEN Eligibility is {rule[2]}"


def _build():
    rules = []
    for rid, ants, cons, _ in RULES:
        a = VARS[ants[0][0]][ants[0][1]]
        for v, t in ants[1:]:
            a = a & VARS[v][t]
        rules.append(ctrl.Rule(a, elig[cons], label=rid))
    return ctrl.ControlSystem(rules)


_SYSTEM = _build()


@dataclass
class FiredRule:
    rule_id: str
    strength: float
    consequent: str
    text: str


@dataclass
class FuzzyResult:
    eligibility: float
    recommendation: str
    fired_rules: list = field(default_factory=list)  # FiredRule, strongest first
    memberships: dict = field(default_factory=dict)  # variable -> {term: degree}
    inputs: dict = field(default_factory=dict)


def recommend(eligibility: float) -> str:
    if eligibility >= config.APPROVE_AT:
        return "Approve"
    if eligibility >= config.REVIEW_AT:
        return "Manual Review"
    return "Reject"


def evaluate(ann_score: float, income_pct: float, lti_pct: float, credit_code: float) -> FuzzyResult:
    vals = {"ann": float(np.clip(ann_score, 0, 1)), "income": float(np.clip(income_pct, 0, 100)),
            "lti": float(np.clip(lti_pct, 0, 100)), "credit": float(credit_code)}
    sim = ctrl.ControlSystemSimulation(_SYSTEM)
    for k, v in vals.items():
        sim.input[k] = v
    sim.compute()
    e = float(sim.output["elig"])

    memberships = {v: {t: float(fuzz.interp_membership(VARS[v].universe, VARS[v][t].mf, vals[v])) for t in MF[v]}
                   for v in vals}
    fired = []
    for rule in RULES:
        s = min(memberships[v][t] for v, t in rule[1])
        if s > 0:
            fired.append(FiredRule(rule[0], round(s, 2), rule[2], rule_text(rule)))
    fired.sort(key=lambda r: -r.strength)
    return FuzzyResult(round(e, 1), recommend(e), fired, memberships, vals)
