"""Plain-English explanations of fired rules (report Section 4.5)."""
from reasoning.fuzzy_engine import FuzzyResult

REASON = {
    "R1": "good credit history and a high model score",
    "R2": "good credit history but only a medium model score",
    "R3": "good credit history but a low model score, so the model and the credit record disagree",
    "R4": "a high model score despite a bad credit history, so the model and the credit record disagree",
    "R5": "bad credit history and only a medium model score",
    "R6": "bad credit history and a low model score",
    "R7": "no credit history on record, so an officer should check it",
    "R8": "no credit history on record, so an officer should check it",
    "R9": "no credit history on record, so an officer should check it",
    "R10": "good credit history, moderate income and a small loan relative to income",
    "R11": "good credit history, high income and a small loan relative to income",
    "R12": "low income with a large loan relative to income",
    "R13": "a low model score with a large loan relative to income",
    "R14": "the loan is large relative to income",
}


def explain(result: FuzzyResult, top: int = 3) -> list[str]:
    """One sentence per rule, strongest first; duplicate reasons are shown once."""
    lines, seen = [], set()
    for r in result.fired_rules:
        reason = REASON[r.rule_id]
        if reason in seen:
            continue
        seen.add(reason)
        lines.append(f"{r.rule_id} (strength {r.strength:.2f}): {reason[0].upper() + reason[1:]}.")
        if len(lines) == top:
            break
    return lines


def headline(result: FuzzyResult) -> str:
    return f"{result.recommendation} (Eligibility {result.eligibility:.0f}/100)"
