"""Perception-layer interface used by the app (report Section 4.5)."""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

import config
from models.preprocess import CREDIT_CODE, FEATURES, add_features


@lru_cache(maxsize=1)
def _load():
    return (joblib.load(config.ARTIFACTS / "mlp_pipeline.joblib"),
            joblib.load(config.ARTIFACTS / "percentile_refs.joblib"))


def _prepare(applicant: dict) -> pd.DataFrame:
    return add_features(pd.DataFrame([applicant]))


def predict_ann_score(applicant: dict) -> float:
    """MLP probability (0-1) that the application is approved."""
    model, _ = _load()
    return float(model.predict_proba(_prepare(applicant)[FEATURES])[0, 1])


def _percentile(ref: np.ndarray, value: float) -> float:
    if value is None or np.isnan(value):
        return 50.0
    return float(np.clip(100.0 * np.searchsorted(ref, value, side="right") / len(ref), 0, 100))


def fis_inputs(applicant: dict) -> dict:
    """Readable FIS inputs: training-set percentiles of income and loan burden, and the crisp credit code."""
    _, refs = _load()
    row = _prepare(applicant).iloc[0]
    return {
        "income_pct": _percentile(refs["TotalIncome"], row["TotalIncome"]),
        "lti_pct": _percentile(refs["LoanToIncome"], row["LoanToIncome"]),
        "credit": CREDIT_CODE[row["Credit_History"]],
        "total_income": float(row["TotalIncome"]),
        "loan_to_income": float(row["LoanToIncome"]),
    }
