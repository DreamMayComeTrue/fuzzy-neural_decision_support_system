"""Train the MLP perception layer and save everything the app needs.

Usage: python -m models.train
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from models.preprocess import FEATURES, add_features, build_preprocessor  # noqa: E402


def split(df):
    y = (df["Loan_Status"] == "Y").astype(int)
    train, rest = train_test_split(df, test_size=1 - config.SPLIT[0], stratify=y, random_state=config.SEED)
    y_rest = (rest["Loan_Status"] == "Y").astype(int)
    val_share = config.SPLIT[1] / (config.SPLIT[1] + config.SPLIT[2])
    val, test = train_test_split(rest, train_size=val_share, stratify=y_rest, random_state=config.SEED)
    return train, val, test


def main():
    raw = pd.read_csv(config.DATA_PATH)
    df = add_features(raw.drop(columns=["Loan_ID"]))
    train, val, test = split(df)

    pipe = Pipeline([("prep", build_preprocessor()),
                     # No early stopping: on ~430 training rows its 10% hold-out is too small and noisy.
                     # Overfitting is controlled with L2 weight decay (alpha) instead.
                     ("mlp", MLPClassifier(activation="relu", solver="adam", max_iter=2000,
                                           random_state=config.SEED))])
    grid = {
        "mlp__hidden_layer_sizes": [(8,), (16,), (16, 8)],
        "mlp__alpha": [0.01, 0.1, 1.0],
        "mlp__learning_rate_init": [1e-3, 1e-2],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
    y_train = (train["Loan_Status"] == "Y").astype(int)
    search.fit(train[FEATURES], y_train)
    model = search.best_estimator_

    y_val = (val["Loan_Status"] == "Y").astype(int)
    p_val = model.predict_proba(val[FEATURES])[:, 1]

    # Percentile references for the FIS come from the training set only
    refs = {"TotalIncome": np.sort(train["TotalIncome"].dropna().to_numpy()),
            "LoanToIncome": np.sort(train["LoanToIncome"].dropna().to_numpy())}

    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.ARTIFACTS / "mlp_pipeline.joblib")
    joblib.dump(refs, config.ARTIFACTS / "percentile_refs.joblib")
    meta = {
        "best_params": {k: str(v) for k, v in search.best_params_.items()},
        "cv_roc_auc": round(float(search.best_score_), 4),
        "val_roc_auc": round(float(roc_auc_score(y_val, p_val)), 4),
        "val_brier": round(float(brier_score_loss(y_val, p_val)), 4),
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
    }
    (config.ARTIFACTS / "training_summary.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
