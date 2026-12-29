"""Settings shared by training, evaluation and the app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "train.csv"
ARTIFACTS = ROOT / "models" / "artifacts"

SEED = 42
SPLIT = (0.70, 0.15, 0.15)  # train / validation / test, stratified by Loan_Status

# Eligibility score -> recommendation (initial values; tune on the validation set)
APPROVE_AT = 65
REVIEW_AT = 40

SENSITIVE = ["Gender", "Married"]  # kept out of model inputs, used only for the audit
