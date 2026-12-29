# Explainable Fuzzy-Neural Decision Support System

Loan eligibility screening prototype for SCSE3103 Cognitive Computing. An MLP scores each applicant, and a Mamdani fuzzy inference system turns that score and readable applicant features into **Approve**, **Manual Review** or **Reject**, with the rules that fired as the explanation. The loan officer makes the final decision.

## Setup

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt   # macOS/Linux: .venv/bin/python
.venv\Scripts\python.exe -m pip install kagglehub
.venv\Scripts\python.exe download_data.py
```

`download_data.py` fetches the [Kaggle dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) and saves the labelled file as `data/raw/train.csv`. The data and trained models are not committed; everyone rebuilds them locally.

## Run

```bash
python -m models.train                # trains the MLP, saves models/artifacts/
python -m streamlit run app/streamlit_app.py
python -m pytest -q                   # borderline and edge-case tests (report Table 9)
```

## Structure

| Path | Purpose | Report section |
|---|---|---|
| `config.py` | Seed, split ratios, decision bands, sensitive attributes | 4.2, 4.4 |
| `download_data.py` | Downloads the Kaggle dataset to `data/raw/train.csv` | 3 |
| `models/preprocess.py` | Feature cleaning, derived features, scikit-learn preprocessing pipeline | 4.2 |
| `models/train.py` | Stratified split, MLP grid search, saves model and percentile references | 4.3 |
| `models/predict.py` | `predict_ann_score(applicant)`, `fis_inputs(applicant)` | 4.5 |
| `reasoning/fuzzy_engine.py` | Membership functions, 14 rules, `evaluate(...)` returning a `FuzzyResult` | 4.4 |
| `reasoning/explain.py` | Plain-English explanation of the strongest fired rules | 4.5 |
| `app/streamlit_app.py` | Officer-facing screening form | 4.5 |
| `tests/test_fuzzy_engine.py` | Table 9 cases, rule coverage, unknown-history behaviour | 5.3 |

## Privacy

The form does not collect gender, marital status or identity details, and applicant inputs are not stored. Gender and Married are used only in the offline fairness audit.

## Team workflow

Each member works on their own branch and opens a pull request into `main`. Pull `main` into your branch before starting a new piece of work.

| Branch | Owner | Scope | Report sections |
|---|---|---|---|
| `feature/ml-models` | Jeffrey Tan Zhi Yao | Decision Tree and Random Forest baselines, model comparison | 4.3, 5.1 |
| `feature/fuzzy-reasoning` | Hee Wah Hin | Membership functions, rule base, explanations | 4.4, 4.5 |
| `feature/evaluation-rai` | Qiu Jiangyi | Borderline analysis, error analysis, fairness and proxy audit | 5.2, 5.3, 6 |
| `feature/prototype` | Chang Kai Yuan | Streamlit app, repo structure, README | 4.5 |

Shared rules:

- Reuse `split()` and `build_preprocessor()` from `models/` rather than writing a new split or pipeline, so every result uses the same test set.
- Don't change `config.py` (seed, split ratios, decision bands) without telling the team; every number in the report depends on it. The decision bands are tuned once on the validation set in `feature/evaluation-rai`.
- A change to the rules or membership functions changes report Figures 3-4 and Table 9; update `tests/test_fuzzy_engine.py` in the same pull request.
- Run `python -m pytest -q` before opening a pull request.
