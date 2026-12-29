"""Data pipeline (report Section 4.2, Table 3)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SKEWED = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "TotalIncome", "LoanToIncome"]
OTHER_NUM = ["Dependents", "Loan_Amount_Term"]
CATEGORICAL = ["Education", "Self_Employed", "Property_Area", "Credit_History"]
FEATURES = SKEWED + OTHER_NUM + CATEGORICAL

CREDIT_LABEL = {1.0: "Good", 0.0: "Bad"}
CREDIT_CODE = {"Bad": 0.0, "Unknown": 0.5, "Good": 1.0}  # crisp codes used by the FIS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw columns and derive the affordability features. Works on train.csv rows and on form input."""
    out = df.copy()
    out["Dependents"] = pd.to_numeric(out["Dependents"].replace("3+", "3"), errors="coerce")
    out["Credit_History"] = out["Credit_History"].map(lambda v: CREDIT_LABEL.get(v, "Unknown") if not isinstance(v, str) else v)
    out["TotalIncome"] = out["ApplicantIncome"].astype(float) + out["CoapplicantIncome"].astype(float)
    # LoanAmount is recorded in thousands
    out["LoanToIncome"] = out["LoanAmount"].astype(float) * 1000 / out["TotalIncome"].replace(0, np.nan)
    return out


def build_preprocessor() -> ColumnTransformer:
    skewed = Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                       ("scale", StandardScaler())])
    other = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("skewed", skewed, SKEWED), ("num", other, OTHER_NUM), ("cat", cat, CATEGORICAL)])
