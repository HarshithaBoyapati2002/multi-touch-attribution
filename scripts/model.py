"""
Train a simple ML model for conversion propensity using journey features.

Features:
- Bag-of-channels counts
- Sequence length
- First/Last touch one-hot
Model: Logistic Regression
Outputs:
- data/ml_feature_importance.csv
- data/ml_predictions.csv
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from pathlib import Path

Path("../data").mkdir(exist_ok=True)

df = pd.read_csv("../data/journey_sessions.csv")
df["touchpoints"] = df["touchpoints"].astype(str)

# ---- Feature engineering ----
def split_tp(s: str):
    return [p.strip() for p in s.split(">") if p.strip()]

seqs = df["touchpoints"].apply(split_tp)
df["seq_len"] = seqs.apply(len)
df["first_touch"] = seqs.apply(lambda x: x[0] if x else "none")
df["last_touch"]  = seqs.apply(lambda x: x[-1] if x else "none")

channels = sorted({c for tps in seqs for c in tps})
for ch in channels:
    df[f"bag__{ch}"] = seqs.apply(lambda xs, c=ch: xs.count(c))

X = df[["seq_len", "first_touch", "last_touch"] + [c for c in df.columns if c.startswith("bag__")]]
y = df["converted"].astype(int)

cat_cols = ["first_touch", "last_touch"]
num_cols = ["seq_len"] + [c for c in X.columns if c.startswith("bag__")]

# ---- Backward-compatible OneHotEncoder (sklearn <1.2 vs >=1.2) ----
def make_ohe():
    try:
        # sklearn >= 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # sklearn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

preproc = ColumnTransformer(
    transformers=[
        ("cat", make_ohe(), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

clf = LogisticRegression(max_iter=1000)  # remove n_jobs for compatibility

pipe = Pipeline(steps=[("prep", preproc), ("model", clf)])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
pipe.fit(X_train, y_train)

probs = pipe.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else float("nan")
print(f"AUC: {auc:.4f}")

# ---- Export predictions ----
pred_df = df.loc[X_test.index, ["user_id", "touchpoints", "converted"]].copy()
pred_df["predicted_prob"] = probs
pred_df.to_csv("../data/ml_predictions.csv", index=False)

# ---- Export feature importances (absolute coefficients) ----
oh = pipe.named_steps["prep"].named_transformers_["cat"]
oh_names = list(oh.get_feature_names_out(cat_cols))
num_names = num_cols
feat_names = oh_names + num_names

coefs = pipe.named_steps["model"].coef_.ravel()
imp = pd.DataFrame({"feature": feat_names, "coef": coefs, "abs_coef": np.abs(coefs)})
imp = imp.sort_values("abs_coef", ascending=False)
imp.to_csv("../data/ml_feature_importance.csv", index=False)
print(imp.head(15))
