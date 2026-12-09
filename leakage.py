import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

df = pd.read_csv("features_v2.csv")
cols = [c for c in df.columns if c not in ("participant_id", "run", "n_epochs", "label")]
X = df[cols].replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())
y = df["label"].values
g = df["participant_id"].values

models = {
    "LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=2000)),
    "RandomForest": lambda: RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=0, n_jobs=-1),
}


def run(splitter, use_groups):
    out = {m: [] for m in models}
    for seed in range(5):
        sp = splitter(seed)
        it = sp.split(X, y, g) if use_groups else sp.split(X, y)
        for tr, te in it:
            for name, mk in models.items():
                m = mk().fit(X.iloc[tr], y[tr])
                p = m.predict_proba(X.iloc[te])[:, 1]
                out[name].append((accuracy_score(y[te], p >= .5), roc_auc_score(y[te], p)))
    return {k: np.mean(v, axis=0) for k, v in out.items()}


rand = run(lambda s: StratifiedKFold(5, shuffle=True, random_state=s), False)
subj = run(lambda s: StratifiedGroupKFold(5, shuffle=True, random_state=s), True)

print("\nSplit type            model          accuracy   AUC")
for name in models:
    print(f"Random (leaky)        {name:13s}  {rand[name][0]:.2f}      {rand[name][1]:.2f}")
    print(f"Subject-wise (honest) {name:13s}  {subj[name][0]:.2f}      {subj[name][1]:.2f}")