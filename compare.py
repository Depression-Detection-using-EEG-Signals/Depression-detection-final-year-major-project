import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

df = pd.read_csv("features_v2.csv")
cols = [c for c in df.columns if c not in ("participant_id", "run", "n_epochs", "label")]
S = df.groupby("participant_id")[cols + ["label"]].mean().reset_index()
y = S["label"].round().astype(int).values
X = S[cols].replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())
print("Subjects:", len(S), " Channel-level features:", len(cols))


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=2000))


def cv_scores(X, y, cv):
    acc, auc = [], []
    for tr, te in cv.split(X, y):
        m = model().fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        acc.append(accuracy_score(y[te], p >= 0.5))
        auc.append(roc_auc_score(y[te], p))
    return np.mean(acc), np.mean(auc)


# 1) same splits as train_v3.py (same seed, same subject order)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
a, u = cv_scores(X, y, cv)
print(f"\nChannel-level, one row per subject, same splits as train_v3:")
print(f"  LogReg acc={a:.2f}  auc={u:.2f}   (train_v3 region features: acc=0.63 auc=0.71)")

# 2) permutation test: shuffle labels, repeat the whole CV
rng = np.random.default_rng(0)
obs = cv_scores(X, y, StratifiedKFold(5, shuffle=True, random_state=0))[1]
null = []
for i in range(100):
    yp = rng.permutation(y)
    null.append(cv_scores(X, yp, StratifiedKFold(5, shuffle=True, random_state=i))[1])
null = np.array(null)
p = (np.sum(null >= obs) + 1) / (len(null) + 1)
print(f"\nPermutation test (100 shuffles, 5-fold):")
print(f"  real AUC = {obs:.2f}")
print(f"  chance AUC: mean={null.mean():.2f}, 95th percentile={np.percentile(null, 95):.2f}")
print(f"  p-value = {p:.3f}")