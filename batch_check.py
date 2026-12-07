import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

df = pd.read_csv("features_v2.csv")
cols = [c for c in df.columns if c not in ("participant_id", "run", "n_epochs", "label")]
S = df.groupby("participant_id")[cols + ["label"]].mean().reset_index()
S["label"] = S["label"].round().astype(int)
P = pd.read_csv(r"D:\dataset\participants.tsv", sep="\t")[["participant_id", "Original_ID"]]
S = S.merge(P, on="participant_id").sort_values("Original_ID").reset_index(drop=True)


def cv_auc(X, y, repeats=10):
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=0)
    out = []
    for tr, te in cv.split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=2000)).fit(X.iloc[tr], y[tr])
        out.append(roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1]))
    return np.mean(out)


# 1) how are the groups spread over recording order?
S["order_bin"] = pd.qcut(S["Original_ID"], 5, labels=False)
print("\n1) Share of high-BDI subjects by recording-order fifth:\n")
print(S.groupby("order_bin").agg(first_id=("Original_ID", "min"),
                                 last_id=("Original_ID", "max"),
                                 n=("label", "size"),
                                 share_high=("label", "mean")).round(2))

# 2) can EEG tell EARLY from LATE recordings within ONE group? (pure batch signal)
print("\n2) EEG predicting early vs late recording, within one BDI group")
print("   (AUC well above 0.5 = EEG carries recording-batch information)\n")
for lab, name in [(0, "low-BDI only "), (1, "high-BDI only")]:
    sub = S[S.label == lab]
    late = (sub["Original_ID"] > sub["Original_ID"].median()).astype(int).values
    print(f"   {name}: n={len(sub)}  AUC = {cv_auc(sub[cols], late):.2f}")

# 3) EEG model inside the stretch of recording order where both groups are mixed
W = 40
best = max(range(len(S) - W + 1),
           key=lambda i: min(S.label.iloc[i:i + W].sum(), W - S.label.iloc[i:i + W].sum()))
w = S.iloc[best:best + W]
n_hi, n_lo = int(w.label.sum()), int(W - w.label.sum())
print(f"\n3) EEG predicting BDI group inside the most mixed window of {W} subjects")
print(f"   (Original_ID {w.Original_ID.min()} to {w.Original_ID.max()}: "
      f"{n_hi} high, {n_lo} low)")
if min(n_hi, n_lo) >= 6:
    print(f"   AUC = {cv_auc(w[cols], w.label.values):.2f}   (small sample, +/- 0.15 is normal)")
else:
    print("   Not enough mixing in any window to test.")