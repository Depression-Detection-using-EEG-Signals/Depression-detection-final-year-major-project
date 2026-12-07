import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

df = pd.read_csv("features_v2.csv")
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
allc = [c for c in df.columns if c.split("_")[0] in BANDS]
chs = sorted({c.split("_", 1)[1] for c in allc})
S = df.groupby("participant_id")[allc + ["label"]].mean().reset_index()
y = S["label"].round().astype(int).values
print("Subjects:", len(S), " Channels:", len(chs))


def score(channels, repeats=5):
    cols = [f"{b}_{c}" for c in channels for b in BANDS]
    X = S[cols].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=0)
    auc, acc = [], []
    for tr, te in cv.split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=2000)).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        auc.append(roc_auc_score(y[te], p))
        acc.append(accuracy_score(y[te], p >= 0.5))
    return np.mean(auc), np.mean(acc)


# frontal channels only (names starting Fp, AF, F but not FC/FT)
frontal = [c for c in chs if c.startswith(("Fp", "AF")) or
           (c.startswith("F") and not c.startswith(("FC", "FT")))]
print("\nFrontal channels:", frontal)
if len(frontal) >= 2:
    a, c = score(frontal)
    print(f"Frontal only ({len(frontal)} ch): AUC={a:.2f}  acc={c:.2f}")
a, c = score(chs)
print(f"All channels  ({len(chs)} ch): AUC={a:.2f}  acc={c:.2f}")

# random channel subsets (averaged over 10 random draws each)
rng = np.random.default_rng(0)
print("\nRandom channel subsets (mean over 10 draws):")
print("channels   AUC    acc")
for k in [2, 4, 8, 16, 32]:
    if k >= len(chs):
        continue
    res = [score(list(rng.choice(chs, k, replace=False)), repeats=2)
           for _ in range(10)]
    print(f"{k:8d}   {np.mean([r[0] for r in res]):.2f}   {np.mean([r[1] for r in res]):.2f}")