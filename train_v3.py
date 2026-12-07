import re
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
df = pd.read_csv("features_v2.csv")
band_cols = [c for c in df.columns if c.split("_")[0] in BANDS]


def lobe(ch):
    for pre, name in [("Fp", "F"), ("AF", "F"), ("FC", "C"), ("FT", "T"),
                      ("F", "F"), ("CP", "C"), ("C", "C"), ("TP", "T"),
                      ("T", "T"), ("PO", "P"), ("P", "P"), ("O", "P"),
                      ("I", "P")]:
        if ch.startswith(pre):
            return name
    return None


def side(ch):
    m = re.search(r"(\d+)$", ch)
    if m:
        return "L" if int(m.group(1)) % 2 == 1 else "R"
    return "M"


# map each channel to a region
regions = {}
for c in band_cols:
    band, ch = c.split("_", 1)
    lb = lobe(ch)
    if lb:
        regions.setdefault(f"{lb}{side(ch)}", set()).add(ch)

# per-recording features
rows = []
for _, r in df.iterrows():
    f = {"participant_id": r["participant_id"], "label": r["label"]}
    chs = {c.split("_", 1)[1] for c in band_cols}
    rel = {}
    for ch in chs:
        p = np.array([10 ** r[f"{b}_{ch}"] for b in BANDS])
        rel[ch] = p / p.sum()
    for reg, chl in regions.items():
        for i, b in enumerate(BANDS):
            f[f"log_{b}_{reg}"] = np.mean([r[f"{b}_{ch}"] for ch in chl])
            f[f"rel_{b}_{reg}"] = np.mean([rel[ch][i] for ch in chl])
        f[f"theta_beta_{reg}"] = f[f"log_theta_{reg}"] - f[f"log_beta_{reg}"]
    for c in df.columns:
        if c.startswith("FAA_"):
            f[c] = r[c]
    rows.append(f)

# one row per subject (average of runs)
R = pd.DataFrame(rows).groupby("participant_id").mean().reset_index()
y = R["label"].round().astype(int).values
X = R.drop(columns=["participant_id", "label"])
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())
print("Subjects:", len(R), " Features:", X.shape[1],
      " Baseline acc: %.2f" % max(y.mean(), 1 - y.mean()))

K = 20  # fixed in advance, not tuned on the test results
models = {
    "LogReg": make_pipeline(StandardScaler(), SelectKBest(f_classif, k=K),
                            LogisticRegression(C=0.3, class_weight="balanced",
                                               max_iter=2000)),
    "SVM": make_pipeline(StandardScaler(), SelectKBest(f_classif, k=K),
                         SVC(C=1, class_weight="balanced", probability=True)),
    "RandomForest": make_pipeline(SelectKBest(f_classif, k=K),
                                  RandomForestClassifier(
                                      n_estimators=300, max_depth=4,
                                      class_weight="balanced",
                                      random_state=0, n_jobs=-1)),
}

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
res = {m: [] for m in models}
for tr, te in cv.split(X, y):
    for name, mdl in models.items():
        mdl.fit(X.iloc[tr], y[tr])
        p = mdl.predict_proba(X.iloc[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
        res[name].append([accuracy_score(y[te], pred), roc_auc_score(y[te], p),
                          tp / (tp + fn), tn / (tn + fp)])

print("\n5-fold x 10 repeats, one row per subject, selection inside each fold:\n")
for name, r in res.items():
    a = np.array(r)
    print(f"{name:13s} acc={a[:,0].mean():.2f}+-{a[:,0].std():.2f}  "
          f"auc={a[:,1].mean():.2f}+-{a[:,1].std():.2f}  "
          f"sens={a[:,2].mean():.2f}  spec={a[:,3].mean():.2f}")