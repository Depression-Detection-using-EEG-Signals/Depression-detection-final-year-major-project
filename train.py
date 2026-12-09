import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             confusion_matrix)
from xgboost import XGBClassifier

df = pd.read_csv("features_v2.csv")
feat_cols = [c for c in df.columns
             if c not in ("participant_id", "run", "n_epochs", "label")]
X = df[feat_cols].replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())
y = df["label"].values
groups = df["participant_id"].values

n_pos, n_neg = (y == 1).sum(), (y == 0).sum()

models = {
    "LogReg": make_pipeline(StandardScaler(),
                LogisticRegression(C=0.1, class_weight="balanced",
                                   max_iter=2000)),
    "SVM": make_pipeline(StandardScaler(),
                SVC(kernel="rbf", C=1, class_weight="balanced",
                    probability=True)),
    "RandomForest": RandomForestClassifier(
                n_estimators=300, class_weight="balanced",
                random_state=0, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=3,
                learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                scale_pos_weight=n_neg / n_pos, eval_metric="logloss"),
}

# 5-fold CV, repeated with different seeds; a subject is NEVER in train and test together
results = {m: [] for m in models}
for seed in range(5):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        for name, model in models.items():
            model.fit(X.iloc[tr], y[tr])
            p = model.predict_proba(X.iloc[te])[:, 1]
            pred = (p >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
            results[name].append({
                "acc": accuracy_score(y[te], pred),
                "auc": roc_auc_score(y[te], p),
                "f1": f1_score(y[te], pred),
                "sens": tp / (tp + fn) if tp + fn else np.nan,
                "spec": tn / (tn + fp) if tn + fp else np.nan,
            })

print(f"\nSubjects: {len(set(groups))}  (depressed rows: {n_pos}, control rows: {n_neg})")
print("Majority-class baseline accuracy: %.2f" % (max(n_pos, n_neg) / len(y)))
print("\nSubject-wise CV, 5 folds x 5 repeats (mean +- std):\n")
for name, r in results.items():
    t = pd.DataFrame(r)
    print(f"{name:13s} " + "  ".join(
        f"{k}={t[k].mean():.2f}+-{t[k].std():.2f}" for k in t.columns))