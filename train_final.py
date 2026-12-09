import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("features_v2.csv")
lab = pd.read_csv("labels.csv")[["participant_id", "BDI"]]
cols = [c for c in df.columns if c not in ("participant_id", "run", "n_epochs", "label")]
X = df[cols].replace([np.inf, -np.inf], np.nan)
med = X.median()
X = X.fillna(med)
y = df["label"].values
g = df["participant_id"].values

def make():
    return make_pipeline(StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))

# out-of-fold probability for every row (subject never in its own training set)
oof = np.zeros(len(df))
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
    m = make().fit(X.iloc[tr], y[tr])
    oof[te] = m.predict_proba(X.iloc[te])[:, 1]

tab = (pd.DataFrame({"participant_id": g, "prob": oof, "label": y})
         .groupby("participant_id").mean().reset_index()
         .merge(lab, on="participant_id", how="left"))
tab["label"] = tab["label"].round().astype(int)

final = make().fit(X, y)
joblib.dump({"model": final, "cols": cols, "median": med,
             "oof": tab, "feats": df}, "model.pkl")
print("Saved model.pkl. Subjects:", len(tab))