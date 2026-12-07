import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

p = pd.read_csv(r"D:\dataset\participants.tsv", sep="\t")
used = pd.read_csv("features_v2.csv")["participant_id"].unique()
labels = pd.read_csv("labels.csv")[["participant_id", "label"]]
d = p.merge(labels, on="participant_id")
d = d[d["participant_id"].isin(used)].copy()
print("Subjects:", len(d))

def auc_from(cols):
    X = d[cols].fillna(d[cols].median())
    y = d["label"].values
    aucs = []
    for seed in range(10):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        pr = cross_val_predict(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                   random_state=0), X, y, cv=cv,
            method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, pr))
    return np.mean(aucs)

print("\nAUC for predicting high vs low BDI WITHOUT any EEG:")
for name, c in [("age", ["age"]), ("sex", ["sex"]),
                ("recording order (Original_ID)", ["Original_ID"]),
                ("age + sex + order", ["age", "sex", "Original_ID"])]:
    print(f"  {name:32s} {auc_from(c):.2f}")
print("\n(0.50 = no information. EEG model: about 0.77 to 0.81)")