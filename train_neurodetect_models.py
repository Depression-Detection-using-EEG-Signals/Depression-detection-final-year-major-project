
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    r2_score
)

BASE = Path(__file__).resolve().parent

FEATURE_FILE = BASE / "features_v2.csv"
LABEL_FILE = BASE / "labels.csv"

print("\nNEURODETECT MODEL TRAINING")
print("--------------------------")

# 1. Load CSV files
features = pd.read_csv(FEATURE_FILE)
labels = pd.read_csv(LABEL_FILE)

features["participant_id"] = features["participant_id"].astype(str)
labels["participant_id"] = labels["participant_id"].astype(str)

labels["BDI"] = pd.to_numeric(labels["BDI"], errors="coerce")
labels = labels.dropna(subset=["BDI"])

# 2. Select EEG band power and FAA features
feature_cols = []

for col in features.columns:
    name = col.lower()

    is_band = name.startswith((
        "delta_", "theta_", "alpha_", "beta_", "gamma_"
    ))

    is_faa = name.startswith("faa_")

    if is_band or is_faa:
        channel = name.split("_", 1)[1] if "_" in name else ""

        if channel not in ("heog", "veog", "ekg"):
            feature_cols.append(col)

if not feature_cols:
    raise ValueError("No EEG band power or FAA columns found.")

print("EEG features selected:", len(feature_cols))

# 3. Convert features to numeric
for col in feature_cols:
    features[col] = pd.to_numeric(features[col], errors="coerce")

features[feature_cols] = features[feature_cols].replace(
    [np.inf, -np.inf], np.nan
)

# 4. Aggregate multiple recordings/runs per participant
subject_features = (
    features.groupby("participant_id")[feature_cols]
    .mean()
    .reset_index()
)

# 5. Keep one BDI score per participant
subject_labels = (
    labels.groupby("participant_id")["BDI"]
    .mean()
    .reset_index()
)

data = subject_features.merge(
    subject_labels,
    on="participant_id",
    how="inner"
)

data = data.dropna(subset=["BDI"]).reset_index(drop=True)

# Classification rule: BDI >= 14 is High; below 14 is Low
data["label"] = (data["BDI"] >= 14).astype(int)

print("Participants available:", len(data))
print("Low BDI participants:", int((data["label"] == 0).sum()))
print("High BDI participants:", int((data["label"] == 1).sum()))

if len(data) < 10:
    raise ValueError("Not enough participants for reliable model training.")

if data["label"].nunique() != 2:
    raise ValueError("Both Low and High BDI classes are required.")

# 6. Prepare model inputs
X = data[feature_cols].copy()

medians = X.median().fillna(0)
X = X.fillna(medians)

y_class = data["label"].astype(int)
y_bdi = data["BDI"].astype(float)

# 7. Train classification model
print("\nTraining classification model...")

minimum_class_count = int(y_class.value_counts().min())
folds = min(5, minimum_class_count)

if folds < 2:
    raise ValueError("Not enough examples in each class for cross-validation.")

classifier = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        C=0.1,
        class_weight="balanced",
        max_iter=3000,
        random_state=42
    )
)

cv_class = StratifiedKFold(
    n_splits=folds,
    shuffle=True,
    random_state=42
)

oof_prob = cross_val_predict(
    classifier,
    X,
    y_class,
    cv=cv_class,
    method="predict_proba"
)[:, 1]

oof_class = (oof_prob >= 0.5).astype(int)

print("\nCLASSIFICATION RESULTS")
print("Accuracy:", round(accuracy_score(y_class, oof_class), 4))
print("Precision:", round(precision_score(y_class, oof_class, zero_division=0), 4))
print("Recall:", round(recall_score(y_class, oof_class, zero_division=0), 4))
print("F1 score:", round(f1_score(y_class, oof_class, zero_division=0), 4))

if y_class.nunique() == 2:
    print("ROC-AUC:", round(roc_auc_score(y_class, oof_prob), 4))

# Train final classifier on all available participants
classifier.fit(X, y_class)

oof = pd.DataFrame({
    "participant_id": data["participant_id"],
    "BDI": y_bdi,
    "label": y_class,
    "prob": oof_prob
})

classifier_bundle = {
    "model": classifier,
    "cols": feature_cols,
    "median": medians,
    "oof": oof,
    "feats": data
}

joblib.dump(classifier_bundle, BASE / "model.pkl")

print("\nSaved model.pkl")

# 8. Train separate BDI regression model
print("\nTraining BDI regression model...")

regressor = ExtraTreesRegressor(
    n_estimators=400,
    min_samples_leaf=2,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)

cv_reg = KFold(
    n_splits=min(5, len(data)),
    shuffle=True,
    random_state=42
)

oof_bdi = cross_val_predict(
    regressor,
    X,
    y_bdi,
    cv=cv_reg
)

mae = mean_absolute_error(y_bdi, oof_bdi)
r2 = r2_score(y_bdi, oof_bdi)

print("\nBDI REGRESSION RESULTS")
print("Mean Absolute Error:", round(mae, 3))
print("R2 score:", round(r2, 4))

# Train final regressor on all available participants
regressor.fit(X, y_bdi)

regression_oof = pd.DataFrame({
    "participant_id": data["participant_id"],
    "actual_BDI": y_bdi,
    "predicted_BDI": oof_bdi
})

regression_bundle = {
    "model": regressor,
    "cols": feature_cols,
    "median": medians,
    "metrics": {
        "MAE": float(mae),
        "R2": float(r2)
    },
    "oof": regression_oof
}

joblib.dump(regression_bundle, BASE / "regression_model.pkl")

print("\nSaved regression_model.pkl")

# 9. Finish
print("\n--------------------------")
print("NEURODETECT TRAINING DONE")
print("--------------------------")
print("Created:")
print("1. model.pkl")
print("2. regression_model.pkl")
print("\nThese files are saved in:")
print(BASE)
