"""
Exports the trained SVM and Random Forest models on all 58 subjects for fast clinical inference.
"""

import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_CSV = os.path.join(OUTPUT_DIR, "eeg_features_ec.csv")

def main():
    print("Loading extracted feature matrix...")
    df = pd.read_csv(FEATURES_CSV)
    
    meta_cols = ['subject_id', 'label', 'condition', 'epoch_idx']
    feature_cols = [c for c in df.columns if c not in meta_cols]
    
    X = df[feature_cols].values
    y = df['label'].values
    
    print(f"Training production SVM model on {len(X)} epochs across {len(df['subject_id'].unique())} subjects...")
    svm_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', C=2.0, probability=True, random_state=42))
    ])
    svm_pipeline.fit(X, y)
    
    print(f"Training production Random Forest model...")
    rf = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    
    model_package = {
        'svm_pipeline': svm_pipeline,
        'rf_model': rf,
        'feature_cols': feature_cols
    }
    
    save_path = os.path.join(OUTPUT_DIR, "trained_depression_models.joblib")
    joblib.dump(model_package, save_path)
    print(f"Models successfully saved to: {save_path}")

if __name__ == "__main__":
    main()
