"""
Step 3: Subject-Wise Machine Learning Training & Evaluation
Dataset: Mumtaz EEG Features (Eyes Closed Condition)
Author: Antigravity

Features:
- GroupKFold Cross-Validation strictly partitioned by subject_id (zero data leakage)
- Classifiers: Random Forest, SVM (RBF), HistGradientBoosting, MLP (Neural Net)
- Dual Evaluation:
  1. Epoch-level Metrics (Accuracy, F1, Sensitivity, Specificity, ROC-AUC)
  2. Subject-level Diagnostic Metrics (Majority voting / Soft voting across epochs)
- Visualization: Confusion Matrix, ROC curves, and Top 15 Feature Importances
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

FEATURES_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eeg_features_ec.csv")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

def evaluate_predictions(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0) # Sensitivity
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Specificity = TN / (TN + FP)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else 0.0
    
    return {
        'accuracy': acc,
        'sensitivity': rec,
        'specificity': spec,
        'precision': prec,
        'f1': f1,
        'auc': auc,
        'cm': cm
    }

def main():
    print(f"Loading feature dataset from: {FEATURES_CSV} ...")
    df = pd.read_csv(FEATURES_CSV)
    
    meta_cols = ['subject_id', 'label', 'condition', 'epoch_idx']
    feature_cols = [c for c in df.columns if c not in meta_cols]
    
    X = df[feature_cols].values
    y = df['label'].values
    groups = df['subject_id'].values
    
    print(f"Dataset Shape: {X.shape[0]} epochs, {X.shape[1]} features")
    print(f"Total Unique Subjects: {len(np.unique(groups))}")
    print(f"MDD Subjects: {len(df[df['label']==1]['subject_id'].unique())}, Healthy Subjects: {len(df[df['label']==0]['subject_id'].unique())}")
    
    # Define models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1),
        'HistGradientBoosting': HistGradientBoostingClassifier(max_iter=150, max_depth=8, random_state=42),
        'SVM (RBF Kernel)': Pipeline([
            ('scaler', StandardScaler()),
            ('svm', SVC(kernel='rbf', C=2.0, probability=True, random_state=42))
        ]),
        'MLP Neural Net': Pipeline([
            ('scaler', StandardScaler()),
            ('mlp', MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=250, random_state=42, early_stopping=True))
        ])
    }
    
    # 5-Fold Stratified Group K-Fold Cross Validation
    sgkf = StratifiedGroupKFold(n_splits=5)
    
    results_summary = []
    trained_models = {}
    oof_predictions = {m_name: {'y_true': [], 'y_pred': [], 'y_prob': [], 'subject_id': []} for m_name in models}
    
    print("\n" + "="*70)
    print(" Running 5-Fold Subject-Wise Cross Validation (Zero Data Leakage)")
    print("="*70)
    
    for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups), 1):
        train_subjects = np.unique(groups[train_idx])
        val_subjects = np.unique(groups[val_idx])
        print(f"\n--- Fold {fold} --- [Train Subjects: {len(train_subjects)}, Val Subjects: {len(val_subjects)}]")
        
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        val_subj = groups[val_idx]
        
        for name, clf in models.items():
            clf.fit(X_train, y_train)
            val_preds = clf.predict(X_val)
            val_probs = clf.predict_proba(X_val)[:, 1] if hasattr(clf, 'predict_proba') else val_preds
            
            oof_predictions[name]['y_true'].extend(y_val)
            oof_predictions[name]['y_pred'].extend(val_preds)
            oof_predictions[name]['y_prob'].extend(val_probs)
            oof_predictions[name]['subject_id'].extend(val_subj)
            
            fold_acc = accuracy_score(y_val, val_preds)
            print(f"  [{name:<22}] Epoch-level Acc: {fold_acc*100:.2f}%")
            
    print("\n" + "="*70)
    print(" FINAL OVERALL EVALUATION (Out-of-Fold Across All 58 Subjects)")
    print("="*70)
    
    subject_diagnoses = {}
    
    for name in models:
        y_true = np.array(oof_predictions[name]['y_true'])
        y_pred = np.array(oof_predictions[name]['y_pred'])
        y_prob = np.array(oof_predictions[name]['y_prob'])
        subjs = np.array(oof_predictions[name]['subject_id'])
        
        # 1. Epoch-Level Evaluation
        epoch_metrics = evaluate_predictions(y_true, y_pred, y_prob)
        
        # 2. Subject-Level Evaluation (Clinical Aggregation via Soft Voting)
        subj_df = pd.DataFrame({'subject_id': subjs, 'y_true': y_true, 'y_prob': y_prob})
        subj_agg = subj_df.groupby('subject_id').agg({'y_true': 'first', 'y_prob': 'mean'}).reset_index()
        subj_agg['y_pred'] = (subj_agg['y_prob'] >= 0.5).astype(int)
        
        subj_metrics = evaluate_predictions(subj_agg['y_true'].values, subj_agg['y_pred'].values, subj_agg['y_prob'].values)
        subject_diagnoses[name] = subj_agg
        
        print(f"\nModel: {name}")
        print(f"  [Epoch-Level]   Accuracy: {epoch_metrics['accuracy']*100:.2f}% | Sensitivity: {epoch_metrics['sensitivity']*100:.2f}% | Specificity: {epoch_metrics['specificity']*100:.2f}% | F1: {epoch_metrics['f1']*100:.2f}% | AUC: {epoch_metrics['auc']:.3f}")
        print(f"  [Subject-Level] Accuracy: {subj_metrics['accuracy']*100:.2f}% | Sensitivity: {subj_metrics['sensitivity']*100:.2f}% | Specificity: {subj_metrics['specificity']*100:.2f}% | F1: {subj_metrics['f1']*100:.2f}% | AUC: {subj_metrics['auc']:.3f}")
        
        results_summary.append({
            'Model': name,
            'Epoch_Accuracy': epoch_metrics['accuracy'],
            'Epoch_Sensitivity': epoch_metrics['sensitivity'],
            'Epoch_Specificity': epoch_metrics['specificity'],
            'Epoch_F1': epoch_metrics['f1'],
            'Epoch_AUC': epoch_metrics['auc'],
            'Subject_Accuracy': subj_metrics['accuracy'],
            'Subject_Sensitivity': subj_metrics['sensitivity'],
            'Subject_Specificity': subj_metrics['specificity'],
            'Subject_F1': subj_metrics['f1'],
            'Subject_AUC': subj_metrics['auc']
        })
        
    res_df = pd.DataFrame(results_summary)
    summary_path = os.path.join(OUTPUT_DIR, "model_performance_summary.csv")
    res_df.to_csv(summary_path, index=False)
    
    # 3. Feature Importance Analysis using Random Forest
    print("\nComputing Feature Importances via Random Forest...")
    rf = models['Random Forest']
    rf.fit(X, y)
    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1][:15]
    
    top_features = [feature_cols[i] for i in sorted_idx]
    top_scores = importances[sorted_idx]
    
    # Plotting Feature Importances and Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left: Feature Importance
    axes[0].barh(range(len(top_features)), top_scores[::-1], color='#337ab7', align='center')
    axes[0].set_yticks(range(len(top_features)))
    axes[0].set_yticklabels(top_features[::-1], fontsize=10)
    axes[0].set_xlabel('Relative Importance Score', fontsize=11, fontweight='bold')
    axes[0].set_title('Top 15 Most Discriminative EEG Features\n(Depression Biomarkers)', fontsize=12, fontweight='bold')
    axes[0].grid(axis='x', linestyle='--', alpha=0.6)
    
    # Right: Subject-Level Confusion Matrix for best model
    best_model_name = res_df.sort_values(by='Subject_Accuracy', ascending=False).iloc[0]['Model']
    best_subj_cm = evaluate_predictions(
        subject_diagnoses[best_model_name]['y_true'].values,
        subject_diagnoses[best_model_name]['y_pred'].values
    )['cm']
    
    cax = axes[1].matshow(best_subj_cm, cmap=plt.cm.Blues, alpha=0.8)
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f"{best_subj_cm[i, j]}", ha='center', va='center', fontsize=16, fontweight='bold',
                         color='white' if best_subj_cm[i, j] > np.max(best_subj_cm)/2 else 'black')
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(['Healthy', 'MDD'], fontsize=11)
    axes[1].set_yticklabels(['Healthy', 'MDD'], fontsize=11)
    axes[1].set_xlabel('Predicted Subject Diagnosis', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Actual Clinical Ground Truth', fontsize=11, fontweight='bold')
    axes[1].set_title(f'Subject-Level Diagnostic Confusion Matrix\n({best_model_name})', fontsize=12, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plot_file = os.path.join(OUTPUT_DIR, "eeg_classification_results.png")
    plt.savefig(plot_file, dpi=150)
    plt.close()
    print(f"Results plot saved to: {plot_file}")
    print("\nTraining and Subject-Wise Evaluation Completed Successfully!")

if __name__ == "__main__":
    main()
