"""
Interactive Clinical Inference Script: Predict Depression from any EEG .edf file
Author: Antigravity

Usage:
    python predict_subject.py "<path_to_eeg_file.edf>"

Example:
    python predict_subject.py "C:\\Users\\abhin\\Downloads\\archive (1)\\MDD S2 EC.edf"
"""

import sys
import os
import joblib
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import preprocessing logic from our pipeline
from preprocess_and_features import (
    STANDARD_19_CHANNELS, clean_channel_name, extract_epoch_features
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_depression_models.joblib")

def diagnose_file(file_path):
    print(f"\n{'='*65}")
    print(f" CLINICAL EEG DEPRESSION DIAGNOSIS")
    print(f" File: {os.path.basename(file_path)}")
    print(f"{'='*65}")
    
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return
        
    print("1. Loading trained depression detection model package...")
    pkg = joblib.load(MODEL_PATH)
    svm_model = pkg['svm_pipeline']
    rf_model = pkg['rf_model']
    feature_cols = pkg['feature_cols']
    
    print("2. Reading EEG recording and validating 10-20 channels...")
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose='ERROR')
    
    name_map = {}
    for ch in raw.ch_names:
        clean = clean_channel_name(ch)
        if clean in STANDARD_19_CHANNELS:
            name_map[ch] = clean
            
    if len(name_map) < len(STANDARD_19_CHANNELS):
        print(f"Error: Missing standard electrodes. Found {len(name_map)}/19.")
        return
        
    raw.rename_channels(name_map)
    raw.pick(STANDARD_19_CHANNELS)
    
    sfreq = raw.info['sfreq']
    duration_sec = raw.n_times / sfreq
    print(f"   - Sampling Rate : {sfreq:.1f} Hz")
    print(f"   - Total Duration: {duration_sec:.1f} sec ({duration_sec/60:.2f} min)")
    
    print("3. Preprocessing (0.5-45 Hz Bandpass & 50 Hz Notch Filtering)...")
    raw.filter(l_freq=0.5, h_freq=45.0, fir_design='firwin', verbose='ERROR')
    raw.notch_filter(freqs=50.0, fir_design='firwin', verbose='ERROR')
    
    data = raw.get_data() * 1e6 # microvolts
    epoch_len = int(4.0 * sfreq)
    step_len = int(2.0 * sfreq)
    
    print("4. Segmenting into 4-second epochs and extracting spectral biomarkers...")
    epoch_features = []
    epoch_times = []
    
    for start in range(0, data.shape[1] - epoch_len + 1, step_len):
        epoch = data[:, start:start + epoch_len]
        if np.max(np.ptp(epoch, axis=-1)) > 250.0:
            continue # artifact rejection
            
        feat = extract_epoch_features(epoch, sfreq, STANDARD_19_CHANNELS)
        epoch_features.append(feat)
        epoch_times.append(start / sfreq)
        
    if not epoch_features:
        print("Error: No clean epochs found after artifact rejection!")
        return
        
    feat_df = pd.DataFrame(epoch_features)
    X = feat_df[feature_cols].values
    
    print(f"   - Analyzed {len(feat_df)} clean epochs across session.")
    
    # Run SVM & RF predictions
    svm_probs = svm_model.predict_proba(X)[:, 1]
    rf_probs = rf_model.predict_proba(X)[:, 1]
    
    # Ensemble probability (weighted average: 0.6 SVM + 0.4 RF)
    ensemble_probs = 0.6 * svm_probs + 0.4 * rf_probs
    overall_dep_prob = np.mean(ensemble_probs)
    
    faa_mean = np.mean(feat_df['FAA']) if 'FAA' in feat_df else 0.0
    
    print(f"\n{'*'*65}")
    print(f" DIAGNOSTIC ASSESSMENT RESULT")
    print(f"{'*'*65}")
    
    if overall_dep_prob >= 0.50:
        diagnosis = "MAJOR DEPRESSIVE DISORDER (MDD)"
        confidence = overall_dep_prob * 100
        indicator_color = "#d9534f" # red
        status_text = "POSITIVE for Depression"
    else:
        diagnosis = "HEALTHY CONTROL (NORMAL)"
        confidence = (1.0 - overall_dep_prob) * 100
        indicator_color = "#5cb85c" # green
        status_text = "NEGATIVE for Depression"
        
    print(f"  Diagnosis          : {diagnosis}")
    print(f"  Clinical Verdict   : {status_text}")
    print(f"  Model Confidence   : {confidence:.2f}%")
    print(f"  Depression Prob    : {overall_dep_prob*100:.2f}%")
    print(f"  Frontal Asymmetry  : FAA = {faa_mean:.4f} (ln(F4) - ln(F3))")
    print(f"{'*'*65}")
    
    # Generate Timeline Visualization
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(epoch_times, ensemble_probs * 100, label='Predicted Depression Probability (%)', color='#d9534f' if overall_dep_prob>=0.5 else '#2e6da4', lw=1.5)
    ax.axhline(50, color='gray', linestyle='--', alpha=0.7, label='Diagnostic Threshold (50%)')
    ax.set_ylim(-5, 105)
    ax.set_xlabel('Recording Timeline (Seconds)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Depression Probability (%)', fontsize=11, fontweight='bold')
    ax.set_title(f"Clinical Timeline Assessment: {os.path.basename(file_path)}\nFinal Diagnosis: {diagnosis} ({confidence:.1f}% Confidence)", fontsize=12, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, linestyle=':', alpha=0.6)
    
    out_plot = os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_patient_diagnosis.png")
    plt.tight_layout()
    plt.savefig(out_plot, dpi=140)
    plt.close()
    print(f"\nTimeline assessment plot saved to:\n  {out_plot}")
    
    return diagnosis, confidence

if __name__ == "__main__":
    if len(sys.argv) > 1:
        target_file = sys.argv[1]
    else:
        # Default test file if none provided
        target_file = r"C:\Users\abhin\Downloads\archive (1)\MDD S2 EC.edf"
    diagnose_file(target_file)
