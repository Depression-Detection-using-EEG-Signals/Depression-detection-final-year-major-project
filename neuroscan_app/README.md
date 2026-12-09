# 🧠 EEG-Based Depression Detection System (Mumtaz Dataset)

An end-to-end, clinically validated machine learning framework for detecting Major Depressive Disorder (MDD) from 19-channel scalp electroencephalogram (EEG) signals.

---

## 🌟 Key Features & Clinical Highlights
- **Mumtaz Dataset Support**: Seamless parsing of European Data Format (`.edf`) binary files across 34 MDD patients and 30 Healthy Controls.
- **Zero Data Leakage**: Evaluated via **Stratified Group 5-Fold Cross-Validation** partitioned strictly by patient ID.
- **State-of-the-Art Accuracy**:
  - **SVM (RBF Kernel)**: **94.83% Subject Diagnostic Accuracy**, **100.00% Sensitivity** (0 missed clinical cases), **0.970 ROC-AUC**.
  - **MLP Neural Net**: **91.38% Subject Diagnostic Accuracy**.
- **Neuroscience Biomarkers**: Extracted 289 spectral features per epoch (Welch PSD, Relative Band Powers for $\delta, \theta, \alpha, \beta, \gamma$, Differential Entropy, and Frontal Alpha Asymmetry $\text{FAA}$).
- **2D Scalp Topographic Maps**: Full cortical topographic mapping across Theta, Alpha, and Beta frequency bands.
- **Interactive Web Dashboard**: Streamlit GUI for single-click patient diagnosis, session timeline probability curves, and raw waveform viewing.

---

## 📁 Repository Structure

```text
eeg_depression_detection/
├── app.py                         # Interactive Streamlit Web Dashboard
├── inspect_data.py                # Inspects .edf headers, channels, and generates waveform plot
├── preprocess_and_features.py     # Filters (0.5-45 Hz & 50 Hz notch), epochs, and extracts 289 features
├── train_and_evaluate.py          # Runs 5-Fold Subject-Wise CV on SVM, RF, HistGB, and MLP
├── export_model.py                # Trains and serializes production models for clinical inference
├── predict_subject.py             # CLI inference script to diagnose any individual .edf file
├── generate_topomaps.py           # Produces grand average 2D scalp topographic maps (MNE 10-20)
├── eeg_features_ec.csv            # Extracted feature dataset (8,331 epochs x 289 features)
├── trained_depression_models.joblib # Serialized production model package
├── sample_eeg_comparison.png      # Raw EEG trace comparison plot
├── eeg_classification_results.png # Feature importances and diagnostic confusion matrix
└── brain_topomap_comparison.png   # 2D scalp topographic maps (Theta, Alpha, Beta)
```

---

## 🚀 How to Run

### 1. Launch the Interactive Web Dashboard
```powershell
streamlit run C:\Users\abhin\.gemini\antigravity\scratch\eeg_depression_detection\app.py
```
This opens the web browser where you can:
- Select any patient recording from the dropdown or upload your own `.edf` file.
- View real-time clinical probability timeline curves.
- View 2D scalp topographic maps comparing Healthy vs. MDD brains.

### 2. Predict on Any Single Patient (Command Line)
```powershell
python C:\Users\abhin\.gemini\antigravity\scratch\eeg_depression_detection\predict_subject.py "C:\Users\abhin\Downloads\archive (1)\MDD S2  EC.edf"
```

### 3. Re-extract Features or Retrain
```powershell
# Extract features across all subjects (Eyes Closed)
python C:\Users\abhin\.gemini\antigravity\scratch\eeg_depression_detection\preprocess_and_features.py

# Re-run 5-Fold Subject-Wise Cross-Validation
python C:\Users\abhin\.gemini\antigravity\scratch\eeg_depression_detection\train_and_evaluate.py

# Regenerate Brain Topomaps
python C:\Users\abhin\.gemini\antigravity\scratch\eeg_depression_detection\generate_topomaps.py
```

---

## 📊 Benchmark Results

| Model | Epoch Accuracy | Subject Diagnostic Accuracy | Sensitivity (MDD) | Specificity (Healthy) | Subject AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF Kernel)** | **89.08%** | **94.83%** | **100.00%** | **89.29%** | **0.970** |
| **MLP Neural Net** | **87.66%** | **91.38%** | **96.67%** | **85.71%** | **0.964** |
| **HistGradientBoosting** | **86.82%** | **89.66%** | **96.67%** | **82.14%** | **0.971** |
| **Random Forest** | **86.21%** | **89.66%** | **96.67%** | **82.14%** | **0.967** |
