# EEG-Based Depression Detection — Mumtaz Dataset (Abhin)

This branch (`abhin-mumtaz-dataset`) contains my complete work on the **Mumtaz EEG Dataset** for our group's **Depression Detection using EEG Signals** final-year major project, kept cleanly separated from other teammates' dataset branches.

## Structure

- `neuroscan_app/` — Full end-to-end Python ML pipeline, trained models, and Streamlit clinical dashboards (`app.py` and `app_compat.py`)
- `notebooks/` — 6 step-by-step Jupyter notebooks documenting dataset download, preprocessing, feature extraction, subject-wise CV, topomaps, and clinical inference

## Key Results (Subject-Wise 5-Fold CV — Zero Data Leakage)

| Model | Subject Accuracy | Sensitivity (MDD) | Specificity | ROC-AUC |
|---|---|---|---|---|
| **SVM (RBF Kernel)** | **94.83%** | **100.00%** | 89.29% | 0.970 |
| MLP Neural Network | 91.38% | 91.18% | 91.67% | 0.964 |
| HistGradientBoosting | 89.66% | 91.18% | 87.88% | 0.971 |
| Random Forest | 89.66% | 88.24% | 90.91% | 0.967 |

## Quick Start

```bash
cd neuroscan_app
pip install -r requirements.txt

# Windows-compatible Pure NumPy + Plotly dashboard:
python -m streamlit run app_compat.py

# Or full MNE/Matplotlib dashboard:
python -m streamlit run app.py
```
