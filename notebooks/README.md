# EEG-Based Depression Detection — Step-by-Step Progress Notebooks

Author: **Abhin**  
Dataset: **Mumtaz EEG Dataset (Kaggle)**  
Objective: End-to-end automated Major Depressive Disorder (MDD) screening pipeline using 19-channel resting-state EEG.

## Notebook Execution Order

| Step | Notebook | Description |
|---|---|---|
| 1 | `Step_1_Dataset_Download_and_Inspection.ipynb` | EDF format overview, subject counts, raw 10-20 electrode signals |
| 2 | `Step_2_Preprocessing_and_Filtering.ipynb` | 0.5-45 Hz bandpass, 50 Hz notch, 4-sec overlapping epochs, 250 uV artifact rejection |
| 3 | `Step_3_Feature_Extraction.ipynb` | Welch PSD, 5 EEG frequency bands, Differential Entropy, Frontal Alpha Asymmetry (FAA) |
| 4 | `Step_4_Model_Training_and_Evaluation.ipynb` | Subject-wise 5-fold `StratifiedGroupKFold` CV (SVM RBF 94.83%, 100% sensitivity, AUC 0.970) |
| 5 | `Step_5_Brain_Topomaps.ipynb` | Grand average 2D scalp topographic maps (MDD vs Healthy) |
| 6 | `Step_6_Clinical_Inference_Demo.ipynb` | End-to-end patient prediction, severity grading, probability timeline |

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

Update `DATASET_DIR` in the notebooks to point to your local Mumtaz `.edf` dataset folder before running.
