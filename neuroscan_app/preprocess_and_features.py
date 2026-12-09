"""
Step 2: Preprocessing and Feature Extraction Pipeline
Dataset: Mumtaz EEG Depression Dataset (EDF format)
Author: Antigravity

Pipeline:
1. Load 19-channel standard 10-20 EEG.
2. Standardize channel names (remove '-LE' reference suffixes).
3. Bandpass filter (0.5 - 45 Hz) & Notch filter (50 Hz).
4. Epoching: 4-second windows, 50% overlap (2-second step).
5. Artifact rejection: remove corrupted epochs (peak-to-peak > 200 uV).
6. Feature Extraction per epoch:
   - Relative Band Power: Delta (0.5-4 Hz), Theta (4-8 Hz), Alpha (8-13 Hz),
     Beta (13-30 Hz), Gamma (30-45 Hz).
   - Differential Entropy (DE) across all 5 bands.
   - Frontal Alpha Asymmetry (FAA): ln(Alpha_F4) - ln(Alpha_F3).
   - Parietal Alpha Asymmetry (PAA): ln(Alpha_P4) - ln(Alpha_P3).
7. Save structured feature dataset with subject IDs for Group-KFold CV.
"""

import os
import re
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

# Auto-detect dataset directory
POSSIBLE_DIRS = [
    r"C:\Users\abhin\Downloads\dataset",
    r"C:\Users\abhin\Downloads\archive (1)",
]
DATASET_DIR = next((d for d in POSSIBLE_DIRS if os.path.exists(d)), r"C:\Users\abhin\Downloads\dataset")

# 19 Standard Scalp Electrodes in 10-20 System
STANDARD_19_CHANNELS = [
    'Fp1', 'F3', 'C3', 'P3', 'O1', 'F7', 'T3', 'T5', 'Fz',
    'Fp2', 'F4', 'C4', 'P4', 'O2', 'F8', 'T4', 'T6', 'Cz', 'Pz'
]

# Frequency bands (Hz)
BANDS = {
    'delta': (0.5, 4.0),
    'theta': (4.0, 8.0),
    'alpha': (8.0, 13.0),
    'beta':  (13.0, 30.0),
    'gamma': (30.0, 45.0)
}

def clean_channel_name(ch):
    """Normalizes 'EEG F3-LE' -> 'F3'"""
    ch_clean = ch.replace('EEG ', '').replace('-LE', '').replace('-A1', '').replace('-A2', '').strip()
    return ch_clean

def parse_filename(filename):
    """
    Extracts subject_id, group (MDD vs Healthy), and condition (EC/EO/TASK).
    Examples:
      'MDD S1 EC.edf'      -> subject='MDD_S1', label=1, condition='EC'
      'H S1 EC.edf'        -> subject='H_S1', label=0, condition='EC'
      '6921143_H S15 EO.edf' -> subject='H_S15', label=0, condition='EO'
    """
    fn = filename.upper()
    
    # Determine condition
    if 'EC' in fn:
        cond = 'EC'
    elif 'EO' in fn:
        cond = 'EO'
    elif 'TASK' in fn:
        cond = 'TASK'
    else:
        cond = 'UNKNOWN'
        
    # Determine label and subject
    if 'MDD' in fn:
        label = 1 # MDD
        match = re.search(r'MDD\s*S(\d+)', fn)
        s_num = match.group(1) if match else '0'
        subject_id = f"MDD_S{s_num}"
    else:
        label = 0 # Healthy
        match = re.search(r'H\s*S(\d+)', fn)
        s_num = match.group(1) if match else '0'
        subject_id = f"H_S{s_num}"
        
    return subject_id, label, cond

def extract_epoch_features(epoch_data, sfreq, channel_names):
    """
    Extracts PSD band powers, relative powers, DE, and asymmetry indices from one epoch.
    epoch_data: shape (19, n_samples)
    """
    features = {}
    band_powers = {band: {} for band in BANDS}
    
    # Compute Welch's PSD for all 19 channels
    # nperseg = 256 points (1.0 sec window at 256 Hz) gives 1 Hz resolution
    freqs, psd = welch(epoch_data, fs=sfreq, nperseg=int(sfreq), axis=-1)
    
    # Total power across 0.5 - 45 Hz for relative power normalization
    total_mask = (freqs >= 0.5) & (freqs <= 45.0)
    total_power_per_ch = np.sum(psd[:, total_mask], axis=-1) + 1e-12
    
    for band_name, (low, high) in BANDS.items():
        band_mask = (freqs >= low) & (freqs < high)
        abs_power = np.sum(psd[:, band_mask], axis=-1) # shape (19,)
        rel_power = abs_power / total_power_per_ch
        
        for ch_idx, ch in enumerate(channel_names):
            features[f"{ch}_{band_name}_rel"] = float(rel_power[ch_idx])
            features[f"{ch}_{band_name}_abs"] = float(abs_power[ch_idx])
            # Differential Entropy approximation for Gaussian process: 0.5 * ln(2 * pi * e * power)
            features[f"{ch}_{band_name}_de"] = float(0.5 * np.log(2 * np.pi * np.e * (abs_power[ch_idx] + 1e-12)))
            band_powers[band_name][ch] = abs_power[ch_idx]
            
    # Asymmetry Features
    # Frontal Alpha Asymmetry: ln(F4) - ln(F3)
    if 'F4' in band_powers['alpha'] and 'F3' in band_powers['alpha']:
        features['FAA'] = float(np.log(band_powers['alpha']['F4'] + 1e-12) - np.log(band_powers['alpha']['F3'] + 1e-12))
        
    # Frontopolar Alpha Asymmetry: ln(Fp2) - ln(Fp1)
    if 'Fp2' in band_powers['alpha'] and 'Fp1' in band_powers['alpha']:
        features['FPAA'] = float(np.log(band_powers['alpha']['Fp2'] + 1e-12) - np.log(band_powers['alpha']['Fp1'] + 1e-12))
        
    # Parietal Alpha Asymmetry: ln(P4) - ln(P3)
    if 'P4' in band_powers['alpha'] and 'P3' in band_powers['alpha']:
        features['PAA'] = float(np.log(band_powers['alpha']['P4'] + 1e-12) - np.log(band_powers['alpha']['P3'] + 1e-12))
        
    # Frontal Theta Asymmetry: ln(Theta_F4) - ln(Theta_F3)
    if 'F4' in band_powers['theta'] and 'F3' in band_powers['theta']:
        features['FTA'] = float(np.log(band_powers['theta']['F4'] + 1e-12) - np.log(band_powers['theta']['F3'] + 1e-12))
        
    return features

def process_single_file(file_path, epoch_len_sec=4.0, step_sec=2.0, max_ptp_uV=250.0):
    """
    Loads, filters, epochs, and extracts features for a single subject recording.
    """
    subject_id, label, cond = parse_filename(os.path.basename(file_path))
    
    # Load raw EDF
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose='ERROR')
    
    # Map raw channel names to standard 19
    name_map = {}
    for ch in raw.ch_names:
        clean = clean_channel_name(ch)
        if clean in STANDARD_19_CHANNELS:
            name_map[ch] = clean
            
    # Check if all 19 channels are present
    if len(name_map) < len(STANDARD_19_CHANNELS):
        # Missing some channels, skip or handle
        return None
        
    raw.rename_channels(name_map)
    raw.pick(STANDARD_19_CHANNELS)
    
    # Preprocessing Filters
    # 0.5 - 45 Hz Bandpass (Zero-phase IIR/FIR)
    raw.filter(l_freq=0.5, h_freq=45.0, fir_design='firwin', verbose='ERROR')
    # 50 Hz Notch filter for powerline hum
    raw.notch_filter(freqs=50.0, fir_design='firwin', verbose='ERROR')
    
    sfreq = raw.info['sfreq']
    data = raw.get_data() * 1e6 # convert to microvolts (\muV)
    n_samples = data.shape[1]
    
    epoch_samples = int(epoch_len_sec * sfreq)
    step_samples = int(step_sec * sfreq)
    
    records = []
    epoch_idx = 0
    
    for start in range(0, n_samples - epoch_samples + 1, step_samples):
        epoch = data[:, start:start + epoch_samples]
        
        # Artifact rejection: peak-to-peak amplitude check
        ptp = np.ptp(epoch, axis=-1)
        if np.max(ptp) > max_ptp_uV:
            continue # reject artifact-contaminated epoch
            
        feat = extract_epoch_features(epoch, sfreq, STANDARD_19_CHANNELS)
        feat['subject_id'] = subject_id
        feat['label'] = label
        feat['condition'] = cond
        feat['epoch_idx'] = epoch_idx
        
        records.append(feat)
        epoch_idx += 1
        
    return records

def process_all_files(condition_filter='EC', max_subjects=None):
    """
    Batch processes all subjects for the given condition (default: Eyes Closed).
    """
    files = [os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR) if f.endswith('.edf')]
    
    # Filter for condition
    target_files = []
    for f in sorted(files):
        _, _, cond = parse_filename(os.path.basename(f))
        if cond == condition_filter:
            target_files.append(f)
            
    if max_subjects:
        target_files = target_files[:max_subjects]
        
    print(f"Total '{condition_filter}' files to process: {len(target_files)}")
    
    all_records = []
    successful_subjects = 0
    
    for idx, fpath in enumerate(target_files, 1):
        fname = os.path.basename(fpath)
        try:
            records = process_single_file(fpath)
            if records:
                all_records.extend(records)
                successful_subjects += 1
                subj, lbl, _ = parse_filename(fname)
                grp = "MDD" if lbl == 1 else "Healthy"
                print(f"[{idx}/{len(target_files)}] Processed {subj} ({grp}) -> {len(records)} clean epochs")
            else:
                print(f"[{idx}/{len(target_files)}] Skipped {fname} (missing channels)")
        except Exception as e:
            print(f"[{idx}/{len(target_files)}] Error processing {fname}: {e}")
            
    df = pd.DataFrame(all_records)
    print(f"\nProcessing Summary:")
    print(f"- Successfully processed subjects: {successful_subjects}")
    print(f"- Total valid epochs extracted   : {len(df)}")
    if len(df) > 0:
        print(f"- MDD epochs                     : {sum(df['label'] == 1)}")
        print(f"- Healthy epochs                 : {sum(df['label'] == 0)}")
        print(f"- Number of features per epoch   : {df.shape[1] - 4}")
        
        output_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"eeg_features_{condition_filter.lower()}.csv")
        df.to_csv(output_csv, index=False)
        print(f"Saved feature dataset to: {output_csv}")
        
    return df

if __name__ == "__main__":
    print("Starting EEG Preprocessing & Feature Extraction (Eyes Closed Condition)...")
    process_all_files(condition_filter='EC')
