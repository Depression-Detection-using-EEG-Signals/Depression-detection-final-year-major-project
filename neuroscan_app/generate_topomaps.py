"""
Generates 2D Scalp Topographic Maps (Topomaps)
Comparing Healthy Controls vs. MDD Patients across 19 standard 10-20 channels.
Author: Antigravity
"""

import os
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FEATURES_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eeg_features_ec.csv")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

STANDARD_19_CHANNELS = [
    'Fp1', 'F3', 'C3', 'P3', 'O1', 'F7', 'T3', 'T5', 'Fz',
    'Fp2', 'F4', 'C4', 'P4', 'O2', 'F8', 'T4', 'T6', 'Cz', 'Pz'
]

def main():
    print("Loading feature dataset for topographic scalp mapping...")
    df = pd.read_csv(FEATURES_CSV)
    
    # Standard 10-20 montage
    montage = mne.channels.make_standard_montage('standard_1020')
    info = mne.create_info(ch_names=STANDARD_19_CHANNELS, sfreq=256.0, ch_types='eeg')
    info.set_montage(montage)
    
    bands = ['theta', 'alpha', 'beta']
    band_titles = ['Theta (4-8 Hz)', 'Alpha (8-13 Hz)', 'Beta (13-30 Hz)']
    
    fig, axes = plt.subplots(3, 3, figsize=(13, 11))
    
    # Group by label
    mdd_df = df[df['label'] == 1]
    hc_df = df[df['label'] == 0]
    
    for row_idx, (band, title) in enumerate(zip(bands, band_titles)):
        # Compute mean relative power per channel across all epochs
        mdd_powers = [mdd_df[f"{ch}_{band}_rel"].mean() for ch in STANDARD_19_CHANNELS]
        hc_powers = [hc_df[f"{ch}_{band}_rel"].mean() for ch in STANDARD_19_CHANNELS]
        diff_powers = np.array(mdd_powers) - np.array(hc_powers)
        
        # Color scale limits
        vmin = min(min(mdd_powers), min(hc_powers))
        vmax = max(max(mdd_powers), max(hc_powers))
        
        # Plot Healthy Control
        im0, _ = mne.viz.plot_topomap(hc_powers, info, axes=axes[row_idx, 0], show=False, vlim=(vmin, vmax), cmap='RdYlBu_r')
        axes[row_idx, 0].set_title(f"Healthy: {title}", fontsize=11, fontweight='bold', color='#2e6da4')
        plt.colorbar(im0, ax=axes[row_idx, 0], fraction=0.046, pad=0.04)
        
        # Plot MDD Patient
        im1, _ = mne.viz.plot_topomap(mdd_powers, info, axes=axes[row_idx, 1], show=False, vlim=(vmin, vmax), cmap='RdYlBu_r')
        axes[row_idx, 1].set_title(f"MDD: {title}", fontsize=11, fontweight='bold', color='#d9534f')
        plt.colorbar(im1, ax=axes[row_idx, 1], fraction=0.046, pad=0.04)
        
        # Plot Difference (MDD - Healthy)
        max_abs_diff = max(abs(diff_powers.min()), abs(diff_powers.max()))
        im2, _ = mne.viz.plot_topomap(diff_powers, info, axes=axes[row_idx, 2], show=False, vlim=(-max_abs_diff, max_abs_diff), cmap='bwr')
        axes[row_idx, 2].set_title(f"\u0394 (MDD - Healthy): {title}", fontsize=11, fontweight='bold', color='#555555')
        plt.colorbar(im2, ax=axes[row_idx, 2], fraction=0.046, pad=0.04)

    plt.suptitle("Grand Average 2D Scalp Topographic Maps (Mumtaz EEG Dataset)\nHealthy Controls vs. Major Depressive Disorder Patients", fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    topomap_path = os.path.join(OUTPUT_DIR, "brain_topomap_comparison.png")
    plt.savefig(topomap_path, dpi=150)
    plt.close()
    print(f"Topographic scalp maps generated successfully -> {topomap_path}")

if __name__ == "__main__":
    main()
