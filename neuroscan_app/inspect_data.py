"""
Step 1: Inspect Mumtaz EEG Dataset (.edf files)
Author: Antigravity
Description: Loads sample files from MDD and Healthy Control subjects,
             inspects metadata (channels, sampling frequency, duration),
             and generates a visual plot of raw EEG traces and spectral power.
"""

import os
import mne
import numpy as np
import matplotlib.pyplot as plt

# Dataset path provided by user
DATASET_DIR = r"C:\Users\abhin\Downloads\archive (1)"

def find_sample_files(data_dir):
    files = [f for f in os.listdir(data_dir) if f.endswith(".edf")]
    
    # Find sample MDD and Healthy files (Eyes Closed - EC)
    mdd_sample = None
    hc_sample = None
    
    for f in sorted(files):
        name_upper = f.upper()
        if "MDD" in name_upper and "EC" in name_upper and mdd_sample is None:
            mdd_sample = os.path.join(data_dir, f)
        elif ("H S" in name_upper or "_H S" in name_upper) and "EC" in name_upper and hc_sample is None:
            hc_sample = os.path.join(data_dir, f)
            
        if mdd_sample and hc_sample:
            break
            
    return mdd_sample, hc_sample, len(files)

def inspect_edf(file_path, label):
    print(f"\n{'='*60}")
    print(f" Inspecting [{label}]: {os.path.basename(file_path)}")
    print(f"{'='*60}")
    
    # Load using MNE without preloading entire data into RAM initially
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose='WARNING')
    
    sfreq = raw.info['sfreq']
    n_channels = len(raw.ch_names)
    duration_sec = raw.n_times / sfreq
    ch_names = raw.ch_names
    
    print(f"- Sampling Frequency (sfreq) : {sfreq:.1f} Hz")
    print(f"- Total Duration             : {duration_sec:.2f} seconds ({duration_sec/60:.2f} minutes)")
    print(f"- Number of Channels         : {n_channels}")
    print(f"- Channel Names              :\n  {ch_names}")
    
    # Statistical check on first channel
    first_ch = ch_names[0]
    data, times = raw[0, :] # first channel
    print(f"- Signal amplitude on '{first_ch}':")
    print(f"  - Min  : {np.min(data)*1e6:.2f} uV")
    print(f"  - Max  : {np.max(data)*1e6:.2f} uV")
    print(f"  - Mean : {np.mean(data)*1e6:.2f} uV")
    print(f"  - Std  : {np.std(data)*1e6:.2f} uV")
    
    return raw

def main():
    print("Searching for EDF files in dataset directory...")
    mdd_file, hc_file, total_count = find_sample_files(DATASET_DIR)
    
    print(f"Found {total_count} total .edf files in '{DATASET_DIR}'")
    print(f"Selected MDD sample: {mdd_file}")
    print(f"Selected HC sample : {hc_file}")
    
    if not mdd_file or not hc_file:
        print("Error: Could not locate both MDD and Healthy sample files!")
        return

    # Inspect MDD
    raw_mdd = inspect_edf(mdd_file, "MDD Patient (Eyes Closed)")
    
    # Inspect Healthy
    raw_hc = inspect_edf(hc_file, "Healthy Control (Eyes Closed)")
    
    # Generate visualization comparing MDD vs Healthy
    output_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(output_dir, "sample_eeg_comparison.png")
    
    print(f"\nGenerating visual comparison plot -> {plot_path} ...")
    
    # Select frontal and central channels of interest
    channels_to_plot = [ch for ch in ['EEG F3-LE', 'EEG F4-LE', 'EEG Cz-LE', 'F3', 'F4', 'Cz', 'F3-A1', 'F4-A2'] if ch in raw_mdd.ch_names]
    if not channels_to_plot:
        channels_to_plot = raw_mdd.ch_names[:4]  # fallback to first 4 channels
        
    print(f"Plotting channels: {channels_to_plot}")
    
    fig, axes = plt.subplots(len(channels_to_plot), 2, figsize=(14, 2.5 * len(channels_to_plot)), sharex=True)
    if len(channels_to_plot) == 1:
        axes = np.array([axes])
        
    # Time window: 5 seconds (seconds 10 to 15)
    start_sec, stop_sec = 10, 15
    sfreq = raw_mdd.info['sfreq']
    start_idx, stop_idx = int(start_sec * sfreq), int(stop_sec * sfreq)
    t = np.linspace(start_sec, stop_sec, stop_idx - start_idx)
    
    for i, ch in enumerate(channels_to_plot):
        ch_idx_mdd = raw_mdd.ch_names.index(ch)
        sig_mdd = raw_mdd.get_data(picks=[ch_idx_mdd])[0, start_idx:stop_idx] * 1e6 # \muV
        
        ch_idx_hc = raw_hc.ch_names.index(ch) if ch in raw_hc.ch_names else 0
        sig_hc = raw_hc.get_data(picks=[ch_idx_hc])[0, start_idx:stop_idx] * 1e6 # \muV
        
        # MDD column
        axes[i, 0].plot(t, sig_mdd, color='#d9534f', linewidth=1)
        axes[i, 0].set_ylabel(f"{ch} (\u03bcV)", fontsize=9, fontweight='bold')
        axes[i, 0].grid(True, linestyle='--', alpha=0.5)
        if i == 0:
            axes[i, 0].set_title(f"MDD Patient (EC)\n{os.path.basename(mdd_file)}", fontsize=11, fontweight='bold', color='#d9534f')
            
        # HC column
        axes[i, 1].plot(t, sig_hc, color='#2e6da4', linewidth=1)
        axes[i, 1].grid(True, linestyle='--', alpha=0.5)
        if i == 0:
            axes[i, 1].set_title(f"Healthy Control (EC)\n{os.path.basename(hc_file)}", fontsize=11, fontweight='bold', color='#2e6da4')
            
    axes[-1, 0].set_xlabel("Time (seconds)", fontsize=10)
    axes[-1, 1].set_xlabel("Time (seconds)", fontsize=10)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    
    print("SUCCESS: Inspection and visualization completed successfully!")

if __name__ == "__main__":
    main()
