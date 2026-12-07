import numpy as np
import pandas as pd
import mne
from pathlib import Path

mne.set_log_level("WARNING")

# Change to your dataset folder once the download finishes
ROOT = Path(r"D:\Depression detection using eeg signals\data\ds003478")

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}

labels = pd.read_csv("labels.csv")
rows = []

for _, r in labels.iterrows():
    sub = r["participant_id"]
    for run in ["01", "02"]:
        f = ROOT / sub / "eeg" / f"{sub}_task-Rest_run-{run}_eeg.set"
        fdt = f.with_suffix(".fdt")
        if not f.exists() or (fdt.exists() is False and f.stat().st_size < 1e6):
            continue
        try:
            raw = mne.io.read_raw_eeglab(f, preload=True)
            raw.pick(picks="eeg")
            raw.filter(1.0, 45.0)
            raw.resample(250)
            raw.set_eeg_reference("average")

            epochs = mne.make_fixed_length_epochs(raw, duration=4.0,
                                                  preload=True)
            # drop very noisy epochs (peak-to-peak above 200 microvolts)
            epochs.drop_bad(reject=dict(eeg=200e-6))
            if len(epochs) < 10:
                print(sub, run, "too few clean epochs, skipped")
                continue

            psd = epochs.compute_psd(method="welch", fmin=1, fmax=45)
            data, freqs = psd.get_data(return_freqs=True)  # epochs x ch x freq
            data = data.mean(axis=0)                       # ch x freq
            chs = psd.ch_names

            feat = {"participant_id": sub, "run": run,
                    "n_epochs": len(epochs), "label": r["label"]}
            alpha = {}
            for b, (lo, hi) in BANDS.items():
                m = (freqs >= lo) & (freqs < hi)
                power = np.log10(data[:, m].mean(axis=1))
                for ch, p in zip(chs, power):
                    feat[f"{b}_{ch}"] = p
                if b == "alpha":
                    alpha = dict(zip(chs, power))

            # frontal alpha asymmetry: log(right) - log(left)
            for left, right in [("F3", "F4"), ("F7", "F8"), ("Fp1", "Fp2")]:
                if left in alpha and right in alpha:
                    feat[f"FAA_{right}_{left}"] = alpha[right] - alpha[left]

            rows.append(feat)
            print("done", sub, run, len(epochs), "epochs")
        except Exception as e:
            print("ERROR", sub, run, e)

pd.DataFrame(rows).to_csv("features.csv", index=False)
print("Saved features.csv with", len(rows), "rows")