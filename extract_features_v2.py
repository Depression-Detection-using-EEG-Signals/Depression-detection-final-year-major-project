import numpy as np
import pandas as pd
import mne
from pathlib import Path

mne.set_log_level("ERROR")

ROOT = Path(r"D:\Depression detection using eeg signals\data\ds003478")
OUT = "features_v2.csv"
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}

labels = pd.read_csv("labels.csv")

# resume support: keep rows already computed
if Path(OUT).exists():
    rows = pd.read_csv(OUT).to_dict("records")
else:
    rows = []
done = {(r["participant_id"], str(r["run"]).zfill(2)) for r in rows}


def fix_bad_channels(raw):
    sd = raw.get_data().std(axis=1)
    med = np.median(sd)
    mad = np.median(np.abs(sd - med)) + 1e-12
    z = (sd - med) / (1.4826 * mad)
    bad = [raw.ch_names[i] for i in range(len(sd)) if z[i] > 4 or sd[i] < 1e-7]
    if not bad:
        return 0
    raw.info["bads"] = bad
    try:
        raw.interpolate_bads(reset_bads=True)
    except Exception:
        try:
            raw.set_montage("standard_1020", match_case=False,
                            on_missing="ignore")
            raw.interpolate_bads(reset_bads=True)
        except Exception:
            raw.info["bads"] = []
            return -1   # could not interpolate
    return len(bad)


for _, r in labels.iterrows():
    sub = r["participant_id"]
    for run in ["01", "02"]:
        if (sub, run) in done:
            continue
        f = ROOT / sub / "eeg" / f"{sub}_task-Rest_run-{run}_eeg.set"
        if not f.exists():
            continue
        try:
            raw = mne.io.read_raw_eeglab(f, preload=True, verbose="ERROR")
            raw.pick(picks="eeg")
            raw.filter(1.0, 45.0)
            raw.resample(250)
            n_bad = fix_bad_channels(raw)
            raw.set_eeg_reference("average")

            epochs = mne.make_fixed_length_epochs(
                raw, duration=4.0, preload=True, reject_by_annotation=False)
            n_total = len(epochs)

            # data-driven epoch rejection
            data = epochs.get_data()
            ptp = (data.max(-1) - data.min(-1)).max(axis=1)  # worst channel
            thr = np.clip(np.median(ptp) * 2.5, 150e-6, 400e-6)
            keep = np.where(ptp < thr)[0]
            epochs = epochs[keep]

            if len(epochs) < 8:
                print(sub, run, f"skipped: {len(epochs)}/{n_total} clean")
                continue

            psd = epochs.compute_psd(method="welch", fmin=1, fmax=45)
            d, freqs = psd.get_data(return_freqs=True)
            d = d.mean(axis=0)
            chs = psd.ch_names

            feat = {"participant_id": sub, "run": run,
                    "n_epochs": len(epochs), "label": r["label"]}
            alpha = {}
            for b, (lo, hi) in BANDS.items():
                m = (freqs >= lo) & (freqs < hi)
                power = np.log10(d[:, m].mean(axis=1))
                for ch, p in zip(chs, power):
                    feat[f"{b}_{ch}"] = p
                if b == "alpha":
                    alpha = dict(zip(chs, power))
            for left, right in [("F3", "F4"), ("F7", "F8"), ("Fp1", "Fp2")]:
                if left in alpha and right in alpha:
                    feat[f"FAA_{right}_{left}"] = alpha[right] - alpha[left]

            rows.append(feat)
            pd.DataFrame(rows).to_csv(OUT, index=False)   # save as we go
            print("done", sub, run, f"{len(epochs)}/{n_total} epochs",
                  f"bad_ch={n_bad}")
        except Exception as e:
            print("ERROR", sub, run, e)

print("Saved", OUT, "with", len(rows), "rows")