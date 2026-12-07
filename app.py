import re
import tempfile
from pathlib import Path

import altair as alt
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)

mne.set_log_level("ERROR")
st.set_page_config(page_title="NeuroDetect | EEG-Based Depression Screening",
                   page_icon="🧠", layout="wide")

# ------------------------------------------------------------------ config
ROOT = Path(r"D:\Depression detection using eeg signals\data\ds003478")

CARD, EDGE, TXT, MUTED = "#0d1733", "#1d2c5e", "#e8ecff", "#9aa7d6"
ACCENT, CYAN, RED, GREEN, AMBER = "#6d4bff", "#22d3ee", "#ff5c7a", "#4ade80", "#fbbf24"
BANDS = {"delta": (1, 4, "#3b9cff"), "theta": (4, 8, "#4ade80"),
         "alpha": (8, 13, "#a855f7"), "beta": (13, 30, "#fb923c"),
         "gamma": (30, 45, "#f472b6")}
BAND_NAMES = list(BANDS)
BAND_OPTIONS = {"Broadband (1–45 Hz)": "broadband"}
for _b, (_lo, _hi, _c) in BANDS.items():
    BAND_OPTIONS[f"{_b.title()} Band ({_lo}–{_hi} Hz)"] = _b

# Repeated 5x5 subject-wise CV results (from train.py)
CV = pd.DataFrame([
    ["Logistic Regression", .73, .79, .63, .62, .80],
    ["SVM (RBF)", .71, .75, .58, .54, .80],
    ["Random Forest", .72, .79, .61, .58, .81],
    ["XGBoost", .70, .79, .57, .55, .79]],
    columns=["Model", "Accuracy", "AUC", "F1", "Sensitivity", "Specificity"])

st.markdown(f"""
<style>
.stApp {{background: radial-gradient(1300px 520px at 72% -8%, #12287a 0%, #060d24 58%);}}
header[data-testid="stHeader"] {{background: transparent;}}
.block-container {{padding-top: 1rem; max-width: 1450px;}}
h1,h2,h3,h4,h5,p,li,label,span {{color: {TXT};}}
[data-testid="stVerticalBlockBorderWrapper"] {{background: {CARD};
    border: 1px solid {EDGE}; border-radius: 18px;}}
div.stButton > button {{width: 100%; border-radius: 12px; font-weight: 700;
    border: 0; padding: .65rem 1rem;}}
div.stButton > button[kind="primary"] {{background: linear-gradient(90deg,#6d4bff,#2b8cff);
    color: white;}}
.brand {{display:flex; align-items:center; gap:14px; margin-bottom:6px;}}
.brand .logo {{font-size:2.4rem;}}
.brand .name {{font-size:1.9rem; font-weight:800; color:{TXT};}}
.brand .name b {{color:{CYAN};}}
.brand .tag {{font-size:.9rem; color:{MUTED};}}
.hero {{display:flex; flex-wrap:wrap; gap:10px; align-items:center;
        padding: 14px 8px 10px 8px;}}
.hero .l {{flex: 1.2 1 380px;}}
.hero .r {{flex: 1 1 340px; text-align:center;}}
.hero h1 {{font-size:2.8rem; line-height:1.12; margin:0 0 10px 0;}}
.hero h1 b {{color:{CYAN};}}
.hero p {{font-size:1.1rem; color:{MUTED};}}
.brain {{font-size:5.5rem; filter: drop-shadow(0 0 24px #6d4bff);}}
.warn {{background:#2b2209; border-left:6px solid {AMBER}; padding:10px 16px;
        border-radius:10px; color:#ffe9a8; font-size:.92rem;}}
.alert {{background:#2a0f1c; border-left:6px solid {RED}; padding:12px 16px;
        border-radius:10px; color:#ffd1da;}}
.stat {{background:{CARD}; border:1px solid {EDGE}; border-radius:16px; padding:14px 16px;}}
.stat .k {{font-size:.75rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.05em;}}
.stat .v {{font-size:1.8rem; font-weight:800;}}
.stat .s {{font-size:.78rem; color:{MUTED};}}
.result {{border-radius:14px; padding:14px 16px; text-align:center;}}
.result .t {{font-size:1.7rem; font-weight:800;}}
.result .p {{font-size:1.1rem; margin-top:2px;}}
.msg {{border:1px solid; border-radius:12px; padding:10px 14px; margin-top:10px;
       font-size:.9rem; text-align:left;}}
.step {{border-radius:16px; padding:14px 12px; color:white; text-align:center;
        flex: 1 1 120px;}}
.step b {{display:block;}} .step span {{font-size:.78rem; opacity:.95;}}
.flow {{display:flex; flex-wrap:wrap; gap:8px; align-items:stretch;}}
.arrow {{align-self:center; font-size:1.3rem; color:{CYAN};}}
.chk {{margin:4px 0; font-size:.98rem;}}
</style>
""", unsafe_allow_html=True)


def stat(k, v, color=TXT, s=""):
    sub = f'<div class="s">{s}</div>' if s else ""
    return (f'<div class="stat"><div class="k">{k}</div>'
            f'<div class="v" style="color:{color}">{v}</div>{sub}</div>')


def dk(c):
    return (c.configure(background="transparent")
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#16255a",
                            domainColor=EDGE, tickColor=EDGE)
            .configure_view(strokeWidth=0)
            .configure_legend(labelColor=TXT, titleColor=MUTED)
            .configure_header(labelColor=TXT, titleColor=TXT))


def show(c):
    st.altair_chart(dk(c), theme=None, width="stretch")


def flow(steps):
    html = '<div class="flow">'
    for i, (t, s, col) in enumerate(steps):
        html += f'<div class="step" style="background:{col}"><b>{t}</b><span>{s}</span></div>'
        if i < len(steps) - 1:
            html += '<div class="arrow">➜</div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


def wave_svg():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 520, 260)
    out = []
    for i, (col, amp, f) in enumerate([("#22d3ee", 22, .11), ("#3b82f6", 18, .15),
                                       ("#a855f7", 20, .09)]):
        y = (45 + i * 70 + amp * np.sin(x * f) * (0.6 + 0.4 * np.sin(x * .02 + i))
             + rng.normal(0, amp * .25, x.size))
        pts = " ".join(f"{a:.0f},{b:.1f}" for a, b in zip(x, y))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" '
                   f'stroke-width="2" opacity=".9"/>')
    return ('<svg viewBox="0 0 520 230" xmlns="http://www.w3.org/2000/svg" width="100%">'
            + "".join(out) + "</svg>")


# ------------------------------------------------------------------ model
@st.cache_resource
def load_bundle():
    return joblib.load("model.pkl")


B = load_bundle()
model, cols, med, oof, feats = (B["model"], B["cols"], B["median"],
                                B["oof"], B["feats"])
N_CH = len([c for c in cols if c.startswith("delta_")])


def explain(feat_row):
    x = pd.DataFrame([feat_row]).reindex(columns=cols)
    missing = int(x.isna().sum().sum())
    x = x.fillna(med)
    contrib = model[-1].coef_[0] * model[0].transform(x)[0]
    top = pd.Series(contrib, index=cols).sort_values(key=abs, ascending=False).head(8)
    return float(model.predict_proba(x)[0, 1]), top, missing


# ==== CORE START (signal processing)
def clean_names(raw):
    mapping, used = {}, set()
    for ch in raw.ch_names:
        n = re.sub(r"^EEG[\s_\-]*", "", ch.upper().strip())
        n = re.sub(r"[\s_\-]*(REF|LE|AV)$", "", n)
        if not n or n in used:
            n = ch
        used.add(n)
        mapping[ch] = n
    try:
        raw.rename_channels(mapping)
    except Exception:
        pass


def analyse(raw):
    clean_names(raw)
    raw.pick(picks="eeg")
    if raw.times[-1] > 300:
        raw.crop(tmax=300)
    raw.filter(1.0, 45.0, verbose=False)
    raw.resample(250)
    raw.set_eeg_reference("average", verbose=False)
    ep = mne.make_fixed_length_epochs(raw, duration=4.0, preload=True,
                                      reject_by_annotation=False)
    n_total = len(ep)
    data = ep.get_data()
    ptp = (data.max(-1) - data.min(-1)).max(axis=1)
    thr = np.clip(np.median(ptp) * 2.5, 150e-6, 400e-6)
    ep = ep[np.where(ptp < thr)[0]]
    if len(ep) < 8:
        raise ValueError(f"Too few clean 4-second segments ({len(ep)} of {n_total}). "
                         "The recording is too noisy or too short.")
    psd = ep.compute_psd(method="welch", fmin=1, fmax=45)
    d, fr = psd.get_data(return_freqs=True)
    d = d.mean(axis=0)
    chs = list(psd.ch_names)
    feat, alpha = {}, {}
    for b, (lo, hi, _) in BANDS.items():
        m = (fr >= lo) & (fr < hi)
        p = np.log10(d[:, m].mean(axis=1))
        for ch, v in zip(chs, p):
            feat[f"{b}_{ch}"] = v
        if b == "alpha":
            alpha = dict(zip(chs, p))
    for l, r in [("F3", "F4"), ("F7", "F8"), ("FP1", "FP2")]:
        if l in alpha and r in alpha:
            feat[f"FAA_{r}_{l}"] = alpha[r] - alpha[l]
    tot = d.sum(axis=1).mean()
    rel = {b: 100 * d[:, (fr >= lo) & (fr < hi)].sum(axis=1).mean() / tot
           for b, (lo, hi, _) in BANDS.items()}
    return dict(raw=raw, feat=feat, chs=chs, d=d, fr=fr, rel=rel,
                n_ok=len(ep), n_all=n_total)


def band_values(res, key):
    d, fr = res["d"], res["fr"]
    if key == "broadband":
        return np.log10(d.mean(axis=1))
    lo, hi = BANDS[key][:2]
    m = (fr >= lo) & (fr < hi)
    return np.log10(d[:, m].mean(axis=1))


def topomap_fig(chs, values):
    mont = mne.channels.make_standard_montage("standard_1005")
    look = {n.upper(): n for n in mont.ch_names}
    keep = [(i, look[c]) for i, c in enumerate(chs) if c in look]
    if len(keep) < 8:
        return None
    info = mne.create_info([k[1] for k in keep], 250.0, "eeg")
    info.set_montage(mont)
    vals = np.array([values[i] for i, _ in keep])
    fig, ax = plt.subplots(figsize=(3.7, 3.4))
    fig.patch.set_alpha(0)
    out = mne.viz.plot_topomap(vals, info, axes=ax, cmap="jet", show=False, contours=0)
    im = out[0] if isinstance(out, tuple) else out
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04)
    cb.set_label("log power", color="white")
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb.ax.get_yticklabels(), color="white")
    return fig


def signal_segment(raw, ch, key):
    dur = float(raw.times[-1])
    t0 = float(max(0.0, min(10.0, dur - 12.0)))
    seg = raw.copy().crop(tmin=t0, tmax=min(dur, t0 + 12.0))
    if key != "broadband":
        lo, hi = BANDS[key][:2]
        seg.filter(lo, hi, verbose=False)
    x = seg.get_data(picks=[ch])[0] * 1e6
    t = seg.times
    m = (t >= 1.0) & (t <= min(6.0, t[-1]))
    return pd.DataFrame({"Time (s)": t[m] - t[m][0],
                         "Amplitude (µV)": x[m] - x[m].mean()})
# ==== CORE END


def load_raw(files):
    with tempfile.TemporaryDirectory() as td:
        for f in files:
            (Path(td) / f.name).write_bytes(f.getbuffer())
        sets = list(Path(td).glob("*.set"))
        edfs = list(Path(td).glob("*.edf"))
        fifs = list(Path(td).glob("*.fif"))
        if sets:
            return mne.io.read_raw_eeglab(sets[0], preload=True)
        if edfs:
            return mne.io.read_raw_edf(edfs[0], preload=True)
        if fifs:
            return mne.io.read_raw_fif(fifs[0], preload=True)
    raise ValueError("Please upload a .set + .fdt pair (EEGLAB), an .edf or a .fif file.")


# ------------------------------------------------------------------ tabs
def tab_home():
    st.markdown(f"""
    <div class="hero">
      <div class="l">
        <h1>Depression Detection<br>Using <b>EEG Signals</b></h1>
        <p>Analyse resting-state brain activity and see how it relates to a
        depression-questionnaire score, using machine learning.</p>
      </div>
      <div class="r"><div class="brain">🧠</div>{wave_svg()}</div>
    </div>
    <div class="warn">⚠️ Student research prototype, <b>not a medical diagnosis</b>.
    In the training dataset, high- and low-BDI subjects were largely recorded in different
    periods, so results may partly reflect recording-session differences. See the
    <b>Validation</b> tab.</div>
    """, unsafe_allow_html=True)
    st.write("")

    left, mid, right = st.columns([1.05, 2.3, 1.45])
    res = st.session_state.get("res")

    # ---------- left: upload / analyse / results checklist
    with left:
        with st.container(border=True):
            st.markdown("#### 1. Upload EEG Data")
            files = st.file_uploader("EEG file", type=["set", "fdt", "edf", "fif"],
                                     accept_multiple_files=True,
                                     label_visibility="collapsed")
            st.caption("Supports: .set + .fdt (EEGLAB), .edf, .fif")
            st.markdown("#### 2. Analyze")
            go = st.button("▶  Run Analysis", type="primary")
            with st.expander("No file? Try a dataset subject"):
                sub = st.selectbox("Subject", oof["participant_id"].tolist(),
                                   label_visibility="collapsed")
                go_s = st.button("Analyse sample")
            st.markdown("#### 3. View Results")
            ok = "✅" if res else "⬜"
            for t in ["EEG Signal Insights", "Brain Activity Map", "Frequency Bands",
                      "Prediction Result"]:
                st.markdown(f'<div class="chk">{ok} {t}</div>', unsafe_allow_html=True)

        if go:
            if not files:
                st.warning("Please upload a file first.")
            else:
                try:
                    with st.spinner("Analysing signals…"):
                        r = analyse(load_raw(files))
                    p, top, missing = explain(r["feat"])
                    r.update(p=p, top=top, missing=missing, source=files[0].name,
                             actual=None, cv=False)
                    st.session_state["res"] = r
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not analyse this file: {e}")
        if go_s:
            f = ROOT / sub / "eeg" / f"{sub}_task-Rest_run-01_eeg.set"
            if not f.exists():
                st.error("Sample file not found. Check ROOT at the top of app.py.")
            else:
                try:
                    with st.spinner("Analysing signals…"):
                        r = analyse(mne.io.read_raw_eeglab(f, preload=True))
                    row = oof[oof["participant_id"] == sub].iloc[0]
                    _, top, missing = explain(r["feat"])
                    r.update(p=float(row["prob"]), top=top, missing=missing,
                             source=sub, cv=True,
                             actual=(float(row["BDI"]), int(row["label"])))
                    st.session_state["res"] = r
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not analyse this sample: {e}")

    # ---------- middle: signal + bands
    with mid:
        with st.container(border=True):
            h1, h2, h3 = st.columns([2, 1.3, 0.9])
            h1.markdown("#### 〰️ EEG Signal Visualization")
            band_label = h2.selectbox("Band", list(BAND_OPTIONS),
                                      label_visibility="collapsed", key="bandsel")
            key = BAND_OPTIONS[band_label]
            if res:
                default = next((c for c in ["CZ", "FZ", "PZ"] if c in res["chs"]),
                               res["chs"][0])
                ch = h3.selectbox("Channel", res["chs"],
                                  index=res["chs"].index(default),
                                  label_visibility="collapsed", key="chsel")
                df = signal_segment(res["raw"], ch, key)
                color = BANDS[key][2] if key != "broadband" else CYAN
                show(alt.Chart(df).mark_line(color=color, size=1.6).encode(
                    x=alt.X("Time (s):Q"),
                    y=alt.Y("Amplitude (µV):Q", scale=alt.Scale(zero=False))
                ).properties(height=270))
            else:
                st.info("Upload a recording and press **Run Analysis** to see the signal.")
        with st.container(border=True):
            st.markdown("#### 📊 Frequency Bands Analysis")
            if res:
                bd = pd.DataFrame({
                    "Band": [f"{b.title()} ({lo}–{hi} Hz)" for b, (lo, hi, _) in BANDS.items()],
                    "key": BAND_NAMES,
                    "Percent": [res["rel"][b] for b in BAND_NAMES]})
                order = bd["Band"].tolist()
                base = alt.Chart(bd).encode(x=alt.X("Band:N", sort=order, title=None,
                                                    axis=alt.Axis(labelAngle=0)))
                bars = base.mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
                    y=alt.Y("Percent:Q", title="Relative power (%)"),
                    color=alt.Color("key:N", legend=None, scale=alt.Scale(
                        domain=BAND_NAMES, range=[BANDS[b][2] for b in BAND_NAMES])))
                txt = base.mark_text(dy=-9, color=TXT, fontSize=14, fontWeight="bold"
                                     ).encode(y="Percent:Q", text=alt.Text("Percent:Q", format=".1f"))
                show((bars + txt).properties(height=250))
                st.caption("Share of total 1–45 Hz power, averaged over all channels.")
            else:
                st.caption("Band powers appear here after analysis.")

    # ---------- right: brain map + prediction
    with right:
        with st.container(border=True):
            st.markdown("#### 🧠 Brain Activity Map")
            if res:
                fig = topomap_fig(res["chs"], band_values(res, key))
                if fig is None:
                    st.info("Channel names could not be matched to a standard 10-20 layout.")
                else:
                    st.pyplot(fig, transparent=True)
                    plt.close(fig)
                    st.caption(f"Power per electrode: {band_label}.")
            else:
                st.caption("The scalp map appears here after analysis.")
        with st.container(border=True):
            st.markdown("#### ✅ Prediction Result")
            if res:
                p = res["p"]
                high = p >= 0.5
                col = RED if high else GREEN
                title = "High-BDI pattern" if high else "Low-BDI pattern"
                msg = ("EEG features resemble those of subjects with a high depression-"
                       "questionnaire score (BDI ≥ 14)." if high else
                       "EEG features resemble those of subjects with a low depression-"
                       "questionnaire score (BDI < 14).")
                st.markdown(
                    f'<div class="result" style="background:{col}22;border:1px solid {col}">'
                    f'<div class="t" style="color:{col}">{title}</div>'
                    f'<div class="p">Probability: {p:.1%}</div>'
                    f'<div class="msg" style="border-color:{col}66;color:{TXT}">{msg}</div>'
                    f'</div>', unsafe_allow_html=True)
                st.progress(min(max(p, 0.0), 1.0))
                if res["cv"]:
                    bdi, lab = res["actual"]
                    st.caption(f"Cross-validated prediction (model never saw this subject). "
                               f"Actual BDI score: {bdi:.0f} "
                               f"({'high' if lab == 1 else 'low'}).")
                st.caption(f"Clean 4-s segments used: {res['n_ok']}/{res['n_all']}. "
                           "Research prototype only, not a diagnosis.")
                if res["missing"] > 0.3 * len(cols):
                    st.warning("Many model features were missing (different channel names), "
                               "so this result is unreliable.")
                elif res["missing"]:
                    st.caption(f"{res['missing']} features missing; filled with training medians.")
            else:
                st.caption("The prediction appears here after analysis.")


def tab_how():
    st.markdown("### How it works")
    flow([("1 · Upload", "EEG file", "#6d4bff"), ("2 · Clean", "1–45 Hz filter, resample", "#2b8cff"),
          ("3 · Epoch", "4 s windows, drop noisy", "#14b8a6"),
          ("4 · Features", "band power + asymmetry", "#f59e0b"),
          ("5 · Model", "Logistic Regression", "#f472b6"),
          ("6 · Result", "probability + maps", "#ff5c7a")])
    st.write("")
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.markdown("#### Signal processing")
            st.markdown(
                "- **Band-pass 1–45 Hz** removes slow drift and most mains noise\n"
                "- **Resample to 250 Hz** so every recording is comparable\n"
                "- **Average reference** removes the bias of one reference electrode\n"
                "- **4-second epochs**; epochs far above the recording's typical amplitude are dropped\n"
                "- **Not done:** ICA blink removal, bad-channel repair")
    with b:
        with st.container(border=True):
            st.markdown("#### Features and model")
            st.markdown(
                "- **Log band power** per channel: delta, theta, alpha, beta, gamma\n"
                "- **Frontal alpha asymmetry:** log(right) − log(left) alpha power\n"
                f"- **{len(cols)} features** from **{N_CH} channels**\n"
                "- **Logistic Regression** trained on 102 subjects (38 high BDI)\n"
                "- Labels: BDI ≥ 14 = high (self-report questionnaire)")
    c = st.columns(4)
    c[0].markdown(stat("Dataset", "ds003478", CYAN, "OpenNeuro, resting state"), unsafe_allow_html=True)
    c[1].markdown(stat("Subjects used", len(oof), GREEN, "of 122"), unsafe_allow_html=True)
    c[2].markdown(stat("Recordings", len(feats), "#a855f7", "2 runs per subject"), unsafe_allow_html=True)
    c[3].markdown(stat("Channels", N_CH, AMBER, "EEGLAB, 10-10 layout"), unsafe_allow_html=True)


def tab_validation():
    st.markdown("### Validation & confounds")
    st.markdown(f'<div class="alert"><b>Key finding:</b> in this dataset the high-BDI and '
                'low-BDI subjects were largely recorded in different periods. Recording order '
                'alone predicts the label with AUC 0.94 (no EEG). The EEG result is therefore '
                '<b>inconclusive</b> as evidence of depression-related brain activity.</div>',
                unsafe_allow_html=True)
    st.write("")

    with st.container(border=True):
        st.markdown("#### 1 · Model performance (5-fold × 5 repeats, subject-wise)")
        long = CV.melt("Model", var_name="Metric", value_name="Score")
        show(alt.Chart(long).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Metric:N",
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Metric:N", scale=alt.Scale(
                range=["#6d4bff", "#14b8a6", "#f472b6", "#fbbf24", "#ff5c7a"]),
                legend=alt.Legend(orient="top", title=None)),
            tooltip=["Model", "Metric", "Score"]).properties(height=300))
        st.caption("Spread across folds is about ±0.07 to ±0.09. Always guessing 'low BDI' "
                   "gives 62% accuracy. Logistic Regression is deployed.")
        y, pr = oof["label"].values, oof["prob"].values
        pred = (pr >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        m = st.columns(5)
        for col, (k, v, c) in zip(m, [
                ("Accuracy", f"{accuracy_score(y, pred):.0%}", "#6d4bff"),
                ("AUC", f"{roc_auc_score(y, pr):.2f}", CYAN),
                ("Sensitivity", f"{tp / (tp + fn):.0%}", RED),
                ("Specificity", f"{tn / (tn + fp):.0%}", AMBER),
                ("F1", f"{f1_score(y, pred):.2f}", "#f472b6")]):
            col.markdown(stat(k, v, c), unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            fpr, tpr, _ = roc_curve(y, pr)
            roc = pd.DataFrame({"FPR": fpr, "TPR": tpr})
            area = alt.Chart(roc).mark_area(line={"color": CYAN}, color=CYAN, opacity=.2).encode(
                x=alt.X("FPR:Q", title="False positive rate"),
                y=alt.Y("TPR:Q", title="True positive rate"))
            diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                strokeDash=[5, 5], color="#6b7aa8").encode(x="x:Q", y="y:Q")
            show((area + diag).properties(height=280, title="ROC curve"))
        with b:
            cm = pd.DataFrame([
                {"Actual": "Low BDI", "Predicted": "Low BDI", "n": tn},
                {"Actual": "Low BDI", "Predicted": "High BDI", "n": fp},
                {"Actual": "High BDI", "Predicted": "Low BDI", "n": fn},
                {"Actual": "High BDI", "Predicted": "High BDI", "n": tp}])
            base = alt.Chart(cm).encode(x=alt.X("Predicted:N", sort=["Low BDI", "High BDI"]),
                                        y=alt.Y("Actual:N", sort=["Low BDI", "High BDI"]))
            show((base.mark_rect(cornerRadius=8).encode(
                color=alt.Color("n:Q", scale=alt.Scale(range=["#16255a", "#6d4bff"]), legend=None))
                + base.mark_text(fontSize=26, fontWeight="bold", color="white").encode(text="n:Q")
                ).properties(height=280, title="Confusion matrix"))

    with st.container(border=True):
        st.markdown("#### 2 · Data leakage: random split vs subject-wise split")
        lk = pd.DataFrame([
            ["Random split (leaky)", "LogReg", .79, .87],
            ["Subject-wise (honest)", "LogReg", .73, .79],
            ["Random split (leaky)", "Random Forest", .80, .88],
            ["Subject-wise (honest)", "Random Forest", .72, .79]],
            columns=["Split", "Model", "Accuracy", "AUC"])
        lkl = lk.melt(["Split", "Model"], var_name="Metric", value_name="Score")
        show(alt.Chart(lkl).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Split:N",
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Split:N", scale=alt.Scale(range=[RED, "#14b8a6"]),
                            legend=alt.Legend(orient="top", title=None)),
            column=alt.Column("Model:N", title=None)).properties(height=240, width=300))
        st.caption("When one person's two recordings sit on both sides of the split, scores rise "
                   "by about 6-8 accuracy points and 0.08-0.09 AUC. All results use subject-wise splits.")

    with st.container(border=True):
        st.markdown("#### 3 · Is it better than chance? (label-permutation test)")
        c = st.columns(4)
        c[0].markdown(stat("Real AUC", "0.81", "#6d4bff", "single 5-fold split"), unsafe_allow_html=True)
        c[1].markdown(stat("Chance AUC", "0.49", CYAN, "mean of 100 shuffles"), unsafe_allow_html=True)
        c[2].markdown(stat("Chance 95th pct", "0.64", AMBER), unsafe_allow_html=True)
        c[3].markdown(stat("p-value", "≤ 0.01", RED, "above chance overall"), unsafe_allow_html=True)
        st.caption("The model beats chance, but this cannot show why: shuffling labels also breaks "
                   "the link between label and recording period.")

    with st.container(border=True):
        st.markdown("#### 4 · The confound: recording order")
        a, b = st.columns(2)
        with a:
            fifths = pd.DataFrame({
                "Recording-order fifth": ["1 (ID 507-529)", "2 (530-554)", "3 (555-578)",
                                          "4 (579-604)", "5 (605-628)"],
                "Share of high-BDI": [0.0, 0.0, 0.40, 0.45, 1.0]})
            show(alt.Chart(fifths).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                x=alt.X("Recording-order fifth:N", sort=None, axis=alt.Axis(labelAngle=-20)),
                y=alt.Y("Share of high-BDI:Q", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%")),
                color=alt.Color("Share of high-BDI:Q",
                                scale=alt.Scale(range=["#14b8a6", RED]), legend=None)
            ).properties(height=270))
            st.caption("The first 41 subjects are all low-BDI and the last 21 are all high-BDI.")
        with b:
            cf = pd.DataFrame({"Predictor (no EEG)": ["Age", "Sex", "Recording order",
                                                      "Age + sex + order"],
                               "AUC": [.46, .53, .94, .93]})
            show(alt.Chart(cf).mark_bar(cornerRadiusEnd=6).encode(
                y=alt.Y("Predictor (no EEG):N", sort=None, title=None),
                x=alt.X("AUC:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("AUC:Q", scale=alt.Scale(range=["#14b8a6", RED]), legend=None)
            ).properties(height=270))
            st.caption("Without any EEG, recording order predicts the label with AUC 0.94.")
        st.markdown("**Test inside the overlap window (IDs 555-604, 17 high / 23 low)**")
        mw = pd.DataFrame([
            ["Recording order alone", "0.45", "-", "-"],
            ["EEG features, plain", "0.66", "0.71", "0.139"],
            ["EEG features, order trend removed", "0.64", "0.72", "0.134"]],
            columns=["Analysis", "AUC", "Chance 95th pct", "Permutation p"])
        st.dataframe(mw, hide_index=True, width="stretch")
        st.caption("Where recording period cannot separate the groups, EEG is not distinguishable "
                   "from chance. The sample is small, so this does not prove there is no signal.")

    with st.container(border=True):
        st.markdown("#### 5 · Reduced-channel study")
        ch = pd.DataFrame({"Channels": [2, 4, 8, 16, 32, 67],
                           "AUC": [.68, .71, .72, .72, .75, .77],
                           "Accuracy": [.61, .65, .66, .67, .70, .73]})
        chl = ch.melt("Channels", var_name="Metric", value_name="Score")
        line = alt.Chart(chl).mark_line(point=True, size=3).encode(
            x=alt.X("Channels:Q", scale=alt.Scale(type="log"),
                    title="Number of channels (random subsets)"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.5, 0.85])),
            color=alt.Color("Metric:N", scale=alt.Scale(range=["#6d4bff", RED]),
                            legend=alt.Legend(orient="top", title=None)))
        fr = pd.DataFrame({"Channels": [14], "Score": [.71], "Label": ["14 frontal only (AUC .71)"]})
        pt = alt.Chart(fr).mark_point(size=170, color=CYAN, filled=True).encode(
            x="Channels:Q", y="Score:Q", tooltip=["Label"])
        show((line + pt).properties(height=290))
        st.caption("Frontal channels (cyan dot) do no better than random channels, so there is no "
                   "frontal-specific effect. With 8 or fewer channels accuracy is near the 62% baseline.")


def tab_about():
    st.markdown("### About the project")
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.markdown("#### Mental Health Detection Using EEG Signals")
            st.markdown(
                "**Batch:** AIML-A08 (research oriented)\n\n"
                "**Team:** A. V. Bhumica (23BQ1A6102), B. Abhinayasri (23BQ1A6114), "
                "J. Solaman Abhishek (24BQ5A6106), Ch. Vishnuvardhan (24BQ5A6121)\n\n"
                "**Guide:** Dr. N. Sri Hari\n\n"
                "**Dataset:** OpenNeuro ds003478, resting-state EEG with BDI questionnaire scores")
    with b:
        with st.container(border=True):
            st.markdown("#### Limitations and ethics")
            st.markdown(
                "- Labels come from a **self-report questionnaire**, not a clinical diagnosis\n"
                "- High- and low-BDI groups were **recorded in different periods** (confound)\n"
                "- Small, young-adult sample; no external validation\n"
                "- No ICA artifact removal\n"
                "- This tool must **never** be used to diagnose or decide anything about a person")


# ------------------------------------------------------------------ layout
st.markdown("""
<div class="brain-bar"></div>
<div class="brand"><div class="logo">🧠</div>
<div><div class="name">Neuro<b>Detect</b></div>
<div class="tag">EEG-Based Depression Screening System</div></div></div>
""", unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs(["🏠 Home", "⚙️ How It Works", "🔍 Validation", "ℹ️ About"])
with t1:
    tab_home()
with t2:
    tab_how()
with t3:
    tab_validation()
with t4:
    tab_about()