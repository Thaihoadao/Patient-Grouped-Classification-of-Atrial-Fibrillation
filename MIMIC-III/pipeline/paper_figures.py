"""Figs. 2-6 of the paper and S1-S8 of the supplement, drawn from saved outputs and the raw recordings.

Fig. 1 is a draw.io drawing, see paper_ieee/figures/fig1_methods.drawio.
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import hilbert, welch
from sklearn.metrics import roc_auc_score, roc_curve

from pipeline.beats import bandpass, ecg_beats, ppg_beats
from pipeline.config import ARCHIVE_DIR, OUTPUT_DIR, PROJECT_ROOT
from pipeline.data_loader import discover_records, read_ppg, read_signal
from pipeline.evaluation import SQI_THRESHOLD, load
from pipeline.feature_extraction import detect_peaks
from pipeline.preprocessing import preprocess_epoch

BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#C44E00", "#00785A", "#7B4FA3"
INK, GREY, PALE = "#222222", "#6B6B6B", "#BDBDBD"
CLASS = {0: ("Non-AF", BLUE, "o"), 1: ("AF", ORANGE, "^")}
MODELS = {"logistic_regression": ("LR", GREEN, "-", "s"),
          "random_forest": ("RF", BLUE, "--", "o"),
          "svm": ("SVM", PURPLE, "-.", "D")}
FULL, COLUMN = 7.0, 3.4


def style():
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "savefig.dpi": 400, "figure.dpi": 100, "mathtext.fontset": "dejavusans",
    })


def letter(ax, text, dx=-0.14, dy=1.03):
    ax.text(dx, dy, f"({text})", transform=ax.transAxes, fontsize=9, va="bottom")


def fig_signals(archive_dir=ARCHIVE_DIR):
    """Representative records: waveform and beats, intervals, spectrum."""
    records = {r.record_id: r for r in discover_records(archive_dir)}
    fig, axes = plt.subplots(3, 2, figsize=(FULL, 3.9), layout="constrained",
                             height_ratios=[1, 0.9, 0.95])
    for col, rid in enumerate(("mimic_perform_non_af_001", "mimic_perform_af_001")):
        r = records[rid]
        fs = r.sampling_rate_hz
        size = int(30 * fs)
        whole = bandpass(read_signal(r.data_path, "ppg")[0], fs)
        ppg = whole[size:2 * size]          # second epoch: no start-up effects
        x = (ppg - ppg.mean()) / ppg.std()
        t = np.arange(len(x)) / fs
        name, color, marker = CLASS[r.target]
        beats = ppg_beats(whole, fs)
        rpk = ecg_beats(read_signal(r.data_path, "ecg")[0], fs)
        beats, rpk = (b[(b >= size) & (b < 2 * size)] - size for b in (beats, rpk))
        ax = axes[0, col]
        show = t <= 12
        ax.plot(t[show], x[show], color=color, lw=0.9)
        b = beats[t[beats] <= 12]
        ax.plot(t[b], x[b], "v", color=INK, ms=3.5, label="Detected pulse")
        ax.set(title=f"{name} ({rid.replace('mimic_perform_', '')})", xlabel="Time (s)",
               ylabel="PPG (z-score)" if col == 0 else "", xlim=(-0.2, 12.2), ylim=(-2.4, 4.6))
        if col == 0:
            ax.legend(loc="upper right", handletextpad=0.2)
        ax = axes[1, col]
        for idx, lab, c, m, ls in ((beats, "PP interval (PPG)", color, marker, "-"),
                                   (rpk, "RR interval (ECG)", INK, "x", ":")):
            ax.plot(t[idx[1:]], np.diff(idx) / fs, m, ls=ls, color=c, ms=3.2, lw=0.8, label=lab)
        ax.set(xlabel="Time (s)", ylabel="Interval (s)" if col == 0 else "",
               ylim=(0.2, 1.95), yticks=(0.5, 1.0, 1.5), xlim=(-0.5, 30.5))
        ax.legend(loc="upper right", ncols=2, handlelength=1.8, columnspacing=1)
        ax = axes[2, col]
        f, p = welch(x, fs=fs, nperseg=1024)
        keep = f <= 8
        ax.semilogy(f[keep], p[keep], color=color, lw=1)
        ax.set(xlabel="Frequency (Hz)", ylabel="PSD (1/Hz)" if col == 0 else "",
               xlim=(0, 8.1), ylim=(1e-5, 10))
    for ax, l in zip(axes[:, 0], "abc"):
        letter(ax, l, dx=-0.17, dy=1.05)
    return fig


def fig_patient_features(output_dir=OUTPUT_DIR):
    """One dot per patient for the four features that separate the classes."""
    frame = load(output_dir)
    m = frame.groupby("patient_id")[["target", "spectral_entropy", "pp_interval_std_s",
                                     "inst_freq_std_hz", "sample_entropy"]].median()
    labels = (("spectral_entropy", "Spectral entropy (bits)"),
              ("pp_interval_std_s", "PP-interval SD (s)"),
              ("inst_freq_std_hz", "Instantaneous-\nfrequency SD (Hz)"),
              ("sample_entropy", "Sample entropy"))
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 2.4), layout="constrained")
    special = {"p062160": "D", "p087675": "s"}
    for ax, (c, title), l in zip(axes, labels, "abcd"):
        for t, (name, color, marker) in CLASS.items():
            g = m[m.target == t].sort_values(c)
            offsets = (np.arange(len(g)) % 5 - 2) * 0.09
            for (pid, v), dx in zip(g[c].items(), offsets):
                if pid in special:
                    ax.plot(t + dx, v, special[pid], mfc="white", mec=INK, mew=1.2, ms=5.5, zorder=4)
                else:
                    ax.plot(t + dx, v, marker, color=color, ms=4, alpha=0.8, mew=0)
            q = g[c].quantile([.25, .5, .75]).to_numpy()
            ax.plot([t + 0.34] * 2, [q[0], q[2]], color=INK, lw=1)
            ax.plot(t + 0.34, q[1], "_", color=INK, ms=9, mew=1.8)
        ax.set_xticks([0, 1], ["Non-AF", "AF"])
        ax.set(xlim=(-0.4, 1.55), ylabel=title)
        ax.margins(y=0.07)
        letter(ax, l, dx=-0.42)
    h = [plt.Line2D([], [], ls="", marker="D", mfc="white", mec=INK, mew=1.2, ms=5.5, label="p062160"),
         plt.Line2D([], [], ls="", marker="s", mfc="white", mec=INK, mew=1.2, ms=5.5, label="p087675"),
         plt.Line2D([], [], color=INK, lw=1, marker="_", ms=9, mew=1.8, label="Median and IQR")]
    fig.legend(handles=h, loc="outside lower center", ncols=3)
    return fig


def fig_auc(output_dir=OUTPUT_DIR):
    """Pooled out-of-fold ROC curves and AUCs with patient-bootstrap intervals."""
    s = pd.read_csv(output_dir / "eval_oof_scores.csv")
    e = pd.read_csv(output_dir / "eval_fixed_with_ci.csv")
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.75), layout="constrained",
                             width_ratios=[1, 1, 1.25])
    for ax, set_name, title in ((axes[0], "PPG-20 (baseline)", "PPG-20 (baseline)"),
                                (axes[1], "PPG-9 (scale-free)", "PPG-9 (exploratory)")):
        for model, (short, color, ls, _) in MODELS.items():
            fpr, tpr, _ = roc_curve(s.target, s[f"{set_name}|{model}"])
            ax.plot(fpr, tpr, color=color, ls=ls, lw=1.4, label=short)
        fpr, tpr, _ = roc_curve(s.target, s.spectral_entropy)
        ax.plot(fpr, tpr, color=INK, ls=":", lw=1.4, label="Entropy alone")
        ax.set(xlabel="1 − specificity", ylabel="Sensitivity" if ax is axes[0] else "",
               title=title, xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal")
        ax.legend(loc="lower right", handlelength=2.4)
    ax = axes[2]
    y, ticks, names = 0, [], []
    short_set = {"Spectral entropy alone": "Entropy", "PPG-20 (baseline)": "PPG-20",
                 "PPG-9 (scale-free)": "PPG-9", "ECG-4 (RR intervals)": "ECG-4",
                 "PPG-9 + ECG-4": "PPG-9 + ECG-4"}
    for set_name, group in e.groupby("features", sort=False):
        for _, r in group.iterrows():
            color, marker = (INK, "v") if r.model == "threshold" else (MODELS[r.model][1], MODELS[r.model][3])
            ax.plot([r.auc_lo, r.auc_hi], [-y, -y], color=color, lw=1.2)
            ax.plot(r.auc, -y, marker, color=color, ms=4.5)
            ticks.append(-y)
            names.append(short_set[set_name] + ("" if r.model == "threshold" else f", {MODELS[r.model][0]}"))
            y += 1
        y += 0.5
    ax.set_yticks(ticks, names)
    ax.set(xlabel="Pooled AUC (95% CI)", xlim=(0.775, 1.008))
    ax.grid(axis="x", color="#E3E3E3", lw=0.6)
    ax.set_axisbelow(True)
    for a, l, dx in zip(axes, "abc", (-0.2, -0.2, -0.5)):
        letter(a, l, dx=dx)
    return fig


def fig_patients(output_dir=OUTPUT_DIR):
    """Mean out-of-fold probability per patient, baseline and scale-free."""
    s = pd.read_csv(output_dir / "eval_oof_scores.csv")
    cols = {k: f"PPG-20 (baseline)|{k}" for k in MODELS}
    m = s.groupby("patient_id")[["target", "sqi", *cols.values()]].mean()
    m["rank"] = m[list(cols.values())].mean(axis=1)
    m = m.sort_values(["target", "rank"])
    x = np.arange(len(m))
    fig, (ax, q) = plt.subplots(2, 1, figsize=(FULL, 3.2), layout="constrained", sharex=True,
                                height_ratios=[2.1, 1])
    split = (m.target == 0).sum() - 0.5
    for model, (short, color, _, marker) in MODELS.items():
        ax.plot(x, m[cols[model]], marker, color=color, ms=4, label=short, alpha=0.9)
    ax.axhline(0.5, color=GREY, lw=0.8, ls="--")
    ax.set(ylabel="Mean AF probability", ylim=(-0.05, 1.05))
    ax.text(split - 0.2, 1.06, "Non-AF patients", ha="right", va="bottom")
    ax.text(split + 0.2, 1.06, "AF patients", ha="left", va="bottom")
    q.bar(x, m.sqi, color=[CLASS[int(t)][1] for t in m.target], width=0.7)
    q.axhline(SQI_THRESHOLD, color=GREY, lw=0.8, ls="--")
    q.set(ylabel="Mean pulse\nquality", ylim=(0, 1.05))
    q.set_xticks(x, m.index, rotation=90)
    for a in (ax, q):
        a.axvline(split, color=INK, lw=0.7)
        a.set_xlim(-0.8, len(m) - 0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), ncols=3, handletextpad=0.1)
    letter(ax, "a", dx=-0.085)
    letter(q, "b", dx=-0.085)
    return fig


def fig_failures(archive_dir=ARCHIVE_DIR, start=(400, 60, 70, 60), seconds=10):
    """PPG beside the simultaneous ECG for the patients behind most errors."""
    records = {r.patient_id: r for r in discover_records(archive_dir)}
    cases = (("p062160", "Non-AF, called AF"), ("p087675", "Non-AF, called AF"),
             ("p026377", "AF, missed by LR and RF"), ("p081349", "AF, missed by SVM"))
    fig, axes = plt.subplots(4, 2, figsize=(FULL, 3.45), layout="constrained")
    for k, ((pid, text), t0) in enumerate(zip(cases, start)):
        r = records[pid]
        fs = r.sampling_rate_hz
        a, b = int(t0 * fs), int((t0 + seconds) * fs)
        t = np.arange(b - a) / fs
        row, col = 2 * (k // 2), k % 2
        ecg_all = read_signal(r.data_path, "ecg")[0]
        ecg, ppg = ecg_all[a:b], read_signal(r.data_path, "ppg")[0][a:b]
        beats = ecg_beats(ecg_all, fs)
        beats = beats[(beats >= a) & (beats < b)] - a
        top, bottom = axes[row, col], axes[row + 1, col]
        top.plot(t, ecg, color=INK, lw=0.7)
        span = np.ptp(ecg)
        top.plot(t[beats], np.full(len(beats), ecg.max() + 0.14 * span), "|", color=ORANGE, ms=5, mew=1.2)
        top.set(title=f"{pid}: {text}", ylim=(ecg.min() - 0.08 * span, ecg.max() + 0.26 * span))
        bottom.plot(t, ppg, color=BLUE, lw=0.9)
        bottom.margins(y=0.1)
        for ax in (top, bottom):
            ax.set_xlim(-0.1, seconds + 0.1)
        top.set_xticklabels([])
        if col == 0:
            top.set_ylabel("ECG")
            bottom.set_ylabel("PPG")
        bottom.set_xlabel("Time (s)" if k > 1 else "")
        letter(top, "abcd"[k], dx=-0.1)
    fig.align_ylabels(axes[:, 0])
    return fig


def fig_protocol(output_dir=OUTPUT_DIR):
    """AUC with patients kept apart and with epochs shuffled, on both datasets."""
    data = pd.read_csv(output_dir / "eval_split_partitions.csv")
    second = pd.read_csv(output_dir / "external_partitions.csv")
    second = second[(second.dataset == "Fuwai") & second.features.isin(["PPG-20", "waveform"])]
    models = {**{m: v[0] for m, v in MODELS.items()}, "gradient_boosting": "GB", "cnn": "CNN"}
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN, 2.4), layout="constrained", sharey=True)
    panels = ((data[data.epochs == "all epochs"], "MIMIC, all"),
              (data[data.epochs == "accepted by quality gate"], "MIMIC, accepted"), (second, "Fuwai"))
    for ax, (part, title), tag in zip(axes, panels, "abc"):
        for i, model in enumerate(models):
            for split, dx, color, marker in (("apart", -0.17, BLUE, "o"), ("shuffled", 0.2, ORANGE, "^")):
                v = part.loc[(part.model == model) & (part.split == split), "auc"].to_numpy()
                jitter = (np.arange(len(v)) % 7 - 3) * 0.022
                ax.plot(i + dx + jitter, np.sort(v), marker, color=color, ms=2.2, alpha=0.55, mew=0)
                ax.plot(i + dx, np.median(v), "_", color=INK, ms=5.5, mew=1.3)
        ax.set_xticks(range(len(models)), models.values(), rotation=90)
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.set(xlim=(-0.6, len(models) - 0.4), ylim=(0.6, 1.02))
        ax.text(0.02, 0.02, f"({tag})", transform=ax.transAxes, fontsize=9)
    axes[0].set_ylabel("Pooled AUC")
    h = [plt.Line2D([], [], ls="", marker="o", color=BLUE, ms=4, label="Patients kept apart"),
         plt.Line2D([], [], ls="", marker="^", color=ORANGE, ms=4, label="Epochs shuffled")]
    fig.legend(handles=h, loc="outside lower center", ncols=2, handletextpad=0.1)
    return fig


RHYTHM_AXIS = (("sinus rhythm", "Sinus"), ("PAC", "PAC"), ("PVC", "PVC"), ("SVT", "SVT"), ("VT", "VT"), ("AF", "AF"))


def typical_segments(output_dir=OUTPUT_DIR, rhythms=("sinus rhythm", "PVC", "AF"), least=20):
    """One Fuwai patient and one segment per rhythm, chosen by rule: closest to the medians of the interval CV."""
    f = pd.read_csv(output_dir / "external_cache" / "Fuwai_features.csv")
    f = f[f.rhythm.isin(rhythms) & (f.sqi >= 0.86)].dropna(subset=["pp_cv"])
    each = f.groupby(["patient_id", "rhythm"]).pp_cv.agg(["median", "size"]).unstack()
    each = each[(each["size"] >= least).all(axis=1)]["median"]
    patient = (each - each.median()).abs().sum(axis=1).idxmin()
    own = f[f.patient_id == patient]
    return patient, {r: own.loc[(own[own.rhythm == r].pp_cv - each.loc[patient, r]).abs().idxmin()] for r in rhythms}


def fig_external(output_dir=OUTPUT_DIR):
    """Other rhythms: three segments of one patient, and how often each rhythm is classified correctly."""
    from pipeline import external_data as xd
    from pipeline.beats import ppg_beats
    X, keys = xd.fuwai()
    where = {(k[1], k[2]): i for i, k in enumerate(keys)}
    patient, rows = typical_segments(output_dir)
    fig = plt.figure(figsize=(FULL, 2.55), layout="constrained")
    grid = fig.add_gridspec(3, 3, width_ratios=[1.05, 1, 1])
    for i, (rhythm, row) in enumerate(rows.items()):
        ax = fig.add_subplot(grid[i, 0])
        x = X[where[patient, row.epoch]]
        t, b = np.arange(len(x)) / xd.FS_HZ, ppg_beats(x, xd.FS_HZ)
        ax.plot(t, x, color=ORANGE if rhythm == "AF" else BLUE, lw=0.8)
        ax.plot(t[b], x[b] + 0.12, "v", color=INK, ms=2.8, mew=0)
        name = {"sinus rhythm": "Sinus rhythm"}.get(rhythm, rhythm)
        ax.set_title(f"{name}, interval CV {row.pp_cv:.2f}", fontsize=7.5, pad=2)
        ax.set(xlim=(0, 10), ylim=(x.min() - 0.08, x.max() + 0.28), yticks=[])
        if i < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)")
        if i == 0:
            letter(ax, "a", dx=-0.13, dy=1.05)
        if i == 1:
            ax.set_ylabel("PPG (a.u.)")
    out = pd.read_csv(output_dir / "external_by_rhythm.csv")
    out = out[(out.train == "MIMIC") & (out.test == "Fuwai")].rename(columns={
        "called_correctly": "value", "called_correctly_lo": "lo", "called_correctly_hi": "hi"})
    own = pd.read_csv(output_dir / "external_fuwai_by_rhythm.csv")
    own = own[own.quantity.str.startswith("called correctly")].assign(
        rhythm=lambda d: d.quantity.str.split(", ").str[1]).rename(columns={"value_lo": "lo", "value_hi": "hi"})
    models = {**{m: ("PPG-9", *v) for m, v in MODELS.items()},
              "gradient_boosting": ("PPG-9", "GB", ORANGE, "-", "^"), "cnn": ("waveform", "CNN", INK, "-", "x")}
    first = None
    for k, (data, title, tag) in enumerate(((out, "Trained on MIMIC", "b"), (own, "Trained on other Fuwai patients", "c"))):
        ax = fig.add_subplot(grid[:, k + 1], sharey=first)
        first = first or ax
        for i, (model, (features, name, color, _, marker)) in enumerate(models.items()):
            d = data[(data.features == features) & (data.model == model)].set_index("rhythm")
            for j, (rhythm, _) in enumerate(RHYTHM_AXIS):
                r, at = d.loc[rhythm], j + (i - 2) * 0.15
                ax.plot([at, at], [100 * r.lo, 100 * r.hi], color=color, lw=0.8)
                ax.plot(at, 100 * r.value, marker, color=color, ms=3.6 if marker != "D" else 3,
                        label=name if j == 0 else None)
        for j in range(5):
            ax.axvline(j + 0.5, color=PALE, lw=0.4)
        ax.set_xticks(range(6), [v for _, v in RHYTHM_AXIS])
        ax.tick_params(axis="x", length=0)
        ax.set(xlim=(-0.5, 5.5), ylim=(0, 104), yticks=(0, 20, 40, 60, 80, 100))
        ax.set_title(title, fontsize=8)
        letter(ax, tag, dx=-0.2 if tag == "b" else -0.1, dy=1.01)
        if k == 0:
            ax.set_ylabel("Segments classified correctly (%)")
        else:
            ax.tick_params(labelleft=False)
    h, l = first.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower right", ncols=5, handletextpad=0.1, columnspacing=1.2)
    return fig


FEATURE_NAMES = {
    "mean": "Mean", "std": "SD", "rms": "RMS", "pp_peaks_count": "Peak count", "pp_interval_mean_s": "PP interval, mean",
    "pp_interval_std_s": "PP interval, SD", "sample_entropy": "Sample entropy", "ar_1": "AR coefficient 1",
    "ar_2": "AR coefficient 2", "ar_3": "AR coefficient 3", "ar_4": "AR coefficient 4", "env_mean": "Envelope, mean",
    "env_std": "Envelope, SD", "phase_sin_mean": "Mean sine of phase", "phase_cos_mean": "Mean cosine of phase",
    "inst_freq_mean_hz": "Inst. frequency, mean", "inst_freq_std_hz": "Inst. frequency, SD",
    "peak_frequency_hz": "Peak frequency", "total_power": "Total power", "spectral_entropy": "Spectral entropy"}


def fig_importance(output_dir=OUTPUT_DIR):
    """Importance of each of the 20 baseline features in the random forest."""
    d = pd.read_csv(output_dir / "feature_importance_by_feature.csv").sort_values("gini", ascending=False)
    at = np.arange(len(d))
    kinds = (("Autoregressive", ORANGE, "^"), ("Hilbert", GREEN, "s"), ("Other groups", GREY, "o"))
    kind = np.where(d.group.isin(["Autoregressive", "Hilbert"]), d.group, "Other groups")
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.7), layout="constrained", sharey=True)
    for ax, column, low, label, tag in ((axes[0], "gini", "gini", "Gini importance", "a"),
                                        (axes[1], "permutation_loss", "permutation", "Loss of AUC after permutation", "b")):
        for name, color, marker in kinds:
            r = kind == name
            ax.hlines(at[r], d[low + "_min"][r], d[low + "_max"][r], color=color, lw=0.9)
            ax.plot(d[column][r], at[r], marker, color=color, ms=4, label=name)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set(xlabel=label)
        ax.grid(axis="y", color=PALE, lw=0.4, alpha=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        letter(ax, tag, dx=-0.05, dy=1.01)
    axes[0].set_yticks(at, [FEATURE_NAMES[n] for n in d.feature])
    axes[0].set_ylim(len(d) - 0.4, -0.6)
    axes[1].legend(loc="lower right", handletextpad=0.2)
    return fig


def fig_preprocessing(archive_dir=ARCHIVE_DIR, epoch=1, seconds=(5, 13)):
    """The baseline processing of one PPG epoch of each class, with the simultaneous ECG as reference."""
    records = {r.record_id: r for r in discover_records(archive_dir)}
    fig, axes = plt.subplots(5, 2, figsize=(FULL, 5.4), layout="constrained", sharex=True)
    for col, rid in enumerate(("mimic_perform_non_af_001", "mimic_perform_af_001")):
        r = records[rid]
        fs = r.sampling_rate_hz
        size = int(30 * fs)
        raw = read_ppg(r.data_path)[epoch * size:(epoch + 1) * size]
        clean = preprocess_epoch(raw, fs)[1]
        ecg = read_signal(r.data_path, "ecg")[0]
        rpk = ecg_beats(ecg, fs) - epoch * size
        ecg, rpk = ecg[epoch * size:(epoch + 1) * size], rpk[(rpk >= 0) & (rpk < size)]
        peaks = detect_peaks(clean, fs)
        analytic = hilbert(clean)
        frequency = np.diff(np.unwrap(np.angle(analytic))) * fs / (2 * np.pi)
        t = np.arange(size) / fs
        show = (t >= seconds[0]) & (t <= seconds[1])
        inside = lambda k: k[show[k]]
        name, color, marker = CLASS[r.target]
        ax = axes[:, col]
        ax[0].plot(t[show], ecg[show], color=INK, lw=0.7)
        ax[1].plot(t[show], raw[show], color=color, lw=0.9)
        ax[2].plot(t[show], clean[show], color=color, lw=0.9)
        ax[2].plot(t[inside(peaks)], clean[inside(peaks)], "v", color=INK, ms=3.5, label="Detected systolic peak (PPG)", clip_on=False)
        ax[3].plot(t[show], clean[show], color=color, lw=0.7, alpha=0.45)
        ax[3].plot(t[show], np.abs(analytic)[show], color=INK, lw=1, ls="--", label="Envelope (Hilbert transform)")
        ax[4].plot(t[1:][show[1:]], frequency[show[1:]], color=color, lw=0.9)
        for a in ax[:3]:
            for v in t[inside(rpk)]:
                a.axvline(v, color=PALE, lw=0.6, zorder=0, label="R peak of the ECG")
        ax[0].set_title(f"{name} ({rid.replace('mimic_perform_', '')})")
        ax[4].set(xlabel="Time (s)", xlim=seconds)
        for a in ax:
            low, high = a.dataLim.intervaly
            a.set_ylim(low - 0.08 * (high - low), high + 0.12 * (high - low))
    for a, label, tag in zip(axes[:, 0], ("ECG\n(reference)", "PPG, raw", "PPG,\nfiltered", "PPG and\nenvelope", "Inst. freq.\n(Hz)"), "abcde"):
        a.set_ylabel(label)
        letter(a, tag, dx=-0.2, dy=1.0)
    fig.align_ylabels(axes[:, 0])
    marks = {l: h for a in axes[:, 0] for h, l in zip(*a.get_legend_handles_labels())}
    fig.legend(marks.values(), marks.keys(), loc="outside lower center", ncols=3, handlelength=2)
    return fig


def mean_roc(y, scores, grid=np.linspace(0, 1, 201)):
    """Average of the ROC curves of several partitions at fixed false-positive rates."""
    curves = [np.interp(grid, *roc_curve(y, v)[:2]) for v in scores]
    return grid, np.r_[0, np.mean(curves, axis=0)[1:]]


CURVES = {**MODELS, "gradient_boosting": ("GB", ORANGE, (0, (4, 1, 1, 1, 1, 1)), "^"), "cnn": ("CNN", INK, ":", "x")}
JOINT = (("sequence and waveform", "mean of GB and CNN", "CNN+GB", ORANGE, "-"), ("waveform", "cnn", "CNN", INK, ":"),
         ("PPG-9 + sequence", "random_forest", "RF+seq.", BLUE, "--"), ("PPG-20", "random_forest", "RF, PPG-20", GREEN, "-."))


def fig_roc(output_dir=OUTPUT_DIR):
    """ROC curves and confusion matrices, always for patients that were not used for training."""
    from pipeline.external_validation import at_most
    keys = ["patient_id", "record_id", "target", "window_index"]
    a = pd.read_csv(output_dir / "eval_oof_scores.csv").merge(pd.read_csv(output_dir / "extra_oof_scores.csv"), on=keys)
    m = pd.read_csv(output_dir / "full_metrics.csv").set_index(["test", "features", "model"])
    cache = output_dir / "external_cache"
    y = np.concatenate([(lambda f: f.target.to_numpy()[at_most(f)])(pd.read_csv(cache / f"{n}_features.csv", usecols=["patient_id", "target"]))
                        for n in ("MIMIC", "Fuwai")])
    fig = plt.figure(figsize=(FULL, 2.55), layout="constrained")
    left, right = fig.add_gridspec(1, 2, width_ratios=[2.0, 1.15])
    axes = [fig.add_subplot(g) for g in left.subgridspec(1, 2)]
    for model, (name, color, line, _) in CURVES.items():
        column = f"{'PPG waveform' if model == 'cnn' else 'PPG-20 (baseline)'}|{model}"
        fpr, tpr, _ = roc_curve(a.target, a[column])
        axes[0].plot(fpr, tpr, color=color, ls=line, lw=1.1, label=f"{name} ({roc_auc_score(a.target, a[column]):.3f})")
    for features, model, name, color, line in JOINT:
        load_ = lambda f, m: [np.load(cache / "oof" / f"both_{f}_{m}_apart_{k}.npy") for k in range(10)]
        s = load_(features, model) if not model.startswith("mean") else [
            (u + v) / 2 for u, v in zip(load_("sequence-26", "gradient_boosting"), load_("waveform", "cnn"))]
        axes[1].plot(*mean_roc(y, s), color=color, ls=line, lw=1.1, label=f"{name} ({m.loc[('126 patients, 10 s', features, model), 'auc']:.3f})")
    for ax, tag, title in zip(axes, "ab", ("MIMIC, 35 patients, 30-s epochs", "Both hospitals, 126 patients, 10-s epochs")):
        ax.plot([0, 1], [0, 1], color=PALE, lw=0.7, zorder=0)
        ax.set(xlabel="1 \u2212 specificity", ylabel="Sensitivity" if tag == "a" else "", xlim=(-0.01, 1), ylim=(0, 1.01), aspect="equal")
        ax.set_title(title, fontsize=7.5)
        ax.legend(title="Model (AUC)", loc="lower right", fontsize=6.8, title_fontsize=6.8, handlelength=2.1, borderpad=0.1, labelspacing=0.25)
        letter(ax, tag, dx=-0.23, dy=1.03)
    cells = right.subgridspec(2, 2, hspace=0.12, wspace=0.02)
    shown = (("MIMIC, 30 s", "PPG-20", "random_forest", "RF, MIMIC"), ("MIMIC, 30 s", "PPG-20", "svm", "SVM, MIMIC"),
             ("126 patients, 10 s", "PPG-9 + sequence", "random_forest", "RF+seq., both"), ("126 patients, 10 s", "sequence and waveform", "mean of GB and CNN", "CNN+GB, both"))
    for k, (test, features, model, title) in enumerate(shown):
        ax, r = fig.add_subplot(cells[k // 2, k % 2]), m.loc[(test, features, model)]
        table = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        share = table / table.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1.25, aspect="auto")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{table[i, j]:,.0f}\n{100 * share[i, j]:.0f}%", ha="center", va="center", fontsize=7,
                        color="white" if share[i, j] > 0.6 else INK)
        ax.set_xticks((0, 1), ("non-AF", "AF") if k > 1 else ("", ""))
        ax.set_yticks((0, 1), ("non-AF", "AF") if k % 2 == 0 else ("", ""), rotation=90, va="center")
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=7.5, pad=3)
        for side in ax.spines.values():
            side.set_visible(False)
        if k > 1:
            ax.set_xlabel("Predicted", labelpad=1)
        if k % 2 == 0:
            ax.set_ylabel("Reference", labelpad=1)
        if k == 0:
            letter(ax, "c", dx=-0.36, dy=1.02)
    return fig


def fig_sequence(output_dir=OUTPUT_DIR):
    """Why the order of the intervals helps: VitalDB medians, tests on Fuwai, and window length."""
    cache = output_dir / "external_cache"
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.6), layout="constrained", width_ratios=[1, 1.35, 1])
    v = pd.read_csv(cache / "VitalDB_rr_10s.csv")
    v = v[v.bad == 0]
    v["kind"] = v.rhythm.map({"N": "Normal rhythm", "AFIB/AFL": "AF or flutter", "Patterned Atrial Ectopy": "Patterned ectopy",
                              "Patterned Ventricular Ectopy": "Patterned ectopy"})
    each = v.dropna(subset=["kind"]).groupby(["kind", "patient_id"])[["rr_cv", "sample_entropy"]].median()
    ax = axes[0]
    for kind, color, marker in (("Normal rhythm", BLUE, "o"), ("Patterned ectopy", GREEN, "s"), ("AF or flutter", ORANGE, "^")):
        d = each.loc[kind]
        ax.plot(d.rr_cv, d.sample_entropy, marker, color=color, ms=2.6, mew=0, alpha=0.65, label=kind)
    ax.set(xlabel="CV of the RR intervals", ylabel="Sample entropy of the intervals", xlim=(-0.01, 0.62), ylim=(-0.12, 3.6))
    ax.legend(loc="upper right", handletextpad=0.1, markerscale=1.6, borderpad=0)
    t = pd.read_csv(output_dir / "vitaldb_to_ppg.csv")
    old = pd.read_csv(output_dir / "external_test.csv")
    old = old[(old.train == "MIMIC") & (old.test == "Fuwai") & (old.features == "PPG-9")].rename(columns={"comparison": "against"})
    new = t[(t.test == "Fuwai")]
    ways = (("PPG-9, trained on MIMIC PPG", old, GREY, "s"),
            ("4 interval features, MIMIC PPG", new[(new.train == "MIMIC PPG") & (new.features == "interval-4")], GREEN, "D"),
            ("26 sequence features, MIMIC PPG", new[(new.train == "MIMIC PPG") & (new.features == "sequence-26")], BLUE, "o"),
            ("26 sequence features, VitalDB ECG", new[(new.train == "VitalDB ECG") & (new.features == "sequence-26")], ORANGE, "^"))
    ax = axes[1]
    against = (("AF vs sinus rhythm", "Sinus\nrhythm"), ("AF vs PAC and PVC", "PAC,\nPVC"), ("AF vs SVT and VT", "SVT,\nVT"), ("AF vs all others", "All\nothers"))
    for i, (name, d, color, marker) in enumerate(ways):
        d = d[d.model == "gradient_boosting"].set_index("against")
        for j, (k, _) in enumerate(against):
            at = j + (i - 1.5) * 0.18
            ax.plot([at, at], [d.loc[k, "auc_lo"], d.loc[k, "auc_hi"]], color=color, lw=0.9)
            ax.plot(at, d.loc[k, "auc"], marker, color=color, ms=3.8 if marker != "D" else 3.2, label=name if j == 0 else None)
    for j in range(3):
        ax.plot([j + 0.5] * 2, [0.58, 1.01], color=PALE, lw=0.4)
    ax.set_xticks(range(4), [x for _, x in against])
    ax.tick_params(axis="x", length=0)
    ax.set(xlim=(-0.5, 3.5), ylim=(0.4, 1.01), ylabel="AUC on Fuwai PPG (AF against \u2026)")
    ax.legend(loc="lower left", fontsize=6.8, handletextpad=0.2, labelspacing=0.25, borderpad=0.1)
    w = pd.read_csv(output_dir / "vitaldb_rhythm.csv")
    ax = axes[2]
    for features, name, color, marker in (("sequence-26", "26 features", BLUE, "o"), ("interval-4", "4 features", GREEN, "D")):
        for against, line, short in (("all others", "-", "all others"), ("patterned ectopy", "--", "patterned ectopy")):
            d = w[(w.features == features) & (w.against == against) & (w.model == "gradient_boosting")].sort_values("seconds")
            at = np.log2(d.seconds / 10) + (0.04 if marker == "o" else -0.04)
            ax.plot(at, d.auc, marker=marker, ls=line, color=color, lw=1, ms=3.4, label=f"{name}, {short}")
            ax.vlines(at, d.auc_lo, d.auc_hi, color=color, lw=0.7)
    ax.set_xticks(np.log2(np.array([10, 30, 60, 120]) / 10), ("10", "30", "60", "120"))
    ax.set(xlabel="Window length (s)", ylabel="AUC on VitalDB RR intervals", ylim=(0.6, 1.01))
    ax.legend(loc="lower right", fontsize=6.8, handlelength=2.3, labelspacing=0.25, borderpad=0.1)
    for ax, tag, dx in zip(axes, "abc", (-0.2, -0.17, -0.22)):
        letter(ax, tag, dx=dx, dy=1.03)
    return fig


def fig_prv(output_dir=OUTPUT_DIR):
    """Pulse intervals of the PPG against RR intervals of the ECG (33 recordings with a usable pulse)."""
    from pipeline.prv_check import FAILED
    b = pd.read_csv(output_dir / "external_cache" / "prv_hrv_beats.csv")
    p = pd.read_csv(output_dir / "prv_hrv_by_patient.csv")
    b, p = b[~b.patient_id.isin(FAILED)], p[~p.patient_id.isin(FAILED)]
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 2.3), layout="constrained", width_ratios=[1, 1, 0.95, 1])
    for ax, label, tag in zip(axes, (0, 1), "ab"):
        d, (name, color, _) = b[b.target == label], CLASS[label]
        gap = 1000 * (d.pp - d.rr)
        ax.hexbin(d.rr, gap, gridsize=45, extent=(0.3, 1.6, -150, 150), bins="log", cmap="Blues" if label == 0 else "Oranges", linewidths=0.1)
        lo, hi = np.percentile(gap, [2.5, 97.5])
        for v in (lo, hi):
            ax.axhline(v, color=INK, lw=0.7, ls="--")
        ax.text(1.58, hi + 6, f"{hi:.0f} ms", ha="right", fontsize=7)
        ax.text(1.58, lo - 16, f"\u2212{-lo:.0f} ms", ha="right", fontsize=7)
        ax.set(xlabel="RR interval (s)", ylabel="PP \u2212 RR (ms)" if label == 0 else "", xlim=(0.3, 1.6), ylim=(-150, 150))
        ax.set_title(name, fontsize=8)
        letter(ax, tag, dx=-0.42 if label == 0 else -0.2, dy=1.03)
    axes[1].tick_params(labelleft=False)
    ax = axes[2]
    for i, (label, column) in enumerate(((0, "missed_beats"), (1, "missed_beats"), (1, "missed_after_other"), (1, "missed_after_short"))):
        v = np.sort(100 * p.loc[p.target == label, column].dropna())
        ax.plot(i + (np.arange(len(v)) % 5 - 2) * 0.09, v, CLASS[label][2], color=CLASS[label][1], ms=2.8, alpha=0.7, mew=0)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=INK, lw=1.3)
    ax.set_xticks(range(4), ("Non-AF,\nall", "AF,\nall", "AF, not\nshort", "AF,\nshort"), fontsize=6.8)
    ax.set(ylabel="R peaks without a pulse (%)", ylim=(-2, 82), xlim=(-0.5, 3.5))
    letter(ax, "c", dx=-0.32, dy=1.03)
    f = load(output_dir)
    f = f[~f.patient_id.isin(FAILED)]
    ax = axes[3]
    for label, (name, color, marker) in CLASS.items():
        d = f[f.target == label]
        ax.plot(d.rr_cv, d.pp_cv, marker, color=color, ms=1.8, mew=0, alpha=0.4, label=name)
    ax.plot([0, 0.6], [0, 0.6], color=INK, lw=0.7)
    ax.set(xlabel="CV of RR intervals (ECG)", ylabel="CV of PP intervals (PPG)", xlim=(0, 0.6), ylim=(0, 0.95))
    ax.legend(loc="upper right", handletextpad=0.1, markerscale=2.5, borderpad=0)
    letter(ax, "d", dx=-0.38, dy=1.03)
    return fig


def fig_groups(output_dir=OUTPUT_DIR):
    """Contribution of each group of baseline features."""
    d = pd.read_csv(output_dir / "feature_groups.csv")
    names = list(d.group.unique())
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2), layout="constrained", sharey=True)
    panels = (("alone", "AUC with this group alone", "a"), ("change", "Change in AUC without this group", "b"),
              ("permutation_loss", "Loss of AUC after permutation", "c"))
    lo = {"alone": "alone_min", "change": "change_min", "permutation_loss": "permutation_min"}
    for ax, (column, label, tag) in zip(axes, panels):
        for i, (model, (name, color, _, marker)) in enumerate((k, v) for k, v in CURVES.items() if k != "cnn"):
            r = d[d.model == model].set_index("group").loc[names]
            at = np.arange(len(names)) + (i - 1.5) * 0.17
            ax.hlines(at, r[lo[column]], r[lo[column].replace("min", "max")], color=color, lw=0.8)
            ax.plot(r[column], at, marker, color=color, ms=3.4, label=name)
        ax.axvline(0.5 if column == "alone" else 0, color=INK, lw=0.6)
        for j in range(len(names) - 1):
            ax.axhline(j + 0.5, color=PALE, lw=0.4)
        ax.set(xlabel=label)
        ax.tick_params(axis="y", length=0)
        letter(ax, tag, dx=-0.09, dy=1.02)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=4, handletextpad=0.1)
    return fig


def _reliability(ax, d, models):
    ax.plot([0, 1], [0, 1], color=PALE, lw=0.8, zorder=0)
    for (features, model), name, color, marker, line in models:
        r = d[(d.features == features) & (d.model == model) & (d.epochs >= 20)].sort_values("bin")
        ax.plot(r.predicted, r.observed, marker=marker, ls=line, color=color, lw=1, ms=3.4, label=name)
    ax.set(xlabel="Predicted probability of AF", ylabel="Observed share of AF", xlim=(0, 1), ylim=(0, 1))
    ax.set_xticks([0, .2, .4, .6, .8, 1])
    ax.set_yticks([0, .2, .4, .6, .8, 1])


MIX = ("sequence and waveform", "mean of CNN and GB")
RELIABLE = ((("waveform", "cnn"), "CNN", INK, "x", ":"), (("sequence-26", "gradient_boosting"), "GB, sequence", GREEN, "s", "--"),
            (MIX, "CNN+GB", ORANGE, "^", "-"))
LOCAL = ((("PPG-9", "random_forest"), "RF, PPG-9", GREY, "D"), (("sequence-26", "random_forest"), "RF, sequence", BLUE, "o"), (("waveform", "cnn"), "CNN", INK, "x"))


def _local(ax, d, column, label):
    """Median over 100 choices of the local patients, with the 5th and 95th percentile."""
    sizes = sorted(d.local_patients.unique())
    for i, (key, name, color, marker) in enumerate(LOCAL):
        r = d[(d.features == key[0]) & (d.model == key[1])]
        after = r[r.way == "recalibrated"].set_index("local_patients").loc[sizes]
        before = r[r.way == "unchanged"].set_index("local_patients")[column].median()
        at = np.arange(1, len(sizes) + 1) + (i - 1) * 0.14
        ax.vlines(at, after[column + "_p05"], after[column + "_p95"], color=color, lw=0.8)
        ax.plot(np.r_[(i - 1) * 0.14, at], np.r_[before, after[column]], marker=marker, color=color, lw=0.8, ms=3.4, label=name)
    ax.set_xticks(range(len(sizes) + 1), ["0", *map(str, sizes)])
    ax.set(xlabel="Local patients used for the correction", ylabel=label)


def fig_calibration(output_dir=OUTPUT_DIR):
    """Reliability in patients who were not used for training, and correction of the MIMIC models with patients of Fuwai."""
    c, d = pd.read_csv(output_dir / "calibration_curves.csv"), pd.read_csv(output_dir / "recalibration.csv")
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.45), layout="constrained")
    _reliability(axes[0], c[c.test == "both"], RELIABLE)
    axes[0].legend(loc="upper left", borderpad=0, handlelength=2)
    _local(axes[1], d, "ece", "Expected calibration error")
    _local(axes[2], d, "specificity", "Specificity at cut-off 0.5")
    axes[1].set_ylim(0, 0.45)
    axes[1].legend(loc="upper right", borderpad=0)
    for ax, tag in zip(axes, "abc"):
        letter(ax, tag, dx=-0.24, dy=1.02)
    return fig


def fig_conference_order(output_dir=OUTPUT_DIR):
    """Conference paper, Fig. 1: three segments, order against variability in VitalDB, AUC against premature beats."""
    from pipeline import external_data as xd
    from pipeline.beats import ppg_beats
    X, keys = xd.fuwai()
    where = {(k[1], k[2]): i for i, k in enumerate(keys)}
    patient, rows = typical_segments(output_dir)
    fig = plt.figure(figsize=(FULL, 2.3), layout="constrained")
    grid = fig.add_gridspec(3, 3, width_ratios=[1.0, 0.95, 1.25])
    for i, (rhythm, row) in enumerate(rows.items()):
        ax = fig.add_subplot(grid[i, 0])
        x = X[where[patient, row.epoch]]
        t, b = np.arange(len(x)) / xd.FS_HZ, ppg_beats(x, xd.FS_HZ)
        ax.plot(t, x, color=ORANGE if rhythm == "AF" else BLUE, lw=0.8)
        ax.plot(t[b], x[b] + 0.12, "v", color=INK, ms=2.8, mew=0)
        ax.set_title(f"{ {'sinus rhythm': 'Sinus rhythm'}.get(rhythm, rhythm)}, interval CV {row.pp_cv:.2f}", fontsize=7.5, pad=2)
        ax.set(xlim=(0, 10), ylim=(x.min() - 0.08, x.max() + 0.28), yticks=[])
        if i < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)")
        if i == 0:
            letter(ax, "a", dx=-0.13, dy=1.05)
        if i == 1:
            ax.set_ylabel("PPG (a.u.)")
    v = pd.read_csv(output_dir / "external_cache" / "VitalDB_rr_10s.csv")
    v = v[v.bad == 0]
    v["kind"] = v.rhythm.map({"N": "Normal rhythm", "AFIB/AFL": "AF or flutter", "Patterned Atrial Ectopy": "Patterned ectopy",
                              "Patterned Ventricular Ectopy": "Patterned ectopy"})
    each = v.dropna(subset=["kind"]).groupby(["kind", "patient_id"])[["rr_cv", "sample_entropy"]].median()
    ax = fig.add_subplot(grid[:, 1])
    for kind, color, marker in (("Normal rhythm", BLUE, "o"), ("Patterned ectopy", GREEN, "s"), ("AF or flutter", ORANGE, "^")):
        ax.plot(each.loc[kind].rr_cv, each.loc[kind].sample_entropy, marker, color=color, ms=2.6, mew=0, alpha=0.65, label=kind)
    ax.set(xlabel="CV of the RR intervals", ylabel="Sample entropy of the intervals", xlim=(-0.01, 0.62), ylim=(-0.12, 3.7))
    ax.legend(loc="upper right", handletextpad=0.1, markerscale=1.6, borderpad=0)
    letter(ax, "b", dx=-0.22, dy=1.02)
    pub, seq, old = (pd.read_csv(output_dir / f"{n}.csv") for n in ("published_detectors", "vitaldb_to_ppg", "external_test"))
    k = "AF vs PAC and PVC"
    old = old[(old.train == "MIMIC") & (old.test == "Fuwai") & (old.features == "PPG-9") & (old.model == "random_forest") & (old.comparison == k)].iloc[0]
    pick = lambda source, name: pub[(pub.test == f"Fuwai, trained on {source}") & (pub.method == name) & (pub.against == k)].iloc[0]
    mine = lambda source: seq[(seq.train == source) & (seq.test == "Fuwai") & (seq.features == "sequence-26") & (seq.model == "random_forest") & (seq.against == k)].iloc[0]
    lines = (("PPG-9, RF", (("PPG", old),)), ("COSEn", (("PPG", pick("MIMIC", "COSEn")), ("ECG", pick("VitalDB", "COSEn")))),
             ("RMSSD, entropy,\nTPR", (("PPG", pick("MIMIC", "RMSSD, entropy, TPR")), ("ECG", pick("VitalDB", "RMSSD, entropy, TPR")))),
             ("Interval sequence,\nRF (ours)", (("PPG", mine("MIMIC PPG")), ("ECG", mine("VitalDB ECG")))))
    ax = fig.add_subplot(grid[:, 2])
    look = {"PPG": ("Trained on PPG of 35 patients", BLUE, "o", -0.13), "ECG": ("Trained on ECG of 473 patients", ORANGE, "^", 0.13)}
    for i, (name, points) in enumerate(lines):
        for way, r in points:
            label, color, marker, shift = look[way]
            shift *= len(points) > 1
            ax.plot([r.auc_lo, r.auc_hi], [i + shift] * 2, color=color, lw=1)
            ax.plot(r.auc, i + shift, marker, color=color, ms=4, label=label if i == 1 else None)
    ax.set_yticks(range(len(lines)), [n for n, _ in lines])
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="AUC of AF against PAC and PVC (Fuwai PPG)", xlim=(0.62, 0.96), ylim=(len(lines) - 0.5, -1.5))
    ax.vlines([0.7, 0.8, 0.9], -0.45, len(lines) - 0.5, color=PALE, lw=0.4, zorder=0)
    ax.legend(loc="upper left", borderpad=0, handletextpad=0.2, labelspacing=0.3)
    letter(ax, "c", dx=-0.36, dy=1.02)
    return fig


def fig_conference_calibration(output_dir=OUTPUT_DIR):
    """Conference paper, Fig. 2."""
    c, d = pd.read_csv(output_dir / "calibration_curves.csv"), pd.read_csv(output_dir / "recalibration.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN + 0.1, 2.0), layout="constrained")
    _reliability(axes[0], c[c.test == "both"], RELIABLE)
    axes[0].legend(loc="upper left", borderpad=0, handlelength=1.8, fontsize=7)
    _local(axes[1], d, "ece", "Calibration error (ECE)")
    axes[1].set(ylim=(0, 0.52), xlabel="Local patients used")
    axes[1].legend(loc="upper right", borderpad=0, fontsize=7)
    for ax, tag in zip(axes, "ab"):
        letter(ax, tag, dx=-0.42, dy=1.03)
    return fig


FIGURES = {
    "fig2_roc": fig_roc, "fig3_patients": fig_patients, "fig4_failures": fig_failures, "fig5_external": fig_external,
    "figS1_signals": fig_signals, "figS2_patient_features": fig_patient_features, "figS3_auc": fig_auc,
    "figS4_protocol": fig_protocol, "figS7_preprocessing": fig_preprocessing,
    "figS8_importance": fig_importance, "figS9_calibration": fig_calibration,
    "conference_fig1": fig_conference_order, "conference_fig2": fig_conference_calibration,
    "fig6_sequence": fig_sequence, "figS5_prv": fig_prv, "figS6_groups": fig_groups,
}


def run(archive_dir=ARCHIVE_DIR, output_dir=OUTPUT_DIR):
    style()
    folder = PROJECT_ROOT.parent / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        argument = archive_dir if draw in (fig_signals, fig_failures, fig_preprocessing) else output_dir
        if draw in (fig_external, fig_roc, fig_sequence, fig_prv, fig_conference_order) and not (Path(output_dir) / "external_cache" / "Fuwai_pp_10s.csv").exists():
            continue                       # needs the public Fuwai segments and VitalDB, see README
        fig = draw(argument)
        fig.savefig(folder / f"{name}.png", bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
    print(f"Saved {len(FIGURES)} figures to {folder}")
