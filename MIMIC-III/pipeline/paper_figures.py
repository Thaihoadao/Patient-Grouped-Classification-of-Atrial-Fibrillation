"""Figs. 2-5 of the paper and S1-S2 of the supplement, drawn from saved outputs and the raw recordings.

Fig. 1 is a draw.io drawing, see paper/fig1_methods.drawio.
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.metrics import roc_auc_score, roc_curve

from pipeline.beats import bandpass, ecg_beats, ppg_beats
from pipeline.config import ARCHIVE_DIR, OUTPUT_DIR
from pipeline.data_loader import discover_records, read_signal
from pipeline.evaluation import SQI_THRESHOLD, load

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
        for idx, lab, c, m, ls in ((beats, "PPG pulse interval", color, marker, "-"),
                                   (rpk, "ECG RR interval", INK, "x", ":")):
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


def fig_importance(output_dir=OUTPUT_DIR):
    d = pd.read_csv(output_dir / "feature_importance.csv").sort_values("mean_importance")
    fig, ax = plt.subplots(figsize=(COLUMN, 3.3), layout="constrained")
    y = np.arange(len(d))
    ax.barh(y, d.mean_importance, xerr=d.std_importance, height=0.7,
            color=[BLUE if v >= 0.05 else PALE for v in d.mean_importance],
            error_kw={"lw": 0.8, "ecolor": INK})
    ax.set_yticks(y, d.feature)
    ax.set(xlabel="Mean Gini importance (error bar: SD, 5 folds)", ylim=(-0.7, len(d) - 0.3), xlim=(0, 0.4))
    return fig


FIGURES = {
    "fig2_patients": fig_patients, "fig3_failures": fig_failures, "fig4_external": fig_external,
    "figS1_signals": fig_signals, "figS2_patient_features": fig_patient_features, "figS3_auc": fig_auc,
    "figS4_protocol": fig_protocol, "importance_not_in_paper": fig_importance,
}


def run(archive_dir=ARCHIVE_DIR, output_dir=OUTPUT_DIR):
    style()
    folder = Path(output_dir) / "paper_figures"
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        argument = archive_dir if draw in (fig_signals, fig_failures) else output_dir
        if draw is fig_external and not (Path(output_dir) / "external_cache").exists():
            continue                       # needs the public Fuwai segments, see external_data.py
        fig = draw(argument)
        fig.savefig(folder / f"{name}.png")
        plt.close(fig)
    print(f"Saved {len(FIGURES)} figures to {folder}")
