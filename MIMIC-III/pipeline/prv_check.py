"""Do pulse-to-pulse (PP) intervals of the PPG equal the RR intervals of the ECG?

MIMIC PERform AF holds both signals, sampled together at 125 Hz. Pulses are
matched one to one with R peaks within 150 ms after removing one constant delay
per recording (as in signal_audit_by_patient.csv). An interval is compared only
if both of its R peaks have a pulse and no pulse or R peak lies in between.
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from pipeline import evaluation as ev
from pipeline.beats import AGREEMENT_TOLERANCE_S, bandpass, beat_agreement, ecg_beats, interval_features, ppg_beats
from pipeline.config import ARCHIVE_DIR, OUTPUT_DIR
from pipeline.data_loader import discover_records, read_signal

FAILED = ("p062160", "p087675")
PP4 = ["pp_mean_s", "pp_cv", "pp_nrmssd", "pp_tpr"]


def match(p, r, delay, fs):
    """Index of the pulse that belongs to each R peak, -1 if there is none."""
    tol, out, i, j = AGREEMENT_TOLERANCE_S * fs, np.full(len(r), -1), 0, 0
    q = p - delay * fs
    while i < len(q) and j < len(r):
        gap = q[i] - r[j]
        if abs(gap) <= tol:
            out[j] = i
            i, j = i + 1, j + 1
        elif gap < 0:
            i += 1
        else:
            j += 1
    return out


def run(archive_dir=ARCHIVE_DIR, output_dir=OUTPUT_DIR):
    beats, rows = [], []
    for rec in discover_records(archive_dir):
        fs = rec.sampling_rate_hz
        p = ppg_beats(bandpass(read_signal(rec.data_path, "ppg")[0], fs), fs)
        r = ecg_beats(read_signal(rec.data_path, "ecg")[0], fs)
        delay = beat_agreement(p, r, fs)["delay_s"]
        m = match(p, r, delay, fs)
        ok = (m[:-1] >= 0) & (m[1:] == m[:-1] + 1)
        rr = np.diff(r)[ok] / fs
        pp = (p[m[1:][ok]] - p[m[:-1][ok]]) / fs
        before = np.r_[np.nan, np.diff(r) / fs]           # interval that ends at each R peak
        lost, short = m < 0, before < 0.8 * np.median(np.diff(r) / fs)
        beats.append(pd.DataFrame({"patient_id": rec.patient_id, "target": rec.target, "rr": rr, "pp": pp}))
        d = 1000 * (pp - rr)
        f_rr, f_pp = (interval_features(np.cumsum(np.r_[0, v]), 1.0, "x") for v in (rr, pp))
        arrival = (p[m[m >= 0]] - r[m >= 0]) / fs
        rows.append({"patient_id": rec.patient_id, "target": rec.target, "r_peaks": len(r), "pulses": len(p),
                     "intervals": len(d), "delay_s": delay, "arrival_sd_ms": 1000 * arrival.std(ddof=1),
                     "bias_ms": d.mean(), "sd_ms": d.std(ddof=1), "mae_ms": np.abs(d).mean(),
                     "within_30ms": (np.abs(d) <= 30).mean(), "correlation": np.corrcoef(pp, rr)[0, 1],
                     "missed_beats": lost.mean(), "extra_pulses": 1 - (m >= 0).sum() / len(p),
                     "missed_after_short": lost[short].mean() if short.sum() >= 20 else np.nan,
                     "missed_after_other": lost[~short].mean(),
                     "cv_rr": np.std(rr, ddof=1) / rr.mean(), "cv_pp": np.std(pp, ddof=1) / pp.mean(),
                     "nrmssd_rr": f_rr["x_nrmssd"], "nrmssd_pp": f_pp["x_nrmssd"]})
    patients = pd.DataFrame(rows)
    patients.to_csv(output_dir / "prv_hrv_by_patient.csv", index=False)
    pd.concat(beats).to_csv(output_dir / "external_cache" / "prv_hrv_beats.csv", index=False)
    use = patients[~patients.patient_id.isin(FAILED)]
    table = []
    for c in patients.columns[2:]:
        a, b = use[use.target == 1][c].dropna(), use[use.target == 0][c].dropna()
        table.append({"quantity": c, **{f"{n}_{q}": v.quantile(k) for n, v in (("af", a), ("non_af", b))
                                        for q, k in (("median", .5), ("q1", .25), ("q3", .75), ("min", 0), ("max", 1))},
                      "p": mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan, "n_af": len(a), "n_non": len(b)})
    pd.DataFrame(table).to_csv(output_dir / "prv_hrv_summary.csv", index=False)
    epochs(output_dir)
    return patients


def epochs(output_dir=OUTPUT_DIR, partitions=20):
    """Interval features of the 30-s epochs from both signals, and what a classifier makes of them."""
    f = ev.load(output_dir)
    rows = []
    for part, keep in (("all", np.ones(len(f), bool)), ("without failed", ~f.patient_id.isin(FAILED).to_numpy()),
                       ("accepted", (f.sqi >= ev.SQI_THRESHOLD).to_numpy())):
        for label, name in ((1, "AF"), (0, "non-AF")):
            g = f[keep & (f.target == label)]
            for a, b in (("pp_mean_s", "rr_mean_s"), ("pp_cv", "rr_cv"), ("pp_nrmssd", "rr_nrmssd")):
                x = g[[a, b]].dropna()
                d = x[a] - x[b]
                rows.append({"epochs": part, "class": name, "feature": a[3:], "n": len(x), "median_ppg": x[a].median(),
                             "median_ecg": x[b].median(), "bias": d.mean(), "loa_low": d.mean() - 1.96 * d.std(),
                             "loa_high": d.mean() + 1.96 * d.std(), "spearman": spearmanr(x[a], x[b])[0]})
    pd.DataFrame(rows).to_csv(output_dir / "prv_hrv_epochs.csv", index=False)
    y, groups, out, scores = f.target.to_numpy(int), f.patient_id.to_numpy(), [], {}
    for name, cols in (("PP-4", PP4), ("RR-4", ev.FEATURE_SETS["ECG-4 (RR intervals)"])):
        X = f[cols].to_numpy(float)
        for model in ("logistic_regression", "random_forest", "svm", "gradient_boosting"):
            aucs = [ev.roc_auc_score(y, ev.oof_scores(X, y, ev.patient_splits(y, groups, s), model)) for s in range(partitions)]
            s = ev.oof_scores(X, y, ev.patient_splits(y, groups), model)
            scores[name, model] = s
            out.append({"features": name, "model": model, "median_auc": np.median(aucs), "auc_p2_5": np.percentile(aucs, 2.5),
                        "auc_p97_5": np.percentile(aucs, 97.5), **ev.with_ci(y, s, (s >= .5).astype(int), groups)})
            print(name, model, round(out[-1]["median_auc"], 3), round(out[-1]["auc"], 3), flush=True)
    out = pd.DataFrame(out)
    diff = {m: ev.paired_auc_difference(y, scores["PP-4", m], scores["RR-4", m], groups) for m in out.model.unique()}
    for k in ("difference", "lo", "hi"):
        out[f"pp_minus_rr_{k}"] = [diff[m][k] if n == "PP-4" else np.nan for n, m in zip(out.features, out.model)]
    out.to_csv(output_dir / "prv_hrv_classification.csv", index=False)
