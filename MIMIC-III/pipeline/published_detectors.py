"""Published interval-based AF detectors, run on the same patients and folds as the other models.

1. Coefficient of sample entropy, COSEn (Lake and Moorman 2011): m = 1, tolerance 30 ms, widened until at least
   five template matches of length m + 1 are found. One number, used as the score. The cut-off comes from the
   training patients.
2. RMSSD, Shannon entropy and turning point ratio (Dash et al. 2009): the three statistics of the original
   rule, combined by logistic regression instead of three fixed limits, because the limits were set for windows
   of 128 beats. The entropy uses 16 bins between the shortest and the longest interval. No outliers are removed,
   since a 10-s window has only about 8 to 25 beats.

The intervals are the PP intervals of the PPG (MSPTDfast), as for the sequence features.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pipeline import evaluation as ev
from pipeline.config import OUTPUT_DIR, PROJECT_ROOT
from pipeline.machine_learning import make_model
from pipeline.rhythm_study import MIN_INTERVALS, capped, vitaldb_windows

METHODS = {"COSEn": ["cosen"], "RMSSD, entropy, TPR": ["nrmssd", "shannon", "tpr"]}
STEP, MATCHES = 0.005, 5


def cosen(rr, r=0.030):
    """Lake and Moorman 2011: sample entropy + ln(2r) - ln(mean interval), with a minimum numerator count."""
    d = np.abs(rr[:, None] - rr[None])
    i, j = np.triu_indices(len(rr) - 1, 1)
    first, both = d[i, j], np.maximum(d[i, j], d[i + 1, j + 1])
    if len(both) < MATCHES:
        return np.nan
    if (both <= r).sum() < MATCHES:                     # smallest tolerance on the grid with enough matches
        r += STEP * np.ceil((np.partition(both, MATCHES - 1)[MATCHES - 1] - r) / STEP - 1e-9)
    return -np.log((both <= r + 1e-12).sum() / (first <= r + 1e-12).sum()) + np.log(2 * r) - np.log(rr.mean())


def dash(rr, bins=16):
    p = np.histogram(rr, bins=bins, range=(rr.min(), rr.max() + 1e-9))[0] / len(rr)
    p = p[p > 0]
    a, b, c = rr[:-2], rr[1:-1], rr[2:]
    return {"nrmssd": np.sqrt((np.diff(rr) ** 2).mean()) / rr.mean(), "shannon": -(p * np.log(p)).sum() / np.log(bins),
            "tpr": (((b > a) & (b > c)) | ((b < a) & (b < c))).mean()}


def describe(rr):
    return {"cosen": cosen(rr), **dash(rr)}


def table(X, fs=125.0):
    from pipeline.beats import ppg_beats

    def one(x):
        rr = np.diff(ppg_beats(x, fs)) / fs
        return describe(rr) if len(rr) >= MIN_INTERVALS else {}
    return pd.DataFrame(Parallel(n_jobs=2, batch_size=64)(delayed(one)(x) for x in X), columns=["cosen", "nrmssd", "shannon", "tpr"])


def fit_predict(X, y, train, test):
    """Logistic regression with class weights. For one statistic it only turns the value into a probability."""
    return make_model("logistic_regression").fit(X[train], y[train]).predict_proba(X[test])[:, 1]


def run(output_dir=OUTPUT_DIR, folder=None):
    from pipeline import external_data as xd
    from pipeline.external_validation import Clusters, at_most, comparisons, interval, within_hospitals
    out, cache = Path(output_dir), Path(output_dir) / "external_cache"
    if not (cache / "Fuwai_pp_10s.csv").exists():
        print("Skipped: needs the Fuwai segments (see README).")
        return
    P = {}
    for name, loader in (("MIMIC", xd.mimic), ("Fuwai", xd.fuwai)):
        file = cache / f"{name}_published_detectors.csv"
        if not file.exists():
            table(loader()[0]).to_csv(file, index=False)
        keys = pd.read_csv(cache / f"{name}_features.csv", usecols=["dataset", "patient_id", "epoch", "rhythm", "target", "sqi"])
        P[name] = pd.concat([keys, pd.read_csv(file)], axis=1)
    rows = []

    def add(kinds, tables, scores, keys):
        for k in kinds:
            m = np.mean([tables[k].score(s) for s in scores], axis=0)
            rows.append({**keys, "against": k, **interval(m[0], "auc"), **interval(m[1], "sensitivity"), **interval(m[2], "specificity")})

    # Trained on the PPG of MIMIC or on the RR intervals of VitalDB, tested on Fuwai.
    file = cache / "VitalDB_published_detectors.csv"
    if not file.exists():
        vitaldb_windows(folder or PROJECT_ROOT / "external" / "VitalDB_arrhythmia", 10, describe=describe).to_csv(file, index=False)
    v = pd.read_csv(file)
    b = P["Fuwai"]
    y, g = b.target.to_numpy(int), b.patient_id.to_numpy()
    kinds = comparisons(b)
    tables = {k: Clusters(y, g, False, None if u is None else u.to_numpy()) for k, u in kinds.items()}
    for source, a in (("MIMIC", P["MIMIC"]), ("VitalDB", capped(v[v.bad == 0].reset_index(drop=True)))):
        for name, cols in METHODS.items():
            s = make_model("logistic_regression").fit(a[cols].to_numpy(float), a.target).predict_proba(b[cols].to_numpy(float))[:, 1]
            np.save(cache / "oof" / f"{source}_to_Fuwai_published_{name.split(',')[0]}.npy", s)
            add(kinds, tables, [s], {"test": f"Fuwai, trained on {source}", "method": name})
            for model in ("logistic_regression", "random_forest", "svm", "gradient_boosting"):
                own = np.load(cache / "oof" / f"{source}_to_Fuwai_sequence-26_{model}.npy")
                for k in kinds:
                    rows.append({"test": f"Fuwai, trained on {source}", "method": f"{model}, sequence-26 minus {name}", "against": k,
                                 **interval(tables[k].score(own)[0] - tables[k].score(s)[0], "auc")})
    # Trained and tested on both hospitals, the same ten partitions as the other models.
    Q = {n: p.iloc[at_most(p)].reset_index(drop=True) for n, p in P.items()}
    first, both = len(Q["MIMIC"]), pd.concat(Q.values(), ignore_index=True)
    y, g = both.target.to_numpy(int), both.patient_id.to_numpy()
    kinds = {k: u for k, u in comparisons(both).items() if "accepted" not in k}
    tables = {k: Clusters(y, g, False, None if u is None else u.to_numpy()) for k, u in kinds.items()}
    for t in tables.values():
        t.w = within_hospitals(both)
    for name, cols in METHODS.items():
        X, scores = both[cols].to_numpy(float), []
        for seed in range(10):
            s = np.full(len(y), np.nan)
            for (tr, te), (tr2, te2) in zip(*(ev.patient_splits(q.target.to_numpy(int), q.patient_id.to_numpy(), seed) for q in Q.values())):
                test = np.r_[te, first + te2]
                s[test] = fit_predict(X, y, np.r_[tr, first + tr2], test)
            np.save(cache / "oof" / f"both_published_{name.split(',')[0]}_apart_{seed}.npy", s)
            scores.append(s)
        add(kinds, tables, scores, {"test": "126 patients", "method": name})
        # Difference to our models in the same resamples of the patients.
        ours = {"GB, sequence-26": [np.load(cache / "oof" / f"both_sequence-26_gradient_boosting_apart_{i}.npy") for i in range(10)]}
        ours["mean of CNN and GB"] = [(s + np.load(cache / "oof" / f"both_waveform_cnn_apart_{i}.npy")) / 2 for i, s in enumerate(ours["GB, sequence-26"])]
        for label, other in ours.items():
            for k in kinds:
                d = np.mean([tables[k].score(p)[0] - tables[k].score(q)[0] for p, q in zip(other, scores)], axis=0)
                rows.append({"test": "126 patients", "method": f"{label} minus {name}", "against": k, **interval(d, "auc")})
    result = pd.DataFrame(rows)
    result.to_csv(out / "published_detectors.csv", index=False)
    return result


def premature_beats(output_dir=OUTPUT_DIR):
    """Share of the PAC and PVC segments that each detector calls AF at the cut-off of 0.5, and its sensitivity."""
    from pipeline.external_validation import Clusters, at_most, within_hospitals
    out, cache = Path(output_dir), Path(output_dir) / "external_cache"
    P = {n: pd.read_csv(cache / f"{n}_features.csv", usecols=["dataset", "patient_id", "epoch", "rhythm", "target", "sqi"]) for n in ("MIMIC", "Fuwai")}
    both = pd.concat([p.iloc[at_most(p)] for p in P.values()], ignore_index=True)
    load = lambda name: np.load(cache / "oof" / f"{name}.npy")
    ten = lambda name: [load(f"both_{name}_apart_{i}") for i in range(10)]
    joint = {"PPG-9, RF": ten("PPG-9_random_forest"), "COSEn": ten("published_COSEn"), "RMSSD, entropy, TPR": ten("published_RMSSD"),
             "sequence-26, RF": ten("sequence-26_random_forest"), "sequence-26, GB": ten("sequence-26_gradient_boosting"), "CNN": ten("waveform_cnn")}
    joint["mean of CNN and GB"] = [(a + b) / 2 for a, b in zip(joint["CNN"], joint["sequence-26, GB"])]
    wide = pd.read_csv(cache / "scores_MIMIC_to_Fuwai.csv", usecols=["PPG-9|random_forest", "waveform|cnn"])
    external = {"PPG-9, RF": [wide["PPG-9|random_forest"].to_numpy()], "CNN": [wide["waveform|cnn"].to_numpy()],
                "COSEn": [load("MIMIC_to_Fuwai_published_COSEn")], "RMSSD, entropy, TPR": [load("MIMIC_to_Fuwai_published_RMSSD")],
                "sequence-26, RF": [load("MIMIC_to_Fuwai_sequence-26_random_forest")]}
    vital = {"COSEn": [load("VitalDB_to_Fuwai_published_COSEn")], "RMSSD, entropy, TPR": [load("VitalDB_to_Fuwai_published_RMSSD")],
             "sequence-26, RF": [load("VitalDB_to_Fuwai_sequence-26_random_forest")]}
    rows = []
    for test, frame, detectors in (("126 patients", both, joint), ("Fuwai, trained on MIMIC", P["Fuwai"], external), ("Fuwai, trained on VitalDB", P["Fuwai"], vital)):
        y, g = frame.target.to_numpy(int), frame.patient_id.to_numpy()
        use = {"sensitivity": y == 1, **{k: frame.rhythm.isin(v).to_numpy() for k, v in
               (("PAC and PVC", ("PAC", "PVC")), ("PAC", ("PAC",)), ("PVC", ("PVC",)), ("sinus rhythm", ("sinus rhythm",)), ("SVT and VT", ("SVT", "VT")))}}
        member = np.searchsorted(np.unique(g), g)
        t = Clusters(y, g, False)
        w = within_hospitals(both) if test == "126 patients" else t.w
        for name, scores in detectors.items():
            row = {"test": test, "detector": name}
            for kind, u in use.items():
                n = w @ np.bincount(member[u], minlength=w.shape[1])
                v = np.mean([w @ np.bincount(member[u], (s[u] >= .5).astype(float), w.shape[1]) / n for s in scores], axis=0)
                lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
                key = kind if kind == "sensitivity" else f"called AF, {kind}"
                row |= {key: v[0], f"{key}_lo": lo, f"{key}_hi": hi}
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(out / "premature_beats.csv", index=False)
    return result
