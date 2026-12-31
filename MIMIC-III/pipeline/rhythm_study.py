"""Can the sequence of beat intervals tell AF from other irregular rhythms?

The VitalDB arrhythmia database (Eun et al. 2026) gives the time of every R peak
and a rhythm label for 482 operations. No waveform is needed for this part.
Windows lie inside one stretch of a single rhythm. Patients (subjectid) are kept
apart. The same features are computed from the pulses detected in the PPG of
MIMIC and Fuwai, so that a model trained on ECG intervals can be tested on PPG.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

AF = "AFIB/AFL"
MAX_GAP_S, MIN_INTERVALS = 6.0, 5
BASIC = ["rr_mean", "rr_cv", "rr_nrmssd", "rr_tpr"]


def _autocorr(x, lag):
    x = x - x.mean()
    s = (x * x).sum()
    return (x[lag:] * x[:-lag]).sum() / s if len(x) > lag + 1 and s > 0 else 0.0


def _period_left(x, k):
    """Share of the interval variance that stays when a pattern of k beats is removed."""
    if len(x) < 2 * k or x.var() == 0:
        return 1.0
    rest = x.copy()
    for i in range(k):
        rest[i::k] -= x[i::k].mean()
    return (rest ** 2).sum() / max(len(x) - k, 1) / (((x - x.mean()) ** 2).sum() / (len(x) - 1))


def _coarse_entropy(x, r=0.06):
    """Sample entropy with m = 1 on intervals divided by their median."""
    n = len(x)
    if n < 4:
        return np.nan
    d = np.abs(x[:, None] - x[None]) <= r
    np.fill_diagonal(d, False)
    b = d[:-1, :-1].sum()
    a = (d[:-1, :-1] & d[1:, 1:]).sum()
    return -np.log(max(a, 0.5) / max(b, 0.5))


def interval_table(rr):
    """Twenty-six numbers that describe a sequence of intervals (s)."""
    med, mean = np.median(rr), rr.mean()
    q, d = rr / med, np.diff(rr)
    short, long_ = q < 0.85, q > 1.15
    pairs = short[:-1] & long_[1:]
    drop = np.zeros(len(rr), bool)
    drop[:-1] |= pairs
    drop[1:] |= pairs
    calm = q[~drop]
    turning = ((rr[1:-1] > rr[:-2]) & (rr[1:-1] > rr[2:])) | ((rr[1:-1] < rr[:-2]) & (rr[1:-1] < rr[2:]))
    hist = np.histogram(np.clip(q, 0.3, 1.9), bins=16, range=(0.3, 1.9))[0] / len(q)
    hist = hist[hist > 0]
    sd1, sd2 = d.std() / np.sqrt(2), np.sqrt(max(2 * rr.var() - d.var() / 2, 0))
    left = [_period_left(q, k) for k in (2, 3, 4)]
    z = (rr - mean) / rr.std() if rr.std() > 0 else np.zeros_like(rr)
    return {"rr_mean": mean, "rr_cv": rr.std(ddof=1) / mean, "rr_nrmssd": np.sqrt((d ** 2).mean()) / mean,
            "rr_tpr": turning.mean() if len(turning) else np.nan,
            "rr_mad": np.median(np.abs(q - 1)), "pnn50": (np.abs(d) > 0.05).mean(),
            "sd1": sd1 / mean, "sd2": sd2 / mean, "sd1_sd2": sd1 / sd2 if sd2 > 0 else np.nan,
            "skew": (z ** 3).mean(), "kurtosis": (z ** 4).mean(),
            "hist_entropy": -(hist * np.log(hist)).sum(), "sample_entropy": _coarse_entropy(q),
            "ac1": _autocorr(rr, 1), "ac2": _autocorr(rr, 2), "ac3": _autocorr(rr, 3),
            "regular": (np.abs(q - 1) < 0.08).mean(), "short": short.mean(), "long": long_.mean(),
            "short_long": pairs.mean(), "calm_cv": calm.std() / calm.mean() if len(calm) > 2 else np.nan,
            "shortest": q.min(), "longest": q.max(),
            "left2": left[0], "left3": left[1], "left4": left[2]}


RHYTHM = list(interval_table(np.array([.8, .9, .7, .8, 1.0, .8])))


def windows_of_case(path, subject, seconds, describe=interval_table):
    d = pd.read_csv(path, usecols=["time_second", "beat_type", "rhythm_label", "bad_signal_quality"])
    d["rhythm_label"] = d.rhythm_label.fillna("none")
    run = (d.rhythm_label != d.rhythm_label.shift()).cumsum()
    rows = []
    for _, part in d.groupby(run, sort=False):
        label = part.rhythm_label.iloc[0]
        if label in ("Noise", "none", "Unclassifiable"):
            continue
        t, bad, beat = part.time_second.to_numpy(), part.bad_signal_quality.to_numpy(), part.beat_type.to_numpy()
        for start in np.arange(t[0], t[-1] - seconds + 1e-9, seconds):
            i = (t >= start) & (t < start + seconds)
            rr = np.diff(t[i])
            if len(rr) < MIN_INTERVALS or rr.max() > MAX_GAP_S or rr.min() <= 0.15:
                continue
            rows.append({"case_id": int(Path(path).stem.split("_")[-1]), "patient_id": f"V{subject}", "start": start,
                         "rhythm": label, "target": int(label == AF), "bad": bad[i].mean(),
                         "ectopic": np.isin(beat[i], ["V", "S"]).mean(), **describe(rr)})
    return rows


def vitaldb_windows(folder, seconds, jobs=2, describe=interval_table):
    meta = pd.read_csv(Path(folder) / "metadata.csv", usecols=["case_id", "subjectid"]).set_index("case_id").subjectid
    files = sorted((Path(folder) / "Annotation_Files").glob("*.csv"))
    parts = Parallel(n_jobs=jobs)(delayed(windows_of_case)(f, meta[int(f.stem.split("_")[-1])], seconds, describe) for f in files)
    return pd.DataFrame([r for p in parts for r in p])


def ppg_table(X, frame, fs=125.0, jobs=2):
    """The same features from the pulses that MSPTDfast finds in 10-s PPG epochs."""
    from pipeline.beats import ppg_beats

    def one(x):
        rr = np.diff(ppg_beats(x, fs)) / fs
        return interval_table(rr) if len(rr) >= MIN_INTERVALS else {}
    rows = Parallel(n_jobs=jobs, batch_size=64)(delayed(one)(x) for x in X)
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(rows, columns=RHYTHM)], axis=1)


# ---- Analyses. Written down before any of them was scored: the two feature sets,
# the models with their usual settings, the cap on windows and the cut-off of 0.5.
SECONDS, PARTITIONS, CAP = (10, 30, 60, 120), 5, 20
ECTOPY = ("Patterned Atrial Ectopy", "Patterned Ventricular Ectopy")
GROUPS = {"all others": None, "normal rhythm": ("N",), "patterned ectopy": ECTOPY,
          "sinus node dysfunction and AV block": ("SND", "AVB"), "wandering or multifocal atrial rhythm": ("WAP/MAT",),
          "supraventricular tachyarrhythmia": ("SVTA",)}
SETS = {"interval-4": BASIC, "sequence-26": RHYTHM}


def capped(frame, n=CAP, seed=42):
    """At most n windows of each rhythm of a patient."""
    return (frame.sample(frac=1, random_state=seed).groupby(["patient_id", "rhythm"], sort=False).head(n)
            .sort_index().reset_index(drop=True))


def vital(cache, seconds):
    w = pd.read_csv(Path(cache) / f"VitalDB_rr_{seconds}s.csv")
    return w[w.bad == 0].reset_index(drop=True)


def _mean_rows(tables, scored, keys):
    """One row per table: mean over the partitions with a patient bootstrap."""
    from pipeline.external_validation import interval
    rows = []
    for name, m in scored.items():
        m = np.mean(m, axis=0)
        t = tables[name]
        rows.append({**keys, "against": name, "af_epochs": int(t.n1.sum()), "other_epochs": int(t.n0.sum()),
                     "other_patients": int((t.n0 > 0).sum()), **interval(m[0], "auc"),
                     **interval(m[1], "sensitivity"), **interval(m[2], "specificity")})
    return rows


def within_vitaldb(cache, out):
    """AF against the other rhythms of the operating room, patients kept apart, by window length."""
    from pipeline import evaluation as ev
    from pipeline.external_validation import Clusters
    rows = []
    for seconds in SECONDS:
        w = capped(vital(cache, seconds))
        y, g = w.target.to_numpy(int), w.patient_id.to_numpy()
        use = {k: None if v is None else ((y == 1) | w.rhythm.isin(v)).to_numpy() for k, v in GROUPS.items()}
        tables = {k: Clusters(y, g, False, u) for k, u in use.items()}
        for features, cols in SETS.items():
            X = w[cols].to_numpy(float)
            for model in ("logistic_regression", "gradient_boosting"):
                scored = {k: [] for k in tables}
                for seed in range(PARTITIONS):
                    s = ev.oof_scores(X, y, ev.patient_splits(y, g, seed), model)
                    for k, t in tables.items():
                        scored[k].append(t.score(s))
                rows += _mean_rows(tables, scored, {"seconds": seconds, "windows": len(w), "patients": w.patient_id.nunique(),
                                                    "features": features, "model": model})
                pd.DataFrame(rows).to_csv(out / "vitaldb_rhythm.csv", index=False)
                print(seconds, features, model, round(rows[-len(tables)]["auc"], 3), round(rows[-len(tables) + 2]["auc"], 3), flush=True)


def ppg_transfer(cache, out):
    """Trained on ECG intervals of 473 patients or on PPG intervals of MIMIC, tested on PPG of other hospitals."""
    from pipeline.external_validation import Clusters, comparisons
    from pipeline.machine_learning import make_model
    P = {n: pd.read_csv(Path(cache) / f"{n}_pp_10s.csv") for n in ("MIMIC", "Fuwai")}
    v, rows = capped(vital(cache, 10)), []
    for train, a in (("VitalDB ECG", v), ("MIMIC PPG", P["MIMIC"])):
        for test, b in P.items():
            if train.startswith(test):
                continue
            y, g, kinds = b.target.to_numpy(int), b.patient_id.to_numpy(), comparisons(b)
            if test == "MIMIC":
                kinds = {k: u for k, u in kinds.items() if "others" in k}
            tables = {k: Clusters(y, g, test == "MIMIC", None if u is None else u.to_numpy()) for k, u in kinds.items()}
            for features, cols in SETS.items():
                for model in ("logistic_regression", "random_forest", "svm", "gradient_boosting"):
                    s = make_model(model).fit(a[cols].to_numpy(float), a.target).predict_proba(b[cols].to_numpy(float))[:, 1]
                    np.save(Path(cache) / "oof" / f"{train.split()[0]}_to_{test}_{features}_{model}.npy", s)
                    rows += _mean_rows(tables, {k: [t.score(s)] for k, t in tables.items()},
                                       {"train": train, "test": test, "features": features, "model": model})
                    pd.DataFrame(rows).to_csv(out / "vitaldb_to_ppg.csv", index=False)
                    print(train, test, features, model, [round(r["auc"], 3) for r in rows[-len(tables):]], flush=True)


JOINT = (("both", "sequence-26", ("logistic_regression", "random_forest", "gradient_boosting")),
         ("both", "PPG-9 + sequence", ("logistic_regression", "random_forest", "gradient_boosting")),
         ("both+VitalDB", "sequence-26", ("logistic_regression", "gradient_boosting")))


def joint(cache, out, partitions=10, only=None):
    """The 126 patients with PPG: do interval-sequence features help, and does VitalDB as extra training data?

    The SVM, and the RF with VitalDB, were left out because of their training time. With only=(model, ...) the
    scores of these models are computed and stored, and no table is written.
    """
    from pipeline import evaluation as ev
    from pipeline.external_validation import Clusters, at_most, comparisons, within_hospitals
    from pipeline.machine_learning import make_model
    from pipeline.refined_features import PPG_FEATURES
    P = {}
    for n in ("MIMIC", "Fuwai"):
        a, b = pd.read_csv(Path(cache) / f"{n}_features.csv"), pd.read_csv(Path(cache) / f"{n}_pp_10s.csv")
        assert (a.patient_id == b.patient_id).all() and (a.epoch == b.epoch).all()
        # "sample_entropy" is also a baseline feature (of the waveform); here it means that of the intervals.
        P[n] = pd.concat([a.drop(columns=a.columns.intersection(RHYTHM)), b[RHYTHM]], axis=1).iloc[at_most(a)].reset_index(drop=True)
    first, both, v = len(P["MIMIC"]), pd.concat([P["MIMIC"], P["Fuwai"]], ignore_index=True), capped(vital(cache, 10))
    y, g = both.target.to_numpy(int), both.patient_id.to_numpy()
    kinds = {k: u for k, u in comparisons(both).items() if "accepted" not in k}
    tables = {k: Clusters(y, g, False, None if u is None else u.to_numpy()) for k, u in kinds.items()}
    for n in P:
        tables[f"{n} only"] = Clusters(y, g, False, (both.dataset == n).to_numpy())
    for table in tables.values():
        table.w = within_hospitals(both)
    folds = []
    for seed in range(partitions):
        parts = [ev.patient_splits(P[n].target.to_numpy(int), P[n].patient_id.to_numpy(), seed) for n in P]
        folds.append([(np.r_[a, first + c], np.r_[b, first + d]) for (a, b), (c, d) in zip(*parts)])
    sets = {"sequence-26": RHYTHM, "PPG-9 + sequence": PPG_FEATURES + RHYTHM}
    rows = []
    for name, features, models in JOINT:
        cols, extra = sets[features], name != "both"
        assert both[cols].shape[1] == len(set(cols)) == len(cols)
        X, Xv = both[cols].to_numpy(float), v[RHYTHM].to_numpy(float)
        for model in models:
            if only and model not in only:
                continue
            scored = {k: [] for k in tables}
            for seed in range(partitions):
                file = Path(cache) / "oof" / f"{name}_{features}_{model}_apart_{seed}.npy"
                if not file.exists():
                    s = np.full(len(y), np.nan)
                    for a, b in folds[seed]:
                        Xa, ya = (np.r_[X[a], Xv], np.r_[y[a], v.target.to_numpy(int)]) if extra else (X[a], y[a])
                        s[b] = make_model(model).fit(Xa, ya).predict_proba(X[b])[:, 1]
                    np.save(file, s)
                s = np.load(file)
                for k, t in tables.items():
                    scored[k].append(t.score(s))
            rows += _mean_rows(tables, scored, {"train": name, "features": features, "model": model})
            if not only:
                pd.DataFrame(rows).to_csv(out / "sequence_joint.csv", index=False)
            print(name, features, model, {r["against"]: round(float(r["auc"]), 3) for r in rows[-len(tables):]}, flush=True)


def run(folder=None, out=None):
    """All of the above. The unpacked VitalDB arrhythmia database belongs in external/VitalDB_arrhythmia."""
    from pipeline.config import OUTPUT_DIR, PROJECT_ROOT
    folder, out = Path(folder or PROJECT_ROOT / "external" / "VitalDB_arrhythmia"), Path(out or OUTPUT_DIR)
    cache = out / "external_cache"
    if not (folder / "metadata.csv").exists():
        print(f"Skipped: the VitalDB arrhythmia database is not in {folder} (see README).")
        return
    for seconds in SECONDS:
        file = cache / f"VitalDB_rr_{seconds}s.csv"
        if not file.exists():
            vitaldb_windows(folder, seconds).to_csv(file, index=False)
    from pipeline import external_data as xd
    for name, loader in (("MIMIC", xd.mimic), ("Fuwai", xd.fuwai)):
        file = cache / f"{name}_pp_10s.csv"
        if not file.exists():
            keys = pd.read_csv(cache / f"{name}_features.csv", usecols=["dataset", "patient_id", "epoch", "rhythm", "target", "sqi"])
            ppg_table(loader()[0], keys).to_csv(file, index=False)
    ppg_transfer(cache, out)
    within_vitaldb(cache, out)
    joint(cache, out)
