"""Every metric for the main results, from the saved out-of-fold scores (nothing is trained).

Recall, specificity, precision, negative predictive value, F1, Matthews
correlation, balanced accuracy, accuracy, AUC, area under the precision-recall
curve, Brier score and expected calibration error (10 bins), each with a patient
bootstrap. Several partitions of the same patients are averaged. Also writes the
confusion matrices and the composition of the folds.
"""
import numpy as np
import pandas as pd

from pipeline import evaluation as ev
from pipeline.config import OUTPUT_DIR, RANDOM_SEED

BINS = 10


def draws(y, groups, strata, n=ev.N_BOOT):
    """Row 0 is the data itself; the others say how often each patient is drawn."""
    names, rng = np.unique(groups), np.random.default_rng(RANDOM_SEED)
    w = np.zeros((n, len(names)), int)
    label = np.array([strata[groups == g][0] for g in names])
    for k in np.unique(label):
        idx = np.flatnonzero(label == k)
        w[:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), n)
    return names, np.vstack([np.ones(len(names), int), w])


def all_metrics(y, s, member, w):
    """Rows: metrics. Columns: the data and its resamples. member: patient number of every epoch."""
    k = w.shape[1]
    total = lambda v: np.bincount(member, v, k)
    called = s >= .5
    tp, fn, fp, tn = (w @ total(v.astype(float)) for v in (called & (y == 1), ~called & (y == 1), called & (y == 0), ~called & (y == 0)))
    n = tp + fn + fp + tn
    brier = w @ total((s - y) ** 2) / n
    bins = np.minimum((s * BINS).astype(int), BINS - 1)
    ece = sum(np.abs(w @ total(np.where(bins == b, s - y, 0.))) for b in range(BINS)) / n
    order = np.argsort(-s, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(s[order])), len(s) - 1]          # ties count together
    auc, ap = np.empty(len(w)), np.empty(len(w))
    for a in range(0, len(w), 200):
        c = w[a:a + 200][:, member[order]]
        p = np.cumsum(c * y[order], axis=1)[:, last].astype(float)
        q = np.cumsum(c * (1 - y[order]), axis=1)[:, last].astype(float)
        dp, dq = np.diff(p, axis=1, prepend=0), np.diff(q, axis=1, prepend=0)
        auc[a:a + 200] = (dq * (p - dp / 2)).sum(1) / (p[:, -1] * q[:, -1])
        ap[a:a + 200] = (dp * p / np.maximum(p + q, 1)).sum(1) / p[:, -1]
    recall, spec, prec, npv = tp / (tp + fn), tn / (tn + fp), tp / (tp + fp), tn / (tn + fn)
    mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"recall": recall, "specificity": spec, "precision": prec, "npv": npv, "f1": 2 * tp / (2 * tp + fp + fn), "mcc": mcc,
            "balanced_accuracy": (recall + spec) / 2, "accuracy": (tp + tn) / n, "auc": auc, "auprc": ap, "brier": brier, "ece": ece}, (tp[0], fn[0], fp[0], tn[0])


def report(name, y, scores, groups, strata):
    names, w = draws(y, groups, strata)
    member = np.searchsorted(names, groups)
    parts = [all_metrics(y, s, member, w) for s in scores]
    row = {**name, "patients": len(names), "epochs": len(y), "af_epochs": int(y.sum()), "partitions": len(scores),
           **dict(zip(("tp", "fn", "fp", "tn"), np.mean([p[1] for p in parts], axis=0)))}
    for m in parts[0][0]:
        v = np.mean([p[0][m] for p in parts], axis=0)
        row |= {m: v[0], f"{m}_lo": np.percentile(v[1:], 2.5), f"{m}_hi": np.percentile(v[1:], 97.5)}
    return row


def paired(output_dir=OUTPUT_DIR):
    """Differences in AUC between two ways, with the same resampled patients."""
    from pipeline.external_validation import Clusters, at_most, comparisons, interval, within_hospitals
    cache, rows = output_dir / "external_cache", []
    f = pd.read_csv(cache / "Fuwai_pp_10s.csv", usecols=["patient_id", "epoch", "rhythm", "target", "sqi"])
    old = pd.read_csv(cache / "scores_MIMIC_to_Fuwai.csv")
    assert (old.patient_id == f.patient_id).all() and (old.epoch == f.epoch).all()
    y, g = f.target.to_numpy(int), f.patient_id.to_numpy()
    for against, use in comparisons(f).items():
        table = Clusters(y, g, False, None if use is None else use.to_numpy())
        for model in ("logistic_regression", "random_forest", "svm", "gradient_boosting"):
            new = {k: table.score(np.load(cache / "oof" / f"{k}_to_Fuwai_sequence-26_{model}.npy"))[0] for k in ("MIMIC", "VitalDB")}
            base = table.score(old[f"PPG-9|{model}"].to_numpy())[0]
            rows += [{"tested_on": "Fuwai", "against": against, "model": model, "difference": f"sequence-26 from {k} minus PPG-9 from MIMIC",
                      **interval(v - base, "auc")} for k, v in new.items()]
            rows.append({"tested_on": "Fuwai", "against": against, "model": model, "difference": "sequence-26 from VitalDB minus from MIMIC",
                         **interval(new["VitalDB"] - new["MIMIC"], "auc")})
    parts = {n: (lambda t: t.iloc[at_most(t)])(pd.read_csv(cache / f"{n}_features.csv", usecols=["dataset", "patient_id", "epoch", "rhythm", "target", "sqi"]))
             for n in ("MIMIC", "Fuwai")}
    b = pd.concat(parts.values(), ignore_index=True)
    y, g = b.target.to_numpy(int), b.patient_id.to_numpy()
    load = lambda f, m: [np.load(cache / "oof" / f"both_{f}_{m}_apart_{k}.npy") for k in range(10)]
    cnn, gb, nine = load("waveform", "cnn"), load("sequence-26", "gradient_boosting"), load("PPG-9", "gradient_boosting")
    mean = [(u + v) / 2 for u, v in zip(cnn, gb)]
    weights = within_hospitals(b)
    kinds = {**{k: u for k, u in comparisons(b).items() if "accepted" not in k}, **{f"{n} only": b.dataset == n for n in parts}}
    for against, use in kinds.items():
        table = Clusters(y, g, False, None if use is None else use.to_numpy())
        table.w = weights
        a = {k: np.mean([table.score(s)[0] for s in v], axis=0) for k, v in (("CNN", cnn), ("GB sequence", gb), ("GB PPG-9", nine), ("mean", mean))}
        rows += [{"tested_on": "126 patients", "against": against, "model": "", "difference": f"{p} minus {q}", **interval(a[p] - a[q], "auc")}
                 for p, q in (("GB sequence", "GB PPG-9"), ("CNN", "GB sequence"), ("mean", "CNN"))]
        rows += [{"tested_on": "126 patients", "against": against, "model": k, "difference": "AUC", **interval(v, "auc")} for k, v in a.items()]
    pd.DataFrame(rows).to_csv(output_dir / "paired_sequence_differences.csv", index=False)
    return pd.DataFrame(rows)


def run(output_dir=OUTPUT_DIR):
    from pipeline.external_validation import at_most
    cache, rows = output_dir / "external_cache", []
    keys = ["patient_id", "record_id", "target", "window_index"]
    a = pd.read_csv(output_dir / "eval_oof_scores.csv").merge(pd.read_csv(output_dir / "extra_oof_scores.csv"), on=keys, validate="one_to_one")
    y, g = a.target.to_numpy(int), a.patient_id.to_numpy()
    for features in ("PPG-20 (baseline)", "PPG-9 (scale-free)", "PPG waveform"):
        for model in ("logistic_regression", "random_forest", "svm", "gradient_boosting", "cnn"):
            if f"{features}|{model}" in a:
                rows.append(report({"test": "MIMIC, 30 s", "features": features.split(" (")[0], "model": model}, y,
                                   [a[f"{features}|{model}"].to_numpy()], g, y))
    parts = {n: (lambda f: f.iloc[at_most(f)])(pd.read_csv(cache / f"{n}_features.csv", usecols=["dataset", "patient_id", "epoch", "rhythm", "target", "sqi"]))
             for n in ("MIMIC", "Fuwai")}
    b = pd.concat(parts.values(), ignore_index=True)
    y, g = b.target.to_numpy(int), b.patient_id.to_numpy()
    strata = (b.dataset + np.where(b.dataset == "MIMIC", b.target.astype(str), "")).to_numpy()
    four = ("logistic_regression", "random_forest", "svm", "gradient_boosting")
    load = lambda f, m: [np.load(cache / "oof" / f"both_{f}_{m}_apart_{k}.npy") for k in range(10)]
    jobs = [(f, m) for f in ("PPG-20", "PPG-9") for m in four] + [(f, m) for f in ("sequence-26", "PPG-9 + sequence") for m in four if m != "svm"]
    for features, model in jobs + [("waveform", "cnn"), ("sequence and waveform", "mean of GB and CNN")]:
        s = load(features, model) if model != "mean of GB and CNN" else [
            (u + v) / 2 for u, v in zip(load("sequence-26", "gradient_boosting"), load("waveform", "cnn"))]
        for test, use in (("126 patients, 10 s", np.ones(len(b), bool)), *((f"{n} part", (b.dataset == n).to_numpy()) for n in parts)):
            rows.append(report({"test": test, "features": features, "model": model}, y[use], [v[use] for v in s], g[use], strata[use]))
    pd.DataFrame(rows).to_csv(output_dir / "full_metrics.csv", index=False)
    folds = []
    f = ev.load(output_dir)
    for data, table, seeds in (("MIMIC", f, (RANDOM_SEED,)), ("MIMIC 10 s", parts["MIMIC"], (0,)), ("Fuwai", parts["Fuwai"], (0,))):
        yy, gg = table.target.to_numpy(int), table.patient_id.to_numpy()
        for seed in seeds:
            for k, (_, test) in enumerate(ev.patient_splits(yy, gg, seed), 1):
                p = pd.DataFrame({"g": gg[test], "y": yy[test]}).groupby("g").y.max()
                folds.append({"dataset": data, "seed": seed, "fold": k, "patients_with_af": int(p.sum()), "patients_without_af": int((1 - p).sum()),
                              "af_epochs": int(yy[test].sum()), "other_epochs": int((1 - yy[test]).sum())})
    balance = [(int(f.target.to_numpy()[t][::40].sum()), len(t) // 40) for s in range(ev.N_REPEATS) for _, t in
               ev.patient_splits(f.target.to_numpy(int), f.patient_id.to_numpy(), s)]
    pd.DataFrame(folds).to_csv(output_dir / "fold_composition.csv", index=False)
    print("test folds of the 50 partitions: AF patients", min(x for x, _ in balance), "to", max(x for x, _ in balance), "of", min(n for _, n in balance), "to", max(n for _, n in balance))
    return pd.DataFrame(rows)
