"""Are the probabilities right, and what does a new hospital have to do to correct them?

For every main model: calibration intercept and slope (logistic regression of the label on the log-odds),
expected over observed share of AF, Brier score, expected calibration error, and the sensitivity at a specificity
of 0.90 and 0.95, each with a patient bootstrap. Then the models trained on MIMIC are corrected with a few
patients of Fuwai (two-parameter logistic recalibration) and tested on the other Fuwai patients.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pipeline.config import OUTPUT_DIR

BOOT, EPS = 1000, 1e-4
SIZES, DRAWS = (3, 5, 10, 20, 40), 100


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def recalibration(z, y, w=None, slope=True, steps=200):
    """Maximum likelihood of P(y=1) = sigmoid(a + b z) with weights w. Without slope, b = 1.

    One data set: y and w are vectors. Many resamples: y and w have one row per resample, w holds the number of
    epochs in each bin of z and y the share of AF in it. Newton steps are halved until the likelihood improves,
    and the function stops with an error if the gradient does not vanish.
    """
    y, w = np.atleast_2d(y).astype(float), np.ones((1, len(z))) if w is None else np.atleast_2d(w).astype(float)
    w = w / w.sum(1, keepdims=True)
    x = np.zeros((len(w), 2))
    x[:, 1] = 1
    line = lambda x: x[:, :1] + x[:, 1:] * z
    loss = lambda x: (w * (np.logaddexp(0, line(x)) - y * line(x))).sum(1)
    now = loss(x)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(line(x), -500, 500)))
        r, v = w * (y - p), w * p * (1 - p)
        g0, g1, h00 = r.sum(1), r @ z if slope else np.zeros(len(w)), v.sum(1)
        if max(np.abs(g0).max(), np.abs(g1).max()) < 1e-9:
            break
        if slope:
            h01, h11 = v @ z, v @ (z * z)
            det = np.maximum(h00 * h11 - h01 ** 2, 1e-300)
            step = np.column_stack([h11 * g0 - h01 * g1, h00 * g1 - h01 * g0]) / det[:, None]
        else:
            step = np.column_stack([g0 / np.maximum(h00, 1e-300), np.zeros(len(w))])
        t = np.ones(len(w))
        for _ in range(60):
            new = loss(x + t[:, None] * step)
            worse = ~(new <= now + 1e-15)
            if not worse.any():
                break
            t[worse] /= 2
        x, now = x + t[:, None] * step, new
    assert max(np.abs(g0).max(), np.abs(g1).max()) < 1e-6, "the logistic fit did not converge"
    return x[:, 0], x[:, 1]


def ece(y, s, bins=10):
    k = np.minimum((s * bins).astype(int), bins - 1)
    return np.abs(np.bincount(k, s - y, bins)).sum() / len(y)


def at_specificity(pos, neg, target):
    """Highest sensitivity of a cut-off with at least this specificity. pos, neg: counts from the highest score down."""
    tp, fp = np.cumsum(pos, 1), np.cumsum(neg, 1)
    return np.where(fp <= (1 - target) * fp[:, -1:] + 1e-9, tp, 0).max(1) / tp[:, -1]


NAMES = ("intercept", "slope", "expected_over_observed", "brier", "ece", "sens_at_spec90", "sens_at_spec95")


def exact(y, s):
    z = logit(s)
    order = np.argsort(-s, kind="stable")
    last = np.flatnonzero(np.r_[np.diff(s[order]) != 0, True])               # epochs with the same score count together
    group = lambda v: np.diff(np.cumsum(v[order])[last], prepend=0)[None]
    return np.array([recalibration(z, y, slope=False)[0][0], recalibration(z, y)[1][0], s.sum() / y.sum(), ((s - y) ** 2).mean(),
                     ece(y, s), *(at_specificity(group(y), group(1 - y), t)[0] for t in (.90, .95))])


def resampled(y, s, member, w, bins=2000):
    """The same numbers for every resample of the patients. The scores are grouped into 2,000 bins of equal size."""
    n, k = len(y), w.shape[1]
    order = np.argsort(-s, kind="stable")
    b = np.empty(n, int)
    b[order] = np.arange(n) * bins // n
    count = lambda v, m, size: w @ np.bincount(member * size + m, v, k * size).reshape(k, size)
    z = np.bincount(b, logit(s), bins) / np.bincount(b, minlength=bins)
    pos, neg = count(y, b, bins), count(1 - y, b, bins)
    total, share = pos + neg, pos / np.maximum(pos + neg, 1e-9)
    tenth = np.minimum((s * 10).astype(int), 9)
    each = lambda v: w @ np.bincount(member, v, k)
    return np.array([recalibration(z, share, total, slope=False)[0], recalibration(z, share, total)[1], each(s) / each(y), each((s - y) ** 2) / total.sum(1),
                     np.abs(count(s - y, tenth, 10)).sum(1) / total.sum(1), *(at_specificity(pos, neg, t) for t in (.90, .95))])


def describe(y, scores, member, w):
    """Mean over the partitions with a patient bootstrap. w: how often each patient is drawn, one row per resample."""
    value = np.mean([exact(y, s) for s in scores], axis=0)
    lo, hi = np.nanpercentile(np.mean([resampled(y, s, member, w) for s in scores], axis=0), [2.5, 97.5], axis=1)
    return {k: v for n, a, b, c in zip(NAMES, value, lo, hi) for k, v in ((n, a), (f"{n}_lo", b), (f"{n}_hi", c))}


def load(out):
    from pipeline.external_validation import at_most, within_hospitals
    cache, parts = Path(out) / "external_cache", {}
    for n in ("MIMIC", "Fuwai"):
        parts[n] = pd.read_csv(cache / f"{n}_features.csv", usecols=["dataset", "patient_id", "epoch", "rhythm", "target", "sqi"])
    both = pd.concat([p.iloc[at_most(p)] for p in parts.values()], ignore_index=True)
    member = np.searchsorted(np.unique(both.patient_id), both.patient_id)
    return cache, parts, both, member, within_hospitals(both)[1:BOOT + 1].astype(float)


JOINT = (("PPG-20", "random_forest"), ("PPG-20", "svm"), ("PPG-20", "logistic_regression"), ("PPG-20", "gradient_boosting"),
         ("PPG-9", "random_forest"), ("PPG-9", "svm"), ("PPG-9", "logistic_regression"), ("PPG-9", "gradient_boosting"),
         ("sequence-26", "logistic_regression"), ("sequence-26", "random_forest"), ("sequence-26", "gradient_boosting"), ("waveform", "cnn"))


def joint(cache, both, member, w, out):
    y = both.target.to_numpy(float)
    read = lambda f, m: [np.load(cache / "oof" / f"both_{f}_{m}_apart_{i}.npy") for i in range(10)]
    rows, curves = [], []
    models = {k: read(*k) for k in JOINT}
    models[("sequence and waveform", "mean of CNN and GB")] = [(a + b) / 2 for a, b in zip(models[("sequence-26", "gradient_boosting")], models[("waveform", "cnn")])]
    for (f, m), scores in models.items():
        rows.append({"test": "126 patients", "features": f, "model": m, **describe(y, scores, member, w)})
        for name in ("both", "MIMIC", "Fuwai"):
            u = np.ones(len(y), bool) if name == "both" else (both.dataset == name).to_numpy()
            for i in range(10):
                k = [np.minimum((s[u] * 10).astype(int), 9) == i for s in scores]
                n = np.mean([v.sum() for v in k])
                if n >= 1:
                    curves.append({"test": name, "features": f, "model": m, "bin": i, "epochs": n,
                                   "predicted": np.concatenate([s[u][v] for s, v in zip(scores, k)]).mean(), "observed": np.concatenate([y[u][v] for v in k]).mean()})
        print(f, m, {k: round(rows[-1][k], 3) for k in ("intercept", "slope", "ece", "sens_at_spec90", "sens_at_spec95")}, flush=True)
    pd.DataFrame(rows).to_csv(out / "calibration.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "calibration_curves.csv", index=False)


def new_hospital(cache, parts, out):
    """Models of MIMIC in Fuwai: as they are, and after a correction with k patients. 100 random choices of these patients."""
    b = parts["Fuwai"]
    y, g, names = b.target.to_numpy(float), b.patient_id.to_numpy(), b.patient_id.unique()
    wide = pd.read_csv(cache / "scores_MIMIC_to_Fuwai.csv")
    assert (wide.patient_id == b.patient_id).all() and (wide.target == b.target).all()
    models = {("PPG-9", "random_forest"): wide["PPG-9|random_forest"].to_numpy(),
              ("sequence-26", "logistic_regression"): np.load(cache / "oof" / "MIMIC_to_Fuwai_sequence-26_logistic_regression.npy"),
              ("sequence-26", "random_forest"): np.load(cache / "oof" / "MIMIC_to_Fuwai_sequence-26_random_forest.npy"),
              ("sequence-26", "gradient_boosting"): np.load(cache / "oof" / "MIMIC_to_Fuwai_sequence-26_gradient_boosting.npy"),
              ("waveform", "cnn"): wide["waveform|cnn"].to_numpy()}
    member = np.searchsorted(np.unique(g), g)
    from pipeline.external_validation import Clusters
    w = Clusters(b.target.to_numpy(int), g, False).w[1:BOOT + 1].astype(float)
    rows, before = [], []
    for (f, m), s in models.items():
        before.append({"test": "Fuwai, trained on MIMIC", "features": f, "model": m, **describe(y, [s], member, w)})
        z = logit(s)
        for k in SIZES:
            for draw in range(DRAWS):
                chosen = np.random.default_rng([draw, k]).choice(names, k, replace=False)
                local = np.isin(g, chosen)
                if not 0 < y[local].sum() < local.sum() or roc_auc_score(y[local], z[local]) in (0, 1):
                    continue                               # one kind of rhythm only, or no overlap: nothing to fit
                each = 1 / pd.Series(g[local]).map(pd.Series(g[local]).value_counts()).to_numpy()      # patients count equally
                a, c = recalibration(z[local], y[local], each[None] * local.sum() / k)
                rest = ~local
                for label, p in (("unchanged", s[rest]), ("recalibrated", 1 / (1 + np.exp(-(a[0] + c[0] * z[rest]))))):
                    hit, right = (p >= .5)[y[rest] == 1].mean(), (p < .5)[y[rest] == 0].mean()
                    rows.append({"features": f, "model": m, "local_patients": k, "draw": draw, "way": label, "brier": ((p - y[rest]) ** 2).mean(),
                                 "ece": ece(y[rest], p), "sensitivity": hit, "specificity": right, "balanced_accuracy": (hit + right) / 2})
        print(f, m, "done", flush=True)
    d = pd.DataFrame(rows)
    keys = ["features", "model", "local_patients", "way"]
    q = d.groupby(keys, sort=False)[["brier", "ece", "sensitivity", "specificity", "balanced_accuracy"]].agg(["median", lambda v: v.quantile(.05), lambda v: v.quantile(.95)])
    q.columns = [f"{a}{'' if c == 'median' else '_p05' if '0' in c else '_p95'}" for a, c in q.columns]
    q["draws"] = d.groupby(keys, sort=False).size()
    q.reset_index().to_csv(out / "recalibration.csv", index=False)
    old = pd.read_csv(out / "calibration.csv")
    pd.concat([old[old.test == "126 patients"], pd.DataFrame(before)]).to_csv(out / "calibration.csv", index=False)


def run(output_dir=OUTPUT_DIR):
    out = Path(output_dir)
    if not (out / "external_cache" / "Fuwai_pp_10s.csv").exists():
        print("Skipped: needs the Fuwai segments (see README).")
        return
    cache, parts, both, member, w = load(out)
    joint(cache, both, member, w, out)
    new_hospital(cache, parts, out)
