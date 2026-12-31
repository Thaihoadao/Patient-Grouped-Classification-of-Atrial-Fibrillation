"""The network on the test patients that Liu et al. (2022) used themselves.

The repository of the Fuwai dataset lists 46 validation and 45 test patients.
Their own network was trained on 137 further patients that are not public. Here
the network is trained on the 46 validation patients (all segments), alone or
with the 35 MIMIC patients, and scored once on all segments of the 45 test
patients. Settings are unchanged. For the six rhythms the only differences are
six outputs and the ordinary cross-entropy. Written down before the scoring.
"""
import re

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch import nn

from pipeline import cnn, external_data as xd
from pipeline.config import OUTPUT_DIR, RANDOM_SEED
from pipeline.external_validation import predict, prepare

SEEDS = (0, 1, 2)


def listed(name):
    """Patient numbers (F01...) of one of the lists of the dataset."""
    files = {p.stem: f"F{i:02d}" for i, p in enumerate(sorted(xd.FUWAI_DIR.glob("*.mat")), 1)}
    return [files[k] for k in re.findall(r"MPA_\d+", (xd.FUWAI_DIR.parent / name).read_text())]


def fit_six(X, y, seed):
    """cnn.fit with six outputs."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    X, y, t = torch.as_tensor(X)[:, None], torch.as_tensor(y, dtype=torch.long), cnn.TRAIN
    net = cnn.PulseCNN()
    net.head[1] = nn.Linear(net.head[1].in_features, len(xd.RHYTHMS))
    optimizer = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, t["passes"] * -(-len(y) // t["batch"]))
    for _ in range(t["passes"]):
        net.train()
        for rows in torch.randperm(len(y), generator=rng).split(t["batch"]):
            batch = torch.roll(X[rows], int(torch.randint(X.shape[-1], (1,), generator=rng)), dims=-1)
            batch = batch + t["noise_sd"] * torch.randn(batch.shape, generator=rng)
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(batch), y[rows]).backward()
            optimizer.step()
            schedule.step()
    return net.eval()


def _two(X, y, X_test, seed):
    return predict(cnn.fit(X, y, seed)[0], X_test)


def _six(X, y, X_test, seed):
    net = fit_six(X, y, seed)
    with torch.no_grad():
        return np.concatenate([torch.softmax(net(torch.as_tensor(X_test[i:i + 2048])[:, None]), 1).numpy()
                               for i in range(0, len(X_test), 2048)])


def summary(counts):
    """Recall, specificity, precision, F1, accuracy from tp, fn, fp, tn in the last axis."""
    tp, fn, fp, tn = np.moveaxis(counts.astype(float), -1, 0)
    return {"recall": tp / (tp + fn), "specificity": tn / (tn + fp), "precision": tp / (tp + fp),
            "f1": 2 * tp / (2 * tp + fp + fn), "accuracy": (tp + tn) / (tp + fn + fp + tn)}


def with_interval(y, called, groups):
    """Values with a 95% interval from resampling patients."""
    names = np.unique(groups)
    each = np.array([[(a & b & (groups == g)).sum() for a, b in
                      ((called, y == 1), (~called, y == 1), (called, y == 0), (~called, y == 0))] for g in names])
    w = np.random.default_rng(RANDOM_SEED).multinomial(len(names), np.ones(len(names)) / len(names), 2000)
    value, draws = summary(each.sum(0)), summary(w @ each)
    return {k: v for name in value for k, v in ((name, value[name]), (f"{name}_lo", np.percentile(draws[name], 2.5)),
                                                (f"{name}_hi", np.percentile(draws[name], 97.5)))}


def run(output_dir=OUTPUT_DIR):
    data = prepare(output_dir)
    frame, wave, _ = data["Fuwai"]
    mimic, mimic_wave, _ = data["MIMIC"]
    train, test = (frame.patient_id.isin(listed(n)).to_numpy() for n in ("validsubjects.txt", "testsubjects.txt"))
    assert not (train & test).any() and (train | test).all()
    print("training", train.sum(), frame.patient_id[train].nunique(), "test", test.sum(), frame.patient_id[test].nunique(), flush=True)
    y, codes = frame.target.to_numpy(int), frame.rhythm.map({r: i for i, r in enumerate(xd.RHYTHMS)}).to_numpy()
    Xt, yt, groups = wave[test], y[test], frame.patient_id.to_numpy()[test]
    jobs = {"46 Fuwai patients": (_two, wave[train], y[train]),
            "46 Fuwai and 35 MIMIC patients": (_two, np.concatenate([wave[train], mimic_wave]), np.r_[y[train], mimic.target.to_numpy(int)]),
            "46 Fuwai patients, six rhythms": (_six, wave[train], codes[train])}
    out = frame.loc[test, ["patient_id", "epoch", "rhythm", "target", "sqi"]].reset_index(drop=True)
    rows = []
    for name, (work, X, target) in jobs.items():
        parts = np.mean(Parallel(n_jobs=2)(delayed(work)(X, target, Xt, seed) for seed in SEEDS), axis=0)
        if parts.ndim == 1:
            out[name] = parts
            called = parts >= 0.5
            extra = {}
        else:
            for i, r in enumerate(xd.RHYTHMS):
                out[f"six|{r}"] = parts[:, i]
            best = parts.argmax(axis=1)
            called = best == 5
            right = best == codes[test]
            extra = {"six_rhythm_accuracy": right.mean(),
                     **{f"recall {r}": right[codes[test] == i].mean() for i, r in enumerate(xd.RHYTHMS)},
                     **{f"precision {r}": right[best == i].mean() for i, r in enumerate(xd.RHYTHMS)}}
        rows.append({"trained_on": name, "test_patients": len(np.unique(groups)), "test_segments": len(yt),
                     "af_share": yt.mean(), **with_interval(yt, called, groups), **extra})
        pd.DataFrame(rows).to_csv(output_dir / "external_official_split.csv", index=False)
        out.to_csv(output_dir / "external_cache" / "scores_official_split.csv", index=False)
        print(name, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float) and "_lo" not in k and "_hi" not in k}, flush=True)


def with_sequences(output_dir=OUTPUT_DIR):
    """Gradient boosting on the 26 interval features, alone and averaged with the network, on the same test patients.

    Added after the network had been scored on this split. The combination (plain mean of the two probabilities)
    was fixed before it was scored.
    """
    from pipeline.full_metrics import report
    from pipeline.machine_learning import make_model
    from pipeline.rhythm_study import RHYTHM
    cache = output_dir / "external_cache"
    f, out = pd.read_csv(cache / "Fuwai_pp_10s.csv"), pd.read_csv(cache / "scores_official_split.csv")
    train, test = (f.patient_id.isin(listed(n)).to_numpy() for n in ("validsubjects.txt", "testsubjects.txt"))
    assert (f.patient_id[test].to_numpy() == out.patient_id).all() and (f.epoch[test].to_numpy() == out.epoch).all()
    gb = make_model("gradient_boosting").fit(f.loc[train, RHYTHM].to_numpy(float), f.target[train])
    out["sequence"] = gb.predict_proba(f.loc[test, RHYTHM].to_numpy(float))[:, 1]
    out["both"] = (out["sequence"] + out["46 Fuwai patients"]) / 2
    out.to_csv(cache / "scores_official_split.csv", index=False)
    y, g = out.target.to_numpy(int), out.patient_id.to_numpy()
    rows = []
    for name, column in (("CNN", "46 Fuwai patients"), ("CNN, 35 MIMIC patients added", "46 Fuwai and 35 MIMIC patients"),
                         ("GB, 26 sequence features", "sequence"), ("Mean of CNN and GB", "both")):
        r = report({"model": name}, y, [out[column].to_numpy()], g, np.zeros(len(out)))
        for k in xd.RHYTHMS:
            here = (out.rhythm == k).to_numpy()
            r[f"correct {k}"] = ((out[column].to_numpy()[here] >= .5) == (k == "AF")).mean()
        rows.append(r)
        print(name, {k: round(float(v), 3) for k, v in r.items() if isinstance(v, float) and "_lo" not in k and "_hi" not in k}, flush=True)
    pd.DataFrame(rows).to_csv(output_dir / "official_split_metrics.csv", index=False)
