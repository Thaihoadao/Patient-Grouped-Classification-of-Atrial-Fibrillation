"""Do the findings hold on a second dataset?

1. Models trained on all MIMIC patients are scored once on all Fuwai patients,
   and the other way round. MIMIC has only AF and sinus rhythm, Fuwai also has
   ectopic beats and tachycardias, so the results are given for each rhythm.
2. The gain from random splitting is measured in both datasets with the same
   10-s epochs. In MIMIC a patient has one rhythm, in Fuwai several.
3. The network is trained on few or many Fuwai patients with the same number of
   epochs, and on patients with one or with both labels.
4. All models are trained on the patients of both hospitals together.

The data preparation is in external_data.py. Nothing was tuned on Fuwai.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from pipeline import cnn, external_data as xd
from pipeline import evaluation as ev
from pipeline.config import CV_SPLITS, FEATURES, OUTPUT_DIR, RANDOM_SEED
from pipeline.machine_learning import make_model
from pipeline.refined_features import PPG_FEATURES

SETS = {"PPG-20": FEATURES, "PPG-9": PPG_FEATURES}
CLASSICAL = ("logistic_regression", "random_forest", "svm", "gradient_boosting")
PER_PATIENT = 120
DIRECTIONS = (("MIMIC", "Fuwai"), ("Fuwai", "MIMIC"))
PARTITIONS = {"apart": 10, "shuffled": 10, "shuffled cnn": 3}
SIZES, SIZE_EPOCHS, SIZE_REPEATS = (14, 28, 72), 1680, 3
HALF, LABEL_REPEATS = 30, 5    # segments of each kind per patient, repeats of the label experiment
MIN_EACH = 20                 # AF and other epochs that a patient needs for an AUC of his own


class Clusters:
    """AUC, sensitivity and specificity under resampling of patients, from pair counts."""

    def __init__(self, y, groups, one_class_per_patient, use=None):
        use = np.ones(len(y), bool) if use is None else use
        self.names = np.unique(groups)
        self.pos = [np.flatnonzero((groups == g) & (y == 1) & use) for g in self.names]
        self.neg = [np.flatnonzero((groups == g) & (y == 0) & use) for g in self.names]
        self.n1, self.n0 = (np.array([len(r) for r in rows]) for rows in (self.pos, self.neg))
        rng, k = np.random.default_rng(RANDOM_SEED), len(self.names)
        draw = lambda n: rng.multinomial(n, np.ones(n) / n, ev.N_BOOT)
        if one_class_per_patient:                         # resample within each class
            w = np.zeros((ev.N_BOOT, k), int)
            for idx in (np.flatnonzero(self.n1 > 0), np.flatnonzero(self.n0 > 0)):
                if len(idx):
                    w[:, idx] = draw(len(idx))
        else:
            w = draw(k)
        self.w = np.vstack([np.ones(k, int), w])

    def pairs(self, s):
        out = np.zeros((len(self.names),) * 2)
        for j, b in enumerate(self.neg):
            v = np.sort(s[b])
            for i, a in enumerate(self.pos):
                out[i, j] = (np.searchsorted(v, s[a], "left") + np.searchsorted(v, s[a], "right")).sum() / 2
        return out

    def score(self, s, cut=0.5):
        """Rows: auc, sensitivity, specificity. Column 0 is the data, the rest are resamples."""
        p, w = self.pairs(s), self.w
        hit = np.array([(s[a] >= cut).sum() for a in self.pos])
        reject = np.array([(s[b] < cut).sum() for b in self.neg])
        n1, n0 = w @ self.n1, w @ self.n0
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.array([np.einsum("ri,ij,rj->r", w, p, w) / (n1 * n0), w @ hit / n1, w @ reject / n0])

    def own_auc(self, s):
        """AUC within each patient who has enough epochs of both kinds."""
        ok = (self.n1 >= MIN_EACH) & (self.n0 >= MIN_EACH)
        return np.diag(self.pairs(s))[ok] / (self.n1 * self.n0)[ok]


def within_hospitals(frame):
    """Resampling weights of the pooled patients: drawn within each hospital, and in MIMIC within each class."""
    known = {}
    for name in frame.dataset.unique():
        part = frame[frame.dataset == name]
        t = Clusters(part.target.to_numpy(int), part.patient_id.to_numpy(), name == "MIMIC")
        known |= {g: t.w[:, i] for i, g in enumerate(t.names)}
    return np.column_stack([known[g] for g in np.unique(frame.patient_id)])


def interval(values, name):
    lo, hi = np.nanpercentile(values[1:], [2.5, 97.5])
    return {name: values[0], f"{name}_lo": lo, f"{name}_hi": hi}


def predict(net, X):
    return np.concatenate([cnn.predict(net, X[i:i + 2048]) for i in range(0, len(X), 2048)])


def _fit_predict(X, y, train, test, seed):
    return predict(cnn.fit(X[train], y[train], seed)[0], X[test])


def network_oof(X, y, splits, seed=0):
    parts = Parallel(n_jobs=2)(delayed(_fit_predict)(X, y, a, b, seed) for a, b in splits)
    out = np.full(len(y), np.nan)
    for (_, test), p in zip(splits, parts):
        out[test] = p
    return out


def oof(name, part, wave, features, model, kind, seed, output_dir):
    """Out-of-fold scores of one partition, kept on disk so that nothing is trained twice."""
    file = output_dir / "external_cache" / "oof" / f"{name}_{features}_{model}_{kind}_{seed}.npy"
    if file.exists():
        return np.load(file)
    y, groups = part.target.to_numpy(int), part.patient_id.to_numpy()
    splits = (ev.patient_splits(y, groups, seed) if kind == "apart" else
              list(StratifiedKFold(CV_SPLITS, shuffle=True, random_state=seed).split(wave, y)))
    s = (network_oof(wave, y, splits) if model == "cnn" else
         ev.oof_scores(part[SETS[features]].to_numpy(float), y, splits, model))
    file.parent.mkdir(exist_ok=True)
    np.save(file, s)
    return s


def at_most(frame, n=PER_PATIENT, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    rows = [rng.permutation(np.flatnonzero(frame.patient_id == g))[:n] for g in frame.patient_id.unique()]
    return np.sort(np.concatenate(rows))


def prepare(output_dir):
    """Feature tables and network inputs of both datasets, computed once."""
    cache, data = output_dir / "external_cache", {}
    cache.mkdir(parents=True, exist_ok=True)
    for name, loader in (("MIMIC", xd.mimic), ("Fuwai", xd.fuwai)):
        file, wave = cache / f"{name}_features.csv", cache / f"{name}_wave.npy"
        if not (file.exists() and wave.exists()):
            X, keys = loader()
            np.save(wave, xd.for_network(X))
            xd.table(X, keys).to_csv(file, index=False)
        frame = pd.read_csv(file)
        data[name] = frame, np.load(wave), at_most(frame)
        print(name, frame.shape, "training epochs", len(data[name][2]), flush=True)
    return data


def cross_dataset(data, output_dir):
    for source, target in DIRECTIONS:
        file = output_dir / "external_cache" / f"scores_{source}_to_{target}.csv"
        if file.exists():
            continue
        a, wa, train = data[source]
        b, wb, _ = data[target]
        y = b.target.to_numpy(int)
        out = b[["patient_id", "epoch", "rhythm", "target", "sqi"]].copy()
        out["spectral entropy|none"] = b.spectral_entropy
        for name, cols in SETS.items():
            for model in CLASSICAL:
                fitted = make_model(model).fit(a[cols].to_numpy(float)[train], a.target.to_numpy(int)[train])
                out[f"{name}|{model}"] = fitted.predict_proba(b[cols].to_numpy(float))[:, 1]
        nets = Parallel(n_jobs=2)(delayed(_fit_predict)(
            np.concatenate([wa[train], wb]), np.r_[a.target.to_numpy(int)[train], y],
            np.arange(len(train)), np.arange(len(train), len(train) + len(wb)), seed) for seed in cnn_seeds())
        out["waveform|cnn"] = np.mean(nets, axis=0)
        out.to_csv(file, index=False)
        print(source, "->", target, "done", flush=True)


def comparisons(frame):
    """AF against all other rhythms and against each group of them."""
    r = frame.rhythm
    return {"AF vs all others": None, "AF vs sinus rhythm": r.isin(["AF", "sinus rhythm"]),
            "AF vs PAC and PVC": r.isin(["AF", "PAC", "PVC"]), "AF vs SVT and VT": r.isin(["AF", "SVT", "VT"]),
            "AF vs all others, accepted": frame.sqi >= ev.SQI_THRESHOLD}


def cross_dataset_tables(output_dir):
    rows, rhythm_rows = [], []
    for source, target in DIRECTIONS:
        b = pd.read_csv(output_dir / "external_cache" / f"scores_{source}_to_{target}.csv")
        y, groups, single = b.target.to_numpy(int), b.patient_id.to_numpy(), target == "MIMIC"
        scores = {tuple(c.split("|")): b[c].to_numpy() for c in b if "|" in c}
        for label, use in comparisons(b).items():
            if single and label in ("AF vs PAC and PVC", "AF vs SVT and VT", "AF vs sinus rhythm"):
                continue
            table = Clusters(y, groups, single, None if use is None else use.to_numpy())
            for (name, model), s in scores.items():
                m = table.score(s)
                own = table.own_auc(s) if not single else np.array([])
                row = {"train": source, "test": target, "comparison": label, "features": name, "model": model,
                       "epochs": int(table.n1.sum() + table.n0.sum()), **interval(m[0], "auc")}
                if model != "none":
                    row |= interval(m[1], "sensitivity") | interval(m[2], "specificity")
                if len(own):
                    row |= {"patients_with_both": len(own), "own_auc_median": np.median(own),
                            "own_auc_q1": np.percentile(own, 25), "own_auc_q3": np.percentile(own, 75)}
                rows.append(row)
        for rhythm in b.rhythm.unique():
            here = (b.rhythm == rhythm).to_numpy()
            table = Clusters(y, groups, single, here)
            for (name, model), s in scores.items():
                if model != "none":
                    m = table.score(s)[1 if rhythm == "AF" else 2]
                    rhythm_rows.append({"train": source, "test": target, "features": name, "model": model,
                                        "rhythm": rhythm, "epochs": int(here.sum()),
                                        "patients": b.patient_id[here].nunique(), **interval(m, "called_correctly")})
    pd.DataFrame(rows).to_csv(output_dir / "external_test.csv", index=False)
    pd.DataFrame(rhythm_rows).to_csv(output_dir / "external_by_rhythm.csv", index=False)


def fuwai_by_rhythm(data, output_dir):
    """Models trained on other Fuwai patients: what do they gain from having seen ectopic beats?"""
    frame, wave, train = data["Fuwai"]
    part, w = frame.iloc[train].reset_index(drop=True), wave[train]
    y, groups, rows = part.target.to_numpy(int), part.patient_id.to_numpy(), []
    jobs = [(f, m) for f in SETS for m in CLASSICAL] + [("waveform", "cnn")]
    kinds = {k: v for k, v in comparisons(part).items() if "accepted" not in k}
    tables = {k: Clusters(y, groups, False, None if u is None else u.to_numpy()) for k, u in kinds.items()}
    single = {r: Clusters(y, groups, False, (part.rhythm == r).to_numpy()) for r in part.rhythm.unique()}
    for features, model in jobs:
        auc, correct = {k: [] for k in tables}, {r: [] for r in single}
        for seed in range(PARTITIONS["apart"]):
            s = oof("Fuwai", part, w, features, model, "apart", seed, output_dir)
            for k, table in tables.items():
                auc[k].append(table.score(s)[0])
            for r, table in single.items():
                correct[r].append(table.score(s)[1 if r == "AF" else 2])
        rows += [{"features": features, "model": model, "quantity": f"AUC, {k}", **interval(np.mean(v, axis=0), "value")}
                 for k, v in auc.items()]
        rows += [{"features": features, "model": model, "quantity": f"called correctly, {r}",
                  **interval(np.mean(v, axis=0), "value")} for r, v in correct.items()]
        pd.DataFrame(rows).to_csv(output_dir / "external_fuwai_by_rhythm.csv", index=False)
        print("Fuwai by rhythm", features, model, "done", flush=True)


def cnn_seeds():
    return (0, 1, 2)


def split_gain(data, output_dir):
    gains, partitions = [], []
    for name, (frame, wave, train) in data.items():
        part, w = frame.iloc[train].reset_index(drop=True), wave[train]
        y, groups = part.target.to_numpy(int), part.patient_id.to_numpy()
        table = Clusters(y, groups, name == "MIMIC")
        good = Clusters(y, groups, name == "MIMIC", part.sqi.to_numpy() >= ev.SQI_THRESHOLD)
        jobs = [(f, m) for f in SETS for m in CLASSICAL] + [("waveform", "cnn")]
        for features, model in jobs:
            mean = {}
            for kind in ("apart", "shuffled"):
                n = PARTITIONS["shuffled cnn" if (kind, model) == ("shuffled", "cnn") else kind]
                parts, parts_good = [], []
                for seed in range(n):
                    s = oof(name, part, w, features, model, kind, seed, output_dir)
                    m = table.score(s)
                    parts.append(m)
                    parts_good.append(good.score(s))
                    own = table.own_auc(s) if name == "Fuwai" else np.array([np.nan])
                    partitions.append({"dataset": name, "features": features, "model": model, "split": kind, "seed": seed,
                                       "auc": m[0, 0], "sensitivity": m[1, 0], "specificity": m[2, 0],
                                       "accuracy": ((s >= .5) == y).mean(), "own_auc_median": np.median(own),
                                       "auc_accepted": parts_good[-1][0, 0]})
                mean[kind] = np.nanmean(parts, axis=0)[0], np.nanmean(parts_good, axis=0)[0]
            for i, epochs in enumerate(("all", "accepted")):
                gain = mean["shuffled"][i] - mean["apart"][i]
                gains.append({"dataset": name, "features": features, "model": model, "epochs": epochs,
                              "apart": mean["apart"][i][0], "shuffled": mean["shuffled"][i][0], **interval(gain, "gain")})
            pd.DataFrame(gains).to_csv(output_dir / "external_split_gain.csv", index=False)
            pd.DataFrame(partitions).to_csv(output_dir / "external_partitions.csv", index=False)
            print(name, features, model, "done", flush=True)


def training_size(data, output_dir):
    """Same number of training epochs from few or many patients, scored on new patients."""
    frame, wave, train = data["Fuwai"]
    part, w = frame.iloc[train].reset_index(drop=True), wave[train]
    y, groups, rows = part.target.to_numpy(int), part.patient_id.to_numpy(), []
    X = part[PPG_FEATURES].to_numpy(float)
    for repeat in range(SIZE_REPEATS):
        splits = ev.patient_splits(y, groups, repeat)
        for size in SIZES:
            rng, small = np.random.default_rng([repeat, size]), []
            for a, b in splits:
                chosen = rng.permutation(np.unique(groups[a]))[:size]
                per = np.full(len(chosen), SIZE_EPOCHS // len(chosen))
                per[:SIZE_EPOCHS % len(chosen)] += 1
                small.append((np.concatenate([rng.permutation(a[groups[a] == g])[:k] for g, k in zip(chosen, per)]), b))
            for model, s in (("cnn", network_oof(w, y, small)), ("svm", ev.oof_scores(X, y, small, "svm"))):
                table = Clusters(y, groups, False)
                rows.append({"model": model, "patients": size, "training_epochs": np.mean([len(a) for a, _ in small]),
                             "repeat": repeat, "auc": table.score(s)[0, 0]})
            pd.DataFrame(rows).to_csv(output_dir / "external_training_size.csv", index=False)
    print("training size done", flush=True)


def one_label_per_patient(data, output_dir):
    """Does it matter that every training patient has a single label, as in MIMIC?

    Added after the network had failed on MIMIC and worked on Fuwai. Both arms use
    the same Fuwai patients, the same number of segments per patient and the same
    number of AF segments. In one arm every patient gives AF and other segments,
    in the other arm half of the patients give only AF and half only others.
    """
    frame, wave, test_rows = data["Fuwai"]
    y, groups = frame.target.to_numpy(int), frame.patient_id.to_numpy()
    X, rows, resampled = frame[PPG_FEATURES].to_numpy(float), [], {}
    names = np.unique(groups)
    af = {g: np.flatnonzero((groups == g) & (y == 1)) for g in names}
    other = {g: np.flatnonzero((groups == g) & (y == 0)) for g in names}
    enough = [g for g in names if min(len(af[g]), len(other[g])) >= 2 * HALF]
    part = frame.iloc[test_rows].reset_index(drop=True)
    table = Clusters(part.target.to_numpy(int), part.patient_id.to_numpy(), False)
    for repeat in range(LABEL_REPEATS):
        rng = np.random.default_rng([7, repeat])
        arms = {"both labels": [], "one label": []}
        for a, b in ev.patient_splits(part.target.to_numpy(int), part.patient_id.to_numpy(), repeat):
            known = set(part.patient_id.to_numpy()[a])
            pool = rng.permutation([g for g in enough if g in known])
            pool = pool[:len(pool) // 2 * 2]
            take = lambda idx, n: rng.permutation(idx)[:n]
            both = [take(k[g], HALF) for g in pool for k in (af, other)]
            single = [take((af if i % 2 else other)[g], 2 * HALF) for i, g in enumerate(pool)]
            arms["both labels"].append((np.concatenate(both), test_rows[b], b, len(pool)))
            arms["one label"].append((np.concatenate(single), test_rows[b], b, len(pool)))
        for arm, folds in arms.items():
            for model in ("cnn", "svm"):
                if model == "cnn":
                    parts = Parallel(n_jobs=2)(delayed(_fit_predict)(wave, y, tr, te, repeat) for tr, te, _, _ in folds)
                else:
                    parts = [make_model("svm").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for tr, te, _, _ in folds]
                s = np.full(len(part), np.nan)
                for (_, _, b, _), values in zip(folds, parts):
                    s[b] = values
                rows.append({"arm": arm, "model": model, "repeat": repeat, "eligible_patients": len(enough),
                             "training_patients": np.mean([f[3] for f in folds]),
                             "training_segments": np.mean([len(f[0]) for f in folds]), "auc": table.score(s)[0, 0]})
                resampled.setdefault((model, arm), []).append(table.score(s)[0])
                pd.DataFrame(rows).to_csv(output_dir / "external_one_label.csv", index=False)
                print(repeat, arm, model, round(rows[-1]["auc"], 3), flush=True)
    mean = {k: np.mean(v, axis=0) for k, v in resampled.items()}
    pd.DataFrame([{"model": model, "both_labels": mean[model, "both labels"][0], "one_label": mean[model, "one label"][0],
                   **interval(mean[model, "both labels"] - mean[model, "one label"], "difference")}
                  for model in ("cnn", "svm")]).to_csv(output_dir / "external_one_label_summary.csv", index=False)


def joint_training(data, output_dir):
    """Training on the same hospital, on the other hospital, or on both (126 patients).

    Added after the exchange between the datasets. The folds of a partition are the
    ones already used within each dataset, so the three ways of training are scored
    on the same patients. A test patient is never in the training data. Settings and
    cut-off are unchanged.
    """
    cache = output_dir / "external_cache"
    part, wave, splits, tables = {}, {}, {}, {}
    for name, (frame, w, rows) in data.items():
        part[name], wave[name] = frame.iloc[rows].reset_index(drop=True), w[rows]
        y, groups = part[name].target.to_numpy(int), part[name].patient_id.to_numpy()
        splits[name] = [ev.patient_splits(y, groups, seed) for seed in range(PARTITIONS["apart"])]
        tables[name] = Clusters(y, groups, name == "MIMIC")
    first, n = len(part["MIMIC"]), {k: len(v) for k, v in part.items()}
    both = pd.concat([part["MIMIC"], part["Fuwai"]], ignore_index=True)
    waves, y = np.concatenate([wave["MIMIC"], wave["Fuwai"]]), both.target.to_numpy(int)
    everyone = Clusters(y, both.patient_id.to_numpy(), False)
    known = {g: tables[k].w[:, i] for k in tables for i, g in enumerate(tables[k].names)}
    everyone.w = np.column_stack([known[g] for g in everyone.names])          # resampled within each hospital
    fuwai = part["Fuwai"]
    rhythms = {r: Clusters(fuwai.target.to_numpy(int), fuwai.patient_id.to_numpy(), False,
                           (fuwai.rhythm == r).to_numpy()) for r in fuwai.rhythm.unique()}
    rows, rhythm_rows = [], []
    for features, model in [(f, m) for f in SETS for m in CLASSICAL] + [("waveform", "cnn")]:
        joint = []
        for seed in range(PARTITIONS["apart"]):
            file = cache / "oof" / f"both_{features}_{model}_apart_{seed}.npy"
            if not file.exists():
                folds = [(np.r_[a, first + c], np.r_[b, first + d]) for (a, b), (c, d) in
                         zip(splits["MIMIC"][seed], splits["Fuwai"][seed])]
                for a, b in folds:
                    assert not set(both.patient_id[a]) & set(both.patient_id[b])
                np.save(file, network_oof(waves, y, folds) if model == "cnn" else
                        ev.oof_scores(both[SETS[features]].to_numpy(float), y, folds, model))
            joint.append(np.load(file))
        scored = {"both": np.mean([everyone.score(s) for s in joint], axis=0)}
        rows.append({"test": "all", "train": "both", "features": features, "model": model,
                     **interval(scored["both"][0], "auc"), **interval(scored["both"][1], "sensitivity"),
                     **interval(scored["both"][2], "specificity")})
        for name, part_of in (("MIMIC", slice(0, first)), ("Fuwai", slice(first, None))):
            other = next(k for k in n if k != name)
            seen = pd.read_csv(cache / f"scores_{other}_to_{name}.csv")[f"{features}|{model}"].to_numpy()[data[name][2]]
            ways = {"same": [np.load(cache / "oof" / f"{name}_{features}_{model}_apart_{seed}.npy")
                             for seed in range(PARTITIONS["apart"])],
                    "other": [seen], "both": [s[part_of] for s in joint]}
            scored = {k: np.mean([tables[name].score(s) for s in v], axis=0) for k, v in ways.items()}
            for k, m in scored.items():
                rows.append({"test": name, "train": k, "features": features, "model": model, **interval(m[0], "auc"),
                             **interval(m[1], "sensitivity"), **interval(m[2], "specificity"),
                             **(interval(scored["both"][0] - m[0], "both_minus_this") if k != "both" else {})})
        for r, table in rhythms.items():
            m = np.mean([table.score(s[first:]) for s in joint], axis=0)[1 if r == "AF" else 2]
            rhythm_rows.append({"features": features, "model": model, "rhythm": r, **interval(m, "called_correctly")})
        pd.DataFrame(rows).to_csv(output_dir / "external_joint.csv", index=False)
        pd.DataFrame(rhythm_rows).to_csv(output_dir / "external_joint_by_rhythm.csv", index=False)
        print("joint", features, model, "done", flush=True)


def run(output_dir: Path = OUTPUT_DIR):
    data = prepare(output_dir)
    cross_dataset(data, output_dir)
    cross_dataset_tables(output_dir)
    fuwai_by_rhythm(data, output_dir)
    split_gain(data, output_dir)
    training_size(data, output_dir)
    one_label_per_patient(data, output_dir)
    joint_training(data, output_dir)
