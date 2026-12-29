"""How much does random splitting raise the results, and where does the gain come from?

The same models are scored on the same epochs with patients kept apart and with
epochs shuffled. The gain is the difference between the two means over
partitions, with a paired bootstrap over patients. It is computed on all epochs,
on the epochs that the PPG quality gate accepts, and without the two recordings
whose PPG has no usable pulse.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from pipeline import evaluation as ev
from pipeline.config import CV_SPLITS, FEATURES, OUTPUT_DIR, RANDOM_SEED
from pipeline.extra_models import CNN, FAILED, GB
from pipeline.machine_learning import AVAILABLE_MODELS

SHUFFLES = 10


class PatientCounts:
    """AUC and accuracy of a patient bootstrap from counts, without touching the epochs again.

    For every pair of an AF and a non-AF patient we count the epoch pairs in the
    right order. A resample only changes how often each patient counts.
    """

    def __init__(self, y, groups, mask):
        self.af = [np.flatnonzero((groups == g) & mask) for g in np.unique(groups[y == 1])]
        self.non = [np.flatnonzero((groups == g) & mask) for g in np.unique(groups[y == 0])]
        self.n_af, self.n_non = (np.array([len(r) for r in rows]) for rows in (self.af, self.non))

    def count(self, s):
        pairs = np.array([[np.greater.outer(s[a], s[b]).sum() + .5 * np.equal.outer(s[a], s[b]).sum()
                           for b in self.non] for a in self.af])
        hit = np.array([(s[a] >= .5).sum() for a in self.af])
        reject = np.array([(s[b] < .5).sum() for b in self.non])
        return pairs, hit, reject

    def score(self, counts, wa, wn):
        """AUC, accuracy, sensitivity, specificity; wa and wn hold one resample per row."""
        pairs, hit, reject = counts
        pa, pn = wa @ self.n_af, wn @ self.n_non
        auc = np.einsum("ri,ij,rj->r", wa, pairs, wn) / (pa * pn)
        return np.array([auc, (wa @ hit + wn @ reject) / (pa + pn), wa @ hit / pa, wn @ reject / pn])


def partition_scores(output_dir):
    frame = ev.load(output_dir)
    y, groups = frame.target.to_numpy(int), frame.patient_id.astype(str).to_numpy()
    X = frame[FEATURES].to_numpy(float)
    scores = {}
    for model in (*AVAILABLE_MODELS, GB):
        scores[model, "apart"] = [ev.oof_scores(X, y, ev.patient_splits(y, groups, s), model)
                                  for s in range(ev.N_REPEATS)]
        scores[model, "shuffled"] = [
            ev.oof_scores(X, y, list(StratifiedKFold(CV_SPLITS, shuffle=True, random_state=s).split(X, y)), model)
            for s in range(SHUFFLES)]
        print(model, "scored", flush=True)
    cnn = pd.read_csv(output_dir / "extra_cnn_partition_scores.csv")
    for kind, name in (("apart", "patients apart"), ("shuffled", "shuffled epochs")):
        scores[CNN, kind] = [cnn[c].to_numpy() for c in cnn if c.startswith(name)]
    return frame, y, groups, scores


def run(output_dir: Path = OUTPUT_DIR):
    frame, y, groups, scores = partition_scores(output_dir)
    everything = np.ones(len(y), bool)
    failed = np.isin(groups, FAILED)
    masks = {"all epochs": everything,
             "accepted by quality gate": frame.sqi.to_numpy() >= ev.SQI_THRESHOLD,
             "without the two failed recordings": ~failed}
    names = ("auc", "accuracy", "sensitivity", "specificity")
    gains, partitions = [], []
    for label, mask in masks.items():
        table = PatientCounts(y, groups, mask)
        rng = np.random.default_rng(RANDOM_SEED)
        a, b = len(table.af), len(table.non)
        wa = np.vstack([np.ones(a), rng.multinomial(a, np.ones(a) / a, ev.N_BOOT)])
        wn = np.vstack([np.ones(b), rng.multinomial(b, np.ones(b) / b, ev.N_BOOT)])
        for model in dict.fromkeys(m for m, _ in scores):
            mean = {}
            for kind in ("apart", "shuffled"):
                parts = np.array([table.score(table.count(s), wa, wn) for s in scores[model, kind]])
                mean[kind] = np.nanmean(parts, axis=0)          # metric x resample; column 0 is the data
                for seed, part in enumerate(parts):
                    s = scores[model, kind][seed]
                    wrong = (s >= .5) & (y == 0) & mask
                    partitions.append({"epochs": label, "model": model, "split": kind, "seed": seed,
                                       **dict(zip(names, part[:, 0])), "false_positives": int(wrong.sum()),
                                       "false_positives_failed": int((wrong & failed).sum())})
            for i, name in enumerate(names):
                gain = mean["shuffled"][i] - mean["apart"][i]
                lo, hi = np.nanpercentile(gain[1:], [2.5, 97.5])
                gains.append({"epochs": label, "model": model, "metric": name,
                              "partitions_apart": len(scores[model, "apart"]),
                              "partitions_shuffled": len(scores[model, "shuffled"]),
                              "apart": mean["apart"][i, 0], "shuffled": mean["shuffled"][i, 0],
                              "gain": gain[0], "lo": lo, "hi": hi})
    pd.DataFrame(gains).to_csv(output_dir / "eval_split_gain.csv", index=False)
    pd.DataFrame(partitions).to_csv(output_dir / "eval_split_partitions.csv", index=False)
