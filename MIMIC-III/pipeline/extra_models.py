"""Two further model families under the protocols of evaluation.py.

Gradient-boosted trees on the feature tables and a small convolutional network
on the waveform. Both were added after the results of LR, RF and SVM were known;
they ask whether a different kind of model changes the conclusions.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

from pipeline import evaluation as ev
from pipeline.config import ARCHIVE_DIR, CV_SPLITS, FEATURES, OUTPUT_DIR
from pipeline.refined_features import PPG_FEATURES

GB, CNN, WAVE = "gradient_boosting", "cnn", "PPG waveform"
SETS = {"PPG-20 (baseline)": FEATURES, "PPG-9 (scale-free)": PPG_FEATURES}
CNN_SEEDS = (0, 1, 2)         # initializations averaged in the primary protocol
CNN_REPEATS = 10              # partitions, one initialization each
SHUFFLES = {GB: 10, CNN: 3}
FAILED = ("p062160", "p087675")


def _row(features, model, y, s, groups, splits=None, **extra):
    row = {"features": features, "model": model, **extra}
    if splits is not None:
        fa = ev.fold_auc(y, s, splits)
        row |= {"fold_auc_mean": fa.mean(), "fold_auc_sd": fa.std(ddof=1)}
    return row | ev.with_ci(y, s, (s >= .5).astype(int), groups)


def run(archive_dir: Path = ARCHIVE_DIR, output_dir: Path = OUTPUT_DIR):
    from pipeline import cnn          # needs PyTorch, which no other stage does

    frame = ev.load(output_dir)
    waves, keys = cnn.waveforms(archive_dir)
    order = frame[["patient_id", "record_id", "target", "window_index"]]
    if [tuple(k) for k in order.itertuples(index=False)] != [tuple(k) for k in keys]:
        raise ValueError("Waveforms and feature tables are not in the same order.")
    y = frame.target.to_numpy(int)
    groups = frame.patient_id.astype(str).to_numpy()
    splits = ev.patient_splits(y, groups)

    def save(rows, name):
        pd.DataFrame(rows).to_csv(output_dir / f"extra_{name}.csv", index=False)

    # Primary protocol.
    scores = {(name, GB): ev.oof_scores(frame[cols].to_numpy(float), y, splits, GB)
              for name, cols in SETS.items()}
    single = cnn.oof_scores(waves, y, splits, CNN_SEEDS)
    scores[WAVE, CNN] = single.mean(axis=0)
    oof = order.copy()
    for (name, model), s in scores.items():
        oof[f"{name}|{model}"] = s
    for seed, s in zip(CNN_SEEDS, single):
        oof[f"{WAVE}|{CNN}|seed {seed}"] = s
    oof.to_csv(output_dir / "extra_oof_scores.csv", index=False)

    good = frame.sqi.to_numpy() >= ev.SQI_THRESHOLD
    failed = np.isin(groups, FAILED)
    fixed, gate = [], []
    for (name, model), s in scores.items():
        py, ps, _ = ev.patient_mean(y, s, groups)
        fp = (s >= .5) & (y == 0)
        fixed.append(_row(name, model, y, s, groups, splits,
                          patients_correct=int(((ps >= .5) == py).sum()),
                          false_positives=int(fp.sum()),
                          false_positives_failed=int((fp & failed).sum())))
        gate.append(_row(name, model, y[good], s[good], groups[good]))
    save(fixed, "fixed_with_ci")
    save(gate, "quality_gate")
    save([{"seed": seed, **ev.metrics(y, s, (s >= .5).astype(int))}
          for seed, s in zip(CNN_SEEDS, single)], "cnn_initializations")

    main = pd.read_csv(output_dir / "eval_oof_scores.csv")
    entropy = frame.spectral_entropy.to_numpy()
    old = {"Spectral entropy alone": entropy,
           "PPG-20 svm": main["PPG-20 (baseline)|svm"].to_numpy(),
           "PPG-9 svm": main["PPG-9 (scale-free)|svm"].to_numpy()}
    save([{"a": f"{name} {model}", "b": other, **ev.paired_auc_difference(y, s, t, groups)}
          for (name, model), s in scores.items() for other, t in old.items()], "paired_auc_differences")
    print("primary protocol done", flush=True)

    # Shuffled epochs: patients shared between training and test data, not a valid estimate.
    runs = order.copy()           # every further CNN score, so that nothing needs retraining
    leak = []
    for model, count in SHUFFLES.items():
        for seed in range(count):
            sp = list(StratifiedKFold(CV_SPLITS, shuffle=True, random_state=seed).split(waves, y))
            s = (cnn.oof_scores(waves, y, sp, (0,))[0] if model == CNN
                 else ev.oof_scores(frame[FEATURES].to_numpy(float), y, sp, model))
            if model == CNN:
                runs[f"shuffled epochs, seed {seed}"] = s
            leak.append({"model": model, "seed": seed, **ev.metrics(y, s, (s >= .5).astype(int))})
        save(leak, "epoch_split_leakage")
    print("shuffled epochs done", flush=True)
    cnn.simulation_check(output_dir)

    # Gradient boosting: leave-one-patient-out and nested tuning.
    folds = list(LeaveOneGroupOut().split(waves, y, groups))
    loso, nested, picks = [], [], {}
    for name, cols in SETS.items():
        X = frame[cols].to_numpy(float)
        loso.append(_row(name, GB, y, ev.oof_scores(X, y, folds, GB), groups))
        s, label, chosen = ev.nested_cv(X, y, groups, GB)
        fa = ev.fold_auc(y, s, splits)
        nested.append({"features": name, "model": GB, "fold_auc_mean": fa.mean(),
                       "fold_auc_sd": fa.std(ddof=1), **ev.with_ci(y, s, label, groups)})
        picks[name] = chosen
    save(loso, "leave_one_patient_out")
    save(nested, "nested")
    (output_dir / "extra_nested_choices.json").write_text(json.dumps(picks, indent=1, default=str))
    print("leave-one-patient-out and nested done", flush=True)

    # Other patient-grouped partitions.
    rep = []
    for seed in range(ev.N_REPEATS):
        sp = ev.patient_splits(y, groups, seed)
        todo = {(name, GB): lambda c=cols: ev.oof_scores(frame[c].to_numpy(float), y, sp, GB)
                for name, cols in SETS.items()}
        if seed < CNN_REPEATS:
            todo[WAVE, CNN] = lambda: cnn.oof_scores(waves, y, sp, (0,))[0]
        for (name, model), score in todo.items():
            s = score()
            if model == CNN:
                runs[f"patients apart, seed {seed}"] = s
                runs.to_csv(output_dir / "extra_cnn_partition_scores.csv", index=False)
            m = ev.metrics(y, s, (s >= .5).astype(int))
            rep.append({"features": name, "model": model, "seed": seed, "pooled_auc": m["auc"],
                        "mean_fold_auc": ev.fold_auc(y, s, sp).mean(),
                        "sensitivity": m["sensitivity"], "specificity": m["specificity"],
                        "accuracy": m["accuracy"]})
        save(rep, "repeated_splits")
        print(f"partition {seed + 1}/{ev.N_REPEATS}", flush=True)
