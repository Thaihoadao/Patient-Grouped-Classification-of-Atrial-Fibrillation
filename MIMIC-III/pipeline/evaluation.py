"""Patient-level evaluation: uncertainty, split sensitivity, leakage, nested CV.

Everything here resamples or splits patients, never epochs, except the one
experiment whose purpose is to show what happens when epochs are split.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV, LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pipeline.config import CV_SPLITS, FEATURES, OUTPUT_DIR, RANDOM_SEED
from pipeline.machine_learning import AVAILABLE_MODELS, make_model
from pipeline.refined_features import ECG_FEATURES, PPG_FEATURES

N_BOOT = 2000
N_REPEATS = 50
SQI_THRESHOLD = 0.86          # Orphanidou et al. 2015, fixed before any result
FEATURE_SETS = {
    "PPG-20 (baseline)": FEATURES,
    "PPG-9 (scale-free)": PPG_FEATURES,
    "ECG-4 (RR intervals)": ECG_FEATURES,
    "PPG-9 + ECG-4": PPG_FEATURES + ECG_FEATURES,
}


def load(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    base = pd.read_csv(output_dir / "epoch_features.csv")
    refined = pd.read_csv(output_dir / "refined_features.csv")
    keys = ["patient_id", "record_id", "target", "window_index"]
    frame = base.merge(refined, on=keys, how="inner", validate="one_to_one")
    if len(frame) != len(base):
        raise ValueError("Baseline and refined epochs do not match.")
    return frame


def patient_splits(y, groups, seed=RANDOM_SEED):
    splitter = StratifiedGroupKFold(CV_SPLITS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def oof_scores(X, y, splits, model: str) -> np.ndarray:
    out = np.full(len(y), np.nan)
    for train, test in splits:
        out[test] = make_model(model).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return out


def best_threshold(y, score) -> float:
    """Cut-off that maximises balanced accuracy, from training data only."""
    order = np.unique(score)
    cuts = np.r_[order[0] - 1, (order[1:] + order[:-1]) / 2]
    pos, neg = np.sort(score[y == 1]), np.sort(score[y == 0])
    se = 1 - np.searchsorted(pos, cuts, side="left") / len(pos)
    sp = np.searchsorted(neg, cuts, side="left") / len(neg)
    return float(cuts[np.argmax(se + sp)])


def metrics(y, score, label) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, label, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y, score), "auprc": average_precision_score(y, score),
        "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
    }


def patient_resamples(y, groups, n=N_BOOT, seed=RANDOM_SEED):
    """Row indices for a class-stratified bootstrap of whole patients."""
    rng = np.random.default_rng(seed)
    rows = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    af = [g for g in rows if y[rows[g][0]] == 1]
    non = [g for g in rows if y[rows[g][0]] == 0]
    for _ in range(n):
        take = np.r_[rng.choice(af, len(af)), rng.choice(non, len(non))]
        yield np.concatenate([rows[g] for g in take])


def with_ci(y, score, label, groups) -> dict:
    point = metrics(y, score, label)
    draws = pd.DataFrame([
        metrics(y[i], score[i], label[i]) for i in patient_resamples(y, groups)
    ])
    out = {}
    for name, value in point.items():
        lo, hi = np.percentile(draws[name], [2.5, 97.5])
        out |= {name: value, f"{name}_lo": lo, f"{name}_hi": hi}
    return out


def patient_mean(y, score, groups):
    t = pd.DataFrame({"g": groups, "y": y, "s": score}).groupby("g").mean()
    return t.y.to_numpy(int), t.s.to_numpy(), t.index.to_numpy()


def paired_auc_difference(y, a, b, groups) -> dict:
    d = [roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i])
         for i in patient_resamples(y, groups)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"difference": roc_auc_score(y, a) - roc_auc_score(y, b), "lo": lo, "hi": hi}


def nested_grid(model: str):
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if model == "random_forest":
        steps.append(("estimator", RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            random_state=RANDOM_SEED, n_jobs=-1)))
        grid = {"estimator__max_features": ["sqrt", 0.5],
                "estimator__min_samples_leaf": [2, 10, 40]}
    elif model == "gradient_boosting":
        steps.append(("estimator", HistGradientBoostingClassifier(
            class_weight="balanced", random_state=RANDOM_SEED)))
        grid = {"estimator__learning_rate": [0.03, 0.1],
                "estimator__max_leaf_nodes": [4, 8, 31]}
    elif model == "svm":
        steps += [("scaler", StandardScaler()),
                  ("estimator", SVC(class_weight="balanced"))]
        grid = {"estimator__C": [0.1, 1, 10], "estimator__gamma": [0.01, 0.1, "scale"]}
    else:
        steps += [("scaler", StandardScaler()), ("estimator", LogisticRegression(
            class_weight="balanced", max_iter=5000))]
        grid = {"estimator__C": [0.001, 0.01, 0.1, 1, 10]}
    return Pipeline(steps), grid


def _score(estimator, X):
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    return estimator.decision_function(X)


def nested_cv(X, y, groups, model: str, seed=RANDOM_SEED):
    """Inner grouped folds choose hyperparameters and the cut-off."""
    score, label, chosen = np.full(len(y), np.nan), np.zeros(len(y), int), []
    for train, test in patient_splits(y, groups, seed):
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(
            X[train], y[train], groups[train]))
        pipe, grid = nested_grid(model)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner).fit(X[train], y[train])
        method = "predict_proba" if hasattr(search.best_estimator_, "predict_proba") else "decision_function"
        held = cross_val_predict(clone(search.best_estimator_), X[train], y[train],
                                 cv=inner, method=method)
        held = held[:, 1] if held.ndim == 2 else held
        cut = best_threshold(y[train], held)
        s = _score(search.best_estimator_, X[test])
        # Shift by the cut-off so that 0 is the decision boundary in every fold.
        score[test], label[test] = s - cut, (s >= cut).astype(int)
        chosen.append({**search.best_params_, "cutoff": cut})
    return score, label, chosen


def fold_auc(y, score, splits) -> np.ndarray:
    return np.array([roc_auc_score(y[t], score[t]) for _, t in splits])


def run(output_dir: Path = OUTPUT_DIR, repeats: int = N_REPEATS):
    frame = load(output_dir)
    y = frame.target.to_numpy(int)
    groups = frame.patient_id.astype(str).to_numpy()
    splits = patient_splits(y, groups)
    entropy = frame.spectral_entropy.to_numpy()
    main, pat, scores, diffs = [], [], {}, []

    # One feature, one cut-off learned on the training patients.
    label = np.zeros(len(y), int)
    for train, test in splits:
        label[test] = (entropy[test] >= best_threshold(y[train], entropy[train])).astype(int)
    fa = fold_auc(y, entropy, splits)
    main.append({"features": "Spectral entropy alone", "model": "threshold", "protocol": "fixed",
                 "fold_auc_mean": fa.mean(), "fold_auc_sd": fa.std(ddof=1),
                 **with_ci(y, entropy, label, groups)})
    scores["Spectral entropy alone", "threshold"] = entropy
    py, ps, pg = patient_mean(y, entropy, groups)
    pat.append({"features": "Spectral entropy alone", "model": "threshold",
                **{k: v for k, v in with_ci(py, ps, (ps >= 0).astype(int), pg).items()
                   if k.startswith("auc")}})

    for set_name, columns in FEATURE_SETS.items():
        X = frame[columns].to_numpy(float)
        for model in AVAILABLE_MODELS:
            s = oof_scores(X, y, splits, model)
            scores[set_name, model] = s
            fa = fold_auc(y, s, splits)
            main.append({"features": set_name, "model": model, "protocol": "fixed",
                         "fold_auc_mean": fa.mean(), "fold_auc_sd": fa.std(ddof=1),
                         **with_ci(y, s, (s >= .5).astype(int), groups)})
            py, ps, pg = patient_mean(y, s, groups)
            m = with_ci(py, ps, (ps >= .5).astype(int), pg)
            pat.append({"features": set_name, "model": model,
                        "correct": int(((ps >= .5) == py).sum()), "patients": len(py), **m})
            print("fixed", set_name, model, round(main[-1]["auc"], 3), flush=True)
    for (set_name, model), s in scores.items():
        if set_name.startswith("PPG-20") or set_name.startswith("PPG-9 (") or set_name.startswith("ECG"):
            diffs.append({"a": f"{set_name} {model}", "b": "Spectral entropy alone",
                          **paired_auc_difference(y, s, entropy, groups)})
    for a, b in (("svm", "logistic_regression"), ("svm", "random_forest"),
                 ("random_forest", "logistic_regression")):
        diffs.append({"a": f"PPG-20 {a}", "b": f"PPG-20 {b}", **paired_auc_difference(
            y, scores["PPG-20 (baseline)", a], scores["PPG-20 (baseline)", b], groups)})
    pd.DataFrame(main).to_csv(output_dir / "eval_fixed_with_ci.csv", index=False)
    pd.DataFrame(pat).to_csv(output_dir / "eval_patient_level.csv", index=False)
    pd.DataFrame(diffs).to_csv(output_dir / "eval_paired_auc_differences.csv", index=False)
    oof = frame[["patient_id", "record_id", "target", "window_index", "sqi", "spectral_entropy"]].copy()
    for (set_name, model), s in scores.items():
        if model != "threshold":
            oof[f"{set_name}|{model}"] = s
    oof.to_csv(output_dir / "eval_oof_scores.csv", index=False)

    # Quality gate: the models are unchanged, only the scored epochs differ.
    good = frame.sqi.to_numpy() >= SQI_THRESHOLD
    gate = []
    for (set_name, model), s in scores.items():
        if model == "threshold" or set_name.startswith("PPG-20") or set_name.startswith("PPG-9 ("):
            lab = label if model == "threshold" else (s >= .5).astype(int)
            gate.append({"features": set_name, "model": model, "coverage": good.mean(),
                         "coverage_af": good[y == 1].mean(), "coverage_non_af": good[y == 0].mean(),
                         "patients_scored": len(np.unique(groups[good])),
                         **with_ci(y[good], s[good], lab[good], groups[good])})
    pd.DataFrame(gate).to_csv(output_dir / "eval_quality_gate.csv", index=False)
    print("quality gate done", flush=True)

    # What the same baseline would report if epochs were split at random.
    X = frame[FEATURES].to_numpy(float)
    leak = []
    for model in AVAILABLE_MODELS:
        for seed in range(10):
            sp = list(StratifiedKFold(CV_SPLITS, shuffle=True, random_state=seed).split(X, y))
            s = oof_scores(X, y, sp, model)
            leak.append({"model": model, "seed": seed, **metrics(y, s, (s >= .5).astype(int))})
    pd.DataFrame(leak).to_csv(output_dir / "eval_epoch_split_leakage.csv", index=False)
    print("leakage done", flush=True)

    # Leave-one-patient-out and repeated grouped splits.
    loso = []
    folds = list(LeaveOneGroupOut().split(X, y, groups))
    for set_name in ("PPG-20 (baseline)", "PPG-9 (scale-free)"):
        Z = frame[FEATURE_SETS[set_name]].to_numpy(float)
        for model in AVAILABLE_MODELS:
            s = oof_scores(Z, y, folds, model)
            loso.append({"features": set_name, "model": model,
                         **with_ci(y, s, (s >= .5).astype(int), groups)})
    pd.DataFrame(loso).to_csv(output_dir / "eval_leave_one_patient_out.csv", index=False)
    print("leave-one-patient-out done", flush=True)
    rep = []
    for seed in range(repeats):
        sp = patient_splits(y, groups, seed)
        rep.append({"features": "Spectral entropy alone", "model": "threshold", "seed": seed,
                    "mean_fold_auc": fold_auc(y, entropy, sp).mean(), "pooled_auc": roc_auc_score(y, entropy)})
        for set_name, columns in FEATURE_SETS.items():
            Z = frame[columns].to_numpy(float)
            for model in AVAILABLE_MODELS:
                s = oof_scores(Z, y, sp, model)
                m = metrics(y, s, (s >= .5).astype(int))
                rep.append({"features": set_name, "model": model, "seed": seed,
                            "mean_fold_auc": fold_auc(y, s, sp).mean(), "pooled_auc": m["auc"],
                            "sensitivity": m["sensitivity"], "specificity": m["specificity"],
                            "accuracy": m["accuracy"]})
        if seed % 10 == 9:
            pd.DataFrame(rep).to_csv(output_dir / "eval_repeated_splits.csv", index=False)
            print(f"repeat {seed + 1}/{repeats}", flush=True)
    pd.DataFrame(rep).to_csv(output_dir / "eval_repeated_splits.csv", index=False)
    run_checks(output_dir)
    return frame


def run_checks(output_dir: Path = OUTPUT_DIR):
    """Three small checks quoted in the text of the paper."""
    frame = load(output_dir)
    y = frame.target.to_numpy(int)
    groups = frame.patient_id.astype(str).to_numpy()
    splits = patient_splits(y, groups)
    rows = []
    # 1. Is the SVM miss of patient p081349 caused by amplitude units?
    amplitude = {"mean", "std", "rms", "env_mean", "env_std", "total_power"}
    missed = groups == "p081349"
    for name, columns in (("all 20 features", FEATURES),
                          ("without 6 amplitude features", [f for f in FEATURES if f not in amplitude])):
        s = oof_scores(frame[columns].to_numpy(float), y, splits, "svm")
        rows.append({"check": "SVM epochs missed in p081349", "setting": name,
                     "value": int((s[missed] < .5).sum())})
    # 2. What happens to the two failed recordings when epochs are shuffled?
    failed = np.isin(groups, ["p062160", "p087675"])
    X = frame[FEATURES].to_numpy(float)
    shuffled = list(StratifiedKFold(CV_SPLITS, shuffle=True, random_state=0).split(X, y))
    for name, sp in (("patients kept apart", splits), ("epochs shuffled, seed 0", shuffled)):
        s = oof_scores(X, y, sp, "svm")
        rows.append({"check": "SVM false positives in p062160 and p087675", "setting": name,
                     "value": int((s[failed] >= .5).sum())})
    # 3. Does the quality threshold matter?
    oof = pd.read_csv(output_dir / "eval_oof_scores.csv")
    for cut in (0.80, SQI_THRESHOLD, 0.90):
        keep = oof.sqi >= cut
        rows.append({"check": "Quality gate: epochs accepted", "setting": f"threshold {cut:.2f}",
                     "value": keep.mean()})
        for model in AVAILABLE_MODELS:
            k = oof[keep & (oof.target == 0)]
            rows.append({"check": f"Quality gate: specificity, {model}", "setting": f"threshold {cut:.2f}",
                         "value": float((k[f"PPG-20 (baseline)|{model}"] < .5).mean())})
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "eval_checks.csv", index=False)
    return table


def run_nested(output_dir: Path = OUTPUT_DIR):
    frame = load(output_dir)
    y = frame.target.to_numpy(int)
    groups = frame.patient_id.astype(str).to_numpy()
    splits = patient_splits(y, groups)
    rows, picks = [], {}
    for set_name, columns in FEATURE_SETS.items():
        X = frame[columns].to_numpy(float)
        for model in AVAILABLE_MODELS:
            s, label, chosen = nested_cv(X, y, groups, model)
            fa = fold_auc(y, s, splits)
            # Pooled AUC is not comparable across folds here (each fold has its own
            # model and cut-off), so the fold mean is the ranking summary to quote.
            rows.append({"features": set_name, "model": model, "protocol": "nested",
                         "fold_auc_mean": fa.mean(), "fold_auc_sd": fa.std(ddof=1),
                         **with_ci(y, s, label, groups)})
            picks[f"{set_name}|{model}"] = chosen
            print("nested", set_name, model, round(fa.mean(), 3), flush=True)
            pd.DataFrame(rows).to_csv(output_dir / "eval_nested.csv", index=False)
    (output_dir / "eval_nested_choices.json").write_text(json.dumps(picks, indent=1, default=str))
