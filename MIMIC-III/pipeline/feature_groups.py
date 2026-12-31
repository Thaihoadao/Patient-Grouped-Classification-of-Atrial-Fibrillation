"""What does each group of the 20 baseline features add (among them AR and Hilbert)?

Three views, always with patients kept apart: all features without one group,
one group alone, and the loss of AUC when the values of one group are permuted
between the epochs of the test fold.
"""
import numpy as np
import pandas as pd

from pipeline import evaluation as ev
from pipeline.config import FEATURES, OUTPUT_DIR
from pipeline.machine_learning import make_model

GROUPS = {"Amplitude": ["mean", "std", "rms"], "Timing": ["pp_peaks_count", "pp_interval_mean_s", "pp_interval_std_s"],
          "Complexity": ["sample_entropy"], "Autoregressive": ["ar_1", "ar_2", "ar_3", "ar_4"],
          "Hilbert": ["env_mean", "env_std", "phase_sin_mean", "phase_cos_mean", "inst_freq_mean_hz", "inst_freq_std_hz"],
          "Spectrum": ["peak_frequency_hz", "total_power", "spectral_entropy"]}
MODELS = ("logistic_regression", "random_forest", "svm", "gradient_boosting")
assert sorted(sum(GROUPS.values(), [])) == sorted(FEATURES)


def single_features(output_dir=OUTPUT_DIR, partitions=10, shuffles=5):
    """Importance of each of the 20 baseline features in the random forest: Gini, and loss of AUC in new patients."""
    f = ev.load(output_dir)
    y, groups, X = f.target.to_numpy(int), f.patient_id.to_numpy(), f[FEATURES].to_numpy(float)
    gini, loss = [], []
    for k in range(partitions):
        s, broken, importance = np.full(len(y), np.nan), np.full((len(FEATURES), shuffles, len(y)), np.nan), []
        for a, b in ev.patient_splits(y, groups, k):
            fitted = make_model("random_forest").fit(X[a], y[a])
            importance.append(fitted.named_steps["estimator"].feature_importances_)
            s[b] = fitted.predict_proba(X[b])[:, 1]
            rng = np.random.default_rng([k, len(b)])
            for j in range(len(FEATURES)):
                for r in range(shuffles):
                    Z = X[b].copy()
                    Z[:, j] = Z[rng.permutation(len(b)), j]
                    broken[j, r, b] = fitted.predict_proba(Z)[:, 1]
        gini.append(np.mean(importance, axis=0))
        auc = ev.roc_auc_score(y, s)
        loss.append([auc - np.mean([ev.roc_auc_score(y, v) for v in broken[j]]) for j in range(len(FEATURES))])
    gini, loss = np.array(gini), np.array(loss)
    group = {n: g for g, names in GROUPS.items() for n in names}
    table = pd.DataFrame({"feature": FEATURES, "group": [group[n] for n in FEATURES],
                          "gini": gini.mean(0), "gini_min": gini.min(0), "gini_max": gini.max(0),
                          "permutation_loss": loss.mean(0), "permutation_min": loss.min(0), "permutation_max": loss.max(0)})
    table.sort_values("gini", ascending=False).to_csv(output_dir / "feature_importance_by_feature.csv", index=False)
    return table


def run(output_dir=OUTPUT_DIR, partitions=10, shuffles=5):
    single_features(output_dir, partitions, shuffles)
    f = ev.load(output_dir)
    y, groups, rows = f.target.to_numpy(int), f.patient_id.to_numpy(), []
    splits = [ev.patient_splits(y, groups, s) for s in range(partitions)]
    X = f[FEATURES].to_numpy(float)
    for model in MODELS:
        full, lost = [], {g: [] for g in GROUPS}
        for k, split in enumerate(splits):
            s, broken = np.full(len(y), np.nan), {g: np.full((shuffles, len(y)), np.nan) for g in GROUPS}
            for a, b in split:
                fitted = make_model(model).fit(X[a], y[a])
                s[b] = fitted.predict_proba(X[b])[:, 1]
                rng = np.random.default_rng([k, len(b)])
                for g, names in GROUPS.items():
                    cols = [FEATURES.index(n) for n in names]
                    for r in range(shuffles):
                        Z = X[b].copy()
                        Z[:, cols] = Z[rng.permutation(len(b))][:, cols]
                        broken[g][r, b] = fitted.predict_proba(Z)[:, 1]
            full.append(ev.roc_auc_score(y, s))
            for g in GROUPS:
                lost[g].append(full[-1] - np.mean([ev.roc_auc_score(y, v) for v in broken[g]]))
        for g, names in GROUPS.items():
            without = [FEATURES.index(n) for n in FEATURES if n not in names]
            alone = [FEATURES.index(n) for n in names]
            w, o = (np.array([ev.roc_auc_score(y, ev.oof_scores(X[:, c], y, split, model)) for split in splits])
                    for c in (without, alone))
            rows.append({"model": model, "group": g, "features": len(names), "all": np.mean(full), "without": w.mean(),
                         "change": (w - full).mean(), "change_min": (w - full).min(), "change_max": (w - full).max(),
                         "alone": o.mean(), "alone_min": o.min(), "alone_max": o.max(), "permutation_loss": np.mean(lost[g]),
                         "permutation_min": np.min(lost[g]), "permutation_max": np.max(lost[g])})
            pd.DataFrame(rows).to_csv(output_dir / "feature_groups.csv", index=False)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
