"""Are the autoregressive coefficients of the baseline numerically sound?

The baseline computes them from single-precision epochs, and NumPy then sums in
single precision. The Yule-Walker matrix of an oversampled, band-limited signal
is badly conditioned. This compares them with double precision and repeats the
classification with the more exact values.
"""
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.stats import mannwhitneyu

from pipeline import evaluation as ev
from pipeline.config import FEATURES, FS_HZ, OUTPUT_DIR
from pipeline.embedded_check import raw_epochs
from pipeline.feature_extraction import ar_coefficients
from pipeline.preprocessing import preprocess_epoch

AR = ["ar_1", "ar_2", "ar_3", "ar_4"]


def run(output_dir=OUTPUT_DIR, partitions=10):
    signals = [preprocess_epoch(e, FS_HZ)[1] for e in raw_epochs()[0]]
    f = ev.load(output_dir)
    exact, saved = np.array([ar_coefficients(e) for e in signals]), f[AR].to_numpy()
    condition = [np.linalg.cond(toeplitz([np.dot(e[:len(e) - k] - e.mean(), e[k:] - e.mean()) / len(e) for k in range(4)])) for e in signals]
    y, g = f.target.to_numpy(int), f.patient_id.to_numpy()
    A = f[FEATURES].to_numpy(float)
    B = A.copy()
    B[:, [FEATURES.index(a) for a in AR]] = exact
    each = pd.DataFrame(exact, columns=AR).assign(p=g, y=y).groupby("p").median()
    p = min(mannwhitneyu(each[each.y == 1][a], each[each.y == 0][a]).pvalue for a in AR)
    rows = []
    for model in ("logistic_regression", "random_forest", "svm", "gradient_boosting"):
        a, b = (np.array([ev.roc_auc_score(y, ev.oof_scores(X, y, ev.patient_splits(y, g, s), model)) for s in range(partitions)]) for X in (A, B))
        rows.append({"model": model, "auc_single": a.mean(), "auc_double": b.mean(), "difference": (b - a).mean(), "min": (b - a).min(),
                     "max": (b - a).max(), "max_gap_in_sd": (np.abs(exact - saved).max(0) / saved.std(0)).max(),
                     "condition_median": np.median(condition), "condition_max": np.max(condition), "min_patient_p_double": p})
    pd.DataFrame(rows).to_csv(output_dir / "ar_precision_check.csv", index=False)
