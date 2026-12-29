"""Univariate comparisons with the patient, not the epoch, as the unit.

Epoch-level tests are kept only to show how far they overstate certainty.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

from pipeline.config import FEATURE_GROUPS, FEATURES, OUTPUT_DIR, RANDOM_SEED
from pipeline.evaluation import load
from pipeline.refined_features import ECG_FEATURES, PPG_FEATURES


def _auc_ci(af, non, n=5000):
    rng = np.random.default_rng(RANDOM_SEED)
    a = af[rng.integers(0, len(af), (n, len(af)))]
    b = non[rng.integers(0, len(non), (n, len(non)))]
    d = a[:, :, None] - b[:, None, :]
    return np.percentile(((d > 0) + 0.5 * (d == 0)).mean(axis=(1, 2)), [2.5, 97.5])


def table(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    patients = frame.groupby("patient_id")[features + ["target"]].median()
    rows = []
    for name in features:
        af, non = (frame.loc[frame.target == t, name].dropna().to_numpy() for t in (1, 0))
        paf, pnon = (patients.loc[patients.target == t, name].to_numpy() for t in (1, 0))
        e = mannwhitneyu(af, non)
        tied = len(np.unique(np.r_[paf, pnon])) < len(paf) + len(pnon)
        p = mannwhitneyu(paf, pnon, method="asymptotic" if tied else "exact")
        lo, hi = _auc_ci(paf, pnon)
        rows.append({
            "feature": name, "group": FEATURE_GROUPS.get(name, ""),
            "epoch_p": e.pvalue, "epoch_rank_biserial": 2 * e.statistic / (len(af) * len(non)) - 1,
            **{f"non_af_{q}": np.percentile(pnon, v) for q, v in (("q1", 25), ("median", 50), ("q3", 75))},
            **{f"af_{q}": np.percentile(paf, v) for q, v in (("q1", 25), ("median", 50), ("q3", 75))},
            "patient_p": p.pvalue, "patient_auc": p.statistic / (len(paf) * len(pnon)),
            "patient_auc_lo": lo, "patient_auc_hi": hi,
        })
    out = pd.DataFrame(rows)
    out["patient_q_bh"] = false_discovery_control(out.patient_p, method="bh")
    return out


def run(output_dir: Path = OUTPUT_DIR):
    frame = load(output_dir)
    baseline = table(frame, FEATURES)
    refined = table(frame, PPG_FEATURES + ECG_FEATURES)
    baseline.to_csv(output_dir / "patient_level_statistics.csv", index=False)
    refined.to_csv(output_dir / "patient_level_statistics_refined.csv", index=False)
    return baseline, refined
