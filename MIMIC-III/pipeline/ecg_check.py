"""Checks of the reference rhythm on the ECG, and of the segment counts of a
related preprint. Neither uses a classifier or changes any label.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from pipeline.beats import ecg_beats
from pipeline.config import ARCHIVE_DIR, OUTPUT_DIR
from pipeline.data_loader import discover_records, read_signal

QRS_HALF = 12               # samples at 125 Hz: 96 ms on each side of R
P_START, P_END = 30, 8      # 240 to 72 ms before R
SAME_SHAPE = 0.80           # QRS correlation below this: beat of another shape
PREMATURE = 0.85            # RR shorter than this share of the median RR


def rhythm(ecg: np.ndarray, fs: float) -> dict:
    """P-wave repeatability, share of odd-shaped beats, and RR variability.

    P-wave repeatability is the mean correlation, over beats, between the ECG
    just before one QRS and the average of the same interval in all other
    beats. It is near 1 when the same wave precedes every QRS and near 0 when
    nothing repeatable does. Odd-shaped beats and the beat after each are left
    out of it.
    """
    x = sosfiltfilt(butter(3, [0.5, 40], btype="bandpass", fs=fs, output="sos"), ecg)
    beats = ecg_beats(x, fs)
    beats = beats[(beats > 40) & (beats < len(x) - 40)]
    qrs = np.stack([x[b - QRS_HALF:b + QRS_HALF + 1] for b in beats])
    qrs = qrs - qrs.mean(axis=1, keepdims=True)
    typical = np.median(qrs, axis=0)
    shape = np.array([np.corrcoef(q, typical)[0, 1] for q in qrs])
    rr = np.r_[np.nan, np.diff(beats) / fs]
    odd = shape < SAME_SHAPE
    normal = ~odd & ~np.r_[False, odd[:-1]]
    p = np.stack([x[b - P_START:b - P_END] for b in beats[normal]])
    p = p - p.mean(axis=1, keepdims=True)
    total, n = p.sum(axis=0), len(p)
    r = [np.corrcoef(w, (total - w) / (n - 1))[0, 1] for w in p if w.std() > 0]
    adjacent = np.diff(np.flatnonzero(normal)) == 1
    rr_normal = np.diff(beats[normal])[adjacent] / fs
    return {
        "beats": len(beats), "p_wave_repeatability": float(np.mean(r)),
        "odd_beats_pct": 100 * float(odd.mean()),
        "odd_beats_premature_pct": 100 * float((odd & (rr < PREMATURE * np.nanmedian(rr))).sum() / max(odd.sum(), 1)),
        "rr_cv_all": float(np.nanstd(rr) / np.nanmean(rr)),
        "rr_cv_without_odd": float(rr_normal.std() / rr_normal.mean()),
    }


def run(archive_dir: Path = ARCHIVE_DIR, output_dir: Path = OUTPUT_DIR):
    rows, segments = [], []
    for r in discover_records(archive_dir):
        ecg, ecg_gap = read_signal(r.data_path, "ecg")
        _, ppg_gap = read_signal(r.data_path, "ppg")
        rows.append({"patient_id": r.patient_id, "record_id": r.record_id,
                     "target": r.target, **rhythm(ecg, r.sampling_rate_hz)})
        # Singh et al. (arXiv:2602.18036): 15 segments of 10,000 samples per
        # subject, segments with missing samples removed.
        for i in range(15):
            s = slice(i * 10_000, (i + 1) * 10_000)
            segments.append({"target": r.target, "missing": bool(ppg_gap[s].any() or ecg_gap[s].any())})
    table, seg = pd.DataFrame(rows), pd.DataFrame(segments)
    kept = seg[~seg.missing]
    counts = pd.DataFrame([{
        "segments": len(seg), "with_missing_samples": int(seg.missing.sum()),
        "kept_af": int((kept.target == 1).sum()), "kept_non_af": int((kept.target == 0).sum()),
    }])
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "ecg_rhythm_check.csv", index=False)
    counts.to_csv(output_dir / "segment_count_check.csv", index=False)
    return table, counts
