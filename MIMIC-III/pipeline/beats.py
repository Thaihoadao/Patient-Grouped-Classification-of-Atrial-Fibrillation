"""Beat detection in PPG and ECG, and interval-irregularity features.

The same interval features are computed from PPG pulse peaks and from ECG
R-peaks, so that the two modalities can be compared on equal terms.
"""
import neurokit2 as nk
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from pipeline.config import (
    FILTER_HIGH_HZ, FILTER_LOW_HZ, FILTER_ORDER, MIN_PEAK_DISTANCE_SECONDS,
    PEAK_PROMINENCE_STD_FRACTION,
)

MIN_INTERVAL_S, MAX_INTERVAL_S = 0.30, 2.50   # 200 and 24 beats/min
MIN_VALID_INTERVALS = 5
AGREEMENT_TOLERANCE_S = 0.15                  # Charlton et al. 2022
MAX_PULSE_DELAY_S = 1.0


def bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    sos = butter(FILTER_ORDER, [FILTER_LOW_HZ, FILTER_HIGH_HZ],
                 btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def ppg_beats(filtered: np.ndarray, fs: float, method: str = "msptdfast") -> np.ndarray:
    """Sample indices of systolic peaks in a band-pass-filtered PPG."""
    if method == "msptdfast":
        peaks = nk.ppg_findpeaks(filtered, sampling_rate=int(fs), method="charlton")["PPG_Peaks"]
        return np.unique(np.asarray(peaks, dtype=int))
    if method == "find_peaks":
        # Same rule as the baseline pipeline, applied per 30-s epoch.
        size, found = int(30 * fs), []
        for start in range(0, len(filtered) - size + 1, size):
            x = filtered[start:start + size]
            p, _ = find_peaks(
                x, distance=max(1, round(MIN_PEAK_DISTANCE_SECONDS * fs)),
                prominence=max(PEAK_PROMINENCE_STD_FRACTION * float(np.std(x)), 1e-12),
            )
            found.append(p + start)
        return np.concatenate(found)
    raise ValueError(method)


def ecg_beats(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Sample indices of R-peaks (NeuroKit2 default gradient detector)."""
    clean = nk.ecg_clean(ecg, sampling_rate=int(fs), method="neurokit")
    return np.asarray(
        nk.ecg_peaks(clean, sampling_rate=int(fs), method="neurokit")[1]["ECG_R_Peaks"], dtype=int
    )


def interval_features(beats: np.ndarray, fs: float, prefix: str) -> dict:
    """Mean interval, CV, RMSSD / mean interval, and turning-point ratio."""
    names = ("mean_s", "cv", "nrmssd", "tpr")
    intervals = np.diff(np.sort(beats)) / fs
    valid = (intervals >= MIN_INTERVAL_S) & (intervals <= MAX_INTERVAL_S)
    x = intervals[valid]
    if len(x) < MIN_VALID_INTERVALS:
        return {f"{prefix}_{n}": np.nan for n in names}
    # Successive differences only between intervals that were adjacent in time.
    adjacent = valid[1:] & valid[:-1]
    d = np.diff(intervals)[adjacent]
    mid, left, right = x[1:-1], x[:-2], x[2:]
    turning = ((mid > left) & (mid > right)) | ((mid < left) & (mid < right))
    mean = float(np.mean(x))
    return {
        f"{prefix}_mean_s": mean,
        f"{prefix}_cv": float(np.std(x, ddof=1) / mean),
        f"{prefix}_nrmssd": float(np.sqrt(np.mean(d ** 2)) / mean) if len(d) else np.nan,
        f"{prefix}_tpr": float(np.mean(turning)),
    }


def beat_agreement(ppg: np.ndarray, ecg: np.ndarray, fs: float) -> dict:
    """F1 of PPG beats against ECG R-peaks after removing one constant delay."""
    tol = int(round(AGREEMENT_TOLERANCE_S * fs))
    best = {"f1": 0.0, "sensitivity": 0.0, "ppv": 0.0, "delay_s": np.nan}
    if not len(ppg) or not len(ecg):
        return best
    for lag in range(0, int(MAX_PULSE_DELAY_S * fs) + 1, 2):
        shifted, i, j, tp = ppg - lag, 0, 0, 0
        while i < len(shifted) and j < len(ecg):     # one-to-one matching
            gap = shifted[i] - ecg[j]
            if abs(gap) <= tol:
                tp, i, j = tp + 1, i + 1, j + 1
            elif gap < 0:
                i += 1
            else:
                j += 1
        se, ppv = tp / len(ecg), tp / len(ppg)
        f1 = 2 * se * ppv / (se + ppv) if tp else 0.0
        if f1 > best["f1"]:
            best = {"f1": f1, "sensitivity": se, "ppv": ppv, "delay_s": lag / fs}
    return best


def template_sqi(x: np.ndarray, beats: np.ndarray, fs: float) -> float:
    """Mean correlation of each pulse with the epoch's average pulse.

    Morphology part of the PPG quality index of Orphanidou et al. (2015). Their
    additional heart-rate and interval-regularity rules are left out on purpose:
    they would reject atrial fibrillation itself.
    """
    if len(beats) < MIN_VALID_INTERVALS + 1:
        return 0.0
    half = int(round(np.median(np.diff(beats)) / 2))
    use = beats[(beats - half >= 0) & (beats + half < len(x))]
    if half < 5 or len(use) < MIN_VALID_INTERVALS:
        return 0.0
    pulses = np.stack([x[b - half:b + half + 1] for b in use])
    template = pulses.mean(axis=0)
    if template.std() == 0:
        return 0.0
    r = [np.corrcoef(p, template)[0, 1] if p.std() > 0 else 0.0 for p in pulses]
    return float(np.mean(r))
