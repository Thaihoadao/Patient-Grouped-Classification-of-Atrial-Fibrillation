"""Scale-free PPG features, ECG interval features and signal quality per epoch.

Uses the same 1,400 epochs as the baseline. Differences from the baseline:
the recording is filtered before it is cut (no filter edge effects inside it),
beats come from MSPTDfast, every feature is independent of the amplitude unit
(recordings are stored on different scales), and duplicates are dropped.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import hilbert, welch

from pipeline.beats import (
    bandpass, beat_agreement, ecg_beats, interval_features, ppg_beats, template_sqi,
)
from pipeline.config import (
    ARCHIVE_DIR, EPOCH_SECONDS, FILTER_HIGH_HZ, FILTER_LOW_HZ, OUTPUT_DIR,
)
from pipeline.data_loader import discover_records, read_signal
from pipeline.feature_extraction import sample_entropy

PPG_FEATURES = [
    "pp_mean_s", "pp_cv", "pp_nrmssd", "pp_tpr",
    "band_spectral_entropy", "band_peak_hz", "waveform_sampen",
    "envelope_cv", "inst_freq_sd_hz",
]
ECG_FEATURES = ["rr_mean_s", "rr_cv", "rr_nrmssd", "rr_tpr"]


def waveform_features(x: np.ndarray, fs: float) -> dict:
    f, psd = welch(x, fs=fs, nperseg=1024)
    band = (f >= FILTER_LOW_HZ) & (f <= FILTER_HIGH_HZ)
    p = psd[band] / psd[band].sum()
    analytic = hilbert(x)
    envelope = np.abs(analytic)
    inst = np.diff(np.unwrap(np.angle(analytic))) * fs / (2 * np.pi)
    return {
        "band_spectral_entropy": float(-np.sum(p * np.log2(p + 1e-12)) / np.log2(len(p))),
        "band_peak_hz": float(f[band][np.argmax(psd[band])]),
        "waveform_sampen": sample_entropy(x),
        "envelope_cv": float(envelope.std() / envelope.mean()),
        "inst_freq_sd_hz": float(inst.std()),
    }


def run(archive_dir: Path = ARCHIVE_DIR, output_dir: Path = OUTPUT_DIR):
    epochs, patients = [], []
    records = discover_records(archive_dir)
    for number, r in enumerate(records, 1):
        fs = r.sampling_rate_hz
        size = int(round(EPOCH_SECONDS * fs))
        ppg, ppg_gap = read_signal(r.data_path, "ppg")
        ecg, _ = read_signal(r.data_path, "ecg")
        count = len(ppg) // size
        filtered = bandpass(ppg, fs)
        msptd = ppg_beats(filtered, fs, "msptdfast")
        simple = ppg_beats(filtered, fs, "find_peaks")
        r_peaks = ecg_beats(ecg, fs)
        end = count * size
        ref = r_peaks[r_peaks < end]
        a = beat_agreement(msptd[msptd < end], ref, fs)
        b = beat_agreement(simple[simple < end], ref, fs)
        patients.append({
            "patient_id": r.patient_id, "record_id": r.record_id, "target": r.target,
            "ppg_min": float(np.min(ppg)), "ppg_max": float(np.max(ppg)),
            "ppg_missing_pct": 100 * float(ppg_gap.mean()),
            "ecg_heart_rate_bpm": 60 * len(r_peaks) / (len(ecg) / fs),
            **{f"msptdfast_{k}": v for k, v in a.items()},
            **{f"find_peaks_{k}": v for k, v in b.items()},
        })
        for index in range(count):
            lo, hi = index * size, (index + 1) * size
            x = filtered[lo:hi] - filtered[lo:hi].mean()
            x = x / x.std()
            pb = msptd[(msptd >= lo) & (msptd < hi)] - lo
            eb = r_peaks[(r_peaks >= lo) & (r_peaks < hi)] - lo
            epochs.append({
                "patient_id": r.patient_id, "record_id": r.record_id,
                "target": r.target, "window_index": index,
                **interval_features(pb, fs, "pp"), **waveform_features(x, fs),
                **interval_features(eb, fs, "rr"),
                "sqi": template_sqi(x, pb, fs),
                "ppg_missing_pct": 100 * float(ppg_gap[lo:hi].mean()),
            })
        print(f"[{number}/{len(records)}] {r.record_id}: beat F1 "
              f"MSPTDfast {a['f1']:.3f}, find_peaks {b['f1']:.3f}")
    epochs, patients = pd.DataFrame(epochs), pd.DataFrame(patients)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs.to_csv(output_dir / "refined_features.csv", index=False)
    patients.to_csv(output_dir / "signal_audit_by_patient.csv", index=False)
    return epochs, patients
