"""10-s PPG epochs of two datasets, prepared in the same way.

MIMIC PERform AF: 35 intensive-care patients, one rhythm per patient, raw PPG.
Fuwai: 91 patients during catheter ablation (Liu et al. 2022), several rhythms
per patient. Only 10-s segments at 100 Hz are public. They are already band-pass
filtered (0.5-10 Hz) and scaled to 0-1 by the authors, and segments with
artifacts were removed. MIMIC is therefore cut to 10 s and scaled like Fuwai.

Fixed before any model was scored on Fuwai: epoch length, filter, scaling, the
features and models (unchanged from the main analysis), at most 120 training
epochs per patient (20 min of 10-s epochs, as in MIMIC), cut-off 0.5.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import loadmat
from scipy.signal import butter, detrend, resample_poly, sosfiltfilt

from pipeline.beats import bandpass, interval_features, ppg_beats, template_sqi
from pipeline.cnn import INPUT_HZ
from pipeline.config import ARCHIVE_DIR, FILTER_HIGH_HZ, FILTER_ORDER, FS_HZ, PROJECT_ROOT
from pipeline.data_loader import discover_records, read_signal
from pipeline.feature_extraction import extract_epoch_features
from pipeline.refined_features import waveform_features

FUWAI_DIR = PROJECT_ROOT / "external" / "PPGArrhythmiaDetection" / "valid_testDataset"
SECONDS, FUWAI_HZ = 10, 100
RHYTHMS = ("sinus rhythm", "PVC", "PAC", "VT", "SVT", "AF")


def scale(x):
    """0-1 scaling of each epoch, then removal of the linear trend."""
    x = (x - x.min(axis=-1, keepdims=True)) / np.ptp(x, axis=-1, keepdims=True)
    return detrend(x, axis=-1)


def mimic(archive_dir=ARCHIVE_DIR):
    size, parts, keys = int(SECONDS * FS_HZ), [], []
    for r in discover_records(archive_dir):
        x = bandpass(read_signal(r.data_path, "ppg")[0], r.sampling_rate_hz)
        n = len(x) // size
        parts.append(x[:n * size].reshape(n, size))
        keys += [("MIMIC", r.patient_id, i, "AF" if r.target else "sinus rhythm", r.target)
                 for i in range(n)]
    return scale(np.concatenate(parts)), keys


def fuwai(folder=FUWAI_DIR):
    """Patients are numbered in file order; the file names hold recording times and are not kept."""
    low = butter(FILTER_ORDER, FILTER_HIGH_HZ, btype="low", fs=FS_HZ, output="sos")
    parts, keys = [], []
    for number, path in enumerate(sorted(Path(folder).glob("*.mat")), 1):
        m = loadmat(path)
        labels = m["labels"].ravel().astype(int)
        x = resample_poly(m["ppgseg"].astype(float), int(FS_HZ), FUWAI_HZ, axis=1, padtype="line")
        parts.append(sosfiltfilt(low, x, axis=1))
        keys += [("Fuwai", f"F{number:02d}", i, RHYTHMS[k], int(k == 5)) for i, k in enumerate(labels)]
    return scale(np.concatenate(parts)), keys


def features(x):
    beats = ppg_beats(x, FS_HZ)
    z = (x - x.mean()) / x.std()
    return {**extract_epoch_features(x, FS_HZ), **interval_features(beats, FS_HZ, "pp"),
            **waveform_features(z, FS_HZ), "sqi": template_sqi(z, beats, FS_HZ)}


def for_network(X):
    x = resample_poly(X, INPUT_HZ, int(FS_HZ), axis=1, padtype="line")
    return ((x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)).astype(np.float32)


def table(X, keys, jobs=-1):
    rows = Parallel(n_jobs=jobs, batch_size=64)(delayed(features)(x) for x in X)
    frame = pd.DataFrame(keys, columns=["dataset", "patient_id", "epoch", "rhythm", "target"])
    out = pd.concat([frame, pd.DataFrame(rows)], axis=1)
    numbers = out.columns[5:]
    out[numbers] = out[numbers].replace([np.inf, -np.inf], np.nan)
    return out
