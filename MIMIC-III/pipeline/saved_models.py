"""Train the paper's models on all 35 patients, store them, and apply them to a file.

The stored models have seen every patient of the dataset. Their performance is
the cross-validated one in the result tables; scoring them on this dataset again
would only measure memory.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as sio

from pipeline import evaluation as ev
from pipeline.beats import bandpass, interval_features, ppg_beats, template_sqi
from pipeline.config import ARCHIVE_DIR, EPOCH_SECONDS, FEATURES, FS_HZ, OUTPUT_DIR, PROJECT_ROOT
from pipeline.data_loader import read_signal
from pipeline.extra_models import CNN_SEEDS, GB
from pipeline.feature_extraction import extract_epoch_features
from pipeline.machine_learning import AVAILABLE_MODELS, make_model
from pipeline.preprocessing import preprocess_epoch
from pipeline.refined_features import PPG_FEATURES, waveform_features

MODEL_DIR = PROJECT_ROOT / "models"
SETS = {"ppg20": FEATURES, "ppg9": PPG_FEATURES}
NAMES = [f"{s}_{m}" for s in SETS for m in (*AVAILABLE_MODELS, GB)] + ["cnn"]


def export(archive_dir: Path = ARCHIVE_DIR, output_dir: Path = OUTPUT_DIR,
           model_dir: Path = MODEL_DIR):
    import torch

    from pipeline import cnn

    model_dir.mkdir(parents=True, exist_ok=True)
    frame = ev.load(output_dir)
    y = frame.target.to_numpy(int)
    for short, columns in SETS.items():
        for model in (*AVAILABLE_MODELS, GB):
            fitted = make_model(model).fit(frame[columns].to_numpy(float), y)
            sio.dump(fitted, model_dir / f"{short}_{model}.skops", compression=8)
    waves, keys = cnn.waveforms(archive_dir)
    nets = [cnn.fit(waves, np.array([k[2] for k in keys]), seed)[0].state_dict()
            for seed in CNN_SEEDS]
    torch.save(nets, model_dir / "cnn.pt")
    (model_dir / "features.json").write_text(json.dumps(SETS, indent=1))
    print(f"Saved {len(NAMES)} models to {model_dir}")


def describe(data_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Both PPG feature sets and the signal quality of each 30-s epoch of a 125-Hz CSV."""
    ppg, _ = read_signal(data_path, "ppg")
    size = int(EPOCH_SECONDS * FS_HZ)
    if len(ppg) < size:
        raise ValueError(f"{data_path} holds less than {EPOCH_SECONDS} s of PPG at {FS_HZ:g} Hz.")
    filtered = bandpass(ppg, FS_HZ)
    beats = ppg_beats(filtered, FS_HZ)
    rows = []
    for index in range(len(ppg) // size):
        lo, hi = index * size, (index + 1) * size
        x = filtered[lo:hi] - filtered[lo:hi].mean()
        x = x / x.std()
        inside = beats[(beats >= lo) & (beats < hi)] - lo
        _, cleaned = preprocess_epoch(ppg[lo:hi], FS_HZ)
        rows.append({"epoch": index, "start_s": index * EPOCH_SECONDS,
                     **extract_epoch_features(cleaned.astype(np.float32), FS_HZ),
                     **interval_features(inside, FS_HZ, "pp"), **waveform_features(x, FS_HZ),
                     "sqi": template_sqi(x, inside, FS_HZ)})
    return pd.DataFrame(rows), filtered


def predict_file(data_path: Path, name: str, model_dir: Path = MODEL_DIR) -> pd.DataFrame:
    """AF probability and a three-way call (AF, non-AF, uninterpretable) per epoch."""
    if name not in NAMES:
        raise ValueError(f"Unknown model '{name}'. Choose from {NAMES}.")
    table, filtered = describe(data_path)
    if name == "cnn":
        import torch

        from pipeline import cnn
        waves = cnn.epochs_from(filtered, FS_HZ)
        probability = np.zeros(len(waves))
        states = torch.load(model_dir / "cnn.pt", weights_only=True)
        for state in states:
            net = cnn.PulseCNN()
            net.load_state_dict(state)
            probability += cnn.predict(net.eval(), waves) / len(states)
    else:
        path = model_dir / f"{name}.skops"
        # Only scikit-learn's own classes and NumPy data types may be loaded.
        unknown = sio.get_untrusted_types(file=path)
        if any(not t.startswith("sklearn.") and t != "numpy.dtype" for t in unknown):
            raise ValueError(f"{path} contains unexpected types: {unknown}")
        X = table[SETS[name.split("_")[0]]].to_numpy(float)
        probability = sio.load(path, trusted=unknown).predict_proba(X)[:, 1]
    out = table[["epoch", "start_s", "sqi"]].copy()
    out["probability_af"] = probability
    out["call"] = np.where(out.sqi < ev.SQI_THRESHOLD, "uninterpretable",
                           np.where(probability >= .5, "AF", "non-AF"))
    return out
