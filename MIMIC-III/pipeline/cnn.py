"""Small one-dimensional convolutional network on the PPG waveform.

Architecture and training settings were written down before the network was
scored and were not tuned afterwards. There is no early stopping, because the
only data left to stop on would be the test patients.
"""
import numpy as np
import torch
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from torch import nn

from pipeline.beats import bandpass
from pipeline.config import ARCHIVE_DIR, EPOCH_SECONDS
from pipeline.data_loader import discover_records, read_signal

INPUT_HZ = 25                 # 750 samples per epoch; the signal is band-limited to 8 Hz
CHANNELS = (16, 32, 64, 64, 64)
KERNEL = 7
DROPOUT = 0.5
TRAIN = {"passes": 20, "batch": 64, "lr": 1e-3, "weight_decay": 1e-2, "noise_sd": 0.05}


class PulseCNN(nn.Module):
    """Five convolution blocks, global average pooling, one output."""

    def __init__(self):
        super().__init__()
        layers, before = [], 1
        for channels in CHANNELS:
            layers += [nn.Conv1d(before, channels, KERNEL, padding=KERNEL // 2, bias=False),
                       nn.BatchNorm1d(channels), nn.ReLU(), nn.MaxPool1d(2)]
            before = channels
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(before, 1))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=-1)).squeeze(-1)


def parameter_count() -> int:
    return sum(p.numel() for p in PulseCNN().parameters())


def epochs_from(filtered, fs: float) -> np.ndarray:
    """Downsampled and standardized 30-s epochs of one band-pass-filtered recording."""
    size, epochs = int(round(EPOCH_SECONDS * fs)), []
    for index in range(len(filtered) // size):
        x = resample_poly(filtered[index * size:(index + 1) * size], INPUT_HZ, int(fs),
                          padtype="line")
        epochs.append((x - x.mean()) / x.std())
    return np.asarray(epochs, dtype=np.float32)


def waveforms(archive_dir=ARCHIVE_DIR):
    """The epochs of all recordings, in the order of the feature tables."""
    epochs, keys = [], []
    for r in discover_records(archive_dir):
        part = epochs_from(bandpass(read_signal(r.data_path, "ppg")[0], r.sampling_rate_hz),
                           r.sampling_rate_hz)
        epochs.append(part)
        keys += [(r.patient_id, r.record_id, r.target, index) for index in range(len(part))]
    return np.concatenate(epochs), keys


def fit(X, y, seed: int):
    """Train one network. Returns it with the mean training loss of each pass."""
    torch.set_num_threads(1)      # same numbers however many cores there are
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    X, y = torch.as_tensor(X)[:, None], torch.as_tensor(y, dtype=torch.float32)
    net = PulseCNN()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y == 0).sum() / (y == 1).sum())
    steps = TRAIN["passes"] * -(-len(y) // TRAIN["batch"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=TRAIN["lr"],
                                  weight_decay=TRAIN["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    history = []
    for _ in range(TRAIN["passes"]):
        net.train()
        total = 0.0
        for rows in torch.randperm(len(y), generator=rng).split(TRAIN["batch"]):
            batch = X[rows]
            shift = int(torch.randint(batch.shape[-1], (1,), generator=rng))
            batch = torch.roll(batch, shift, dims=-1)
            batch = batch + TRAIN["noise_sd"] * torch.randn(batch.shape, generator=rng)
            optimizer.zero_grad()
            loss = loss_fn(net(batch), y[rows])
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(rows)
        history.append(total / len(y))
    return net.eval(), history


def predict(net, X) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(net(torch.as_tensor(X)[:, None])).numpy().astype(float)


def _fold(X, y, train, test, seed):
    return predict(fit(X[train], y[train], seed)[0], X[test])


def oof_scores(X, y, splits, seeds):
    """Out-of-fold probability, one row per initialization."""
    jobs = [(i, seed, train, test) for train, test in splits for i, seed in enumerate(seeds)]
    parts = Parallel(n_jobs=-1)(delayed(_fold)(X, y, train, test, seed)
                                for _, seed, train, test in jobs)
    out = np.full((len(seeds), len(y)), np.nan)
    for (i, _, _, test), part in zip(jobs, parts):
        out[i, test] = part
    return out


def simulated_patients(patients: int, epochs: int, seed: int):
    """Pulse trains in which the classes differ only in how irregular the rhythm is.

    Every simulated patient has a pulse shape and a mean rate of his own, drawn
    from the same distributions in both classes.
    """
    rng = np.random.default_rng(seed)
    t, X, y = np.arange(30 * INPUT_HZ) / INPUT_HZ, [], []
    for patient in range(patients):
        af = patient % 2
        mean, cv = rng.uniform(0.6, 1.0), rng.uniform(0.12, 0.25) if af else rng.uniform(0.01, 0.05)
        width, width2 = rng.uniform(0.07, 0.12), rng.uniform(0.10, 0.18)
        delay, height = rng.uniform(0.22, 0.34), rng.uniform(0.1, 0.6)
        for _ in range(epochs):
            beats = np.cumsum(np.clip(rng.normal(mean, cv * mean, 80), 0.35, 2.0)) - 1
            x = rng.normal(0, 0.05, len(t))
            for b in beats[beats < 31]:
                x += np.exp(-((t - b) / width) ** 2) + height * np.exp(-((t - b - delay) / width2) ** 2)
            X.append((x - x.mean()) / x.std())
            y.append(af)
    return np.asarray(X, dtype=np.float32), np.asarray(y)


def simulation_check(output_dir, repeats: int = 3):
    """Same network, same number of training epochs, few or many training patients."""
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    X_new, y_new = simulated_patients(100, 10, seed=1000)
    rows = []
    for patients, epochs in ((28, 40), (280, 4)):
        for seed in range(repeats):
            net, _ = fit(*simulated_patients(patients, epochs, seed), seed)
            rows.append({"training_patients": patients, "epochs_per_patient": epochs, "seed": seed,
                         "auc_new_patients": roc_auc_score(y_new, predict(net, X_new))})
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "extra_cnn_simulation.csv", index=False)
    return table
