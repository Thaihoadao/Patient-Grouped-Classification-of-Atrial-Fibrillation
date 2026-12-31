"""The C version on 1,400 epochs, in an emulated STM32F405, and its memory and run time.

1. The C code is compiled for the PC and compared with Python on every epoch.
2. The firmware runs in QEMU (board netduinoplus2: STM32F405, Cortex-M4F, 1 MB
   flash, 128 KB SRAM) on the first epoch of each of the 35 recordings.
   Instructions are counted with a hardware timer of the emulated chip.
3. Cycles are estimated with embedded/count_cycles.py on five of these epochs.
No physical board was used. The stored models have seen these patients, so the
probabilities say nothing about performance; they only show that C = Python.
"""
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from pipeline import evaluation as ev
from pipeline.config import ARCHIVE_DIR, FEATURES, FS_HZ, OUTPUT_DIR, PROJECT_ROOT
from pipeline.data_loader import discover_records, read_ppg

HERE = PROJECT_ROOT / "embedded"
MODELS = {"LR": "logistic_regression", "RF": "random_forest", "GB": "gradient_boosting", "SVM": "svm", "CNN": "cnn"}
STAGES = ("filter and detrending", "amplitude", "peaks and PP intervals", "sample entropy", "autoregressive", "Hilbert", "Welch spectrum")
CLOCK_HZ, CYCLE_EPOCHS = 168e6, (0, 8, 15, 20, 30)
N = 3750


def raw_epochs():
    x, keys = [], []
    for r in discover_records(ARCHIVE_DIR):
        p = read_ppg(r.data_path)
        x.append(p[:len(p) // N * N].reshape(-1, N))
        keys += [(r.patient_id, i) for i in range(len(x[-1]))]
    return np.concatenate(x), keys


def python_probability(name, frame, X):
    import skops.io as sio
    if name != "CNN":
        path = PROJECT_ROOT / "models" / f"ppg20_{MODELS[name]}.skops"
        model = sio.load(path, trusted=sio.get_untrusted_types(file=path))
        return model.predict_proba(frame[FEATURES].to_numpy(float))[:, 1], model
    import torch
    from scipy.signal import resample_poly

    from pipeline import cnn
    from pipeline.preprocessing import preprocess_epoch
    net = cnn.PulseCNN()
    net.load_state_dict(torch.load(PROJECT_ROOT / "models" / "cnn.pt", weights_only=True)[0])
    waves = np.array([resample_poly(preprocess_epoch(e, FS_HZ)[1], 25, 125, padtype="line") for e in X])
    waves = ((waves - waves.mean(1, keepdims=True)) / waves.std(1, keepdims=True)).astype(np.float32)
    return np.concatenate([cnn.predict(net.eval(), w) for w in np.array_split(waves, 10)]), net


def python_latency(models, frame, X, repeats=200):
    """One epoch at a time on one core of this machine."""
    import torch

    from pipeline.feature_extraction import extract_epoch_features
    from pipeline.preprocessing import preprocess_epoch
    torch.set_num_threads(1)
    pick = np.random.default_rng(ev.RANDOM_SEED).choice(len(X), repeats, replace=False)
    F, took = frame[FEATURES].to_numpy(float), {k: [] for k in ("filter and detrending", "20 features", *models)}
    if "RF" in models:
        models["RF"].set_params(estimator__n_jobs=1)
    for i in pick:
        t = time.perf_counter()
        x = preprocess_epoch(X[i], FS_HZ)[1].astype(np.float32)
        took["filter and detrending"].append(time.perf_counter() - t)
        t = time.perf_counter()
        extract_epoch_features(x, FS_HZ)
        took["20 features"].append(time.perf_counter() - t)
        for name, m in models.items():
            t = time.perf_counter()
            if name == "CNN":
                with torch.no_grad():
                    m(torch.zeros(1, 1, 750))
            else:
                m.predict_proba(F[i:i + 1])
            took[name].append(time.perf_counter() - t)
    return pd.DataFrame([{"step": k, "median_ms": 1e3 * np.median(v), "p5_ms": 1e3 * np.percentile(v, 5),
                          "p95_ms": 1e3 * np.percentile(v, 95)} for k, v in took.items()])


def run(output_dir=OUTPUT_DIR):
    if not shutil.which("arm-none-eabi-gcc") or not shutil.which("qemu-system-arm"):
        print("Skipped: needs arm-none-eabi-gcc, qemu-system-arm, make (see README).")
        return
    subprocess.run([sys.executable, "export_models.py"], cwd=HERE, check=True)
    subprocess.run(["make", "-s"], cwd=HERE, check=True, stderr=subprocess.DEVNULL)
    sys.path.insert(0, str(HERE))
    import count_cycles
    build = HERE / "build"
    X, keys = raw_epochs()
    frame = ev.load(output_dir)
    assert keys == list(zip(frame.patient_id, frame.window_index))
    X.astype(np.float32).tofile(build / "all.bin")
    first = np.arange(0, len(X), 40)
    X[first].astype(np.float32).tofile(build / "epochs.bin")
    agree, sizes, stages, fitted = [], [], [], {}
    for name in MODELS:
        subprocess.run([str(build / f"host_{name}"), str(build / "all.bin"), str(build / "host.bin")], check=True)
        c = np.fromfile(build / "host.bin", np.float32).reshape(-1, 21)
        p, fitted[name] = python_probability(name, frame, X)
        if name == "LR":
            F = frame[FEATURES].to_numpy(float)
            spread = np.nanstd(F, axis=0)
            gap = np.abs(c[:, :20] - F) / np.where(spread > 0, spread, 1)
            pd.DataFrame({"feature": FEATURES, "max_gap_in_sd": np.nanmax(gap, 0), "p99_gap_in_sd": np.nanpercentile(gap, 99, axis=0),
                          "correlation": [np.corrcoef(c[:, i], F[:, i])[0, 1] for i in range(20)]}).to_csv(
                output_dir / "embedded_features.csv", index=False)
        call = subprocess.run(["qemu-system-arm", "-M", "netduinoplus2", "-display", "none", "-monitor", "none", "-serial", "none",
                               "-semihosting-config", "enable=on,target=native", "-icount", "shift=0",
                               "-kernel", f"af_{name}.elf"], cwd=build, capture_output=True, text=True, timeout=1800)
        q = np.frombuffer((build / "result.bin").read_bytes(), np.uint32).reshape(-1, 31)
        assert call.returncode == 0 and len(q) == len(first), (call.returncode, call.stderr[-300:], len(q))
        fq, t, stack = q[:, :21].copy().view(np.float32), q[:, 21:30], q[:, 30]
        part = np.diff(t.astype(np.int64), axis=1)
        size = dict(zip(("text", "data", "bss"), map(int, re.findall(r"\d+", subprocess.run(
            ["arm-none-eabi-size", str(build / f"af_{name}.elf")], capture_output=True, text=True).stdout.splitlines()[1])[:3])))
        cycles = []
        for e in CYCLE_EPOCHS:
            stage, pc = count_cycles.run(build / f"af_{name}.elf", X[first[e]], name == "CNN")
            assert abs(pc - fq[e, 20]) < 1e-5, (name, e, pc, fq[e, 20])
            cycles.append([v for v in stage.values()])
        cycles = np.array(cycles, float)                    # epoch, stage, (instructions, cycles)
        ratio = cycles[:, :, 1].sum(1) / cycles[:, :, 0].sum(1)
        agree.append({"model": name, "epochs": len(p), "max_probability_gap": np.abs(c[:, 20] - p).max(),
                      "same_call": int(((c[:, 20] >= .5) == (p >= .5)).sum()), "epochs_emulated": len(first),
                      "max_gap_emulated": np.abs(fq[:, 20] - c[first, 20]).max(),
                      "same_call_emulated": int(((fq[:, 20] >= .5) == (p[first] >= .5)).sum())})
        sizes.append({"model": name, "flash_kb": (size["text"] + size["data"]) / 1024, "static_ram_kb": (size["data"] + size["bss"]) / 1024,
                      "stack_kb": stack.max() / 1024, "ram_kb": (size["data"] + size["bss"] + stack.max()) / 1024,
                      "instructions_m": part.sum(1).mean() / 1e6, "instructions_m_max": part.sum(1).max() / 1e6,
                      "unicorn_instructions_m": cycles[:, :, 0].sum(1).mean() / 1e6, "qemu_same_epochs_m": part.sum(1)[list(CYCLE_EPOCHS)].mean() / 1e6,
                      "cycles_per_instruction": ratio.mean(), "cycles_m": cycles[:, :, 1].sum(1).mean() / 1e6,
                      "cycles_m_max": cycles[:, :, 1].sum(1).max() / 1e6,
                      "ms_at_168mhz": 1e3 * cycles[:, :, 1].sum(1).mean() / CLOCK_HZ,
                      "ms_at_168mhz_max": 1e3 * cycles[:, :, 1].sum(1).max() / CLOCK_HZ,
                      "share_of_30s": cycles[:, :, 1].sum(1).mean() / CLOCK_HZ / 30})
        names = ("filter and detrending", "resampling", "model") if name == "CNN" else (*STAGES, "model")
        for i, s in enumerate(names):
            stages.append({"model": name, "stage": s, "instructions_m": cycles[:, i, 0].mean() / 1e6, "cycles_m": cycles[:, i, 1].mean() / 1e6,
                           "ms_at_168mhz": 1e3 * cycles[:, i, 1].mean() / CLOCK_HZ})
        print(agree[-1], sizes[-1], sep="\n", flush=True)
        pd.DataFrame(agree).to_csv(output_dir / "embedded_agreement.csv", index=False)
        pd.DataFrame(sizes).to_csv(output_dir / "embedded_size_and_time.csv", index=False)
        pd.DataFrame(stages).to_csv(output_dir / "embedded_stages.csv", index=False)


def latency(output_dir=OUTPUT_DIR):
    """Run alone on an idle machine."""
    X, _ = raw_epochs()
    frame = ev.load(output_dir)
    fitted = {name: python_probability(name, frame, X[:40])[1] for name in MODELS}
    latency = python_latency(fitted, frame, X)
    cpu = next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    latency["cpu"] = cpu
    latency.to_csv(output_dir / "embedded_python_latency.csv", index=False)
    print(latency.to_string())
