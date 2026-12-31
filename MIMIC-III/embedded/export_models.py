"""Write the filter tables and the stored models (all 35 MIMIC patients) as C headers."""
import sys
from pathlib import Path

import numpy as np
import skops.io as sio
import torch
from scipy.signal import butter, firwin, sosfilt_zi, windows

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pipeline.config import FEATURES, FILTER_HIGH_HZ, FILTER_LOW_HZ, FILTER_ORDER, FS_HZ  # noqa: E402


def c(name, values, kind="float"):
    a = np.asarray(values)
    text = lambda v: ("%d" % v) if kind != "float" else (repr(float(np.float32(v))) + "f").replace("nanf", "NAN")
    if a.ndim == 0:
        return f"#define {name} {text(a)}\n"
    dims = "".join(f"[{n}]" for n in a.shape)
    flat = [text(v) for v in a.ravel()]
    if a.ndim == 2:
        flat = ["{" + ",".join(flat[i:i + a.shape[1]]) + "}" for i in range(0, len(flat), a.shape[1])]
    return f"static const {kind} {name}{dims} = {{\n" + ",\n".join(
        ",".join(flat[i:i + 8]) for i in range(0, len(flat), 8)) + "};\n"


def twiddles(n):
    w = np.exp(-2j * np.pi * np.arange(n) / n)
    return f"static const cpx TWIDDLE_{n}[{n}] = {{\n" + ",\n".join(
        f"{{{np.float32(z.real)!r}f,{np.float32(z.imag)!r}f}}".replace("np.float32(", "").replace(")", "") for z in w) + "};\n"


def below(t):
    """Largest single-precision number <= t: x <= t gives the same answer for every float x."""
    f = np.float32(t)
    return np.nextafter(f, np.float32(-np.inf)) if float(f) > t else f


def tree_nodes(left, right, feature, threshold, value):
    out = []

    def walk(i):
        k = len(out)
        if left[i] < 0 or left[i] == i:
            out.append((np.float32(value[i]), 0, -1))
            return
        out.append(None)
        walk(left[i])
        out[k] = (below(threshold[i]), len(out) - k, feature[i])
        walk(right[i])
    walk(0)
    return out


def forest(trees, medians):
    nodes, root = [], []
    for t in trees:
        root.append(len(nodes))
        nodes += tree_nodes(*t)
    assert max(n[1] for n in nodes) < 65536
    body = ",\n".join(f"{{{float(v)!r}f,{r},{f}}}" for v, r, f in nodes)
    return (f"#define TREES {len(root)}\n#define NODE_COUNT {len(nodes)}\n" + c("MEDIAN", medians)
            + c("ROOT", root, "uint32_t") + f"static const node NODES[{len(nodes)}] = {{\n{body}}};\n")


def main():
    sos = butter(FILTER_ORDER, [FILTER_LOW_HZ, FILTER_HIGH_HZ], btype="bandpass", fs=FS_HZ, output="sos")
    hann = windows.hann(1024, sym=False)
    (HERE / "tables.h").write_text(
        c("SOS", sos[:, [0, 1, 2, 4, 5]]) + c("SOS_ZI", sosfilt_zi(sos)) + c("HANN", hann)
        + c("WELCH_SCALE", 1 / (FS_HZ * (hann ** 2).sum())) + c("FIR", firwin(101, 1 / 5, window=("kaiser", 5.0)))
        + twiddles(3750) + twiddles(1024))
    load = lambda m: sio.load(HERE.parent / "models" / f"ppg20_{m}.skops",
                              trusted=sio.get_untrusted_types(file=HERE.parent / "models" / f"ppg20_{m}.skops"))
    n = len(FEATURES)

    m = load("logistic_regression")
    med, sc, e = m["imputer"].statistics_, m["scaler"], m["estimator"]
    (HERE / "model_lr.h").write_text(c("MEDIAN", med) + c("MEAN", sc.mean_) + c("SCALE", sc.scale_)
                                     + c("LR_COEF", e.coef_[0]) + c("LR_BIAS", e.intercept_[0]))
    m = load("svm")
    med, sc, e = m["imputer"].statistics_, m["scaler"], m["estimator"]
    # libsvm: P(first class) = 1 / (1 + exp(A * d + B)) with d = -decision_function
    (HERE / "model_svm.h").write_text(
        c("MEDIAN", med) + c("MEAN", sc.mean_) + c("SCALE", sc.scale_) + f"#define SVM_VECTORS {len(e.support_)}\n"
        + c("SVM_X", e.support_vectors_) + c("SVM_ALPHA", e.dual_coef_[0]) + c("SVM_BIAS", e.intercept_[0])
        + c("SVM_GAMMA", e._gamma) + c("SVM_A", -e.probA_[0]) + c("SVM_B", e.probB_[0]))
    m = load("random_forest")
    trees = [(t.tree_.children_left, t.tree_.children_right, t.tree_.feature, t.tree_.threshold,
              t.tree_.value[:, 0, 1] / t.tree_.value[:, 0].sum(1)) for t in m["estimator"].estimators_]
    (HERE / "model_rf.h").write_text(forest(trees, m["imputer"].statistics_))
    m = load("gradient_boosting")
    trees = []
    for (p,) in m["estimator"]._predictors:
        a = p.nodes
        leaf = a["is_leaf"].astype(bool)
        trees.append((np.where(leaf, -1, a["left"].astype(int)), a["right"].astype(int), a["feature_idx"].astype(int),
                      a["num_threshold"], a["value"]))
    (HERE / "model_gb.h").write_text(forest(trees, m["imputer"].statistics_)
                                     + c("GB_BASE", np.ravel(m["estimator"]._baseline_prediction)[0]))
    s = torch.load(HERE.parent / "models" / "cnn.pt", weights_only=True)[0]
    text, names, biases = "", [], []
    for b in range(5):                                     # batch normalization folded into the convolution
        w, g = s[f"features.{4 * b}.weight"].double(), s[f"features.{4 * b + 1}.weight"].double()
        d = torch.sqrt(s[f"features.{4 * b + 1}.running_var"].double() + 1e-5)
        k = (w * (g / d)[:, None, None]).numpy()
        z = (s[f"features.{4 * b + 1}.bias"].double() - s[f"features.{4 * b + 1}.running_mean"].double() * g / d).numpy()
        text += c(f"W{b}", k.ravel()) + c(f"B{b}", z)
        names.append(f"W{b}"), biases.append(f"B{b}")
    text += (f"static const float *const CNN_W[5] = {{{','.join(names)}}};\nstatic const float *const CNN_B[5] = {{{','.join(biases)}}};\n"
             + c("CNN_HEAD", s["head.1.weight"].numpy()[0]) + c("CNN_BIAS", s["head.1.bias"].numpy()[0]))
    (HERE / "model_cnn.h").write_text(text)
    print("headers written;", n, "features")


if __name__ == "__main__":
    main()
