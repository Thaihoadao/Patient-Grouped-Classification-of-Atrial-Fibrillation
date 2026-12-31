/* One classifier per build: -DMODEL_LR, _RF, _GB, _SVM or _CNN. The parameters are in model_*.h. */
#include "af.h"
#include <math.h>

#if defined MODEL_LR
#include "model_lr.h"
float af_model(const float *f)
{
    float z = LR_BIAS;
    for (int i = 0; i < AF_FEATURES; i++) {
        const float v = isnan(f[i]) ? MEDIAN[i] : f[i];
        z += LR_COEF[i] * ((v - MEAN[i]) / SCALE[i]);
    }
    return 1 / (1 + expf(-z));
}

#elif defined MODEL_SVM
#include "model_svm.h"
float af_model(const float *f)
{
    float z[AF_FEATURES], s = SVM_BIAS;
    for (int i = 0; i < AF_FEATURES; i++) z[i] = ((isnan(f[i]) ? MEDIAN[i] : f[i]) - MEAN[i]) / SCALE[i];
    for (int k = 0; k < SVM_VECTORS; k++) {
        float d = 0;
        for (int i = 0; i < AF_FEATURES; i++) { const float e = z[i] - SVM_X[k][i]; d += e * e; }
        s += SVM_ALPHA[k] * expf(-SVM_GAMMA * d);
    }
    return 1 / (1 + expf(-(SVM_A * s + SVM_B)));
}

#elif defined MODEL_RF || defined MODEL_GB
typedef struct { float value; uint16_t right; int16_t feature; } node;    /* left child = next node */
#ifdef MODEL_RF
#include "model_rf.h"
#else
#include "model_gb.h"
#endif
float af_model(const float *f)
{
    float x[AF_FEATURES], s = 0;
    for (int i = 0; i < AF_FEATURES; i++) x[i] = isnan(f[i]) ? MEDIAN[i] : f[i];
    for (int t = 0; t < TREES; t++) {
        const node *n = NODES + ROOT[t];
        while (n->feature >= 0) n += x[n->feature] <= n->value ? 1 : n->right;
        s += n->value;
    }
#ifdef MODEL_RF
    return s / TREES;
#else
    return 1 / (1 + expf(-(s + GB_BASE)));
#endif
}

#elif defined MODEL_CNN
#include "model_cnn.h"
/* Convolution of length 7, rectifier and pooling by 2 in one pass. Channels have 3 zeros at both ends. */
static void block(const float *in, int ci, int len, float *out, int co, const float *w, const float *bias)
{
    const int step = len + 6, half = len / 2, wide = half + 6;
    for (int c = 0; c < co; c++, w += 7 * ci) {
        float *o = out + c * wide;
        for (int k = 0; k < 3; k++) o[k] = o[half + 3 + k] = 0;
        for (int t = 0; t < half; t++) {
            float a = bias[c], b = a;
            const float *x = in + 2 * t, *v = w;
            for (int i = 0; i < ci; i++, x += step, v += 7) {
                const float x1 = x[1], x2 = x[2], x3 = x[3], x4 = x[4], x5 = x[5], x6 = x[6];
                a += v[0] * x[0] + v[1] * x1 + v[2] * x2 + v[3] * x3 + v[4] * x4 + v[5] * x5 + v[6] * x6;
                b += v[0] * x1 + v[1] * x2 + v[2] * x3 + v[3] * x4 + v[4] * x5 + v[5] * x6 + v[6] * x[7];
            }
            if (b > a) a = b;
            o[t + 3] = a > 0 ? a : 0;
        }
    }
}

float af_model(const float *f)
{
    static const int channels[] = {1, 16, 32, 64, 64, 64};
    float *in = af_w.cnn.in, *u = af_w.cnn.u, *v = af_w.cnn.v;
    for (int k = 0; k < 3; k++) in[k] = in[AF_CNN_IN + 3 + k] = 0;
    for (int i = 0; i < AF_CNN_IN; i++) in[i + 3] = f[i];
    const float *x = in;
    float *y = u;
    int len = AF_CNN_IN;
    for (int b = 0; b < 5; b++) {
        block(x, channels[b], len, y, channels[b + 1], CNN_W[b], CNN_B[b]);
        x = y;
        y = y == u ? v : u;
        len /= 2;
    }
    float z = CNN_BIAS;
    for (int c = 0; c < 64; c++) {
        float s = 0;
        for (int t = 0; t < len; t++) s += x[c * (len + 6) + 3 + t];
        z += CNN_HEAD[c] * (s / len);
    }
    return 1 / (1 + expf(-z));
}
#endif
