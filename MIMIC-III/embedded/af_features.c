#include "af.h"
#include "tables.h"      /* filter, Hann window, twiddle factors (written by export_models.py) */
#include <math.h>
#include <string.h>

#define FS 125.0f
#define PI_F 3.14159265358979f
#define EDGE 27          /* SciPy sosfiltfilt: 3 * (2 * sections + 1) */

af_work af_w;

/* ---- band-pass filter, forward and backward, then linear detrending ---- */
static void sos_pass(float *y, int n, int step)
{
    const float x0 = step > 0 ? y[0] : y[n - 1];
    for (int s = 0; s < 4; s++) {
        const float *c = SOS[s];
        float b0 = c[0], b1 = c[1], b2 = c[2], a1 = c[3], a2 = c[4];
        float *p = step > 0 ? y : y + n - 1;
        float z1 = SOS_ZI[s][0] * x0, z2 = SOS_ZI[s][1] * x0;
        for (int i = 0; i < n; i++, p += step) {
            float x = *p, v = b0 * x + z1;
            z1 = b1 * x - a1 * v + z2;
            z2 = b2 * x - a2 * v;
            *p = v;
        }
    }
}

void af_filter(float *x)
{
    float *e = af_w.filter;
    const int n = AF_N, m = AF_N + 2 * EDGE;
    for (int i = 0; i < EDGE; i++) {                       /* odd extension */
        e[i] = 2 * x[0] - x[EDGE - i];
        e[EDGE + n + i] = 2 * x[n - 1] - x[n - 2 - i];
    }
    memcpy(e + EDGE, x, n * sizeof(float));
    sos_pass(e, m, 1);
    sos_pass(e, m, -1);
    memcpy(x, e + EDGE, n * sizeof(float));

    double sy = 0, sty = 0;                                /* least-squares line */
    const float mid = (n - 1) / 2.0f;
    for (int i = 0; i < n; i++) { sy += x[i]; sty += (i - mid) * x[i]; }
    const float slope = (float)(sty * 12.0 / ((double)n * ((double)n * n - 1))), mean = (float)(sy / n);
    for (int i = 0; i < n; i++) x[i] -= mean + slope * (i - mid);
}

static void mean_sd(const float *x, int n, float *mean, float *sd)
{
    double s = 0, q = 0;
    for (int i = 0; i < n; i++) s += x[i];
    const float m = (float)(s / n);
    for (int i = 0; i < n; i++) { float d = x[i] - m; q += d * d; }
    *mean = m;
    *sd = sqrtf((float)(q / n));
}

void af_time_features(const float *x, float *f)
{
    double q = 0;
    mean_sd(x, AF_N, &f[0], &f[1]);
    for (int i = 0; i < AF_N; i++) q += x[i] * x[i];
    f[2] = sqrtf((float)(q / AF_N));
}

/* ---- systolic peaks: local maxima, at least 0.30 s apart, prominence >= 0.15 SD ---- */
void af_peak_features(const float *x, float *f)
{
    uint16_t *pk = af_w.peaks.peak, *ord = af_w.peaks.order;
    uint8_t *keep = af_w.peaks.keep;
    const int far = 38;                                    /* round(0.30 * 125) */
    int n = 0;
    for (int i = 1; i < AF_N - 1; i++) {
        if (!(x[i - 1] < x[i])) continue;
        int a = i + 1;
        while (a < AF_N - 1 && x[a] == x[i]) a++;
        if (x[a] < x[i]) { pk[n++] = (uint16_t)((i + a - 1) / 2); i = a; }
    }
    for (int i = 0; i < n; i++) {                          /* order by height */
        int j = i;
        while (j > 0 && x[pk[ord[j - 1]]] > x[pk[i]]) { ord[j] = ord[j - 1]; j--; }
        ord[j] = (uint16_t)i;
        keep[i] = 1;
    }
    for (int i = n - 1; i >= 0; i--) {                     /* the higher peak wins */
        int j = ord[i];
        if (!keep[j]) continue;
        for (int k = j - 1; k >= 0 && pk[j] - pk[k] < far; k--) keep[k] = 0;
        for (int k = j + 1; k < n && pk[k] - pk[j] < far; k++) keep[k] = 0;
    }
    float limit = 0.15f * f[1];
    if (limit < 1e-12f) limit = 1e-12f;
    int count = 0, last = 0;
    float s = 0, q = 0;
    for (int j = 0; j < n; j++) {
        if (!keep[j]) continue;
        const float top = x[pk[j]];
        float lo = top, hi = top;
        for (int i = pk[j]; i >= 0 && x[i] <= top; i--) if (x[i] < lo) lo = x[i];
        for (int i = pk[j]; i < AF_N && x[i] <= top; i++) if (x[i] < hi) hi = x[i];
        if (top - (lo > hi ? lo : hi) < limit) continue;
        if (count) { float d = pk[j] - last; s += d; q += d * d; }
        last = pk[j];
        count++;
    }
    f[3] = count;
    if (count > 1) {
        const float k = count - 1, m = s / k, v = q / k - m * m;
        f[4] = m / FS;
        f[5] = sqrtf(v > 0 ? v : 0) / FS;
    } else {
        f[4] = f[5] = NAN;
    }
}

/* ---- sample entropy, m = 2, r = 0.20 SD: one comparison per pair of samples ---- */
void af_sample_entropy(const float *x, float *f)
{
    const float r = 0.20f * f[1];
    uint32_t two = 0, three = 0;
    for (int k = 1; k < AF_N - 1; k++) {
        const float *a = x, *b = x + k, *end = x + AF_N;
        uint32_t run = 0;
        while (b < end) {
            run <<= 1;
            if (fabsf(*a++ - *b++) <= r) {
                run |= 1;
                two += (run >> 1) & 1;
                three += (run & 7) == 7;
            }
        }
    }
    f[6] = two && three ? -logf((float)three / (float)two) : NAN;
}

/* ---- Yule-Walker equations of order 4 (double: the matrix is badly conditioned) ---- */
void af_ar_features(const float *x, float *f)
{
    double c[5], a[4][5];
    for (int k = 0; k < 5; k++) {
        c[k] = 0;
        for (int i = 0; i < AF_N - k; i++) c[k] += (double)(x[i] - f[0]) * (double)(x[i + k] - f[0]);
        c[k] /= AF_N;
    }
    const double ridge = (c[0] > 1 ? c[0] : 1) * 1e-10;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) a[i][j] = c[i > j ? i - j : j - i] + (i == j ? ridge : 0);
        a[i][4] = c[i + 1];
    }
    for (int i = 0; i < 4; i++)
        for (int j = i + 1; j < 4; j++) {
            const double m = a[j][i] / a[i][i];
            for (int k = i; k < 5; k++) a[j][k] -= m * a[i][k];
        }
    for (int i = 3; i >= 0; i--) {
        double s = a[i][4];
        for (int j = i + 1; j < 4; j++) s -= a[i][j] * c[j];
        c[i] = s / a[i][i];
    }
    for (int i = 0; i < 4; i++) f[7 + i] = (float)c[i];
}

/* ---- mixed-radix Stockham FFT, factors 2, 3, 4 and 5 ---- */
static inline cpx add(cpx a, cpx b) { return (cpx){a.re + b.re, a.im + b.im}; }
static inline cpx sub(cpx a, cpx b) { return (cpx){a.re - b.re, a.im - b.im}; }
static inline cpx mul(cpx a, cpx b) { return (cpx){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
static inline cpx mix(cpx a, float s, cpx b) { return (cpx){a.re + s * b.re, a.im + s * b.im}; }
static inline cpx rot(cpx a, float s) { return (cpx){s * a.im, -s * a.re}; }     /* -j * s * a */

static cpx *fft(cpx *x, cpx *y, int size, const cpx *tw, const uint8_t *factors)
{
    int n = size, s = 1;
    for (; n > 1; factors++) {
        const int p = *factors, m = n / p;
        for (int q = 0; q < m; q++) {
            cpx w[5];
            for (int t = 1; t < p; t++) w[t] = tw[q * t * s];
            for (int k = 0; k < s; k++) {
                const cpx *in = x + k + s * q;
                cpx *out = y + k + s * p * q, b[5];
                const int h = s * m;
                if (p == 4) {
                    cpx u = add(in[0], in[2 * h]), v = sub(in[0], in[2 * h]);
                    cpx c = add(in[h], in[3 * h]), d = rot(sub(in[h], in[3 * h]), 1);
                    b[0] = add(u, c); b[1] = add(v, d); b[2] = sub(u, c); b[3] = sub(v, d);
                } else if (p == 5) {
                    const float c1 = 0.30901699437f, c2 = -0.80901699437f, s1 = 0.95105651630f, s2 = 0.58778525229f;
                    cpx a1 = add(in[h], in[4 * h]), a2 = add(in[2 * h], in[3 * h]);
                    cpx d1 = sub(in[h], in[4 * h]), d2 = sub(in[2 * h], in[3 * h]);
                    cpx u = mix(mix(in[0], c1, a1), c2, a2), v = mix(mix(in[0], c2, a1), c1, a2);
                    cpx e = rot(mix((cpx){s1 * d1.re, s1 * d1.im}, s2, d2), 1);
                    cpx g = rot(mix((cpx){s2 * d1.re, s2 * d1.im}, -s1, d2), 1);
                    b[0] = add(in[0], add(a1, a2));
                    b[1] = add(u, e); b[4] = sub(u, e); b[2] = add(v, g); b[3] = sub(v, g);
                } else if (p == 3) {
                    cpx a1 = add(in[h], in[2 * h]), d = rot(sub(in[h], in[2 * h]), 0.86602540378f);
                    cpx u = mix(in[0], -0.5f, a1);
                    b[0] = add(in[0], a1); b[1] = add(u, d); b[2] = sub(u, d);
                } else {
                    b[0] = add(in[0], in[h]); b[1] = sub(in[0], in[h]);
                }
                out[0] = b[0];
                for (int t = 1; t < p; t++) out[s * t] = q ? mul(b[t], w[t]) : b[t];
            }
        }
        cpx *swap = x; x = y; y = swap;
        n = m; s *= p;
    }
    return x;
}

/* ---- analytic signal: envelope, phase, instantaneous frequency ---- */
void af_hilbert_features(const float *x, float *f)
{
    static const uint8_t factors[] = {5, 5, 5, 5, 3, 2};
    cpx *a = af_w.fft.a, *b = af_w.fft.b;
    for (int i = 0; i < AF_N; i++) a[i] = (cpx){x[i], 0};
    a = fft(a, b, AF_N, TWIDDLE_3750, factors);
    b = a == af_w.fft.a ? af_w.fft.b : af_w.fft.a;
    for (int i = 0; i < AF_N; i++) {                       /* conjugate: inverse by a forward FFT */
        const float g = i == 0 || i == AF_N / 2 ? 1.0f / AF_N : i < AF_N / 2 ? 2.0f / AF_N : 0;
        a[i] = (cpx){g * a[i].re, -g * a[i].im};
    }
    a = fft(a, b, AF_N, TWIDDLE_3750, factors);
    double se = 0, qe = 0, ss = 0, sc = 0, sw = 0, qw = 0;
    float re0 = 0, im0 = 0;
    for (int i = 0; i < AF_N; i++) {
        const float re = a[i].re, im = -a[i].im, e = sqrtf(re * re + im * im);
        se += e; qe += e * e;
        if (e > 0) { ss += im / e; sc += re / e; } else sc += 1;
        if (i) {
            const float w = atan2f(im * re0 - re * im0, re * re0 + im * im0) * (FS / (2 * PI_F));
            sw += w; qw += w * w;
        }
        re0 = re; im0 = im;
    }
    const double me = se / AF_N, mw = sw / (AF_N - 1);
    f[11] = (float)me;
    f[12] = sqrtf((float)(qe / AF_N - me * me));
    f[13] = (float)(ss / AF_N);
    f[14] = (float)(sc / AF_N);
    f[15] = (float)mw;
    f[16] = sqrtf((float)(qw / (AF_N - 1) - mw * mw));
}

/* ---- Welch spectrum: 1,024 samples, Hann, half overlap, two segments per FFT ---- */
void af_welch_features(const float *x, float *f)
{
    static const uint8_t factors[] = {4, 4, 4, 4, 4};
    float *psd = af_w.welch.psd;
    memset(psd, 0, 513 * sizeof(float));
    for (int seg = 0; seg < 6; seg += 2) {
        const float *p = x + 512 * seg, *q = p + 512;
        cpx *a = af_w.welch.a;
        double sp = 0, sq = 0;
        for (int i = 0; i < 1024; i++) { sp += p[i]; sq += q[i]; }
        const float mp = (float)(sp / 1024), mq = (float)(sq / 1024);
        for (int i = 0; i < 1024; i++) a[i] = (cpx){(p[i] - mp) * HANN[i], (q[i] - mq) * HANN[i]};
        a = fft(a, af_w.welch.b, 1024, TWIDDLE_1024, factors);
        for (int k = 0; k <= 512; k++) {
            const cpx u = a[k], v = a[(1024 - k) & 1023];
            const float w = 0.5f * (u.re * u.re + u.im * u.im + v.re * v.re + v.im * v.im);
            psd[k] += (k == 0 || k == 512 ? 1.0f : 2.0f) * w * (WELCH_SCALE / 6);
        }
    }
    float sum = 0, h = 0;
    int top = 0;
    for (int k = 0; k <= 512; k++) { sum += psd[k]; if (psd[k] > psd[top]) top = k; }
    for (int k = 0; k <= 512; k++) { const float p = psd[k] / sum; h -= p * log2f(p + 1e-12f); }
    f[17] = top * (FS / 1024);
    f[18] = (sum - 0.5f * (psd[0] + psd[512])) * (FS / 1024);
    f[19] = h;
}

/* ---- input of the network: 125 to 25 Hz, zero mean, unit SD ---- */
void af_cnn_input(const float *x, float *out)
{
    const float slope = (x[AF_N - 1] - x[0]) / (AF_N - 1);
    for (int m = 0; m < AF_CNN_IN; m++) {
        const int c = 5 * m;
        float s = 0;
        for (int k = -50; k <= 50; k++) {
            const int i = c - k;
            s += FIR[k + 50] * (i < 0 ? x[0] + i * slope : i >= AF_N ? x[AF_N - 1] + (i - AF_N + 1) * slope : x[i]);
        }
        out[m] = s;
    }
    float mean, sd;
    mean_sd(out, AF_CNN_IN, &mean, &sd);
    for (int m = 0; m < AF_CNN_IN; m++) out[m] = (out[m] - mean) / sd;
}
