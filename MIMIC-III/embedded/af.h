/* AF detection on one 30-s PPG epoch, single precision, no heap.
 * Same steps as the Python pipeline (PPG-20 features, or the CNN input). */
#ifndef AF_H
#define AF_H
#include <stdint.h>

#define AF_N 3750        /* 30 s at 125 Hz */
#define AF_FEATURES 20
#define AF_CNN_IN 750    /* 30 s at 25 Hz */

typedef struct { float re, im; } cpx;

/* Shared work space. The stages use it one after another. */
typedef union {
    struct { cpx a[AF_N], b[AF_N]; } fft;
    struct { uint16_t peak[AF_N / 2]; uint16_t order[AF_N / 2]; uint8_t keep[AF_N / 2]; } peaks;
    struct { float psd[513]; cpx a[1024], b[1024]; } welch;
    struct { float in[AF_CNN_IN + 6], u[6400], v[6400]; } cnn;
    float filter[AF_N + 54];
} af_work;

extern af_work af_w;

void af_filter(float *x);                          /* band-pass, forward and backward, detrended */
void af_time_features(const float *x, float *f);   /* f[0..2] mean, SD, RMS */
void af_peak_features(const float *x, float *f);   /* f[3..5] */
void af_sample_entropy(const float *x, float *f);  /* f[6] */
void af_ar_features(const float *x, float *f);     /* f[7..10] */
void af_hilbert_features(const float *x, float *f);/* f[11..16] */
void af_welch_features(const float *x, float *f);  /* f[17..19] */
void af_cnn_input(const float *x, float *out);     /* resampled to 25 Hz, standardized */

float af_model(const float *in);                   /* probability of AF; one model per build */
#endif
