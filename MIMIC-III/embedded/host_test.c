/* Runs the same code on a PC: epochs (float32, 3,750 samples each) from a file, features and probability to another. */
#include "af.h"
#include <stdio.h>
int main(int argc, char **argv)
{
    static float x[AF_N], f[AF_CNN_IN];
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
    while (fread(x, sizeof(float), AF_N, in) == AF_N) {
        af_filter(x);
#ifdef MODEL_CNN
        af_cnn_input(x, f);
#else
        af_time_features(x, f); af_peak_features(x, f); af_sample_entropy(x, f); af_ar_features(x, f);
        af_hilbert_features(x, f); af_welch_features(x, f);
#endif
        float p = af_model(f);
        fwrite(f, sizeof(float), AF_FEATURES, out);
        fwrite(&p, sizeof(float), 1, out);
    }
    return argc < 3;
}
