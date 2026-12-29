# Stored models

Written by `python main.py --stages export_models`. Every model was trained on
**all 35 patients** of the MIMIC PERform AF dataset.

| File | Input | Model |
|---|---|---|
| `ppg20_*.skops` | 20 baseline PPG features | LR, RF, SVM, gradient boosting |
| `ppg9_*.skops` | 9 amplitude-independent PPG features | LR, RF, SVM, gradient boosting |
| `cnn.pt` | filtered PPG, 750 samples per epoch | three CNNs, their probabilities are averaged |
| `features.json` | | order of the input features |

Do not score these files on MIMIC PERform AF again. They have seen all of its
patients, so the result would be far too good. The performance to quote is the
cross-validated one in the paper. The CNN hardly works on new patients
(AUC 0.73) and is stored only so that the result can be checked.

Research code, not a medical device. The models have not been tested on any
other dataset.
