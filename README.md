# Patient-grouped evaluation of AF detection from PPG on the MIMIC PERform AF dataset

Code and result tables for the paper "Data Splitting and Signal Quality in PPG-Based
Detection of Atrial Fibrillation: A Patient-Grouped Evaluation of the MIMIC PERform AF
Dataset". Thirty-five critically ill
adults (19 AF, 16 non-AF), 20 minutes of simultaneous PPG and ECG each, cut into
1,400 non-overlapping 30-s epochs. Patients are never shared between training and
test data, except in one experiment that measures what happens if they are, and all
confidence intervals resample patients.

## Paper

[Preprint (PDF)](paper/Patient-Grouped_AF_PPG_ECG_MIMIC_PERform_preprint.pdf) and
[supplement (PDF)](paper/supplement.pdf) by
Hoang Anh Nguyen and Xuan Bach Dinh, version of 29 December 2026. **Not peer
reviewed.** Copyright stays with the authors.

## Data

Download version 2.0 of the MIMIC PERform AF dataset (CSV format, AF and non-AF
archives) from <https://doi.org/10.5281/zenodo.15906524> and unpack it as

```
MIMIC-III/archive/af/       mimic_perform_af_001_data.csv, ..._fix.txt, ... LICENSE
MIMIC-III/archive/non-af/   mimic_perform_non_af_001_data.csv, ...
```

The data are licensed under ODbL 1.0; keep the LICENSE files with them. The tables
in `MIMIC-III/analysis_results/` are derived from that dataset, so ODbL 1.0 and
attribution to the dataset authors apply to them too.

## Run

```bash
cd MIMIC-III
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                                        # everything, about 80 min on 2 cores
```

Single stages, for example `python main.py --stages patient_statistics,paper_figures`:

| Stage | Output in `analysis_results/` | Used in the paper |
|---|---|---|
| `cohort`, `preprocess`, `features` | `epoch_features.csv` | PPG-20 baseline features |
| `refined_features` | `refined_features.csv`, `signal_audit_by_patient.csv` | PPG-9, ECG-4, pulse quality, beat detection |
| `ecg_check` | `ecg_rhythm_check.csv`, `segment_count_check.csv` | P-wave repeatability (Section IV), segment counts (Section V) |
| `patient_statistics` | `patient_level_statistics.csv` | Table S1, Fig. S1 |
| `machine_learning` | `cv_*.csv`, `feature_importance.csv` | fold metrics, RF importance |
| `evaluation` | `eval_*.csv` | Tables III, S2, S4; Figs. 4, S2 |
| `nested` | `eval_nested.csv` | Table S2 |
| `extra_models` | `extra_*.csv` | gradient boosting and CNN in Tables III, IV, S2-S4; needs PyTorch |
| `split_gain` | `eval_split_gain.csv`, `eval_split_partitions.csv` | gain from random splitting: Tables IV, S3; Fig. 3 |
| `paper_figures` | `paper_figures/*.png` | Figs. 2-5, S1, S2, plus RF importance (not in the paper) |
| `export_models` | `../models/` | models trained on all patients; needs PyTorch |
| `statistics`, `visualization`, `benchmark` | older epoch-level tests, plots, timing | background only |

`requirements.txt` pins the versions behind the published numbers. Between
scikit-learn releases LR reproduces exactly, SVM to within 0.0001 in AUC, and
random forest fold metrics move by up to 0.008. `SVC(probability=True)` is removed in scikit-learn
1.11, so keep the pin.

## Apply a stored model

```bash
python predict.py recording.csv --model ppg9_svm      # CSV with a PPG column, 125 Hz
```

This prints the AF probability and the pulse quality of every 30-s epoch and calls
it AF, non-AF or uninterpretable. See `MIMIC-III/models/README.md` before using it.

Fig. 1 of the paper is a draw.io drawing: `paper/fig1_methods.drawio`.

## Notes

* `eval_epoch_split_leakage.csv` and the shuffled part of `eval_split_*.csv` deliberately mix patients between training and test
  data to measure the resulting optimism. Never quote it as performance.
* PPG-9, the ECG comparison and the quality gate were added after the baseline
  errors had been seen. Treat them as exploratory.
* Gradient boosting and the CNN were added after the results of LR, RF and SVM were
  known. Their settings were fixed before the first test and not changed afterwards.
* The PPG models never see the ECG. It serves as the RR-interval reference, for
  the combined PPG + ECG models, and to check the rhythm of misclassified patients.
* `ecg_check` is a signal measurement, not a clinical reading of the ECG.
