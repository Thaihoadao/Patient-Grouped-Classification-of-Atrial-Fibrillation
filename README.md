# Patient-grouped evaluation of AF detection from PPG on three public datasets

Code and result tables for the paper "Data Splitting, Signal Quality, and Premature Beats
in PPG-Based Detection of Atrial Fibrillation: A Patient-Grouped Evaluation on Three Public
Datasets". The first dataset is MIMIC PERform AF: 35 critically ill adults
(19 AF, 16 non-AF), 20 minutes of simultaneous PPG and ECG each, cut into 1,400
non-overlapping 30-s epochs. The second is the public part of the Fuwai dataset: 91
patients, 46,827 PPG segments of 10 s with six rhythm labels. The third is the VitalDB
arrhythmia database, of which only the beat times and rhythm labels of 473 patients are used.
Patients are never shared between training and test data, except in one experiment that measures what happens if they are, and all
confidence intervals resample patients.

## Paper

[Preprint (PDF)](paper/Patient-Grouped_AF_PPG_ECG_MIMIC_PERform_preprint.pdf) and
[supplement (PDF)](paper/supplement.pdf) by
Hoang Anh Nguyen, Xuan Bach Dinh, and Anh Vu Tran, version of 1 January 2027. **Not peer
reviewed.** Copyright stays with the authors.

[Conference version (PDF)](paper/EMBC2027_conference_paper.pdf), "Separating Atrial Fibrillation From Premature Beats in PPG With
Interval Features Learned From ECG Annotations": four pages and one page of references, written to the rules of
IEEE EMBC 2027. It is a draft and has not been submitted.

**Edit in Overleaf** (log in to Overleaf first; every click makes a new, private copy, and changes there do not come back to this repository by themselves):

* [Open the conference version in Overleaf](https://www.overleaf.com/docs?snip_uri=https%3A%2F%2Fraw.githubusercontent.com%2FThaihoadao%2FPatient-Grouped-Classification-of-Atrial-Fibrillation%2Fmain%2FPPG_AF_EMBC2027_Overleaf.zip&engine=pdflatex&main_document=main.tex)
* [Open the long version and the supplement in Overleaf](https://www.overleaf.com/docs?snip_uri=https%3A%2F%2Fraw.githubusercontent.com%2FThaihoadao%2FPatient-Grouped-Classification-of-Atrial-Fibrillation%2Fmain%2FPPG_AF_IEEE_Overleaf.zip&engine=pdflatex&main_document=main.tex)

## What is where

| Folder or file | Content |
|---|---|
| [`paper/`](paper/) | Preprint, supplement, and conference version as PDF |
| [`paper_ieee/`](paper_ieee/) | LaTeX source (IEEEtran), references, figures as vector PDF, Fig. 1 as draw.io file |
| [`PPG_AF_IEEE_Overleaf.zip`](PPG_AF_IEEE_Overleaf.zip) | The same source, ready to upload to Overleaf |
| [`paper_embc/`](paper_embc/) | LaTeX source of the conference version |
| [`PPG_AF_EMBC2027_Overleaf.zip`](PPG_AF_EMBC2027_Overleaf.zip) | The same source, ready to upload to Overleaf |
| [`figures/`](figures/) | All figures of the paper and the supplement as PNG |
| [`MIMIC-III/pipeline/`](MIMIC-III/pipeline/) | Source code; all settings are in `config.py` |
| [`MIMIC-III/main.py`](MIMIC-III/main.py), [`predict.py`](MIMIC-III/predict.py) | Run the analyses; apply a stored model |
| [`MIMIC-III/tai_ppg_vitaldb.py`](MIMIC-III/tai_ppg_vitaldb.py) | Downloads the PPG of the annotated VitalDB cases (messages in Vietnamese); its output is not used in the paper yet |
| [`MIMIC-III/analysis_results/`](MIMIC-III/analysis_results/) | Result tables (CSV) |
| [`MIMIC-III/models/`](MIMIC-III/models/) | Trained models |
| [`MIMIC-III/embedded/`](MIMIC-III/embedded/) | C version for a Cortex-M4 |
| [`TRIPOD_AI_CHECKLIST.md`](TRIPOD_AI_CHECKLIST.md) | Reporting checklist for prediction models |
| [`BAO_CAO_TOAN_DIEN_DU_AN_PPG`](BAO_CAO_TOAN_DIEN_DU_AN_PPG.md) ([PDF](BAO_CAO_TOAN_DIEN_DU_AN_PPG.pdf), [HTML](BAO_CAO_TOAN_DIEN_DU_AN_PPG.html)) | Project report in Vietnamese |
| [`MO_TA_CHI_TIET_HE_THONG_VA_SO_SANH.md`](MO_TA_CHI_TIET_HE_THONG_VA_SO_SANH.md) | System description and comparison with published studies, in Vietnamese |
| [`KET_QUA_PHAN_LOAI.md`](KET_QUA_PHAN_LOAI.md) | All classification results, in Vietnamese |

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

For the external validation, clone the public validation and test sets of Liu et al.
(J. Am. Heart Assoc. 2022, <https://doi.org/10.1161/JAHA.121.023555>):

```bash
git clone --depth 1 https://github.com/zdzdliu/PPGArrhythmiaDetection MIMIC-III/external/PPGArrhythmiaDetection
```

91 patients, 46,827 PPG segments of 10 s with six rhythm labels. That repository states no
license, so its signals and features per segment are not included here, only summary tables
and three example segments in Fig. 5. Without it, the stages that need it are skipped.

For the interval sequences, download version 1.0.0 of the VitalDB arrhythmia database (CC BY 4.0,
<https://doi.org/10.13026/axd6-wm13>) and unpack it as `MIMIC-III/external/VitalDB_arrhythmia/`
(`metadata.csv` and `Annotation_Files/`). The waveforms are not needed for the results in the paper.

To add the PPG of these patients later, run `pip install vitaldb` and
`python tai_ppg_vitaldb.py vitaldb-arrhythmia-1.0.0.zip` in `MIMIC-III/`. The script needs access to
`api.vitaldb.net`. It has been tested with a simulated server only, so try it with `--so-ca 3` first.

## Run

```bash
cd MIMIC-III
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                                        # everything, about 6 h on 2 cores, most of it for the second dataset
```

Single stages, for example `python main.py --stages patient_statistics,paper_figures`:

| Stage | Output in `analysis_results/` | Used in the paper |
|---|---|---|
| `cohort`, `preprocess`, `features` | `epoch_features.csv` | PPG-20 baseline features |
| `refined_features` | `refined_features.csv`, `signal_audit_by_patient.csv` | PPG-9, ECG-4, pulse quality, beat detection |
| `ecg_check` | `ecg_rhythm_check.csv`, `segment_count_check.csv` | P-wave repeatability (Section IV), segment counts (Section V) |
| `patient_statistics` | `patient_level_statistics.csv` | Table S2, Fig. S2 |
| `machine_learning` | `cv_*.csv`, `feature_importance.csv` | fold metrics, RF importance |
| `evaluation` | `eval_*.csv` | Tables II, S3, S5; Figs. 2, 3, S3 |
| `nested` | `eval_nested.csv` | Table S3 |
| `extra_models` | `extra_*.csv` | gradient boosting and CNN in Tables II, III, S3-S5; needs PyTorch |
| `split_gain` | `eval_split_gain.csv`, `eval_split_partitions.csv` | gain from random splitting: Tables III, S4; Fig. S4 |
| `external_validation` | `external_*.csv` | second hospital and joint training: Tables III, IV, S6-S9; Figs. 5, S4; needs PyTorch |
| `prv_check` | `prv_hrv_*.csv` | PP against RR intervals: Section IV-A, Table S12, Fig. S5 |
| `feature_groups` | `feature_groups.csv`, `feature_importance_by_feature.csv`, `ar_precision_check.csv` | Table S14, Figs. S6, S8 |
| `rhythm_study` | `vitaldb_*.csv`, `sequence_joint.csv` | interval sequences: Tables S16, S17, S19; Fig. 6 |
| `official_split` | `external_official_split.csv`, `official_split_metrics.csv` | test patients of Liu et al.: Table V; needs PyTorch |
| `full_metrics` | `full_metrics.csv`, `fold_composition.csv`, `paired_sequence_differences.csv` | Tables S10, S13, S15, S20; Fig. 2 |
| `published_detectors` | `published_detectors.csv`, `premature_beats.csv` | COSEn (Lake and Moorman 2011) and RMSSD + entropy + TPR (Dash et al. 2009) on the same data, false alarms from premature beats: Tables S21, S22 |
| `calibration` | `calibration*.csv`, `recalibration.csv` | calibration and its correction with local patients: Tables S23, S24; Fig. S9 |
| `embedded` | `embedded_*.csv` | C version on an emulated Cortex-M4: Tables VI, S18 |
| `paper_figures` | `../figures/*.png` | Figs. 2-6, S1-S9, and the two figures of the conference version; Fig. S7 shows the preprocessing and the Hilbert features on the PPG |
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

Fig. 1 of the paper is a draw.io drawing: `paper_ieee/figures/fig1_methods.drawio`.

## Microcontroller version

`MIMIC-III/embedded/` holds the whole chain in C (single precision, no heap): filter, 20
features, and one of the stored models per program. It needs `gcc-arm-none-eabi`,
`qemu-system-arm`, `make`, and the Python packages `unicorn`, `capstone`, `pyelftools`.

```bash
python main.py --stages embedded          # writes the C headers, builds, runs, compares with Python
```

The firmware runs in QEMU on an STM32F405 (1 MB flash, 128 KB SRAM). The run times are estimates
from the executed instructions. Nothing has been measured on a real board.

## Notes

* `eval_epoch_split_leakage.csv` and the shuffled part of `eval_split_*.csv` deliberately mix patients between training and test
  data to measure the resulting optimism. Never quote it as performance.
* PPG-9, the ECG comparison and the quality gate were added after the baseline
  errors had been seen. Treat them as exploratory.
* Gradient boosting and the CNN were added after the results of LR, RF and SVM were
  known. Their settings were fixed before the first test and not changed afterwards.
* The PPG models never see the ECG. It serves as the RR-interval reference, for
  the combined PPG + ECG models, and to check the rhythm of misclassified patients.
* The external validation was designed before any model was scored on the second dataset.
  The comparison with premature beats alone, the experiment with one label per patient and
  the joint training were added after the first results.
* The sequence features were defined after the errors on premature beats were known, but before they were computed on any dataset.
* The published detectors and the calibration were added last. Nothing was tuned on their results.
* `extra_cnn_simulation.csv` is a check on simulated pulses that is no longer in the paper.
* `ecg_check` is a signal measurement, not a clinical reading of the ECG.
