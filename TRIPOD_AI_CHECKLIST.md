# TRIPOD+AI checklist

Reporting checklist for prediction model studies (Collins *et al.*, BMJ 2024;385:e078378,
<https://doi.org/10.1136/bmj-2023-078378>), filled in for the long version of the paper
([`paper/`](paper/Patient-Grouped_AF_PPG_ECG_MIMIC_PERform_preprint.pdf), version of 1 January 2027).
The item texts are shortened. "S" marks the supplement. The study develops models and evaluates them, also in a
hospital that was not used for training.

| Item | What is asked | Where it is reported |
|---|---|---|
| 1 | Title: prediction model study, population, outcome | Title. The population (hospital patients) is named in the abstract, not in the title |
| 2 | Abstract | Abstract |
| 3a | Health-care context, existing models | I, II |
| 3b | Target population, intended use and users | I: monitoring for AF without symptoms. No clinical use is claimed |
| 3c | Known health inequalities | Not covered. The data have no age, sex, or skin tone for each patient (V-C) |
| 4 | Objectives | I, list of contributions |
| 5a | Sources of the data, for development and evaluation | III-A |
| 5b | Dates of data collection | Not stated in the paper. They are given in the cited dataset papers |
| 6a | Setting, number of centers | III-A |
| 6b | Eligibility of the participants | III-A: criteria of the dataset authors. No further patient was excluded |
| 6c | Treatments | III-A: catheter ablation (Fuwai), anesthesia (VitalDB). Drugs are not known |
| 7 | Data preparation and quality checks | III-B, III-D; Fig. S7 |
| 8a | Outcome and how it was determined | III-A: AF in an epoch of 30 s or 10 s, from the ECG |
| 8b | Who determined it | III-A: cardiologists (MIMIC, Fuwai), anesthesiologists (VitalDB) |
| 8c | Blinding of the outcome assessment | The labels were made by the dataset authors before and independently of this study |
| 9a | Choice of the predictors | III-C, V-C. Which features were added after the first results is stated |
| 9b | Definition of the predictors | III-C, Table I; code in `MIMIC-III/pipeline/` |
| 9c | Subjective predictors | None. All features are computed |
| 10 | Sample size | III-J: all available patients, no calculation beforehand. V-C: consequences |
| 11 | Missing data | III-E: median of the training folds. Epochs with too few pulses are kept |
| 12a | Use of the data for development and evaluation | III-F, III-G |
| 12b | Handling of the predictors | III-E |
| 12c | Type of model, settings, internal validation | III-E, III-F; Table S1 |
| 12d | Differences between hospitals | III-G, IV-H, IV-I |
| 12e | Performance measures | III-F, III-H, III-J |
| 12f | Model updating | III-H |
| 12g | How the predictions are calculated | III-E; stored models and `predict.py` |
| 13 | Class imbalance | III-E: class weights. The effect on the probabilities is in IV-K |
| 14 | Fairness | Not possible with these data (V-C) |
| 15 | Output of the model and cut-off | III-E, III-F: probability, cut-off 0.5 |
| 16 | Differences between training and evaluation data | III-A, IV-H |
| 17 | Ethics approval | Ethics Statement |
| 18a | Funding | **To be completed by the authors** |
| 18b | Conflicts of interest | **To be completed by the authors** |
| 18c | Protocol | No separate protocol was published. What was fixed before each analysis is stated in III and V-C |
| 18d | Registration | III-J: not registered |
| 18e | Availability of the data | Data and Code Availability |
| 18f | Availability of the code | Data and Code Availability |
| 19 | Patient and public involvement | None |
| 20a | Flow of the participants, number with the outcome | III-A; Table S10 (patients and epochs of each fold) |
| 20b | Characteristics of the participants | III-A. Age and sex are not in the public files |
| 20c | Comparison of development and evaluation data | III-A, IV-H |
| 21 | Participants and events in each analysis | III-A; Tables S10, S20 |
| 22 | The full model | `MIMIC-III/models/` and the C version in `MIMIC-III/embedded/` |
| 23a | Performance with confidence intervals | IV-C to IV-L; Tables II, IV, V; Tables S13, S15, S19, S21 to S23 |
| 23b | Differences between groups or centers | IV-H, IV-I; Tables S6 to S9 |
| 24 | Results of model updating | IV-K; Table S24, Fig. S9 |
| 25 | Interpretation | V-A, V-B |
| 26 | Limitations | V-C |
| 27a | Input of poor quality or missing | III-D, IV-F: quality gate, epochs are called uninterpretable |
| 27b | Interaction with the user, expertise | Not studied |
| 27c | Next steps | V-D |
