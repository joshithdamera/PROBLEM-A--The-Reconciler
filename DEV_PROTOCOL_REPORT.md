# DEV-only evaluation report

This is the new baseline for the current hybrid matcher. No matcher logic was
changed. The locked holdout was not read or evaluated.

## Protocol

- `sample_key.csv` was split once into 1,800 DEV and 700 LOCKED-HOLDOUT A rows
  with seed `20261206`.
- Allocation was stratified by jurisdiction and matched/unmatched status. The
  exact assignment is in `evaluation_split.csv`; the DEV-only labels are in
  `dev_key.csv`.
- Candidate generation, features, and the existing threshold `0.970` were
  evaluated with 5 grouped folds × 3 repeats on DEV. All rows for one A ID
  stayed together.
- Each repeat refit the existing NumPy logistic scorer on training A groups,
  including the existing ten hard negatives per training A. Predictions were
  averaged across the three out-of-fold repeats.
- Confidence intervals use 1,000 bootstrap resamples of A rows, not pair rows.
  The interval endpoints are the 2.5th and 97.5th percentiles.
- `evaluation_guard.py` rejects any key containing a locked A ID when called by
  training, EDA, error-analysis, or protocol code.

## Overall DEV baseline

| Metric | Estimate | Bootstrap 95% CI |
|---|---:|---:|
| Precision | 0.9331 | [0.9148, 0.9531] |
| Recall | 0.6922 | [0.6659, 0.7205] |
| F1 | 0.7948 | [0.7754, 0.8148] |
| Candidate-generation recall | 0.9411 | [0.9280, 0.9534] |

The DEV protocol took 8.73 seconds on this machine for candidate generation,
features, 15 model fits, repeated predictions, and bootstrap reporting. This
is a DEV evaluation runtime, not the full 50k production runtime.

## F1 by jurisdiction

The table includes precision and recall as well as F1; every interval is an
A-row bootstrap 95% CI.

| Jurisdiction | A rows | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| (missing) | 149 | 0.9667 [0.9180, 1.0000] | 0.6744 [0.5584, 0.7778] | 0.7945 [0.7059, 0.8662] |
| AE | 177 | 0.9882 [0.9615, 1.0000] | 0.6885 [0.6050, 0.7759] | 0.8116 [0.7500, 0.8710] |
| BR | 158 | 0.9655 [0.9231, 1.0000] | 0.7706 [0.6796, 0.8482] | 0.8571 [0.7948, 0.9075] |
| DE | 163 | 0.9451 [0.8571, 1.0000] | 0.7679 [0.6907, 0.8468] | 0.8473 [0.7825, 0.9073] |
| FR | 153 | 0.9559 [0.9028, 1.0000] | 0.6311 [0.5376, 0.7273] | 0.7602 [0.6871, 0.8290] |
| GB | 146 | 0.9841 [0.9492, 1.0000] | 0.6327 [0.5412, 0.7263] | 0.7702 [0.6974, 0.8402] |
| IN | 159 | 0.9412 [0.8800, 0.9855] | 0.6214 [0.5185, 0.7143] | 0.7485 [0.6581, 0.8177] |
| JP | 171 | 0.9620 [0.9166, 1.0000] | 0.6609 [0.5726, 0.7456] | 0.7835 [0.7151, 0.8466] |
| NL | 159 | 0.8974 [0.8023, 0.9722] | 0.7143 [0.6250, 0.8113] | 0.7955 [0.7234, 0.8608] |
| SG | 191 | 0.7692 [0.6850, 0.8586] | 0.7200 [0.6418, 0.7969] | 0.7438 [0.6781, 0.8049] |
| US | 174 | 0.9767 [0.9405, 1.0000] | 0.7119 [0.6194, 0.7925] | 0.8235 [0.7556, 0.8762] |

## F1 by name-noise type

Each matched A row is assigned its dominant true-pair category. False
positives for that A are counted in the same category. The categories are
descriptive measurements, not production normalization rules.

| Noise type | A rows | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| abbreviation_or_typo | 396 | 0.9621 [0.9242, 0.9906] | 0.4788 [0.4328, 0.5267] | 0.6394 [0.5939, 0.6815] |
| added_dropped_words | 4 | 1.0000 [0.0000, 1.0000] | 0.2500 [0.0000, 0.7500] | 0.4000 [0.0000, 0.8571] |
| case_punctuation_accent | 359 | 0.9639 [0.9412, 0.9817] | 0.9920 [0.9815, 1.0000] | 0.9778 [0.9645, 0.9881] |
| exact_raw | 192 | 0.9750 [0.9512, 0.9949] | 0.9949 [0.9847, 1.0000] | 0.9848 [0.9724, 0.9949] |
| missing_name | 8 | 0.2000 [0.0000, 1.0000] | 0.1250 [0.0000, 0.3750] | 0.1538 [0.0000, 0.5455] |
| transliteration_or_other | 178 | 0.9245 [0.8448, 0.9839] | 0.2722 [0.2067, 0.3425] | 0.4206 [0.3364, 0.5021] |

## Threshold check

The fixed current threshold is 0.970. Repeated-CV mean F1 selected 0.975 by a
very small margin, but that threshold was not applied and `run.sh` was not
changed. The aggregated rows below include bootstrap F1 intervals and are
provided for a future, explicitly approved decision.

| Threshold | Repeated-CV mean F1 | Aggregated F1 | Bootstrap 95% CI |
|---:|---:|---:|---:|
| 0.960 | 0.7463 | 0.7631 | [0.7410, 0.7866] |
| 0.965 | 0.7787 | 0.7881 | [0.7683, 0.8079] |
| 0.970 | 0.7918 | 0.7948 | [0.7738, 0.8135] |
| 0.975 | 0.7938 | 0.7964 | [0.7779, 0.8147] |
| 0.980 | 0.7871 | 0.7878 | [0.7679, 0.8066] |
| 0.985 | 0.7756 | 0.7754 | [0.7556, 0.7943] |
| 0.990 | 0.7534 | 0.7535 | [0.7317, 0.7741] |
