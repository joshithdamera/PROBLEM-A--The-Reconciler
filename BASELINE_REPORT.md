# Baseline matcher report

Commit `6f07646` is the measured baseline. Commit `f68a20c` preserves the first unbounded sparse-postings implementation before the document-frequency correction.

## Method

- Conservative Unicode normalization, case folding, accent folding, punctuation-to-space conversion, and `&` to `and` normalization.
- Character 4–5 gram TF-IDF over register B names.
- Custom sparse inverted index using Python and NumPy. SciPy was not installed in the available offline runtimes.
- Character grams occurring in more than 2% of B documents are excluded from the baseline vocabulary.
- Every A row is queried against the sparse index. Pairs with cosine similarity at least `0.80` are emitted.
- No one-to-one assignment, structured-field features, token blocking, learned suffix mappings, or learned scorer are included yet.

## Full-run profile

Command:

```text
./run.sh register_a.csv register_b.csv matches_baseline.csv --profile-out baseline_profile.json
```

Measured on the full 50,000 × 50,000 input using one process:

| stage | seconds |
| --- | ---: |
| CSV load | 0.36 |
| normalization | 0.71 |
| TF-IDF index build | 2.62 |
| sparse candidate generation | 95.08 |
| threshold selection | 0.00 |
| output writing | 0.10 |
| total | 98.89 |

The baseline is therefore slightly above the required 90-second limit. Candidate generation is the bottleneck. It produced 25,828 output pairs at the selected threshold and 1,227,209 sparse postings.

## Visible-sample evaluation

Evaluation is restricted to A IDs present in `sample_key.csv`. Predictions for other A IDs are ignored. A predicted pair for a sampled A ID is false positive unless it appears in the key. Blank-B key rows contribute no true pair but their A IDs remain in the evaluation population.

| metric | value |
| --- | ---: |
| sample A IDs | 2,500 |
| labeled true pairs | 1,649 |
| predicted pairs restricted to sample A | 1,321 |
| true positives | 1,135 |
| false positives | 186 |
| false negatives | 514 |
| precision | 85.92% |
| recall | 68.83% |
| F1 | 76.43% |

The threshold was selected using a threshold sweep on the visible sample. This is not an unbiased estimate of hidden-set performance because the sample is partial and may not be random.

## Validation

- `matches_baseline.csv` passes `check_format.py`.
- `evaluate.py matches_baseline.csv sample_key.csv` reproduces the metrics above.
- The pipeline uses no network access and no SciPy dependency.
