# Controlled baseline-fix report

All sample metrics below are restricted to A IDs in `sample_key.csv`. A true
pair is a key pair with a nonempty B ID. For the learned scorer, the reported
sample metric is five-fold out-of-fold evaluation grouped by A record ID; the
final full-run metric is also shown as a diagnostic after fitting the shipped
model on all available sample labels.

## Results

| Version | Candidate route | Candidate recall | Sample P | Sample R | Sample F1 | Full runtime | Delta vs baseline | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline | character TF-IDF, cosine >= 0.80 | 94.78% | 0.8592 | 0.6883 | 0.7643 | 98.89s | — | reference |
| Fix 1 | exact normalized registry-reference block | 94.78% | 0.8592 | 0.6883 | 0.7643 | not integrated | 0.00 F1 points | reject |
| Fix 2 | top-20 char neighbors + exact structured blocks + logistic model | 95.33% | 0.8902 | 0.7520 | 0.8153 | 78.21s | -20.68s | accept |

Fix 1 was measured against the sample key before integration. It generated no
new pairs: the reference field is highly precise when present, but no baseline
sample FN had an equal nonempty normalized reference on both sides. It fails
the required +0.2 F1-point improvement and was rejected without adding a
dead route to the production path.

Fix 2 exceeds the acceptance rule by +5.09 F1 points and is faster than the
baseline by 20.68 seconds. The shipped model uses 22 missing-aware features,
five grouped folds, and ten top-scoring hard negatives per sampled A row. The
threshold 0.95 was selected from the fixed out-of-fold threshold grid; the
0.975 alternative had slightly lower OOF F1.

## Candidate-generation recall

The baseline pre-threshold character index reached 1,563 of 1,649 true pairs
(94.78%); 86 true pairs never reached its scorer. Fix 2 reached 1,572 of
1,649 (95.33%); 77 true pairs remained unavailable to the scorer. These are
separate from scorer errors: no threshold or model can recover a pair that
blocking did not produce.

On the full data, Fix 2 generated 2,156,570 bounded candidate pairs, with
42.25s in candidate generation and 22.20s in feature/model scoring. It does
not enforce one-to-one assignment because the sample key contains legitimate
one-to-many matches.

## Reproducibility

The controlled CV/training command is:

```text
python3 train_hybrid.py register_a.csv register_b.csv sample_key.csv --top-k 20 --hard-negatives 10 --threshold 0.95 --model-out hybrid_model.json --report hybrid_cv_report.json
```

The final command remains:

```text
./run.sh register_a.csv register_b.csv matches.csv
```
