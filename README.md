# Company Entity Resolution

This package matches companies between `register_a.csv` and `register_b.csv`
using bounded character TF-IDF retrieval, structured blocking, learned
name-variant normalization, and a NumPy logistic scorer.

## Run

```sh
./run.sh register_a.csv register_b.csv matches.csv
```

`matches.csv` has no header and exactly two columns, `a_record_id,b_record_id`.
One-to-many matches are allowed; no global one-to-one assignment is applied.

## Offline installation

The runtime requires CPython 3.10 and NumPy 2.2.6. Follow the exact Linux
wheel-staging and network-disabled installation steps in [SETUP.md](SETUP.md).
The runtime does not download files or train a model.

## Frozen configuration

- Character TF-IDF top-k: 20
- Maximum query terms: 8
- Scoring threshold: 0.970
- Learned suffix/abbreviation normalization enabled
- Candidate-set context and relative-threshold variants disabled after DEV evaluation
- `run.sh` forces one OpenMP/BLAS thread

The model is [hybrid_model.json](hybrid_model.json); learned rules are in
[normalization_rules.json](normalization_rules.json).

## Validation

| Split | Precision | Recall | F1 |
|---|---:|---:|---:|
| DEV grouped CV | 0.8922 | 0.8007 | 0.8440 |
| Locked holdout | 0.8620 | 0.7739 | 0.8156 |

Metrics use 10,000 A-row bootstrap resamples for 95% CIs. See
[HOLDOUT_REPORT.md](HOLDOUT_REPORT.md) and
[holdout_evaluation_report.json](holdout_evaluation_report.json).

Expected hidden-data performance is documented conservatively in
[claims.json](claims.json). The labeled sample cannot establish precision on
unmatched A rows outside the sample, B-side-only noise, or hidden jurisdictions
with different distributions.

## Runtime and format check

On the available host, 50k inputs measured 49.90s median and 62.24s worst
across five runs; all outputs were byte-identical. See
[RUNTIME_BENCHMARK.md](RUNTIME_BENCHMARK.md) for the Linux-pinning limitation.

```sh
python3 check_format.py matches.csv
```

The checker validates formatting and duplicate pairs, not match correctness.
