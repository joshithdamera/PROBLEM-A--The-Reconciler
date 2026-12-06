# Experiments

All rows below use the locked evaluation protocol. The holdout has not been
evaluated. There are no matcher changes in this experiment round.

| Change | DEV F1 mean [95% CI] | Candidate recall [95% CI] | Runtime | Decision |
|---|---:|---:|---:|---|
| Current hybrid matcher; frozen threshold 0.970; 5×3 grouped CV baseline | 0.7948 [0.7754, 0.8148] | 0.9411 [0.9280, 0.9534] | 8.73s DEV protocol | KEEP as baseline |

The baseline used the existing 5-gram top-20 retrieval, eight rare query
terms, jurisdiction-city-year block, 22 missing-aware features, and shipped
logistic-scoring recipe. The scorer was refit inside each of the 15 folds;
predictions were averaged across repeats. Bootstrap intervals resampled A
rows, preserving all pairs for a sampled A together.

The DEV-only threshold grid has a shallow maximum at 0.975, but the current
0.970 threshold was retained so this remains a measurement of the current
system rather than an unapproved matcher change. The threshold grid and
jurisdiction/name-noise breakdowns are in `DEV_PROTOCOL_REPORT.md` and
`dev_protocol_report.json`.
