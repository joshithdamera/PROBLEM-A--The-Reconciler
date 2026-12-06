# Experiments

All rows below use the locked evaluation protocol. The holdout has not been
evaluated. The accepted normalization change is now shipped in the production
hybrid path; rejected alternatives remain disabled.

| Change | DEV F1 mean [95% CI] | Candidate recall [95% CI] | Runtime | Decision |
|---|---:|---:|---:|---|
| Current hybrid matcher; frozen threshold 0.970; 5×3 grouped CV baseline | 0.7948 [0.7754, 0.8148] | 0.9411 [0.9280, 0.9534] | 8.73s DEV protocol | KEEP as baseline |
| Candidate-route union measurement; scorer not integrated | not scored | 0.9765 | 5.85s candidate stage, +3.22s | HOLD pending scorer/runtime test |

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

The candidate-route union and its leave-one-out route contributions are in
`CANDIDATE_ROUTE_REPORT.md` and `candidate_route_report.json`. It reaches
0.9765 recall but produces 582,765 DEV candidate pairs, so it was not silently
wired into production scoring.

## Normalization experiments

Normalization rules were learned from training positives inside every grouped
CV fold. Runtime decisions below use a one-pass DEV run with rules learned from
all DEV positives and a final model trained on all DEV candidates; repeated CV
wall time is not a production runtime.

| Change | DEV F1 mean [95% CI] | Recall [95% CI] | Candidate recall | One-pass runtime | Decision |
|---|---:|---:|---:|---:|---|
| Learned suffix/abbreviation variants + exact multi-view keys/features | 0.8440 [0.8251, 0.8608] | 0.8007 [0.7772, 0.8232] | 0.9495 | 9.05s (+0.16s) | KEEP |
| Offline transliteration route and features | 0.8159 [0.7954, 0.8338] | 0.7662 [0.7416, 0.7909] | 0.9428 | 20.26s (+11.37s) | REJECT: >4s |
| Learned variants + transliteration | 0.8382 [0.8193, 0.8556] | 0.7973 [0.7743, 0.8188] | 0.9495 | 15.23s (+6.34s) | REJECT: >4s |

The accepted final model is shipped in `hybrid_model.json` with
`normalization_rules.json`. The transliteration implementation remains
vendored for future use but is not wired into the production route.

## Candidate-set context features

These experiments preserve many-to-many output. No global one-to-one
assignment, B-side suppression, or deduplication beyond identical pair IDs was
introduced. Context values were computed from fold-trained base-model scores;
the holdout was not read.

| Change | DEV precision [95% CI] | DEV recall [95% CI] | DEV F1 [95% CI] | 2+ match-A precision / recall / F1 | Decision |
|---|---:|---:|---:|---:|---|
| Current accepted normalization scorer | 0.8922 [0.8665, 0.9145] | 0.8007 [0.7798, 0.8222] | 0.8440 [0.8265, 0.8603] | 0.9588 / 0.9208 / 0.9394 | KEEP |
| + A/B margins, ranks, B competition, duplicate-cluster features | 0.7773 [0.7544, 0.8002] | 0.8335 [0.8128, 0.8540] | 0.8044 [0.7866, 0.8226] | 0.9785 / 0.9010 / 0.9381 | REJECT: F1 -3.96 points |
| + relative A-row threshold, delta 0.020 | 0.7838 [0.7600, 0.8067] | 0.8326 [0.8118, 0.8530] | 0.8075 [0.7899, 0.8257] | 0.9891 / 0.9010 / 0.9430 | REJECT: F1 -3.65 points |

Candidate recall was 94.95% in all three conditions. The 49 DEV A rows with
2+ true matches were evaluated separately; neither proposed variant improved
their recall, so neither is wired into the production scorer.
