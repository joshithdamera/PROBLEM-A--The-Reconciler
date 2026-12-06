# Stress-test report

Taskset pinning available: False.

| Case | Status | Seconds | Pinning | Traceback | Output bytes |
|---|---|---:|---|---|---:|
| 50k noisy BOM UTF-8 quoted commas accents | ok | 28.20 | unavailable | False | 297680 |
| 50k noisy deterministic repeat | ok | 31.61 | unavailable | False | 297680 |
| 30k scaled | ok | 16.32 | unavailable | False | 134544 |
| 80k scaled | ok | 57.53 | unavailable | False | 963618 |
| Latin-1 odd encoding | ok | 1.73 | unavailable | False | 16 |
| UTF-16 odd encoding | ok | 0.42 | unavailable | False | 16 |
| empty input graceful rejection | handled_error | 0.29 | unavailable | False | 0 |
| malformed input graceful rejection | handled_error | 0.29 | unavailable | False | 0 |

Noisy repeated output byte-identical: True.

Malformed and empty inputs are expected to be reported as handled errors (nonzero exit without a traceback); valid encoding variants should be `ok`.

## Threshold stability

Grouped-CV F1 is 0.7807 at 0.965, 0.7955 at the selected 0.970, and 0.7921 at 0.975. The selected point is inside a local plateau rather than an isolated spike; the full curve is shown below.

visualize{"path":"/Users/joshithdamera/.codex/visualizations/2026/12/06/01a24ae3-bf88-7752-bb5c-b7ac778a3591/threshold-stability.html"}

## Hardcoding audit

- Production code contains no sample record IDs, company names, or row-position exceptions.
- Production normalization is generic Unicode NFKC/case folding, accent folding, punctuation handling, and `&` normalization.
- The production hyperparameters are explicit architecture choices: 5-gram retrieval, top-20 neighbors, eight rare query grams, the jurisdiction-city-year block, 22 features, and threshold 0.970.
- The legal-suffix map in `stress_test.py` is only a perturbation generator; it is not used by the matcher.
- The shipped model is trained from the supplied sample key, so its main generalization risk is label-distribution shift from the sample to the hidden pair.
