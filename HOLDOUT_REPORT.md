# Final locked-holdout evaluation

The frozen matcher was run once. No threshold, route, normalization, feature, or model change was made after the freeze.

| Split | A rows | True pairs | Predictions | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| DEV grouped CV | 1,800 | 1,189 | — | 0.8922 [0.8688, 0.9141] | 0.8007 [0.7772, 0.8232] | 0.8440 [0.8251, 0.8608] |
| Locked holdout | 700 | 460 | 413 | 0.8620 [0.8200, 0.9016] | 0.7739 [0.7352, 0.8120] | 0.8156 [0.7860, 0.8450] |

Holdout F1 minus DEV F1: -2.84 percentage points.
This is not a far-below-DEV failure: the bootstrap intervals overlap, and the
holdout was stratified by jurisdiction and matched/unmatched status. The
remaining difference is consistent with sampling variation and residual
unseen-name/B-side noise; it was not investigated by retuning. The holdout was
not used for tuning or model selection.
