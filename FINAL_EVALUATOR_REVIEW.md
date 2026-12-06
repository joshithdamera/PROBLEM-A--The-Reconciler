# Final evaluator review

## Score: 84/100

### Runability and packaging: 17/20

The required `./run.sh register_a.csv register_b.csv matches.csv` entrypoint
works, forces single-thread settings, produces headerless two-column output,
and passes the format checker. `SETUP.md` now documents Linux wheel staging and
network-disabled installation. A fresh venv smoke test passed in this workspace
using system-site packages, but a true Linux wheel-install test was not
possible because Docker/taskset and Linux wheels were unavailable here.

### Runtime: 17/20

The repeated macOS benchmark measured 50k median 49.90s and worst 62.24s,
under the 70s target, with byte-identical outputs. The 80k median/worst were
75.19s/83.90s. These are not Linux-pinned measurements; Linux CPU and NumPy
wheel behavior remain an unverified risk.

### Evaluation and claims: 19/20

The final holdout was evaluated once after freezing. DEV CV was precision
0.8922, recall 0.8007, F1 0.8440; holdout was precision 0.8620, recall
0.7739, F1 0.8156. All have A-row bootstrap 95% CIs. `claims.json` uses
conservative midpoint shrinkage toward the holdout lower CI bounds and states
the unmatched-A, B-side-only, and hidden-jurisdiction limitations.

### Code quality: 16/20

The production path is now a single learned-hybrid implementation; dead
threshold/generator utilities and the obsolete scorer module were removed.
Core modules are readable and deterministic. The repository still contains a
large amount of historical EDA, stress, and experiment output, which makes
the deliverable harder to audit than a clean release tree.

### Leakage and overfitting risk: 15/20

Grouped CV keeps all pairs for an A record together, learned normalization
rules are fitted inside training folds, and the final model/rules were fit on
DEV only. The holdout guard and freeze hashes provide useful protection. The
remaining risk is that the shipped normalization rules and model are trained
from a small labeled sample and the Linux/runtime validation is incomplete;
the holdout result is encouraging but not a guarantee for unseen jurisdictions
or B-side duplication patterns.

## Top five fixes by expected impact

1. Run `benchmark_runtime.py` on Linux with `taskset -c 0` or Docker and a
   staged manylinux wheel; repeat the 5×50k/3×80k test before submission.
2. Add a Linux-pinned safety margin, especially for 80k inputs, by reducing
   candidate scoring allocations or using chunked feature construction.
3. Ship or validate the exact offline Linux wheel set in CI so `SETUP.md` is
   executable rather than only documented.
4. Trim historical outputs and exploratory scripts from the submission tree,
   retaining only the production package, evaluator, setup, and provenance
   reports.
5. Add a final pre-submit audit for jurisdiction-specific performance,
   B-side duplicate pressure, and malformed/encoding cases without changing
   the locked model after evaluation.

No one-to-one assignment is used; legitimate one-to-many matches remain
possible.
