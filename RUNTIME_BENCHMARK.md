# Runtime benchmark

Platform: Darwin
taskset available: False; Docker available: False.

| Size | Runs | Median (s) | Worst (s) | Byte-identical | Pinning |
|---|---:|---:|---:|---|---|
| 50k | 5 | 49.90 | 62.24 | True | unavailable |
| 80k | 3 | 75.19 | 83.90 | True | unavailable |

`run.sh` forces all three BLAS/OpenMP thread variables to 1. On a Linux host with taskset or Docker, rerun this script to obtain the required pinned measurements.

Thread override check on the same host: external requests for thread counts
1, 2, and 4 all produced the same SHA-256 output
`978072da1b09f4b2b046eceea60153dedfe65fb02e969c40f1671d00dda9c2e9` because
`run.sh` overrides them to 1.
