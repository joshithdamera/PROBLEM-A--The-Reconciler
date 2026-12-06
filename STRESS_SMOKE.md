# Stress-test report

Taskset pinning available: False.

| Case | Status | Seconds | Pinning | Traceback | Output bytes |
|---|---|---:|---|---|---:|
| 50k noisy BOM UTF-8 quoted commas accents | ok | 51.45 | unavailable | False | 369760 |
| 50k noisy deterministic repeat | ok | 64.74 | unavailable | False | 369760 |
| 30k scaled | ok | 38.10 | unavailable | False | 157904 |
| 80k scaled | ok | 198.71 | unavailable | False | 1136716 |
| Latin-1 odd encoding | ok | 0.31 | unavailable | False | 16 |
| UTF-16 odd encoding | ok | 0.18 | unavailable | False | 16 |
| empty input graceful rejection | handled_error | 0.12 | unavailable | False | 0 |
| malformed input graceful rejection | handled_error | 0.13 | unavailable | False | 0 |

Noisy repeated output byte-identical: True.

Malformed and empty inputs are expected to be reported as handled errors (nonzero exit without a traceback); valid encoding variants should be `ok`.
