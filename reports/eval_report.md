# QuizLoop Evaluation Report

> Generated strictly from real non-demo data (`is_demo = false`). `unsure` verdicts are excluded from error rates and reported separately.

## Summary by Pipeline Version

| Version | Filters | Total Q | Accepted | Rejected | Labelled (Decided / Unsure) | Faulty Rate (95% Wilson CI) | Rejection Rate | False Rejection Rate | Filter Precision | Filter Recall | Cost / Acc Q | Latency / Acc Q |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0_baseline | none | 200 | 200 | 0 | 100 (98 / 2) | 0.0% (0.0%–3.8%) | 0.0% | n/a (0/0) | n/a | n/a | $0.00029 | 5038 ms |
| v1_grounding | grounding | 200 | 197 | 3 | 100 (98 / 2) | 0.0% (0.0%–3.9%) | 1.5% | 100.0% (3/3) | 0.0% | n/a | $0.00040 | 8151 ms |
| v2_blind_solver | grounding, blind_solver | 200 | 196 | 4 | 100 (98 / 2) | 0.0% (0.0%–3.9%) | 2.0% | 100.0% (4/4) | 0.0% | n/a | $0.00055 | 11093 ms |
| v3_dedup | grounding, blind_solver, dedup | 200 | 186 | 14 | 100 (98 / 2) | 0.0% (0.0%–4.1%) | 7.0% | 100.0% (9/9) | 0.0% | n/a | $0.00058 | 13842 ms |
| v4_quality | grounding, blind_solver, dedup, quality | 200 | 154 | 46 | 100 (98 / 2) | 0.0% (0.0%–5.4%) | 23.0% | 100.0% (31/31) | 0.0% | n/a | $0.00088 | 23163 ms |

## Failure Type Breakdown (Accepted Decided Questions)

| Version | wrong fact | unsupported by source | multiple correct answers | ambiguous | duplicate | too easy | boring | unsafe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0_baseline | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) |
| v1_grounding | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) |
| v2_blind_solver | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) |
| v3_dedup | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) |
| v4_quality | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) |

## Error Analysis (Up to 10 Real Leaked Failures)

_No labelled accepted failures found for `v4_quality` yet._
