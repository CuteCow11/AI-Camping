# GaugeBench Findings

## Summary by Model and Condition

| Model | Condition | Scored | Accuracy | Mean Latency (s) | Total Cost ($) | Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gemini_31_ga | probe_bracket | 20 | 65.0% | 8.79 | 0.0073 | 0 |
| gemini_31_ga | probe_minor_tick | 20 | 55.0% | 9.98 | 0.0077 | 0 |
| gemini_31_ga | standard | 42 | 64.3% | 9.21 | 0.0185 | 0 |
| gemini_31_ga | text_only | 42 | 23.8% | 10.17 | 0.0036 | 0 |
| gemini_31_ga | zoom | 30 | 66.7% | 7.06 | 0.0195 | 0 |
| gemini_31_lite | probe_bracket | 40 | 75.0% | 3.93 | 0.0147 | 0 |
| gemini_31_lite | probe_minor_tick | 40 | 42.5% | 4.85 | 0.0154 | 0 |
| gemini_31_lite | standard | 120 | 62.5% | 6.93 | 0.0534 | 0 |
| gemini_31_lite | text_only | 120 | 10.0% | 2.32 | 0.0109 | 0 |
| gemini_31_lite | zoom | 80 | 72.5% | 7.04 | 0.0584 | 0 |
| gemini_35_lite | probe_bracket | 60 | 73.3% | 5.12 | 0.0300 | 0 |
| gemini_35_lite | probe_minor_tick | 60 | 18.3% | 5.04 | 0.0321 | 0 |
| gemini_35_lite | standard | 165 | 46.1% | 4.52 | 0.1053 | 0 |
| gemini_35_lite | text_only | 165 | 7.3% | 0.82 | 0.0248 | 0 |
| gemini_35_lite | zoom | 105 | 62.9% | 5.52 | 0.0962 | 0 |
| hybrid_cv | standard | 120 | 89.2% | 7.56 | 0.0000 | 0 |
| hybrid_cv | text_only | 120 | 10.0% | 0.00 | 0.0000 | 0 |
| nemotron_vl | standard | 6 | 66.7% | 11.34 | 0.0000 | 0 |
| nemotron_vl | text_only | 6 | 100.0% | 2.35 | 0.0000 | 0 |
| nemotron_vl | zoom | 4 | 100.0% | 13.96 | 0.0000 | 0 |

## Standard Accuracy by Task

| Model | T1 | T2 | T3 | T4 | T5 | T6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gemini_31_ga | 70.0% | 60.0% | 80.0% | 60.0% | 0.0% | 0.0% |
| gemini_31_lite | 80.0% | 55.0% | 90.0% | 55.0% | 15.0% | 80.0% |
| gemini_35_lite | 50.0% | 26.7% | 90.0% | 43.3% | 10.0% | 66.7% |
| hybrid_cv | 75.0% | 90.0% | 100.0% | 85.0% | 95.0% | 90.0% |
| nemotron_vl | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Standard Accuracy by Difficulty

| Model | d=1 | d=2 | d=3 | d=4 | d=5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemini_31_ga | 70.0% | 88.9% | 36.4% | 83.3% | 50.0% |
| gemini_31_lite | 65.5% | 81.0% | 59.4% | 55.0% | 50.0% |
| gemini_35_lite | 56.7% | 42.1% | 42.4% | 51.4% | 37.9% |
| hybrid_cv | 100.0% | 100.0% | 100.0% | 75.0% | 55.6% |
| nemotron_vl | 100.0% | 100.0% | 33.3% | 0.0% | 100.0% |

## Visual-Necessity Gap, Zoom Gain, and Probes

| Model | Standard | Text-Only | Visual Gap | Zoom Delta (T1/2/3/6) | Minor-Tick Probe | Bracket Probe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gemini_31_ga | 64.3% | 23.8% | +40.5% | -3.3% | 55.0% | 65.0% |
| gemini_31_lite | 62.5% | 10.0% | +52.5% | -3.7% | 42.5% | 75.0% |
| gemini_35_lite | 46.1% | 7.3% | +38.8% | +5.7% | 18.3% | 73.3% |
| hybrid_cv | 89.2% | 10.0% | +79.2% | +0.0% | 0.0% | 0.0% |
| nemotron_vl | 66.7% | 100.0% | -33.3% | +0.0% | 0.0% | 0.0% |

## Psychometric 50% Thresholds

| Model | Tilt x50 (deg) | Blur x50 | Tick Density x50 |
| --- | ---: | ---: | ---: |
| gemini_31_ga | 39.82 | 1.15 | 30.19 |
| gemini_31_lite | 36.42 | 1.94 | 23.26 |
| gemini_35_lite | 1.78 | 0.29 | 14.05 |
| hybrid_cv | 38.3 | 2.82 | 1265.36 |
| nemotron_vl | -64.85 | 1.59 | 16.02 |

## Error Taxonomy (Standard Condition)

| Model | off_by_one_minor | major_minor_confusion | wrong_scale_ring | dial_direction_error | hallucinated_on_unanswerable | sign_error | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gemini_31_ga | 3 | 2 | 0 | 0 | 8 | 0 | 2 |
| gemini_31_lite | 7 | 3 | 0 | 15 | 8 | 0 | 12 |
| gemini_35_lite | 25 | 7 | 0 | 27 | 6 | 0 | 24 |
| hybrid_cv | 4 | 0 | 0 | 1 | 0 | 0 | 8 |
| nemotron_vl | 0 | 0 | 0 | 0 | 2 | 0 | 0 |

## Counterfactual Pair Consistency and Calibration

| Model | Pairs | Both Correct | Monotonic +1 Tick | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemini_31_ga | 3 | 33.3% | 66.7% | 0.311 | 0.309 |
| gemini_31_lite | 3 | 33.3% | 66.7% | 0.333 | 0.335 |
| gemini_35_lite | 3 | 0.0% | 0.0% | 0.502 | 0.490 |
| hybrid_cv | 3 | 100.0% | 100.0% | 0.050 | 0.099 |
| nemotron_vl | 0 | 0.0% | 0.0% | 0.317 | 0.301 |

## Model-by-Model Evidence Summary

- **gemini_31_ga**: standard accuracy `64.3%` vs text-only `23.8%` (visual gap `+40.5%`), zoom delta `-3.3%`; strongest on `T3` (`80.0%`), weakest on `T5` (`0.0%`); dominant failure mode `hallucinated_on_unanswerable`.
- **gemini_31_lite**: standard accuracy `62.5%` vs text-only `10.0%` (visual gap `+52.5%`), zoom delta `-3.7%`; strongest on `T3` (`90.0%`), weakest on `T5` (`15.0%`); dominant failure mode `dial_direction_error`.
- **gemini_35_lite**: standard accuracy `46.1%` vs text-only `7.3%` (visual gap `+38.8%`), zoom delta `+5.7%`; strongest on `T3` (`90.0%`), weakest on `T5` (`10.0%`); dominant failure mode `dial_direction_error`.
- **hybrid_cv**: standard accuracy `89.2%` vs text-only `10.0%` (visual gap `+79.2%`), zoom delta `+0.0%`; strongest on `T3` (`100.0%`), weakest on `T1` (`75.0%`); dominant failure mode `other`.
- **nemotron_vl**: standard accuracy `66.7%` vs text-only `100.0%` (visual gap `-33.3%`), zoom delta `+0.0%`; strongest on `T1` (`100.0%`), weakest on `T3` (`0.0%`); dominant failure mode `hallucinated_on_unanswerable`.
