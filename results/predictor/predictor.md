# SSD admission: Bayesian vs learned vs oracle

Exact fast simulation (real store/policy code), OPT-1.3B geometry, 256 MB RAM / 20 GB SSD tiers, OPT tokenizer. writes = SSD block writes / write-through; hits = SSD hits / the oracle's (perfect admission); extra recompute = recomputed prompt tokens vs the oracle. Mean over slices.


## wildchat

| policy | writes vs write-through | SSD hits kept (vs oracle) | extra recompute |
|---|---|---|---|
| write_through | 100.0% ± 0.0 | 100.0% ± 0.0 | +0.0% |
| spill | 99.2% ± 0.3 | 100.0% ± 0.0 | +0.0% |
| oracle | 28.0% ± 3.3 | 100.0% ± 0.0 | +0.0% |
| reuse@0.5/fp16 | 52.0% ± 11.7 | 77.0% ± 9.0 | +11.7% |
| learned@0.5/fp16 | 29.4% ± 4.6 | 60.6% ± 7.2 | +20.7% |
| budget@0.2/fp16 | 26.9% ± 2.4 | 54.9% ± 5.1 | +23.8% |
| budget@0.3/fp16 | 34.3% ± 2.3 | 66.1% ± 3.8 | +18.1% |
| budget@0.4/fp16 | 41.3% ± 3.4 | 74.5% ± 2.9 | +13.6% |
| budget@0.5/fp16 | 47.3% ± 4.2 | 78.4% ± 2.4 | +11.5% |
| no_ssd | 0.0% ± 0.0 | 0.0% ± 0.0 | +53.6% |

At equal SSD writes (interpolated along each threshold curve): SSD hits kept

| writes (% of write-through) | Bayesian | learned | difference |
|---|---|---|---|
| 30% | 55% | 61% | +6 pts |
| 40% | 64% | 75% | +11 pts |
| 50% | 75% | 84% | +9 pts |
| 60% | 85% | 90% | +5 pts |

Threshold sweeps (writes / hits kept):

| t | reuse (Bayes) | learned |
|---|---|---|
| 0.1 | 77% / 97% | 62% / 91% |
| 0.2 | 75% / 96% | 48% / 83% |
| 0.3 | 70% / 93% | 39% / 74% |
| 0.4 | 62% / 87% | 34% / 66% |
| 0.5 | 52% / 77% | 29% / 61% |
| 0.6 | 42% / 66% | 28% / 57% |
| 0.7 | 33% / 58% | 26% / 54% |
| 0.8 | 27% / 52% | 25% / 52% |
| 0.9 | 24% / 50% | 24% / 50% |

Learned model: standardized coefficients (log-odds per +1 std), mean over slices; 2065 training evictions per slice, 23% re-read, training accuracy 80%.

| feature | coefficient |
|---|---|
| live | +1.50 |
| p_bayes | +1.06 |
| log_blocks | -0.91 |
| log_idle | +0.50 |
| log_uses | +0.48 |
| log_age | -0.33 |
| rel_pos | +0.15 |
| has_doc | +0.15 |
| shared | +0.06 |
| log_turn | +0.02 |

## synthetic

| policy | writes vs write-through | SSD hits kept (vs oracle) | extra recompute |
|---|---|---|---|
| write_through | 100.0% ± 0.0 | 100.0% ± 0.0 | +0.0% |
| spill | 96.8% ± 2.1 | 100.0% ± 0.0 | +0.0% |
| oracle | 62.3% ± 6.0 | 100.0% ± 0.0 | +0.0% |
| reuse@0.5/fp16 | 72.9% ± 6.9 | 96.3% ± 2.5 | +8.0% |
| learned@0.5/fp16 | 70.8% ± 7.6 | 95.3% ± 2.3 | +11.0% |
| budget@0.2/fp16 | 60.6% ± 5.2 | 82.3% ± 3.8 | +42.5% |
| budget@0.3/fp16 | 61.3% ± 5.2 | 83.7% ± 3.5 | +39.2% |
| budget@0.4/fp16 | 62.8% ± 5.0 | 86.7% ± 3.1 | +31.9% |
| budget@0.5/fp16 | 65.3% ± 5.2 | 90.6% ± 3.0 | +22.8% |
| no_ssd | 0.0% ± 0.0 | 0.0% ± 0.0 | +248.0% |

At equal SSD writes (interpolated along each threshold curve): SSD hits kept

| writes (% of write-through) | Bayesian | learned | difference |
|---|---|---|---|
| 70% | 95% | 95% | +0 pts |

Threshold sweeps (writes / hits kept):

| t | reuse (Bayes) | learned |
|---|---|---|
| 0.1 | 91% / 100% | 86% / 100% |
| 0.2 | 87% / 100% | 81% / 99% |
| 0.3 | 83% / 100% | 77% / 98% |
| 0.4 | 80% / 98% | 74% / 97% |
| 0.5 | 73% / 96% | 71% / 95% |
| 0.6 | 68% / 93% | 69% / 94% |
| 0.7 | 63% / 89% | 66% / 92% |
| 0.8 | 61% / 87% | 64% / 89% |
| 0.9 | 60% / 85% | 61% / 85% |

Learned model: standardized coefficients (log-odds per +1 std), mean over slices; 591 training evictions per slice, 55% re-read, training accuracy 79%.

| feature | coefficient |
|---|---|
| p_bayes | +1.98 |
| log_blocks | -0.90 |
| shared | +0.72 |
| has_doc | +0.65 |
| live | +0.37 |
| log_turn | +0.26 |
| log_idle | +0.24 |
| log_age | -0.08 |
| rel_pos | -0.06 |
| log_uses | +0.03 |
