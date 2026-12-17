# Fig 2 reproduction

3 runs: fig2_seed0_ep20, fig2_seed1_ep20, fig2_seed2_ep20. Interval: 95% percentile bootstrap of the IQM over runs (20000 resamples). With n = 3 the IQM equals the mean.

| quantity | IQM | SD | 95% CI | per run |
|---|---|---|---|---|
| final training return (paper's metric) | 27.174 | 0.945 | [26.087, 27.811] | 27.62, 26.09, 27.81 |
| final greedy return | 27.481 | 0.171 | [27.372, 27.679] | 27.68, 27.37, 27.39 |
| last-5 greedy return | 27.386 | 0.114 | [27.263, 27.490] | 27.40, 27.26, 27.49 |

Paper: 27.400 +/- 0.330 (n = 20). Bang-bang rule: 27.78.

CPU: ['AMD EPYC 7B12']. git_dirty: ['True'] (run_fig2.py predates the 30 Nov fix that stopped git_dirty counting each run's own output files).
