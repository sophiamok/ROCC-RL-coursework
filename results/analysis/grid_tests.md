# Grid tests

Primary metric: last-5 greedy return (mean over episodes 10-14, true state, max 28.8), one value per seed. Final-episode return is secondary. Following the 6 Dec protocol amendment, O5 - O2 differences are paired by seed, and bootstrap CIs resample seeds (20000 resamples). With n = 6, treat p-values as descriptive.

## Cell summary

| cell | obs | last-5 mean +/- SD | final mean +/- SD | mean abs offset | bang-bang |
|---|---|---|---|---|---|
| sigma=0, 5-min sampling | O2 | 25.24 +/- 2.62 | 26.69 +/- 0.86 | 3.6% | 27.78 |
| sigma=0, 5-min sampling | O5 | 26.07 +/- 1.40 | 26.95 +/- 0.54 | 2.9% | 27.78 |
| sigma=0.1, 5-min sampling | O2 | 24.82 +/- 0.98 | 24.71 +/- 0.81 | 7.3% | 26.18 |
| sigma=0.1, 5-min sampling | O5 | 24.06 +/- 1.06 | 25.61 +/- 0.62 | 5.7% | 26.18 |
| sigma=0, 1-min sampling | O2 | 23.32 +/- 3.78 | 21.35 +/- 9.14 | 13.2% | 28.57 |
| sigma=0, 1-min sampling | O5 | 23.58 +/- 1.70 | 24.53 +/- 2.12 | 7.5% | 28.57 |

## H1 - O5 vs O2 at sigma = 0, by sampling interval

| sampling | metric | O5 - O2 (paired) | 95% CI | O5 wins | paired t p | Wilcoxon p |
|---|---|---|---|---|---|---|
| 1 min | last5 | +0.26 | [-2.11, +2.63] | 3/6 | 0.857 | 0.844 |
| 1 min | final | +3.18 | [-2.16, +11.06] | 3/6 | 0.443 | 0.688 |
| 5 min | last5 | +0.83 | [-0.63, +3.14] | 3/6 | 0.500 | 1.000 |
| 5 min | final | +0.26 | [-0.37, +0.94] | 4/6 | 0.516 | 0.562 |

Spread across seeds (last-5 SD), O2 vs O5, Levene test:

- 1 min: O2 SD 3.78, O5 SD 1.70, Levene p = 0.187
- 5 min: O2 SD 2.62, O5 SD 1.40, Levene p = 0.286

## H2 - interaction at 5-min sampling: (O5 - O2 at sigma 0.10) - (O5 - O2 at sigma 0)

Supported if the 95% CI lies entirely below zero (protocol, 6 Dec).

| metric | delta sigma=0 | delta sigma=0.10 | interaction | 95% CI | verdict |
|---|---|---|---|---|---|
| last-5 return | +0.83 | -0.76 | -1.60 | [-4.70, +0.79] | not supported |
| final return | +0.26 | +0.91 | +0.65 | [-0.60, +1.85] | not supported |
| mean abs offset % (lower is better) | -0.64 | -1.55 | -0.90 | [-3.10, +1.38] | not supported |

## H3 - does NFQ beat the bang-bang rule? (matched sigma and sampling)

| cell | obs | NFQ last-5 | bang-bang | NFQ - rule | seeds above | one-sample t p |
|---|---|---|---|---|---|---|
| sigma=0, 5-min sampling | O2 | 25.24 | 27.78 | -2.54 | 0/6 | 0.0635 |
| sigma=0, 5-min sampling | O5 | 26.07 | 27.78 | -1.71 | 0/6 | 0.0307 |
| sigma=0.1, 5-min sampling | O2 | 24.82 | 26.18 | -1.35 | 0/6 | 0.0200 |
| sigma=0.1, 5-min sampling | O5 | 24.06 | 26.18 | -2.12 | 0/6 | 0.0045 |
| sigma=0, 1-min sampling | O2 | 23.32 | 28.57 | -5.25 | 0/6 | 0.0192 |
| sigma=0, 1-min sampling | O5 | 23.58 | 28.57 | -4.99 | 0/6 | 0.0008 |

## Provenance

36 runs, all git_dirty = ['False']. Commits: one per run, resolved via git_commit_actual.
