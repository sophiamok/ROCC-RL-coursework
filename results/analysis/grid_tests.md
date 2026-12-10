# Grid tests

Primary metric: last-5 greedy return (mean over episodes 10-14, true state, max 28.8), one value per seed. Final-episode return is secondary. Following the 6 Dec protocol amendment, O5 - O2 differences are paired by seed, and bootstrap CIs resample seeds (20000 resamples). With n = 6, treat p-values as descriptive.

## Cell summary

| cell | obs | last-5 mean +/- SD | final mean +/- SD | mean abs offset | bang-bang |
|---|---|---|---|---|---|
| sigma=0, 5-min sampling | O2 | 25.24 +/- 2.62 | 26.69 +/- 0.86 | 3.6% | 27.78 |
| sigma=0, 5-min sampling | O2h | 26.47 +/- 0.59 | 27.25 +/- 0.29 | 2.6% | 27.78 |
| sigma=0, 5-min sampling | O5 | 26.07 +/- 1.40 | 26.95 +/- 0.54 | 2.9% | 27.78 |
| sigma=0.1, 5-min sampling | O2 | 24.82 +/- 0.98 | 24.71 +/- 0.81 | 7.3% | 26.18 |
| sigma=0.1, 5-min sampling | O2h | 24.84 +/- 0.86 | 24.49 +/- 2.21 | 7.9% | 26.18 |
| sigma=0.1, 5-min sampling | O5 | 24.06 +/- 1.06 | 25.61 +/- 0.62 | 5.7% | 26.18 |
| sigma=0, 1-min sampling | O2 | 23.32 +/- 3.78 | 21.35 +/- 9.14 | 13.2% | 28.57 |
| sigma=0, 1-min sampling | O5 | 23.58 +/- 1.70 | 24.53 +/- 2.12 | 7.5% | 28.57 |

## H1 - O5 vs O2 at sigma = 0, by sampling interval

| sampling | metric | O5 - O2 (paired) | 95% CI | O5 wins | paired t p | Wilcoxon p |
|---|---|---|---|---|---|---|
| 1 min | last5 | +0.26 | [-2.22, +2.62] | 3/6 | 0.857 | 0.844 |
| 1 min | final | +3.18 | [-2.16, +11.06] | 3/6 | 0.443 | 0.688 |
| 5 min | last5 | +0.83 | [-0.64, +3.14] | 3/6 | 0.500 | 1.000 |
| 5 min | final | +0.26 | [-0.38, +0.93] | 4/6 | 0.516 | 0.562 |

Spread across seeds (last-5 SD), O2 vs O5, Levene test:

- 1 min: O2 SD 3.78, O5 SD 1.70, Levene p = 0.187
- 5 min: O2 SD 2.62, O5 SD 1.40, Levene p = 0.286

## H2 - interaction at 5-min sampling: (O5 - O2 at sigma 0.10) - (O5 - O2 at sigma 0)

Supported if the 95% CI lies entirely below zero (protocol, 6 Dec).

| metric | delta sigma=0 | delta sigma=0.10 | interaction | 95% CI | verdict |
|---|---|---|---|---|---|
| last-5 return | +0.83 | -0.76 | -1.60 | [-4.70, +0.77] | not supported |
| final return | +0.26 | +0.91 | +0.65 | [-0.60, +1.84] | not supported |
| mean abs offset % (lower is better) | -0.64 | -1.55 | -0.90 | [-3.15, +1.42] | not supported |

## O2h - does population history help? (5-min sampling, paired by seed)

| sigma | comparison | metric | difference | 95% CI | O2h wins | paired t p |
|---|---|---|---|---|---|---|
| 0 | O2h - O2 | last5 | +1.23 | [-0.61, +3.39] | 3/6 | 0.336 |
| 0 | O2h - O2 | final | +0.56 | [-0.23, +1.27] | 3/6 | 0.257 |
| 0 | O2h - O2 | mean_abs_offset | -0.96 | [-2.30, +0.39] | 4/6 | 0.273 |
| 0 | O2h - O5 | last5 | +0.40 | [-0.57, +1.59] | 2/6 | 0.557 |
| 0 | O2h - O5 | final | +0.30 | [-0.23, +0.78] | 5/6 | 0.338 |
| 0 | O2h - O5 | mean_abs_offset | -0.32 | [-1.09, +0.56] | 4/6 | 0.531 |
| 0.1 | O2h - O2 | last5 | +0.02 | [-0.88, +1.20] | 2/6 | 0.976 |
| 0.1 | O2h - O2 | final | -0.22 | [-2.18, +1.12] | 4/6 | 0.834 |
| 0.1 | O2h - O2 | mean_abs_offset | +0.59 | [-2.34, +4.54] | 4/6 | 0.781 |
| 0.1 | O2h - O5 | last5 | +0.78 | [-0.14, +1.60] | 4/6 | 0.179 |
| 0.1 | O2h - O5 | final | -1.12 | [-3.22, +0.42] | 3/6 | 0.330 |
| 0.1 | O2h - O5 | mean_abs_offset | +2.14 | [-0.93, +6.40] | 3/6 | 0.359 |

Spread across seeds (last-5 SD), Levene O2h vs O2:

- sigma 0: O2h SD 0.59, O2 SD 2.62, Levene p = 0.122
- sigma 0.1: O2h SD 0.86, O2 SD 0.98, Levene p = 0.996

Noise interaction for history, last-5: (O2h - O2 at 0.10) - (O2h - O2 at 0) = -1.21, 95% CI [-3.59, +1.06].

## H3 - does NFQ beat the bang-bang rule? (matched sigma and sampling)

| cell | obs | NFQ last-5 | bang-bang | NFQ - rule | seeds above | one-sample t p |
|---|---|---|---|---|---|---|
| sigma=0, 5-min sampling | O2 | 25.24 | 27.78 | -2.54 | 0/6 | 0.0635 |
| sigma=0, 5-min sampling | O2h | 26.47 | 27.78 | -1.31 | 0/6 | 0.0029 |
| sigma=0, 5-min sampling | O5 | 26.07 | 27.78 | -1.71 | 0/6 | 0.0307 |
| sigma=0.1, 5-min sampling | O2 | 24.82 | 26.18 | -1.35 | 0/6 | 0.0200 |
| sigma=0.1, 5-min sampling | O2h | 24.84 | 26.18 | -1.33 | 0/6 | 0.0124 |
| sigma=0.1, 5-min sampling | O5 | 24.06 | 26.18 | -2.12 | 0/6 | 0.0045 |
| sigma=0, 1-min sampling | O2 | 23.32 | 28.57 | -5.25 | 0/6 | 0.0192 |
| sigma=0, 1-min sampling | O5 | 23.58 | 28.57 | -4.99 | 0/6 | 0.0008 |

## Ablations

All scored with the as-coded reward on the true populations (returns_greedy_true.npy), so they sit on the main grid's scale. Paired by seed against the matching main-grid cell.

| comparison | n | ablation last-5 | reference last-5 | difference | 95% CI | mean abs offset (abl. vs ref.) |
|---|---|---|---|---|---|---|
| O5 masked vs O2 (sigma 0): does a bigger input layer alone change anything? | 3 | 25.25 | 23.81 | +1.43 | [-0.83, +5.29] | 3.5% vs 4.2% |
| O5 masked vs O5 (sigma 0): what the nutrient information adds over the same network | 3 | 25.25 | 25.63 | -0.38 | [-1.13, +0.39] | 3.5% vs 2.9% |
| O2 sigma 0.10, reward from noisy readings vs true state | 6 | 25.37 | 24.82 | +0.55 | [-0.09, +1.17] | 5.2% vs 7.3% |
| O2 sigma 0, paper reward vs coded reward | 3 | 23.99 | 23.81 | +0.18 | [-2.58, +2.88] | 8.0% vs 4.2% |

As-published runs on their own reward (what the agent optimised): last-5 26.50; bang-bang rule under the same reward 28.31.

## Provenance

48 main-grid runs and 12 ablation runs, all git_dirty = ['False', 'True']. Commits: one per run, resolved via git_commit_actual.
