"""
Analyse the observability x measurement-noise grid (results/raw/grid_*).

Reads every grid run, groups by cell (observation set, sigma, sampling interval),
and writes to results/analysis/:

    grid_runs.csv          one row per run, headline metrics
    grid_cells.csv         one row per cell, mean / SD / 95% CI
    grid_tests.md          H1, H2, H3 tests
    fig_learning_curves.(png|pdf)
    fig_final_performance.(png|pdf)

Primary metric: mean greedy reward per step over the last five training episodes.
The single final episode is too fragile to use alone: several otherwise good
policies collapse for one episode (e.g. O2 sigma=0 ts1 seed 0 drops from 27.6 to
3.3 on its last episode).

Heuristic baselines are matched on sigma AND sampling interval. The 1-minute value
is not in HEURISTIC in run_grid.py, so configs of the ts1 runs carry the 5-minute
number in heuristic_reward_per_step_same_sigma. Pass it here with --heuristic-ts1,
or let the script read results/raw/heuristic_*_ts1_* if present.

    python scripts/analyse_grid.py
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = 288
MAX_PER_STEP = 0.1
LAST_K = 5
N_BOOT = 20000

# Measured bang-bang baseline, 5-minute sampling (scripts/run_heuristic.py).
HEURISTIC_TS5 = {0.0: 0.09645, 0.02: 0.09517, 0.05: 0.09307,
                 0.10: 0.09089, 0.20: 0.08714}

COLOURS = {'O2': '#257de0', 'O5': '#f47230'}       # validated categorical slots 1, 2
LABELS = {'O2': 'O2  (N1, N2)', 'O5': 'O5  (N1, N2, C0, C1, C2)'}
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def load_runs():
    runs = []
    for d in sorted(glob.glob(os.path.join(REPO, 'results', 'raw', 'grid_*'))):
        cfg_path = os.path.join(d, 'config.json')
        if not os.path.exists(cfg_path):
            continue
        c = json.load(open(cfg_path))
        g = np.load(os.path.join(d, 'returns_greedy.npy')) / STEPS
        runs.append(dict(
            run_id=c['run_id'], obs=c['observation']['set'],
            sigma=float(c['noise']['sigma']),
            ts=float(c['env']['sampling_minutes']),
            seed=int(c['seed']), curve=g,
            last5=float(g[-LAST_K:].mean()), final=float(g[-1]),
            worst_last5=float(g[-LAST_K:].min()),
            mean_abs_offset=float(c['mean_abs_offset_percent']),
            within_5pc=float(c['fraction_within_5pc']),
            washed_out=bool(c['washed_out']),
            commit=(c.get('git_commit_actual') or c.get('git_commit') or '')[:7],
            dirty=c.get('git_dirty')))
    return runs


def heuristic_ts1(sigma, override):
    if override is not None and sigma == 0.0:
        return override
    hits = []
    for d in glob.glob(os.path.join(REPO, 'results', 'raw', 'heuristic_*')):
        c = json.load(open(os.path.join(d, 'config.json')))
        if (float(c.get('sampling_minutes', 5)) == 1.0 and float(c.get('noise', {}).get('sigma', 0.0)) == sigma
                and not c.get('hysteresis') and c.get('reward_implementation') == 'as_coded'
                and c.get('parameter_set') == 'code'):
            hits.append(c['reward_per_step'])
    return float(np.mean(hits)) if hits else None


def heuristic_for(sigma, ts, override):
    if ts == 5.0:
        return HEURISTIC_TS5.get(round(sigma, 2))
    if ts == 1.0:
        return heuristic_ts1(sigma, override)
    return None


def boot_ci(x, rng, fn=np.mean):
    x = np.asarray(x)
    idx = rng.randint(0, len(x), (N_BOOT, len(x)))
    b = fn(x[idx], axis=1)
    return np.percentile(b, [2.5, 97.5])


def boot_diff(a, b, rng):
    a, b = np.asarray(a), np.asarray(b)
    ba = a[rng.randint(0, len(a), (N_BOOT, len(a)))].mean(1)
    bb = b[rng.randint(0, len(b), (N_BOOT, len(b)))].mean(1)
    d = ba - bb
    return np.percentile(d, [2.5, 97.5]), d


def hedges_g(a, b):
    a, b = np.asarray(a), np.asarray(b)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
    return d * (1 - 3 / (4 * (na + nb) - 9))


def cell_name(sigma, ts):
    return 'sigma={:g}, {:g}-min sampling'.format(sigma, ts)


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--heuristic-ts1', type=float, default=None,
                    help='bang-bang reward/step at sigma=0, 1-min sampling, if not in results/raw')
    ap.add_argument('--out', default=os.path.join(REPO, 'results', 'analysis'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.RandomState(0)

    runs = load_runs()
    cells = sorted({(r['sigma'], r['ts']) for r in runs}, key=lambda c: (-c[1], c[0]))
    get = lambda o, s, t, k='last5': [r[k] for r in runs
                                      if r['obs'] == o and r['sigma'] == s and r['ts'] == t]

    # ---------- per-run CSV
    keys = ['run_id', 'obs', 'sigma', 'ts', 'seed', 'last5', 'final', 'worst_last5',
            'mean_abs_offset', 'within_5pc', 'washed_out', 'commit', 'dirty']
    with open(os.path.join(args.out, 'grid_runs.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in runs:
            w.writerow([r[k] for k in keys])

    # ---------- per-cell CSV
    with open(os.path.join(args.out, 'grid_cells.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['obs', 'sigma', 'ts', 'n', 'last5_mean', 'last5_sd', 'ci_lo', 'ci_hi',
                    'final_mean', 'seeds_with_collapse_last5', 'mean_abs_offset', 'heuristic',
                    'gap_to_heuristic'])
        for s, t in cells:
            h = heuristic_for(s, t, args.heuristic_ts1)
            for o in ('O2', 'O5'):
                x = np.array(get(o, s, t))
                lo, hi = boot_ci(x, rng)
                collapses = sum(r['worst_last5'] < 0.05 for r in runs
                                if r['obs'] == o and r['sigma'] == s and r['ts'] == t)
                w.writerow([o, s, t, len(x), round(x.mean(), 5), round(x.std(ddof=1), 5),
                            round(lo, 5), round(hi, 5),
                            round(np.mean(get(o, s, t, 'final')), 5), collapses,
                            round(np.mean(get(o, s, t, 'mean_abs_offset')), 2),
                            h, None if h is None else round(x.mean() - h, 5)])

    # ---------- hypothesis tests
    L = ['# Grid tests', '',
         'Metric: mean greedy reward per step over the last {} episodes, one value per seed. '
         'Max 0.1. Unpaired: seeds share a number but not a network initialisation, because '
         'the input layer differs between O2 and O5. Welch t-test and Mann-Whitney U, two-sided; '
         'bootstrap 95% CI on the mean difference ({} resamples). With n = 6 per arm, '
         'treat p-values as descriptive.'.format(LAST_K, N_BOOT), '']

    L += ['## H1 - O5 vs O2 at sigma = 0, by sampling interval', '',
          '| sampling | O2 mean | O5 mean | O5 - O2 | 95% CI | Hedges g | Welch p | MWU p |',
          '|---|---|---|---|---|---|---|---|']
    for t in sorted({c[1] for c in cells if c[0] == 0.0}):
        a, b = np.array(get('O5', 0.0, t)), np.array(get('O2', 0.0, t))
        if not len(a) or not len(b):
            continue
        (lo, hi), _ = boot_diff(a, b, rng)
        L.append('| {:g} min | {:.4f} | {:.4f} | {:+.4f} | [{:+.4f}, {:+.4f}] | {:+.2f} | {:.3f} | {:.3f} |'.format(
            t, b.mean(), a.mean(), a.mean() - b.mean(), lo, hi, hedges_g(a, b),
            stats.ttest_ind(a, b, equal_var=False).pvalue,
            stats.mannwhitneyu(a, b, alternative='two-sided').pvalue))
    L.append('')

    L += ['## H2 - does the O5 - O2 gap shrink as sigma rises (5-min sampling)?', '',
          '| sigma | O5 - O2 | 95% CI |', '|---|---|---|']
    diffs = {}
    for s in sorted({c[0] for c in cells if c[1] == 5.0}):
        a, b = np.array(get('O5', s, 5.0)), np.array(get('O2', s, 5.0))
        (lo, hi), d = boot_diff(a, b, rng)
        diffs[s] = d
        L.append('| {:g} | {:+.4f} | [{:+.4f}, {:+.4f}] |'.format(s, a.mean() - b.mean(), lo, hi))
    if 0.0 in diffs and 0.1 in diffs:
        inter = diffs[0.1] - diffs[0.0]
        lo, hi = np.percentile(inter, [2.5, 97.5])
        L += ['', 'Interaction (gap at 0.1 minus gap at 0): {:+.4f}, 95% CI [{:+.4f}, {:+.4f}].'.format(
            inter.mean(), lo, hi)]
    L.append('')

    L += ['## H3 - does NFQ beat the bang-bang rule? (matched sigma and sampling)', '',
          '| cell | obs | NFQ mean | heuristic | NFQ - heuristic | seeds above | one-sample t p |',
          '|---|---|---|---|---|---|---|']
    for s, t in cells:
        h = heuristic_for(s, t, args.heuristic_ts1)
        if h is None:
            continue
        for o in ('O2', 'O5'):
            x = np.array(get(o, s, t))
            L.append('| {} | {} | {:.4f} | {:.5f} | {:+.4f} | {}/{} | {:.4f} |'.format(
                cell_name(s, t), o, x.mean(), h, x.mean() - h, int((x > h).sum()), len(x),
                stats.ttest_1samp(x, h).pvalue))
    L.append('')

    L += ['## Provenance', '',
          '{} runs, all git_dirty = {}. Commits: one per run, resolved via git_commit_actual.'.format(
              len(runs), sorted({str(r['dirty']) for r in runs}))]
    open(os.path.join(args.out, 'grid_tests.md'), 'w').write('\n'.join(L) + '\n')

    # ---------- figure 1: learning curves
    ep = np.arange(1, len(runs[0]['curve']) + 1)
    fig, axes = plt.subplots(1, len(cells), figsize=(4.2 * len(cells), 3.6), sharey=True)
    for ax, (s, t) in zip(np.atleast_1d(axes), cells):
        for o in ('O2', 'O5'):
            C = np.array([r['curve'] for r in runs
                          if r['obs'] == o and r['sigma'] == s and r['ts'] == t])
            for c in C:
                ax.plot(ep, c, color=COLOURS[o], alpha=0.18, linewidth=1)
            m, se = C.mean(0), C.std(0, ddof=1) / np.sqrt(len(C))
            ax.fill_between(ep, m - se, m + se, color=COLOURS[o], alpha=0.18, linewidth=0)
            ax.plot(ep, m, color=COLOURS[o], linewidth=2, label=LABELS[o])
        h = heuristic_for(s, t, args.heuristic_ts1)
        if h is not None:
            ax.axhline(h, color=INK2, linestyle='--', linewidth=1.2)
            ax.text(ep[0], h + 0.0012, 'bang-bang rule', color=INK2, fontsize=8)
        ax.set_title(cell_name(s, t), fontsize=10, color=INK)
        ax.set_xlabel('training episode', fontsize=9, color=INK2)
        ax.set_ylim(0.0, 0.105)
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel('greedy reward per step', fontsize=9, color=INK2)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.text(0.5, -0.04, 'Thick line: mean of 6 seeds; band: ±1 SE; thin lines: individual seeds. '
             'Max reward per step 0.1.', ha='center', fontsize=8, color=INK2)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(args.out, 'fig_learning_curves.' + ext), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------- figure 2: final performance per seed
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    xt, xl = [], []
    for i, (s, t) in enumerate(cells):
        for j, o in enumerate(('O2', 'O5')):
            x = np.array(get(o, s, t))
            xpos = i * 3 + j
            jit = (np.arange(len(x)) - (len(x) - 1) / 2) * 0.1
            ax.scatter(xpos + jit, x, s=36, color=COLOURS[o], edgecolor='white',
                       linewidth=1.2, zorder=3, label=LABELS[o] if i == 0 else None)
            lo, hi = boot_ci(x, rng)
            ax.plot([xpos + 0.45] * 2, [lo, hi], color=INK, linewidth=1.5)
            ax.plot([xpos + 0.37, xpos + 0.53], [x.mean()] * 2, color=INK, linewidth=2)
        h = heuristic_for(s, t, args.heuristic_ts1)
        if h is not None:
            ax.plot([i * 3 - 0.4, i * 3 + 1.6], [h, h], color=INK2, linestyle='--', linewidth=1.2,
                    label='bang-bang rule (matched)' if i == 0 else None)
        xt.append(i * 3 + 0.5)
        xl.append(cell_name(s, t).replace(', ', '\n'))
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=9, color=INK)
    ax.set_ylabel('reward per step, last {} episodes'.format(LAST_K), fontsize=9, color=INK2)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc='lower left', ncol=3, bbox_to_anchor=(0, -0.27))
    fig.text(0.01, -0.06, 'Dots: seeds. Black tick and bar: mean and bootstrap 95% CI.',
             fontsize=8, color=INK2)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(args.out, 'fig_final_performance.' + ext), dpi=200, bbox_inches='tight')
    plt.close(fig)

    print(open(os.path.join(args.out, 'grid_tests.md')).read())


if __name__ == '__main__':
    main()
