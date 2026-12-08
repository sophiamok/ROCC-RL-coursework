"""
Analyse the observability x measurement-noise grid (results/raw/grid_*).

Reads every grid run, groups by cell (observation set, sigma, sampling interval),
and writes to results/analysis/:

    grid_runs.csv          one row per run, headline metrics
    grid_cells.csv         one row per cell, mean / SD / 95% CI
    grid_tests.md          H1, H2, H3 tests
    fig_learning_curves.(png|pdf)
    fig_final_performance.(png|pdf)

Primary metric (protocol amendment, 6 Dec): last-5 greedy return, the mean greedy
return over episodes 10-14, max 28.8. Final-episode return is reported alongside.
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

COLOURS = {'O2': '#257de0', 'O5': '#f47230', 'O2h': '#00b894'}   # validated categorical slots 1-3
OBS = ('O2', 'O2h', 'O5')
LABELS = {'O2': 'O2  (N1, N2)', 'O2h': 'O2h  (N1, N2 at t, t-1, t-2)',
          'O5': 'O5  (N1, N2, C0, C1, C2)'}
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def ablation_of(c):
    """'' for a main-grid run, else which ablation it belongs to."""
    if c['observation'].get('zero_mask'):
        return 'capacity'
    if c['noise'].get('reward_source', 'true_state') != 'true_state':
        return 'observed_reward'
    if c['env'].get('reward_implementation', 'as_coded') != 'as_coded':
        return 'as_published'
    return ''


def load_runs():
    runs = []
    for d in sorted(glob.glob(os.path.join(REPO, 'results', 'raw', 'grid_*'))):
        cfg_path = os.path.join(d, 'config.json')
        if not os.path.exists(cfg_path):
            continue
        c = json.load(open(cfg_path))
        own = np.load(os.path.join(d, 'returns_greedy.npy'))
        # Score every run on the main grid's footing: as-coded reward on the
        # true populations. Main-grid runs are identical either way (checked on
        # all 48 on 8 Dec); ablation runs need it.
        tp = os.path.join(d, 'returns_greedy_true.npy')
        g = np.load(tp) if os.path.exists(tp) else own
        runs.append(dict(
            run_id=c['run_id'], obs=c['observation']['set'],
            sigma=float(c['noise']['sigma']),
            ts=float(c['env']['sampling_minutes']),
            seed=int(c['seed']), curve=g, ablation=ablation_of(c),
            last5=float(g[-LAST_K:].mean()), final=float(g[-1]),
            own_last5=float(own[-LAST_K:].mean()),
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
    """Bang-bang return over one 288-step episode (reward per step x 288)."""
    h = None
    if ts == 5.0:
        h = HEURISTIC_TS5.get(round(sigma, 2))
    elif ts == 1.0:
        h = heuristic_ts1(sigma, override)
    return None if h is None else h * STEPS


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

    all_runs = load_runs()
    runs = [r for r in all_runs if not r['ablation']]
    abl = [r for r in all_runs if r['ablation']]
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
            for o in [o for o in OBS if get(o, s, t)]:
                x = np.array(get(o, s, t))
                lo, hi = boot_ci(x, rng)
                collapses = sum(r['worst_last5'] < 14.4 for r in runs
                                if r['obs'] == o and r['sigma'] == s and r['ts'] == t)
                w.writerow([o, s, t, len(x), round(x.mean(), 5), round(x.std(ddof=1), 5),
                            round(lo, 5), round(hi, 5),
                            round(np.mean(get(o, s, t, 'final')), 5), collapses,
                            round(np.mean(get(o, s, t, 'mean_abs_offset')), 2),
                            h, None if h is None else round(x.mean() - h, 5)])

    # ---------- hypothesis tests (protocol amendment, 6 Dec: paired by seed)
    def by_seed(o, sg, t, k='last5'):
        return {r['seed']: r[k] for r in runs if r['obs'] == o and r['sigma'] == sg and r['ts'] == t}

    def paired(sg, t, k='last5', x='O5', y='O2'):
        a, b = by_seed(x, sg, t, k), by_seed(y, sg, t, k)
        seeds = sorted(set(a) & set(b))
        return np.array(seeds), np.array([a[x] - b[x] for x in seeds])

    L = ['# Grid tests', '',
         'Primary metric: last-{} greedy return (mean over episodes 10-14, true state, max 28.8), '
         'one value per seed. Final-episode return is secondary. Following the 6 Dec protocol '
         'amendment, O5 - O2 differences are paired by seed, and bootstrap CIs resample seeds '
         '({} resamples). With n = 6, treat p-values as descriptive.'.format(LAST_K, N_BOOT), '']

    L += ['## Cell summary', '',
          '| cell | obs | last-5 mean +/- SD | final mean +/- SD | mean abs offset | bang-bang |',
          '|---|---|---|---|---|---|']
    for sg, t in cells:
        h = heuristic_for(sg, t, args.heuristic_ts1)
        for o in [o for o in OBS if get(o, sg, t)]:
            x, f, m = (np.array(get(o, sg, t, k)) for k in ('last5', 'final', 'mean_abs_offset'))
            L.append('| {} | {} | {:.2f} +/- {:.2f} | {:.2f} +/- {:.2f} | {:.1f}% | {} |'.format(
                cell_name(sg, t), o, x.mean(), x.std(ddof=1), f.mean(), f.std(ddof=1), m.mean(),
                '-' if h is None else '{:.2f}'.format(h)))
    L.append('')

    L += ['## H1 - O5 vs O2 at sigma = 0, by sampling interval', '',
          '| sampling | metric | O5 - O2 (paired) | 95% CI | O5 wins | paired t p | Wilcoxon p |',
          '|---|---|---|---|---|---|---|']
    for t in sorted({c[1] for c in cells if c[0] == 0.0}):
        for k in ('last5', 'final'):
            _, d = paired(0.0, t, k)
            lo, hi = boot_ci(d, rng)
            L.append('| {:g} min | {} | {:+.2f} | [{:+.2f}, {:+.2f}] | {}/{} | {:.3f} | {:.3f} |'.format(
                t, k, d.mean(), lo, hi, int((d > 0).sum()), len(d),
                stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue))
    L += ['', 'Spread across seeds (last-5 SD), O2 vs O5, Levene test:', '']
    for t in sorted({c[1] for c in cells if c[0] == 0.0}):
        a, b = np.array(get('O2', 0.0, t)), np.array(get('O5', 0.0, t))
        L.append('- {:g} min: O2 SD {:.2f}, O5 SD {:.2f}, Levene p = {:.3f}'.format(
            t, a.std(ddof=1), b.std(ddof=1), stats.levene(a, b).pvalue))
    L.append('')

    L += ['## H2 - interaction at 5-min sampling: (O5 - O2 at sigma 0.10) - (O5 - O2 at sigma 0)', '',
          'Supported if the 95% CI lies entirely below zero (protocol, 6 Dec).', '',
          '| metric | delta sigma=0 | delta sigma=0.10 | interaction | 95% CI | verdict |',
          '|---|---|---|---|---|---|']
    for k, lab, sign in (('last5', 'last-5 return', 1), ('final', 'final return', 1),
                         ('mean_abs_offset', 'mean abs offset % (lower is better)', -1)):
        s0, d0 = paired(0.0, 5.0, k)
        s1, d1 = paired(0.1, 5.0, k)
        if not len(d0) or not len(d1):
            continue
        common = sorted(set(s0) & set(s1))
        d0 = np.array([d0[list(s0).index(x)] for x in common])
        d1 = np.array([d1[list(s1).index(x)] for x in common])
        inter = d1 - d0
        lo, hi = boot_ci(inter, rng)
        supported = (hi < 0) if sign > 0 else (lo > 0)
        L.append('| {} | {:+.2f} | {:+.2f} | {:+.2f} | [{:+.2f}, {:+.2f}] | {} |'.format(
            lab, d0.mean(), d1.mean(), inter.mean(), lo, hi,
            'supported' if supported else 'not supported'))
    L.append('')

    if any(r['obs'] == 'O2h' for r in runs):
        L += ['## O2h - does population history help? (5-min sampling, paired by seed)', '',
              '| sigma | comparison | metric | difference | 95% CI | O2h wins | paired t p |',
              '|---|---|---|---|---|---|---|']
        for sg in sorted({c[0] for c in cells if c[1] == 5.0}):
            for y in ('O2', 'O5'):
                for k in ('last5', 'final', 'mean_abs_offset'):
                    _, d = paired(sg, 5.0, k, 'O2h', y)
                    if len(d) < 2:
                        continue
                    lo, hi = boot_ci(d, rng)
                    wins = int((d < 0).sum()) if k == 'mean_abs_offset' else int((d > 0).sum())
                    L.append('| {:g} | O2h - {} | {} | {:+.2f} | [{:+.2f}, {:+.2f}] | {}/{} | {:.3f} |'.format(
                        sg, y, k, d.mean(), lo, hi, wins, len(d), stats.ttest_1samp(d, 0).pvalue))
        L += ['', 'Spread across seeds (last-5 SD), Levene O2h vs O2:', '']
        for sg in sorted({c[0] for c in cells if c[1] == 5.0}):
            a, b = np.array(get('O2h', sg, 5.0)), np.array(get('O2', sg, 5.0))
            if len(a) > 1:
                L.append('- sigma {:g}: O2h SD {:.2f}, O2 SD {:.2f}, Levene p = {:.3f}'.format(
                    sg, a.std(ddof=1), b.std(ddof=1), stats.levene(a, b).pvalue))
        s0, d0 = paired(0.0, 5.0, 'last5', 'O2h', 'O2')
        s1, d1 = paired(0.1, 5.0, 'last5', 'O2h', 'O2')
        common = sorted(set(s0) & set(s1))
        if len(common) > 1:
            inter = np.array([d1[list(s1).index(x)] - d0[list(s0).index(x)] for x in common])
            lo, hi = boot_ci(inter, rng)
            L += ['', 'Noise interaction for history, last-5: (O2h - O2 at 0.10) - (O2h - O2 at 0) '
                  '= {:+.2f}, 95% CI [{:+.2f}, {:+.2f}].'.format(inter.mean(), lo, hi)]
        L.append('')

    L += ['## H3 - does NFQ beat the bang-bang rule? (matched sigma and sampling)', '',
          '| cell | obs | NFQ last-5 | bang-bang | NFQ - rule | seeds above | one-sample t p |',
          '|---|---|---|---|---|---|---|']
    for sg, t in cells:
        h = heuristic_for(sg, t, args.heuristic_ts1)
        if h is None:
            continue
        for o in [o for o in OBS if get(o, sg, t)]:
            x = np.array(get(o, sg, t))
            L.append('| {} | {} | {:.2f} | {:.2f} | {:+.2f} | {}/{} | {:.4f} |'.format(
                cell_name(sg, t), o, x.mean(), h, x.mean() - h, int((x > h).sum()), len(x),
                stats.ttest_1samp(x, h).pvalue))
    L.append('')

    if abl:
        def seedmap(rs, k):
            return {r['seed']: r[k] for r in rs}
        def main_cell(o, sg):
            return [r for r in runs if r['obs'] == o and r['sigma'] == sg and r['ts'] == 5.0]
        comps = [
            ('capacity', 'O5 masked vs O2 (sigma 0): does a bigger input layer alone change anything?', 'O2', 0.0),
            ('capacity', 'O5 masked vs O5 (sigma 0): what the nutrient information adds over the same network', 'O5', 0.0),
            ('observed_reward', 'O2 sigma 0.10, reward from noisy readings vs true state', 'O2', 0.10),
            ('as_published', 'O2 sigma 0, paper reward vs coded reward', 'O2', 0.0),
        ]
        L += ['## Ablations', '',
              'All scored with the as-coded reward on the true populations '
              '(returns_greedy_true.npy), so they sit on the main grid\'s scale. '
              'Paired by seed against the matching main-grid cell.', '',
              '| comparison | n | ablation last-5 | reference last-5 | difference | 95% CI | mean abs offset (abl. vs ref.) |',
              '|---|---|---|---|---|---|---|']
        for kind, label, ref_obs, sg in comps:
            a_runs = [r for r in abl if r['ablation'] == kind and r['sigma'] == sg]
            b_runs = main_cell(ref_obs, sg)
            a, b = seedmap(a_runs, 'last5'), seedmap(b_runs, 'last5')
            ao, bo = seedmap(a_runs, 'mean_abs_offset'), seedmap(b_runs, 'mean_abs_offset')
            common = sorted(set(a) & set(b))
            if not common:
                continue
            d = np.array([a[x] - b[x] for x in common])
            lo, hi = boot_ci(d, rng) if len(d) > 1 else (np.nan, np.nan)
            L.append('| {} | {} | {:.2f} | {:.2f} | {:+.2f} | [{:+.2f}, {:+.2f}] | {:.1f}% vs {:.1f}% |'.format(
                label, len(common), np.mean([a[x] for x in common]), np.mean([b[x] for x in common]),
                d.mean(), lo, hi, np.mean([ao[x] for x in common]), np.mean([bo[x] for x in common])))
        pub = [r for r in abl if r['ablation'] == 'as_published']
        if pub:
            L += ['', 'As-published runs on their own reward (what the agent optimised): last-5 {:.2f}; '
                  'bang-bang rule under the same reward 28.31.'.format(np.mean([r['own_last5'] for r in pub]))]
        L.append('')

    L += ['## Provenance', '',
          '{} main-grid runs and {} ablation runs, all git_dirty = {}. Commits: one per run, resolved via git_commit_actual.'.format(
              len(runs), len(abl), sorted({str(r['dirty']) for r in all_runs}))]
    open(os.path.join(args.out, 'grid_tests.md'), 'w').write('\n'.join(L) + '\n')

    # ---------- figure 1: learning curves
    ep = np.arange(1, len(runs[0]['curve']) + 1)
    fig, axes = plt.subplots(1, len(cells), figsize=(4.2 * len(cells), 3.6), sharey=True)
    for ax, (s, t) in zip(np.atleast_1d(axes), cells):
        for o in [o for o in OBS if get(o, s, t)]:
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
            ax.text(ep[0], h + 0.35, 'bang-bang rule', color=INK2, fontsize=8)
        ax.set_title(cell_name(s, t), fontsize=10, color=INK)
        ax.set_xlabel('training episode', fontsize=9, color=INK2)
        ax.set_ylim(0.0, 30.2)
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel('greedy return (max 28.8)', fontsize=9, color=INK2)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.text(0.5, -0.04, 'Thick line: mean of 6 seeds; band: ±1 SE; thin lines: individual seeds. '
             'Max return 28.8.', ha='center', fontsize=8, color=INK2)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(args.out, 'fig_learning_curves.' + ext), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------- figure 2: final performance per seed
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    xt, xl = [], []
    W = len(OBS) + 1
    seen = set()
    for i, (s, t) in enumerate(cells):
        present = [o for o in OBS if get(o, s, t)]
        for j, o in enumerate(present):
            x = np.array(get(o, s, t))
            xpos = i * W + j
            jit = (np.arange(len(x)) - (len(x) - 1) / 2) * 0.1
            ax.scatter(xpos + jit, x, s=36, color=COLOURS[o], edgecolor='white',
                       linewidth=1.2, zorder=3, label=None if o in seen else LABELS[o])
            seen.add(o)
            lo, hi = boot_ci(x, rng)
            ax.plot([xpos + 0.45] * 2, [lo, hi], color=INK, linewidth=1.5)
            ax.plot([xpos + 0.37, xpos + 0.53], [x.mean()] * 2, color=INK, linewidth=2)
        h = heuristic_for(s, t, args.heuristic_ts1)
        if h is not None:
            ax.plot([i * W - 0.4, i * W + len(present) - 0.4], [h, h], color=INK2, linestyle='--',
                    linewidth=1.2, label='bang-bang rule (matched)' if i == 0 else None)
        xt.append(i * W + (len(present) - 1) / 2 + 0.2)
        xl.append(cell_name(s, t).replace(', ', '\n'))
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=9, color=INK)
    ax.set_ylabel('last-{} greedy return'.format(LAST_K), fontsize=9, color=INK2)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc='lower left', ncol=4, bbox_to_anchor=(0, -0.30))
    fig.text(0.01, -0.08, 'Dots: seeds. Black tick and bar: mean and bootstrap 95% CI.',
             fontsize=8, color=INK2)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(args.out, 'fig_final_performance.' + ext), dpi=200, bbox_inches='tight')
    plt.close(fig)

    print(open(os.path.join(args.out, 'grid_tests.md')).read())


if __name__ == '__main__':
    main()
