"""
Re-plot the Fig 2 reproduction: training and greedy curves with interval estimates.

Reads results/raw/fig2_seed{0,1,2}_ep20 (run_fig2.py) and writes
results/analysis/fig2_reproduction.(png|pdf) plus fig2_reproduction.md.

Following Agarwal et al. (2021), "Deep RL at the edge of the statistical precipice",
NeurIPS: the point estimate is the interquartile mean (IQM) across runs and the band
is a 95% percentile bootstrap CI over runs (one task, so stratified = plain bootstrap).
With n = 3 the 25% trim removes nothing, so the IQM equals the mean; it is computed
the same way so the script stays right if more seeds are added. A bootstrap over 3 runs
has only 10 distinct resamples, so the band is coarse: read it as the spread of the
three runs, not as a precise CI.

    training curve : returns.npy       epsilon-greedy episode, what the paper plots
    greedy curve   : eval_returns.npy  epsilon = 0 after each training episode

    python scripts/plot_fig2.py
"""
import glob
import json
import os

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'results', 'analysis')
N_BOOT = 20000
MAX_RETURN = 28.8
PAPER = (27.400, 0.330)          # Treloar et al. 2020, Fig 2 final return, mean +/- SD
BANG_BANG = 0.09645 * 288        # run_heuristic.py, sigma 0, 5-min sampling, as coded

TRAIN, GREEDY, GREY = '#257de0', '#f47230', '#6b6b6b'
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def iqm(x, axis=0):
    return stats.trim_mean(x, 0.25, axis=axis)


def boot_band(curves, rng):
    """95% percentile bootstrap CI of the IQM, per episode, resampling runs."""
    n = curves.shape[0]
    idx = rng.randint(0, n, (N_BOOT, n))
    b = iqm(curves[idx], axis=1)                       # (N_BOOT, episodes)
    return np.percentile(b, [2.5, 97.5], axis=0)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.RandomState(0)
    dirs = sorted(glob.glob(os.path.join(REPO, 'results', 'raw', 'fig2_seed*_ep20')))
    dirs = [d for d in dirs if not d.endswith('_noeval')]
    cfgs = [json.load(open(os.path.join(d, 'config.json'))) for d in dirs]
    train = np.array([np.load(os.path.join(d, 'returns.npy')) for d in dirs])
    greedy = np.array([np.load(os.path.join(d, 'eval_returns.npy')) for d in dirs])
    n, E = train.shape
    ep = np.arange(1, E + 1)

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for curves, col, lab in ((train, TRAIN, 'training episode (epsilon-greedy)'),
                             (greedy, GREEDY, 'greedy evaluation (epsilon = 0)')):
        lo, hi = boot_band(curves, rng)
        for c in curves:
            ax.plot(ep, c, color=col, alpha=0.2, linewidth=1)
        ax.fill_between(ep, lo, hi, color=col, alpha=0.18, linewidth=0)
        ax.plot(ep, iqm(curves), color=col, linewidth=2, label=lab)

    ax.axhline(BANG_BANG, color=INK2, linestyle='--', linewidth=1.2)
    ax.text(1, BANG_BANG + 0.45, 'bang-bang rule {:.2f}'.format(BANG_BANG), color=INK2, fontsize=8)
    ax.errorbar([E + 0.6], [PAPER[0]], yerr=[PAPER[1]], fmt='o', color=INK, markersize=5,
                capsize=3, linewidth=1.3, label='paper, final return (mean +/- SD, n = 20)')

    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0.5, E + 1.3)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(0, 30.5)
    ax.set_xlabel('training episode', fontsize=9, color=INK2)
    ax.set_ylabel('return (max {:.1f})'.format(MAX_RETURN), fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.text(0.01, -0.08, 'Thick line: IQM of {} runs (equals the mean at n = 3). Band: 95% bootstrap CI '
             'over runs.\nThin lines: single runs. Seed 1 greedy episode 1 (-21.5) is below the axis.'.format(n),
             fontsize=7.5, color=INK2)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, 'fig2_reproduction.' + ext), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---------- summary table
    def row(name, x):
        lo, hi = np.percentile(iqm(x[rng.randint(0, len(x), (N_BOOT, len(x)))], axis=1), [2.5, 97.5])
        return '| {} | {:.3f} | {:.3f} | [{:.3f}, {:.3f}] | {} |'.format(
            name, iqm(x), x.std(ddof=1), lo, hi, ', '.join('{:.2f}'.format(v) for v in x))

    L = ['# Fig 2 reproduction', '',
         '{} runs: {}. Interval: 95% percentile bootstrap of the IQM over runs ({} resamples). '
         'With n = 3 the IQM equals the mean.'.format(n, ', '.join(c['run_id'] for c in cfgs), N_BOOT), '',
         '| quantity | IQM | SD | 95% CI | per run |', '|---|---|---|---|---|',
         row('final training return (paper\'s metric)', train[:, -1]),
         row('final greedy return', greedy[:, -1]),
         row('last-5 greedy return', greedy[:, -5:].mean(1)), '',
         'Paper: {:.3f} +/- {:.3f} (n = 20). Bang-bang rule: {:.2f}.'.format(PAPER[0], PAPER[1], BANG_BANG), '',
         'CPU: {}. git_dirty: {} (run_fig2.py predates the 30 Nov fix that stopped git_dirty counting each run\'s own output files).'.format(
             sorted({c.get('cpu') for c in cfgs}), sorted({str(c.get('git_dirty')) for c in cfgs}))]
    open(os.path.join(OUT, 'fig2_reproduction.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
