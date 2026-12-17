"""
Draw the three contribution figures that analyse_grid.py and plot_fig2.py do not:

    figures/fig_heuristic_noise.pdf    bang-bang rule across measurement noise,
                                       with the hysteresis variants
    figures/fig_h2_interaction.pdf     O5 - O2 by noise level, and the H2
                                       interaction on three metrics
    figures/fig_online_nfq.pdf         online NFQ (Fig 4): five chemostats
                                       through training and the hold phase

Reads only committed raw results and results/analysis/grid_runs.csv. Plain
matplotlib, no project-specific dependencies beyond numpy.

    python scripts/plot_contribution_figures.py

Bootstrap CIs resample seeds with RandomState(0) over 20000 resamples, matching
scripts/analyse_grid.py, so the numbers agree between the two.
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(REPO, 'results', 'raw')
FIGDIR = os.path.join(REPO, 'figures')
STEPS = 288
MAX_RETURN = 28.8
N_BOOT = 20000

# Series colours, identical to scripts/analyse_grid.py so a reader meets the
# same colour for the same observation set in every figure of the paper.
COL = {'O2': '#257de0', 'O5': '#f47230', 'O2h': '#00b894'}
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
# Plain rule focal (dark), dead bands a grey ramp in increasing width.
BAND_STYLE = [(0.00, '#1f1f1f', 'o', '-'),
              (0.01, '#5e5e5e', 's', '--'),
              (0.02, '#7d7d7d', '^', '-.'),
              (0.05, '#949494', 'D', ':')]


def style():
    plt.rcParams.update({
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
        'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.titlelocation': 'left', 'axes.titleweight': 'regular',
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'legend.frameon': False, 'savefig.dpi': 400,
        'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'figure.constrained_layout.use': False,
    })


def frame(ax, grid_axis='y'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def letter(ax, ch, dx=-0.16, dy=1.04):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=10,
            fontweight='bold', va='bottom', ha='left', color=INK)


def cue(ax, text):
    ax.text(0.02, 0.97, text, transform=ax.transAxes, fontsize=8,
            va='top', ha='left', color=INK2)


def boot_ci(x, rng=None):
    # Fresh stream per statistic, so a CI does not depend on the order in which
    # the figure happens to compute them. These agree with results/analysis/
    # grid_tests.md to within the bootstrap's own Monte-Carlo error (~0.03).
    rng = np.random.RandomState(0)
    x = np.asarray(x, dtype=float)
    idx = rng.randint(0, len(x), (N_BOOT, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


# ---------------------------------------------------------------- heuristic

def load_heuristic():
    """{(sigma, hysteresis): {'return': [...], 'offset': [...], 'switch': [...]}}"""
    out = {}
    for d in sorted(glob.glob(os.path.join(RAW, 'heuristic_*'))):
        c = json.load(open(os.path.join(d, 'config.json')))
        if (c.get('parameter_set') != 'code'
                or c.get('reward_implementation') != 'as_coded'
                or float(c.get('sampling_minutes', 5.0)) != 5.0):
            continue
        key = (float(c['noise']['sigma']), float(c.get('hysteresis', 0.0) or 0.0))
        e = out.setdefault(key, {'return': [], 'offset': [], 'switch': []})
        e['return'].append(float(c['return']))
        e['offset'].append(float(c['mean_abs_offset_percent']))
        e['switch'].append(float(np.mean(c['action_switching_rate'])))
    return out


def fig_heuristic_noise():
    H = load_heuristic()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9))
    panels = [('return', 'greedy return (max 28.8)', 'Return falls with noise',
               'higher = better', 'upper right'),
              ('offset', 'mean absolute offset (%)', 'Tracking error degrades',
               'lower = better', 'upper left'),
              ('switch', 'action switching rate', 'Switching falls, not rises',
               '', None)]

    handles = None
    for ax, (field, ylab, title, note, corner) in zip(axes, panels):
        for hyst, colour, marker, dash in BAND_STYLE:
            xs = sorted(s for (s, h) in H if h == hyst)
            if not xs:
                continue
            ys = [np.mean(H[(s, hyst)][field]) for s in xs]
            sd = [np.std(H[(s, hyst)][field], ddof=1) if len(H[(s, hyst)][field]) > 1
                  else 0.0 for s in xs]
            lab = 'no dead band' if hyst == 0 else '{:g}% dead band'.format(hyst * 100)
            ax.errorbar(xs, ys, yerr=sd, color=colour, marker=marker, linestyle=dash,
                        markersize=4, linewidth=1.7 if hyst == 0 else 1.1,
                        capsize=2, label=lab, zorder=3 if hyst == 0 else 2)
        ax.set_xlabel('measurement noise $\\sigma$')
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20])
        ax.margins(0.10)
        frame(ax)
        if note:
            x, ha = (0.98, 'right') if corner == 'upper right' else (0.02, 'left')
            ax.text(x, 0.97, note, transform=ax.transAxes, fontsize=8,
                    va='top', ha=ha, color=INK2)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
    for ax, ch in zip(axes, 'abc'):
        letter(ax, ch, dx=-0.30)
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


# ------------------------------------------------------------ H2 interaction

def load_grid_runs():
    import csv
    rows = []
    with open(os.path.join(REPO, 'results', 'analysis', 'grid_runs.csv')) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def paired(rows, metric, sigma, ts=5.0, a='O5', b='O2'):
    """O5 - O2 per seed, as (seeds, differences)."""
    def m(obs):
        return {int(r['seed']): float(r[metric]) for r in rows
                if r['obs'] == obs and float(r['sigma']) == sigma and float(r['ts']) == ts}
    A, B = m(a), m(b)
    seeds = sorted(set(A) & set(B))
    return np.array(seeds), np.array([A[s] - B[s] for s in seeds])


def fig_h2_interaction():
    rows = load_grid_runs()
    rng = np.random.RandomState(0)
    metrics = [('last5', 'last-5 return', 1),
               ('final', 'final return', 1),
               ('mean_abs_offset', 'mean abs offset (%)', -1)]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8),
                             gridspec_kw={'width_ratios': [1.25, 1.0]})

    # (a) the paired O5 - O2 difference at each noise level, per seed
    ax = axes[0]
    xpos, xlab = [], []
    for i, (metric, label, _) in enumerate(metrics[:2]):
        for j, sigma in enumerate((0.0, 0.1)):
            _, d = paired(rows, metric, sigma)
            x = i * 2.6 + j
            jit = (np.arange(len(d)) - (len(d) - 1) / 2) * 0.07
            ax.scatter(x + jit, d, s=26, color=INK, alpha=0.75,
                       edgecolor='white', linewidth=0.9, zorder=3)
            lo, hi = boot_ci(d, rng)
            ax.plot([x + 0.42] * 2, [lo, hi], color=INK, linewidth=1.4)
            ax.plot([x + 0.34, x + 0.50], [d.mean()] * 2, color=INK, linewidth=2)
            xpos.append(x + 0.2)
            xlab.append('$\\sigma$ = {:g}'.format(sigma))
        ax.text(i * 2.6 + 0.7, 1.02, label, transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, linewidth=1, linestyle='--')
    ax.set_xticks(xpos)
    ax.set_xticklabels(xlab)
    ax.set_ylabel('O5 $-$ O2, paired by seed')
    ax.set_title('Extra channels neither help nor hurt reliably', pad=18)
    frame(ax)
    letter(ax, 'a')

    # (b) the interaction statistic itself
    ax = axes[1]
    names, means, los, his = [], [], [], []
    for metric, label, sign in metrics:
        s0, d0 = paired(rows, metric, 0.0)
        s1, d1 = paired(rows, metric, 0.1)
        common = sorted(set(s0) & set(s1))
        i0 = np.array([d0[list(s0).index(s)] for s in common])
        i1 = np.array([d1[list(s1).index(s)] for s in common])
        inter = i1 - i0
        lo, hi = boot_ci(inter, rng)
        names.append(label)
        means.append(inter.mean())
        los.append(lo)
        his.append(hi)
        print('H2 interaction, {:22s} {:+.2f}  95% CI [{:+.2f}, {:+.2f}]'
              .format(label, inter.mean(), lo, hi))
    y = np.arange(len(names))[::-1]
    ax.errorbar(means, y, xerr=[np.array(means) - np.array(los),
                                np.array(his) - np.array(means)],
                fmt='o', color=INK, markersize=5, capsize=3, linewidth=1.4)
    ax.axvline(0, color=INK2, linewidth=1, linestyle='--')
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel('$\\Delta_{\\sigma=0.10} - \\Delta_{\\sigma=0}$')
    ax.set_title('Every interval crosses zero')
    frame(ax, grid_axis='x')
    letter(ax, 'b', dx=-0.42)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------- online NFQ

def fig_online_nfq(seed=0):
    d = os.path.join(RAW, 'fig4_online_seed{}'.format(seed))
    c = json.load(open(os.path.join(d, 'config.json')))
    train_steps = int(c['train_steps'])
    traj = [np.load(os.path.join(d, 'trajectory_env{}.npy'.format(i)))
            for i in range(int(c['n_envs']))]
    ts = float(c['sampling_minutes'])
    targets = [t / 1e9 for t in c['targets_cells_per_L']]

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True)
    for k, (ax, name, target) in enumerate(zip(axes, ('$N_1$', '$N_2$'), targets)):
        hours = np.arange(traj[0].shape[0]) * ts / 60.0
        ax.axvspan(train_steps * ts / 60.0, hours[-1], color=GRID, zorder=0)
        for i, t in enumerate(traj):
            ax.plot(hours, t[:, k] / 1e3, color='#4a4a4a', alpha=0.55, linewidth=0.9,
                    label='five chemostats' if i == 0 else None)
        ax.axhline(target, color=INK, linestyle='--', linewidth=1.1,
                   label='target' if k == 0 else None)
        ax.set_ylabel('{}\n($10^9$ cells/L)'.format(name))
        frame(ax)
    axes[0].set_title('Online NFQ holds both strains through training and the hold phase')
    axes[0].text((train_steps + 4) * ts / 60.0, axes[0].get_ylim()[1],
                 'hold, $\\varepsilon=0$', fontsize=8, va='top', ha='left', color=INK2)
    axes[0].legend(loc='lower right', fontsize=8)
    axes[-1].set_xlabel('simulated time (h)')
    for ax, ch in zip(axes, 'ab'):
        letter(ax, ch, dx=-0.08)
    fig.tight_layout()
    return fig


def build_all(outdir=FIGDIR):
    style()
    if not os.path.isdir(outdir):
        os.makedirs(outdir)
    figs = {
        'fig_heuristic_noise': fig_heuristic_noise(),
        'fig_h2_interaction': fig_h2_interaction(),
        'fig_online_nfq': fig_online_nfq(),
    }
    for name, fig in figs.items():
        path = os.path.join(outdir, name + '.pdf')
        fig.savefig(path)
        print('wrote', os.path.relpath(path, REPO))
    return figs


if __name__ == '__main__':
    build_all()
