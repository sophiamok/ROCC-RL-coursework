"""
Generate configs/ from the per-run records in results/raw/.

The coursework brief asks for "a configuration file for every experiment reported
in the paper". Every run already writes a complete record to
results/raw/<run_id>/config.json, but those records mix inputs with outputs. This
script groups the runs by experimental condition and writes, for each condition,
the inputs alone: the runner, its arguments, the seeds, and the command that
reproduces it -- plus the run ids and resolved commits the condition produced, so
each config points back at its raw results.

    python scripts/make_configs.py

Writes configs/<config_id>.json and configs/MANIFEST.csv. Inputs only; nothing
here is a result.
"""
import csv
import datetime
import glob
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(REPO, 'results', 'raw')
OUT = os.path.join(REPO, 'configs')


def sig_tag(sigma):
    # sigma x 100, zero-padded to three digits, matching the run-id convention
    # used throughout results/raw (sigma 0.10 -> sig010).
    return 'sig{:03d}'.format(int(round(float(sigma) * 100)))


def commit_of(c):
    return (c.get('git_commit_actual') or c.get('git_commit') or '')[:7]


def grid_condition(c):
    obs = c['observation']['set']
    sigma = float(c['noise']['sigma'])
    ts = float(c['env']['sampling_minutes'])
    src = c['noise'].get('reward_source', 'true_state')
    impl = c['env'].get('reward_implementation', 'as_coded')
    mask = list(c['observation'].get('zero_mask') or [])

    parts = ['grid', obs, sig_tag(sigma)]
    if ts != 5.0:
        parts.append('ts{:g}'.format(ts))
    if mask:
        parts.append('mask')
    if src != 'true_state':
        parts.append('obsrew')
    if impl != 'as_coded':
        parts.append('pub')
    args = {
        '--obs': obs,
        '--sigma': '{:g}'.format(sigma),
        '--episodes': str(int(c['agent']['episodes'])),
        '--sampling-minutes': '{:g}'.format(ts),
        '--steps': str(int(c['env']['episode_length_steps'])),
        '--reward-source': src,
        '--reward-impl': impl,
    }
    if mask:
        args['--zero-mask'] = ','.join(mask)
    return '_'.join(parts), 'scripts/run_grid.py', args, c['experiment']


def heuristic_condition(c):
    sigma = float(c['noise']['sigma'])
    ts = float(c.get('sampling_minutes', 5.0))
    hyst = float(c.get('hysteresis', 0.0) or 0.0)
    params = c.get('parameter_set', 'code')
    reward = c.get('reward_implementation', 'as_coded')

    parts = ['heuristic', params, reward, sig_tag(sigma)]
    if hyst:
        parts.append('hyst{:03d}'.format(int(round(hyst * 100))))
    if ts != 5.0:
        parts.append('ts{:g}'.format(ts))
    args = {
        '--params': params,
        '--reward': reward,
        '--sigma': '{:g}'.format(sigma),
        '--hysteresis': '{:g}'.format(hyst),
        '--steps': str(int(c.get('steps', 288))),
        '--sampling-minutes': '{:g}'.format(ts),
    }
    return '_'.join(parts), 'scripts/run_heuristic.py', args, c['experiment']


def fig2_condition(c):
    args = {
        '--episodes': str(int(c['episodes'])),
        '--sampling-minutes': '{:g}'.format(float(c['sampling_minutes'])),
    }
    return 'fig2_reproduction_ep{}'.format(int(c['episodes'])), 'scripts/run_fig2.py', args, \
        'Figure 2 reproduction: episodic NFQ, greedy evaluation after each training episode'


def fig4_condition(c):
    args = {
        '--n-envs': str(int(c['n_envs'])),
        '--sampling-minutes': '{:g}'.format(float(c['sampling_minutes'])),
        '--train-minutes': str(int(c['train_minutes'])),
        '--hold-minutes': str(int(c['hold_minutes'])),
        '--update-every': str(int(c['update_every_steps'])),
    }
    return 'fig4_online_nfq', 'scripts/run_fig4.py', args, c['experiment']


def classify(c):
    rid = c.get('run_id', '')
    if rid.startswith('grid_'):
        return grid_condition(c)
    if rid.startswith('heuristic_'):
        return heuristic_condition(c)
    if rid.startswith('fig2_'):
        return fig2_condition(c)
    if rid.startswith('fig4_'):
        return fig4_condition(c)
    return None


def main():
    if not os.path.isdir(OUT):
        os.makedirs(OUT)

    conditions = {}
    skipped = []
    for path in sorted(glob.glob(os.path.join(RAW, '*', 'config.json'))):
        c = json.load(open(path))
        got = classify(c)
        if got is None:
            skipped.append(c.get('run_id', os.path.basename(os.path.dirname(path))))
            continue
        cid, runner, args, experiment = got
        entry = conditions.setdefault(cid, {
            'config_id': cid,
            'experiment': experiment,
            'runner': runner,
            'arguments': args,
            'seeds': [],
            'runs': [],
        })
        if entry['arguments'] != args:
            raise SystemExit('inconsistent arguments within condition ' + cid)
        entry['seeds'].append(int(c['seed']))
        entry['runs'].append({
            'run_id': c['run_id'],
            'seed': int(c['seed']),
            'commit': commit_of(c),
            'git_dirty': bool(c.get('git_dirty')),
            'cpu': c.get('cpu'),
        })

    stamp = datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
    for cid, entry in conditions.items():
        entry['seeds'] = sorted(entry['seeds'])
        entry['runs'] = sorted(entry['runs'], key=lambda r: r['seed'])
        flat = ' '.join('{} {}'.format(k, v) for k, v in sorted(entry['arguments'].items()))
        entry['command_template'] = 'python {} {} --seed {{seed}}'.format(entry['runner'], flat)
        entry['n_runs'] = len(entry['runs'])
        entry['generated_by'] = 'scripts/make_configs.py, from results/raw/*/config.json'
        entry['generated_utc'] = stamp
        entry['note'] = ('Inputs only. Results for these runs are in '
                         'results/raw/<run_id>/ and the aggregate in results/analysis/.')
        with open(os.path.join(OUT, cid + '.json'), 'w') as f:
            json.dump(entry, f, indent=2, sort_keys=True)
            f.write('\n')

    rows = []
    for cid, e in sorted(conditions.items()):
        rows.append({
            'config_id': cid,
            'runner': e['runner'],
            'n_runs': e['n_runs'],
            'seeds': ' '.join(str(s) for s in e['seeds']),
            'command_template': e['command_template'],
            'run_ids': ' '.join(r['run_id'] for r in e['runs']),
        })
    with open(os.path.join(OUT, 'MANIFEST.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print('{} conditions over {} runs'.format(len(conditions), sum(r['n_runs'] for r in rows)))
    for r in rows:
        print('  {:44s} {:2d} runs  seeds {}'.format(r['config_id'], r['n_runs'], r['seeds']))
    if skipped:
        print('unclassified runs:', skipped)


if __name__ == '__main__':
    main()
