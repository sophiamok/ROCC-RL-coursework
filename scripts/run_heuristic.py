"""
Bang-bang threshold controller on the double-auxotroph chemostat.

The rule is the one the paper reports the agent converging to (Fig 2D): dose a
strain's nutrient while its population is below target, withhold it when above.
Four lines, no learning, no memory. It runs on the same observations, the same
four actions and the same sample-and-hold interval as the agent, which is what
makes it a fair baseline rather than a different experiment.

Two jobs:

1. **Parameter and reward sensitivity, no agent.** Holding the controller fixed
   isolates a parameter or reward change from learning variance, which a trained
   run cannot do. Used for the Table 1 yields check and for discrepancy #10.

2. **Non-RL baseline for the contribution.** With ``--sigma`` the controller
   reads noisy populations, so it can be swept across the same noise levels as
   the agent. It costs no training, so it runs on a denser grid.

Examples
--------
    python scripts/run_heuristic.py --params code   --reward as_coded
    python scripts/run_heuristic.py --params paper  --reward as_coded
    python scripts/run_heuristic.py --params code   --reward as_published
    python scripts/run_heuristic.py --sigma 0.05 --seed 1

Written for Python 3.7 (the TensorFlow 1.13.1 environment), but needs only
numpy, scipy and yaml, so it also runs under a modern interpreter.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import yaml

# The env calls yaml.load() with no Loader, which is an error in PyYAML >= 6.
_yaml_load = yaml.load
yaml.load = lambda stream, **kw: _yaml_load(stream, Loader=yaml.FullLoader)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'scripts'))
sys.path.insert(0, os.path.join(REPO, 'ROCC', 'chemostat_env'))
import provenance                                    # noqa: E402
from chemostat_envs import ChemostatEnv              # noqa: E402

PARAM_FILE  = os.path.join(REPO, 'ROCC', 'chemostat_env',
                           'parameter_files', 'double_aux.yaml')
ONE_MIN     = 0.016666666667          # hours; the env works in hours
TARGETS     = np.array([20000., 30000.])   # units of 1e6 cells/L
POP_SCALING = 100000
WASHOUT     = 1000                    # 1e9 cells/L, the code's terminal threshold

# Table 1 lists carbon yield 4.8e11 and auxotrophic yields 5.2e11 and 4.4e11.
# double_aux.yaml sets auxotrophic to 4.8/4.8 and carbon to 5.2/5.2, so the two
# roles are swapped and the second auxotrophic yield differs. See discrepancy #1.
PAPER_YIELDS = {'auxotrophic': [520000., 440000.], 'carbon': [480000., 480000.]}


def reward_as_coded(state):
    """reward_func.py as written: the errors are summed before scaling."""
    if np.any(state < WASHOUT):
        return -1.0, True
    se = np.sum(np.abs(state - TARGETS))
    return (1 - np.sum(se / TARGETS) / 2) / 10, False


def reward_as_published(state):
    """Eq in the paper: each strain's error scaled by its own target."""
    if np.any(state < WASHOUT):
        return -1.0, True
    err = np.abs(state - TARGETS) / TARGETS
    return (1 - (err[0] + err[1]) / 2) / 10, False


REWARDS = {'as_coded': reward_as_coded, 'as_published': reward_as_published}


def observe(true_state, sigma, rng):
    """Multiplicative Gaussian measurement noise, clipped at zero.

    Multiplicative because fluorescence and OD error scale with signal.
    sigma = 0 returns the true state untouched, so the run stays deterministic.
    """
    if sigma <= 0:
        return true_state
    noisy = true_state * (1.0 + rng.normal(0.0, sigma, size=true_state.shape))
    return np.clip(noisy, 0.0, None)


def choose_action(observed, hysteresis=0.0):
    """Dose strain i's nutrient while its population reads below target.

    action = 2*(N1 below) + 1*(N2 below), matching the env's action_to_Cin,
    which unravels the action index over [num_Cin_states] * num_controlled.

    hysteresis widens the switching point into a dead band of +/- that fraction
    of the target, holding the previous action inside it. 0 is the plain rule.
    """
    below = observed < TARGETS * (1.0 - hysteresis)
    above = observed > TARGETS * (1.0 + hysteresis)
    return below, above


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', choices=['code', 'paper'], default='code',
                    help='yields from double_aux.yaml, or from the paper Table 1')
    ap.add_argument('--reward', choices=sorted(REWARDS), default='as_coded')
    ap.add_argument('--sigma', type=float, default=0.0,
                    help='multiplicative measurement noise on the observed populations')
    ap.add_argument('--hysteresis', type=float, default=0.0,
                    help='dead band as a fraction of target; 0 is the plain threshold rule')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=288)
    ap.add_argument('--sampling-minutes', type=float, default=5.0)
    ap.add_argument('--run-id', default=None)
    ap.add_argument('--out', default=os.path.join(REPO, 'results', 'raw'))
    ap.add_argument('--allow-dirty', action='store_true',
                    help='run with uncommitted code; writes code.patch to the run directory')
    args = ap.parse_args()

    provenance.require_clean(REPO, allow_dirty=args.allow_dirty)

    run_id = args.run_id or 'heuristic_{}_{}_sig{:03d}{}_seed{}'.format(
        args.params, args.reward, int(round(args.sigma * 100)),
        '_hyst{:03d}'.format(int(round(args.hysteresis * 100))) if args.hysteresis else '',
        args.seed)
    out_dir = os.path.join(args.out, run_id)
    os.makedirs(out_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.RandomState(args.seed)

    reward_fn = REWARDS[args.reward]
    env = ChemostatEnv(PARAM_FILE, lambda s, a, n: reward_fn(s),
                       args.sampling_minutes * ONE_MIN, POP_SCALING)
    if args.params == 'paper':
        env.y  = np.array(PAPER_YIELDS['auxotrophic'], dtype=float)
        env.y0 = np.array(PAPER_YIELDS['carbon'], dtype=float)

    started = time.time()
    true_states, observed_states, actions, rewards = [], [], [], []
    prev_below = np.array([False, False])
    washed_out = False

    for _ in range(args.steps):
        true_state = np.array(env.S[:2], dtype=float)
        obs = observe(true_state, args.sigma, rng)

        below, above = choose_action(obs, args.hysteresis)
        # Inside the dead band, hold the previous decision.
        decision = np.where(below, True, np.where(above, False, prev_below))
        prev_below = decision
        action = 2 * int(decision[0]) + 1 * int(decision[1])

        env.step(action)

        next_true = np.array(env.S[:2], dtype=float)
        reward, done = reward_fn(next_true)

        true_states.append(next_true)
        observed_states.append(obs)
        actions.append(action)
        rewards.append(reward)
        if done:
            washed_out = True
            break

    elapsed = time.time() - started
    true_states = np.array(true_states)
    observed_states = np.array(observed_states)
    actions = np.array(actions)
    rewards = np.array(rewards)

    # Fraction of steps where each nutrient's valve changed state. A threshold
    # rule with no dead band chatters here as soon as noise crosses the target.
    bits = np.stack([(actions // 2) & 1, actions & 1], axis=1)
    switching = (np.abs(np.diff(bits, axis=0)).mean(axis=0)
                 if len(bits) > 1 else np.array([0.0, 0.0]))

    offsets = (true_states - TARGETS) / TARGETS * 100.0
    within5 = np.all(np.abs(offsets) <= 5.0, axis=1)

    metrics = {
        'return': float(rewards.sum()),
        'reward_per_step': float(rewards.mean()),
        'max_return': 0.1 * args.steps,
        'mean_populations_1e6': true_states.mean(axis=0).tolist(),
        'final_populations_1e6': true_states[-1].tolist(),
        'mean_offset_percent': offsets.mean(axis=0).tolist(),
        'mean_abs_offset_percent': float(np.abs(offsets).mean()),
        'action_switching_rate': switching.tolist(),
        'steps_within_5pc': int(within5.sum()),
        'fraction_within_5pc': float(within5.mean()),
        'time_to_target_steps': int(np.argmax(within5)) if within5.any() else None,
        'washed_out': washed_out,
        'steps_completed': int(len(rewards)),
    }

    config = {
        'run_id': run_id,
        'experiment': 'bang-bang threshold controller (the policy of Fig 2D)',
        'controller': 'threshold',
        'hysteresis': args.hysteresis,
        'parameter_set': args.params,
        'yields_auxotrophic': env.y.tolist(),
        'yields_carbon': env.y0.tolist(),
        'reward_implementation': args.reward,
        'noise': {'model': 'multiplicative_gaussian', 'sigma': args.sigma,
                  'applied_to': 'observed_populations', 'clip_at_zero': True,
                  'reward_source': 'true_state'},
        'seed': args.seed,
        'steps': args.steps,
        'sampling_minutes': args.sampling_minutes,
        'targets_1e6': TARGETS.tolist(),
        'param_file': os.path.relpath(PARAM_FILE, REPO),
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'seconds': round(elapsed, 2),
    }
    config.update(metrics)
    config.update(provenance.capture(REPO, out_dir, allow_dirty=args.allow_dirty))

    np.save(os.path.join(out_dir, 'true_states.npy'), true_states)
    np.save(os.path.join(out_dir, 'observed_states.npy'), observed_states)
    np.save(os.path.join(out_dir, 'actions.npy'), actions)
    np.save(os.path.join(out_dir, 'rewards.npy'), rewards)
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    print('\nwrote {}'.format(out_dir))
    print('return {:.3f} of {:.1f} max, {:.5f} per step'.format(
        metrics['return'], metrics['max_return'], metrics['reward_per_step']))
    print('mean populations {:.0f} / {:.0f}, offsets {:+.2f}% / {:+.2f}%'.format(
        metrics['mean_populations_1e6'][0], metrics['mean_populations_1e6'][1],
        metrics['mean_offset_percent'][0], metrics['mean_offset_percent'][1]))
    print('switching rate {:.3f} / {:.3f}, washout {}'.format(
        switching[0], switching[1], washed_out))


if __name__ == '__main__':
    main()
