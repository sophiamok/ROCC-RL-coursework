"""
Observability x measurement-noise grid for the coursework contribution.

One cell per invocation. The control condition is the paper's configuration:

    python scripts/run_grid.py --obs O2 --sigma 0 --seed 0

and is expected to reproduce run_fig2.py bit-identically at the same seed and
episode count, because at obs=O2 and sigma=0 the wrapper is a pass-through and
draws no random numbers. Verify that before trusting any other cell:

    python scripts/run_grid.py --obs O2 --sigma 0 --seed 0 --episodes 3
    python scripts/run_fig2.py --seed 0 --episodes 3
    # the two returns.npy must be identical

Hypotheses this grid tests (see the project notes, section 8):

  H1  at sigma = 0, O5 beats O2 below four-minute sampling, where S7 shows
      reward is not predictable from populations alone, and not at five minutes
  H2  any O5 advantage narrows or reverses as sigma rises, because each extra
      channel injects extra noise into the Q-network input
  H3  NFQ must exceed 0.09089 reward/step at sigma = 0.10 to beat the measured
      bang-bang threshold rule

Results are written after every episode, so a dropped Colab session costs the
run in flight rather than everything since the last save.
"""
import argparse
import json
import os
import platform
import random
import sys
import time

import numpy as np
import tensorflow as tf

from ROCC import ChemostatEnv, KerasFittedQAgent, reward_func

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'scripts'))
import provenance                                       # noqa: E402
import gridenv                                          # noqa: E402

PARAM_FILE  = os.path.join(REPO, 'ROCC', 'chemostat_env',
                           'parameter_files', 'double_aux.yaml')
ONE_MIN     = 0.016666666667
POP_SCALING = 100000
TARGETS     = np.array([20000., 30000.])    # units of 1e6 cells/L
WASHOUT     = 1000

# Measured bang-bang baseline, scripts/run_heuristic.py, 5 seeds per level.
HEURISTIC = {0.0: 0.09645, 0.02: 0.09517, 0.05: 0.09307,
             0.10: 0.09089, 0.20: 0.08714}


def reward_as_published(state):
    """The reward as written in the paper, for the discrepancy #10 ablation."""
    if np.any(state < WASHOUT):
        return -1.0, True
    err = np.abs(state - TARGETS) / TARGETS
    return (1 - (err[0] + err[1]) / 2) / 10, False


def cpu_model():
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or 'unknown'


def true_coded_return(true_states):
    """Greedy return re-scored with the as-coded reward on the TRUE populations.

    Under the reward ablations the agent's own return is on a different footing
    (noisy readings, or the paper's reward), so this puts every run on the main
    grid's scale. For a main-grid run it repeats the env's own sum in the same
    order, so it must equal returns_greedy exactly - a built-in check.
    """
    total = 0.0
    for s in true_states:
        r, done = reward_func(np.asarray(s, dtype=float)[0:2], None, None)
        total += r
        if done:
            break
    return total


def episode_metrics(true_states, actions):
    """The secondary metrics from section 8, computed on the TRUE state.

    Evaluating on the observation would mix control quality with measurement
    error, which is the thing the grid is trying to separate.
    """
    if len(true_states) == 0:
        return {}
    pops = np.array(true_states)[:, :2]
    offsets = (pops - TARGETS) / TARGETS * 100.0
    within5 = np.all(np.abs(offsets) <= 5.0, axis=1)

    acts = np.array(actions)
    bits = np.stack([(acts // 2) & 1, acts & 1], axis=1)
    switching = (np.abs(np.diff(bits, axis=0)).mean(axis=0).tolist()
                 if len(bits) > 1 else [0.0, 0.0])

    # The paper's Fig 3 metric: get_sum_squared_error sums absolute errors.
    scaled_abs_error = float(np.sum(np.abs(pops - TARGETS) / TARGETS))

    return {
        'mean_populations_1e6': pops.mean(axis=0).tolist(),
        'final_populations_1e6': pops[-1].tolist(),
        'mean_offset_percent': offsets.mean(axis=0).tolist(),
        'mean_abs_offset_percent': float(np.abs(offsets).mean()),
        'scaled_abs_error': scaled_abs_error,
        'action_switching_rate': switching,
        'fraction_within_5pc': float(within5.mean()),
        'time_to_target_steps': int(np.argmax(within5)) if within5.any() else None,
        'washed_out': bool((pops < WASHOUT).any()),
        'steps_completed': int(len(pops)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--obs', choices=sorted(gridenv.OBS_SETS), default='O2')
    ap.add_argument('--sigma', type=float, default=0.0)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--episodes', type=int, default=15)
    ap.add_argument('--sampling-minutes', type=float, default=5.0)
    ap.add_argument('--steps', type=int, default=288,
                    help='steps per episode, held constant across sampling '
                         'intervals so the training budget is matched')
    ap.add_argument('--reward-source', choices=['true_state', 'observed'],
                    default='true_state')
    ap.add_argument('--reward-impl', choices=['as_coded', 'as_published'],
                    default='as_coded')
    ap.add_argument('--zero-mask', default='',
                    help='comma-separated channels to zero, e.g. C0,C1,C2 for '
                         'the capacity control: O5 architecture, no extra info')
    ap.add_argument('--run-id', default=None)
    ap.add_argument('--out', default=os.path.join(REPO, 'results', 'raw'))
    ap.add_argument('--allow-dirty', action='store_true')
    args = ap.parse_args()

    provenance.require_clean(REPO, allow_dirty=args.allow_dirty)

    zero_mask = [c.strip() for c in args.zero_mask.split(',') if c.strip()]
    run_id = args.run_id or 'grid_{}_sig{:03d}{}{}{}{}_seed{}'.format(
        args.obs, int(round(args.sigma * 100)),
        '_mask' if zero_mask else '',
        '' if args.sampling_minutes == 5 else '_ts{:g}'.format(args.sampling_minutes),
        '' if args.reward_source == 'true_state' else '_obsrew',
        '' if args.reward_impl == 'as_coded' else '_pub',
        args.seed)
    out_dir = os.path.join(args.out, run_id)
    os.makedirs(out_dir, exist_ok=True)

    # Seed everything before anything is constructed. tf's graph-level seed is
    # set inside the agent, after clear_session().
    random.seed(args.seed)
    np.random.seed(args.seed)

    base_reward = reward_func if args.reward_impl == 'as_coded' else \
        (lambda s, a, n: reward_as_published(s))

    base_env = ChemostatEnv(PARAM_FILE, base_reward,
                            args.sampling_minutes * ONE_MIN, POP_SCALING)
    env = gridenv.GridEnv(
        base_env, obs_set=args.obs, sigma=args.sigma, seed=args.seed,
        zero_mask=zero_mask, reward_source=args.reward_source,
        reward_fn=(reward_as_published if args.reward_impl == 'as_published'
                   else (lambda s: reward_func(s, None, None))),
    )

    obs_size = gridenv.observation_size(args.obs)
    agent = KerasFittedQAgent(
        layer_sizes=[obs_size, 20, 20,
                     base_env.num_Cin_states ** base_env.num_controlled_species],
        seed=args.seed,
    )

    returns, eval_returns, eval_returns_true, explore_rates = [], [], [], []
    episode_seconds, eval_metrics = [], []
    eval_trajectory = None
    t_start = time.time()

    def save(final=False):
        np.save(os.path.join(out_dir, 'returns_train.npy'), np.array(returns))
        np.save(os.path.join(out_dir, 'returns_greedy.npy'), np.array(eval_returns))
        np.save(os.path.join(out_dir, 'returns_greedy_true.npy'), np.array(eval_returns_true))
        np.save(os.path.join(out_dir, 'explore_rates.npy'), np.array(explore_rates))
        np.save(os.path.join(out_dir, 'episode_seconds.npy'), np.array(episode_seconds))
        with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
            json.dump({'per_episode_greedy': eval_metrics,
                       'final_greedy': eval_metrics[-1] if eval_metrics else None,
                       'complete': final}, f, indent=2)

    for ep in range(args.episodes):
        t_ep = time.time()
        explore_rate = agent.get_rate(ep, 0, 1, args.episodes / 10)
        env.reset()
        env.clear_episode_log()
        _, ep_return = agent.run_episode(env, explore_rate, args.steps)
        episode_seconds.append(time.time() - t_ep)

        # Greedy evaluation. get_action draws from np.random at every step
        # whatever the explore rate, so the state is saved and restored; the
        # 4-episode --skip-eval test showed this leaves training untouched.
        rng_state = np.random.get_state()
        noise_state = env.noise_rng.get_state()
        n_values = len(agent.values)
        env.reset()
        env.clear_episode_log()
        eval_trajectory, eval_return = agent.run_episode(
            env, 0.0, args.steps, train=False, remember=False)
        m = episode_metrics(env.true_states, env.actions)
        true_return = true_coded_return(env.true_states)
        agent.values = agent.values[:n_values]
        np.random.set_state(rng_state)
        env.noise_rng.set_state(noise_state)

        returns.append(ep_return)
        eval_returns.append(eval_return)
        eval_returns_true.append(true_return)
        explore_rates.append(explore_rate)
        eval_metrics.append(m)

        print('episode {:3d}  explore {:.4f}  train {:8.3f}  greedy {:8.3f}  '
              'r/step {:.5f}  |off| {:5.2f}%  {:6.1f}s'.format(
                  ep, explore_rate, ep_return, eval_return,
                  eval_return / args.steps, m['mean_abs_offset_percent'],
                  episode_seconds[-1]), flush=True)
        save()

    total_seconds = time.time() - t_start

    np.save(os.path.join(out_dir, 'final_greedy_true_states.npy'),
            np.array(env.true_states))
    np.save(os.path.join(out_dir, 'final_greedy_observations.npy'),
            np.array(env.observations))
    np.save(os.path.join(out_dir, 'final_greedy_actions.npy'),
            np.array(env.actions))
    np.save(os.path.join(out_dir, 'final_greedy_trajectory.npy'),
            np.array(eval_trajectory))
    agent.save_network(out_dir)
    save(final=True)

    reward_per_step = eval_returns[-1] / args.steps
    ref = HEURISTIC.get(round(args.sigma, 2))

    config = {
        'run_id': run_id,
        'experiment': 'observability x measurement-noise grid',
        'observation': {
            'set': args.obs,
            'channels': env.channels,
            'history_length': env.history_length,
            'size': obs_size,
            'scaling': env.scaling,
            'zero_mask': zero_mask,
        },
        'noise': {
            'model': 'multiplicative_gaussian',
            'sigma': args.sigma,
            'applied_to': 'all_observed_channels',
            'clip_at_zero': True,
            'reward_source': args.reward_source,
            'active_during': ['train', 'eval'],
            'rng': 'private RandomState(seed + 100003), never np.random',
        },
        'env': {
            'param_file': os.path.relpath(PARAM_FILE, REPO),
            'reward_implementation': args.reward_impl,
            'sampling_minutes': args.sampling_minutes,
            'episode_length_steps': args.steps,
            'targets_1e6': TARGETS.tolist(),
        },
        'agent': {
            'algorithm': 'episodic_fitted_q',
            'episodes': args.episodes,
            'gamma': agent.gamma,
            'layer_sizes': agent.layer_sizes,
            'fitted_q_iterations': '4/5/10 by memory size, as upstream',
        },
        'seed': args.seed,
        'evaluation': {
            'protocol': ('greedy episode after each training episode, '
                         'train=False, remember=False, np.random and the noise '
                         'RNG both restored'),
            'evaluate_on': 'true_state',
        },
        'final_greedy_return': eval_returns[-1],
        'best_greedy_return': max(eval_returns),
        'mean_greedy_return_last5': float(np.mean(eval_returns[-5:])),
        'final_greedy_return_true_as_coded': eval_returns_true[-1],
        'mean_greedy_return_true_as_coded_last5': float(np.mean(eval_returns_true[-5:])),
        'final_train_return': returns[-1],
        'theoretical_max_return': round(args.steps * 0.1, 3),
        'reward_per_step': reward_per_step,
        'heuristic_reward_per_step_same_sigma': ref,
        'beats_heuristic': (None if ref is None else bool(reward_per_step > ref)),
        'total_seconds': round(total_seconds, 1),
        'mean_episode_seconds': round(float(np.mean(episode_seconds)), 1),
        'python': sys.version.split()[0],
        'tensorflow': tf.__version__,
        'numpy': np.__version__,
        'platform': platform.platform(),
        'cpu': cpu_model(),
        'cpu_count': os.cpu_count(),
    }
    config.update(eval_metrics[-1])
    config.update(provenance.capture(REPO, out_dir, allow_dirty=args.allow_dirty))

    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    print('\nwrote {}'.format(out_dir))
    print('final greedy {:.3f} of {:.1f} max, {:.5f} per step'.format(
        eval_returns[-1], config['theoretical_max_return'], reward_per_step))
    if ref is not None:
        print('bang-bang at sigma={:g}: {:.5f}  ->  NFQ {} the heuristic'.format(
            args.sigma, ref, 'BEATS' if reward_per_step > ref else 'does not beat'))
    print('{:.1f} min total'.format(total_seconds / 60))


if __name__ == '__main__':
    main()
