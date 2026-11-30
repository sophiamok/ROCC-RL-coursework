"""
Observation wrapper around ChemostatEnv for the observability-and-noise grid.

The agent is untouched. It calls ``get_state()`` and ``step()`` and asserts the
returned vector has length ``layer_sizes[0]``; everything the contribution needs
can be done by changing what those two methods return.

Observation sets
----------------
O2   [N1, N2]                       the paper's configuration, 2 channels
O2h  [N1, N2] at t, t-1, t-2        6 channels; history is free in any lab
O5   [N1, N2, C0, C1, C2]           5 channels; an oracle, not measurable

Measurement noise
-----------------
Multiplicative Gaussian on every observed channel, clipped at zero, because
fluorescence and OD error scale with signal. Corrupting only the populations
would hand O5 three clean channels for free.

Two invariants this module must preserve, or the grid's control condition stops
being comparable with the existing reproduction:

1. With ``obs_set='O2'``, ``sigma=0`` and no mask, ``get_state()`` and ``step()``
   return exactly what the bare env returns.
2. Noise is drawn from a private RandomState, never from ``np.random``. The
   agent's ``get_action`` draws from ``np.random`` on every step, so sharing the
   stream would change the agent's RNG consumption and break bit-identity with
   the sigma = 0 baseline.

Written for Python 3.7 (the TensorFlow 1.13.1 environment).
"""
import numpy as np

# env.S is laid out [N1, N2, C1, C2, C0]: populations, then the controlled
# auxotrophic nutrients, then the shared carbon source last.
S_INDEX = {'N1': 0, 'N2': 1, 'C1': 2, 'C2': 3, 'C0': 4}

OBS_SETS = {
    'O2':  ['N1', 'N2'],
    'O2h': ['N1', 'N2'],          # with history_length 3, applied below
    'O5':  ['N1', 'N2', 'C0', 'C1', 'C2'],
}

HISTORY_LENGTH = {'O2': 1, 'O2h': 3, 'O5': 1}

# Per-channel DIVISORS, chosen so every channel lands in roughly [0, 1].
# N ~ 2-3e4 in the env's units, C0 ~ 1 g/L, C1 and C2 ~ 0-0.1 g/L.
# The same scheme is applied in every condition, so it is not a confound.
#
# These are divisors, and the populations are divided by exactly the value the
# bare env uses, because ChemostatEnv.get_state does `np.array(Ns)/self.scaling`.
# Multiplying by 1e-5 instead differs in the last bit, and NFQ bootstraps: one
# ulp flips an argmax, which changes an action, which changes the trajectory.
# That is the same mechanism as the Intel/AMD divergence, and it would break
# bit-identity between this runner's control cell and run_fig2.py.
DEFAULT_SCALING = {'N1': 1e5, 'N2': 1e5, 'C0': 1.0, 'C1': 0.1, 'C2': 0.1}


def observation_size(obs_set):
    return len(OBS_SETS[obs_set]) * HISTORY_LENGTH[obs_set]


class GridEnv(object):
    """Delegates to a ChemostatEnv, controlling what the agent observes.

    Only ``get_state``, ``step`` and ``reset`` are overridden; anything else the
    agent or the runner touches passes straight through via ``__getattr__``.
    """

    def __init__(self, env, obs_set='O2', sigma=0.0, seed=0,
                 zero_mask=(), scaling=None, reward_source='true_state',
                 reward_fn=None):
        if obs_set not in OBS_SETS:
            raise ValueError('unknown observation set: {}'.format(obs_set))
        if reward_source == 'observed' and reward_fn is None:
            raise ValueError('reward_source="observed" needs reward_fn')

        self.env = env
        self.obs_set = obs_set
        self.channels = list(OBS_SETS[obs_set])
        self.history_length = HISTORY_LENGTH[obs_set]
        self.sigma = float(sigma)
        self.zero_mask = set(zero_mask)
        self.scaling = dict(DEFAULT_SCALING if scaling is None else scaling)
        self.reward_source = reward_source
        self.reward_fn = reward_fn

        # Private stream: never np.random, see the module docstring.
        self.noise_rng = np.random.RandomState(seed + 100003)

        self.true_states = []       # full env.S at each step
        self.observations = []      # what the agent actually saw
        self.actions = []
        self._history = None

    def __getattr__(self, name):
        # Only reached for attributes not set on the wrapper itself. The guard
        # stops infinite recursion if anything is looked up before self.env is
        # assigned, since __getattr__ would otherwise call itself for 'env'.
        if name == 'env':
            raise AttributeError(name)
        return getattr(self.env, name)

    # -- observation construction -------------------------------------------

    def _raw_channels(self):
        s = np.asarray(self.env.S, dtype=float)
        return np.array([s[S_INDEX[c]] for c in self.channels])

    def _observe_once(self):
        """One noisy, scaled, masked observation vector of the current state."""
        values = self._raw_channels()

        if self.sigma > 0:
            noise = self.noise_rng.normal(0.0, self.sigma, size=values.shape)
            values = np.clip(values * (1.0 + noise), 0.0, None)

        scaled = np.array([v / self.scaling[c]
                           for v, c in zip(values, self.channels)])

        if self.zero_mask:
            for i, c in enumerate(self.channels):
                if c in self.zero_mask:
                    scaled[i] = 0.0
        return scaled

    def _stacked(self, current):
        """Current observation followed by the previous history_length-1."""
        if self.history_length == 1:
            return current
        if self._history is None:
            # Episode start: no past yet, so repeat the current reading rather
            # than padding with zeros, which the agent would read as washout.
            self._history = [current.copy()
                             for _ in range(self.history_length - 1)]
        stacked = np.concatenate([current] + self._history)
        self._history = ([current.copy()] + self._history)[:self.history_length - 1]
        return stacked

    # -- the three methods the agent uses -----------------------------------

    def get_state(self):
        return self._stacked(self._observe_once())

    def step(self, action):
        self.actions.append(action)
        _, reward, done, info = self.env.step(action)

        true_state = np.asarray(self.env.S, dtype=float).copy()
        current = self._observe_once()
        observation = self._stacked(current)

        self.true_states.append(true_state)
        self.observations.append(observation.copy())

        if self.reward_source == 'observed':
            # Un-scale the population channels back to the env's units so the
            # reward function sees the same magnitudes it expects.
            pops = np.array([current[0] * self.scaling['N1'],
                             current[1] * self.scaling['N2']])
            reward, done = self.reward_fn(pops)

        return observation, reward, done, info

    def reset(self):
        self._history = None
        return self.env.reset()

    def clear_episode_log(self):
        self.true_states, self.observations, self.actions = [], [], []
