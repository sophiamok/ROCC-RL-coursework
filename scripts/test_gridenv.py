import sys, numpy as np, yaml
_o = yaml.load; yaml.load = lambda s, **k: _o(s, Loader=yaml.FullLoader)
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'ROCC/chemostat_env')
from chemostat_envs import ChemostatEnv
import gridenv

TARG = np.array([20000., 30000.]); ONE_MIN = 0.016666666667
def rf(state, a=None, n=None):
    if np.any(state < 1000): return -1.0, True
    se = np.sum(np.abs(state - TARG))
    return (1 - np.sum(se/TARG)/2)/10, False

def mk(): return ChemostatEnv('ROCC/chemostat_env/parameter_files/double_aux.yaml',
                              rf, 5*ONE_MIN, 1e5)
ACTIONS = [(i*7 + 3) % 4 for i in range(40)]

# 1. bare env reference
e = mk(); bare = [np.array(e.get_state())]
for a in ACTIONS:
    st, r, d, _ = e.step(a); bare.append(np.array(st))

# 2. wrapper, O2, sigma=0
e2 = gridenv.GridEnv(mk(), obs_set='O2', sigma=0.0, seed=0)
rng_before = np.random.get_state()[1].copy()
wrapped = [np.array(e2.get_state())]
for a in ACTIONS:
    st, r, d, _ = e2.step(a); wrapped.append(np.array(st))
rng_after = np.random.get_state()[1].copy()

print('O2/sigma=0 identical to bare env :', all(np.array_equal(x,y) for x,y in zip(bare,wrapped)))
print('max abs diff                     : %.3e' % max(np.abs(x-y).max() for x,y in zip(bare,wrapped)))
print('np.random untouched by wrapper   :', np.array_equal(rng_before, rng_after))

# 3. shapes
for obs in ('O2','O2h','O5'):
    w = gridenv.GridEnv(mk(), obs_set=obs, sigma=0.0, seed=0)
    s0 = w.get_state(); w.step(0); s1 = w.step(1)[0]
    print('%-4s size=%d  get_state%s  step%s  expected %d' % (
        obs, gridenv.observation_size(obs), s0.shape, s1.shape, gridenv.observation_size(obs)))

# 4. O2h history actually shifts
w = gridenv.GridEnv(mk(), obs_set='O2h', sigma=0.0, seed=0)
w.get_state()
a = w.step(0)[0]; b = w.step(0)[0]
print('O2h: b[2:4] == a[0:2] (history shift):', np.allclose(b[2:4], a[0:2]))

# 5. zero mask
w = gridenv.GridEnv(mk(), obs_set='O5', sigma=0.0, seed=0, zero_mask=['C0','C1','C2'])
s = w.get_state()
print('O5 masked: size %d, nutrient channels zero: %s' % (len(s), np.all(s[2:]==0)))

# 6. noise is reproducible per seed and differs across seeds
def noisy(seed):
    w = gridenv.GridEnv(mk(), obs_set='O2', sigma=0.1, seed=seed)
    w.get_state()
    return np.array([w.step(a)[0] for a in ACTIONS[:5]])
print('noise reproducible same seed     :', np.array_equal(noisy(1), noisy(1)))
print('noise differs across seeds       :', not np.array_equal(noisy(1), noisy(2)))

# 7. sigma=0 draws nothing from the private stream either
w = gridenv.GridEnv(mk(), obs_set='O2', sigma=0.0, seed=0)
st_before = w.noise_rng.get_state()[1].copy()
w.get_state(); [w.step(a) for a in ACTIONS[:5]]
print('sigma=0 draws no noise           :', np.array_equal(st_before, w.noise_rng.get_state()[1]))
