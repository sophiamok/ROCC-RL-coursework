# ROCC — coursework fork

This is a fork of [ucl-cssb/ROCC](https://github.com/ucl-cssb/ROCC), used as the
baseline for BIOE70077 *Reinforcement Learning for Bioengineers*, Imperial College
London, 2026-27. See [`PROVENANCE.md`](PROVENANCE.md) for the source paper, the exact
upstream commit, the licence, and the paper-versus-code discrepancies found while
reading the two against each other.

Everything at tag `baseline-e749167` is the original authors' work, unchanged.
Everything below is mine.

## Changes in this fork

| Change | Files | Why |
|---|---|---|
| Seeding | `ROCC/fitted_Q_iteration/fitted_Q_agents.py`, run scripts | Upstream fixes no seeds, so runs are not reproducible. `tf.set_random_seed` has to go *inside* the agent: `initialise_network` calls `clear_session()`, which discards a graph-level seed set before it |
| Vectorised fitted-Q targets | `fitted_Q_agents.py` | Two batched forward passes replace 2N single-sample `predict` calls. Verified numerically identical, max abs diff 4.4e-16 |
| Greedy evaluation episode | `scripts/run_fig2.py` | One episode at ε = 0 after each training episode, with `train=False`, `remember=False` and the NumPy RNG state saved and restored. Measures the policy rather than the policy plus exploration noise. `--skip-eval` keeps the original behaviour |
| Fig 2 runner | `scripts/run_fig2.py` | Reproduction of Figure 2 with provenance capture and per-episode timing |
| Fig 4 runner | `scripts/run_fig4.py` | Reproduction of Figure 4 (Algorithm 3, online NFQ). Three fidelity fixes over the bundled `parallel_example.py`: exactly 288 steps rather than 290, the 310-minute hold phase at ε = 0 that Fig 4 and S5 show, and per-chemostat washout detection |
| Provenance capture | `scripts/provenance.py`, `scripts/stamp_commit.py` | See below |
| Colab environment | `scripts/colab_setup.ipynb` | Python 3.7 from conda-forge with TensorFlow 1.13.1 pinned. TF wheels at this version are AVX-compiled and have no arm64 build, so the code cannot run natively on Apple Silicon |

### Provenance capture

`config.json` originally recorded `git rev-parse HEAD` at run time. The Colab workflow
commits *after* the script exits, so the recorded SHA was the parent of the commit
containing the code that ran. The field looked valid, which is what made it dangerous.

- `scripts/provenance.py` — `require_clean()` refuses to start on a dirty tree, so the
  code is committed first and HEAD is correct by construction; `git_dirty: false` is then
  a positive confirmation rather than a hope. `capture()` writes the working-tree diff to
  `code.patch` under `--allow-dirty`, so commit plus patch reconstructs the exact code
  even when the workflow is not followed.
- `scripts/stamp_commit.py` — resolves `git_commit_actual` after the results commit. It
  refuses to guess when the chain is ambiguous.

The four runs that predate the fix have been stamped; their resolved SHAs match the
commits recorded in the project's run log.

## Acknowledgements

### Use of generative AI

I used **Claude** (Anthropic, https://claude.ai), models Opus 5 and Opus 5.5, throughout
this project: to work through the source paper and the coursework brief, to plan the
experimental design, to help write and debug the run scripts and the provenance tooling,
and to draft and revise written material. Specifically, `scripts/provenance.py` and
`scripts/stamp_commit.py` were written with Claude, and the provenance wiring in
`scripts/run_fig4.py` was modified with it; commits containing that work carry
`Co-Authored-By: Claude` trailers.

Agents, plugins and MCP servers used, as required by the coursework brief:

| Tool | Built by | Obtained from | Used for |
|---|---|---|---|
| Claude (Opus 5, Opus 5.5) | Anthropic | https://claude.ai | Paper comprehension, experimental design, code and debugging, drafting |
| Notion MCP server | Notion Labs | Claude.ai connector directory | Reading and editing my own project planning pages in Notion |
| GitHub integration (Claude Code remote) | Anthropic | Built into Claude | Reading this repository and committing the provenance fix |

No agent launched an experiment on my behalf. **Every reported result comes from a run I
performed myself, and every number in the paper is traceable to the raw results and logs
in this repository.** I confirm that the submitted work is my own.

### Collaboration

This project was carried out individually. I did not discuss it with other students, and
no part of the coursework task, experiments, analysis or written material was shared with
or taken from anyone else.

---

*Everything below this line is the upstream project's README, unchanged.*

## ROCC: Reinforcement learning for the Optimisation of Co-Cultures
An application to train reinforcement learning to control a chemostat containing multiple interacting populations of bacteria.


### Installation
To use the package within python scropts, `ROCC` must be in PYTHONPATH.

To add to PYTHONPATH on a bash system add the following to the ~/.bashrc file

```console
export PYTHONPATH="${PYTHONPATH}:<path to ROCC_master>"
```

### Dependencies
Standard python dependencies are required: `numpy`, `scipy`, `matplotlib`.`yaml` is required to parse parameter files.  `TensorFlow` is required). Instructions for installing 'TensorFlow' can be found here:
 https://www.tensorflow.org/install/
 NOTE: newer versions of tensorflow break some of the code, version 2.1.2 and lower should work

### User Instructions
Code files can be imported into scripts, ensure the ROCC directory is in PYTHONPATH and simply import ROCC. See examples.

To run examples found in ROCC_master/examples from the command line, e.g.:

```console
$ python double_aux_example.py 
```

The examples will automatically save some results in the directory:


Where train_trajectory.npy is the system trajectory under control of the trained agent, train_populations.png is a graph of the populations, train_returns.png is a graph of the return recieved in each episode.

Any .yaml parameter file can be defined. Examples of these for multiple two and three species systems are found in the chemostat_env/parameter_files directory. Training parameters are set in the top of the scripts.

The main classes are the fitted_Q_agents and chemostat_envs, see examples for how to use these:

### fitted_Q_iteration
The fitted_Q_agents.py file can be imported and used on any RL task.


### chemostat_env
Contains the environments used for RL on the bioreactor system. Can be imported and used with any control algorithm
