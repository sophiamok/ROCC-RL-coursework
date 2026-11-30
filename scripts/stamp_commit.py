"""
Write the authoritative commit SHA into each run's config.json.

Run this AFTER the commit that contains a run's results and code. It resolves
``git_commit_actual`` for every run directory that does not already have one.

    python scripts/stamp_commit.py                    # stamp every unstamped run
    python scripts/stamp_commit.py --run fig4_online_seed1
    python scripts/stamp_commit.py --dry-run

How it resolves the true commit
-------------------------------
``git_commit`` in config.json is HEAD at the moment the script ran. Under the
Colab workflow the code was committed immediately afterwards, so the commit
that actually contains that code is the *child* of the recorded one on the
current branch. This script walks the first-parent history and takes that
child.

It refuses to guess when the chain is ambiguous: if the recorded commit has no
child on this branch, or more than one run maps to the same child, it reports
the conflict and stamps nothing for those runs. Ambiguity is a reason to check
by hand, not to write a plausible-looking SHA.

Once scripts/provenance.py's require_clean is in force, new runs commit the
code first, so git_commit is already correct and this script records
git_commit_actual == git_commit.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def first_parent_chain(repo, limit=200):
    """Commits on the current branch, oldest last."""
    out = subprocess.check_output(
        ['git', '-C', repo, 'log', '--first-parent', '--format=%H',
         '-n', str(limit)]).decode().split()
    return out


def child_of(chain, sha):
    """The commit whose parent is sha, on this branch. None if not found."""
    for i, c in enumerate(chain):
        if c.startswith(sha) and i > 0:
            return chain[i - 1]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', help='stamp only this run directory')
    ap.add_argument('--results', default=os.path.join(REPO, 'results', 'raw'))
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--force', action='store_true',
                    help='overwrite an existing git_commit_actual')
    args = ap.parse_args()

    chain = first_parent_chain(REPO)
    pattern = args.run if args.run else '*'
    paths = sorted(glob.glob(os.path.join(args.results, pattern, 'config.json')))
    if not paths:
        raise SystemExit('no config.json under {}'.format(args.results))

    resolved, skipped, exempt = {}, [], set()

    for path in paths:
        run_id = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            cfg = json.load(f)

        if cfg.get('git_commit_actual') and not args.force:
            skipped.append((run_id, 'already stamped'))
            continue

        recorded = cfg.get('git_commit')
        if not recorded or recorded == 'unknown':
            skipped.append((run_id, 'no git_commit recorded'))
            continue

        # Code committed before the run: HEAD was already correct, and no
        # inference is involved. Many clean runs can legitimately share one
        # commit, so these are exempt from the ambiguity check below.
        if cfg.get('git_dirty') is False:
            resolved[run_id] = (path, cfg, recorded, 'clean tree at run time')
            exempt.add(run_id)
            continue

        child = child_of(chain, recorded)
        if child is None:
            skipped.append((run_id, 'no child of {} on this branch'.format(recorded[:7])))
            continue
        resolved[run_id] = (path, cfg, child, 'child of {}'.format(recorded[:7]))

    # One commit must not be claimed by two runs *that were inferred*. Runs
    # with a clean tree recorded their own HEAD and are exempt.
    seen = {}
    for run_id, (_, _, sha, _) in list(resolved.items()):
        if run_id in exempt:
            continue
        seen.setdefault(sha, []).append(run_id)
    for sha, runs in seen.items():
        if len(runs) > 1:
            for r in runs:
                skipped.append((r, 'ambiguous: {} also maps to {}'.format(
                    sha[:7], ', '.join(x for x in runs if x != r))))
                resolved.pop(r, None)

    for run_id in sorted(resolved):
        path, cfg, sha, why = resolved[run_id]
        print('{:24s} {} -> {}  ({})'.format(
            run_id, (cfg.get('git_commit') or '')[:7], sha[:7], why))
        if not args.dry_run:
            cfg['git_commit_actual'] = sha
            with open(path, 'w') as f:
                json.dump(cfg, f, indent=2)

    for run_id, why in sorted(skipped):
        print('{:24s} SKIPPED: {}'.format(run_id, why), file=sys.stderr)

    if args.dry_run:
        print('\ndry run, nothing written')
    else:
        print('\nstamped {} run(s)'.format(len(resolved)))


if __name__ == '__main__':
    main()
