"""
Provenance capture for experiment runs.

The problem this solves
-----------------------
In the Colab workflow the notebook cell that commits runs *after* the
experiment script has exited. So at the moment the script reads
``git rev-parse HEAD`` the code being executed is not yet committed, and the
recorded SHA is the previous commit. The field looks valid, which is what
makes it dangerous: a marker who checks out the recorded commit gets
different code from the one that produced the result.

The fix has two halves.

1. ``require_clean`` makes the script refuse to start on a dirty tree. Commit
   the code first, then run. HEAD is then correct by construction, and
   ``git_dirty: false`` is a positive confirmation of that rather than a hope.

2. ``capture`` writes the working-tree diff to ``code.patch`` in the run
   directory whenever the tree is dirty (``--allow-dirty``). Commit plus patch
   reconstructs the exact code that ran, so provenance survives even when the
   workflow is not followed.

Written for Python 3.7 (the TensorFlow 1.13.1 environment), so no f-strings
with ``=`` and no walrus operator.
"""
import hashlib
import os
import subprocess


# Compiled bytecode is rewritten by the interpreter on import, so it is never
# evidence that the source changed. Some .pyc files are tracked in this fork's
# history, which would otherwise make every run look dirty before it starts.
IGNORE = [':(exclude)*.pyc', ':(exclude)*__pycache__*']


def _git(repo, *args):
    return subprocess.check_output(
        ['git', '-C', repo] + list(args),
        stderr=subprocess.DEVNULL,
    ).decode('utf-8', 'replace')


def commit(repo):
    """Current HEAD, or 'unknown' outside a git tree."""
    try:
        return _git(repo, 'rev-parse', 'HEAD').strip()
    except Exception:
        return 'unknown'


def dirty(repo):
    """True if tracked files are modified.

    Untracked files are ignored on purpose: this answers "was the code
    modified", not "did the script write output files". Counting untracked
    files makes the flag always True and therefore useless.
    """
    try:
        out = _git(repo, 'status', '--porcelain', '--untracked-files=no',
                   '--', *IGNORE)
        return bool(out.strip())
    except Exception:
        return None


def diff(repo):
    """Working-tree diff against HEAD, tracked files only. '' if clean."""
    try:
        return _git(repo, 'diff', 'HEAD', '--', *IGNORE)
    except Exception:
        return ''


def require_clean(repo, allow_dirty=False):
    """Refuse to start on a dirty tree unless explicitly allowed.

    Called before any training so a bad-provenance run is caught in seconds
    rather than after forty minutes of compute.
    """
    if dirty(repo) and not allow_dirty:
        try:
            changed = _git(repo, 'status', '--porcelain', '--untracked-files=no',
                           '--', *IGNORE)
        except Exception:
            changed = ''
        # Also to stdout: a subprocess's stderr is easy to lose in a notebook.
        print('REFUSING TO RUN: uncommitted changes to tracked files.\n'
              + changed, flush=True)
        raise SystemExit(
            '\n'
            'REFUSING TO RUN: uncommitted changes to tracked files.\n'
            '\n'
            'The commit recorded in config.json would be the commit BEFORE the\n'
            'code that is about to run, which is silently wrong provenance.\n'
            '\n'
            'Modified:\n'
            '{}\n'
            'Commit the code first, then run:\n'
            '\n'
            '    git -C {} add -u && git -C {} commit -m "<what changed>"\n'
            '\n'
            'Commit results separately, after the run.\n'
            'To override and capture a patch instead, pass --allow-dirty.\n'.format(
                changed, repo, repo)
        )


def capture(repo, out_dir, allow_dirty=False):
    """Collect provenance for one run and write code.patch if needed.

    Returns a dict to merge into config.json.
    """
    is_dirty = dirty(repo)
    record = {
        'git_commit': commit(repo),
        'git_dirty': is_dirty,
        'git_branch': branch(repo),
        'git_patch_file': None,
        'git_patch_sha256': None,
        'git_commit_actual': None,
        'provenance_note': (
            'git_commit is HEAD at run time. The Colab workflow commits after '
            'the script exits, so if the code was not committed first this is '
            'the parent of the commit containing the code that ran. '
            'git_commit_actual, written by scripts/stamp_commit.py after the '
            'results commit, is authoritative when present.'
        ),
    }

    if is_dirty and allow_dirty:
        patch = diff(repo)
        if patch:
            path = os.path.join(out_dir, 'code.patch')
            with open(path, 'w') as f:
                f.write(patch)
            record['git_patch_file'] = 'code.patch'
            record['git_patch_sha256'] = hashlib.sha256(
                patch.encode('utf-8')).hexdigest()

    return record


def branch(repo):
    try:
        return _git(repo, 'rev-parse', '--abbrev-ref', 'HEAD').strip()
    except Exception:
        return 'unknown'
