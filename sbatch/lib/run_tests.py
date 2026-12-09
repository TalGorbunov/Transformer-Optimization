#!/usr/bin/env python3
"""Run several tests/test_*.py files in ONE python process (sbatch/tests.sbatch with ONE_PROCESS=1).

Why: a test job is I/O-bound, not CPU-bound. On a loaded /home NFS one python start (import torch + transformers
from .venv) costs 5-15 minutes; the 13-file suite used 2 minutes of CPU in 92 minutes of wall (job 344090,
2026-12-08). Here the third-party imports are paid once.

Each file still sees what a fresh `python tests/<stem>.py` would see of THIS repo: before a file runs, every module
that was not loaded from the python environment (.venv, the standard library) is dropped from sys.modules, and
sys.path / sys.argv / the working directory are put back afterwards (tests/test_fence.py, for one, puts legacy/
first on sys.path and imports ITS `experiments` package). The environment's modules stay loaded, so state held
inside torch or transformers is shared between files; the default per-file mode of sbatch/tests.sbatch remains the
reference when a result looks order-dependent.

A file passes when it runs to its end (SystemExit 0 / None counts) and prints the line "ALL OK" or "ok" — the rule
of sbatch/tests.sbatch. Output per file: "=== <stem>", the last TAIL_LINES lines it printed, then one summary line
"TESTS PASSED n/m  FAILED: ...". Exit status 1 when a file failed.

Usage (from the tree root; the tree is the working directory):
  python sbatch/lib/run_tests.py test_fence test_data
"""
from __future__ import annotations

import contextlib
import io
import os
import platform
import runpy
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType
from typing import List, Sequence, Tuple

TAIL_LINES = 40                       # lines of a file's output that are echoed (sbatch/tests.sbatch echoes 40)
PASS_LINES = ("ALL OK", "ok")         # a test file's own last word: a line starting "ALL OK", or the line "ok"
NOISE = ("NVML", "warnings.warn")     # lines sbatch/tests.sbatch filters out
ORPHAN = "<orphan namespace package>" # the location of a namespace package whose parent module is missing: dropped


def environment_roots() -> Tuple[str, ...]:
    """The directories the python environment lives in (.venv and the interpreter's own tree), as given and resolved."""
    roots = set()
    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        roots.update((os.path.abspath(prefix), os.path.realpath(prefix)))
    return tuple(root + os.sep for root in sorted(roots))


def module_locations(module: ModuleType) -> List[str]:
    """Where a module was loaded from: its file, or the directories of a namespace package; [] for a built-in.
    Strings only: one lstat per path component over a loaded NFS, for the thousands of modules transformers brings,
    cost ten minutes per test file (2026-12-09)."""
    origin = getattr(module, "__file__", None)
    if origin:
        return [os.path.abspath(origin)]
    try:
        return [os.path.abspath(entry) for entry in getattr(module, "__path__", [])]
    except Exception:                 # a namespace package recomputes its path through a parent that is gone
        return [ORPHAN]


def drop_project_modules(roots: Sequence[str]) -> None:
    """Forget every module that did not come from the python environment (the repo's packages, its tests, legacy
    code, editable installs): the next file imports them afresh, as a new process would."""
    doomed = []
    for name, module in list(sys.modules.items()):
        if name == "__main__":
            continue
        locations = module_locations(module)
        if locations and not all(location.startswith(tuple(roots)) for location in locations):
            doomed.append(name)
    for name in doomed:                # after the scan: a namespace package looks its parent up in sys.modules
        del sys.modules[name]


def run_file(tree: Path, stem: str, roots: Sequence[str]) -> Tuple[bool, List[str]]:
    """(passed, output lines) of tests/<stem>.py run as __main__ inside this process."""
    saved_path, saved_argv, saved_cwd = list(sys.path), list(sys.argv), os.getcwd()
    drop_project_modules(roots)
    script = tree / "tests" / f"{stem}.py"
    sys.argv = [str(script)]
    sys.path.insert(0, str(script.parent))               # what `python tests/<stem>.py` puts first
    captured = io.StringIO()
    finished = False
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            try:
                runpy.run_path(str(script), run_name="__main__")
                finished = True
            except SystemExit as exit_request:
                finished = exit_request.code in (0, None)
            except BaseException:                        # a failing test must not stop the other files
                traceback.print_exc()
    finally:
        sys.path[:], sys.argv[:] = saved_path, saved_argv
        os.chdir(saved_cwd)
    lines = [line for line in captured.getvalue().splitlines() if not any(word in line for word in NOISE)]
    said_ok = any(line.startswith(PASS_LINES[0]) or line == PASS_LINES[1] for line in lines)
    return finished and said_ok, lines


def cpu_model() -> str:
    """The node's CPU as /proc/cpuinfo names it: the run-dir goldens hold float digests that are equal only within
    one CPU family (n306-n313 agree; n322 differs in the last bit of captured states, 2026-12-09)."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main(stems: Sequence[str]) -> int:
    tree = Path.cwd().resolve()
    print(f"[run_tests] node {platform.node()}  cpu {cpu_model()}  tree {tree}", flush=True)
    if not stems:
        raise SystemExit("usage: run_tests.py <test stem> [<test stem> ...]   (run from the tree root)")
    missing = [stem for stem in stems if not (tree / "tests" / f"{stem}.py").is_file()]
    if missing:
        raise SystemExit(f"no such test files under {tree / 'tests'}: {missing}")
    failed = []
    roots = environment_roots()
    for stem in stems:
        started = time.time()
        print(f"=== {stem}", flush=True)
        passed, lines = run_file(tree, stem, roots)
        print("\n".join(lines[-TAIL_LINES:]))
        print(f"--- {stem}: {'passed' if passed else 'FAILED'} in {time.time() - started:.0f}s", flush=True)
        if not passed:
            failed.append(stem)
    print(f"TESTS PASSED {len(stems) - len(failed)}/{len(stems)}  FAILED: {' '.join(failed) or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
