#!/usr/bin/env python3
"""Run several experiment commands in ONE python process (sbatch/mechanism/chain.sbatch).

Why: on a loaded /home NFS one python start costs 5-16 minutes before the first row (import torch 5.5 min, import
transformers 11 min: profile job 344568, 2026-12-09), and a campaign cell is many short runs. Here the imports are
paid once per job.

The commands file holds one command per line, `experiments/<script>.py <flags>`, split as a shell would split it;
a line ending in a backslash continues on the next. $NAME / ${NAME} are replaced from the environment (the wrapper
exports the staged data roots and OUT_BASE) and from the file's own `NAME=value` lines (upper-case names; the value
may use earlier names); a name that is not set stops the chain before anything runs. Blank lines and lines
starting with # are skipped. An argument with * ? or [ in it is a file pattern, expanded (sorted) when its command
is about to run, so a command can name the run dir an earlier command of the chain made
(`--kept-from $OUT_BASE/select/*/kept.csv`); a pattern that matches nothing fails its command.

A command runs as `python <script> <flags>` would: sys.argv is the command, the script is executed as __main__, and
what it prints is also appended to <its --output value>/runner-<job id>.log (the run_logged convention of
sbatch/lib/common.sh, whose two "[run_logged]" lines are printed too so that verify_submit.sh reads this log).
A failed command does not stop the ones after it; the exit status is 1 when any failed. A command that ran to its
end leaves <its --output value>/.chain_done, and a later chain over the same file skips it: resubmitting a cell
whose job hit its wall runs what is left (delete the marker to run a command again). DRY_RUN=1 prints the commands
and runs nothing.

--reuse-model: a backbone is loaded once and handed to every later command that asks for the same spec with the
same load arguments. Each command gets a fresh copy of the processor as it was loaded (a command may set the
processor's pixel bound), and before a model is handed out again its forward hooks are counted: a command that left
a hook behind costs the next one a fresh load. One model is held at a time.

Usage (from the tree root):
  python sbatch/lib/run_chain.py sbatch/mechanism/cells/c2_positions.txt --reuse-model
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import glob
import io
import os
import re
import runpy
import shlex
import sys
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Sequence, TextIO, Tuple

UNEXPANDED = re.compile(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?")     # a $NAME that os.path.expandvars left in place
ASSIGNMENT = re.compile(r"([A-Z_][A-Z0-9_]*)=(.*)$")            # a `NAME=value` line of a commands file
PATTERN_CHARACTERS = "*?["                                      # an argument holding one is a file pattern
DONE_MARKER = ".chain_done"                                     # left in a finished command's --output directory


class Tee(io.TextIOBase):
    """A text stream that writes to several streams."""

    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


@dataclass
class HeldModel:
    key: Tuple[Any, ...]
    runtime: Any                      # core.backbones.runtime.ModelRuntime as the loader returned it
    processor: Any                    # a copy of its processor, never handed out
    hooks: int                        # forward hooks on the model right after the load


def forward_hooks(model: Any) -> int:
    return sum(len(module._forward_hooks) + len(module._forward_pre_hooks) for module in model.modules())


def release_gpu() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class ModelCache:
    """core.backbones.base.load_runtime with a memory of one model (see the module docstring)."""

    def __init__(self, load: Callable[..., Any]) -> None:
        self.load = load
        self.held: Optional[HeldModel] = None

    def __call__(self, spec: Any, **load_arguments: Any) -> Any:
        key = (spec.name, spec.model_id, tuple(sorted((name, repr(value)) for name, value in load_arguments.items())))
        if self.held is not None and self.held.key == key:
            hooks = forward_hooks(self.held.runtime.model)
            if hooks == self.held.hooks:
                print(f"[run_chain] reusing the loaded {spec.name}", flush=True)
                return replace(self.held.runtime, processor=copy.deepcopy(self.held.processor))
            print(f"[run_chain] {spec.name} carries {hooks} forward hooks, {self.held.hooks} at load: loading afresh",
                  flush=True)
        self.held = None                                    # one model at a time: free the GPU before the next load
        release_gpu()
        runtime = self.load(spec, **load_arguments)
        self.held = HeldModel(key, runtime, copy.deepcopy(runtime.processor), forward_hooks(runtime.model))
        return runtime


def logical_lines(text: str) -> List[str]:
    """The file's lines with backslash continuations joined, without blank lines and # comments."""
    lines, pending = [], ""
    for line in text.splitlines():
        if not pending and (not line.strip() or line.lstrip().startswith("#")):
            continue
        if line.rstrip().endswith("\\"):
            pending += line.rstrip()[:-1]
            continue
        lines.append((pending + line).strip())
        pending = ""
    if pending:
        lines.append(pending.strip())
    return lines


def read_commands(path: Path) -> List[List[str]]:
    """The commands of the file, variables expanded; exits naming every variable that is not set."""
    if not path.is_file():
        raise SystemExit(f"no commands file {path}")
    commands, missing = [], set()
    for line in logical_lines(path.read_text()):
        expanded = os.path.expandvars(line)
        missing.update(UNEXPANDED.findall(expanded))
        assignment = ASSIGNMENT.match(expanded)
        if assignment:
            os.environ[assignment.group(1)] = assignment.group(2).strip()
        else:
            commands.append(shlex.split(expanded))
    if missing:
        raise SystemExit(f"{path}: not set in the environment: {' '.join(sorted(missing))}")
    if not commands:
        raise SystemExit(f"{path} holds no command")
    absent = sorted({command[0] for command in commands if not Path(command[0]).is_file()})
    if absent:
        raise SystemExit(f"{path}: no such scripts under {Path.cwd()}: {absent}")
    return commands


def expand_patterns(command: Sequence[str]) -> List[str]:
    """The command with every file pattern replaced by its sorted matches; raises when a pattern matches nothing."""
    expanded: List[str] = []
    for argument in command:
        if not any(character in argument for character in PATTERN_CHARACTERS):
            expanded.append(argument)
            continue
        matches = sorted(glob.glob(argument))
        if not matches:
            raise FileNotFoundError(f"no file matches {argument}")
        expanded += matches
    return expanded


def output_root(command: Sequence[str]) -> Optional[Path]:
    """The command's --output value: where its log goes, as run_logged would put it."""
    if "--output" in command[:-1]:
        return Path(command[command.index("--output") + 1])
    return None


@contextlib.contextmanager
def logged_to(root: Optional[Path]) -> Iterator[None]:
    """stdout and stderr also appended to <root>/runner-<job id>.log while the block runs."""
    if root is None:
        yield
        return
    root.mkdir(parents=True, exist_ok=True)
    with open(root / f"runner-{os.environ.get('SLURM_JOB_ID', 'local')}.log", "a") as log:
        both = Tee(sys.stdout, log)
        with contextlib.redirect_stdout(both), contextlib.redirect_stderr(both):
            yield


def run_command(command: Sequence[str]) -> bool:
    """True when the script ran to its end (SystemExit 0 / None counts)."""
    saved_argv, saved_path, saved_cwd = list(sys.argv), list(sys.path), os.getcwd()
    try:
        sys.argv = expand_patterns(command)
        if sys.argv != list(command):
            print(f"[run_chain] patterns expanded: {shlex.join(sys.argv)}", flush=True)
        runpy.run_path(command[0], run_name="__main__")
        return True
    except SystemExit as exit_request:
        if exit_request.code not in (0, None):
            print(f"[run_chain] exit: {exit_request.code}", flush=True)
        return exit_request.code in (0, None)
    except Exception:                                       # a failed cell must not stop the cells after it
        traceback.print_exc()
        return False
    finally:
        sys.argv[:], sys.path[:] = saved_argv, saved_path
        os.chdir(saved_cwd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commands", type=Path, help="file with one `experiments/<script>.py <flags>` per line")
    parser.add_argument("--reuse-model", action="store_true", help="load a backbone once for the commands sharing it")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    commands = read_commands(args.commands)
    dry_run = os.environ.get("DRY_RUN", "0") == "1"
    if args.reuse_model and not dry_run:
        sys.path.insert(0, str(Path.cwd()))
        from core.backbones import base as backbones_base

        backbones_base.load_runtime = ModelCache(backbones_base.load_runtime)
    failed: List[int] = []
    for number, command in enumerate(commands, start=1):
        root = output_root(command)
        print(f"=== {number}/{len(commands)}", flush=True)
        print(f"[run_logged] output_root={root}")
        print(f"[run_logged] cmd: python -u {shlex.join(command)}", flush=True)
        if dry_run:
            print("[DRY_RUN] not executing")
            continue
        if root is not None and (root / DONE_MARKER).is_file():
            print(f"[run_chain] skipped: {root / DONE_MARKER} says this command finished", flush=True)
            continue
        started = time.time()
        with logged_to(root):
            passed = run_command(command)
        release_gpu()
        print(f"--- {number}/{len(commands)} {command[0]}: {'ok' if passed else 'FAILED'} "
              f"in {time.time() - started:.0f}s", flush=True)
        if not passed:
            failed.append(number)
        elif root is not None:
            (root / DONE_MARKER).write_text(shlex.join(command) + "\n")
    print(f"CHAIN PASSED {len(commands) - len(failed)}/{len(commands)}  "
          f"FAILED: {' '.join(str(number) for number in failed) or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
