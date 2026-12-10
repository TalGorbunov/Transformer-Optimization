"""What the table, fit and figure scripts share: how a cell's newest run is chosen.

Standard library only, so a table script starts without importing torch (experiments/_common.py is the harness of
the scripts that load a model). Before 2026-12 curve_table.py, share_law_fit.py, ladder_table.py and unit_table.py
each carried their own copy of this rule.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional


def newest_run(cell: Path, holding: str, pattern: str = "*") -> Optional[Path]:
    """The newest run dir of a cell that holds the file `holding`, or None when no run has it.

    Run dirs are named by their start timestamp (CLAUDE.md, run conventions), so the newest is the last by name. A
    run dir without the file is a killed or failed attempt and is skipped. `pattern` says which children of the
    cell count as run dirs."""
    runs = sorted(child for child in cell.glob(pattern) if (child / holding).is_file())
    return runs[-1] if runs else None
