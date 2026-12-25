"""Build the Lean proofs with ``lake build`` and fail on compiler-reported gaps.

The check uses compiler output instead of a text search of the source:

1. ``lake build`` in ``lean/`` must exit 0 (every proof type-checks).
2. The build log must contain no "declaration uses sorry" warning (Lean quotes
   ``sorry`` with backticks or single quotes depending on the version).
3. ``#print axioms`` for each declaration in ``KEY_DECLARATIONS`` must not list
   ``sorryAx``, and every declaration must exist (a rename fails the check).

Usage::

    python scripts/check_lean_build.py [--lean-dir lean]
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

KEY_DECLARATIONS: tuple[str, ...] = (
    "LabShiftLean.duplicate_opId_rejected",
    "LabShiftLean.checkSchedule_ok_iff",
    "LabShiftLean.scheduleOK_implies_activeCount_le_poolCap",
    "LabShiftLean.sweepLinePoolOK_iff_activeCount_le",
    "LabShiftLean.assignPoolLanes_sound",
    "LabShiftLean.energeticPoolBound_le_makespan",
    "LabShiftLean.plantedWaitLink_ok",
)

SORRY_WARNING_RE = re.compile(r"declaration uses ['`]sorry['`]")
LEAN_ERROR_RE = re.compile(r"(^|\s)error:", re.MULTILINE)


def find_sorry_warnings(log: str) -> list[str]:
    """Return the build-log lines that report a ``sorry`` in a declaration."""
    return [line for line in log.splitlines() if SORRY_WARNING_RE.search(line)]


def axioms_report_problems(log: str, declarations: tuple[str, ...]) -> list[str]:
    """Return problems found in the ``#print axioms`` output for ``declarations``."""
    problems: list[str] = []
    if "sorryAx" in log:
        problems.append("a key declaration depends on sorryAx")
    if LEAN_ERROR_RE.search(log):
        problems.append("#print axioms reported an error (missing or renamed declaration?)")
    for decl in declarations:
        if f"'{decl}'" not in log:
            problems.append(f"no axioms report for {decl}")
    return problems


def _run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout + proc.stderr


def check(lean_dir: Path, declarations: tuple[str, ...] = KEY_DECLARATIONS) -> list[str]:
    """Build ``lean_dir`` and return a list of problems (empty when the check passes)."""
    if shutil.which("lake") is None:
        return ["'lake' not found on PATH; install elan first"]
    code, log = _run(["lake", "build"], lean_dir)
    print(log, end="")
    problems: list[str] = []
    if code != 0:
        problems.append(f"lake build exited with status {code}")
    problems.extend(f"sorry warning: {line.strip()}" for line in find_sorry_warnings(log))
    if problems:
        return problems

    probe = "import LabShiftLean\n" + "".join(f"#print axioms {d}\n" for d in declarations)
    with tempfile.TemporaryDirectory() as tmp:
        probe_path = Path(tmp) / "AxiomsProbe.lean"
        probe_path.write_text(probe, encoding="utf-8")
        code, ax_log = _run(["lake", "env", "lean", str(probe_path)], lean_dir)
    print(ax_log, end="")
    if code != 0:
        problems.append(f"#print axioms probe exited with status {code}")
    problems.extend(axioms_report_problems(ax_log, declarations))
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean-dir", type=Path, default=REPO_ROOT / "lean")
    args = parser.parse_args(argv)
    problems = check(args.lean_dir)
    for p in problems:
        print(f"FAIL: {p}", file=sys.stderr)
    if problems:
        return 1
    print("Lean build check passed: no errors, no sorry, key declarations axiom-clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
