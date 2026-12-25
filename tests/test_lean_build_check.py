"""Tests for ``scripts/check_lean_build.py`` and the CI ``lean`` job."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"

_spec = importlib.util.spec_from_file_location(
    "check_lean_build", REPO_ROOT / "scripts" / "check_lean_build.py"
)
assert _spec is not None and _spec.loader is not None
check_lean_build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_lean_build)


def test_find_sorry_warnings_matches_both_quote_styles() -> None:
    log = (
        "✔ [1/4] Built Foo\n"
        "warning: LabShiftLean.lean:25:16: declaration uses `sorry`\n"
        "warning: ./LabShiftLean.lean:9:8: declaration uses 'sorry'\n"
        "warning: unused variable `sorryCount`\n"
        "Build completed successfully (4 jobs).\n"
    )
    hits = check_lean_build.find_sorry_warnings(log)
    assert len(hits) == 2
    assert check_lean_build.find_sorry_warnings("Build completed successfully.") == []


def test_axioms_report_problems_flags_sorry_missing_and_errors() -> None:
    decls = ("LabShiftLean.a", "LabShiftLean.b")
    clean = (
        "'LabShiftLean.a' depends on axioms: [propext, Quot.sound]\n"
        "'LabShiftLean.b' does not depend on any axioms\n"
    )
    assert check_lean_build.axioms_report_problems(clean, decls) == []
    with_sorry = clean.replace("[propext, Quot.sound]", "[propext, sorryAx]")
    assert check_lean_build.axioms_report_problems(with_sorry, decls)
    renamed = (
        "'LabShiftLean.a' depends on axioms: [propext]\n"
        "/tmp/AxiomsProbe.lean:3:15: error: unknown constant 'LabShiftLean.b'\n"
    )
    problems = check_lean_build.axioms_report_problems(renamed, decls)
    assert any("error" in p for p in problems)


def test_key_declarations_exist_in_lean_source() -> None:
    src = (LEAN_DIR / "LabShiftLean.lean").read_text(encoding="utf-8")
    for decl in check_lean_build.KEY_DECLARATIONS:
        short = decl.rsplit(".", 1)[-1]
        assert f"theorem {short}" in src or f"lemma {short}" in src, decl


def test_ci_workflow_builds_lean_proofs() -> None:
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "\n  lean:\n" in ci
    lean_job = ci.split("\n  lean:\n", 1)[1].split("\n  test-stdlib-only:", 1)[0]
    assert "lean/lean-toolchain" in lean_job
    assert "~/.elan" in lean_job
    assert "scripts/check_lean_build.py" in lean_job


@pytest.mark.skipif(shutil.which("lake") is None, reason="lake (elan) not installed")
def test_lake_build_check_passes_and_detects_broken_proof(tmp_path: Path) -> None:
    good = tmp_path / "good"
    shutil.copytree(LEAN_DIR, good, ignore=shutil.ignore_patterns(".lake", "lake-manifest.json"))
    assert check_lean_build.check(good) == []

    for name, replacement in (("trivial", ":= trivial"), ("sorry", ":= sorry")):
        bad = tmp_path / name
        shutil.copytree(good, bad, ignore=shutil.ignore_patterns(".lake"))
        lean_file = bad / "LabShiftLean.lean"
        src = lean_file.read_text(encoding="utf-8")
        target = "theorem firstViolation_nil : firstViolation [] = none := rfl"
        assert target in src
        lean_file.write_text(
            src.replace(target, target.replace(":= rfl", replacement)), encoding="utf-8"
        )
        assert check_lean_build.check(bad), f"broken proof ({name}) was not rejected"
