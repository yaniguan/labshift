"""Tests for sound structural pre-solve infeasibility screening."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import labshift.generator as generator_mod
from labshift import structural_infeasibilities
from labshift.checker import check_schedule
from labshift.cli import main
from labshift.generator import generate_instance, generate_planted_instance
from labshift.greedy import solve_greedy_repair
from labshift.models import Instance, Job, Operation, Schedule

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
HAS_ORTOOLS = importlib.util.find_spec("ortools") is not None


def _transit_case() -> Instance:
    return Instance(
        name="transit_gt_max_wait",
        capacities={"incubator": 1, "plate_reader": 1},
        transit_matrix={"incubator": {"plate_reader": 10}},
        jobs=(
            Job(
                "j1",
                (
                    Operation("incubate", "incubator", 5),
                    Operation("read", "plate_reader", 5, max_wait=4),
                ),
            ),
        ),
    )


def _zero_capacity_case() -> Instance:
    return Instance(
        name="zero_capacity",
        capacities={"liquid_handler": 1, "washer": 0},
        jobs=(
            Job(
                "j1",
                (
                    Operation("prep", "liquid_handler", 5),
                    Operation("wash", "washer", 5),
                ),
            ),
        ),
    )


def _zero_robot_arm_case() -> Instance:
    return Instance(
        name="zero_robot_arm",
        capacities={"liquid_handler": 1, "washer": 1, "robot_arm": 0},
        transit_matrix={"liquid_handler": {"washer": 3}},
        jobs=(
            Job(
                "j1",
                (
                    Operation("prep", "liquid_handler", 5),
                    Operation("wash", "washer", 5),
                ),
            ),
        ),
    )


def _deadline_case() -> Instance:
    # Chain: release 2 + 5 + max(min_wait 3, transfer 0) + 5 = 15 > deadline 14.
    return Instance(
        name="deadline_lt_chain",
        capacities={"liquid_handler": 1, "plate_reader": 1},
        jobs=(
            Job(
                "j1",
                (
                    Operation("prep", "liquid_handler", 5),
                    Operation("read", "plate_reader", 5, min_wait=3),
                ),
                release=2,
                deadline=14,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("factory", "kind", "op_index", "instrument"),
    [
        (_transit_case, "max_wait_lt_transit", 1, "plate_reader"),
        (_zero_capacity_case, "zero_capacity_instrument", 1, "washer"),
        (_zero_robot_arm_case, "zero_capacity_instrument", 1, "robot_arm"),
        (_deadline_case, "deadline_lt_chain", 1, None),
    ],
)
def test_reproduced_cases_flagged_and_unsolvable(factory, kind, op_index, instrument) -> None:
    inst = factory()
    flags = structural_infeasibilities(inst)
    assert [(v.kind, v.job_id, v.op_index, v.instrument) for v in flags] == [
        (kind, "j1", op_index, instrument)
    ]
    # The instance loads fine but no stdlib solver can produce a feasible schedule.
    assert not check_schedule(inst, solve_greedy_repair(inst)).feasible


def test_boundary_cases_are_not_flagged() -> None:
    tight = Instance(
        name="tight_but_feasible",
        capacities={"incubator": 1, "plate_reader": 1, "robot_arm": 1},
        transit_matrix={"incubator": {"plate_reader": 4}},
        jobs=(
            Job(
                "j1",
                (
                    Operation("incubate", "incubator", 5),
                    Operation("read", "plate_reader", 5, min_wait=2, max_wait=4),
                ),
                release=1,
                deadline=15,
            ),
        ),
    )
    assert structural_infeasibilities(tight) == []
    assert check_schedule(tight, solve_greedy_repair(tight)).feasible

    # Unused zero-capacity instruments and a zero-capacity robot_arm with no transfers are fine.
    idle = Instance(
        name="idle_zero_caps",
        capacities={"liquid_handler": 1, "washer": 0, "robot_arm": 0},
        jobs=(Job("j1", (Operation("prep", "liquid_handler", 3),)),),
    )
    assert structural_infeasibilities(idle) == []
    assert check_schedule(idle, solve_greedy_repair(idle)).feasible


def test_all_committed_benchmark_instances_pass() -> None:
    paths = sorted(BENCHMARKS_DIR.glob("*.json")) + sorted((BENCHMARKS_DIR / "planted").glob("*.json"))
    assert len(paths) == 50
    for path in paths:
        assert structural_infeasibilities(Instance.load_json(path)) == [], path.name


def test_soundness_against_planted_witnesses() -> None:
    checked = 0
    for wit_path in sorted((BENCHMARKS_DIR / "planted_witnesses").glob("*.schedule.json")):
        inst = Instance.load_json(BENCHMARKS_DIR / "planted" / wit_path.name.replace(".schedule", ""))
        if check_schedule(inst, Schedule.load_json(wit_path)).feasible:
            assert structural_infeasibilities(inst) == [], inst.name
            checked += 1
    for preset in ("small", "medium", "large", "hard"):
        for seed in range(10):
            inst, witness = generate_planted_instance(preset=preset, seed=7000 + seed)
            if check_schedule(inst, witness).feasible:
                assert structural_infeasibilities(inst) == [], inst.name
                checked += 1
    assert checked == 60


@pytest.mark.skipif(not HAS_ORTOOLS, reason="OR-Tools not installed")
def test_flagged_generator_instances_have_no_cpsat_solution() -> None:
    from labshift.cpsat import solve_cpsat

    for preset in ("small", "medium", "large", "hard"):
        for seed in range(10):
            inst = generate_instance(preset=preset, seed=seed)
            if structural_infeasibilities(inst):
                sched = solve_cpsat(inst, time_limit=5.0, num_workers=2)
                assert not (sched.ops and check_schedule(inst, sched).feasible), inst.name
    for factory in (_transit_case, _zero_capacity_case, _zero_robot_arm_case, _deadline_case):
        inst = factory()
        sched = solve_cpsat(inst, time_limit=5.0, num_workers=2)
        assert not (sched.ops and check_schedule(inst, sched).feasible), inst.name


def test_ensure_feasible_rejects_structurally_flagged_instances(monkeypatch) -> None:
    calls: list[str] = []

    def _fake_repair(instance: Instance) -> Schedule:
        calls.append(instance.name)
        return solve_greedy_repair(instance)

    monkeypatch.setattr(generator_mod, "solve_greedy_repair", _fake_repair)
    assert generator_mod._is_verified_feasible(_deadline_case()) is False
    assert calls == []  # rejected before any solver runs

    inst = generate_instance(preset="small", seed=3, ensure_feasible=True)
    assert structural_infeasibilities(inst) == []
    assert inst.to_dict() == generate_instance(preset="small", seed=3).to_dict()


def test_cli_strict_solve_and_bench(tmp_path, capsys) -> None:
    bad = tmp_path / "bad.json"
    _deadline_case().save_json(bad)

    assert main(["solve", str(bad), "--solver", "greedy_repair", "--strict"]) == 1
    out = capsys.readouterr().out
    assert "structurally infeasible" in out
    assert "[deadline_lt_chain]" in out

    # Deadline flags are irrelevant when deadlines are soft.
    out_path = tmp_path / "out" / "sched.json"
    rc = main(
        [
            "solve", str(bad), "--solver", "greedy_repair", "--strict",
            "--soft-deadlines", "--out", str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.exists()
    capsys.readouterr()

    # Without --strict the default path is unchanged.
    assert main(["solve", str(bad), "--solver", "greedy_repair"]) == 0
    assert "structurally infeasible" not in capsys.readouterr().out

    _zero_capacity_case().save_json(tmp_path / "zero.json")
    assert main(["bench", str(tmp_path), "--solver", "greedy", "--strict"]) == 1
    out = capsys.readouterr().out
    assert "[zero_capacity_instrument]" in out
    assert "[deadline_lt_chain]" in out

    good = tmp_path / "good"
    good.mkdir()
    generate_instance(preset="small", seed=1).save_json(good / "small_01.json")
    assert main(["bench", str(good), "--solver", "greedy", "--strict"]) == 0
