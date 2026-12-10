"""Tests for shared-condition batching constraints (``labshift.batching``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from labshift.batching import (
    BatchingSpec,
    assign_batch_slots,
    batched_instance_to_dict,
    batching_spec_from_dict,
    check_batched_schedule,
    check_batching,
    generate_batched_planted_instance,
    load_batched_instance,
    solve_greedy_batching,
    solve_sequential,
)
from labshift.checker import check_schedule
from labshift.models import Instance, Job, Operation, Schedule, ScheduledOp

REPO_ROOT = Path(__file__).resolve().parents[1]
SUITE_DIR = REPO_ROOT / "benchmarks" / "batched_planted"
WITNESS_DIR = REPO_ROOT / "benchmarks" / "batched_planted_witnesses"


def _sched(name: str, rows: list[tuple[str, int, str, int, int]]) -> Schedule:
    return Schedule(name, "test", tuple(ScheduledOp(j, i, inst, s, e) for j, i, inst, s, e in rows))


def _two_plate_case() -> tuple[Instance, BatchingSpec]:
    """One chamber holding two plates; A and B share a condition, C does not."""
    inst = Instance(
        name="incub",
        capacities={"incubator": 2},
        jobs=(
            Job("A", (Operation("inc", "incubator", 10),)),
            Job("B", (Operation("inc", "incubator", 10),)),
            Job("C", (Operation("inc", "incubator", 10),)),
        ),
    )
    spec = BatchingSpec(
        batch_capacity={"incubator": 2},
        condition_keys={("A", 0): "37C", ("B", 0): "37C", ("C", 0): "30C"},
    )
    spec.validate(inst)
    return inst, spec


def test_check_batching_flags_mixed_conditions_and_unsynced_starts() -> None:
    inst, spec = _two_plate_case()
    ok = _sched("incub", [("A", 0, "incubator", 0, 10), ("B", 0, "incubator", 0, 10),
                          ("C", 0, "incubator", 10, 20)])
    assert check_batching(inst, spec, ok) == []
    assert check_batched_schedule(inst, spec, ok).feasible

    mixed = _sched("incub", [("A", 0, "incubator", 0, 10), ("C", 0, "incubator", 0, 10),
                             ("B", 0, "incubator", 10, 20)])
    # Plain capacity check passes (2 plates <= 2 slots) but the chamber is shared by two keys.
    assert check_schedule(inst, mixed).feasible
    viols = check_batching(inst, spec, mixed)
    assert len(viols) == 1 and viols[0].kind == "batching"

    staggered = _sched("incub", [("A", 0, "incubator", 0, 10), ("B", 0, "incubator", 3, 13),
                                 ("C", 0, "incubator", 13, 23)])
    assert check_schedule(inst, staggered).feasible
    assert len(check_batching(inst, spec, staggered)) == 1


def test_spec_roundtrip_and_validation() -> None:
    inst, spec = _two_plate_case()
    data = batched_instance_to_dict(inst, spec)
    assert data["batching"] == {"incubator": {"batch_capacity": 2}}
    # The extension is ignored by the plain loader, so tagged files load everywhere.
    assert Instance.from_dict(json.loads(json.dumps(data))).to_dict() == inst.to_dict()
    back = batching_spec_from_dict(data)
    assert back == spec

    with pytest.raises(ValueError):
        BatchingSpec(batch_capacity={"incubator": 3}).validate(inst)
    with pytest.raises(ValueError):
        BatchingSpec(batch_capacity={"incubator": 2},
                     condition_keys={("Z", 0): "37C"}).validate(inst)
    bad_dur = Instance(
        name="d",
        capacities={"incubator": 2},
        jobs=(Job("A", (Operation("i", "incubator", 5),)),
              Job("B", (Operation("i", "incubator", 6),))),
    )
    with pytest.raises(ValueError):
        BatchingSpec(batch_capacity={"incubator": 2},
                     condition_keys={("A", 0): "k", ("B", 0): "k"}).validate(bad_dur)


def test_greedy_batching_co_schedules_compatible_plates() -> None:
    inst, spec = _two_plate_case()
    sched = solve_greedy_batching(inst, spec, random_orders=4)
    assert check_batched_schedule(inst, spec, sched).feasible
    by = sched.by_key()
    assert by[("A", 0)].start == by[("B", 0)].start
    assert max(s.end for s in sched.ops) == 20
    units = {by[k].unit_index for k in by}
    assert units <= {0, 1}


def test_assign_batch_slots_keeps_unit_indices_consistent() -> None:
    inst, spec = _two_plate_case()
    sched = _sched("incub", [("A", 0, "incubator", 0, 10), ("B", 0, "incubator", 0, 10),
                             ("C", 0, "incubator", 10, 20)])
    out = assign_batch_slots(inst, spec, sched)
    assert check_schedule(inst, out).feasible
    assert sorted(s.unit_index for s in out.ops if s.start == 0) == [0, 1]


def test_sequential_baseline_is_always_batching_safe() -> None:
    inst, spec = load_batched_instance(SUITE_DIR / "batched_planted_medium_00.json")
    sched = solve_sequential(inst)
    chk = check_batched_schedule(inst, spec, sched)
    assert not [v for v in chk.violations if v.kind != "deadline"]


def test_generator_plants_feasible_witness_with_condition_keys() -> None:
    base = Instance.load_json(REPO_ROOT / "benchmarks" / "planted" / "planted_medium_00.json")
    inst, spec, witness = generate_batched_planted_instance(base, 11)
    assert check_batched_schedule(inst, spec, witness).feasible
    assert spec.batch_capacity
    for pool in spec.batch_capacity:
        keys = {k for (j, i), k in spec.condition_keys.items()
                if next(jb for jb in inst.jobs if jb.job_id == j).ops[i].instrument == pool}
        assert 1 <= len(keys) <= 3
    again = generate_batched_planted_instance(base, 11)
    assert again[0].to_dict() == inst.to_dict()


def test_committed_batched_suite_witnesses_are_feasible() -> None:
    paths = sorted(SUITE_DIR.glob("*.json"))
    assert len(paths) == 20
    for path in paths:
        inst, spec = load_batched_instance(path)
        witness = Schedule.load_json(WITNESS_DIR / f"{inst.name}.schedule.json")
        assert check_batched_schedule(inst, spec, witness).feasible, inst.name


def test_greedy_batching_on_tagged_suite_has_no_batching_violations() -> None:
    for path in sorted(SUITE_DIR.glob("*medium*.json"))[:3]:
        inst, spec = load_batched_instance(path)
        sched = solve_greedy_batching(inst, spec, random_orders=4)
        assert not check_batching(inst, spec, sched), inst.name
        assert len(sched.ops) == inst.total_operations


def test_cpsat_batching_matches_witness_quality_on_small_instance() -> None:
    pytest.importorskip("ortools")
    from labshift.batch_cpsat import solve_cpsat_batching

    inst, spec = _two_plate_case()
    sched = solve_cpsat_batching(inst, spec, time_limit=2.0, num_workers=1)
    assert check_batched_schedule(inst, spec, sched).feasible
    assert max(s.end for s in sched.ops) == 20

    path = SUITE_DIR / "batched_planted_medium_00.json"
    inst, spec = load_batched_instance(path)
    witness = Schedule.load_json(WITNESS_DIR / f"{inst.name}.schedule.json")
    sched = solve_cpsat_batching(inst, spec, time_limit=3.0, num_workers=2)
    assert check_batched_schedule(inst, spec, sched).feasible
    assert max(s.end for s in sched.ops) <= max(s.end for s in witness.ops)


def test_cpsat_batching_with_empty_spec_matches_plain_cpsat_feasibility() -> None:
    pytest.importorskip("ortools")
    from labshift.batch_cpsat import solve_cpsat_batching

    inst = Instance.load_json(REPO_ROOT / "benchmarks" / "small_00.json")
    sched = solve_cpsat_batching(inst, BatchingSpec(), time_limit=2.0, num_workers=2)
    assert check_schedule(inst, sched).feasible


def test_committed_batching_results_schema() -> None:
    path = REPO_ROOT / "results" / "batching_planted.json"
    if not path.exists():
        pytest.skip("results/batching_planted.json not generated")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["benchmark"] == "batching_planted"
