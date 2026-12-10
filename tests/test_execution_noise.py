"""Tests for plan execution under duration noise (``labshift.execution``)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from labshift.checker import check_schedule
from labshift.execution import (
    EXECUTION_POLICIES,
    execute_plan,
    instance_with_durations,
    lognormal_duration_sampler,
    sample_realized_durations,
)
from labshift.greedy import solve_greedy_repair
from labshift.models import Instance, Job, Operation, Schedule, ScheduledOp

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sched(name: str, rows: list[tuple[str, int, str, int, int]]) -> Schedule:
    return Schedule(name, "test", tuple(ScheduledOp(j, i, inst, s, e) for j, i, inst, s, e in rows))


def _early_finish_case() -> tuple[Instance, Schedule]:
    inst = Instance(
        name="early",
        capacities={"liquid_handler": 1, "plate_reader": 1},
        jobs=(
            Job(
                "A",
                (
                    Operation("prep", "liquid_handler", 10),
                    Operation("read", "plate_reader", 5, max_wait=1),
                ),
            ),
        ),
    )
    plan = _sched("early", [("A", 0, "liquid_handler", 0, 10), ("A", 1, "plate_reader", 10, 15)])
    return inst, plan


def _contention_case() -> tuple[Instance, Schedule]:
    """B overruns on the shared reader; A's incubate -> read window has zero slack."""
    inst = Instance(
        name="contention",
        capacities={"liquid_handler": 1, "incubator": 1, "plate_reader": 1},
        jobs=(
            Job(
                "B",
                (
                    Operation("prep", "liquid_handler", 10),
                    Operation("read", "plate_reader", 10),
                ),
            ),
            Job(
                "A",
                (
                    Operation("incubate", "incubator", 6),
                    Operation("read", "plate_reader", 3, max_wait=0),
                ),
                release=14,
            ),
        ),
    )
    plan = _sched(
        "contention",
        [
            ("B", 0, "liquid_handler", 0, 10),
            ("B", 1, "plate_reader", 10, 20),
            ("A", 0, "incubator", 14, 20),
            ("A", 1, "plate_reader", 20, 23),
        ],
    )
    assert check_schedule(inst, plan).feasible
    return inst, plan


def test_lognormal_sampler_is_seeded_and_clamped() -> None:
    op = Operation("x", "incubator", 3)
    zero = lognormal_duration_sampler(0.0)
    assert zero(op, random.Random(1)) == 3
    s = lognormal_duration_sampler(1.5)
    draws = [s(op, random.Random(k)) for k in range(200)]
    assert min(draws) >= 1
    assert draws == [s(op, random.Random(k)) for k in range(200)]
    with pytest.raises(ValueError):
        lognormal_duration_sampler(-0.1)


def test_sample_realized_durations_shared_across_policies() -> None:
    inst = Instance.load_json(REPO_ROOT / "benchmarks" / "medium_00.json")
    a = sample_realized_durations(inst, lognormal_duration_sampler(0.2), 7)
    b = sample_realized_durations(inst, lognormal_duration_sampler(0.2), 7)
    assert a == b
    assert len(a) == inst.total_operations
    real = instance_with_durations(inst, a)
    assert [op.duration for j in real.jobs for op in j.ops] == list(a.values())


@pytest.mark.parametrize("policy", ["rigid", "status_gated", "status_repair"])
def test_zero_noise_rigid_and_gated_replay_plan_exactly(policy: str) -> None:
    inst = Instance.load_json(REPO_ROOT / "benchmarks" / "medium_00.json")
    plan = solve_greedy_repair(inst)
    assert check_schedule(inst, plan).feasible
    res = execute_plan(inst, plan, policy, seed=0)
    plan_by = plan.by_key()
    for sop in res.realized_schedule.ops:
        ref = plan_by[(sop.job_id, sop.op_index)]
        assert (sop.start, sop.end) == (ref.start, ref.end)
    assert res.check.feasible
    assert res.realized_makespan == res.plan_makespan
    assert res.replan_triggers == 0


def test_gated_window_chain_shifts_forward_on_early_finish() -> None:
    inst, plan = _early_finish_case()
    real = {("A", 0): 7, ("A", 1): 5}
    res = execute_plan(inst, plan, "status_gated", realized_durations=real)
    assert res.realized_schedule.by_key()[("A", 1)].start == 7
    assert res.max_wait_violations == 0


def test_rigid_breaks_window_on_early_finish_but_status_does_not() -> None:
    inst, plan = _early_finish_case()
    real = {("A", 0): 7, ("A", 1): 5}
    rigid = execute_plan(inst, plan, "rigid", realized_durations=real)
    status = execute_plan(inst, plan, "status", realized_durations=real)
    assert rigid.max_wait_violations == 1
    assert status.max_wait_violations == 0
    assert status.realized_schedule.by_key()[("A", 1)].start == 7
    assert status.realized_makespan == 12


def test_status_repair_protects_window_under_overrun() -> None:
    inst, plan = _contention_case()
    real = {("B", 0): 13, ("B", 1): 10, ("A", 0): 6, ("A", 1): 3}
    rigid = execute_plan(inst, plan, "rigid", realized_durations=real)
    status = execute_plan(inst, plan, "status", realized_durations=real)
    repair = execute_plan(inst, plan, "status_repair", realized_durations=real)
    assert rigid.max_wait_violations == 1
    assert status.max_wait_violations == 0 or status.max_wait_violations == 1
    assert status.max_wait_violations == 1
    assert repair.max_wait_violations == 0
    assert repair.check.feasible
    assert repair.replan_triggers >= 1
    assert repair.replans_adopted >= 1
    assert all(lat >= 0.0 for lat in repair.decision_latencies_ms)
    assert repair.events == len(repair.decision_latencies_ms)


def test_cpsat_resolve_policy_protects_window_under_overrun() -> None:
    pytest.importorskip("ortools")
    inst, plan = _contention_case()
    real = {("B", 0): 13, ("B", 1): 10, ("A", 0): 6, ("A", 1): 3}
    res = execute_plan(
        inst, plan, "cpsat_resolve", realized_durations=real, cpsat_time_limit=1.0
    )
    assert res.max_wait_violations == 0
    assert res.check.feasible
    assert res.replans_adopted >= 1


def test_realized_schedule_is_checked_against_realized_durations() -> None:
    inst = Instance.load_json(REPO_ROOT / "benchmarks" / "large_03.json")
    plan = solve_greedy_repair(inst)
    for policy in ("rigid", "status", "status_gated", "status_repair"):
        res = execute_plan(inst, plan, policy, lognormal_duration_sampler(0.2), seed=3)
        assert res.check == check_schedule(res.realized_instance, res.realized_schedule)
        kinds = set(res.check.counts_by_kind())
        assert kinds <= {"max_wait", "deadline"}
        assert len(res.realized_schedule.ops) == inst.total_operations


def test_execute_plan_rejects_bad_inputs() -> None:
    inst, plan = _early_finish_case()
    with pytest.raises(ValueError):
        execute_plan(inst, plan, "nope")
    arm = Instance(
        name="arm",
        capacities={"liquid_handler": 1, "robot_arm": 1},
        jobs=(Job("A", (Operation("p", "liquid_handler", 2),)),),
    )
    with pytest.raises(ValueError):
        execute_plan(arm, _sched("arm", [("A", 0, "liquid_handler", 0, 2)]), "status")
    with pytest.raises(ValueError):
        execute_plan(inst, _sched("early", [("A", 0, "liquid_handler", 0, 10)]), "status")
    assert set(EXECUTION_POLICIES) == {
        "rigid", "status", "status_gated", "status_repair", "cpsat_resolve"
    }


def test_committed_duration_noise_results_schema() -> None:
    path = REPO_ROOT / "results" / "duration_noise.json"
    if not path.exists():
        pytest.skip("results/duration_noise.json not generated")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["benchmark"] == "duration_noise_execution"
    for split in ("v1_suite_30", "planted_20", "overnight_120"):
        by_sigma = data["splits"][split]["by_sigma"]
        assert set(by_sigma) == {"0.1", "0.2", "0.3"}
        for pol in ("rigid", "status", "status_gated", "status_repair"):
            row = by_sigma["0.2"][pol]
            assert 0.0 <= row["zero_window_violation_rate"] <= 1.0
            assert row["runs"] > 0
