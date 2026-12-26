"""Tests for plan execution under duration noise (``labshift.execution``)."""

from __future__ import annotations

import importlib.util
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
    solve_hindsight,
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
        oracle = data["splits"][split]["hindsight"]["0.2"]
        assert oracle["runs"] == by_sigma["0.2"]["status_repair"]["runs"]
        assert oracle["witnessed_runs"] + oracle["solved_runs"] == oracle["runs"]
        # The clairvoyant oracle is a ceiling for every online policy on the same draws.
        for pol in ("rigid", "status", "status_gated", "status_repair"):
            assert (
                oracle["zero_window_violation_rate"]
                >= by_sigma["0.2"][pol]["zero_window_violation_rate"]
            )
    planted_res = data["splits"]["planted_20"]["resolve_sigma_0.2"]
    assert len(planted_res["instances"]) == data["splits"]["planted_20"]["instances"]
    assert planted_res["cpsat_resolve"]["runs"] == planted_res["status_repair_same_runs"]["runs"]
    crit = data["criteria_sigma_0.2"]
    for split in ("v1_suite_30", "planted_20"):
        assert "hindsight_zero_window_rate" in crit[split]
    assert "kill_cpsat_resolve_lt_0_35" in crit["planted_20_policy_vs_oracle"]


def _load_bench_module():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "bench_duration_noise", REPO_ROOT / "scripts" / "bench_duration_noise.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_solve_hindsight_keeps_window_that_online_policies_break() -> None:
    pytest.importorskip("ortools")
    inst, plan = _contention_case()
    real = {("B", 0): 13, ("B", 1): 10, ("A", 0): 6, ("A", 1): 3}
    status = execute_plan(inst, plan, "status", realized_durations=real)
    assert status.max_wait_violations == 1
    oracle = solve_hindsight(inst, real, time_limit=2.0, num_workers=1)
    assert oracle.status == "OPTIMAL"
    assert oracle.window_feasible
    assert oracle.check is not None and oracle.check.feasible
    assert check_schedule(status.realized_instance, oracle.schedule).feasible
    assert oracle.makespan == max(s.end for s in oracle.schedule.ops)


def test_solve_hindsight_soft_deadlines_slip_instead_of_infeasible() -> None:
    pytest.importorskip("ortools")
    inst = Instance(
        name="late",
        capacities={"liquid_handler": 1, "plate_reader": 1},
        jobs=(
            Job(
                "A",
                (
                    Operation("prep", "liquid_handler", 4),
                    Operation("read", "plate_reader", 2, max_wait=0),
                ),
                deadline=6,
            ),
        ),
    )
    real = {("A", 0): 7, ("A", 1): 2}
    hard = solve_hindsight(inst, real, time_limit=2.0, num_workers=1, hard_deadlines=True)
    assert hard.status == "INFEASIBLE"
    assert not hard.window_feasible and hard.makespan is None
    soft = solve_hindsight(inst, real, time_limit=2.0, num_workers=1)
    assert soft.window_feasible
    assert soft.deadline_violations == 1
    assert soft.makespan == 9


def test_bench_hindsight_uses_witness_then_solves_and_aggregates() -> None:
    pytest.importorskip("ortools")
    bench = _load_bench_module()
    inst, plan = _contention_case()
    real = {("B", 0): 13, ("B", 1): 10, ("A", 0): 6, ("A", 1): 3}
    runs = [execute_plan(inst, plan, p, realized_durations=real) for p in bench.FAST_POLICIES]
    witnessed = bench.hindsight_run(inst, real, runs, time_limit=2.0, workers=1)
    assert witnessed["source"] == "witness" and witnessed["window_feasible"]
    clean = [r for r in runs if r.max_wait_violations == 0]
    assert witnessed["makespan"] == min(r.realized_makespan for r in clean)

    broken = [r for r in runs if r.max_wait_violations > 0]
    solved = bench.hindsight_run(inst, real, broken, time_limit=2.0, workers=1)
    assert solved["source"] == "solve" and solved["status"] == "OPTIMAL"
    assert solved["window_feasible"]

    infeasible = {
        "source": "solve", "status": "INFEASIBLE", "window_feasible": False,
        "makespan": None, "deadline_violations": None, "solve_time_s": 0.1,
    }
    agg = bench.aggregate_hindsight([witnessed, solved, infeasible], [23, 23, 23])
    assert agg["runs"] == 3
    assert agg["zero_window_violation_rate"] == round(2 / 3, 4)
    assert agg["witnessed_runs"] == 1 and agg["solved_runs"] == 2
    assert agg["solved_status_counts"] == {"INFEASIBLE": 1, "OPTIMAL": 1}
    assert agg["proven_infeasible_runs"] == 1
    assert agg["mean_makespan_ratio_window_feasible"] == round(
        (witnessed["makespan"] + solved["makespan"]) / 2 / 23, 4
    )
