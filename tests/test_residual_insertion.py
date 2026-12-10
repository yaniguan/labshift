"""Tests for residual re-planning and online job insertion (``labshift.residual``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from labshift.checker import check_schedule
from labshift.greedy import solve_greedy_repair
from labshift.models import Instance, Job, Operation, Schedule, ScheduledOp
from labshift.residual import (
    INSERTION_POLICIES,
    freeze_and_append,
    insert_jobs,
    residual_instance,
    shift_job_for_insertion,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sched(name: str, rows: list[tuple[str, int, str, int, int]]) -> Schedule:
    return Schedule(name, "test", tuple(ScheduledOp(j, i, inst, s, e) for j, i, inst, s, e in rows))


def _chain_case() -> tuple[Instance, Schedule]:
    inst = Instance(
        name="chain",
        capacities={"liquid_handler": 1, "incubator": 1, "plate_reader": 1},
        jobs=(
            Job(
                "A",
                (
                    Operation("prep", "liquid_handler", 4),
                    Operation("incubate", "incubator", 6, max_wait=3),
                    Operation("read", "plate_reader", 2),
                ),
            ),
            Job(
                "B",
                (
                    Operation("prep", "liquid_handler", 3),
                    Operation("read", "plate_reader", 2, max_wait=5),
                ),
            ),
        ),
    )
    plan = _sched(
        "chain",
        [
            ("A", 0, "liquid_handler", 0, 4),
            ("A", 1, "incubator", 5, 11),
            ("A", 2, "plate_reader", 11, 13),
            ("B", 0, "liquid_handler", 4, 7),
            ("B", 1, "plate_reader", 8, 10),
        ],
    )
    assert check_schedule(inst, plan).feasible
    return inst, plan


def test_residual_freezes_finished_and_pins_in_flight() -> None:
    inst, plan = _chain_case()
    res = residual_instance(inst, plan, 6)
    # A: op0 finished (4 <= 6), op1 in flight (5 < 6 < 11) -> pinned at residual index 0.
    assert res.offsets["A"] == 1
    assert res.fixed_ops[("A", 0)] == (5, 11)
    # B: op0 in flight (4 < 6 < 7).
    assert res.offsets["B"] == 0
    assert res.fixed_ops[("B", 0)] == (4, 7)
    assert {(s.job_id, s.op_index) for s in res.frozen_ops} == {("A", 0)}
    assert res.in_flight_count == 2
    assert res.pending_count == 2
    assert res.broken_window_job_ids == ()


def test_residual_anchors_window_of_first_pending_successor() -> None:
    inst, plan = _chain_case()
    # At t=4, A.op0 finished and A.op1 (max_wait=3) is pending: keep op0 as a pinned anchor.
    res = residual_instance(inst, plan, 4)
    assert res.offsets["A"] == 0
    assert res.fixed_ops[("A", 0)] == (0, 4)
    a_job = next(j for j in res.instance.jobs if j.job_id == "A")
    assert a_job.ops[1].max_wait == 3
    # B has not started: release lifted to t_now, nothing pinned.
    b_job = next(j for j in res.instance.jobs if j.job_id == "B")
    assert b_job.release == 4
    assert ("B", 0) not in res.fixed_ops


def test_residual_marks_already_broken_window() -> None:
    inst, plan = _chain_case()
    late = _sched(
        "chain",
        [
            ("A", 0, "liquid_handler", 0, 4),
            ("A", 1, "incubator", 9, 15),
            ("A", 2, "plate_reader", 15, 17),
            ("B", 0, "liquid_handler", 4, 7),
            ("B", 1, "plate_reader", 8, 10),
        ],
    )
    res = residual_instance(inst, late, 8)
    assert res.broken_window_job_ids == ("A",)
    a_job = next(j for j in res.instance.jobs if j.job_id == "A")
    assert a_job.ops[1].max_wait is None
    assert a_job.ops[1].min_wait == 4


def test_residual_roundtrip_merge_reproduces_plan() -> None:
    inst = Instance.load_json(REPO_ROOT / "benchmarks" / "medium_02.json")
    plan = solve_greedy_repair(inst)
    t_now = max(s.end for s in plan.ops) // 2
    res = residual_instance(inst, plan, t_now)
    merged = res.merge(res.to_residual_schedule(plan))
    assert {(s.job_id, s.op_index): (s.start, s.end) for s in merged.ops} == {
        (s.job_id, s.op_index): (s.start, s.end) for s in plan.ops
    }
    assert check_schedule(inst, merged).counts_by_kind() == check_schedule(
        inst, plan
    ).counts_by_kind()


def test_residual_rejects_bad_inputs() -> None:
    inst, plan = _chain_case()
    with pytest.raises(ValueError):
        residual_instance(inst, plan, -1)
    with pytest.raises(ValueError):
        residual_instance(inst, _sched("chain", [("A", 0, "liquid_handler", 0, 4)]), 2)
    arm = Instance(
        name="arm",
        capacities={"liquid_handler": 1, "robot_arm": 1},
        jobs=(Job("A", (Operation("p", "liquid_handler", 2),)),),
    )
    with pytest.raises(ValueError):
        residual_instance(arm, _sched("arm", [("A", 0, "liquid_handler", 0, 2)]), 0)


def test_freeze_and_append_keeps_plan_and_is_feasible() -> None:
    inst = Instance.load_json(REPO_ROOT / "benchmarks" / "medium_00.json")
    donor = Instance.load_json(REPO_ROOT / "benchmarks" / "medium_01.json")
    plan = solve_greedy_repair(inst)
    t_now = max(s.end for s in plan.ops) // 2
    new_job = shift_job_for_insertion(donor.jobs[0], t_now, "NEW_0")
    assert new_job.release == t_now
    ext, out = freeze_and_append(inst, plan, [new_job], t_now)
    by_key = out.by_key()
    for sop in plan.ops:
        assert by_key[(sop.job_id, sop.op_index)].start == sop.start
    assert min(s.start for s in out.ops if s.job_id == "NEW_0") >= t_now
    chk = check_schedule(ext, out)
    assert not [v for v in chk.violations if v.kind != "deadline"]


@pytest.mark.parametrize("policy", ["append", "greedy"])
def test_insert_jobs_fast_policies_receipt(policy: str) -> None:
    inst = Instance.load_json(REPO_ROOT / "benchmarks" / "small_03.json")
    donor = Instance.load_json(REPO_ROOT / "benchmarks" / "small_04.json")
    plan = solve_greedy_repair(inst)
    t_now = max(s.end for s in plan.ops) // 4
    new_job = shift_job_for_insertion(donor.jobs[0], t_now, "NEW_0")
    res = insert_jobs(inst, plan, [new_job], t_now, policy=policy)
    rec = res.receipt
    assert rec.policy == policy
    assert rec.inserted_job_ids == ("NEW_0",)
    assert rec.frozen_ops == sum(1 for s in plan.ops if s.end <= t_now)
    assert rec.rescheduled_ops >= len(new_job.ops)
    assert len(res.schedule.ops) == inst.total_operations + len(new_job.ops)
    assert set(res.violations) <= {"deadline"}
    old = plan.by_key()
    for sop in res.schedule.ops:
        prev = old.get((sop.job_id, sop.op_index))
        if prev is not None and prev.start < t_now:
            assert (sop.start, sop.end) == (prev.start, prev.end)


def test_insert_jobs_rejects_duplicate_ids_and_unknown_policy() -> None:
    inst, plan = _chain_case()
    with pytest.raises(ValueError):
        insert_jobs(inst, plan, [Job("A", (Operation("x", "incubator", 1),))], 0, policy="append")
    with pytest.raises(ValueError):
        insert_jobs(inst, plan, [], 0, policy="bogus")
    assert INSERTION_POLICIES == ("append", "greedy", "cpsat", "full_cpsat")


def test_insert_jobs_residual_cpsat_locks_started_work() -> None:
    pytest.importorskip("ortools")
    inst = Instance.load_json(REPO_ROOT / "benchmarks" / "small_03.json")
    donor = Instance.load_json(REPO_ROOT / "benchmarks" / "small_04.json")
    plan = solve_greedy_repair(inst)
    t_now = max(s.end for s in plan.ops) // 2
    new_job = shift_job_for_insertion(donor.jobs[0], t_now, "NEW_0")
    append = insert_jobs(inst, plan, [new_job], t_now, policy="append")
    res = insert_jobs(inst, plan, [new_job], t_now, policy="cpsat", time_limit=1.0, num_workers=1)
    assert set(res.violations) <= {"deadline"}
    old = plan.by_key()
    for sop in res.schedule.ops:
        prev = old.get((sop.job_id, sop.op_index))
        if prev is not None and prev.start < t_now:
            assert (sop.start, sop.end) == (prev.start, prev.end)
        else:
            assert sop.start >= t_now
    ms = max(s.end for s in res.schedule.ops)
    assert ms <= max(s.end for s in append.schedule.ops)


def test_committed_online_insertion_results_schema() -> None:
    path = REPO_ROOT / "results" / "online_insertion.json"
    if not path.exists():
        pytest.skip("results/online_insertion.json not generated")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["benchmark"] == "online_insertion"
    summary = data["summary"]["all"]
    assert summary["scenarios"] == len(data["scenarios"])
    for pol in INSERTION_POLICIES:
        assert summary[pol]["latency_p99_ms"] >= summary[pol]["latency_p50_ms"] >= 0.0
