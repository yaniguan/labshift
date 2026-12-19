"""Time padding, robot duty cycle, and protocol-trajectory export."""

from __future__ import annotations

import json

import pytest

from labshift.checker import check_schedule
from labshift.cli import main
from labshift.greedy import solve_greedy_repair
from labshift.models import Instance, Job, Operation
from labshift.padding import TimePaddingPolicy, apply_time_padding, classify_operation
from labshift.trajectory import (
    TRAJECTORY_SCHEMA,
    duty_cycle_report,
    schedule_to_trajectory,
    serial_makespan,
)


def _elisa(job_id: str) -> Job:
    return Job(
        job_id=job_id,
        ops=(
            Operation("coat_block", "liquid_handler", 2),
            Operation("incubate", "incubator", 60, max_wait=30),
            Operation("plate_wash", "washer", 3, max_wait=10),
            Operation("tmb_substrate_add", "liquid_handler", 1, max_wait=20),
            Operation("tmb_develop", "incubator", 15, max_wait=20),
            Operation("stop_add", "liquid_handler", 1, max_wait=20),
            Operation("plate_read", "plate_reader", 2, max_wait=20),
        ),
    )


def _passage(job_id: str) -> Job:
    return Job(
        job_id=job_id,
        ops=(
            Operation("trypsin_add", "liquid_handler", 1),
            Operation("trypsin_incubate", "incubator", 5),
            Operation("neutralize", "liquid_handler", 1, max_wait=15),
            Operation("spin_down", "centrifuge", 5),
            Operation("resuspend", "liquid_handler", 1),
        ),
    )


def _instance() -> Instance:
    jobs = (_elisa("elisa_a"), _elisa("elisa_b"), _passage("passage_a"), _passage("passage_b"))
    caps = {"liquid_handler": 1, "incubator": 2, "washer": 1, "plate_reader": 1, "centrifuge": 1}
    return Instance(name="padding_demo", capacities=caps, jobs=jobs)


def test_classify_operation():
    assert classify_operation(Operation("tmb_develop", "incubator", 15))[0] == "tight_window"
    assert classify_operation(Operation("trypsin_incubate", "incubator", 5))[1] == ("trypsinization",)
    assert classify_operation(Operation("coat_block", "liquid_handler", 2))[0] == "flexible_hold"
    assert classify_operation(Operation("plate_read", "plate_reader", 2)) == (None, ())
    assert classify_operation(Operation("stop_add", "liquid_handler", 1))[0] == "tight_endpoint"


def test_apply_time_padding_tightens_ramps_and_relaxes():
    inst = _instance()
    padded, rep = apply_time_padding(inst, TimePaddingPolicy(tight_slack=0))
    elisa = next(j for j in padded.jobs if j.job_id == "elisa_a")
    # tmb_develop (op 4) starts right after substrate dispense, and the stop follows at once.
    assert elisa.ops[4].max_wait == 0 and elisa.ops[5].max_wait == 0
    assert elisa.ops[3].max_wait == 20  # substrate dispense itself is not coupled to the wash
    assert len(rep.tight_ops) == 4
    # incubator ops carry the door-open recovery ramp
    assert elisa.ops[1].duration == 61 and elisa.ops[4].duration == 16
    # coat_block is a flexible hold -> its successor's max_wait is relaxed
    assert elisa.ops[1].max_wait is None
    passage = next(j for j in padded.jobs if j.job_id == "passage_a")
    assert passage.ops[3].duration == 5 + 2  # centrifuge spin-up/down
    assert rep.ramp_minutes_added == 2 * (1 + 1) + 2 * (1 + 2)
    assert rep.tightened_waits > 0 and rep.relaxed_waits == 2
    assert inst.jobs[0].ops[4].max_wait == 20  # input instance untouched


def test_padded_instance_solves_feasibly_and_respects_tight_windows():
    padded, rep = apply_time_padding(_instance())
    sched = solve_greedy_repair(padded)
    assert check_schedule(padded, sched).feasible
    by = sched.by_key()
    for job_id, idx, _ in rep.tight_ops:
        if idx + 1 < len(padded.jobs[[j.job_id for j in padded.jobs].index(job_id)].ops):
            assert by[(job_id, idx + 1)].start == by[(job_id, idx)].end


def test_explicit_critical_ops_and_policy_validation():
    inst = Instance("x", {"liquid_handler": 1, "incubator": 1},
                    (Job("j", (Operation("a", "liquid_handler", 1), Operation("b", "incubator", 5), Operation("c", "liquid_handler", 1))),))
    padded, rep = apply_time_padding(inst, TimePaddingPolicy(critical_ops={"j": [1]}, tight_slack=1))
    assert padded.jobs[0].ops[1].max_wait == 1 and padded.jobs[0].ops[2].max_wait == 1
    assert rep.tight_ops[0][2] == ("explicit",)
    with pytest.raises(ValueError):
        apply_time_padding(inst, TimePaddingPolicy(critical_ops={"j": [7]}))
    with pytest.raises(ValueError):
        TimePaddingPolicy(tight_slack=-1)


def test_duty_cycle_and_speedup():
    padded, _ = apply_time_padding(_instance())
    sched = solve_greedy_repair(padded)
    rep = duty_cycle_report(padded, sched)
    assert rep["serial_makespan"] == serial_makespan(padded)
    assert rep["throughput_speedup"] > 1.3
    assert 0 < rep["robot_duty_cycle_serial"] < rep["robot_duty_cycle"] <= 1
    assert rep["active_minutes"] == sum(o.duration for j in padded.jobs for o in j.ops if o.instrument == "liquid_handler")
    for v in rep["jobs"].values():
        assert v["active_minutes"] + v["passive_minutes"] + v["idle_wait_minutes"] == v["span"]


def test_trajectory_export_schema():
    padded, rep = apply_time_padding(_instance())
    sched = solve_greedy_repair(padded)
    rec = json.loads(json.dumps(schedule_to_trajectory(padded, sched, padding=rep.to_dict())))
    assert rec["schema"] == TRAJECTORY_SCHEMA and rec["time_unit"] == "min"
    assert len(rec["events"]) == padded.total_operations
    assert [e["t_start"] for e in rec["events"]] == sorted(e["t_start"] for e in rec["events"])
    assert any(e["pad_class"] == "tight_window" for e in rec["events"])
    assert rec["text"].startswith("<trajectory id=padding_demo") and "pad=ramp" in rec["text"]


def test_cli_trajectory(tmp_path, capsys):
    path = tmp_path / "inst.json"
    _instance().save_json(path)
    out = tmp_path / "traj.jsonl"
    padded_out = tmp_path / "padded.json"
    code = main(["trajectory", str(path), "--solver", "greedy_repair", "--out", str(out),
                 "--padded-instance-out", str(padded_out)])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["feasible"] is True and summary["padding"]["tight_ops"] == 4
    assert json.loads(out.read_text().splitlines()[0])["schema"] == TRAJECTORY_SCHEMA
    assert Instance.load_json(padded_out).jobs[0].ops[4].max_wait == 0


def test_classify_operation_rejects_false_positive_substrings_and_setup_tags():
    """Issue #52: analysis, catalysis, stopwatch, plate_holder, restore, and setup_tag must not trigger tight/flex."""
    from labshift.models import Operation
    from labshift.padding import classify_operation

    negatives = [
        Operation(name="lc_ms_analysis", instrument="lc_ms", duration=10),
        Operation(name="raman_analysis", instrument="raman_spectrometer", duration=10),
        Operation(name="data_analysis", instrument="plate_reader", duration=5),
        Operation(name="color_development", instrument="incubator", duration=15),
        Operation(name="stopwatch_read", instrument="plate_reader", duration=5),
        Operation(name="plate_holder_load", instrument="plate_reader", duration=5),
        Operation(name="restore_temp", instrument="incubator", duration=10),
        Operation(name="incubate_after_blocking_step", instrument="incubator", duration=30),
        Operation(name="wash", instrument="washer", duration=5, setup_tag="bacterial_lysis"),
        Operation(name="read", instrument="plate_reader", duration=5, setup_tag="catalysis_screen"),
    ]
    for op in negatives:
        cls, rules = classify_operation(op)
        assert cls is None, f"Unexpected classification {cls} ({rules}) for {op.name} / {op.setup_tag}"
