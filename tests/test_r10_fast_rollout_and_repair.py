"""Unit tests for Round 10 (`R10`): Batched `[K, N_ops]` Priority Rollout, Warm-Started
LNS / CP-SAT (`AddHint`), and Sub-15ms Live Hardware Delay Repair (`SAFE_HOLD`)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from labshift import (
    BatchedRolloutResult,
    Instance,
    Job,
    LiveRepairResult,
    Operation,
    batched_priority_rollout,
    check_schedule,
    compute_metrics,
    repair_live_instrument_delay,
    solve_batched_rollout,
    solve_greedy_repair,
    solve_instance,
    solve_lns,
)
from labshift.lns import _score_candidate
from labshift.open_benchmarks import parse_jssp_instance

REPO_ROOT = Path(__file__).resolve().parents[1]
CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def test_batched_rollout_256_shape_determinism_and_backend_parity() -> None:
    inst = Instance.load_json(REPO_ROOT / "benchmarks" / "medium_00.json")
    res_a = batched_priority_rollout(inst, batch_size=256, seed=42, return_tensors=True)
    res_b = batched_priority_rollout(inst, batch_size=256, seed=42, return_tensors=True)

    assert isinstance(res_a, BatchedRolloutResult)
    assert res_a.schedule.ops == res_b.schedule.ops
    assert res_a.elite_job_orders == res_b.elite_job_orders
    assert len(res_a.elite_job_orders) >= 1

    chk = check_schedule(inst, res_a.schedule)
    assert chk.feasible is True
    assert chk.counts_by_kind().get("max_wait", 0) == 0

    gr_sched = solve_greedy_repair(inst)
    gr_ms = compute_metrics(inst, gr_sched).makespan
    assert res_a.min_makespan is not None and gr_ms is not None
    assert res_a.min_makespan <= gr_ms

    # Verify [K, N_ops] tensor parity between NumPy SIMD and PyTorch when installed
    try:
        import numpy as np
        import torch
    except ImportError:
        pass
    else:
        r_np = batched_priority_rollout(
            inst, batch_size=64, seed=7, backend="numpy", return_tensors=True
        )
        r_th = batched_priority_rollout(
            inst, batch_size=64, seed=7, backend="torch", device="cpu", return_tensors=True
        )
        assert r_np.starts_matrix is not None and r_th.starts_matrix is not None
        assert r_np.starts_matrix.shape == (64, inst.total_operations)
        assert np.array_equal(r_np.starts_matrix, r_th.starts_matrix)
        assert r_np.schedule.ops == r_th.schedule.ops

        if torch.cuda.is_available():
            r_cuda = batched_priority_rollout(
                inst, batch_size=64, seed=7, backend="torch", device="cuda", return_tensors=True
            )
            assert r_cuda.backend_used == "torch_cuda"
            assert np.array_equal(r_np.starts_matrix, r_cuda.starts_matrix)


def test_batched_rollout_stdlib_fallback_when_numpy_and_torch_blocked() -> None:
    src_dir = str(REPO_ROOT / "src")
    code = (
        "import json, sys; "
        "sys.modules['numpy'] = None; "
        "sys.modules['torch'] = None; "
        "from labshift import generate_instance, check_schedule, batched_priority_rollout; "
        "inst = generate_instance('medium', seed=1101); "
        "res = batched_priority_rollout(inst, batch_size=32, seed=0); "
        "chk = check_schedule(inst, res.schedule); "
        "print(json.dumps({'backend': res.backend_used, 'feasible': chk.feasible, "
        "'mw': chk.counts_by_kind().get('max_wait', 0)}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": src_dir},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip())
    assert out == {"backend": "python", "feasible": True, "mw": 0}


def test_batched_rollout_arm_blocking_and_sequence_dependent_setups() -> None:
    inst_complex = Instance(
        name="r10_arm_and_setup",
        capacities={"washer": 2, "centrifuge": 1, "plate_reader": 1, "robot_arm": 1},
        transit_matrix={"washer": {"centrifuge": 2}, "centrifuge": {"plate_reader": 3}},
        setup_times={
            "washer": {"bsl2": {"elisa": 12}, "elisa": {"bsl2": 3}},
            "plate_reader": {"37C": {"25C": 8}, "25C": {"37C": 2}},
        },
        blocking_handoff=True,
        jobs=(
            Job(
                "j_bsl2_1",
                release=0,
                assay_tag="bsl2",
                ops=(
                    Operation("wash", "washer", 5),
                    Operation("spin", "centrifuge", 6, max_wait=8),
                    Operation("read", "plate_reader", 4, max_wait=9, setup_tag="37C"),
                ),
            ),
            Job(
                "j_elisa_1",
                release=1,
                assay_tag="elisa",
                ops=(
                    Operation("wash", "washer", 5),
                    Operation("spin", "centrifuge", 5, max_wait=8),
                    Operation("read", "plate_reader", 4, max_wait=9, setup_tag="25C"),
                ),
            ),
            Job(
                "j_bsl2_2",
                release=2,
                assay_tag="bsl2",
                ops=(
                    Operation("wash", "washer", 4),
                    Operation("read", "plate_reader", 4, max_wait=10, setup_tag="37C"),
                ),
            ),
        ),
    )

    for backend in ("auto", "python"):
        res = batched_priority_rollout(inst_complex, batch_size=64, seed=0, backend=backend)
        chk = check_schedule(inst_complex, res.schedule)
        assert chk.feasible is True, f"backend={backend} failed: {chk.violations}"
        assert chk.counts_by_kind().get("max_wait", 0) == 0

    try:
        import torch  # noqa: F401
    except ImportError:
        pass
    else:
        res_th = batched_priority_rollout(
            inst_complex, batch_size=64, seed=0, backend="torch", device="cpu"
        )
        assert check_schedule(inst_complex, res_th.schedule).feasible is True


def test_warm_started_lns_and_bench_dispatch() -> None:
    planted = Instance.load_json(REPO_ROOT / "benchmarks" / "planted" / "planted_medium_01.json")
    s_roll = solve_instance(planted, solver="batched_rollout", seed=0)
    assert s_roll.solver == "batched_rollout"

    s_lns = solve_lns(planted, time_limit=0.8, seed=0, warm_start=True, warm_start_batch_size=128)
    # With time_limit <= 1.2 the warm start is capped at K=64; how far LNS improves on it
    # depends on wall-clock time, so only require it to be no worse than the warm start.
    ws_roll = batched_priority_rollout(
        planted, batch_size=64, seed=0, top_k_orders=6, allow_second_wave=False
    ).schedule
    ws_score = min(
        _score_candidate(planted, ws_roll.ops)[0],
        _score_candidate(planted, solve_greedy_repair(planted).ops)[0],
    )
    lns_score = _score_candidate(planted, s_lns.ops)[0]
    assert lns_score <= ws_score

    # Explicit Schedule warm_start never ends up worse than the schedule it was given
    s_explicit = solve_lns(planted, time_limit=0.2, seed=0, warm_start=s_lns)
    assert _score_candidate(planted, s_explicit.ops)[0] <= lns_score

    # JSSP makespan compaction: Batched-256 beats single-rule greedy
    jssp_txt = """
    4 4
    0 12 1 8 2 15 3 9
    1 10 3 14 0 7 2 11
    2 9 0 13 3 8 1 12
    3 11 2 10 1 9 0 14
    """
    jssp_inst = parse_jssp_instance(jssp_txt, name="jssp_4x4")
    b_sched = solve_batched_rollout(jssp_inst, batch_size=128, seed=0)
    assert check_schedule(jssp_inst, b_sched).feasible is True
    assert compute_metrics(jssp_inst, b_sched).makespan <= compute_metrics(
        jssp_inst, solve_greedy_repair(jssp_inst)
    ).makespan


def test_cpsat_batched_256_warm_start_hint_and_cold_comparison() -> None:
    pytest.importorskip("ortools")
    from labshift.cpsat import solve_cpsat

    planted = Instance.load_json(REPO_ROOT / "benchmarks" / "planted" / "planted_large_00.json")
    cold = solve_cpsat(planted, time_limit=1.5, num_workers=2, seed=0, warm_start=False)
    warm = solve_cpsat(
        planted,
        time_limit=1.5,
        num_workers=2,
        seed=0,
        warm_start=True,
        rollout_batch_size=256,
    )
    assert check_schedule(planted, warm).feasible is True
    assert check_schedule(planted, warm).counts_by_kind().get("max_wait", 0) == 0
    if check_schedule(planted, cold).feasible:
        m_cold = compute_metrics(planted, cold).makespan
        m_warm = compute_metrics(planted, warm).makespan
        assert m_cold is not None and m_warm is not None
        assert m_warm <= m_cold


def test_live_delay_repair_sub_15ms_inflight_incubations_and_rerouting() -> None:
    # Multi-plate workcell: plate_1 & plate_2 already incubating at t_now=6; plate_3 & plate_4 unstarted
    inst = Instance(
        name="live_delay_workcell",
        capacities={"liquid_handler": 2, "incubator": 4, "plate_reader": 2},
        jobs=(
            Job(
                "plate_1",
                release=0,
                deadline=90,
                ops=(
                    Operation("prep", "liquid_handler", 3),
                    Operation("incubate", "incubator", 18, min_wait=1, max_wait=4),
                    Operation("read", "plate_reader", 5, min_wait=1, max_wait=6),
                ),
            ),
            Job(
                "plate_2",
                release=0,
                deadline=90,
                ops=(
                    Operation("prep", "liquid_handler", 3),
                    Operation("incubate", "incubator", 18, min_wait=1, max_wait=4),
                    Operation("read", "plate_reader", 5, min_wait=1, max_wait=6),
                ),
            ),
            Job(
                "plate_3",
                release=8,
                deadline=110,
                ops=(
                    Operation("prep", "liquid_handler", 3),
                    Operation("incubate", "incubator", 18, min_wait=1, max_wait=6),
                    Operation("read", "plate_reader", 5, min_wait=1, max_wait=6),
                ),
            ),
            Job(
                "plate_4",
                release=8,
                deadline=110,
                ops=(
                    Operation("prep", "liquid_handler", 3),
                    Operation("incubate", "incubator", 18, min_wait=1, max_wait=6),
                    Operation("read", "plate_reader", 5, min_wait=1, max_wait=6),
                ),
            ),
        ),
    )
    nom = solve_batched_rollout(inst, batch_size=64, seed=0)
    assert check_schedule(inst, nom).feasible is True

    # Warm-up call
    repair_live_instrument_delay(inst, nom, instrument="incubator", delta_s=0.0, current_time=6)

    # 1. Thermocycler/incubator on plate_1 runs late by delta_s = 7s at t_now = 6
    res_inc = repair_live_instrument_delay(
        inst,
        nom,
        instrument="incubator",
        delta_s=7.0,
        current_time=6,
        time_scale_s=1.0,
        delayed_op=("plate_1", 1),
    )
    assert isinstance(res_inc, LiveRepairResult)
    assert res_inc.status == "REPAIRED"
    assert res_inc.safe_hold is False
    assert res_inc.max_wait_violations == 0
    assert res_inc.latency_ms < 15.0
    assert check_schedule(res_inc.repaired_instance, res_inc.schedule).feasible is True

    # Already-started ops (start < 6) must remain frozen at exact nominal start
    nom_map = nom.by_key()
    rep_map = res_inc.schedule.by_key()
    for key, orig_sop in nom_map.items():
        if orig_sop.start < 6:
            assert rep_map[key].start == orig_sop.start

    # 2. Plate reader unit 0 goes offline for 40s at t_now = 6 -> live plates reroute to unit 1,
    # and unstarted plate_3 / plate_4 receive pre-incubation admission holds so 0 plates spoil!
    res_off = repair_live_instrument_delay(
        inst,
        nom,
        instrument="plate_reader",
        current_time=6,
        time_scale_s=1.0,
        unit_index=0,
        offline=True,
        offline_duration_s=40.0,
    )
    assert res_off.status == "REPAIRED"
    assert res_off.safe_hold is False
    assert res_off.max_wait_violations == 0
    assert res_off.latency_ms < 15.0
    assert check_schedule(res_off.repaired_instance, res_off.schedule).feasible is True

    # 3. Minute-scale schedule with seconds telemetry (delta_s = 180s, time_scale_s = 60.0 -> 3 ticks)
    res_scaled = repair_live_instrument_delay(
        inst,
        nom,
        instrument="plate_reader",
        delta_s=180.0,
        current_time=360.0,
        time_scale_s=60.0,
        unit_index=0,
    )
    assert res_scaled.status == "REPAIRED"
    assert res_scaled.delta_ticks == 3
    assert res_scaled.current_time == 6
    assert res_scaled.latency_ms < 15.0
    assert check_schedule(res_scaled.repaired_instance, res_scaled.schedule).feasible is True


def test_live_delay_repair_triggers_immediate_safe_hold_before_doomed_upstream_transfer() -> None:
    inst = Instance(
        name="safe_hold_gate",
        capacities={"liquid_handler": 2, "incubator": 2, "plate_reader": 1},
        jobs=(
            Job(
                "survivor_job",
                release=0,
                deadline=50,
                ops=(
                    Operation("prep", "liquid_handler", 3),
                    Operation("incubate", "incubator", 10, max_wait=4),
                ),
            ),
            Job(
                "doomed_job",
                release=10,
                deadline=34,
                ops=(
                    Operation("upstream_transfer", "liquid_handler", 4),
                    Operation("chem_incubate", "incubator", 12, min_wait=0, max_wait=2),
                    Operation("plate_read", "plate_reader", 5, min_wait=0, max_wait=1),
                ),
            ),
        ),
    )
    nom = solve_greedy_repair(inst)
    assert check_schedule(inst, nom).feasible is True

    # Case A: At t_now=5 (before doomed_job's upstream_transfer at t=10), plate_reader delays by 35s
    # Pushing doomed_job past t=40 makes deadline=34 mathematically impossible -> immediate SAFE_HOLD!
    res_dl = repair_live_instrument_delay(
        inst,
        nom,
        instrument="plate_reader",
        delta_s=35.0,
        current_time=5,
        time_scale_s=1.0,
    )
    assert res_dl.status == "SAFE_HOLD"
    assert res_dl.safe_hold is True
    assert "doomed_job" in res_dl.doomed_job_ids
    assert res_dl.max_wait_violations == 0
    assert res_dl.latency_ms < 15.0
    # Doomed upstream transfer must NOT be dispatched, while survivor_job completes intact!
    assert all(op.job_id != "doomed_job" for op in res_dl.schedule.ops)
    assert sum(1 for op in res_dl.schedule.ops if op.job_id == "survivor_job") == 2

    # Case B: Mid-chain upstream transfer (op_0 already finished at t=4; op_1 transfer at t=5 has
    # max_wait=3 from op_0 AND op_2 read has max_wait=1; sole plate_reader goes offline at t_now=4)
    mid_inst = Instance(
        name="mid_chain_doomed_transfer",
        capacities={"liquid_handler": 1, "incubator": 1, "plate_reader": 1},
        jobs=(
            Job(
                "mid_plate",
                release=0,
                deadline=80,
                ops=(
                    Operation("buffer_prep", "liquid_handler", 4),
                    Operation("reagent_incubate", "incubator", 10, min_wait=1, max_wait=3),
                    Operation("read", "plate_reader", 4, min_wait=0, max_wait=1),
                ),
            ),
        ),
    )
    mid_nom = solve_greedy_repair(mid_inst)
    assert check_schedule(mid_inst, mid_nom).feasible is True

    res_mid = repair_live_instrument_delay(
        mid_inst,
        mid_nom,
        instrument="plate_reader",
        delta_s=25.0,
        current_time=4,
        time_scale_s=1.0,
    )
    # Because buffer_prep ended at 4, reagent_incubate must start <= 7 (end <= 17), so read must
    # start <= 18, which conflicts with plate_reader blocked [4, 29) -> SAFE_HOLD before op_1!
    assert res_mid.status == "SAFE_HOLD"
    assert res_mid.safe_hold is True
    assert "mid_plate" in res_mid.doomed_job_ids
    assert res_mid.latency_ms < 15.0
    assert [op.op_index for op in res_mid.schedule.ops] == [0]


def test_r10_validation_guards_and_pure_english() -> None:
    inst = Instance(
        name="guard_test",
        capacities={"liquid_handler": 1},
        jobs=(Job("j1", ops=(Operation("prep", "liquid_handler", 4),)),),
    )
    sched = solve_batched_rollout(inst, batch_size=8, seed=0)

    with pytest.raises(ValueError, match="batch_size"):
        batched_priority_rollout(inst, batch_size=0)
    with pytest.raises(ValueError, match="Unsupported backend"):
        batched_priority_rollout(inst, backend="invalid")
    with pytest.raises(ValueError, match="Unknown instrument"):
        repair_live_instrument_delay(inst, sched, instrument="centrifuge", delta_s=5.0)
    with pytest.raises(ValueError, match="delta_s"):
        repair_live_instrument_delay(inst, sched, instrument="liquid_handler", delta_s=-1.0)
    with pytest.raises(ValueError, match="unit_index"):
        repair_live_instrument_delay(
            inst, sched, instrument="liquid_handler", delta_s=2.0, unit_index=3
        )

    for rel_path in (
        "src/labshift/fast_rollout.py",
        "src/labshift/lns.py",
        "src/labshift/cpsat.py",
        "src/labshift/bench.py",
        "src/labshift/__init__.py",
        "scripts/bench_r10_scheduler_squeeze.py",
        "tests/test_r10_fast_rollout_and_repair.py",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert CJK_RE.search(text) is None, f"Unexpected non-English CJK character in {rel_path}"
