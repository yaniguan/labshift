"""Round 10 (`R10`) Pre-Hardware Performance Squeeze Benchmark for `labshift` (`L5`).

Evaluates Before vs After across:
  1. Committed 30-Instance v1 Suite (`benchmarks/*.json`)
  2. Committed 20-Instance Planted Perishability Suite (`benchmarks/planted/*.json`)
  3. Public Open Benchmarks (`14` instances: OR-Library/Taillard JSSP, PSPLIB `j30`/`j60`,
     and Opentrons + WLP + BioPlanner Wet-Lab Multi-Protocol Campaigns)
  4. Overnight 120-Job (`500+` ops) High-Contention Stress Workload
  5. 240-Scenario Sub-15ms Live Hardware Delay & Offline Contingency Repair Suite
     (`Naive FIFO Delay Shift` vs `repair_live_instrument_delay` + `SAFE_HOLD` gate)

Writes complete verified JSON telemetry to `results/r10_scheduler_squeeze.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fetch_open_benchmarks import fetch_and_build_all  # noqa: E402

from labshift.bench import collect_instance_paths  # noqa: E402
from labshift.bounds import makespan_lower_bound  # noqa: E402
from labshift.checker import check_schedule  # noqa: E402
from labshift.cpsat import solve_cpsat  # noqa: E402
from labshift.fast_rollout import (  # noqa: E402
    batched_priority_rollout,
    repair_live_instrument_delay,
)
from labshift.generator import PresetConfig, _sample_from_config  # noqa: E402
from labshift.greedy import solve_greedy, solve_greedy_repair  # noqa: E402
from labshift.lns import solve_lns  # noqa: E402
from labshift.metrics import compute_metrics  # noqa: E402
from labshift.models import Instance, Job, Operation, Schedule, ScheduledOp  # noqa: E402


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _eval_solver_on_suite(
    instances: list[Instance],
    solver_label: str,
    run_fn: Any,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    feas_count = 0
    opt_count = 0
    total_mw_viols = 0
    total_win_viols = 0
    total_dl_viols = 0
    total_all_viols = 0
    feas_makespans: list[int] = []
    feas_gaps: list[float] = []
    feas_flows: list[float] = []
    per_inst: dict[str, dict[str, Any]] = {}

    for inst in instances:
        t0 = time.perf_counter()
        sched: Schedule = run_fn(inst)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(wall_ms)

        chk = check_schedule(inst, sched)
        m = compute_metrics(inst, sched, check=chk)
        counts = chk.counts_by_kind()
        mw_v = counts.get("max_wait", 0)
        total_mw_viols += mw_v
        total_win_viols += m.window_violations
        total_dl_viols += m.deadline_violations
        total_all_viols += m.total_violations

        lb = makespan_lower_bound(inst)
        is_opt = chk.feasible and (
            sched.status == "OPTIMAL" or (m.makespan is not None and m.makespan == lb)
        )
        if chk.feasible and m.makespan is not None:
            feas_count += 1
            if is_opt:
                opt_count += 1
            feas_makespans.append(m.makespan)
            if m.gap_pct is not None:
                feas_gaps.append(m.gap_pct)
            if m.mean_flow_time is not None:
                feas_flows.append(m.mean_flow_time)

        per_inst[inst.name] = {
            "feasible": chk.feasible,
            "status": sched.status,
            "makespan": m.makespan,
            "lower_bound": lb,
            "best_bound": m.best_bound,
            "gap_pct": round(m.gap_pct, 3) if m.gap_pct is not None else None,
            "max_wait_violations": mw_v,
            "total_violations": m.total_violations,
            "latency_ms": round(wall_ms, 3),
        }

    return {
        "solver": solver_label,
        "instance_count": len(instances),
        "feasible_count": feas_count,
        "feasible_rate": round(feas_count / max(1, len(instances)), 4),
        "optimal_count": opt_count,
        "max_wait_violations": total_mw_viols,
        "window_violations": total_win_viols,
        "deadline_violations": total_dl_viols,
        "total_violations": total_all_viols,
        "mean_feasible_makespan": (
            round(statistics.mean(feas_makespans), 2) if feas_makespans else None
        ),
        "mean_feasible_flow": (
            round(statistics.mean(feas_flows), 2) if feas_flows else None
        ),
        "mean_gap_to_lb_pct": (
            round(statistics.mean(feas_gaps), 2) if feas_gaps else None
        ),
        "latency_p50_ms": round(_percentile(latencies_ms, 50.0), 3),
        "latency_p99_ms": round(_percentile(latencies_ms, 99.0), 3),
        "latency_mean_ms": round(statistics.mean(latencies_ms), 3),
        "total_time_s": round(sum(latencies_ms) / 1000.0, 3),
        "per_instance": per_inst,
    }


def _paired_makespan_delta(
    res_before: dict[str, Any],
    res_after: dict[str, Any],
) -> dict[str, Any]:
    pa = res_before["per_instance"]
    pb = res_after["per_instance"]
    ms_before: list[int] = []
    ms_after: list[int] = []
    after_better = 0
    before_better = 0
    ties = 0
    for name, ra in pa.items():
        rb = pb.get(name)
        if rb and ra["feasible"] and rb["feasible"] and ra["makespan"] is not None and rb["makespan"] is not None:
            ma = int(ra["makespan"])
            mb = int(rb["makespan"])
            ms_before.append(ma)
            ms_after.append(mb)
            if mb < ma:
                after_better += 1
            elif ma < mb:
                before_better += 1
            else:
                ties += 1
    k = len(ms_before)
    return {
        "joint_feasible_count": k,
        "mean_makespan_before": round(sum(ms_before) / k, 2) if k else None,
        "mean_makespan_after": round(sum(ms_after) / k, 2) if k else None,
        "mean_makespan_reduction": round((sum(ms_before) - sum(ms_after)) / k, 2) if k else None,
        "after_strictly_better": after_better,
        "before_strictly_better": before_better,
        "ties": ties,
    }


def _naive_fifo_live_shift(
    instance: Instance,
    active_schedule: Schedule,
    *,
    instrument: str,
    t_now: int,
    delta_ticks: int,
    offline: bool,
    unit_index: int | None,
) -> tuple[Schedule, Instance, float]:
    """Baseline myopic reactive FIFO policy: starts all upstream plates on nominal release
    without pre-incubation holds or SAFE_HOLD screening, shifting blocked downstream ops FIFO."""
    t0 = time.perf_counter()
    by_key = active_schedule.by_key()
    cap_inst = instance.capacities[instrument]

    elongated_key: tuple[str, int] | None = None
    if not offline and delta_ticks > 0:
        running = [
            sop
            for sop in active_schedule.ops
            if sop.instrument == instrument and sop.start <= t_now < sop.end
        ]
        if running:
            running.sort(key=lambda o: (o.end, o.start, o.job_id, o.op_index))
            elongated_key = (running[0].job_id, running[0].op_index)

    if elongated_key is not None and delta_ticks > 0:
        ej, eo = elongated_key
        upd_jobs: list[Job] = []
        for j in instance.jobs:
            if j.job_id != ej:
                upd_jobs.append(j)
            else:
                ops_l = list(j.ops)
                old = ops_l[eo]
                ops_l[eo] = Operation(
                    old.name,
                    old.instrument,
                    old.duration + delta_ticks,
                    old.min_wait,
                    old.max_wait,
                    old.transfer_time,
                    old.setup_tag,
                )
                upd_jobs.append(Job(j.job_id, tuple(ops_l), j.release, j.deadline, j.assay_tag))
        rep_inst = Instance(
            instance.name,
            dict(instance.capacities),
            tuple(upd_jobs),
            seed=instance.seed,
            preset=instance.preset,
        )
    else:
        rep_inst = instance

    # Simple reactive FIFO list reschedule for unstarted ops without window right-shift or SAFE_HOLD
    busy_by_inst: dict[str, list[tuple[int, int]]] = {k: [] for k in rep_inst.capacities}
    eff_caps = dict(rep_inst.capacities)
    if offline:
        if unit_index is None:
            eff_caps[instrument] = 0
        else:
            eff_caps[instrument] = max(0, cap_inst - 1)
    elif elongated_key is None and delta_ticks > 0:
        busy_by_inst[instrument].append((t_now, t_now + delta_ticks))

    placed: dict[tuple[str, int], ScheduledOp] = {}
    pending: list[tuple[int, str, int]] = []
    job_map = {j.job_id: j for j in rep_inst.jobs}

    for sop in active_schedule.ops:
        key = (sop.job_id, sop.op_index)
        if sop.start < t_now or key == elongated_key:
            e_val = sop.end + (delta_ticks if key == elongated_key else 0)
            upd = ScheduledOp(sop.job_id, sop.op_index, sop.instrument, sop.start, e_val, sop.name)
            placed[key] = upd
            busy_by_inst[sop.instrument].append((sop.start, e_val))
        else:
            pending.append((sop.start, sop.job_id, sop.op_index))

    pending.sort()
    for nom_s, jid, oidx in pending:
        job = job_map[jid]
        op = job.ops[oidx]
        cap = eff_caps.get(op.instrument, 0)
        earliest = max(t_now, nom_s if oidx == 0 else 0)
        if oidx > 0 and (jid, oidx - 1) in placed:
            earliest = max(earliest, placed[(jid, oidx - 1)].end + op.min_wait)
        if cap <= 0:
            # Naive controller dispatches upstream ops blindly and stalls at offline step
            cand_t = earliest + 10_000
        else:
            cand_t = earliest
            ivs = busy_by_inst[op.instrument]
            while True:
                occ = sum(1 for s_i, e_i in ivs if s_i < cand_t + op.duration and e_i > cand_t)
                if occ < cap:
                    break
                cand_t += 1
        upd = ScheduledOp(jid, oidx, op.instrument, cand_t, cand_t + op.duration, op.name)
        placed[(jid, oidx)] = upd
        busy_by_inst[op.instrument].append((cand_t, cand_t + op.duration))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _ = by_key
    return (
        Schedule(rep_inst.name, "naive_fifo", tuple(placed.values()), status="OK"),
        rep_inst,
        elapsed_ms,
    )


def _build_live_campaign_instance(idx: int, rng: random.Random) -> tuple[Instance, Schedule]:
    """Build a contended multi-plate wet-lab workcell instance + conflict-free nominal schedule."""
    n_plates = 8 + (idx % 5)  # 8..12 concurrent plates
    inc_dur = rng.choice([18, 22, 26])
    read_dur = rng.choice([4, 5])
    prep_dur = rng.choice([3, 4])
    max_wait = read_dur + rng.choice([1, 2])
    caps = {
        "liquid_handler": 2,
        "incubator": 6,
        "plate_reader": 2,
        "washer": 2,
    }
    jobs: list[Job] = []
    for p in range(n_plates):
        rel = (p // 2) * (prep_dur + 1)
        dl = rel + prep_dur + inc_dur + read_dur + 95
        jobs.append(
            Job(
                job_id=f"plate_{p + 1:02d}",
                release=rel,
                deadline=dl,
                ops=(
                    Operation("dispense", "liquid_handler", duration=prep_dur),
                    Operation("incubate", "incubator", duration=inc_dur, min_wait=1, max_wait=max_wait + 2),
                    Operation("luminescence_read", "plate_reader", duration=read_dur, min_wait=1, max_wait=max_wait),
                ),
            )
        )
    inst = Instance(name=f"live_workcell_{idx:03d}", capacities=caps, jobs=tuple(jobs))
    sched = batched_priority_rollout(inst, batch_size=64, seed=idx).schedule
    assert check_schedule(inst, sched).feasible
    return inst, sched


def run_live_repair_benchmark(seed: int = 2026) -> dict[str, Any]:
    """Benchmark 240 live hardware delay & outage contingencies (`< 15 ms` target)."""
    rng = random.Random(seed)
    repair_lats_ms: list[float] = []
    naive_lats_ms: list[float] = []

    recoverable_total = 0
    recoverable_repaired = 0
    recoverable_naive_ok = 0
    naive_mw_violations_total = 0
    repair_mw_violations_total = 0
    repair_checker_violations_on_repaired = 0
    held_upstream_plates_total = 0

    doomed_total = 0
    doomed_safe_holds = 0
    doomed_naive_spoiled_plates = 0

    # Warm-up JIT/caches once
    w_inst, w_sched = _build_live_campaign_instance(0, random.Random(0))
    repair_live_instrument_delay(
        w_inst, w_sched, instrument="plate_reader", delta_s=8.0, current_time=6
    )

    # Category 1: 80 Recoverable Live Instrument Delays (delta_s on reader / thermocycler / LH)
    for i in range(80):
        inst, nom = _build_live_campaign_instance(i, rng)
        t_now = 5 + (i % 4)
        target_inst = ("plate_reader", "incubator", "liquid_handler")[i % 3]
        delta_s = float(rng.choice([4, 6, 8, 10]))

        naive_sch, naive_inst, n_ms = _naive_fifo_live_shift(
            inst, nom, instrument=target_inst, t_now=t_now, delta_ticks=int(delta_s), offline=False, unit_index=0
        )
        naive_lats_ms.append(n_ms)
        n_chk = check_schedule(naive_inst, naive_sch)
        n_mw = n_chk.counts_by_kind().get("max_wait", 0)
        naive_mw_violations_total += n_mw

        res = repair_live_instrument_delay(
            inst,
            nom,
            instrument=target_inst,
            delta_s=delta_s,
            current_time=t_now,
            time_scale_s=1.0,
            unit_index=0,
        )
        repair_lats_ms.append(res.latency_ms)
        recoverable_total += 1
        repair_mw_violations_total += res.max_wait_violations
        held_upstream_plates_total += len(res.held_job_ids)
        if n_chk.feasible:
            recoverable_naive_ok += 1
        if res.status == "REPAIRED" and not res.safe_hold:
            r_chk = check_schedule(res.repaired_instance, res.schedule)
            if r_chk.feasible and r_chk.counts_by_kind().get("max_wait", 0) == 0:
                recoverable_repaired += 1
            else:
                repair_checker_violations_on_repaired += len(r_chk.violations)

    # Category 2: 80 Single-Unit Mid-Run Breakdowns (offline=True, unit_index=0 on cap=2 reader)
    for i in range(80):
        inst, nom = _build_live_campaign_instance(100 + i, rng)
        t_now = 6 + (i % 3)
        off_dur = float(rng.choice([35, 45, 55]))

        naive_sch, naive_inst, n_ms = _naive_fifo_live_shift(
            inst, nom, instrument="plate_reader", t_now=t_now, delta_ticks=int(off_dur), offline=True, unit_index=0
        )
        naive_lats_ms.append(n_ms)
        n_chk = check_schedule(naive_inst, naive_sch)
        naive_mw_violations_total += n_chk.counts_by_kind().get("max_wait", 0)
        if n_chk.feasible:
            recoverable_naive_ok += 1

        res = repair_live_instrument_delay(
            inst,
            nom,
            instrument="plate_reader",
            current_time=t_now,
            time_scale_s=1.0,
            unit_index=0,
            offline=True,
            offline_duration_s=off_dur,
        )
        repair_lats_ms.append(res.latency_ms)
        recoverable_total += 1
        repair_mw_violations_total += res.max_wait_violations
        held_upstream_plates_total += len(res.held_job_ids)
        if res.status == "REPAIRED" and not res.safe_hold:
            r_chk = check_schedule(res.repaired_instance, res.schedule)
            if r_chk.feasible and r_chk.counts_by_kind().get("max_wait", 0) == 0:
                recoverable_repaired += 1
            else:
                repair_checker_violations_on_repaired += len(r_chk.violations)

    # Category 3: 80 Mathematically Doomed Upstream Transfers -> Immediate SAFE_HOLD Gate
    for i in range(80):
        # Single plate_reader workcell where downstream outage/delay exceeds deadline or offline pool
        caps = {"liquid_handler": 2, "incubator": 4, "plate_reader": 1}
        jobs = (
            Job(
                job_id="inflight_ok",
                release=0,
                deadline=60,
                ops=(
                    Operation("prep", "liquid_handler", 3),
                    Operation("inc", "incubator", 10, max_wait=4),
                ),
            ),
            Job(
                job_id="doomed_upstream",
                release=8,
                deadline=38,
                ops=(
                    Operation("upstream_transfer", "liquid_handler", 4),
                    Operation("inc_tight", "incubator", 14, min_wait=0, max_wait=2),
                    Operation("read_tight", "plate_reader", 5, min_wait=0, max_wait=2),
                ),
            ),
        )
        inst_d = Instance(name=f"doomed_case_{i:03d}", capacities=caps, jobs=jobs)
        nom_d = solve_greedy_repair(inst_d)
        assert check_schedule(inst_d, nom_d).feasible

        t_now = 6  # Before doomed_upstream starts its upstream_transfer at t >= 8!
        is_full_offline = (i % 2) == 0
        delta_big = 0.0 if is_full_offline else 40.0

        naive_sch, naive_inst, n_ms = _naive_fifo_live_shift(
            inst_d,
            nom_d,
            instrument="plate_reader",
            t_now=t_now,
            delta_ticks=int(delta_big),
            offline=is_full_offline,
            unit_index=None,
        )
        naive_lats_ms.append(n_ms)
        n_chk = check_schedule(naive_inst, naive_sch)
        if not n_chk.feasible:
            doomed_naive_spoiled_plates += 1
            naive_mw_violations_total += n_chk.counts_by_kind().get("max_wait", 0)

        res_d = repair_live_instrument_delay(
            inst_d,
            nom_d,
            instrument="plate_reader",
            delta_s=delta_big,
            current_time=t_now,
            time_scale_s=1.0,
            offline=is_full_offline,
            unit_index=None,
        )
        repair_lats_ms.append(res_d.latency_ms)
        doomed_total += 1
        repair_mw_violations_total += res_d.max_wait_violations
        if (
            res_d.safe_hold
            and res_d.status == "SAFE_HOLD"
            and "doomed_upstream" in res_d.doomed_job_ids
            and all(o.job_id != "doomed_upstream" for o in res_d.schedule.ops)
        ):
            doomed_safe_holds += 1

    return {
        "total_scenarios": recoverable_total + doomed_total,
        "recoverable_scenarios": recoverable_total,
        "doomed_upstream_scenarios": doomed_total,
        "naive_fifo_baseline": {
            "recoverable_valid_count": recoverable_naive_ok,
            "recoverable_valid_rate": round(recoverable_naive_ok / recoverable_total, 4),
            "max_wait_violations": naive_mw_violations_total,
            "doomed_upstream_spoiled_count": doomed_naive_spoiled_plates,
            "latency_p50_ms": round(_percentile(naive_lats_ms, 50.0), 3),
            "latency_p99_ms": round(_percentile(naive_lats_ms, 99.0), 3),
        },
        "r10_live_instrument_delay_repair": {
            "recoverable_repaired_count": recoverable_repaired,
            "recoverable_repaired_rate": round(recoverable_repaired / recoverable_total, 4),
            "doomed_safe_hold_caught_count": doomed_safe_holds,
            "doomed_safe_hold_catch_rate": round(doomed_safe_holds / doomed_total, 4),
            "max_wait_violations": repair_mw_violations_total,
            "checker_violations_on_repaired": repair_checker_violations_on_repaired,
            "upstream_admission_holds_applied": held_upstream_plates_total,
            "latency_p50_ms": round(_percentile(repair_lats_ms, 50.0), 3),
            "latency_p95_ms": round(_percentile(repair_lats_ms, 95.0), 3),
            "latency_p99_ms": round(_percentile(repair_lats_ms, 99.0), 3),
            "latency_max_ms": round(max(repair_lats_ms), 3),
            "latency_mean_ms": round(statistics.mean(repair_lats_ms), 3),
            "sub_15ms_p99_met": _percentile(repair_lats_ms, 99.0) < 15.0,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run R10 labshift scheduler squeeze benchmark.")
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "r10_scheduler_squeeze.json"),
        help="Output JSON path (default: results/r10_scheduler_squeeze.json).",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=1.0,
        help="Per-instance search budget in seconds for LNS and CP-SAT (default: 1.0).",
    )
    args = parser.parse_args(argv)

    tl = float(args.time_limit)
    v1_insts = [Instance.load_json(p) for p in collect_instance_paths(REPO_ROOT / "benchmarks")]
    planted_insts = [
        Instance.load_json(p)
        for p in collect_instance_paths(REPO_ROOT / "benchmarks" / "planted")
    ]
    open_dict = fetch_and_build_all(REPO_ROOT / "data" / "open_benchmarks")
    open_all = open_dict["jssp"] + open_dict["psplib"] + open_dict["wetlab_campaigns"]

    # Warm-up NumPy/PyTorch/CP-SAT once before timing
    batched_priority_rollout(v1_insts[0], batch_size=256, seed=0)
    solve_cpsat(v1_insts[0], time_limit=0.1, num_workers=2, seed=0, warm_start=True)

    suites_to_eval = {
        "v1_suite_30": v1_insts,
        "planted_suite_20": planted_insts,
        "open_jssp_5": open_dict["jssp"],
        "open_psplib_6": open_dict["psplib"],
        "open_wetlab_campaigns_3": open_dict["wetlab_campaigns"],
    }

    suite_reports: dict[str, Any] = {}
    for suite_name, inst_list in suites_to_eval.items():
        print(f"Benchmarking suite: {suite_name} ({len(inst_list)} instances)...")
        r_greedy = _eval_solver_on_suite(inst_list, "greedy", solve_greedy)
        r_grepair = _eval_solver_on_suite(inst_list, "greedy_repair", solve_greedy_repair)
        r_batch256 = _eval_solver_on_suite(
            inst_list,
            "batched_256",
            lambda inst: batched_priority_rollout(inst, batch_size=256, seed=0).schedule,
        )
        r_cold_lns = _eval_solver_on_suite(
            inst_list,
            "cold_lns",
            lambda inst: solve_lns(inst, time_limit=tl, seed=0, warm_start=False),
        )
        r_warm_lns = _eval_solver_on_suite(
            inst_list,
            "batched_256_warm_lns",
            lambda inst: solve_lns(
                inst, time_limit=tl, seed=0, warm_start=True, warm_start_batch_size=256
            ),
        )
        r_cold_cpsat = _eval_solver_on_suite(
            inst_list,
            "cold_cpsat",
            lambda inst: solve_cpsat(
                inst, time_limit=tl, num_workers=2, seed=0, warm_start=False
            ),
        )
        r_warm_cpsat = _eval_solver_on_suite(
            inst_list,
            "batched_256_warm_cpsat",
            lambda inst: solve_cpsat(
                inst,
                time_limit=tl,
                num_workers=2,
                seed=0,
                warm_start=True,
                rollout_batch_size=256,
            ),
        )

        # Strip verbose per_instance map on sub-views to keep JSON compact and readable
        solvers_block = {
            "greedy": {k: v for k, v in r_greedy.items() if k != "per_instance"},
            "greedy_repair": {k: v for k, v in r_grepair.items() if k != "per_instance"},
            "batched_256": {k: v for k, v in r_batch256.items() if k != "per_instance"},
            "cold_lns": {k: v for k, v in r_cold_lns.items() if k != "per_instance"},
            "batched_256_warm_lns": {k: v for k, v in r_warm_lns.items() if k != "per_instance"},
            "cold_cpsat": {k: v for k, v in r_cold_cpsat.items() if k != "per_instance"},
            "batched_256_warm_cpsat": {
                k: v for k, v in r_warm_cpsat.items() if k != "per_instance"
            },
        }
        suite_reports[suite_name] = {
            "solvers": solvers_block,
            "paired_comparisons": {
                "greedy_repair_vs_batched_256": _paired_makespan_delta(r_grepair, r_batch256),
                "greedy_repair_vs_warm_lns": _paired_makespan_delta(r_grepair, r_warm_lns),
                "cold_lns_vs_warm_lns": _paired_makespan_delta(r_cold_lns, r_warm_lns),
                "cold_cpsat_vs_warm_cpsat": _paired_makespan_delta(r_cold_cpsat, r_warm_cpsat),
            },
        }
        print(
            f"  [{suite_name}] greedy feas={r_greedy['feasible_count']}/{len(inst_list)} | "
            f"batch256 feas={r_batch256['feasible_count']}/{len(inst_list)} "
            f"(ms={r_batch256['mean_feasible_makespan']}, gap={r_batch256['mean_gap_to_lb_pct']}%, "
            f"p50={r_batch256['latency_p50_ms']}ms) | "
            f"warm_lns feas={r_warm_lns['feasible_count']}/{len(inst_list)} "
            f"(ms={r_warm_lns['mean_feasible_makespan']}, gap={r_warm_lns['mean_gap_to_lb_pct']}%, "
            f"p50={r_warm_lns['latency_p50_ms']}ms) | "
            f"cold_cpsat feas={r_cold_cpsat['feasible_count']}/{len(inst_list)} "
            f"(ms={r_cold_cpsat['mean_feasible_makespan']}, p50={r_cold_cpsat['latency_p50_ms']}ms) -> "
            f"warm_cpsat feas={r_warm_cpsat['feasible_count']}/{len(inst_list)} "
            f"(ms={r_warm_cpsat['mean_feasible_makespan']}, gap={r_warm_cpsat['mean_gap_to_lb_pct']}%, "
            f"p50={r_warm_cpsat['latency_p50_ms']}ms)"
        )

    # High-contention 120-job overnight stress benchmark (cold CP-SAT vs Batched-256 Warm CP-SAT)
    print("Benchmarking 120-job (500+ ops) overnight stress instance...")
    overnight_cfg = PresetConfig(
        num_jobs=120,
        ops_min=4,
        ops_max=5,
        release_max=240,
        capacities={
            "liquid_handler": 2,
            "incubator": 5,
            "plate_reader": 1,
            "centrifuge": 2,
            "washer": 2,
        },
        max_wait_prob=0.65,
        max_wait_range=(6, 14),
        deadline_prob=0.7,
        deadline_slack_factor=1.6,
    )
    inst_120 = _sample_from_config(overnight_cfg, "overnight", 2026, 2026, "overnight_120")

    t0 = time.perf_counter()
    cold_120 = solve_cpsat(
        inst_120, time_limit=1.5, num_workers=2, seed=0, hard_deadlines=False, warm_start=False
    )
    cold_120_ms = (time.perf_counter() - t0) * 1000.0
    cold_120_chk = check_schedule(inst_120, cold_120)
    cold_120_m = compute_metrics(inst_120, cold_120, check=cold_120_chk)

    t0 = time.perf_counter()
    warm_120 = solve_cpsat(
        inst_120,
        time_limit=1.5,
        num_workers=2,
        seed=0,
        hard_deadlines=False,
        warm_start=True,
        rollout_batch_size=256,
    )
    warm_120_ms = (time.perf_counter() - t0) * 1000.0
    warm_120_chk = check_schedule(inst_120, warm_120)
    warm_120_m = compute_metrics(inst_120, warm_120, check=warm_120_chk)

    overnight_report = {
        "instance": inst_120.name,
        "num_jobs": len(inst_120.jobs),
        "total_operations": inst_120.total_operations,
        "lower_bound": makespan_lower_bound(inst_120),
        "cold_cpsat_1_5s": {
            "status": cold_120.status,
            "makespan": cold_120_m.makespan,
            "total_tardiness": cold_120_m.total_tardiness,
            "soft_objective": (
                cold_120_m.makespan + 10 * cold_120_m.total_tardiness
                if cold_120_m.makespan is not None
                else None
            ),
            "max_wait_violations": cold_120_chk.counts_by_kind().get("max_wait", 0),
            "latency_ms": round(cold_120_ms, 2),
        },
        "batched_256_warm_cpsat_1_5s": {
            "status": warm_120.status,
            "makespan": warm_120_m.makespan,
            "total_tardiness": warm_120_m.total_tardiness,
            "soft_objective": (
                warm_120_m.makespan + 10 * warm_120_m.total_tardiness
                if warm_120_m.makespan is not None
                else None
            ),
            "max_wait_violations": warm_120_chk.counts_by_kind().get("max_wait", 0),
            "latency_ms": round(warm_120_ms, 2),
        },
    }
    print(f"  [overnight_120] cold={overnight_report['cold_cpsat_1_5s']} -> warm={overnight_report['batched_256_warm_cpsat_1_5s']}")

    # Live Hardware Delay & Offline Contingency Repair Benchmark
    print("Benchmarking 240 live hardware delay & contingency repair scenarios...")
    live_repair_report = run_live_repair_benchmark(seed=2026)
    r10_live = live_repair_report["r10_live_instrument_delay_repair"]
    print(
        f"  [live_repair] recoverable={r10_live['recoverable_repaired_count']}/{live_repair_report['recoverable_scenarios']} "
        f"| SAFE_HOLD={r10_live['doomed_safe_hold_caught_count']}/{live_repair_report['doomed_upstream_scenarios']} "
        f"| max_wait_viols={r10_live['max_wait_violations']} "
        f"| p50={r10_live['latency_p50_ms']}ms, p99={r10_live['latency_p99_ms']}ms, max={r10_live['latency_max_ms']}ms"
    )

    # Aggregate 64-instance grand summary across v1 (30) + planted (20) + open (14)
    all_64 = v1_insts + planted_insts + open_all
    payload = {
        "round": "R10",
        "repo": "labshift",
        "layer": "L5",
        "branch": "perf/r10-batched-rollout-lns-and-live-repair",
        "config": {
            "rollout_batch_size": 256,
            "solver_time_limit_s": tl,
            "cpsat_workers": 2,
            "total_static_instances": len(all_64),
            "total_live_repair_scenarios": live_repair_report["total_scenarios"],
        },
        "suites": suite_reports,
        "overnight_120_stress": overnight_report,
        "live_delay_repair_240": live_repair_report,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote R10 benchmark telemetry to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
