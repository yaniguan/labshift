"""Online job insertion benchmark: freeze-and-append vs residual re-solve.

For each base instance a CP-SAT plan is made once. At 25%, 50% and 75% of its makespan a
new job, taken from another instance of the same preset, is inserted and re-planned with
``labshift.residual.insert_jobs`` under four policies:

  (a) ``append``      freeze the whole plan and fit the new job around it (first fit),
  (b) ``greedy``      greedy right-shift re-placement of every unstarted operation,
  (c) ``cpsat``       CP-SAT on ``residual_instance`` (1.5 s), incumbent = (a),
  (d) ``full_cpsat``  CP-SAT on the whole extended instance, nothing frozen (reference only).

Scenarios: 30 v1 instances x 3 fractions + overnight_120 x 3 fractions = 93.
Writes ``results/online_insertion.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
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

from bench_duration_noise import overnight_120_instance  # noqa: E402

from labshift.bench import collect_instance_paths  # noqa: E402
from labshift.checker import check_schedule  # noqa: E402
from labshift.generator import PresetConfig, _sample_from_config  # noqa: E402
from labshift.greedy import solve_greedy_repair  # noqa: E402
from labshift.models import Instance, Job, Schedule  # noqa: E402
from labshift.residual import (  # noqa: E402
    INSERTION_POLICIES,
    insert_jobs,
    shift_job_for_insertion,
)

FRACTIONS: tuple[float, ...] = (0.25, 0.5, 0.75)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _overnight_donor() -> Instance:
    """Same overnight preset as ``overnight_120`` with a different seed (donor of new jobs)."""
    base = overnight_120_instance()
    cfg = PresetConfig(
        num_jobs=8,
        ops_min=4,
        ops_max=5,
        release_max=240,
        capacities=dict(base.capacities),
        max_wait_prob=0.65,
        max_wait_range=(6, 14),
        deadline_prob=0.7,
        deadline_slack_factor=1.6,
    )
    return _sample_from_config(cfg, "overnight", 2027, 2027, "overnight_donor")


def _tardiness(inst: Instance, sched: Schedule) -> int:
    by_key = sched.by_key()
    tard = 0
    for job in inst.jobs:
        if job.deadline is not None and job.ops:
            last = by_key.get((job.job_id, len(job.ops) - 1))
            if last is not None:
                tard += max(0, last.end - job.deadline)
    return tard


def _plan(inst: Instance, overnight: bool, planner: str, time_limit: float, workers: int) -> Schedule:
    if planner == "greedy_repair":
        return solve_greedy_repair(inst)
    from labshift.cpsat import solve_cpsat

    if overnight:
        return solve_cpsat(
            inst, time_limit=1.5, num_workers=2, seed=0, hard_deadlines=False,
            warm_start=True, rollout_batch_size=256,
        )
    return solve_cpsat(inst, time_limit=time_limit, num_workers=workers, seed=0)


def build_scenarios(limit: int = 0, skip_overnight: bool = False) -> list[dict[str, Any]]:
    v1_paths = collect_instance_paths(REPO_ROOT / "benchmarks")
    v1 = [Instance.load_json(p) for p in v1_paths]
    by_preset: dict[str, list[Instance]] = {}
    for inst in v1:
        by_preset.setdefault(inst.preset or "?", []).append(inst)
    bases: list[tuple[Instance, Job, bool]] = []
    for inst in v1:
        sib = by_preset[inst.preset or "?"]
        donor = sib[(sib.index(inst) + 1) % len(sib)]
        bases.append((inst, donor.jobs[0], False))
    if limit:
        bases = bases[:limit]
    if not skip_overnight:
        bases.append((overnight_120_instance(), _overnight_donor().jobs[0], True))
    return [{"instance": b[0], "donor_job": b[1], "overnight": b[2]} for b in bases]


def run(args: argparse.Namespace) -> dict[str, Any]:
    scenarios = build_scenarios(args.limit_instances, args.skip_overnight)
    rows: list[dict[str, Any]] = []
    for sc in scenarios:
        inst: Instance = sc["instance"]
        t0 = time.perf_counter()
        plan = _plan(inst, sc["overnight"], args.planner, args.plan_time_limit, args.workers)
        plan_chk = check_schedule(inst, plan)
        plan_ms = max(s.end for s in plan.ops)
        print(
            f"[{inst.name}] plan {plan.status} makespan={plan_ms} "
            f"viol={plan_chk.counts_by_kind()} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        for frac in FRACTIONS:
            t_now = int(frac * plan_ms)
            new_job = shift_job_for_insertion(sc["donor_job"], t_now, "inserted_job")
            row: dict[str, Any] = {
                "instance": inst.name,
                "split": "overnight_120" if sc["overnight"] else "v1_suite_30",
                "fraction": frac,
                "t_now": t_now,
                "plan_makespan": plan_ms,
                "plan_violations": plan_chk.counts_by_kind(),
                "policies": {},
            }
            for pol in INSERTION_POLICIES:
                res = insert_jobs(
                    inst, plan, [new_job], t_now, policy=pol,
                    time_limit=args.time_limit, num_workers=args.workers, seed=0,
                )
                ms = max(s.end for s in res.schedule.ops)
                hard = {k: v for k, v in res.violations.items() if k != "deadline"}
                row["policies"][pol] = {
                    "makespan": ms,
                    "residual_makespan": ms - t_now,
                    "tardiness": _tardiness(res.instance, res.schedule),
                    "violations": res.violations,
                    "hard_violations": sum(hard.values()),
                    "max_wait_violations": res.violations.get("max_wait", 0),
                    "latency_ms": round(res.receipt.latency_ms, 3),
                    "status": res.receipt.status,
                    "fallback_used": res.receipt.fallback_used,
                    "frozen_ops": res.receipt.frozen_ops,
                    "pinned_ops": res.receipt.pinned_ops,
                    "rescheduled_ops": res.receipt.rescheduled_ops,
                }
            p = row["policies"]
            print(
                f"  t={t_now}: "
                + " ".join(
                    f"{k}={v['residual_makespan']}/{v['tardiness']}/{v['hard_violations']}"
                    for k, v in p.items()
                ),
                flush=True,
            )
            rows.append(row)

    summary: dict[str, Any] = {}
    for split in ("v1_suite_30", "overnight_120", "all"):
        sub = rows if split == "all" else [r for r in rows if r["split"] == split]
        if not sub:
            continue
        s_out: dict[str, Any] = {"scenarios": len(sub)}
        for pol in INSERTION_POLICIES:
            vals = [r["policies"][pol] for r in sub]
            lats = [v["latency_ms"] for v in vals]
            s_out[pol] = {
                "mean_residual_makespan": round(statistics.mean(v["residual_makespan"] for v in vals), 3),
                "mean_makespan": round(statistics.mean(v["makespan"] for v in vals), 3),
                "mean_tardiness": round(statistics.mean(v["tardiness"] for v in vals), 3),
                "scenarios_with_hard_violations": sum(1 for v in vals if v["hard_violations"] > 0),
                "max_wait_violations": sum(v["max_wait_violations"] for v in vals),
                "scenarios_with_deadline_violations": sum(
                    1 for v in vals if v["violations"].get("deadline", 0) > 0
                ),
                "fallback_count": sum(1 for v in vals if v["fallback_used"]),
                "latency_p50_ms": round(_percentile(lats, 50), 3),
                "latency_p99_ms": round(_percentile(lats, 99), 3),
            }
        a = s_out["append"]["mean_residual_makespan"]
        c = s_out["cpsat"]["mean_residual_makespan"]
        s_out["cpsat_vs_append_residual_makespan_reduction_pct"] = (
            round(100.0 * (a - c) / a, 3) if a else None
        )
        summary[split] = s_out

    return {
        "benchmark": "online_insertion",
        "config": {
            "fractions": list(FRACTIONS),
            "planner": args.planner,
            "plan_time_limit_s": args.plan_time_limit,
            "overnight_planner": "cpsat warm_start rollout 256, 1.5 s, 2 workers, soft deadlines",
            "insertion_time_limit_s": args.time_limit,
            "workers": args.workers,
            "deadlines": "soft (makespan + 10 * tardiness) for greedy/cpsat/full_cpsat",
            "new_job": "job_01 of the next instance of the same preset (overnight: seed 2027 donor)",
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
        "summary": summary,
        "scenarios": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", choices=("cpsat", "greedy_repair"), default="cpsat")
    parser.add_argument("--plan-time-limit", type=float, default=5.0)
    parser.add_argument("--time-limit", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-instances", type=int, default=0)
    parser.add_argument("--skip-overnight", action="store_true")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "online_insertion.json")
    args = parser.parse_args(argv)
    t0 = time.perf_counter()
    report = run(args)
    report["total_time_s"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {args.out} in {report['total_time_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
