"""Shared-condition batching benchmark on the tagged planted suite.

``--build`` regenerates ``benchmarks/batched_planted/*.json`` (tagged instances with the
optional ``batching`` / ``condition_key`` extension) and
``benchmarks/batched_planted_witnesses/*.schedule.json`` from the committed 20-instance
planted suite via ``generate_batched_planted_instance`` (seed = the planted instance seed).

The benchmark then runs, on every tagged instance:

  - the planted witness,
  - batching-unaware ``cpsat`` and ``greedy_repair`` (unchanged solvers),
  - ``sequential`` (one job at a time),
  - batching-aware ``greedy_batching`` and ``cpsat_batching``,

and reports feasibility under ``check_schedule``, batching / window / deadline violations,
and makespan versus the witness. ``--v1-check`` also runs ``cpsat_batching`` on the 30
untagged v1 instances (empty spec) as a no-regression check against plain ``cpsat``.

Writes ``results/batching_planted.json``.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from labshift.batching import (  # noqa: E402
    BatchingSpec,
    check_batched_schedule,
    generate_batched_planted_instance,
    load_batched_instance,
    save_batched_instance,
    solve_greedy_batching,
    solve_sequential,
)
from labshift.bench import collect_instance_paths  # noqa: E402
from labshift.greedy import solve_greedy_repair  # noqa: E402
from labshift.models import Instance, Schedule  # noqa: E402

SUITE_DIR = REPO_ROOT / "benchmarks" / "batched_planted"
WITNESS_DIR = REPO_ROOT / "benchmarks" / "batched_planted_witnesses"


def build_suite(suite_dir: Path = SUITE_DIR, witness_dir: Path = WITNESS_DIR) -> list[Path]:
    out: list[Path] = []
    for path in collect_instance_paths(REPO_ROOT / "benchmarks" / "planted"):
        base = Instance.load_json(path)
        seed = base.seed if base.seed is not None else 0
        inst, spec, witness = generate_batched_planted_instance(base, seed)
        target = suite_dir / f"{inst.name}.json"
        save_batched_instance(target, inst, spec)
        witness.save_json(witness_dir / f"{inst.name}.schedule.json")
        out.append(target)
    return out


def _row(inst: Instance, spec: BatchingSpec, sched: Schedule, wall_s: float) -> dict[str, Any]:
    if not sched.ops:
        return {"status": sched.status, "has_schedule": False, "time_s": round(wall_s, 3)}
    chk = check_batched_schedule(inst, spec, sched)
    counts = chk.counts_by_kind()
    base_viol = {k: v for k, v in counts.items() if k != "batching"}
    return {
        "status": sched.status,
        "has_schedule": True,
        "makespan": max(s.end for s in sched.ops),
        "feasible_ignoring_batching": not base_viol,
        "feasible_with_batching": chk.feasible,
        "batching_violations": counts.get("batching", 0),
        "window_violations": counts.get("max_wait", 0) + counts.get("min_wait", 0),
        "deadline_violations": counts.get("deadline", 0),
        "other_violations": sum(
            v for k, v in counts.items() if k not in ("batching", "max_wait", "min_wait", "deadline")
        ),
        "time_s": round(wall_s, 3),
    }


def _summary(rows: list[dict[str, Any]], witness_ms: dict[str, int]) -> dict[str, Any]:
    n = len(rows)
    feas = [r for r in rows if r.get("feasible_with_batching")]
    gaps = [
        100.0 * (r["makespan"] - witness_ms[r["instance"]]) / witness_ms[r["instance"]]
        for r in feas
    ]
    with_sched = [r for r in rows if r.get("has_schedule")]
    return {
        "instances": n,
        "feasible_with_batching": len(feas),
        "feasible_ignoring_batching": sum(1 for r in rows if r.get("feasible_ignoring_batching")),
        "mean_batching_violations_per_instance": round(
            statistics.mean(r["batching_violations"] for r in with_sched), 3
        ) if with_sched else None,
        "instances_with_batching_violations": sum(
            1 for r in with_sched if r["batching_violations"] > 0
        ),
        "total_window_violations": sum(r["window_violations"] for r in with_sched),
        "total_deadline_violations": sum(r["deadline_violations"] for r in with_sched),
        "mean_makespan_feasible_only": round(statistics.mean(r["makespan"] for r in feas), 2)
        if feas else None,
        "mean_makespan_all_schedules": round(statistics.mean(r["makespan"] for r in with_sched), 2)
        if with_sched else None,
        "mean_gap_vs_witness_pct_feasible_only": round(statistics.mean(gaps), 3) if gaps else None,
        "max_gap_vs_witness_pct_feasible_only": round(max(gaps), 3) if gaps else None,
        "total_time_s": round(sum(r["time_s"] for r in rows), 3),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    from labshift.batch_cpsat import solve_cpsat_batching
    from labshift.cpsat import solve_cpsat

    paths = collect_instance_paths(SUITE_DIR)
    if args.limit_instances:
        paths = paths[: args.limit_instances]
    solvers = (
        "witness", "sequential", "greedy_repair", "cpsat", "greedy_batching", "cpsat_batching"
    )
    per_solver: dict[str, list[dict[str, Any]]] = {s: [] for s in solvers}
    witness_ms: dict[str, int] = {}
    tag_stats: list[dict[str, Any]] = []
    for path in paths:
        inst, spec = load_batched_instance(path)
        witness = Schedule.load_json(WITNESS_DIR / f"{inst.name}.schedule.json")
        witness_ms[inst.name] = max(s.end for s in witness.ops)
        keys_by_inst: dict[str, set[str]] = {}
        for (jid, idx), ck in spec.condition_keys.items():
            instr = next(j for j in inst.jobs if j.job_id == jid).ops[idx].instrument
            keys_by_inst.setdefault(instr, set()).add(ck)
        tag_stats.append(
            {
                "instance": inst.name,
                "batch_capacity": spec.batch_capacity,
                "condition_keys_per_pool": {k: len(v) for k, v in sorted(keys_by_inst.items())},
                "tagged_ops": len(spec.condition_keys),
            }
        )
        runs: dict[str, Any] = {
            "witness": lambda: witness,
            "sequential": lambda: solve_sequential(inst),
            "greedy_repair": lambda: solve_greedy_repair(inst),
            "cpsat": lambda: solve_cpsat(
                inst, time_limit=args.time_limit, num_workers=args.workers, seed=0
            ),
            "greedy_batching": lambda: solve_greedy_batching(inst, spec),
            "cpsat_batching": lambda: solve_cpsat_batching(
                inst, spec, time_limit=args.time_limit, num_workers=args.workers, seed=0
            ),
        }
        line = []
        for name in solvers:
            t0 = time.perf_counter()
            sched = runs[name]()
            row = _row(inst, spec, sched, time.perf_counter() - t0)
            row["instance"] = inst.name
            per_solver[name].append(row)
            line.append(
                f"{name}={row.get('makespan')}/b{row.get('batching_violations')}"
                f"/w{row.get('window_violations')}/d{row.get('deadline_violations')}"
            )
        print(f"[{inst.name}] " + " ".join(line), flush=True)

    report: dict[str, Any] = {
        "benchmark": "batching_planted",
        "config": {
            "suite": "benchmarks/batched_planted (derived from benchmarks/planted)",
            "time_limit_s": args.time_limit,
            "workers": args.workers,
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
        "tagging": tag_stats,
        "summary": {name: _summary(rows, witness_ms) for name, rows in per_solver.items()},
        "per_instance": per_solver,
    }

    if args.v1_check:
        v1_rows: list[dict[str, Any]] = []
        empty = BatchingSpec()
        for path in collect_instance_paths(REPO_ROOT / "benchmarks"):
            inst = Instance.load_json(path)
            t0 = time.perf_counter()
            b = solve_cpsat_batching(
                inst, empty, time_limit=args.time_limit, num_workers=args.workers, seed=0
            )
            tb = time.perf_counter() - t0
            t0 = time.perf_counter()
            c = solve_cpsat(inst, time_limit=args.time_limit, num_workers=args.workers, seed=0)
            tc = time.perf_counter() - t0
            v1_rows.append(
                {
                    "instance": inst.name,
                    "cpsat_batching": _row(inst, empty, b, tb),
                    "cpsat": _row(inst, empty, c, tc),
                }
            )
            print(f"[v1 {inst.name}] batching={v1_rows[-1]['cpsat_batching'].get('makespan')} "
                  f"cpsat={v1_rows[-1]['cpsat'].get('makespan')}", flush=True)
        for key in ("cpsat_batching", "cpsat"):
            feas = [r[key] for r in v1_rows if r[key].get("feasible_with_batching")]
            report.setdefault("v1_untagged_check", {})[key] = {
                "feasible": len(feas),
                "instances": len(v1_rows),
                "mean_makespan_feasible_only": round(
                    statistics.mean(r["makespan"] for r in feas), 2
                ) if feas else None,
            }
        report["v1_untagged_check"]["per_instance"] = v1_rows

    s = report["summary"]
    report["criteria"] = {
        "cpsat_batching_20_of_20_feasible": s["cpsat_batching"]["feasible_with_batching"]
        == s["cpsat_batching"]["instances"],
        "cpsat_batching_zero_batching_and_window_violations": (
            s["cpsat_batching"]["mean_batching_violations_per_instance"] == 0
            and s["cpsat_batching"]["total_window_violations"] == 0
        ),
        "cpsat_batching_within_5pct_of_witness": (
            s["cpsat_batching"]["max_gap_vs_witness_pct_feasible_only"] is not None
            and s["cpsat_batching"]["max_gap_vs_witness_pct_feasible_only"] <= 5.0
        ),
        "unaware_cpsat_ge_1_batching_violation_per_instance": (
            (s["cpsat"]["mean_batching_violations_per_instance"] or 0) >= 1.0
        ),
        "unaware_greedy_repair_ge_1_batching_violation_per_instance": (
            (s["greedy_repair"]["mean_batching_violations_per_instance"] or 0) >= 1.0
        ),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="regenerate the tagged suite first")
    parser.add_argument("--time-limit", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-instances", type=int, default=0)
    parser.add_argument("--v1-check", action="store_true")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "batching_planted.json")
    args = parser.parse_args(argv)
    if args.build:
        built = build_suite()
        print(f"built {len(built)} tagged instances in {SUITE_DIR.relative_to(REPO_ROOT)}")
    t0 = time.perf_counter()
    report = run(args)
    report["total_time_s"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(json.dumps(report["criteria"], indent=2))
    print(f"wrote {args.out} in {report['total_time_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
