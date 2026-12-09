"""Duration-noise execution benchmark (status-dependency dispatch vs rigid timetables).

For every instance a plan is made once (CP-SAT by default), then executed with
``labshift.execution.execute_plan`` under lognormal duration noise
``max(1, round(d * exp(N(0, sigma))))`` for each sigma and seed. The same realized
durations are used for every policy at a given (instance, sigma, seed), so policy
comparisons are paired.

Splits: the 30 v1 instances (``benchmarks/*.json``), the 20 planted instances
(``benchmarks/planted/*.json``) and the R10 ``overnight_120`` stress instance.

Writes ``results/duration_noise.json``.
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
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from labshift.bench import collect_instance_paths  # noqa: E402
from labshift.checker import check_schedule  # noqa: E402
from labshift.execution import (  # noqa: E402
    ExecutionResult,
    execute_plan,
    lognormal_duration_sampler,
    sample_realized_durations,
)
from labshift.generator import PresetConfig, _sample_from_config  # noqa: E402
from labshift.greedy import solve_greedy_repair  # noqa: E402
from labshift.models import Instance, Schedule  # noqa: E402

FAST_POLICIES: tuple[str, ...] = ("rigid", "status", "status_gated", "status_repair")


def overnight_120_instance() -> Instance:
    """Rebuild the R10 ``overnight_120`` instance (same config and seed as R10)."""
    cfg = PresetConfig(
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
    return _sample_from_config(cfg, "overnight", 2026, 2026, "overnight_120")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def make_plan(
    inst: Instance, planner: str, time_limit: float, workers: int, *, overnight: bool
) -> Schedule:
    if planner == "greedy_repair":
        return solve_greedy_repair(inst)
    from labshift.cpsat import solve_cpsat

    if overnight:
        return solve_cpsat(
            inst,
            time_limit=1.5,
            num_workers=2,
            seed=0,
            hard_deadlines=False,
            warm_start=True,
            rollout_batch_size=256,
        )
    return solve_cpsat(inst, time_limit=time_limit, num_workers=workers, seed=0)


def _aggregate(results: list[ExecutionResult]) -> dict[str, Any]:
    lats = [lat for r in results for lat in r.decision_latencies_ms]
    events = sum(r.events for r in results)
    n = len(results)
    return {
        "runs": n,
        "zero_window_violation_rate": round(
            sum(1 for r in results if r.max_wait_violations == 0) / max(1, n), 4
        ),
        "zero_checker_violation_rate": round(
            sum(1 for r in results if r.total_violations == 0) / max(1, n), 4
        ),
        "mean_max_wait_violations": round(
            statistics.mean(r.max_wait_violations for r in results), 4
        ) if results else None,
        "mean_deadline_violations": round(
            statistics.mean(r.deadline_violations for r in results), 4
        ) if results else None,
        "mean_makespan_ratio": round(
            statistics.mean(r.makespan_ratio for r in results), 4
        ) if results else None,
        "mean_realized_makespan": round(
            statistics.mean(r.realized_makespan for r in results), 2
        ) if results else None,
        "events": events,
        "replan_triggers": sum(r.replan_triggers for r in results),
        "replans_adopted": sum(r.replans_adopted for r in results),
        "replan_trigger_rate_per_event": round(
            sum(r.replan_triggers for r in results) / max(1, events), 4
        ),
        "latency_p50_ms": round(_percentile(lats, 50), 4),
        "latency_p99_ms": round(_percentile(lats, 99), 4),
        "latency_max_ms": round(max(lats), 4) if lats else 0.0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    splits: dict[str, list[Instance]] = {
        "v1_suite_30": [Instance.load_json(p) for p in collect_instance_paths(REPO_ROOT / "benchmarks")],
        "planted_20": [
            Instance.load_json(p) for p in collect_instance_paths(REPO_ROOT / "benchmarks" / "planted")
        ],
    }
    if not args.skip_overnight:
        splits["overnight_120"] = [overnight_120_instance()]
    if args.limit_instances:
        splits = {k: v[: args.limit_instances] for k, v in splits.items()}

    report: dict[str, Any] = {
        "benchmark": "duration_noise_execution",
        "config": {
            "sigmas": args.sigmas,
            "seeds": args.seeds,
            "planner": args.planner,
            "plan_time_limit_s": args.plan_time_limit,
            "plan_workers": args.workers,
            "overnight_planner": "cpsat warm_start rollout 256, 1.5 s, 2 workers, soft deadlines",
            "noise": "max(1, round(d * exp(N(0, sigma))))",
            "policies": list(FAST_POLICIES),
            "resolve_subset": {
                "policy": "cpsat_resolve",
                "split": "v1_suite_30",
                "preset": args.resolve_preset,
                "instances": args.resolve_instances,
                "sigma": 0.2,
                "seeds": args.resolve_seeds,
                "cpsat_time_limit_s": args.resolve_time_limit,
                "cpsat_workers": args.workers,
            },
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
        "splits": {},
    }

    for split, insts in splits.items():
        print(f"[{split}] planning {len(insts)} instances ...", flush=True)
        plans: dict[str, Schedule] = {}
        plan_rows: dict[str, Any] = {}
        for inst in insts:
            t0 = time.perf_counter()
            plan = make_plan(
                inst, args.planner, args.plan_time_limit, args.workers,
                overnight=(split == "overnight_120"),
            )
            chk = check_schedule(inst, plan)
            plans[inst.name] = plan
            plan_rows[inst.name] = {
                "status": plan.status,
                "makespan": max((s.end for s in plan.ops), default=None),
                "violations": chk.counts_by_kind(),
                "plan_time_s": round(time.perf_counter() - t0, 3),
            }
        feas_ms = [r["makespan"] for r in plan_rows.values() if not r["violations"]]
        split_out: dict[str, Any] = {
            "instances": len(insts),
            "plans_feasible": len(feas_ms),
            "plan_mean_makespan": round(statistics.mean(feas_ms), 2) if feas_ms else None,
            "plan_hard_violation_instances": sum(
                1 for r in plan_rows.values()
                if any(k != "deadline" for k in r["violations"])
            ),
            "plans": plan_rows,
            "zero_noise": {},
            "by_sigma": {},
        }
        for pol in FAST_POLICIES:
            zres = [execute_plan(inst, plans[inst.name], pol, seed=0) for inst in insts]
            split_out["zero_noise"][pol] = _aggregate(zres)

        for sigma in args.sigmas:
            sampler = lognormal_duration_sampler(sigma)
            per_pol: dict[str, list[ExecutionResult]] = {p: [] for p in FAST_POLICIES}
            t_sig = time.perf_counter()
            for inst in insts:
                for seed in range(args.seeds):
                    real = sample_realized_durations(inst, sampler, seed)
                    for pol in FAST_POLICIES:
                        per_pol[pol].append(
                            execute_plan(
                                inst, plans[inst.name], pol, seed=seed, realized_durations=real
                            )
                        )
            sig_out = {pol: _aggregate(res) for pol, res in per_pol.items()}
            split_out["by_sigma"][str(sigma)] = sig_out
            print(
                f"  sigma={sigma}: "
                + ", ".join(
                    f"{p} win0={v['zero_window_violation_rate']} ratio={v['mean_makespan_ratio']}"
                    f" p99={v['latency_p99_ms']}ms"
                    for p, v in sig_out.items()
                )
                + f" ({time.perf_counter() - t_sig:.1f}s)",
                flush=True,
            )

        if split == "v1_suite_30" and args.resolve_seeds > 0 and args.planner == "cpsat":
            sub = [i for i in insts if i.preset == args.resolve_preset][: args.resolve_instances]
            sampler = lognormal_duration_sampler(0.2)
            res_d: list[ExecutionResult] = []
            res_c: list[ExecutionResult] = []
            for inst in sub:
                for seed in range(args.resolve_seeds):
                    real = sample_realized_durations(inst, sampler, seed)
                    res_d.append(
                        execute_plan(
                            inst, plans[inst.name], "cpsat_resolve", seed=seed,
                            realized_durations=real,
                            cpsat_time_limit=args.resolve_time_limit,
                            cpsat_workers=args.workers,
                        )
                    )
                    res_c.append(
                        execute_plan(
                            inst, plans[inst.name], "status_repair", seed=seed,
                            realized_durations=real,
                        )
                    )
            split_out["resolve_subset_sigma_0.2"] = {
                "instances": [i.name for i in sub],
                "cpsat_resolve": _aggregate(res_d),
                "status_repair_same_runs": _aggregate(res_c),
            }
            print(f"  cpsat_resolve subset: {split_out['resolve_subset_sigma_0.2']['cpsat_resolve']}")

        report["splits"][split] = split_out

    # Literal evaluation of the issue's success / kill statements at sigma 0.2.
    evals: dict[str, Any] = {}
    for split in ("v1_suite_30", "planted_20"):
        s_out = report["splits"].get(split, {}).get("by_sigma", {}).get("0.2")
        if not s_out:
            continue
        c = s_out["status_repair"]
        b = s_out["status"]
        a = s_out["rigid"]
        evals[split] = {
            "c_zero_window_rate_ge_0_95": c["zero_window_violation_rate"] >= 0.95,
            "c_mean_makespan_within_10pct": c["mean_makespan_ratio"] <= 1.10,
            "c_p99_latency_lt_20ms": c["latency_p99_ms"] < 20.0,
            "b_matches_c_zero_window_rate": b["zero_window_violation_rate"]
            >= c["zero_window_violation_rate"],
            "a_breaks_at_least_one_window": a["zero_window_violation_rate"] < 1.0,
        }
    report["criteria_sigma_0.2"] = evals
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--planner", choices=("cpsat", "greedy_repair"), default="cpsat")
    parser.add_argument("--plan-time-limit", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-overnight", action="store_true")
    parser.add_argument("--limit-instances", type=int, default=0)
    parser.add_argument("--resolve-instances", type=int, default=10)
    parser.add_argument("--resolve-preset", default="medium")
    parser.add_argument("--resolve-seeds", type=int, default=5)
    parser.add_argument("--resolve-time-limit", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "duration_noise.json")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    report = run(args)
    report["total_time_s"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} in {report['total_time_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
