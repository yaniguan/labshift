"""Command-line interface for labshift."""

from __future__ import annotations

from dataclasses import replace

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path

from labshift.bench import (
    SOLVER_CHOICES,
    collect_instance_paths,
    compute_paired_summary,
    format_benchmark_table,
    run_benchmark,
    solve_instance,
)
from labshift.checker import check_schedule
from labshift.feasibility import structural_infeasibilities
from labshift.gantt import render_gantt
from labshift.generator import (
     DEFAULT_SUITE_PRESETS,
    PLANTED_SUITE_PRESETS,
    PRESETS,
    generate_benchmark_suite,
    generate_instance,
)
from labshift.metrics import compute_metrics
from labshift.models import Instance, Schedule


def _positive_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {raw!r}")
    return val


def _min_int(minimum: int) -> Callable[ [str], int ]:
    def _validator(raw: str) -> int:
        try:
            val = int(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
        if val < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, got {val}")
        return val

    return _validator


def _add_solver_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--time-limit",
        type=_positive_float,
        default=5.0,
        help="Time limit in seconds (> 0) for cpsat/lns/pyjobshop (default: 5.0).",
    )
    parser.add_argument(
        "--workers",
        type=_min_int(1),
        default=4,
        help="Number of search workers (>= 1, default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for search determinism.",
    )
    parser.add_argument(
        "--tie-break-flow",
        action="store_true",
        help="Minimize total job flow time as a secondary tie-breaker in cpsat.",
    )
    parser.add_argument(
        "--soft-deadlines",
        action="store_true",
        help="Relax hard job deadlines in cpsat/pyjobshop and penalize total tardiness instead.",
    )


def _add_strict_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Refuse to solve instances with provable structural infeasibilities (exit 1); "
            "deadline checks are skipped under --soft-deadlines."
        ),
    )


def _report_structural(insts: list[tuple[str, Instance]], *, soft_deadlines: bool) -> bool:
    """Print structural infeasibilities per instance; return True if any were found."""
    found = False
    for label, inst in insts:
        flags = [
            v
            for v in structural_infeasibilities(inst)
            if not (soft_deadlines and v.kind == "deadline_lt_chain")
        ]
        if not flags:
            continue
        found = True
        print(f"{label}: structurally infeasible ({len(flags)} violation(s))")
        for v in flags:
            print(f"- [{v.kind}] {v.message}")
    return found


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="labshift",
        description="Synthetic lab scheduling and planning benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    solve_p = sub.add_parser("solve", help="Solve one instance and output or save a Schedule JSON.")
    solve_p.add_argument("instance", help="Path to instance JSON file.")
    solve_p.add_argument(
        "--solver",
        choices=SOLVER_CHOICES,
        default="cpsat",
        help="Solver to run (default: cpsat).",
    )
    _add_solver_options(solve_p)
    _add_strict_option(solve_p)
    solve_p.add_argument("--out", help="Output file path for solved Schedule JSON.")

    bench_p = sub.add_parser("bench", help="Run a solver on a benchmark file or directory.")
    bench_p.add_argument("target", help="Path to a JSON instance or directory of instances.")
    bench_p.add_argument(
        "--solver",
        choices=SOLVER_CHOICES,
        required=True,
        help="Solver to evaluate.",
    )
    bench_p.add_argument(
        "--compare",
        choices=SOLVER_CHOICES,
        default=None,
        help="Optional second solver to evaluate for paired feasible makespan comparison.",
    )
    _add_solver_options(bench_p)
    _add_strict_option(bench_p)
    bench_p.add_argument(
        "--out-dir",
        help="Optional directory to save per-instance Schedule JSON files.",
    )
    bench_p.add_argument(
        "--json",
        dest="json_out",
        help="Optional output path to save benchmark summary metrics as JSON.",
    )

    gantt_p = sub.add_parser("gantt", help="Print an ASCII Gantt chart for one instance.")
    gantt_p.add_argument("instance", help="Path to instance JSON file.")
    gantt_p.add_argument(
        "--solver",
        choices=SOLVER_CHOICES,
        default="cpsat",
        help="Solver to run if --schedule is not given (default: cpsat).",
    )
    _add_solver_options(gantt_p)
    gantt_p.add_argument("--schedule", help="Optional precomputed schedule JSON file.")
    gantt_p.add_argument(
        "--save-schedule",
        help="Optional output path to save the solved schedule JSON.",
    )
    gantt_p.add_argument(
        "--width",
        type=_min_int(10),
        default=60,
        help="Chart width in characters (>= 10, default: 60).",
    )

    gen_p = sub.add_parser("generate", help="Generate synthetic scheduling instance(s).")
    gen_p.add_argument(
        "--preset",
        choices=tuple(PRESETS),
        default="small",
        help="Instance size preset (default: small).",
    )
    gen_p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed. Default: 2100 with --suite-dir --planted, 1000 with --suite-dir, else 0.",
    )
    gen_p.add_argument("--out", help="Output JSON file path for a single instance.")
    gen_p.add_argument(
        "--suite-dir",
        help="Output directory to write a benchmark suite.",
    )
    gen_p.add_argument(
        "--count",
        type=_min_int(1),
        default=10,
        help="Instances per preset when using --suite-dir (>= 1, default: 10).",
    )
    gen_p.add_argument(
        "--ensure-feasible",
        action="store_true",
        help="Verify generated instances are feasible (widening tight windows if needed).",
    )
    gen_p.add_argument(
        "--planted",
        action="store_true",
        help="Construct a packed feasible schedule first and derive tight windows/deadlines.",
    )
    gen_p.add_argument(
        "--witness-out",
        help="Optional output Schedule JSON path for the planted witness (single instance).",
    )
    gen_p.add_argument(
        "--witness-dir",
        help="Optional separate directory to save planted witness Schedule JSON files with --suite-dir.",
    )

    traj_p = sub.add_parser(
        "trajectory",
        help="Apply time padding, solve, report robot duty cycle, and export a training trajectory.",
    )
    traj_p.add_argument("instance", help="Path to instance JSON file.")
    traj_p.add_argument(
        "--solver",
        choices=SOLVER_CHOICES,
        default="greedy_repair",
        help="Solver to run (default: greedy_repair).",
    )
    _add_solver_options(traj_p)
    traj_p.add_argument("--no-pad", action="store_true", help="Skip time padding.")
    traj_p.add_argument(
        "--tight-slack",
        type=_min_int(0),
        default=0,
        help="Max minutes between a time-critical op and its neighbours (default: 0).",
    )
    traj_p.add_argument("--out", help="Append the protocol-trajectory/v1 record to this JSONL file.")
    traj_p.add_argument("--padded-instance-out", help="Optional path to save the padded instance JSON.")

    chk_p = sub.add_parser("check", help="Validate a schedule JSON against an instance JSON.")
    chk_p.add_argument("instance", help="Path to instance JSON file.")
    chk_p.add_argument("schedule", help="Path to schedule JSON file.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "solve":
        inst = Instance.load_json(args.instance)
        if args.strict and _report_structural(
            [(args.instance, inst)], soft_deadlines=args.soft_deadlines
        ):
            return 1
        sched = solve_instance(
            inst,
            solver=args.solver,
            time_limit=args.time_limit,
            num_workers=args.workers,
            seed=args.seed,
            tie_break_flow=args.tie_break_flow,
            hard_deadlines=not args.soft_deadlines,
        )
        check = check_schedule(inst, sched)
        metrics = compute_metrics(inst, sched, check=check)
        if args.out:
            sched.save_json(args.out)
            print(
                f"Wrote {args.out} (status={sched.status}, "
                f"feasible={check.feasible}, makespan={metrics.makespan})"
            )
        else:
            print(json.dumps(sched.to_dict(), indent=2))
        return 0 if sched.status not in ("INFEASIBLE", "UNKNOWN", "MODEL_INVALID") else 1

    if args.command == "bench":
        if args.strict and _report_structural(
            [(str(p), Instance.load_json(p)) for p in collect_instance_paths(args.target)],
            soft_deadlines=args.soft_deadlines,
        ):
            return 1
        rows = run_benchmark(
            args.target,
            solver=args.solver,
            time_limit=args.time_limit,
            num_workers=args.workers,
            seed=args.seed,
            tie_break_flow=args.tie_break_flow,
            hard_deadlines=not args.soft_deadlines,
            out_dir=args.out_dir,
        )
        baseline_rows = None
        if args.compare is not None:
            baseline_rows = run_benchmark(
                args.target,
                solver=args.compare,
                time_limit=args.time_limit,
                num_workers=args.workers,
                seed=args.seed,
                tie_break_flow=args.tie_break_flow,
                hard_deadlines=not args.soft_deadlines,
            )
        print(format_benchmark_table(rows, baseline_rows=baseline_rows))
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload: dict[str, object] = {
                "solver": args.solver,
                "count": len(rows),
                "feasible_count": sum(1 for r in rows if r.metrics.feasible),
                "solved_count": sum(1 for r in rows if r.metrics.makespan is not None),
                "rows": [r.to_dict() for r in rows],
            }
            if baseline_rows is not None:
                payload["paired_comparison"] = compute_paired_summary(rows, baseline_rows)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.command == "gantt":
        inst = Instance.load_json(args.instance)
        if args.schedule:
            sched = Schedule.load_json(args.schedule)
        else:
            sched = solve_instance(
                inst,
                solver=args.solver,
                time_limit=args.time_limit,
                num_workers=args.workers,
                seed=args.seed,
                tie_break_flow=args.tie_break_flow,
                hard_deadlines=not args.soft_deadlines,
            )
        if args.save_schedule:
            sched.save_json(args.save_schedule)
        print(render_gantt(inst, sched, width=args.width))
        return 0

    if args.command == "generate":
        if args.suite_dir:
            default_base = 2100 if args.planted else 1000
            suite_presets = PLANTED_SUITE_PRESETS if args.planted else DEFAULT_SUITE_PRESETS
            written = generate_benchmark_suite(
                args.suite_dir,
                count_per_preset=args.count,
                base_seed=default_base if args.seed is None else args.seed,
                presets=suite_presets,
                ensure_feasible=args.ensure_feasible,
                planted=args.planted,
                witness_dir=args.witness_dir,
            )
            print(f"Generated {len(written)} instances in {Path(args.suite_dir)}")
            return 0
        inst = generate_instance(
            preset=args.preset,
            seed=0 if args.seed is None else args.seed,
            ensure_feasible=args.ensure_feasible,
            planted=args.planted,
            witness_out=args.witness_out,
        )
        if args.out:
            inst.save_json(args.out)
            print(f"Wrote {args.out}")
        else:
            print(json.dumps(inst.to_dict(), indent=2))
        return 0

    if args.command == "trajectory":
        from labshift.padding import TimePaddingPolicy, apply_time_padding
        from labshift.trajectory import schedule_to_trajectory

        orig_inst = Instance.load_json(args.instance)
        inst = orig_inst
        pad_dict = None
        if not args.no_pad:
            inst, report = apply_time_padding(orig_inst, TimePaddingPolicy(tight_slack=args.tight_slack))
            pad_dict = report.to_dict()
            if args.padded_instance_out:
                inst.save_json(args.padded_instance_out)
        sched = solve_instance(
            inst,
            solver=args.solver,
            time_limit=args.time_limit,
            num_workers=args.workers,
            seed=args.seed,
            tie_break_flow=args.tie_break_flow,
            hard_deadlines=not args.soft_deadlines,
        )
        check_padded = check_schedule(inst, sched)
        orig_dur = {(j.job_id, i): op.duration for j in orig_inst.jobs for i, op in enumerate(j.ops)}
        orig_sched = replace(
            sched,
            ops=tuple(
                replace(op, end=op.start + orig_dur[(op.job_id, op.op_index)])
                for op in sched.ops
            ),
        )
        check_orig = check_schedule(orig_inst, orig_sched)
        both_feasible = check_padded.feasible and check_orig.feasible
        record = schedule_to_trajectory(inst, sched, padding=pad_dict)
        record["metrics"]["feasible_padded"] = check_padded.feasible
        record["metrics"]["feasible_original"] = check_orig.feasible
        record["metrics"]["feasible"] = both_feasible
        if args.out:
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        summary = {k: v for k, v in record["metrics"].items() if k != "per_protocol"}
        if pad_dict is not None:
            summary["padding"] = {k: v for k, v in pad_dict.items() if not isinstance(v, list)}
            summary["padding"]["tight_ops"] = len(pad_dict["tight_ops"])
        print(json.dumps(summary, indent=2))
        return 0 if both_feasible else 1

    if args.command == "check":
        inst = Instance.load_json(args.instance)
        sched = Schedule.load_json(args.schedule)
        result = check_schedule(inst, sched)
        metrics = compute_metrics(inst, sched, check=result)
        print(
            f"feasible={result.feasible} makespan={metrics.makespan} "
            f"violations={metrics.total_violations}"
        )
        for v in result.violations:
            print(f"- [{v.kind}] {v.message}")
        return 0 if result.feasible else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
