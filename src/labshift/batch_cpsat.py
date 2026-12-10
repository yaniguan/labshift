"""Batching-aware OR-Tools CP-SAT model for shared-condition stations.

Each operation on a batched instrument is either a batch *leader* or joins exactly one
lower-indexed leader with the same ``condition_key`` (and therefore the same duration).
Joining forces identical starts; a leader holds at most ``batch_capacity - 1`` joiners; only
leaders occupy a chamber (optional intervals under ``NoOverlap`` / ``Cumulative`` with the
chamber count). Non-batched pools use ``Cumulative`` with their capacity. Windows, transfer
gaps, releases and deadlines follow ``solve_cpsat``.

Instances with a ``robot_arm`` pool or ``setup_times`` are not supported by this model yet.
"""

from __future__ import annotations

import time
from typing import Any

from labshift.batching import BatchingSpec, assign_batch_slots, solve_greedy_batching
from labshift.bounds import makespan_lower_bound
from labshift.checker import check_schedule
from labshift.models import Instance, Schedule, ScheduledOp


def solve_cpsat_batching(
    instance: Instance,
    spec: BatchingSpec,
    *,
    time_limit: float = 5.0,
    num_workers: int = 4,
    seed: int | None = 0,
    hard_deadlines: bool = True,
    warm_start: bool = True,
) -> Schedule:
    """Minimize makespan subject to batching, window, release and deadline constraints."""
    from ortools.sat.python import cp_model

    if "robot_arm" in instance.capacities:
        raise ValueError("solve_cpsat_batching does not support robot_arm instances yet.")
    if instance.setup_times:
        raise ValueError("solve_cpsat_batching does not support setup_times yet.")
    spec.validate(instance)
    t0 = time.perf_counter()

    horizon = max((j.release for j in instance.jobs), default=0)
    for job in instance.jobs:
        for idx, op in enumerate(job.ops):
            gap = 0
            if idx > 0:
                gap = max(
                    op.min_wait, instance.effective_transfer_time(job.ops[idx - 1].instrument, op)
                )
            horizon += op.duration + gap
    if hard_deadlines:
        horizon = max(horizon, max((j.deadline or 0 for j in instance.jobs), default=0))

    model = cp_model.CpModel()
    starts: dict[tuple[str, int], Any] = {}
    ends: dict[tuple[str, int], Any] = {}
    pool_ivs: dict[str, list[Any]] = {}
    batched_ops: dict[str, list[tuple[str, int]]] = {}
    job_ends: list[Any] = []

    for job in instance.jobs:
        for idx, op in enumerate(job.ops):
            key = (job.job_id, idx)
            ub = horizon
            if hard_deadlines and job.deadline is not None:
                ub = min(ub, job.deadline)
            s = model.new_int_var(job.release, max(job.release, ub - op.duration), f"s_{key}")
            e = model.new_int_var(job.release + op.duration, max(job.release + op.duration, ub), f"e_{key}")
            model.add(e == s + op.duration)
            starts[key] = s
            ends[key] = e
            if idx > 0:
                prev_e = ends[(job.job_id, idx - 1)]
                eff_t = instance.effective_transfer_time(job.ops[idx - 1].instrument, op)
                model.add(s >= prev_e + max(op.min_wait, eff_t))
                if op.max_wait is not None:
                    model.add(s <= prev_e + op.max_wait)
            if spec.is_batched(op.instrument):
                batched_ops.setdefault(op.instrument, []).append(key)
            else:
                iv = model.new_interval_var(s, op.duration, e, f"iv_{key}")
                pool_ivs.setdefault(op.instrument, []).append(iv)
        if job.ops:
            last_e = ends[(job.job_id, len(job.ops) - 1)]
            job_ends.append(last_e)
            if hard_deadlines and job.deadline is not None:
                model.add(last_e <= job.deadline)

    for inst, ivs in pool_ivs.items():
        cap = instance.capacities[inst]
        if cap == 1:
            model.add_no_overlap(ivs)
        else:
            model.add_cumulative(ivs, [1] * len(ivs), cap)

    job_map = {j.job_id: j for j in instance.jobs}
    leaders: dict[tuple[str, int], Any] = {}
    joins: dict[tuple[tuple[str, int], tuple[str, int]], Any] = {}
    for inst, keys in batched_ops.items():
        bc = spec.batch_capacity[inst]
        chambers = spec.chambers(instance, inst)
        lead_ivs: list[Any] = []
        for i, ki in enumerate(keys):
            dur_i = job_map[ki[0]].ops[ki[1]].duration
            lead = model.new_bool_var(f"lead_{ki}")
            leaders[ki] = lead
            lead_ivs.append(
                model.new_optional_interval_var(starts[ki], dur_i, ends[ki], lead, f"liv_{ki}")
            )
            cond_i = spec.key_of(ki)
            choice = [lead]
            if cond_i is not None and bc > 1:
                for kj in keys[:i]:
                    if spec.key_of(kj) != cond_i:
                        continue
                    if job_map[kj[0]].ops[kj[1]].duration != dur_i:
                        continue
                    lit = model.new_bool_var(f"join_{ki}_{kj}")
                    joins[(ki, kj)] = lit
                    model.add(starts[ki] == starts[kj]).only_enforce_if(lit)
                    choice.append(lit)
            model.add_exactly_one(choice)
        for kj in keys:
            members = [lit for (ki, kk), lit in joins.items() if kk == kj]
            if members:
                model.add(sum(members) <= (bc - 1) * leaders[kj])
        if chambers == 1:
            model.add_no_overlap(lead_ivs)
        else:
            model.add_cumulative(lead_ivs, [1] * len(lead_ivs), chambers)

    lb = makespan_lower_bound(instance)
    makespan = model.new_int_var(0, horizon, "makespan")
    model.add_max_equality(makespan, job_ends)
    model.add(makespan >= min(lb, horizon))
    model.minimize(makespan)

    if warm_start:
        hint = solve_greedy_batching(instance, spec, random_orders=8, seed=0 if seed is None else seed)
        chk = check_schedule(instance, hint)
        if chk.feasible or (not hard_deadlines and all(v.kind == "deadline" for v in chk.violations)):
            by_key = hint.by_key()
            for key, s_var in starts.items():
                model.add_hint(s_var, by_key[key].start)
                model.add_hint(ends[key], by_key[key].end)
            # Leaders: first member (in model order) of each (key, start) group.
            seen: dict[tuple[str, str | None, int], tuple[str, int]] = {}
            for inst, keys in batched_ops.items():
                counts: dict[tuple[str, int], int] = {}
                bc = spec.batch_capacity[inst]
                for k in keys:
                    g = (inst, spec.key_of(k), by_key[k].start)
                    lead_k = seen.get(g)
                    if (
                        lead_k is not None
                        and (k, lead_k) in joins
                        and counts.get(lead_k, 0) < bc - 1
                    ):
                        model.add_hint(leaders[k], 0)
                        for (ki, kj), lit in joins.items():
                            if ki == k:
                                model.add_hint(lit, 1 if kj == lead_k else 0)
                        counts[lead_k] = counts.get(lead_k, 0) + 1
                    else:
                        seen[g] = k
                        model.add_hint(leaders[k], 1)
                        for (ki, _), lit in joins.items():
                            if ki == k:
                                model.add_hint(lit, 0)
            model.add_hint(makespan, max(s.end for s in hint.ops))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.01, float(time_limit))
    solver.parameters.num_workers = int(num_workers)
    if seed is not None:
        solver.parameters.random_seed = int(seed)
    code = solver.solve(model)
    status = {
        cp_model.OPTIMAL: "OPTIMAL",
        cp_model.FEASIBLE: "FEASIBLE",
        cp_model.INFEASIBLE: "INFEASIBLE",
    }.get(code, "UNKNOWN")
    if code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Schedule(
            instance.name, "cpsat_batching", (), status=status,
            solve_time_s=time.perf_counter() - t0,
        )
    ops = []
    for job in instance.jobs:
        for idx, op in enumerate(job.ops):
            key = (job.job_id, idx)
            s_val = int(solver.value(starts[key]))
            ops.append(ScheduledOp(job.job_id, idx, op.instrument, s_val, s_val + op.duration, name=op.name))
    bound = solver.best_objective_bound
    sched = Schedule(
        instance.name,
        "cpsat_batching",
        tuple(ops),
        status=status,
        solve_time_s=time.perf_counter() - t0,
        best_bound=float(max(bound, lb)),
    )
    return assign_batch_slots(instance, spec, sched)
