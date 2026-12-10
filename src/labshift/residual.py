"""Residual re-planning: freeze finished work and re-solve only unfinished operations.

``residual_instance(instance, schedule, t_now)`` splits an active plan at ``t_now``:

- operations that finished at or before ``t_now`` are frozen and removed from the residual,
- operations that started before ``t_now`` (in flight) stay in the residual but are pinned
  through ``fixed_ops``,
- every pending operation gets an effective release of at least ``t_now``,
- when the first pending operation of an in-flight job carries a ``max_wait`` window, its
  finished predecessor is kept as a pinned *anchor* so the window is still enforced.

``insert_jobs`` builds on the residual to accept brand-new jobs mid-run under four policies
(``append``, ``greedy``, ``cpsat``, ``full_cpsat``) and returns a receipt with frozen,
pinned and rescheduled operation counts.

Instances with a ``robot_arm`` pool or sequence-dependent ``setup_times`` are rejected for
now: arm handoffs that straddle ``t_now`` and changeovers after frozen operations are
open design questions.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from labshift.checker import check_schedule
from labshift.greedy import _coupled_segment_end, _PoolTracker
from labshift.models import Instance, Job, Operation, Schedule, ScheduledOp

INSERTION_POLICIES: tuple[str, ...] = ("append", "greedy", "cpsat", "full_cpsat")

_INF = 1_000_000_000


@dataclass(frozen=True)
class ResidualProblem:
    """Residual scheduling problem for all work that is unfinished at ``t_now``."""

    instance: Instance
    fixed_ops: dict[tuple[str, int], tuple[int, int]]
    frozen_ops: tuple[ScheduledOp, ...]
    offsets: dict[str, int]
    t_now: int
    broken_window_job_ids: tuple[str, ...] = ()
    pending_count: int = 0
    in_flight_count: int = 0

    def to_residual_schedule(self, schedule: Schedule) -> Schedule:
        """Project a full schedule (original indexing) onto residual operation indices."""
        out: list[ScheduledOp] = []
        for sop in schedule.ops:
            off = self.offsets.get(sop.job_id)
            if off is None or sop.op_index < off:
                continue
            out.append(replace(sop, op_index=sop.op_index - off, unit_index=None))
        return Schedule(
            instance_name=self.instance.name,
            solver=schedule.solver,
            ops=tuple(out),
            status=schedule.status,
        )

    def merge(self, residual_schedule: Schedule, *, solver: str | None = None) -> Schedule:
        """Map a residual schedule back to original indices and prepend frozen operations.

        ``unit_index`` is dropped so the pool-level sweep in ``check_schedule`` stays exact
        across the frozen/residual boundary.
        """
        merged: dict[tuple[str, int], ScheduledOp] = {}
        for sop in self.frozen_ops:
            merged[(sop.job_id, sop.op_index)] = replace(sop, unit_index=None)
        for sop in residual_schedule.ops:
            off = self.offsets.get(sop.job_id, 0)
            key = (sop.job_id, sop.op_index + off)
            if key in merged:
                continue
            merged[key] = replace(sop, op_index=sop.op_index + off, unit_index=None)
        ops = tuple(sorted(merged.values(), key=lambda o: (o.start, o.job_id, o.op_index)))
        return Schedule(
            instance_name=self.instance.name,
            solver=solver or residual_schedule.solver,
            ops=ops,
            status=residual_schedule.status,
            solve_time_s=residual_schedule.solve_time_s,
        )


@dataclass(frozen=True)
class InsertionReceipt:
    """Audit record for one online insertion decision."""

    policy: str
    t_now: int
    inserted_job_ids: tuple[str, ...]
    frozen_ops: int
    pinned_ops: int
    rescheduled_ops: int
    status: str
    latency_ms: float
    fallback_used: bool = False


@dataclass(frozen=True)
class InsertionResult:
    """New plan after inserting jobs at ``t_now``."""

    instance: Instance
    schedule: Schedule
    receipt: InsertionReceipt
    violations: dict[str, int] = field(default_factory=dict)


def _require_supported(instance: Instance) -> None:
    if "robot_arm" in instance.capacities:
        raise ValueError("residual re-planning does not support robot_arm instances yet.")
    if instance.setup_times:
        raise ValueError("residual re-planning does not support setup_times instances yet.")


def _with_jobs(instance: Instance, jobs: Sequence[Job], name: str | None = None) -> Instance:
    return Instance(
        name=name or instance.name,
        capacities=dict(instance.capacities),
        jobs=tuple(jobs),
        seed=instance.seed,
        preset=instance.preset,
        transit_matrix=instance.transit_matrix,
        setup_times=instance.setup_times,
        blocking_handoff=instance.blocking_handoff,
    )


def residual_instance(instance: Instance, schedule: Schedule, t_now: int) -> ResidualProblem:
    """Build the residual problem of ``schedule`` at time ``t_now``.

    ``schedule`` must contain every operation of ``instance``; started operations of a job
    must form a prefix of its chain (true for any precedence-feasible schedule).
    """
    _require_supported(instance)
    if isinstance(t_now, bool) or not isinstance(t_now, int) or t_now < 0:
        raise ValueError(f"'t_now' must be an integer >= 0, got {t_now!r}.")
    by_key = schedule.by_key()
    res_jobs: list[Job] = []
    fixed: dict[tuple[str, int], tuple[int, int]] = {}
    frozen: list[ScheduledOp] = []
    offsets: dict[str, int] = {}
    broken: list[str] = []
    pending_count = 0
    in_flight_count = 0

    for job in instance.jobs:
        jid = job.job_id
        m = len(job.ops)
        sops: list[ScheduledOp] = []
        for idx in range(m):
            sop = by_key.get((jid, idx))
            if sop is None:
                raise ValueError(f"schedule is missing operation ({jid!r}, {idx}).")
            sops.append(sop)
        if m == 0:
            continue
        k = 0
        while k < m and sops[k].end <= t_now:
            k += 1
        if k == m:
            frozen.extend(sops)
            continue

        in_flight = sops[k].start < t_now
        for idx in range(k + 1, m):
            if sops[idx].start < t_now:
                raise ValueError(
                    f"job {jid!r}: op {idx} started before t_now while op {k} is unfinished."
                )
        anchored = (not in_flight) and k > 0 and job.ops[k].max_wait is not None
        base = k - 1 if anchored else k
        offsets[jid] = base
        frozen.extend(sops[:base])

        new_ops = list(job.ops[base:])
        release = job.release
        if anchored:
            release = sops[base].start if base > 0 else job.release
            prev_end = sops[k - 1].end
            op_k = job.ops[k]
            need = t_now - prev_end
            assert op_k.max_wait is not None
            if need > op_k.max_wait:
                broken.append(jid)
                new_ops[1] = replace(op_k, min_wait=max(op_k.min_wait, need), max_wait=None)
            elif need > op_k.min_wait:
                new_ops[1] = replace(op_k, min_wait=need)
            fixed[(jid, 0)] = (sops[k - 1].start, sops[k - 1].end)
        elif in_flight:
            fixed[(jid, 0)] = (sops[k].start, sops[k].end)
            in_flight_count += 1
            if k > 0:
                release = sops[k].start
        else:
            lo = t_now
            if k > 0:
                prev_spec = job.ops[k - 1]
                eff_t = instance.effective_transfer_time(prev_spec.instrument, job.ops[k])
                lo = max(lo, sops[k - 1].end + max(job.ops[k].min_wait, eff_t))
            release = max(release, lo)
        pending_count += sum(1 for s in sops[k:] if s.start >= t_now)
        deadline = job.deadline
        if deadline is not None and deadline < release:
            deadline = release
        res_jobs.append(
            Job(
                job_id=jid,
                ops=tuple(new_ops),
                release=release,
                deadline=deadline,
                assay_tag=job.assay_tag,
            )
        )

    return ResidualProblem(
        instance=_with_jobs(instance, res_jobs),
        fixed_ops=fixed,
        frozen_ops=tuple(frozen),
        offsets=offsets,
        t_now=t_now,
        broken_window_job_ids=tuple(broken),
        pending_count=pending_count,
        in_flight_count=in_flight_count,
    )


def _place_job_after(
    trackers: dict[str, _PoolTracker],
    instance: Instance,
    job: Job,
    earliest: int,
) -> list[ScheduledOp]:
    """Place one job at the earliest window-feasible slots >= ``earliest`` (first fit)."""
    from labshift.fast_rollout import _place_bounded_segment

    m = len(job.ops)
    out: list[ScheduledOp] = []
    lo = max(earliest, job.release)
    prev_info: tuple[int, int, int | None, str | None] | None = None
    a = 0
    while a < m:
        b = _coupled_segment_end(instance, job, a)
        sol = None
        start_lo = lo
        for _ in range(4096):
            sol = _place_bounded_segment(
                trackers, instance, job, a, b, start_lo, _INF, prev_info, None,
                enforce_deadline=False, max_visits=800,
            )
            if sol is not None:
                break
            start_lo += 1
        if sol is None:
            raise RuntimeError(f"could not place job {job.job_id!r} segment {a}..{b}.")
        for r, s_r, e_r, _ in sol:
            op_r = job.ops[r]
            out.append(ScheduledOp(job.job_id, r, op_r.instrument, s_r, e_r, name=op_r.name))
        last_r, last_s, last_e, last_u = sol[-1]
        prev_info = (last_s, last_e, last_u, None)
        a = b + 1
        if a < m:
            eff_t = instance.effective_transfer_time(job.ops[b].instrument, job.ops[a])
            lo = last_e + max(job.ops[a].min_wait, eff_t)
    return out


def freeze_and_append(
    instance: Instance,
    schedule: Schedule,
    new_jobs: Sequence[Job],
    t_now: int,
) -> tuple[Instance, Schedule]:
    """Policy (a): keep the whole existing plan and fit each new job around it (first fit).

    New jobs never start before ``t_now`` and respect their own windows; existing operations
    are untouched, so the result is feasible whenever ``schedule`` was.
    """
    _require_supported(instance)
    ext = _with_jobs(instance, list(instance.jobs) + list(new_jobs))
    trackers = {inst: _PoolTracker(ext, inst) for inst in ext.capacities}
    for sop in schedule.ops:
        trackers[sop.instrument].push_interval(sop.start, sop.end)
    placed: list[ScheduledOp] = list(schedule.ops)
    for job in new_jobs:
        placed.extend(_place_job_after(trackers, ext, job, t_now))
    return ext, Schedule(
        instance_name=ext.name,
        solver="freeze_append",
        ops=tuple(placed),
        status="OK",
    )


def _soft_score(instance: Instance, schedule: Schedule, tardiness_weight: int) -> tuple[int, int]:
    chk = check_schedule(instance, schedule)
    hard = sum(1 for v in chk.violations if v.kind != "deadline")
    if not schedule.ops:
        return (_INF, _INF)
    by_key = schedule.by_key()
    ms = max(s.end for s in schedule.ops)
    tard = 0
    for job in instance.jobs:
        if job.deadline is not None and job.ops:
            last = by_key.get((job.job_id, len(job.ops) - 1))
            if last is not None:
                tard += max(0, last.end - job.deadline)
    return (hard, ms + tardiness_weight * tard)


def insert_jobs(
    instance: Instance,
    schedule: Schedule,
    new_jobs: Sequence[Job],
    t_now: int,
    *,
    policy: str = "cpsat",
    time_limit: float = 1.5,
    num_workers: int = 4,
    seed: int | None = 0,
    tardiness_weight: int = 10,
) -> InsertionResult:
    """Insert ``new_jobs`` into an active plan at ``t_now`` and return the new full plan.

    Policies:
        ``append``: freeze the whole plan and fit new jobs around it (``freeze_and_append``).
        ``greedy``: greedy right-shift re-placement of every operation that has not started,
            using the live-repair engine (started operations stay locked).
        ``cpsat``: CP-SAT on ``residual_instance`` with in-flight operations pinned. The
            ``append`` plan is kept as incumbent and returned if CP-SAT finds nothing better.
        ``full_cpsat``: CP-SAT on the whole extended instance with nothing frozen. This
            ignores elapsed time and is only a quality reference, not an executable plan.

    Deadlines are soft (weighted tardiness) for ``greedy``/``cpsat``/``full_cpsat``.
    """
    if policy not in INSERTION_POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; choose from {INSERTION_POLICIES}.")
    _require_supported(instance)
    known = {j.job_id for j in instance.jobs}
    for job in new_jobs:
        if job.job_id in known:
            raise ValueError(f"new job id {job.job_id!r} already exists in the instance.")
    t0 = time.perf_counter()
    new_ids = tuple(j.job_id for j in new_jobs)
    ext = _with_jobs(instance, list(instance.jobs) + list(new_jobs))
    status = "OK"
    fallback = False

    if policy == "append":
        _, out = freeze_and_append(instance, schedule, new_jobs, t_now)
    elif policy == "greedy":
        from labshift.fast_rollout import repair_live_instrument_delay

        first_inst = next(
            (op.instrument for j in new_jobs for op in j.ops), next(iter(ext.capacities))
        )
        rep = repair_live_instrument_delay(
            ext,
            Schedule(ext.name, "active", schedule.ops),
            instrument=first_inst,
            delta_s=0.0,
            current_time=t_now,
            hard_deadlines=False,
        )
        out = Schedule(ext.name, "greedy_residual", rep.schedule.ops, status=rep.status)
        status = rep.status
        if rep.safe_hold:
            _, out = freeze_and_append(instance, schedule, new_jobs, t_now)
            fallback = True
    elif policy == "cpsat":
        from labshift.cpsat import solve_cpsat

        _, incumbent = freeze_and_append(instance, schedule, new_jobs, t_now)
        res = residual_instance(ext, incumbent, t_now)
        res_sched = solve_cpsat(
            res.instance,
            time_limit=time_limit,
            num_workers=num_workers,
            seed=seed,
            hard_deadlines=False,
            tardiness_weight=tardiness_weight,
            fixed_ops=res.fixed_ops,
            warm_start=res.to_residual_schedule(incumbent),
        )
        status = res_sched.status
        out = incumbent
        if res_sched.ops:
            cand = res.merge(res_sched, solver="residual_cpsat")
            if _soft_score(ext, cand, tardiness_weight) <= _soft_score(
                ext, incumbent, tardiness_weight
            ):
                out = cand
            else:
                fallback = True
        else:
            fallback = True
    else:
        from labshift.cpsat import solve_cpsat

        out = solve_cpsat(
            ext,
            time_limit=time_limit,
            num_workers=num_workers,
            seed=seed,
            hard_deadlines=False,
            tardiness_weight=tardiness_weight,
        )
        status = out.status

    latency_ms = (time.perf_counter() - t0) * 1000.0
    old_by_key = schedule.by_key()
    frozen = sum(1 for s in schedule.ops if s.end <= t_now)
    pinned = sum(1 for s in schedule.ops if s.start < t_now < s.end)
    rescheduled = 0
    for sop in out.ops:
        prev = old_by_key.get((sop.job_id, sop.op_index))
        if prev is None or prev.start != sop.start:
            rescheduled += 1
    chk = check_schedule(ext, out)
    receipt = InsertionReceipt(
        policy=policy,
        t_now=t_now,
        inserted_job_ids=new_ids,
        frozen_ops=frozen,
        pinned_ops=pinned,
        rescheduled_ops=rescheduled,
        status=status,
        latency_ms=latency_ms,
        fallback_used=fallback,
    )
    return InsertionResult(
        instance=ext, schedule=out, receipt=receipt, violations=chk.counts_by_kind()
    )


def shift_job_for_insertion(job: Job, t_now: int, new_id: str) -> Job:
    """Copy ``job`` under ``new_id`` released at ``t_now``, keeping its relative deadline."""
    deadline = None if job.deadline is None else t_now + (job.deadline - job.release)
    ops = tuple(Operation.from_dict(op.to_dict()) for op in job.ops)
    return Job(job_id=new_id, ops=ops, release=t_now, deadline=deadline)
