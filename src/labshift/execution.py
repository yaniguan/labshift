"""Plan execution under duration noise: rigid timetables vs status-dependency dispatch.

``execute_plan(instance, schedule, policy, duration_sampler, seed)`` replays a committed plan
in a discrete-event simulation where every operation's realized duration is drawn from
``duration_sampler``. Realized durations are hidden from the policy until the operation
finishes; an operation that runs past its planned end raises an *overrun* event at the
planned end so policies can react before it finishes.

Policies (``EXECUTION_POLICIES``):

- ``rigid``: wall-clock timetable. Each operation starts at its planned start, or as soon as
  its job predecessor and its unit predecessor have finished if that is later.
- ``status``: status-dependency dispatch. The per-unit operation order of the plan is kept
  and every operation starts as soon as its job and unit predecessors have finished
  (plus ``min_wait`` / transfer / setup gaps), ignoring planned clock times.
- ``status_gated``: ``status`` that holds window-chain entry operations (first operations
  and operations without ``max_wait``) until their planned start, while a window successor
  starts no earlier than its job predecessor's actual end plus the planned wait between
  them. Exact durations replay the plan; an early finish shifts the window chain forward.
- ``status_repair``: ``status_gated`` plus ``repair_live_instrument_delay`` whenever a
  forward projection of the current state predicts a ``max_wait`` break. After a repair,
  the repaired plan's per-unit order and gates are adopted.
- ``cpsat_resolve``: like ``status_repair`` but re-solves the residual problem
  (``labshift.residual.residual_instance``) with CP-SAT at each predicted break. This is a
  slow quality reference.

``solve_hindsight`` is a clairvoyant reference rather than a policy: it solves the
realized-duration instance from t=0 with CP-SAT and soft deadlines, which bounds what any
online policy could achieve on the same draw.

Every realized schedule is audited with ``check_schedule`` against the realized-duration
instance. Instances with a ``robot_arm`` pool are not supported yet.
"""

from __future__ import annotations

import heapq
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from labshift.checker import CheckResult, check_schedule
from labshift.models import Instance, Job, Operation, Schedule, ScheduledOp

EXECUTION_POLICIES: tuple[str, ...] = (
    "rigid",
    "status",
    "status_gated",
    "status_repair",
    "cpsat_resolve",
)

DurationSampler = Callable[[Operation, random.Random], int]
OpKey = tuple[str, int]
UnitKey = tuple[str, int]

_INF = 1 << 60


def lognormal_duration_sampler(sigma: float) -> DurationSampler:
    """Return a sampler drawing ``max(1, round(d * exp(N(0, sigma))))``."""
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise TypeError(f"'sigma' must be a number, got {sigma!r}.")
    if not math.isfinite(float(sigma)) or sigma < 0:
        raise ValueError(f"'sigma' must be a finite number >= 0, got {sigma!r}.")
    sig = float(sigma)

    def _sample(op: Operation, rng: random.Random) -> int:
        if sig == 0.0:
            return op.duration
        return max(1, int(round(op.duration * math.exp(rng.gauss(0.0, sig)))))

    return _sample


def sample_realized_durations(
    instance: Instance,
    duration_sampler: DurationSampler,
    seed: int,
) -> dict[OpKey, int]:
    """Draw one realized duration per operation in (job, op) order from ``Random(seed)``."""
    rng = random.Random(seed)
    out: dict[OpKey, int] = {}
    for job in instance.jobs:
        for idx, op in enumerate(job.ops):
            dur = int(duration_sampler(op, rng))
            if dur < 1:
                raise ValueError(f"duration_sampler returned {dur} < 1 for {job.job_id}/{idx}.")
            out[(job.job_id, idx)] = dur
    return out


def instance_with_durations(
    instance: Instance,
    durations: dict[OpKey, int],
    *,
    relax_windows_for: set[OpKey] | None = None,
    name: str | None = None,
) -> Instance:
    """Copy ``instance`` with per-operation durations replaced from ``durations``.

    Operations listed in ``relax_windows_for`` lose their ``max_wait`` (used for windows whose
    both ends already started, so the constraint can no longer be acted upon).
    """
    relax = relax_windows_for or set()
    jobs: list[Job] = []
    for job in instance.jobs:
        ops: list[Operation] = []
        for idx, op in enumerate(job.ops):
            key = (job.job_id, idx)
            new_op = op
            dur = durations.get(key, op.duration)
            if dur != op.duration:
                new_op = replace(new_op, duration=dur)
            if key in relax and new_op.max_wait is not None:
                new_op = replace(new_op, max_wait=None)
            ops.append(new_op)
        jobs.append(replace(job, ops=tuple(ops)))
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


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of one simulated plan execution."""

    policy: str
    seed: int
    realized_instance: Instance
    realized_schedule: Schedule
    check: CheckResult
    plan_makespan: int
    realized_makespan: int
    max_wait_violations: int
    deadline_violations: int
    total_violations: int
    events: int
    decision_latencies_ms: tuple[float, ...]
    replan_triggers: int
    replans_adopted: int

    @property
    def makespan_ratio(self) -> float:
        """Realized makespan divided by planned makespan."""
        return self.realized_makespan / max(1, self.plan_makespan)


@dataclass(frozen=True)
class HindsightResult:
    """Outcome of a clairvoyant re-solve of one realized-duration draw."""

    status: str
    schedule: Schedule
    check: CheckResult | None
    makespan: int | None
    window_feasible: bool
    deadline_violations: int
    solve_time_s: float


def solve_hindsight(
    instance: Instance,
    realized_durations: dict[OpKey, int],
    *,
    time_limit: float = 5.0,
    num_workers: int = 4,
    seed: int = 0,
    hard_deadlines: bool = False,
) -> HindsightResult:
    """Solve the realized-duration instance knowing every duration from t=0.

    ``window_feasible`` is True when CP-SAT returns a schedule with no violation other than
    (soft) deadline lateness, i.e. every ``max_wait`` / ``min_wait`` / capacity / precedence
    constraint holds. ``INFEASIBLE`` or ``UNKNOWN`` (no solution within ``time_limit``)
    give ``window_feasible=False``; only ``INFEASIBLE`` proves no such schedule exists.
    """
    from labshift.cpsat import solve_cpsat

    realized = instance_with_durations(instance, realized_durations)
    t0 = time.perf_counter()
    sol = solve_cpsat(
        realized,
        time_limit=time_limit,
        num_workers=num_workers,
        seed=seed,
        hard_deadlines=hard_deadlines,
    )
    elapsed = time.perf_counter() - t0
    if not sol.ops:
        return HindsightResult(sol.status, sol, None, None, False, 0, elapsed)
    chk = check_schedule(realized, sol)
    counts = chk.counts_by_kind()
    return HindsightResult(
        status=sol.status,
        schedule=sol,
        check=chk,
        makespan=max(s.end for s in sol.ops),
        window_feasible=all(kind == "deadline" for kind in counts),
        deadline_violations=counts.get("deadline", 0),
        solve_time_s=elapsed,
    )


class _Sim:
    """Mutable discrete-event execution state shared with policy hooks."""

    def __init__(
        self,
        instance: Instance,
        plan: Schedule,
        realized: dict[OpKey, int],
    ) -> None:
        from labshift.fast_rollout import _assign_nominal_units

        self.instance = instance
        self.jobs = {j.job_id: j for j in instance.jobs}
        self.realized = realized
        self.planned: dict[OpKey, int] = {
            (j.job_id, i): op.duration for j in instance.jobs for i, op in enumerate(j.ops)
        }
        plan_by_key = plan.by_key()
        for key in self.planned:
            if key not in plan_by_key:
                raise ValueError(f"plan is missing operation {key!r}.")
        self.plan_start: dict[OpKey, int] = {k: plan_by_key[k].start for k in self.planned}
        units = _assign_nominal_units(instance, plan)
        self.unit_of: dict[OpKey, UnitKey] = {}
        seqs: dict[UnitKey, list[OpKey]] = {}
        for key in self.planned:
            jid, idx = key
            u = (self.jobs[jid].ops[idx].instrument, units.get(key, 0))
            self.unit_of[key] = u
            seqs.setdefault(u, []).append(key)
        for u, seq in seqs.items():
            seq.sort(key=lambda k: (self.plan_start[k], k))
        self.seqs = seqs
        self._reindex()
        self.gates: dict[OpKey, int] = {}
        self.lags: dict[OpKey, int] = {}
        self.t = 0
        self.start: dict[OpKey, int] = {}
        self.end: dict[OpKey, int] = {}
        self.done: set[OpKey] = set()
        self.overrun: set[OpKey] = set()
        self.event_finished: list[OpKey] = []
        self.event_overruns: list[OpKey] = []

    def _reindex(self) -> None:
        self.unit_pred: dict[OpKey, OpKey | None] = {}
        for seq in self.seqs.values():
            prev: OpKey | None = None
            for k in seq:
                self.unit_pred[k] = prev
                prev = k

    def spec(self, key: OpKey) -> Operation:
        return self.jobs[key[0]].ops[key[1]]

    def known_duration(self, key: OpKey) -> int:
        if key in self.done:
            return self.realized[key]
        if key in self.start:
            return max(self.planned[key], self.t + 1 - self.start[key])
        return self.planned[key]

    def _gap_after_job_pred(self, key: OpKey) -> int:
        jid, idx = key
        job = self.jobs[jid]
        op = job.ops[idx]
        eff_t = self.instance.effective_transfer_time(job.ops[idx - 1].instrument, op)
        return max(op.min_wait, eff_t)

    def _setup_gap(self, prev: OpKey, key: OpKey) -> int:
        if not self.instance.setup_times:
            return 0
        pj, pi = prev
        jid, idx = key
        inst = self.spec(key).instrument
        return self.instance.required_setup_time(
            inst,
            self.instance.effective_setup_tag(self.jobs[pj], self.jobs[pj].ops[pi]),
            self.instance.effective_setup_tag(self.jobs[jid], self.jobs[jid].ops[idx]),
        )

    def earliest_start(self, key: OpKey, ends: dict[OpKey, int], t_floor: int) -> int | None:
        """Earliest start given predecessor ``ends``; ``None`` if a predecessor is unresolved."""
        jid, idx = key
        job = self.jobs[jid]
        est = max(t_floor, job.release)
        if idx > 0:
            pk = (jid, idx - 1)
            if pk not in ends:
                return None
            est = max(est, ends[pk] + self._gap_after_job_pred(key))
        up = self.unit_pred[key]
        if up is not None:
            if up not in ends:
                return None
            est = max(est, ends[up] + self._setup_gap(up, key))
        gate = self.gates.get(key)
        if gate is not None:
            est = max(est, gate)
        lag = self.lags.get(key)
        if lag is not None:
            est = max(est, ends[(jid, idx - 1)] + lag)
        return est

    def set_window_gates(self, starts: dict[OpKey, int], ends: dict[OpKey, int]) -> None:
        """Hold chain entries at their planned start; window successors keep their planned lag.

        A window successor (an operation with ``max_wait``) may not start before its job
        predecessor's *actual* end plus the planned wait between them, so exact durations
        replay the plan and an early finish shifts the whole window chain forward together.
        """
        self.gates = {}
        self.lags = {}
        for k, st in starts.items():
            if k in self.start:
                continue
            pk = (k[0], k[1] - 1)
            if k[1] > 0 and self.spec(k).max_wait is not None and pk in ends:
                self.lags[k] = max(0, st - ends[pk])
            else:
                self.gates[k] = st

    def project(self) -> dict[OpKey, tuple[int, int]]:
        """Deterministic forward projection of all operations with known/planned durations."""
        ends: dict[OpKey, int] = {}
        out: dict[OpKey, tuple[int, int]] = {}
        for key, s in self.start.items():
            e = s + self.known_duration(key)
            ends[key] = e
            out[key] = (s, e)
        succ: dict[OpKey, list[OpKey]] = {}
        indeg: dict[OpKey, int] = {}
        pending = [k for k in self.planned if k not in self.start]
        for k in pending:
            deps = []
            if k[1] > 0:
                deps.append((k[0], k[1] - 1))
            up = self.unit_pred[k]
            if up is not None:
                deps.append(up)
            n = 0
            for d in deps:
                if d not in ends:
                    succ.setdefault(d, []).append(k)
                    n += 1
            indeg[k] = n
        stack = [k for k in pending if indeg[k] == 0]
        while stack:
            k = stack.pop()
            est = self.earliest_start(k, ends, self.t)
            assert est is not None
            e = est + self.planned[k]
            ends[k] = e
            out[k] = (est, e)
            for nxt in succ.get(k, ()):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    stack.append(nxt)
        if len(out) != len(self.planned):
            raise RuntimeError("cyclic per-unit order: plan is not executable.")
        return out

    def predicted_window_breaks(self, proj: dict[OpKey, tuple[int, int]]) -> list[OpKey]:
        breaks: list[OpKey] = []
        for key in self.planned:
            jid, idx = key
            if idx == 0 or key in self.start:
                continue
            mw = self.spec(key).max_wait
            if mw is not None and proj[key][0] - proj[(jid, idx - 1)][1] > mw:
                breaks.append(key)
        return breaks

    def knowledge_instance(self) -> Instance:
        durs = {k: self.known_duration(k) for k in self.planned}
        relax = {k for k in self.planned if k[1] > 0 and k in self.start}
        return instance_with_durations(self.instance, durs, relax_windows_for=relax)

    def projected_schedule(self, proj: dict[OpKey, tuple[int, int]]) -> Schedule:
        ops: list[ScheduledOp] = []
        for key, (s, e) in proj.items():
            spec = self.spec(key)
            u = self.unit_of[key][1] if self.instance.capacities.get(spec.instrument, 0) > 1 else None
            ops.append(ScheduledOp(key[0], key[1], spec.instrument, s, e, name=spec.name, unit_index=u))
        return Schedule(self.instance.name, "projection", tuple(ops))

    def adopt_plan(self, plan: Schedule) -> None:
        """Adopt a new plan for not-yet-started operations: per-unit order and chain gates."""
        by_key = plan.by_key()
        proj = self.project()
        free: dict[UnitKey, int] = {}
        seqs: dict[UnitKey, list[OpKey]] = {u: [] for u in self.seqs}
        for u, seq in self.seqs.items():
            for k in seq:
                if k in self.start:
                    seqs[u].append(k)
                    free[u] = max(free.get(u, 0), proj[k][1])
        pending = sorted(
            (k for k in self.planned if k not in self.start),
            key=lambda k: (by_key[k].start, by_key[k].end, k),
        )
        pool_units: dict[str, list[UnitKey]] = {}
        for u in self.seqs:
            pool_units.setdefault(u[0], []).append(u)
        for inst, cap in self.instance.capacities.items():
            lst = pool_units.setdefault(inst, [])
            have = {u[1] for u in lst}
            for ui in range(max(1, cap)):
                if ui not in have:
                    lst.append((inst, ui))
                    seqs.setdefault((inst, ui), [])
        for k in pending:
            s = by_key[k].start
            cands = sorted(pool_units[self.spec(k).instrument], key=lambda u: u[1])
            fitting = [u for u in cands if free.get(u, 0) <= s]
            if fitting:
                u = max(fitting, key=lambda uu: (free.get(uu, 0), -uu[1]))
            else:
                u = min(cands, key=lambda uu: (free.get(uu, 0), uu[1]))
            seqs[u].append(k)
            self.unit_of[k] = u
            free[u] = by_key[k].end
        self.seqs = seqs
        self._reindex()
        self.set_window_gates(
            {k: v.start for k, v in by_key.items()}, {k: v.end for k, v in by_key.items()}
        )


class _Policy:
    name = "status"

    def setup(self, sim: _Sim) -> None:
        return None

    def on_event(self, sim: _Sim) -> None:
        return None


class _RigidPolicy(_Policy):
    name = "rigid"

    def setup(self, sim: _Sim) -> None:
        sim.gates = dict(sim.plan_start)


class _GatedStatusPolicy(_Policy):
    """Status dispatch gated by planned starts (entries) and planned lags (window successors)."""

    name = "status_gated"

    def setup(self, sim: _Sim) -> None:
        plan_end = {k: s + sim.planned[k] for k, s in sim.plan_start.items()}
        sim.set_window_gates(sim.plan_start, plan_end)


class _ProjectionPolicy(_GatedStatusPolicy):
    """Gated status dispatch plus a replan whenever the projection predicts a break."""

    def __init__(self) -> None:
        self.triggers = 0
        self.adopted = 0
        self._last: dict[OpKey, tuple[int, int]] | None = None

    def _unchanged(self, sim: _Sim) -> bool:
        """True when the event carries no new information versus the last projection."""
        last = self._last
        if last is None or sim.event_overruns:
            return False
        if any(k in sim.overrun and k not in sim.done for k in sim.start):
            return False
        return all(last.get(k, (0, -1))[1] == sim.end[k] for k in sim.event_finished)

    def on_event(self, sim: _Sim) -> None:
        if self._unchanged(sim):
            return
        proj = sim.project()
        self._last = proj
        breaks = sim.predicted_window_breaks(proj)
        if not breaks:
            return
        self.triggers += 1
        plan = self.replan(sim, proj, breaks)
        if plan is not None:
            sim.adopt_plan(plan)
            self.adopted += 1
            self._last = sim.project()

    def replan(
        self, sim: _Sim, proj: dict[OpKey, tuple[int, int]], breaks: list[OpKey]
    ) -> Schedule | None:
        raise NotImplementedError


class _RepairPolicy(_ProjectionPolicy):
    name = "status_repair"

    def replan(
        self, sim: _Sim, proj: dict[OpKey, tuple[int, int]], breaks: list[OpKey]
    ) -> Schedule | None:
        from labshift.fast_rollout import repair_live_instrument_delay

        know = sim.knowledge_instance()
        res = repair_live_instrument_delay(
            know,
            sim.projected_schedule(proj),
            instrument=sim.spec(breaks[0]).instrument,
            delta_s=0.0,
            current_time=sim.t,
            hard_deadlines=False,
        )
        if res.safe_hold or len(res.schedule.ops) != len(sim.planned):
            return None
        return res.schedule


class _CpsatResolvePolicy(_ProjectionPolicy):
    name = "cpsat_resolve"

    def __init__(self, time_limit: float, num_workers: int) -> None:
        super().__init__()
        self.time_limit = time_limit
        self.num_workers = num_workers

    def replan(
        self, sim: _Sim, proj: dict[OpKey, tuple[int, int]], breaks: list[OpKey]
    ) -> Schedule | None:
        from labshift.cpsat import solve_cpsat
        from labshift.residual import residual_instance

        know = sim.knowledge_instance()
        res = residual_instance(know, sim.projected_schedule(proj), sim.t)
        sol = solve_cpsat(
            res.instance,
            time_limit=self.time_limit,
            num_workers=self.num_workers,
            seed=0,
            hard_deadlines=False,
            fixed_ops=res.fixed_ops,
            warm_start=False,
        )
        if not sol.ops:
            return None
        merged = res.merge(sol)
        chk = check_schedule(know, merged)
        if any(v.kind != "deadline" for v in chk.violations):
            return None
        return merged


def _make_policy(policy: Any, cpsat_time_limit: float, cpsat_workers: int) -> _Policy:
    if isinstance(policy, _Policy):
        return policy
    if policy == "rigid":
        return _RigidPolicy()
    if policy == "status":
        return _Policy()
    if policy == "status_gated":
        return _GatedStatusPolicy()
    if policy == "status_repair":
        return _RepairPolicy()
    if policy == "cpsat_resolve":
        return _CpsatResolvePolicy(cpsat_time_limit, cpsat_workers)
    raise ValueError(f"Unknown policy {policy!r}; choose from {EXECUTION_POLICIES}.")


def execute_plan(
    instance: Instance,
    schedule: Schedule,
    policy: str = "status",
    duration_sampler: DurationSampler | None = None,
    seed: int = 0,
    *,
    realized_durations: dict[OpKey, int] | None = None,
    cpsat_time_limit: float = 1.0,
    cpsat_workers: int = 1,
) -> ExecutionResult:
    """Simulate executing ``schedule`` on ``instance`` under sampled durations.

    Args:
        instance: Instance the plan was made for (nominal durations).
        schedule: Committed plan; its per-unit order seeds the dispatcher.
        policy: One of ``EXECUTION_POLICIES``.
        duration_sampler: ``(op, rng) -> int`` realized duration; defaults to exact durations.
        seed: Seed for the realized-duration draw (shared across policies for paired runs).
        realized_durations: Optional explicit realized durations (overrides the sampler).
        cpsat_time_limit: Per-replan CP-SAT budget for ``cpsat_resolve``.
        cpsat_workers: CP-SAT workers for ``cpsat_resolve``.
    """
    if "robot_arm" in instance.capacities:
        raise ValueError("execute_plan does not support robot_arm instances yet.")
    if realized_durations is None:
        sampler = duration_sampler or lognormal_duration_sampler(0.0)
        realized_durations = sample_realized_durations(instance, sampler, seed)
    pol = _make_policy(policy, cpsat_time_limit, cpsat_workers)
    sim = _Sim(instance, schedule, realized_durations)
    pol.setup(sim)

    finish_heap: list[tuple[int, int, OpKey]] = []  # (time, kind 0=finish 1=overrun, key)
    next_idx: dict[str, int] = {j.job_id: 0 for j in instance.jobs if j.ops}
    latencies: list[float] = []
    events = 0

    def _scan() -> tuple[int, list[OpKey]]:
        best = _INF
        ready: list[OpKey] = []
        for jid, idx in next_idx.items():
            key = (jid, idx)
            est = sim.earliest_start(key, sim.end, sim.t)
            if est is None:
                continue
            if est < best:
                best = est
                ready = [key]
            elif est == best:
                ready.append(key)
        return best, ready

    scan = _scan()
    while next_idx or finish_heap:
        best, ready = scan
        if finish_heap and finish_heap[0][0] <= best:
            t_ev = finish_heap[0][0]
            t0 = time.perf_counter()
            sim.t = t_ev
            sim.event_finished = []
            sim.event_overruns = []
            while finish_heap and finish_heap[0][0] == t_ev:
                _, kind, key = heapq.heappop(finish_heap)
                if kind == 0:
                    sim.end[key] = t_ev
                    sim.done.add(key)
                    sim.event_finished.append(key)
                else:
                    sim.overrun.add(key)
                    sim.event_overruns.append(key)
            pol.on_event(sim)
            scan = _scan()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            events += 1
            continue
        if not ready:
            raise RuntimeError("execution deadlock: no runnable operation and nothing running.")
        sim.t = best
        for key in ready:
            sim.start[key] = best
            real_end = best + realized_durations[key]
            heapq.heappush(finish_heap, (real_end, 0, key))
            planned_end = best + sim.planned[key]
            if real_end > planned_end:
                heapq.heappush(finish_heap, (planned_end, 1, key))
            jid, idx = key
            if idx + 1 < len(sim.jobs[jid].ops):
                next_idx[jid] = idx + 1
            else:
                del next_idx[jid]
        scan = _scan()

    realized_inst = instance_with_durations(instance, realized_durations)
    ops: list[ScheduledOp] = []
    for key in sim.planned:
        spec = sim.spec(key)
        u = sim.unit_of[key][1] if instance.capacities.get(spec.instrument, 0) > 1 else None
        ops.append(
            ScheduledOp(
                key[0], key[1], spec.instrument, sim.start[key], sim.end[key],
                name=spec.name, unit_index=u,
            )
        )
    realized = Schedule(instance.name, f"exec_{pol.name}", tuple(ops), status="EXECUTED")
    chk = check_schedule(realized_inst, realized)
    counts = chk.counts_by_kind()
    plan_ms = max((s.end for s in schedule.ops), default=0)
    triggers = getattr(pol, "triggers", 0)
    adopted = getattr(pol, "adopted", 0)
    return ExecutionResult(
        policy=pol.name,
        seed=seed,
        realized_instance=realized_inst,
        realized_schedule=realized,
        check=chk,
        plan_makespan=plan_ms,
        realized_makespan=max((s.end for s in ops), default=0),
        max_wait_violations=counts.get("max_wait", 0),
        deadline_violations=counts.get("deadline", 0),
        total_violations=len(chk.violations),
        events=events,
        decision_latencies_ms=tuple(latencies),
        replan_triggers=triggers,
        replans_adopted=adopted,
    )
