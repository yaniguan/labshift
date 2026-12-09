"""Shared-condition batching constraints for incubator / centrifuge style stations.

A *batched* instrument pool of ``capacity`` plate slots is split into
``capacity // batch_capacity`` chambers. Each chamber processes one batch at a time and a
batch holds up to ``batch_capacity`` plates that share the same ``condition_key`` and start
and end together (same key implies same duration). Non-batched pools keep the usual
one-plate-per-unit semantics.

The schema extension is optional and backwards compatible: tagged instance JSON adds an
instance-level ``"batching": {"incubator": {"batch_capacity": 2}}`` block and op-level
``"condition_key"`` strings. ``Instance.from_dict`` ignores both, so tagged files still load
everywhere; ``load_batched_instance`` reads them into a ``BatchingSpec``.

Batching-aware schedules always pass ``check_schedule`` (slot concurrency never exceeds the
pool capacity); ``check_batching`` adds the batching rule on top.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from labshift.checker import CheckResult, Violation, check_schedule
from labshift.models import Instance, Job, Operation, Schedule, ScheduledOp

OpKey = tuple[str, int]

_INF = 1 << 60

# Condition labels used when tagging planted instances (purely descriptive strings).
_CONDITION_LABELS: dict[str, tuple[str, ...]] = {
    "incubator": ("30C", "37C", "42C"),
    "centrifuge": ("1000rpm", "3000rpm", "4500rpm"),
}


@dataclass(frozen=True)
class BatchingSpec:
    """Batch capacities per instrument and condition keys per operation."""

    batch_capacity: dict[str, int] = field(default_factory=dict)
    condition_keys: dict[OpKey, str] = field(default_factory=dict)

    def is_batched(self, instrument: str) -> bool:
        return instrument in self.batch_capacity

    def chambers(self, instance: Instance, instrument: str) -> int:
        return instance.capacities.get(instrument, 0) // self.batch_capacity[instrument]

    def key_of(self, key: OpKey) -> str | None:
        return self.condition_keys.get(key)

    def validate(self, instance: Instance) -> None:
        """Raise ``ValueError`` if the spec is inconsistent with ``instance``."""
        for inst, bc in self.batch_capacity.items():
            if isinstance(bc, bool) or not isinstance(bc, int) or bc < 1:
                raise ValueError(f"batch_capacity[{inst!r}] must be an int >= 1, got {bc!r}.")
            cap = instance.capacities.get(inst)
            if cap is None:
                raise ValueError(f"batched instrument {inst!r} missing from capacities.")
            if cap % bc != 0:
                raise ValueError(
                    f"capacity of {inst!r} ({cap}) must be a multiple of batch_capacity {bc}."
                )
        job_map = {j.job_id: j for j in instance.jobs}
        durations: dict[tuple[str, str], int] = {}
        for (jid, idx), ckey in self.condition_keys.items():
            job = job_map.get(jid)
            if job is None or not (0 <= idx < len(job.ops)):
                raise ValueError(f"condition_key on unknown operation ({jid!r}, {idx}).")
            if not isinstance(ckey, str) or not ckey.strip():
                raise ValueError(f"condition_key of ({jid!r}, {idx}) must be a non-empty string.")
            op = job.ops[idx]
            prev = durations.setdefault((op.instrument, ckey), op.duration)
            if prev != op.duration:
                raise ValueError(
                    f"condition_key {ckey!r} on {op.instrument!r} mixes durations "
                    f"{prev} and {op.duration}."
                )


def batching_spec_from_dict(data: dict[str, Any]) -> BatchingSpec:
    """Read the optional batching extension from a raw instance dictionary."""
    raw = data.get("batching") or {}
    if not isinstance(raw, dict):
        raise TypeError("'batching' must be a dictionary of instrument -> settings.")
    caps: dict[str, int] = {}
    for inst, cfg in raw.items():
        if not isinstance(cfg, dict) or "batch_capacity" not in cfg:
            raise TypeError(f"'batching[{inst!r}]' must contain 'batch_capacity'.")
        caps[str(inst)] = cfg["batch_capacity"]
    keys: dict[OpKey, str] = {}
    for job in data.get("jobs", []):
        for idx, op in enumerate(job.get("ops", [])):
            if op.get("condition_key") is not None:
                keys[(job["job_id"], idx)] = op["condition_key"]
    return BatchingSpec(batch_capacity=caps, condition_keys=keys)


def batched_instance_to_dict(instance: Instance, spec: BatchingSpec) -> dict[str, Any]:
    """Serialize ``instance`` plus the batching extension."""
    out = instance.to_dict()
    if spec.batch_capacity:
        out["batching"] = {
            inst: {"batch_capacity": bc} for inst, bc in sorted(spec.batch_capacity.items())
        }
    for job_d in out["jobs"]:
        for idx, op_d in enumerate(job_d["ops"]):
            ckey = spec.condition_keys.get((job_d["job_id"], idx))
            if ckey is not None:
                op_d["condition_key"] = ckey
    return out


def load_batched_instance(path: str | Path) -> tuple[Instance, BatchingSpec]:
    """Load an instance JSON and its (possibly empty) batching extension."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    inst = Instance.from_dict(data)
    spec = batching_spec_from_dict(data)
    spec.validate(inst)
    return inst, spec


def save_batched_instance(path: str | Path, instance: Instance, spec: BatchingSpec) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = batched_instance_to_dict(instance, spec)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _chambers_needed(
    active: Sequence[tuple[int, int, str | None, ScheduledOp]], bc: int
) -> int:
    groups: dict[Any, int] = {}
    for s, e, ckey, sop in active:
        gkey: Any = (ckey, s, e) if ckey is not None else ("_solo", sop.job_id, sop.op_index)
        groups[gkey] = groups.get(gkey, 0) + 1
    return sum(-(-n // bc) for n in groups.values())


def check_batching(
    instance: Instance, spec: BatchingSpec, schedule: Schedule
) -> list[Violation]:
    """Return ``batching`` violations: overloaded chambers on batched instruments.

    At every instant, the plates on a batched instrument are grouped into batches by
    ``(condition_key, start, end)`` (untagged plates cannot share); the number of chambers
    needed is ``sum(ceil(group_size / batch_capacity))``. A violation is reported once per
    episode where that exceeds the chamber count. This per-instant test is exact because
    batches are fixed intervals and chambers are identical.
    """
    violations: list[Violation] = []
    items_by_inst: dict[str, list[tuple[int, int, str | None, ScheduledOp]]] = {}
    for sop in schedule.ops:
        if spec.is_batched(sop.instrument) and sop.end > sop.start:
            ckey = spec.key_of((sop.job_id, sop.op_index))
            items_by_inst.setdefault(sop.instrument, []).append((sop.start, sop.end, ckey, sop))
    for inst in sorted(items_by_inst):
        items = items_by_inst[inst]
        bc = spec.batch_capacity[inst]
        chambers = spec.chambers(instance, inst)
        times = sorted({t for s, e, _, _ in items for t in (s, e)})
        overloaded = False
        for t in times:
            active = [it for it in items if it[0] <= t < it[1]]
            need = _chambers_needed(active, bc)
            if need > chambers and not overloaded:
                keys = sorted({str(it[2]) for it in active})
                first = min(active, key=lambda it: (it[0], it[3].job_id, it[3].op_index))[3]
                violations.append(
                    Violation(
                        kind="batching",
                        message=(
                            f"Instrument '{inst}' needs {need} chambers > {chambers} at t={t} "
                            f"(conditions {keys})."
                        ),
                        job_id=first.job_id,
                        op_index=first.op_index,
                        instrument=inst,
                        time=t,
                    )
                )
                overloaded = True
            elif need <= chambers:
                overloaded = False
    return violations


def check_batched_schedule(
    instance: Instance, spec: BatchingSpec, schedule: Schedule
) -> CheckResult:
    """``check_schedule`` plus ``check_batching``."""
    base = check_schedule(instance, schedule)
    extra = check_batching(instance, spec, schedule)
    viols = base.violations + tuple(extra)
    return CheckResult(feasible=not viols, violations=viols)


def assign_batch_slots(instance: Instance, spec: BatchingSpec, schedule: Schedule) -> Schedule:
    """Give batched operations concrete slot ``unit_index`` values (chamber * bc + position).

    Leaves the schedule unchanged if no consistent chamber assignment exists.
    """
    by_inst: dict[str, list[ScheduledOp]] = {}
    for sop in schedule.ops:
        if spec.is_batched(sop.instrument):
            by_inst.setdefault(sop.instrument, []).append(sop)
    new_units: dict[OpKey, int] = {}
    for inst, sops in by_inst.items():
        bc = spec.batch_capacity[inst]
        chambers = spec.chambers(instance, inst)
        groups: dict[Any, list[ScheduledOp]] = {}
        for sop in sops:
            ckey = spec.key_of((sop.job_id, sop.op_index))
            gk: Any = (ckey, sop.start, sop.end) if ckey is not None else ("_solo", sop.job_id, sop.op_index)
            groups.setdefault(gk, []).append(sop)
        batches: list[list[ScheduledOp]] = []
        for members in groups.values():
            members.sort(key=lambda o: (o.job_id, o.op_index))
            for i in range(0, len(members), bc):
                batches.append(members[i : i + bc])
        batches.sort(key=lambda b: (b[0].start, b[0].end, b[0].job_id))
        free = [0] * chambers
        for batch in batches:
            s = batch[0].start
            cands = [c for c in range(chambers) if free[c] <= s]
            if not cands:
                return schedule
            c = max(cands, key=lambda cc: (free[cc], -cc))
            free[c] = batch[0].end
            for pos, sop in enumerate(batch):
                new_units[(sop.job_id, sop.op_index)] = c * bc + pos
    ops = tuple(
        replace(sop, unit_index=new_units[(sop.job_id, sop.op_index)])
        if (sop.job_id, sop.op_index) in new_units
        else sop
        for sop in schedule.ops
    )
    return replace(schedule, ops=ops)


class _BatchState:
    """Resource bookkeeping for batch-aware list scheduling."""

    def __init__(self, instance: Instance, spec: BatchingSpec) -> None:
        self.instance = instance
        self.spec = spec
        self.pool: dict[str, list[tuple[int, int]]] = {i: [] for i in instance.capacities}
        # batched: list of [start, end, key, count]
        self.batches: dict[str, list[list[Any]]] = {
            i: [] for i in instance.capacities if spec.is_batched(i)
        }

    def _pool_fits(self, inst: str, s: int, e: int) -> bool:
        cap = self.instance.capacities[inst]
        ivs = self.pool[inst]
        points = [s] + [a for a, _ in ivs if s < a < e]
        for p in points:
            if sum(1 for a, b in ivs if a <= p < b) + 1 > cap:
                return False
        return True

    def _chamber_fits(self, inst: str, s: int, e: int) -> bool:
        chambers = self.spec.chambers(self.instance, inst)
        bts = self.batches[inst]
        points = [s] + [b[0] for b in bts if s < b[0] < e]
        for p in points:
            if sum(1 for b in bts if b[0] <= p < b[1]) + 1 > chambers:
                return False
        return True

    def earliest(
        self, key: OpKey, op: Operation, lo: int, join_slack: int = 0
    ) -> tuple[int, list[Any] | None]:
        """Earliest start >= lo; second item is the batch to join (or ``None``)."""
        inst = op.instrument
        dur = op.duration
        if not self.spec.is_batched(inst):
            cands = sorted({lo} | {b for _, b in self.pool[inst] if b > lo})
            for c in cands:
                if self._pool_fits(inst, c, c + dur):
                    return c, None
            raise RuntimeError("unreachable: pool never frees")
        new_s = _INF
        cands = sorted({lo} | {b[1] for b in self.batches[inst] if b[1] > lo})
        for c in cands:
            if self._chamber_fits(inst, c, c + dur):
                new_s = c
                break
        ckey = self.spec.key_of(key)
        best_join: list[Any] | None = None
        if ckey is not None:
            bc = self.spec.batch_capacity[inst]
            for b in self.batches[inst]:
                if b[2] == ckey and b[3] < bc and b[0] >= lo and b[1] - b[0] == dur:
                    if best_join is None or b[0] < best_join[0]:
                        best_join = b
        if best_join is not None and best_join[0] <= new_s + join_slack:
            return int(best_join[0]), best_join
        return new_s, None

    def commit(self, key: OpKey, op: Operation, s: int, join: list[Any] | None) -> None:
        inst = op.instrument
        if not self.spec.is_batched(inst):
            self.pool[inst].append((s, s + op.duration))
        elif join is not None:
            join[3] += 1
        else:
            self.batches[inst].append([s, s + op.duration, self.spec.key_of(key), 1])


def _place_job(
    state: _BatchState,
    instance: Instance,
    job: Job,
    *,
    enforce_windows: bool,
    join_slack: int,
    max_attempts: int = 400,
) -> list[ScheduledOp]:
    shift = 0
    for attempt in range(max_attempts + 1):
        windows = enforce_windows and attempt < max_attempts
        trial: list[tuple[OpKey, Operation, int, list[Any] | None]] = []
        prev_end = 0
        ok = True
        for idx, op in enumerate(job.ops):
            key = (job.job_id, idx)
            if idx == 0:
                lo, hi = job.release + shift, _INF
            else:
                eff_t = instance.effective_transfer_time(job.ops[idx - 1].instrument, op)
                lo = prev_end + max(op.min_wait, eff_t)
                hi = prev_end + op.max_wait if (windows and op.max_wait is not None) else _INF
            s, join = state.earliest(key, op, lo, join_slack)
            if s > hi:
                shift += max(1, s - hi)
                ok = False
                break
            trial.append((key, op, s, join))
            prev_end = s + op.duration
        if ok:
            out: list[ScheduledOp] = []
            for key, op, s, join in trial:
                state.commit(key, op, s, join)
                out.append(ScheduledOp(key[0], key[1], op.instrument, s, s + op.duration, name=op.name))
            return out
    raise RuntimeError(f"could not place job {job.job_id!r}.")


def _build_schedule(
    instance: Instance,
    spec: BatchingSpec,
    order: Sequence[Job],
    *,
    enforce_windows: bool = True,
    join_slack: int = 0,
    solver: str = "greedy_batching",
) -> Schedule:
    state = _BatchState(instance, spec)
    ops: list[ScheduledOp] = []
    for job in order:
        ops.extend(_place_job(state, instance, job, enforce_windows=enforce_windows, join_slack=join_slack))
    sched = Schedule(instance.name, solver, tuple(ops), status="OK")
    return assign_batch_slots(instance, spec, sched)


def _score(instance: Instance, spec: BatchingSpec, sched: Schedule) -> tuple[int, int, int]:
    chk = check_batched_schedule(instance, spec, sched)
    hard = sum(1 for v in chk.violations if v.kind != "deadline")
    dl = sum(1 for v in chk.violations if v.kind == "deadline")
    return (hard, dl, max((s.end for s in sched.ops), default=0))


def solve_greedy_batching(
    instance: Instance,
    spec: BatchingSpec,
    *,
    random_orders: int = 16,
    seed: int = 0,
    join_slack: int = 0,
) -> Schedule:
    """Batch-aware list scheduling.

    Jobs are placed one at a time; a batched operation joins an open compatible batch
    (same condition, room left, start >= its earliest start) when that is no later than
    opening a new chamber. A job whose ``max_wait`` window would break is shifted later and
    retried. Several job orders (EDD, release, and ``random_orders`` seeded shuffles) are
    tried and the best by (hard violations, deadline violations, makespan) is returned.
    """
    spec.validate(instance)
    jobs = [j for j in instance.jobs if j.ops]
    orders: list[list[Job]] = [
        sorted(jobs, key=lambda j: (j.deadline if j.deadline is not None else _INF, j.release, j.job_id)),
        sorted(jobs, key=lambda j: (j.release, j.job_id)),
    ]
    rng = random.Random(seed)
    for _ in range(random_orders):
        perm = list(jobs)
        rng.shuffle(perm)
        orders.append(perm)
    best: Schedule | None = None
    best_score: tuple[int, int, int] | None = None
    for order in orders:
        sched = _build_schedule(instance, spec, order, join_slack=join_slack)
        sc = _score(instance, spec, sched)
        if best_score is None or sc < best_score:
            best, best_score = sched, sc
    assert best is not None
    return best


def solve_sequential(instance: Instance) -> Schedule:
    """One job at a time in release order: trivially batching- and window-safe baseline."""
    ops: list[ScheduledOp] = []
    t = 0
    for job in sorted(instance.jobs, key=lambda j: (j.release, j.job_id)):
        t = max(t, job.release)
        for idx, op in enumerate(job.ops):
            if idx > 0:
                eff_t = instance.effective_transfer_time(job.ops[idx - 1].instrument, op)
                t += max(op.min_wait, eff_t)
            ops.append(ScheduledOp(job.job_id, idx, op.instrument, t, t + op.duration, name=op.name))
            t += op.duration
    return Schedule(instance.name, "sequential", tuple(ops), status="OK")


def _default_batch_capacity(cap: int) -> int:
    return 2 if cap % 2 == 0 else cap


def generate_batched_planted_instance(
    base: Instance,
    seed: int,
    *,
    batched_instruments: Sequence[str] = ("incubator", "centrifuge"),
    window_prob: float = 0.70,
    window_slack_max: int = 2,
    deadline_slack_max: int = 5,
    join_slack: int = 6,
) -> tuple[Instance, BatchingSpec, Schedule]:
    """Tag ``base`` with condition keys and plant a batching-respecting witness schedule.

    Steps: (1) per batched pool pick 2-3 condition keys (incubator) or 2 (centrifuge), each
    with one duration taken from the pool's duration quantiles, and snap every operation on
    that pool to its nearest key; (2) drop windows and deadlines and build a witness with
    batch-aware list scheduling in a seeded random job order; (3) re-plant
    ``max_wait = witness_wait + U{0..window_slack_max}`` on ``window_prob`` of transitions and
    ``deadline = witness_end + U{0..deadline_slack_max}``, as the planted generator does.
    """
    rng = random.Random(seed)
    caps: dict[str, int] = {}
    keys: dict[OpKey, str] = {}
    new_dur: dict[OpKey, int] = {}
    for inst in batched_instruments:
        cap = base.capacities.get(inst, 0)
        if cap <= 0:
            continue
        on_pool = [
            ((j.job_id, i), op.duration)
            for j in base.jobs
            for i, op in enumerate(j.ops)
            if op.instrument == inst
        ]
        if not on_pool:
            continue
        caps[inst] = _default_batch_capacity(cap)
        n_keys = rng.choice((2, 3)) if inst == "incubator" else 2
        durs = sorted(d for _, d in on_pool)
        picks: list[int] = []
        for q in range(n_keys):
            d = durs[min(len(durs) - 1, int((q + 0.5) * len(durs) / n_keys))]
            if d not in picks:
                picks.append(d)
        labels = _CONDITION_LABELS.get(inst, tuple(f"cond{i}" for i in range(3)))
        for key, d in on_pool:
            k_idx = min(range(len(picks)), key=lambda i: (abs(picks[i] - d), i))
            keys[key] = f"{inst}_{labels[k_idx]}_{picks[k_idx]}min"
            new_dur[key] = picks[k_idx]
    spec = BatchingSpec(batch_capacity=caps, condition_keys=keys)

    loose_jobs: list[Job] = []
    for job in base.jobs:
        ops = tuple(
            replace(op, duration=new_dur.get((job.job_id, i), op.duration), max_wait=None)
            for i, op in enumerate(job.ops)
        )
        loose_jobs.append(replace(job, ops=ops, deadline=None))
    loose = replace(base, jobs=tuple(loose_jobs))
    order = list(loose.jobs)
    rng.shuffle(order)
    witness_raw = _build_schedule(
        loose, spec, order, enforce_windows=False, join_slack=join_slack, solver="planted_witness"
    )
    w_by = witness_raw.by_key()

    jobs: list[Job] = []
    for job in loose.jobs:
        ops_out: list[Operation] = []
        for i, op in enumerate(job.ops):
            max_w: int | None = None
            if i > 0 and rng.random() < window_prob:
                wait = w_by[(job.job_id, i)].start - w_by[(job.job_id, i - 1)].end
                max_w = wait + rng.randint(0, window_slack_max)
            ops_out.append(replace(op, max_wait=max_w))
        end = w_by[(job.job_id, len(job.ops) - 1)].end
        jobs.append(replace(job, ops=tuple(ops_out), deadline=end + rng.randint(0, deadline_slack_max)))
    name = f"batched_{base.name}"
    tagged = Instance(
        name=name,
        capacities=dict(base.capacities),
        jobs=tuple(jobs),
        seed=seed,
        preset=f"batched_{base.preset}" if base.preset else "batched",
        transit_matrix=base.transit_matrix,
        setup_times=base.setup_times,
        blocking_handoff=base.blocking_handoff,
    )
    witness = replace(witness_raw, instance_name=name)
    spec.validate(tagged)
    chk = check_batched_schedule(tagged, spec, witness)
    if not chk.feasible:
        raise RuntimeError(f"planted witness infeasible: {chk.counts_by_kind()}")
    return tagged, spec, witness
