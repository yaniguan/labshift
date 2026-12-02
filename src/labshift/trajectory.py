"""Robot duty-cycle metrics and concurrent-trajectory export for solved schedules.

``duty_cycle_report`` separates hands-on robot time (``liquid_handler``, ``robot_arm`` and
other active instruments) from passive instrument time (incubation, centrifugation, plate
reads) and compares the interleaved makespan with a serial one-protocol-at-a-time baseline.

``schedule_to_trajectory`` renders a schedule as a ``protocol-trajectory/v1`` record: a
time-ordered event list plus a compact text form, so solved multi-protocol schedules can be
packed as training sequences (``cu_seqlens`` packing in labbench-posttrain / YLM).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from labshift.models import Instance, Schedule

TRAJECTORY_SCHEMA = "protocol-trajectory/v1"
ACTIVE_INSTRUMENTS: tuple[str, ...] = ("liquid_handler", "robot_arm")


def serial_makespan(instance: Instance) -> int:
    """Makespan if jobs ran one after another with no overlap (minimal waits honoured)."""
    total = 0
    for job in instance.jobs:
        span = 0
        for k, op in enumerate(job.ops):
            if k > 0:
                span += max(op.min_wait, op.transfer_time)
            span += op.duration
        total += span
    return total


def duty_cycle_report(
    instance: Instance,
    schedule: Schedule,
    *,
    active_instruments: Iterable[str] = ACTIVE_INSTRUMENTS,
) -> dict[str, Any]:
    """Active robot handling vs passive wait, per job and overall.

    ``robot_duty_cycle`` is normalised by the number of hands-on units (e.g. two liquid
    handlers), so it is the busy fraction of the robot fleet; ``robot_duty_cycle_serial`` is
    the same work spread over the serial makespan.
    """
    active = set(active_instruments)
    if not schedule.ops:
        return {"makespan": 0, "active_minutes": 0, "robot_duty_cycle": None, "jobs": {}}
    t0 = min(s.start for s in schedule.ops)
    t1 = max(s.end for s in schedule.ops)
    makespan = t1 - t0
    per_job: dict[str, dict[str, Any]] = {}
    for job in instance.jobs:
        sops = [s for s in schedule.ops if s.job_id == job.job_id]
        if not sops:
            continue
        a = sum(s.end - s.start for s in sops if s.instrument in active)
        p = sum(s.end - s.start for s in sops if s.instrument not in active)
        span = max(s.end for s in sops) - min(s.start for s in sops)
        per_job[job.job_id] = {
            "span": span,
            "active_minutes": a,
            "passive_minutes": p,
            "idle_wait_minutes": span - a - p,
            "duty_cycle": round(a / span, 4) if span else None,
        }
    active_total = sum(v["active_minutes"] for v in per_job.values())
    ser = serial_makespan(instance)
    units = sum(int(c) for k, c in instance.capacities.items() if k in active) or 1
    return {
        "makespan": makespan,
        "serial_makespan": ser,
        "throughput_speedup": round(ser / makespan, 3) if makespan else None,
        "active_minutes": active_total,
        "passive_minutes": sum(v["passive_minutes"] for v in per_job.values()),
        "active_units": units,
        "robot_duty_cycle": round(active_total / (makespan * units), 4) if makespan else None,
        "robot_duty_cycle_serial": round(active_total / ser, 4) if ser else None,
        "median_job_duty_cycle": _median([v["duty_cycle"] for v in per_job.values() if v["duty_cycle"] is not None]),
        "jobs": per_job,
    }


def _hms(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def schedule_to_trajectory(
    instance: Instance,
    schedule: Schedule,
    *,
    trajectory_id: str | None = None,
    padding: Mapping[str, Any] | None = None,
    active_instruments: Iterable[str] = ACTIVE_INSTRUMENTS,
) -> dict[str, Any]:
    """Convert a schedule into a ``protocol-trajectory/v1`` JSON-serializable record."""
    active = set(active_instruments)
    pad_class: dict[tuple[str, int], str] = {}
    if padding:
        for entry in padding.get("ramp_ops", ()):
            pad_class[(entry["job_id"], entry["op_index"])] = "ramp"
        for entry in padding.get("flexible_ops", ()):
            pad_class[(entry["job_id"], entry["op_index"])] = "flexible_hold"
        for entry in padding.get("tight_ops", ()):
            pad_class[(entry["job_id"], entry["op_index"])] = "tight_window"
    jobs = {j.job_id: j for j in instance.jobs}
    events: list[dict[str, Any]] = []
    for s in sorted(schedule.ops, key=lambda x: (x.start, x.end, x.job_id, x.op_index)):
        op = jobs[s.job_id].ops[s.op_index]
        events.append({
            "t_start": s.start,
            "t_end": s.end,
            "protocol_id": s.job_id,
            "op_index": s.op_index,
            "step_index": s.op_index,
            "kind": "active" if s.instrument in active else "hold",
            "resource": s.instrument if s.unit_index is None else f"{s.instrument}#{s.unit_index}",
            "text": op.name,
            "pad_class": pad_class.get((s.job_id, s.op_index)),
        })
    ids = [j.job_id for j in instance.jobs]
    alias = {j: f"P{i + 1}" for i, j in enumerate(ids)}
    duty = duty_cycle_report(instance, schedule, active_instruments=active)
    lines = [f"<trajectory id={trajectory_id or instance.name} protocols={len(ids)} makespan={_hms(duty['makespan'])} "
             f"robot_duty={duty['robot_duty_cycle']}>"]
    lines += [f"{alias[j]} = {j}" for j in ids]
    for e in events:
        tag = f" pad={e['pad_class']}" if e["pad_class"] else ""
        pid = str(e["protocol_id"])
        lines.append(f"[{_hms(int(e['t_start']))}-{_hms(int(e['t_end']))}] {alias[pid]}.op{int(e['op_index']) + 1} "
                     f"{str(e['kind']).upper()} {e['resource']}{tag} | {e['text']}")
    lines.append("</trajectory>")
    return {
        "schema": TRAJECTORY_SCHEMA,
        "trajectory_id": trajectory_id or instance.name,
        "source": "labshift",
        "solver": schedule.solver,
        "protocol_ids": ids,
        "time_unit": "min",
        "capacities": dict(instance.capacities),
        "events": events,
        "metrics": {k: v for k, v in duty.items() if k != "jobs"} | {"per_protocol": duty["jobs"]},
        "padding": dict(padding) if padding else None,
        "text": "\n".join(lines),
    }


def write_trajectories_jsonl(records: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return out


def _median(xs: Sequence[float]) -> float | None:
    s = sorted(xs)
    if not s:
        return None
    m = len(s) // 2
    return round(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2, 4)


__all__ = [
    "ACTIVE_INSTRUMENTS",
    "TRAJECTORY_SCHEMA",
    "duty_cycle_report",
    "schedule_to_trajectory",
    "serial_makespan",
    "write_trajectories_jsonl",
]
