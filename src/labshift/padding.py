"""Explicit time padding for multi-protocol scheduling instances.

Three padding classes are applied to an :class:`~labshift.models.Instance` before solving:

* ``tight_window``  time-critical operations (substrate stop / TMB, trypsinization, heat
  shock, fixation, quench, lysis, enzymatic digestion). The critical operation must start
  right after the operation that starts its clock, and its successor (stop / neutralize /
  transfer) must start within ``tight_slack`` minutes of its end. Solvers then reserve the
  successor's instrument (liquid handler / arm) at exactly that moment - zero-slack
  reservation instead of hoping the robot is free.
* ``ramp``  instrument transition time is added to the operation duration: centrifuge
  spin-up/down, incubator door-open temperature recovery, thermocycler lid heat and ramps.
* ``flexible_hold``  operations that tolerate waiting (4 C holds, overnight coating,
  equilibration). Optional ``relax_flexible`` removes the successor's ``max_wait`` so the
  hold becomes a buffer other protocols can schedule into.

All functions are pure: a new Instance is returned together with a :class:`PaddingReport`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from labshift.models import Instance, Job, Operation

TIGHT_WINDOW_PATTERNS: dict[str, str] = {
    "substrate_stop": r"tmb|substrate|stop|develop",
    "trypsinization": r"trypsin|tryple|accutase|detach",
    "heat_shock": r"heat[_ -]?shock",
    "fixation": r"\bfix|pfa|formalin|paraformaldehyde",
    "quench": r"quench|neutrali[sz]",
    "lysis": r"lys(e|is)|bleach|denatur",
    "enzymatic_digestion": r"digest|dnase|rnase|proteinase|collagenase",
}
FLEXIBLE_PATTERNS: dict[str, str] = {
    "cold_hold": r"4c|cold|hold|store|fridge",
    "overnight": r"overnight",
    "coat_block": r"coat|block",
    "equilibration": r"equilibrat|thaw|prewarm|pre_warm",
}
DEFAULT_RAMP_MINUTES: dict[str, int] = {"centrifuge": 2, "incubator": 1, "thermocycler": 5}

_TIGHT = {k: re.compile(v, re.I) for k, v in TIGHT_WINDOW_PATTERNS.items()}
_FLEX = {k: re.compile(v, re.I) for k, v in FLEXIBLE_PATTERNS.items()}


HANDS_ON_INSTRUMENTS: frozenset[str] = frozenset({"liquid_handler", "robot_arm"})


def classify_operation(op: Operation, job: Job | None = None) -> tuple[str | None, tuple[str, ...]]:
    """Return ``(pad_class, matched_rules)`` for one operation from its name and setup tag.

    Only timed holds on passive instruments are ``tight_window``; hands-on operations that
    start or stop the clock (substrate dispense, stop solution) are ``tight_endpoint`` and are
    constrained through the neighbouring hold.
    """
    text = " ".join(x for x in (op.name, op.setup_tag or "") if x)
    tight = tuple(k for k, r in _TIGHT.items() if r.search(text))
    if tight:
        return ("tight_endpoint" if op.instrument in HANDS_ON_INSTRUMENTS else "tight_window"), tight
    flex = tuple(k for k, r in _FLEX.items() if r.search(text))
    if flex:
        return "flexible_hold", flex
    return None, ()


@dataclass(frozen=True)
class TimePaddingPolicy:
    """Padding parameters (integer minutes, matching labshift's time unit)."""

    tight_slack: int = 0
    ramp_minutes: Mapping[str, int] = field(default_factory=lambda: dict(DEFAULT_RAMP_MINUTES))
    relax_flexible: bool = True
    critical_ops: Mapping[str, Iterable[int]] = field(default_factory=dict)  # explicit overrides

    def __post_init__(self) -> None:
        if isinstance(self.tight_slack, bool) or not isinstance(self.tight_slack, int) or self.tight_slack < 0:
            raise ValueError("'tight_slack' must be an int >= 0.")
        for inst, m in self.ramp_minutes.items():
            if isinstance(m, bool) or not isinstance(m, int) or m < 0:
                raise ValueError(f"ramp_minutes[{inst!r}] must be an int >= 0.")


@dataclass
class PaddingReport:
    """What :func:`apply_time_padding` changed."""

    tight_ops: list[tuple[str, int, tuple[str, ...]]] = field(default_factory=list)
    ramp_ops: list[tuple[str, int, int]] = field(default_factory=list)
    flexible_ops: list[tuple[str, int, tuple[str, ...]]] = field(default_factory=list)
    tightened_waits: int = 0
    relaxed_waits: int = 0

    @property
    def ramp_minutes_added(self) -> int:
        return sum(m for _, _, m in self.ramp_ops)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tight_ops": [{"job_id": j, "op_index": i, "rules": list(r)} for j, i, r in self.tight_ops],
            "ramp_ops": [{"job_id": j, "op_index": i, "minutes": m} for j, i, m in self.ramp_ops],
            "flexible_ops": [{"job_id": j, "op_index": i, "rules": list(r)} for j, i, r in self.flexible_ops],
            "tightened_waits": self.tightened_waits,
            "relaxed_waits": self.relaxed_waits,
            "ramp_minutes_added": self.ramp_minutes_added,
        }


def _with_max_wait(op: Operation, cap: int) -> tuple[Operation, bool]:
    floor = max(op.min_wait, op.transfer_time)
    new = max(cap, floor)
    if op.max_wait is not None and op.max_wait <= new:
        return op, False
    return replace(op, max_wait=new), True


def apply_time_padding(instance: Instance, policy: TimePaddingPolicy | None = None) -> tuple[Instance, PaddingReport]:
    """Return a padded copy of ``instance`` and a report of every change."""
    pol = policy or TimePaddingPolicy()
    report = PaddingReport()
    new_jobs: list[Job] = []
    for job in instance.jobs:
        ops = list(job.ops)
        classes = [classify_operation(op, job) for op in ops]
        forced = set(pol.critical_ops.get(job.job_id, ()))
        for i in forced:
            if not 0 <= i < len(ops):
                raise ValueError(f"critical_ops index {i} out of range for job {job.job_id}.")
            classes[i] = ("tight_window", classes[i][1] or ("explicit",))
        for i, (cls, rules) in enumerate(classes):
            if cls == "tight_window":
                report.tight_ops.append((job.job_id, i, rules))
                if i > 0:  # the clock starts when the previous op (e.g. substrate dispense) ends
                    ops[i], changed = _with_max_wait(ops[i], pol.tight_slack)
                    report.tightened_waits += int(changed)
                if i + 1 < len(ops):  # successor (stop / neutralize / transfer) must follow at once
                    ops[i + 1], changed = _with_max_wait(ops[i + 1], pol.tight_slack)
                    report.tightened_waits += int(changed)
            elif cls == "flexible_hold":
                report.flexible_ops.append((job.job_id, i, rules))
                nxt_tight = i + 1 < len(ops) and classes[i + 1][0] == "tight_window"
                if pol.relax_flexible and i + 1 < len(ops) and ops[i + 1].max_wait is not None and not nxt_tight:
                    ops[i + 1] = replace(ops[i + 1], max_wait=None)
                    report.relaxed_waits += 1
        for i, op in enumerate(ops):
            ramp = int(pol.ramp_minutes.get(op.instrument, 0))
            if ramp > 0:
                ops[i] = replace(op, duration=op.duration + ramp)
                report.ramp_ops.append((job.job_id, i, ramp))
        new_jobs.append(replace(job, ops=tuple(ops)))
    return replace(instance, jobs=tuple(new_jobs)), report


__all__ = [
    "DEFAULT_RAMP_MINUTES",
    "FLEXIBLE_PATTERNS",
    "TIGHT_WINDOW_PATTERNS",
    "HANDS_ON_INSTRUMENTS",
    "PaddingReport",
    "TimePaddingPolicy",
    "apply_time_padding",
    "classify_operation",
]
