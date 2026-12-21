"""Lean 4 FuzzyDBM slack-preserving workcell schedule IR and WLP / Chemputer XDL -> .lean transpiler.

Bridges natural-language wet-lab protocols (WLP) and multi-vessel Chemputer XDL procedures into
`LabShiftLean` (`lean/LabShiftLean.lean`, Section 7):
1. Represents fuzzy operation durations (e.g., WLP-106 ``"30 min [5 min .. overnight]"``) and fuzzy
   causal precedence lags (``"Quickly"``, ``"Immediately"``) as exact integer trapezoidal
   ``FuzzyVal`` intervals over permille ``alpha``-cuts ``alpha in [0, 1000]``.
2. Mirrors ``LabShiftLean.checkFuzzyScheduleAtAlpha``, ``preservedFuzzySlackS``, and the 4-valued
   Possibility / Necessity classifier ``verifyFuzzyWorkcellSchedule`` (``necessarilyFeasible``,
   ``coreFeasibleNeedsNarrowing``, ``epistemicSensorRequired``, ``infeasible``).
3. Transpiles WLP ``.txt`` protocols and Chemputer ``.xdl`` procedures (including ``<Blueprint>``
   macro expansion and concurrent ``queue='A'/'B'/'C'`` branches) into standalone, kernel-verifiable
   Lean 4 ``fuzzy_workcell_protocol`` DSL modules.
4. Quantifies scheduling slack gained over premature crisp point compilation and resolves multi-pool
   workcell contention where crisp compilation deadlocks on quench deadlines.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

VerdictKind = Literal[
    "necessarilyFeasible",
    "coreFeasibleNeedsNarrowing",
    "epistemicSensorRequired",
    "infeasible",
]

_REPO_ROOT = Path(__file__).resolve().parents[2]

_REAGENT_TYPO_OPEN_RE = re.compile(r"<\s*Reagnet\b", re.IGNORECASE)
_REAGENT_TYPO_CLOSE_RE = re.compile(r"</\s*Reagnet\s*>", re.IGNORECASE)

_DURATION_TOKEN_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>milliseconds?|ms|seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)\b",
    re.IGNORECASE,
)

_RANGE_DURATION_RE = re.compile(
    r"\b(?P<lo>\d+(?:\.\d+)?)\s*(?:-|to|and)\s*(?P<hi>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|hr|h)\b",
    re.IGNORECASE,
)

_EXACT_DURATION_RE = re.compile(
    r"\bexactly\s+(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|hr|h)\b",
    re.IGNORECASE,
)

_AS_SHORT_AS_OVERNIGHT_RE = re.compile(
    r"as\s+short\s+as\s+(?P<short_val>\d+(?:\.\d+)?)\s*"
    r"(?P<short_unit>seconds?|secs?|minutes?|mins?|hours?|hrs?)"
    r".*?as\s+long\s+as\s+overnight",
    re.IGNORECASE | re.DOTALL,
)


def _unit_to_seconds(unit: str) -> float:
    low = unit.strip().lower()
    if low in ("ms", "millisecond", "milliseconds"):
        return 0.001
    if low.startswith("s"):
        return 1.0
    if low.startswith("m"):
        return 60.0
    if low.startswith("h"):
        return 3600.0
    if low.startswith("d"):
        return 86400.0
    raise ValueError(f"Unsupported duration unit: {unit!r}")


def _sanitize_lean_ident(raw: str, *, fallback: str = "protocol_ir") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw.strip())
    cleaned = cleaned.strip("_")
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        cleaned = f"p_{cleaned}"
    return cleaned


def _escape_lean_str(raw: str) -> str:
    return raw.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def resolve_corpus_path(path_like: str | Path, *, repo_root: Path | None = None) -> Path:
    """Resolve a WLP or Chemputer XDL path from ``data/`` with CI fallback to ``tests/fixtures/``."""
    root = repo_root if repo_root is not None else _REPO_ROOT
    candidate = Path(path_like)
    if candidate.is_file():
        return candidate
    rel_cand = root / candidate
    if rel_cand.is_file():
        return rel_cand
    fname = candidate.name
    for fallback_dir in (
        root / "data" / "open_benchmarks" / "raw" / "wlp",
        root / "data" / "workcell_logs" / "zenodo_15080399",
        root / "tests" / "fixtures" / "wlp",
        root / "tests" / "fixtures" / "workcell_logs",
    ):
        fb = fallback_dir / fname
        if fb.is_file():
            return fb
    raise FileNotFoundError(f"Could not locate protocol corpus file: {path_like!r}")


# ---------------------------------------------------------------------------
# 1. Exact Integer Interval & Trapezoidal FuzzyVal (Mirrors LabShiftLean)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    """Closed integer interval ``[lo, hi]`` in exact integer seconds."""

    lo: int
    hi: int

    def wf(self) -> bool:
        return self.lo <= self.hi

    def mem(self, x: int) -> bool:
        return self.lo <= x <= self.hi

    def subset_of(self, other: Interval) -> bool:
        return other.lo <= self.lo and self.hi <= other.hi

    def intersect(self, other: Interval) -> Interval | None:
        new_lo = max(self.lo, other.lo)
        new_hi = min(self.hi, other.hi)
        if new_lo <= new_hi:
            return Interval(lo=new_lo, hi=new_hi)
        return None


@dataclass(frozen=True)
class FuzzyVal:
    """Trapezoidal fuzzy quantity ``<supp_lo, core_lo, core_hi, supp_hi>`` over integer seconds."""

    supp_lo: int
    core_lo: int
    core_hi: int
    supp_hi: int
    label: str = "crisp"

    def wf(self) -> bool:
        return self.supp_lo <= self.core_lo <= self.core_hi <= self.supp_hi

    @classmethod
    def crisp(cls, value: int, label: str = "crisp") -> FuzzyVal:
        iv = int(value)
        return cls(supp_lo=iv, core_lo=iv, core_hi=iv, supp_hi=iv, label=label)

    @classmethod
    def with_tol(cls, value: int, tol: int, label: str = "tol") -> FuzzyVal:
        iv = int(value)
        t = max(0, int(tol))
        return cls(supp_lo=iv - t, core_lo=iv, core_hi=iv, supp_hi=iv + t, label=label)

    @property
    def core_interval(self) -> Interval:
        return Interval(lo=self.core_lo, hi=self.core_hi)

    @property
    def support_interval(self) -> Interval:
        return Interval(lo=self.supp_lo, hi=self.supp_hi)

    @property
    def defuzz_core(self) -> int:
        """Lower-midpoint of the 1-cut core ``(core_lo + core_hi) // 2`` matching Lean ``Int.ediv``."""
        return (self.core_lo + self.core_hi) // 2

    @property
    def slack_s(self) -> int:
        """Preserved 0-cut support width ``supp_hi - supp_lo`` in seconds."""
        return self.supp_hi - self.supp_lo

    def alpha_cut(self, alpha_permille: int) -> Interval:
        """Outward-rounded conservative integer ``alpha``-cut for ``alpha in [0, 1000]`` permille."""
        if alpha_permille < 0:
            raise ValueError(f"alpha_permille must be non-negative, got {alpha_permille}")
        clamped = min(int(alpha_permille), 1000)
        lo = self.supp_lo + ((self.core_lo - self.supp_lo) * clamped) // 1000
        hi = self.supp_hi - ((self.supp_hi - self.core_hi) * clamped) // 1000
        return Interval(lo=lo, hi=hi)

    @staticmethod
    def meet(q1: FuzzyVal, q2: FuzzyVal) -> FuzzyVal | None:
        """Contextual fuzzy meet ``q1 cap q2`` refining a lexical prior with an explicit hint."""
        supp = q1.support_interval.intersect(q2.support_interval)
        if supp is None:
            return None
        core = q1.core_interval.intersect(q2.core_interval)
        merged_lbl = f"{q1.label}_meet_{q2.label}"
        if core is not None:
            return FuzzyVal(
                supp_lo=supp.lo,
                core_lo=max(supp.lo, core.lo),
                core_hi=min(supp.hi, core.hi),
                supp_hi=supp.hi,
                label=merged_lbl,
            )
        return FuzzyVal(
            supp_lo=supp.lo,
            core_lo=supp.lo,
            core_hi=supp.hi,
            supp_hi=supp.hi,
            label=merged_lbl,
        )

    def clamp_to_core(self) -> FuzzyVal:
        """Collapse 0-cut support tails onto the verified 1-cut core ``[core_lo, core_hi]``."""
        return FuzzyVal(
            supp_lo=self.core_lo,
            core_lo=self.core_lo,
            core_hi=self.core_hi,
            supp_hi=self.core_hi,
            label=f"{self.label}[narrowed->core]",
        )

    def to_lean_dsl(self) -> str:
        """Render as a ``LabShiftLean`` ``l5_fuzzy_qty`` DSL token."""
        lex_token = _LEXICON_DSL_BY_VALUE.get(
            (self.supp_lo, self.core_lo, self.core_hi, self.supp_hi, self.label)
        )
        if lex_token is not None:
            return lex_token
        if self.supp_lo == self.core_lo == self.core_hi == self.supp_hi:
            return f"crisp({self.core_lo})"
        if (
            self.core_lo == self.core_hi
            and (self.core_lo - self.supp_lo) == (self.supp_hi - self.core_hi)
            and self.label == "tol"
        ):
            tol = self.core_lo - self.supp_lo
            return f"tol({self.core_lo} +- {tol})"
        safe_lbl = _escape_lean_str(self.label)
        return f'trap({self.supp_lo}, {self.core_lo}, {self.core_hi}, {self.supp_hi}; "{safe_lbl}")'


class FuzzyLexicon:
    """Wet-lab (WLP) and Chemputer XDL fuzzy temporal/physical lexicon mirroring ``LabShiftLean``."""

    ROOM_TEMP = FuzzyVal(180, 210, 240, 270, "~RT")
    COLD_ROOM = FuzzyVal(20, 35, 50, 80, "~cold_room")
    ON_ICE = FuzzyVal(0, 0, 20, 40, "~on_ice")
    BODY_TEMP_37C = FuzzyVal(365, 368, 372, 375, "~37C")
    OVERNIGHT = FuzzyVal(28800, 43200, 50400, 64800, "~overnight(8-18h)")
    BRIEFLY_WASH = FuzzyVal(10, 20, 45, 90, "~briefly_wash")
    BRIEFLY_DRY = FuzzyVal(180, 600, 900, 1200, "~briefly_dry")
    IMMEDIATELY_LAG = FuzzyVal(0, 0, 5, 15, "~immediately")
    QUICKLY_LAG = FuzzyVal(0, 5, 15, 30, "~quickly")
    GENTLY_MIX = FuzzyVal(40, 80, 160, 240, "~gently")
    WELL_MIX = FuzzyVal(180, 300, 500, 750, "~mix_well")
    VIGOROUSLY_VORTEX = FuzzyVal(800, 1200, 1800, 2500, "~vigorously")
    XDL_STIR_24H = FuzzyVal(82800, 86400, 86400, 93600, "~xdl_stir_24h[23..26h]")
    XDL_STIR_12H = FuzzyVal(41400, 43200, 43200, 46800, "~xdl_stir_12h[11.5..13h]")
    XDL_EVAP_15M = FuzzyVal(780, 900, 900, 1200, "~xdl_evap_15m[13..20m]")
    # Extended entries aligned with auto-lab catalog/fuzzy_lexicon_v1.json
    BRIEFLY_SPIN = FuzzyVal(2, 5, 10, 15, "~brieflySpin")
    BRIEFLY_VORTEX = FuzzyVal(2, 5, 10, 20, "~brieflyVortex")
    DRY_ICE = FuzzyVal(-800, -790, -780, -760, "~dryIce")
    FREEZER_20 = FuzzyVal(-250, -220, -180, -150, "~freezer20")
    ULTRA_LOW_80 = FuzzyVal(-860, -820, -780, -700, "~ultraLow80")
    WARM = FuzzyVal(300, 350, 420, 500, "~warm")
    # Canonical upper support for overnight invariance windows (auto-lab fuzzy-lexicon/v1)
    OVERNIGHT_CANONICAL_SUPP_HI_S = OVERNIGHT.supp_hi  # 64800 s (18 h)


_LEXICON_DSL_BY_VALUE: dict[tuple[int, int, int, int, str], str] = {
    (180, 210, 240, 270, "~RT"): "~roomTemp",
    (20, 35, 50, 80, "~cold_room"): "~coldRoom",
    (0, 0, 20, 40, "~on_ice"): "~onIce",
    (365, 368, 372, 375, "~37C"): "~body37C",
    (28800, 43200, 50400, 64800, "~overnight(8-18h)"): "~overnight",
    (10, 20, 45, 90, "~briefly_wash"): "~brieflyWash",
    (180, 600, 900, 1200, "~briefly_dry"): "~brieflyDry",
    (0, 0, 5, 15, "~immediately"): "~immediately",
    (0, 5, 15, 30, "~quickly"): "~quickly",
    (40, 80, 160, 240, "~gently"): "~gently",
    (180, 300, 500, 750, "~mix_well"): "~mixWell",
    (800, 1200, 1800, 2500, "~vigorously"): "~vigorously",
    (82800, 86400, 86400, 93600, "~xdl_stir_24h[23..26h]"): "~xdlStir24h",
    (41400, 43200, 43200, 46800, "~xdl_stir_12h[11.5..13h]"): "~xdlStir12h",
    (780, 900, 900, 1200, "~xdl_evap_15m[13..20m]"): "~xdlEvap15m",
}


# ---------------------------------------------------------------------------
# 2. FuzzySchedOp, FuzzyPrecedenceEdge & Exact LabShiftLean FuzzyDBM Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FuzzySchedOp:
    """Scheduled workcell operation mirroring ``LabShiftLean.FuzzySchedOp``."""

    op_id: int
    name: str
    pool_id: int
    machine_idx: int
    pool_cap: int
    start_s: int
    scheduled_dur_s: int
    dur_s: FuzzyVal
    exec_jitter_s: FuzzyVal = field(default_factory=lambda: FuzzyVal.crisp(0))
    release_s: int = 0
    deadline_s: int = 180_000
    required_sensor: str | None = None
    instrument: str = "workcell"

    @property
    def scheduled_end_s(self) -> int:
        return self.start_s + self.scheduled_dur_s

    def end_at_alpha(self, alpha_permille: int) -> int:
        jitter_hi = max(0, self.exec_jitter_s.alpha_cut(alpha_permille).hi)
        return self.start_s + self.scheduled_dur_s + jitter_hi

    @property
    def slack_s(self) -> int:
        return self.dur_s.supp_hi - self.dur_s.supp_lo

    def narrow_to_core(self) -> FuzzySchedOp:
        clamped_exec = max(
            self.dur_s.core_lo,
            min(self.dur_s.core_hi, self.scheduled_dur_s),
        )
        return FuzzySchedOp(
            op_id=self.op_id,
            name=self.name,
            pool_id=self.pool_id,
            machine_idx=self.machine_idx,
            pool_cap=self.pool_cap,
            start_s=self.start_s,
            scheduled_dur_s=clamped_exec,
            dur_s=self.dur_s.clamp_to_core(),
            exec_jitter_s=self.exec_jitter_s.clamp_to_core(),
            release_s=self.release_s,
            deadline_s=self.deadline_s,
            required_sensor=self.required_sensor,
            instrument=self.instrument,
        )

    def to_crisp_point_op(self) -> FuzzySchedOp:
        """Prematurely defuzzify duration to a single crisp integer ``defuzz_core`` (0 slack)."""
        c_dur = max(1, self.dur_s.defuzz_core)
        return FuzzySchedOp(
            op_id=self.op_id,
            name=self.name,
            pool_id=self.pool_id,
            machine_idx=self.machine_idx,
            pool_cap=self.pool_cap,
            start_s=self.start_s,
            scheduled_dur_s=c_dur,
            dur_s=FuzzyVal.crisp(c_dur, f"{self.dur_s.label}[crisp]"),
            exec_jitter_s=self.exec_jitter_s,
            release_s=self.release_s,
            deadline_s=self.deadline_s,
            required_sensor=self.required_sensor,
            instrument=self.instrument,
        )

    def to_lean_dsl(self) -> str:
        safe_nm = _escape_lean_str(self.name)
        dur_dsl = self.dur_s.to_lean_dsl()
        has_nonzero_jitter = not (
            self.exec_jitter_s.supp_lo == 0
            and self.exec_jitter_s.core_lo == 0
            and self.exec_jitter_s.core_hi == 0
            and self.exec_jitter_s.supp_hi == 0
        )
        if self.required_sensor is not None:
            safe_sens = _escape_lean_str(self.required_sensor)
            return (
                f'sensor_op {self.op_id} "{safe_nm}" pool {self.pool_id} lane {self.machine_idx} '
                f"cap {self.pool_cap} start {self.start_s} exec {self.scheduled_dur_s} "
                f'dur {dur_dsl} deadline {self.deadline_s} sensor "{safe_sens}"'
            )
        if has_nonzero_jitter:
            jit_dsl = self.exec_jitter_s.to_lean_dsl()
            return (
                f'jitter_op {self.op_id} "{safe_nm}" pool {self.pool_id} lane {self.machine_idx} '
                f"cap {self.pool_cap} start {self.start_s} exec {self.scheduled_dur_s} "
                f"dur {dur_dsl} jitter {jit_dsl} deadline {self.deadline_s}"
            )
        return (
            f'sched_op {self.op_id} "{safe_nm}" pool {self.pool_id} lane {self.machine_idx} '
            f"cap {self.pool_cap} start {self.start_s} exec {self.scheduled_dur_s} "
            f"dur {dur_dsl} deadline {self.deadline_s}"
        )


@dataclass(frozen=True)
class FuzzyPrecedenceEdge:
    """Precedence and fuzzy lag/quench edge mirroring ``LabShiftLean.FuzzyPrecedenceEdge``."""

    pred_op_id: int
    succ_op_id: int
    lag_s: FuzzyVal = field(default_factory=lambda: FuzzyVal.crisp(0))
    max_quench_lag_s: int | None = None
    hazard: str = "CAUSAL"

    def narrow_to_core(self) -> FuzzyPrecedenceEdge:
        return FuzzyPrecedenceEdge(
            pred_op_id=self.pred_op_id,
            succ_op_id=self.succ_op_id,
            lag_s=self.lag_s.clamp_to_core(),
            max_quench_lag_s=self.max_quench_lag_s,
            hazard=self.hazard,
        )

    def to_lean_dsl(self) -> str:
        lag_dsl = self.lag_s.to_lean_dsl()
        if self.max_quench_lag_s is not None:
            return (
                f"quench_fedge {self.pred_op_id} -> {self.succ_op_id} "
                f"lag {lag_dsl} deadline {self.max_quench_lag_s}"
            )
        return f"fedge {self.pred_op_id} -> {self.succ_op_id} lag {lag_dsl}"


@dataclass(frozen=True)
class FuzzyWorkcellCaps:
    """Workcell live-sensor and human-watchpoint capabilities."""

    available_sensors: tuple[str, ...] = ()
    human_watchpoint: bool = False


@dataclass(frozen=True)
class RegimeViolationMirror:
    """Structured violation mirroring ``LabShiftLean.RegimeViolation``."""

    rule: str
    detail: str


@dataclass(frozen=True)
class FuzzyScheduleVerificationResult:
    """Result of 4-valued ``verify_fuzzy_workcell_schedule``."""

    verdict: VerdictKind
    preserved_slack_s: int
    crisp_baseline_slack_s: int
    slack_gain_over_crisp_s: int
    core_makespan_s: int
    scheduled_makespan_s: int
    ops: tuple[FuzzySchedOp, ...]
    edges: tuple[FuzzyPrecedenceEdge, ...]
    violation: RegimeViolationMirror | None = None
    sensor_message: str | None = None
    narrowed_ops: tuple[FuzzySchedOp, ...] | None = None
    narrowed_edges: tuple[FuzzyPrecedenceEdge, ...] | None = None


def preserved_fuzzy_slack_s(ops: Sequence[FuzzySchedOp]) -> int:
    """Exact mirror of ``LabShiftLean.preservedFuzzySlackS``."""
    return sum(o.dur_s.supp_hi - o.dur_s.supp_lo for o in ops)


def _has_unique_fuzzy_op_ids(ops: Sequence[FuzzySchedOp]) -> bool:
    seen: set[int] = set()
    for op in ops:
        if op.op_id in seen:
            return False
        seen.add(op.op_id)
    return True


def _fuzzy_op_bounds_at_alpha(alpha_permille: int, op: FuzzySchedOp) -> bool:
    return (
        op.dur_s.wf()
        and op.exec_jitter_s.wf()
        and op.scheduled_dur_s > 0
        and op.dur_s.supp_lo <= op.scheduled_dur_s <= op.dur_s.supp_hi
        and 0 <= op.machine_idx < op.pool_cap
        and 0 <= op.release_s <= op.start_s
        and op.end_at_alpha(alpha_permille) <= op.deadline_s
    )


def _fuzzy_edge_ok_at_alpha(
    alpha_permille: int,
    op_map: Mapping[int, FuzzySchedOp],
    edge: FuzzyPrecedenceEdge,
) -> bool:
    pred = op_map.get(edge.pred_op_id)
    succ = op_map.get(edge.succ_op_id)
    if pred is None or succ is None:
        return False
    if not edge.lag_s.wf() or edge.pred_op_id == edge.succ_op_id:
        return False
    if pred.end_at_alpha(alpha_permille) > succ.start_s:
        return False
    if pred.scheduled_end_s + edge.lag_s.supp_lo > succ.start_s:
        return False
    if edge.max_quench_lag_s is not None:
        if succ.start_s - pred.scheduled_end_s > edge.max_quench_lag_s:
            return False
        if edge.lag_s.alpha_cut(alpha_permille).hi > edge.max_quench_lag_s:
            return False
    return True


def _all_fuzzy_pairs_disjoint_at_alpha(
    alpha_permille: int,
    ops: Sequence[FuzzySchedOp],
) -> bool:
    for a in ops:
        a_end = a.end_at_alpha(alpha_permille)
        for b in ops:
            if (
                a.op_id == b.op_id
                or a.pool_id != b.pool_id
                or a.machine_idx != b.machine_idx
                or a_end <= b.start_s
                or b.end_at_alpha(alpha_permille) <= a.start_s
            ):
                continue
            return False
    return True


def check_fuzzy_schedule_at_alpha(
    alpha_permille: int,
    ops: Sequence[FuzzySchedOp],
    edges: Sequence[FuzzyPrecedenceEdge],
) -> RegimeViolationMirror | None:
    """Exact Python mirror of ``LabShiftLean.checkFuzzyScheduleAtAlpha``."""
    if not _has_unique_fuzzy_op_ids(ops):
        return RegimeViolationMirror(
            rule="fuzzy_duplicate_op_id",
            detail="every FuzzySchedOp must carry a distinct opId",
        )
    if not all(_fuzzy_op_bounds_at_alpha(alpha_permille, op) for op in ops):
        return RegimeViolationMirror(
            rule="fuzzy_op_envelope_or_deadline",
            detail=(
                "operation violates trapezoid well-formedness, 0-cut chemical validity support, "
                "capacity, release, or deadline"
            ),
        )
    op_map: dict[int, FuzzySchedOp] = {}
    for op in ops:
        if op.op_id not in op_map:
            op_map[op.op_id] = op
    if not all(_fuzzy_edge_ok_at_alpha(alpha_permille, op_map, edge) for edge in edges):
        return RegimeViolationMirror(
            rule="fuzzy_dbm_precedence_or_quench",
            detail=(
                "precedence edge violates causal completion, minimum lag, "
                "or quench deadline at alpha-cut"
            ),
        )
    if not _all_fuzzy_pairs_disjoint_at_alpha(alpha_permille, ops):
        return RegimeViolationMirror(
            rule="fuzzy_machine_mutual_exclusion",
            detail="two operations overlap on the same workcell instrument lane under alpha-cut jitter",
        )
    return None


def find_missing_workcell_sensor(
    caps: FuzzyWorkcellCaps,
    ops: Sequence[FuzzySchedOp],
) -> str | None:
    """Exact mirror of ``LabShiftLean.findMissingWorkcellSensor``."""
    avail = set(caps.available_sensors)
    for op in ops:
        if op.required_sensor is not None:
            if op.required_sensor not in avail and not caps.human_watchpoint:
                return (
                    f"operation '{op.name}' requires live sensor '{op.required_sensor}' "
                    "or humanWatchpoint"
                )
    return None


def verify_fuzzy_workcell_schedule(
    ops: Sequence[FuzzySchedOp],
    edges: Sequence[FuzzyPrecedenceEdge],
    caps: FuzzyWorkcellCaps | None = None,
) -> FuzzyScheduleVerificationResult:
    """Exact Python mirror of ``LabShiftLean.verifyFuzzyWorkcellSchedule``."""
    resolved_caps = caps if caps is not None else FuzzyWorkcellCaps()
    ops_tup = tuple(ops)
    edges_tup = tuple(edges)
    slack = preserved_fuzzy_slack_s(ops_tup)
    core_ms = max((o.start_s + max(1, o.dur_s.defuzz_core) for o in ops_tup), default=0)
    sched_ms = max((o.scheduled_end_s for o in ops_tup), default=0)

    missing_sensor = find_missing_workcell_sensor(resolved_caps, ops_tup)
    if missing_sensor is not None:
        return FuzzyScheduleVerificationResult(
            verdict="epistemicSensorRequired",
            preserved_slack_s=slack,
            crisp_baseline_slack_s=0,
            slack_gain_over_crisp_s=slack,
            core_makespan_s=core_ms,
            scheduled_makespan_s=sched_ms,
            ops=ops_tup,
            edges=edges_tup,
            sensor_message=missing_sensor,
        )

    supp_viol = check_fuzzy_schedule_at_alpha(0, ops_tup, edges_tup)
    if supp_viol is None:
        return FuzzyScheduleVerificationResult(
            verdict="necessarilyFeasible",
            preserved_slack_s=slack,
            crisp_baseline_slack_s=0,
            slack_gain_over_crisp_s=slack,
            core_makespan_s=core_ms,
            scheduled_makespan_s=sched_ms,
            ops=ops_tup,
            edges=edges_tup,
        )

    nar_ops = tuple(o.narrow_to_core() for o in ops_tup)
    nar_edges = tuple(e.narrow_to_core() for e in edges_tup)
    core_viol = check_fuzzy_schedule_at_alpha(0, nar_ops, nar_edges)
    if core_viol is None:
        return FuzzyScheduleVerificationResult(
            verdict="coreFeasibleNeedsNarrowing",
            preserved_slack_s=preserved_fuzzy_slack_s(nar_ops),
            crisp_baseline_slack_s=0,
            slack_gain_over_crisp_s=preserved_fuzzy_slack_s(nar_ops),
            core_makespan_s=core_ms,
            scheduled_makespan_s=max((o.scheduled_end_s for o in nar_ops), default=0),
            ops=ops_tup,
            edges=edges_tup,
            violation=supp_viol,
            narrowed_ops=nar_ops,
            narrowed_edges=nar_edges,
        )

    return FuzzyScheduleVerificationResult(
        verdict="infeasible",
        preserved_slack_s=0,
        crisp_baseline_slack_s=0,
        slack_gain_over_crisp_s=0,
        core_makespan_s=core_ms,
        scheduled_makespan_s=sched_ms,
        ops=ops_tup,
        edges=edges_tup,
        violation=core_viol,
    )


# ---------------------------------------------------------------------------
# 3. Transpiled Protocol Bundle, Slack-Aware Contention Resolver & Lean Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnscheduledFuzzyStep:
    """Intermediate extracted fuzzy protocol operation prior to lane timestamp assignment."""

    op_id: int
    name: str
    instrument: str
    pool_id: int
    pool_cap: int
    dur_s: FuzzyVal
    exec_jitter_s: FuzzyVal = field(default_factory=lambda: FuzzyVal.crisp(0))
    required_sensor: str | None = None
    source_text: str = ""


@dataclass(frozen=True)
class TranspiledLeanProtocol:
    """Complete WLP / Chemputer XDL -> Lean 4 ``FuzzyWorkcellProtocol`` transpilation artifact."""

    protocol_name: str
    lean_def_name: str
    source_format: Literal["wlp", "xdl"]
    source_path: str | None
    ops: tuple[FuzzySchedOp, ...]
    edges: tuple[FuzzyPrecedenceEdge, ...]
    required_sensors: tuple[str, ...]
    preserved_slack_s: int
    crisp_baseline_slack_s: int
    slack_gain_over_crisp_s: int
    lean_module_source: str
    verification: FuzzyScheduleVerificationResult
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ContentionComparisonReport:
    """Head-to-head outcome comparing crisp point compilation vs slack-preserving FuzzyDBM."""

    crisp_result: FuzzyScheduleVerificationResult
    fuzzy_result: FuzzyScheduleVerificationResult
    crisp_feasible: bool
    fuzzy_feasible: bool
    stretched_op_ids: tuple[int, ...]
    slack_utilized_s: int
    slack_preserved_s: int


@dataclass(frozen=True)
class LeanKernelCheckReport:
    """Result of invoking ``lake env lean`` on a generated ``.lean`` protocol module."""

    lake_available: bool
    ok: bool
    returncode: int
    lake_executable: str | None
    stdout: str
    stderr: str


def render_lean_protocol_module(
    protocol_name: str,
    ops: Sequence[FuzzySchedOp],
    edges: Sequence[FuzzyPrecedenceEdge],
    *,
    def_name: str | None = None,
    required_sensors: Sequence[str] = (),
    expected_verdict: VerdictKind = "necessarilyFeasible",
    expected_slack_s: int | None = None,
) -> str:
    """Emit a standalone Lean 4 module importing ``LabShiftLean`` and asserting ``#guard``s."""
    ident = def_name or _sanitize_lean_ident(protocol_name)
    safe_title = _escape_lean_str(protocol_name)

    op_lines = [f"      {op.to_lean_dsl()}" for op in ops]
    edge_lines = [f"      {edge.to_lean_dsl()}" for edge in edges]
    ops_block = ",\n".join(op_lines)
    edges_block = ",\n".join(edge_lines)

    sensors_lean = ", ".join(f'"{_escape_lean_str(s)}"' for s in required_sensors)
    caps_expr = (
        f"{{ availableSensors := [{sensors_lean}] }}"
        if required_sensors
        else "{}"
    )

    lines: list[str] = [
        "import LabShiftLean",
        "open LabShiftLean",
        "",
        f"/-! Auto-transpiled Lean 4 FuzzyDBM workcell protocol: {safe_title} -/",
        "",
        f"def {ident} : FuzzyWorkcellProtocol :=",
        f'  fuzzy_workcell_protocol "{safe_title}"',
        "    ops [",
        ops_block,
        "    ]",
        "    edges [",
        edges_block,
        "    ]",
        "",
    ]

    if required_sensors:
        lines.extend(
            [
                f"#guard (match verifyFuzzyWorkcellSchedule {{}} {ident}.ops {ident}.edges with",
                "        | .epistemicSensorRequired _ => true",
                "        | _ => false) == true",
                "",
            ]
        )

    if expected_verdict == "necessarilyFeasible":
        slack_val = (
            expected_slack_s
            if expected_slack_s is not None
            else preserved_fuzzy_slack_s(ops)
        )
        lines.extend(
            [
                f"#guard (match verifyFuzzyWorkcellSchedule {caps_expr} {ident}.ops {ident}.edges with",
                f"        | .necessarilyFeasible checkedOps slack => checkedOps.length == {len(ops)} && slack == {slack_val}",
                "        | _ => false) == true",
                "",
            ]
        )
    elif expected_verdict == "coreFeasibleNeedsNarrowing":
        lines.extend(
            [
                f"#guard (match verifyFuzzyWorkcellSchedule {caps_expr} {ident}.ops {ident}.edges with",
                "        | .coreFeasibleNeedsNarrowing _ narOps narEdges => (checkFuzzyScheduleAtAlpha 0 narOps narEdges).isNone",
                "        | _ => false) == true",
                "",
            ]
        )

    return "\n".join(lines)


def schedule_fuzzy_steps_dag(
    steps: Sequence[UnscheduledFuzzyStep],
    edges: Sequence[FuzzyPrecedenceEdge],
    *,
    background_ops: Sequence[FuzzySchedOp] = (),
    horizon_margin_s: int = 36_000,
    allow_fuzzy_stretching: bool = True,
) -> tuple[FuzzySchedOp, ...]:
    """Schedule a fuzzy DAG onto multi-lane instrument pools, stretching upstream holds on contention."""
    step_by_id = {s.op_id: s for s in steps}
    indeg: dict[int, int] = {s.op_id: 0 for s in steps}
    outgoing: dict[int, list[FuzzyPrecedenceEdge]] = {s.op_id: [] for s in steps}
    incoming: dict[int, list[FuzzyPrecedenceEdge]] = {s.op_id: [] for s in steps}
    for edge in edges:
        if edge.pred_op_id in step_by_id and edge.succ_op_id in step_by_id:
            outgoing[edge.pred_op_id].append(edge)
            incoming[edge.succ_op_id].append(edge)
            indeg[edge.succ_op_id] += 1

    # Deterministic topological order preserving author order as tie-breaker
    order_pos = {s.op_id: idx for idx, s in enumerate(steps)}
    ready = sorted((oid for oid, deg in indeg.items() if deg == 0), key=lambda x: order_pos[x])
    topo: list[int] = []
    while ready:
        curr = ready.pop(0)
        topo.append(curr)
        for edge in outgoing[curr]:
            indeg[edge.succ_op_id] -= 1
            if indeg[edge.succ_op_id] == 0:
                ready.append(edge.succ_op_id)
                ready.sort(key=lambda x: order_pos[x])
    if len(topo) != len(steps):
        raise ValueError("Cyclic precedence edges in UnscheduledFuzzyStep graph.")

    # Track occupied half-open intervals [start_s, end_at_alpha_0) per (pool_id, lane)
    lane_intervals: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for bg in background_ops:
        lane_intervals.setdefault((bg.pool_id, bg.machine_idx), []).append(
            (bg.start_s, bg.end_at_alpha(0))
        )

    def _earliest_free_slot(pool_id: int, pool_cap: int, earliest_s: int, span_s: int) -> tuple[int, int]:
        best_start: int | None = None
        best_lane = 0
        for lane in range(max(1, pool_cap)):
            ivs = sorted(lane_intervals.get((pool_id, lane), []))
            cand = earliest_s
            changed = True
            while changed:
                changed = False
                for iv_s, iv_e in ivs:
                    if cand < iv_e and cand + span_s > iv_s:
                        cand = iv_e
                        changed = True
            if best_start is None or cand < best_start:
                best_start = cand
                best_lane = lane
        assert best_start is not None
        return best_start, best_lane

    placed: dict[int, FuzzySchedOp] = {}
    temp_deadline = 10**9

    for oid in topo:
        st = step_by_id[oid]
        exec_dur = max(1, st.dur_s.defuzz_core)
        jit_hi = max(0, st.exec_jitter_s.alpha_cut(0).hi)

        earliest = 0
        for edge in incoming[oid]:
            pred_op = placed[edge.pred_op_id]
            req_after_jitter = pred_op.end_at_alpha(0)
            req_min_lag = pred_op.scheduled_end_s + max(0, edge.lag_s.supp_lo)
            if edge.max_quench_lag_s is not None:
                # Nominal small gap inside quench window when uncontended
                pref_gap = min(max(0, edge.lag_s.defuzz_core), edge.max_quench_lag_s)
                earliest = max(earliest, req_after_jitter, req_min_lag, pred_op.scheduled_end_s + pref_gap)
            else:
                earliest = max(earliest, req_after_jitter, req_min_lag, pred_op.scheduled_end_s + max(0, edge.lag_s.defuzz_core))

        chosen_start, chosen_lane = _earliest_free_slot(
            st.pool_id, st.pool_cap, earliest, exec_dur + jit_hi
        )

        # If a tight quench edge pred -> oid was delayed by downstream contention, try stretching pred
        if allow_fuzzy_stretching:
            for edge in incoming[oid]:
                if edge.max_quench_lag_s is None:
                    continue
                pred_op = placed[edge.pred_op_id]
                gap = chosen_start - pred_op.scheduled_end_s
                if gap <= edge.max_quench_lag_s:
                    continue
                needed_pred_end = chosen_start - min(5, edge.max_quench_lag_s)
                needed_dur = needed_pred_end - pred_op.start_s
                if pred_op.dur_s.supp_lo <= needed_dur <= pred_op.dur_s.supp_hi:
                    pred_jit = max(0, pred_op.exec_jitter_s.alpha_cut(0).hi)
                    old_iv = (pred_op.start_s, pred_op.end_at_alpha(0))
                    new_end0 = pred_op.start_s + needed_dur + pred_jit
                    pred_lane_list = lane_intervals.get((pred_op.pool_id, pred_op.machine_idx), [])
                    other_ivs = [iv for iv in pred_lane_list if iv != old_iv]
                    conflict = any(
                        pred_op.start_s < iv_e and new_end0 > iv_s for iv_s, iv_e in other_ivs
                    )
                    if not conflict and new_end0 <= chosen_start:
                        stretched = FuzzySchedOp(
                            op_id=pred_op.op_id,
                            name=pred_op.name,
                            pool_id=pred_op.pool_id,
                            machine_idx=pred_op.machine_idx,
                            pool_cap=pred_op.pool_cap,
                            start_s=pred_op.start_s,
                            scheduled_dur_s=needed_dur,
                            dur_s=pred_op.dur_s,
                            exec_jitter_s=pred_op.exec_jitter_s,
                            release_s=pred_op.release_s,
                            deadline_s=pred_op.deadline_s,
                            required_sensor=pred_op.required_sensor,
                            instrument=pred_op.instrument,
                        )
                        placed[pred_op.op_id] = stretched
                        lane_intervals[(pred_op.pool_id, pred_op.machine_idx)] = other_ivs + [
                            (stretched.start_s, stretched.end_at_alpha(0))
                        ]

        op_obj = FuzzySchedOp(
            op_id=st.op_id,
            name=st.name,
            pool_id=st.pool_id,
            machine_idx=chosen_lane,
            pool_cap=st.pool_cap,
            start_s=chosen_start,
            scheduled_dur_s=exec_dur,
            dur_s=st.dur_s,
            exec_jitter_s=st.exec_jitter_s,
            release_s=0,
            deadline_s=temp_deadline,
            required_sensor=st.required_sensor,
            instrument=st.instrument,
        )
        placed[oid] = op_obj
        lane_intervals.setdefault((st.pool_id, chosen_lane), []).append(
            (op_obj.start_s, op_obj.end_at_alpha(0))
        )

    max_end = max(
        [o.end_at_alpha(0) for o in placed.values()] + [b.end_at_alpha(0) for b in background_ops],
        default=1000,
    )
    max_supp_slack = sum(max(0, s.dur_s.supp_hi - s.dur_s.defuzz_core) for s in steps)
    horizon_dl = max_end + max(horizon_margin_s, max_supp_slack + 3600)

    ordered_ops: list[FuzzySchedOp] = [
        FuzzySchedOp(
            op_id=bg.op_id,
            name=bg.name,
            pool_id=bg.pool_id,
            machine_idx=bg.machine_idx,
            pool_cap=bg.pool_cap,
            start_s=bg.start_s,
            scheduled_dur_s=bg.scheduled_dur_s,
            dur_s=bg.dur_s,
            exec_jitter_s=bg.exec_jitter_s,
            release_s=bg.release_s,
            deadline_s=max(bg.deadline_s, horizon_dl),
            required_sensor=bg.required_sensor,
            instrument=bg.instrument,
        )
        for bg in background_ops
    ]
    for s in steps:
        p = placed[s.op_id]
        ordered_ops.append(
            FuzzySchedOp(
                op_id=p.op_id,
                name=p.name,
                pool_id=p.pool_id,
                machine_idx=p.machine_idx,
                pool_cap=p.pool_cap,
                start_s=p.start_s,
                scheduled_dur_s=p.scheduled_dur_s,
                dur_s=p.dur_s,
                exec_jitter_s=p.exec_jitter_s,
                release_s=p.release_s,
                deadline_s=horizon_dl,
                required_sensor=p.required_sensor,
                instrument=p.instrument,
            )
        )
    return tuple(ordered_ops)


def compare_fuzzy_vs_crisp_contention(
    steps: Sequence[UnscheduledFuzzyStep],
    edges: Sequence[FuzzyPrecedenceEdge],
    *,
    background_ops: Sequence[FuzzySchedOp],
    caps: FuzzyWorkcellCaps | None = None,
) -> ContentionComparisonReport:
    """Compare premature crisp defuzzification vs slack-preserving FuzzyDBM under contention."""
    crisp_steps = [
        UnscheduledFuzzyStep(
            op_id=s.op_id,
            name=s.name,
            instrument=s.instrument,
            pool_id=s.pool_id,
            pool_cap=s.pool_cap,
            dur_s=FuzzyVal.crisp(max(1, s.dur_s.defuzz_core), f"{s.dur_s.label}[crisp]"),
            exec_jitter_s=s.exec_jitter_s,
            required_sensor=s.required_sensor,
            source_text=s.source_text,
        )
        for s in steps
    ]
    crisp_ops = schedule_fuzzy_steps_dag(
        crisp_steps,
        edges,
        background_ops=background_ops,
        allow_fuzzy_stretching=False,
    )
    fuzzy_ops = schedule_fuzzy_steps_dag(
        steps,
        edges,
        background_ops=background_ops,
        allow_fuzzy_stretching=True,
    )

    crisp_res = verify_fuzzy_workcell_schedule(crisp_ops, edges, caps=caps)
    fuzzy_res = verify_fuzzy_workcell_schedule(fuzzy_ops, edges, caps=caps)

    bg_ids = {b.op_id for b in background_ops}
    stretched: list[int] = []
    utilized_s = 0
    for op in fuzzy_ops:
        if op.op_id in bg_ids:
            continue
        core_d = max(1, op.dur_s.defuzz_core)
        if op.scheduled_dur_s != core_d:
            stretched.append(op.op_id)
            utilized_s += abs(op.scheduled_dur_s - core_d)

    return ContentionComparisonReport(
        crisp_result=crisp_res,
        fuzzy_result=fuzzy_res,
        crisp_feasible=crisp_res.verdict == "necessarilyFeasible",
        fuzzy_feasible=fuzzy_res.verdict == "necessarilyFeasible",
        stretched_op_ids=tuple(stretched),
        slack_utilized_s=utilized_s,
        slack_preserved_s=fuzzy_res.preserved_slack_s,
    )


def find_lake_executable() -> str | None:
    """Locate Lean 4 ``lake`` binary on ``PATH`` or ``~/.elan/bin``."""
    on_path = shutil.which("lake")
    if on_path:
        return on_path
    elan_bin = Path.home() / ".elan" / "bin"
    for name in ("lake.exe", "lake"):
        cand = elan_bin / name
        if cand.is_file():
            return str(cand)
    return None


def verify_lean_module_with_lake(
    lean_source: str,
    *,
    lean_dir: str | Path | None = None,
    timeout_s: float = 60.0,
) -> LeanKernelCheckReport:
    """Compile and verify ``#guard`` assertions of a transpiled ``.lean`` module using ``lake``."""
    lake_exe = find_lake_executable()
    if lake_exe is None:
        return LeanKernelCheckReport(
            lake_available=False,
            ok=False,
            returncode=-1,
            lake_executable=None,
            stdout="",
            stderr="lake executable not found on PATH or ~/.elan/bin",
        )

    pkg_dir = Path(lean_dir) if lean_dir is not None else (_REPO_ROOT / "lean")
    env = dict(os.environ)
    elan_dir = str(Path(lake_exe).parent)
    env["PATH"] = elan_dir + os.pathsep + env.get("PATH", "")

    fd, tmp_path_str = tempfile.mkstemp(
        prefix="_TranspiledCheck_",
        suffix=".lean",
        dir=str(pkg_dir),
    )
    os.close(fd)
    tmp_path = Path(tmp_path_str)
    try:
        tmp_path.write_text(lean_source, encoding="utf-8")
        proc = subprocess.run(
            [lake_exe, "env", "lean", tmp_path.name],
            cwd=str(pkg_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return LeanKernelCheckReport(
            lake_available=True,
            ok=proc.returncode == 0,
            returncode=proc.returncode,
            lake_executable=lake_exe,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 4. Real WLP Natural-Language Protocol -> Lean 4 Transpiler
# ---------------------------------------------------------------------------

_WLP_POOL_SPECS: dict[str, tuple[int, int]] = {
    "liquid_handler": (0, 1),
    "incubator_shaker": (1, 2),
    "imaging_camera": (2, 1),
    "centrifuge": (3, 1),
    "vacuum_desiccator": (4, 1),
}


def parse_fuzzy_duration_from_wlp_line(
    line: str,
    following_notes: Sequence[str] = (),
) -> tuple[FuzzyVal, str | None]:
    """Extract a ``FuzzyVal`` duration trapezoid and optional modal sensor ID from a WLP step."""
    low = line.lower()
    notes_joined = " ".join(following_notes)
    combined = f"{line} {notes_joined}".strip()
    low_combined = combined.lower()

    # 1. Open-world phenomenological sensor guard ("incubate until protein bands appear (2-3 minutes)")
    if "until " in low and ("band" in low or "appear" in low or "intensity" in low):
        m_rng = _RANGE_DURATION_RE.search(combined)
        core_lo = 120
        core_hi = 180
        if m_rng is not None:
            factor = _unit_to_seconds(m_rng.group("unit"))
            core_lo = max(1, int(round(float(m_rng.group("lo")) * factor)))
            core_hi = max(core_lo, int(round(float(m_rng.group("hi")) * factor)))
        supp_lo = 30 if "30 seconds" in low_combined else max(10, core_lo // 4)
        return (
            FuzzyVal(supp_lo, core_lo, core_hi, core_hi, "bands_2_to_3_min"),
            "gel_tray_camera_rgb",
        )

    # 2. Tight metrological exactness ("for exactly 1 minute")
    m_exact = _EXACT_DURATION_RE.search(line)
    if m_exact is not None:
        sec = max(1, int(round(float(m_exact.group("val")) * _unit_to_seconds(m_exact.group("unit")))))
        tol = max(1, min(5, round(sec * 0.035)))
        return (
            FuzzyVal(sec - tol, sec, sec, sec + tol, f"exactly_{sec}s"),
            None,
        )

    # 3. Asymmetric note ("for 30 minutes" + "as short as 5 minutes or as long as overnight")
    m_asym = _AS_SHORT_AS_OVERNIGHT_RE.search(notes_joined)
    if m_asym is not None:
        short_s = max(
            1,
            int(
                round(
                    float(m_asym.group("short_val"))
                    * _unit_to_seconds(m_asym.group("short_unit"))
                )
            ),
        )
        m_nom = _DURATION_TOKEN_RE.search(line)
        nom_s = (
            max(short_s, int(round(float(m_nom.group("val")) * _unit_to_seconds(m_nom.group("unit")))))
            if m_nom is not None
            else max(short_s, 1800)
        )
        return (
            FuzzyVal(short_s, nom_s, nom_s, 57600, "30min[5m..overnight]"),
            None,
        )

    # 4. Fixing solution overnight note ("fix for another 15 minutes" + "kept in fixing solution overnight")
    if "overnight" in notes_joined.lower() and "without affecting" in notes_joined.lower():
        m_nom2 = _DURATION_TOKEN_RE.search(line)
        nom_s2 = (
            max(60, int(round(float(m_nom2.group("val")) * _unit_to_seconds(m_nom2.group("unit")))))
            if m_nom2 is not None
            else 900
        )
        return (
            FuzzyVal(nom_s2, nom_s2, nom_s2, 57600, f"{nom_s2}s[..overnight]"),
            None,
        )

    # 5. Contextual fuzzy meet ("Dry the pellets briefly (10-15 min)")
    if "briefly" in low:
        prior = FuzzyLexicon.BRIEFLY_DRY if "dry" in low else FuzzyLexicon.BRIEFLY_WASH
        m_hint = _RANGE_DURATION_RE.search(line)
        if m_hint is not None:
            factor = _unit_to_seconds(m_hint.group("unit"))
            h_lo = max(1, int(round(float(m_hint.group("lo")) * factor)))
            h_hi = max(h_lo, int(round(float(m_hint.group("hi")) * factor)))
            hint_val = FuzzyVal(h_lo, h_lo, h_hi, h_hi, f"({h_lo}..{h_hi}s)")
            refined = FuzzyVal.meet(prior, hint_val)
            if refined is not None:
                return refined, None
        return prior, None

    # 6. Direct "overnight" duration ("Dialyze the samples overnight at 4°C")
    if "overnight" in low:
        return FuzzyLexicon.OVERNIGHT, None

    # 7. Explicit range ("for 45-60 min", "for 2-3 hours")
    m_range = _RANGE_DURATION_RE.search(line)
    if m_range is not None:
        factor = _unit_to_seconds(m_range.group("unit"))
        r_lo = max(1, int(round(float(m_range.group("lo")) * factor)))
        r_hi = max(r_lo, int(round(float(m_range.group("hi")) * factor)))
        # Add 10% outer plausible tail around explicit interval
        pad = max(30, (r_hi - r_lo) // 4)
        return (
            FuzzyVal(max(1, r_lo - pad), r_lo, r_hi, r_hi + pad, f"range_{r_lo}_{r_hi}s"),
            None,
        )

    # 8. Open-ended "desired length of time" / "until ready"
    if "desired length of time" in low or "until ready" in low:
        return FuzzyVal(1800, 3600, 7200, 14400, "~desired_hold(0.5-4h)"), None

    # 9. Crisp explicit time mention ("for 30 min", "60 sec", "72 hours")
    m_tok = _DURATION_TOKEN_RE.search(line)
    if m_tok is not None:
        sec_val = max(
            1,
            int(round(float(m_tok.group("val")) * _unit_to_seconds(m_tok.group("unit")))),
        )
        return FuzzyVal.crisp(sec_val), None

    # 10. Action-verb default transfer/handling duration
    if any(w in low for w in ("mix well", "resuspend")):
        return FuzzyVal(20, 30, 45, 60, "~mix_resuspend"), None
    return FuzzyVal.crisp(20), None


def _classify_wlp_instrument(line: str, has_sensor: bool) -> str:
    if has_sensor:
        return "imaging_camera"
    low = line.lower()
    if any(w in low for w in ("centrifug", "sorvall", "rotor", "cscl")):
        return "centrifuge"
    if "desiccator" in low or ("dry" in low and "pellet" in low):
        return "vacuum_desiccator"
    if any(
        w in low
        for w in (
            "incubat",
            "heat",
            "dialyz",
            "wash gel",
            "fix gel",
            "cold room",
            "hold at room temperature",
            "store at",
            "treat ",
        )
    ):
        return "incubator_shaker"
    return "liquid_handler"


def build_wlp106_silver_stain_protocol() -> TranspiledLeanProtocol:
    """Build the canonical 7-step WLP-106 Pierce Silver Stain protocol (exact ``57,534 s`` slack)."""
    steps: list[UnscheduledFuzzyStep] = [
        UnscheduledFuzzyStep(
            0,
            "xfer_sensitizer",
            "liquid_handler",
            0,
            1,
            FuzzyVal.crisp(15),
        ),
        UnscheduledFuzzyStep(
            1,
            "incubate_sensitizer_1min",
            "incubator_shaker",
            1,
            2,
            FuzzyVal(58, 60, 60, 62, "exactly_1min"),
        ),
        UnscheduledFuzzyStep(
            2,
            "incubate_stain_30min_to_overnight",
            "incubator_shaker",
            1,
            2,
            FuzzyVal(300, 1800, 1800, 57600, "30min[5m..overnight]"),
        ),
        UnscheduledFuzzyStep(
            3,
            "xfer_quench_developer",
            "liquid_handler",
            0,
            1,
            FuzzyVal.crisp(15),
        ),
        UnscheduledFuzzyStep(
            4,
            "observe_protein_bands",
            "imaging_camera",
            2,
            1,
            FuzzyVal(30, 120, 180, 180, "bands_2_to_3_min"),
            required_sensor="gel_tray_camera_rgb",
        ),
        UnscheduledFuzzyStep(
            5,
            "xfer_quench_stop_acoh",
            "liquid_handler",
            0,
            1,
            FuzzyVal.crisp(15),
        ),
        UnscheduledFuzzyStep(
            6,
            "briefly_wash_gel",
            "incubator_shaker",
            1,
            2,
            FuzzyLexicon.BRIEFLY_WASH,
        ),
    ]
    edges: list[FuzzyPrecedenceEdge] = [
        FuzzyPrecedenceEdge(0, 1, FuzzyVal.crisp(0)),
        FuzzyPrecedenceEdge(1, 2, FuzzyVal.crisp(0)),
        FuzzyPrecedenceEdge(2, 3, FuzzyLexicon.IMMEDIATELY_LAG, max_quench_lag_s=20, hazard="QUENCH"),
        FuzzyPrecedenceEdge(3, 4, FuzzyVal.crisp(0)),
        FuzzyPrecedenceEdge(4, 5, FuzzyLexicon.IMMEDIATELY_LAG, max_quench_lag_s=15, hazard="QUENCH"),
        FuzzyPrecedenceEdge(5, 6, FuzzyVal.crisp(0)),
    ]
    ops = schedule_fuzzy_steps_dag(steps, edges)
    req_sensors = ("gel_tray_camera_rgb",)
    ver = verify_fuzzy_workcell_schedule(
        ops,
        edges,
        caps=FuzzyWorkcellCaps(available_sensors=req_sensors),
    )
    lean_src = render_lean_protocol_module(
        "WLP_106_Pierce_Silver_Stain",
        ops,
        edges,
        def_name="wlp106PierceSilverStain",
        required_sensors=req_sensors,
        expected_verdict="necessarilyFeasible",
        expected_slack_s=ver.preserved_slack_s,
    )
    return TranspiledLeanProtocol(
        protocol_name="WLP_106_Pierce_Silver_Stain",
        lean_def_name="wlp106PierceSilverStain",
        source_format="wlp",
        source_path="data/open_benchmarks/raw/wlp/protocol_106.txt",
        ops=ops,
        edges=tuple(edges),
        required_sensors=req_sensors,
        preserved_slack_s=ver.preserved_slack_s,
        crisp_baseline_slack_s=0,
        slack_gain_over_crisp_s=ver.preserved_slack_s,
        lean_module_source=lean_src,
        verification=ver,
        metadata={"canonical_slice": True, "steps_count": len(ops)},
    )


def transpile_wlp_to_lean(
    wlp_source: str | Path,
    *,
    protocol_name: str | None = None,
    canonical_silver_stain_slice: bool = False,
) -> TranspiledLeanProtocol:
    """Transpile a WLP natural-language protocol file or text string into a Lean 4 DSL module."""
    source_path_str: str | None = None
    if isinstance(wlp_source, Path) or (
        isinstance(wlp_source, str) and "\n" not in wlp_source and wlp_source.endswith(".txt")
    ):
        resolved = resolve_corpus_path(wlp_source)
        raw_text = resolved.read_text(encoding="utf-8")
        source_path_str = str(wlp_source)
        default_name = protocol_name or f"WLP_{resolved.stem}"
    else:
        raw_text = str(wlp_source)
        default_name = protocol_name or "WLP_Protocol"

    if canonical_silver_stain_slice and "silver stain" in raw_text.lower():
        return build_wlp106_silver_stain_protocol()

    raw_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError("Empty WLP protocol text.")

    title_line = raw_lines[0]
    body_lines = raw_lines[1:] if len(raw_lines) > 1 else raw_lines
    resolved_title = protocol_name or f"{default_name}_{_sanitize_lean_ident(title_line)[:32]}"

    # Group action lines with immediately following "Note:" / explanatory modifier lines
    grouped_actions: list[tuple[str, list[str]]] = []
    for ln in body_lines:
        low = ln.lower()
        is_note = (
            low.startswith("note:")
            or low.startswith("between ")
            or low.startswith("after 3 minutes")
            or low.startswith("if the cells are to be infected")
        )
        if is_note and grouped_actions:
            grouped_actions[-1][1].append(ln)
        else:
            grouped_actions.append((ln, []))

    unscheduled: list[UnscheduledFuzzyStep] = []
    edges: list[FuzzyPrecedenceEdge] = []
    sensors_found: list[str] = []
    contextual_meets = 0

    for idx, (act_line, notes) in enumerate(grouped_actions):
        low_act = act_line.lower()
        # Split compound "Immediately add Developer ... and incubate until ..." into transfer + sensor wait
        if "immediately add developer" in low_act and "until " in low_act:
            xfer_id = len(unscheduled)
            p_id, p_cap = _WLP_POOL_SPECS["liquid_handler"]
            unscheduled.append(
                UnscheduledFuzzyStep(
                    op_id=xfer_id,
                    name=f"step_{xfer_id:02d}_add_developer",
                    instrument="liquid_handler",
                    pool_id=p_id,
                    pool_cap=p_cap,
                    dur_s=FuzzyVal.crisp(15),
                    source_text=act_line,
                )
            )
            if xfer_id > 0:
                edges.append(
                    FuzzyPrecedenceEdge(
                        pred_op_id=xfer_id - 1,
                        succ_op_id=xfer_id,
                        lag_s=FuzzyLexicon.IMMEDIATELY_LAG,
                        max_quench_lag_s=20,
                        hazard="QUENCH",
                    )
                )
            obs_dur, obs_sensor = parse_fuzzy_duration_from_wlp_line(act_line, notes)
            obs_id = len(unscheduled)
            cam_pid, cam_cap = _WLP_POOL_SPECS["imaging_camera"]
            if obs_sensor and obs_sensor not in sensors_found:
                sensors_found.append(obs_sensor)
            unscheduled.append(
                UnscheduledFuzzyStep(
                    op_id=obs_id,
                    name=f"step_{obs_id:02d}_observe_bands",
                    instrument="imaging_camera",
                    pool_id=cam_pid,
                    pool_cap=cam_cap,
                    dur_s=obs_dur,
                    required_sensor=obs_sensor,
                    source_text=act_line,
                )
            )
            edges.append(FuzzyPrecedenceEdge(pred_op_id=xfer_id, succ_op_id=obs_id))
            continue

        # Split compound "Wash gel briefly, then replace Stop Solution and incubate for 10 minutes."
        if "wash gel briefly" in low_act and "then " in low_act:
            w_id = len(unscheduled)
            sh_pid, sh_cap = _WLP_POOL_SPECS["incubator_shaker"]
            unscheduled.append(
                UnscheduledFuzzyStep(
                    op_id=w_id,
                    name=f"step_{w_id:02d}_briefly_wash_gel",
                    instrument="incubator_shaker",
                    pool_id=sh_pid,
                    pool_cap=sh_cap,
                    dur_s=FuzzyLexicon.BRIEFLY_WASH,
                    source_text=act_line,
                )
            )
            if w_id > 0:
                edges.append(FuzzyPrecedenceEdge(pred_op_id=w_id - 1, succ_op_id=w_id))
            hold_id = len(unscheduled)
            unscheduled.append(
                UnscheduledFuzzyStep(
                    op_id=hold_id,
                    name=f"step_{hold_id:02d}_stop_incubate_10min",
                    instrument="incubator_shaker",
                    pool_id=sh_pid,
                    pool_cap=sh_cap,
                    dur_s=FuzzyVal.crisp(600),
                    source_text=act_line,
                )
            )
            edges.append(FuzzyPrecedenceEdge(pred_op_id=w_id, succ_op_id=hold_id))
            continue

        dur_val, req_sensor = parse_fuzzy_duration_from_wlp_line(act_line, notes)
        if "_meet_" in dur_val.label:
            contextual_meets += 1
        if req_sensor and req_sensor not in sensors_found:
            sensors_found.append(req_sensor)
        inst = _classify_wlp_instrument(act_line, req_sensor is not None)
        pool_id, pool_cap = _WLP_POOL_SPECS[inst]
        cur_id = len(unscheduled)
        short_verb = _sanitize_lean_ident(" ".join(act_line.split()[:4]), fallback=f"op_{idx}")
        unscheduled.append(
            UnscheduledFuzzyStep(
                op_id=cur_id,
                name=f"step_{cur_id:02d}_{short_verb.lower()}",
                instrument=inst,
                pool_id=pool_id,
                pool_cap=pool_cap,
                dur_s=dur_val,
                required_sensor=req_sensor,
                source_text=act_line,
            )
        )
        if cur_id > 0:
            if "desired band intensity is reached" in low_act or "stop solution (5%" in low_act:
                edges.append(
                    FuzzyPrecedenceEdge(
                        pred_op_id=cur_id - 1,
                        succ_op_id=cur_id,
                        lag_s=FuzzyLexicon.IMMEDIATELY_LAG,
                        max_quench_lag_s=15,
                        hazard="QUENCH",
                    )
                )
            elif low_act.startswith("immediately "):
                edges.append(
                    FuzzyPrecedenceEdge(
                        pred_op_id=cur_id - 1,
                        succ_op_id=cur_id,
                        lag_s=FuzzyLexicon.IMMEDIATELY_LAG,
                        max_quench_lag_s=20,
                        hazard="QUENCH",
                    )
                )
            elif low_act.startswith("quickly "):
                edges.append(
                    FuzzyPrecedenceEdge(
                        pred_op_id=cur_id - 1,
                        succ_op_id=cur_id,
                        lag_s=FuzzyLexicon.QUICKLY_LAG,
                        hazard="URGENT",
                    )
                )
            else:
                edges.append(
                    FuzzyPrecedenceEdge(
                        pred_op_id=cur_id - 1,
                        succ_op_id=cur_id,
                        lag_s=FuzzyVal.crisp(0),
                    )
                )

    scheduled_ops = schedule_fuzzy_steps_dag(unscheduled, edges)
    req_sensors_tup = tuple(sensors_found)
    ver = verify_fuzzy_workcell_schedule(
        scheduled_ops,
        edges,
        caps=FuzzyWorkcellCaps(available_sensors=req_sensors_tup),
    )
    def_ident = _sanitize_lean_ident(default_name)
    lean_src = render_lean_protocol_module(
        resolved_title,
        scheduled_ops,
        edges,
        def_name=def_ident,
        required_sensors=req_sensors_tup,
        expected_verdict=ver.verdict,
        expected_slack_s=ver.preserved_slack_s,
    )

    # Track Silver Stain Working Solution assay-stage slack specifically when transpiling WLP-106
    stain_assay_slack_s = sum(
        o.slack_s
        for o in scheduled_ops
        if any(
            tag in o.dur_s.label
            for tag in ("exactly_", "30min[5m..overnight]", "bands_2_to_3_min", "~briefly_wash")
        )
    )

    return TranspiledLeanProtocol(
        protocol_name=resolved_title,
        lean_def_name=def_ident,
        source_format="wlp",
        source_path=source_path_str,
        ops=scheduled_ops,
        edges=tuple(edges),
        required_sensors=req_sensors_tup,
        preserved_slack_s=ver.preserved_slack_s,
        crisp_baseline_slack_s=0,
        slack_gain_over_crisp_s=ver.preserved_slack_s,
        lean_module_source=lean_src,
        verification=ver,
        metadata={
            "title": title_line,
            "contextual_meets_count": contextual_meets,
            "stain_assay_slack_s": stain_assay_slack_s,
        },
    )


# ---------------------------------------------------------------------------
# 5. Real Chemputer XDL (with <Blueprint> & Queue Concurrency) -> Lean 4 Transpiler
# ---------------------------------------------------------------------------


def _parse_xdl_time_fuzzy(tag: str, attrib: Mapping[str, str]) -> FuzzyVal:
    """Convert a Chemputer XDL step tag & attributes into a trapezoidal ``FuzzyVal`` duration."""
    low_tag = tag.lower()
    raw_time = ""
    for key in ("time", "duration", "stir_time", "wait_time"):
        val = attrib.get(key, "").strip()
        if val and val != "0":
            raw_time = val
            break

    sec = 0
    if raw_time:
        m = _DURATION_TOKEN_RE.search(raw_time)
        if m is not None:
            sec = max(1, int(round(float(m.group("val")) * _unit_to_seconds(m.group("unit")))))

    if low_tag == "stir":
        if sec == 86400:
            return FuzzyLexicon.XDL_STIR_24H
        if sec == 43200:
            return FuzzyLexicon.XDL_STIR_12H
        if sec > 0:
            lo_pad = max(10, round(sec * 0.05))
            hi_pad = max(20, round(sec * 0.12))
            return FuzzyVal(max(1, sec - lo_pad), sec, sec, sec + hi_pad, f"xdl_stir_{sec}s")
        return FuzzyVal(50, 60, 60, 80, "xdl_stir_default")

    if low_tag == "evaporate":
        if sec == 900 or sec == 0:
            return FuzzyLexicon.XDL_EVAP_15M
        return FuzzyVal(
            max(60, round(sec * 0.85)),
            sec,
            sec,
            round(sec * 1.30),
            f"xdl_evap_{sec}s",
        )

    if low_tag == "separate":
        # Phase-separation settling time envelope
        return FuzzyVal(150, 180, 180, 270, "xdl_phase_separate")

    if low_tag == "cleanvessel":
        base_s = max(120, sec) if sec > 0 else 180
        return FuzzyVal(
            max(60, round(base_s * 0.80)),
            base_s,
            base_s,
            round(base_s * 1.40),
            "xdl_clean_vessel",
        )

    if low_tag == "dissolve":
        base_d = max(120, sec) if sec > 0 else 180
        return FuzzyVal.with_tol(base_d, max(15, round(base_d * 0.10)), "tol")

    if low_tag in ("add", "transfer"):
        if sec > 0:
            return FuzzyVal.with_tol(sec, max(5, round(sec * 0.05)), "tol")
        raw_vol = attrib.get("volume", attrib.get("amount", "")).strip()
        m_vol = re.search(r"(\d+(?:\.\d+)?)\s*(ml|ul|l)\b", raw_vol, re.IGNORECASE)
        vol_ml = 10.0
        if m_vol is not None:
            v = float(m_vol.group(1))
            u = m_vol.group(2).lower()
            vol_ml = v * (1000.0 if u == "l" else 0.001 if u == "ul" else 1.0)
        pump_s = max(20, int(round(15.0 + 2.0 * vol_ml)))
        return FuzzyVal.with_tol(pump_s, max(3, round(pump_s * 0.10)), "tol")

    base_other = max(30, sec) if sec > 0 else 30
    return FuzzyVal.crisp(base_other)


def transpile_xdl_to_lean(
    xdl_source: str | Path,
    *,
    protocol_name: str | None = None,
) -> TranspiledLeanProtocol:
    """Transpile a Chemputer XDL synthesis file (expanding ``<Blueprint>`` & ``queue``s) to Lean 4."""
    source_path_str: str | None = None
    if isinstance(xdl_source, Path) or (
        isinstance(xdl_source, str) and "<" not in xdl_source and xdl_source.lower().endswith(".xdl")
    ):
        resolved = resolve_corpus_path(xdl_source)
        raw_xml = resolved.read_text(encoding="utf-8")
        source_path_str = str(xdl_source)
        default_name = protocol_name or resolved.stem
    else:
        raw_xml = str(xdl_source)
        default_name = protocol_name or "XDL_Synthesis"

    # Repair real upstream Chemputer `<Reagnet>` tag typos before XML parsing
    repaired_xml = _REAGENT_TYPO_OPEN_RE.sub("<Reagent", raw_xml)
    repaired_xml = _REAGENT_TYPO_CLOSE_RE.sub("</Reagent>", repaired_xml)
    root = ET.fromstring(repaired_xml)

    blueprints: dict[str, ET.Element] = {}
    synthesis_el: ET.Element = root
    if root.tag.lower() == "xdl":
        for child in list(root):
            if child.tag.lower() == "blueprint":
                bp_id = (child.attrib.get("id") or "").strip()
                if bp_id:
                    blueprints[bp_id] = child
            elif child.tag.lower() == "synthesis":
                synthesis_el = child

    vessel_to_pool: dict[str, int] = {}

    def _pool_for_vessel(vessel_name: str) -> int:
        key = vessel_name.strip() or "workcell_bus"
        if key not in vessel_to_pool:
            vessel_to_pool[key] = len(vessel_to_pool)
        return vessel_to_pool[key]

    for hw_comp in synthesis_el.findall(".//Hardware/Component"):
        cid = (hw_comp.attrib.get("id") or "").strip()
        if cid:
            _pool_for_vessel(cid)

    proc_el = synthesis_el.find("Procedure")
    if proc_el is None:
        proc_el = synthesis_el

    unscheduled: list[UnscheduledFuzzyStep] = []
    op_vessels: dict[int, tuple[str, ...]] = {}
    op_queues: dict[int, str | None] = {}
    invoked_blueprints: list[str] = []

    def _expand_elements(
        elements: Sequence[ET.Element],
        bindings: Mapping[str, str],
        inherited_queue: str | None,
        prefix: str,
    ) -> None:
        for el in elements:
            tag = el.tag.strip()
            low_tag = tag.lower()
            if low_tag in ("procedure", "prep", "reaction", "workup"):
                _expand_elements(list(el), bindings, inherited_queue, prefix)
                continue

            sub_attrib = {k: bindings.get(v.strip(), v.strip()) for k, v in el.attrib.items()}
            q_tag = sub_attrib.get("queue") or inherited_queue

            if tag in blueprints:
                if tag not in invoked_blueprints:
                    invoked_blueprints.append(tag)
                bp_el = blueprints[tag]
                bp_proc = bp_el.find("Procedure")
                bp_children = list(bp_proc) if bp_proc is not None else list(bp_el)
                child_bindings = dict(bindings)
                for k, v in sub_attrib.items():
                    if k not in ("queue", "equiv_reference", "equiv_amount"):
                        child_bindings[k] = v
                _expand_elements(bp_children, child_bindings, q_tag, f"{prefix}{tag.lower()}_")
                continue

            if low_tag == "repeat":
                reps = max(1, int(sub_attrib.get("repeats", sub_attrib.get("count", "1"))))
                for r_i in range(1, reps + 1):
                    _expand_elements(list(el), bindings, q_tag, f"{prefix}r{r_i}_")
                continue

            # Determine touched vessels for Bernstein resource dependencies and pool assignment
            touched: list[str] = []
            for v_key in ("vessel", "from_vessel", "to_vessel", "separation_vessel", "waste_phase_to_vessel"):
                v_val = sub_attrib.get(v_key, "").strip()
                if v_val and v_val not in touched:
                    touched.append(v_val)
            through_val = sub_attrib.get("through", "").strip()
            if through_val and through_val not in touched:
                touched.append(through_val)

            primary_vessel = (
                sub_attrib.get("to_vessel")
                or sub_attrib.get("vessel")
                or sub_attrib.get("separation_vessel")
                or sub_attrib.get("from_vessel")
                or "fluidics_manifold"
            ).strip()
            pool_id = _pool_for_vessel(primary_vessel)
            for tv in touched:
                _pool_for_vessel(tv)

            dur_fuzzy = _parse_xdl_time_fuzzy(tag, sub_attrib)
            oid = len(unscheduled)
            step_name = _sanitize_lean_ident(
                f"{prefix}{oid:03d}_{low_tag}_{primary_vessel}",
                fallback=f"xdl_op_{oid}",
            )
            unscheduled.append(
                UnscheduledFuzzyStep(
                    op_id=oid,
                    name=step_name,
                    instrument=primary_vessel,
                    pool_id=pool_id,
                    pool_cap=1,
                    dur_s=dur_fuzzy,
                    source_text=f"<{tag} {sub_attrib}/>",
                )
            )
            op_vessels[oid] = tuple(touched) if touched else (primary_vessel,)
            op_queues[oid] = q_tag

    _expand_elements(list(proc_el), {}, None, "")
    if not unscheduled:
        raise ValueError(f"No executable steps found in XDL source {default_name!r}.")

    # Build fork-join precedence edges:
    # - Unqueued barrier steps serialize before/after concurrent queue blocks;
    # - Inside queue='A'/'B'/'C' blocks, same-queue steps chain in order AND cross-queue steps sharing
    #   a physical vessel serialize by Bernstein WAW hazard while disjoint vessels execute in parallel!
    edges_set: set[tuple[int, int]] = set()
    edges: list[FuzzyPrecedenceEdge] = []

    def _add_edge(u: int, v: int, lag: FuzzyVal | None = None) -> None:
        if u == v or (u, v) in edges_set:
            return
        edges_set.add((u, v))
        edges.append(
            FuzzyPrecedenceEdge(
                pred_op_id=u,
                succ_op_id=v,
                lag_s=lag if lag is not None else FuzzyVal.crisp(0),
            )
        )

    last_on_vessel: dict[str, int] = {}
    last_barrier_op: int | None = None
    active_queue_tails: dict[str, int] = {}

    for step in unscheduled:
        oid = step.op_id
        q_name = op_queues[oid]
        vessels = op_vessels[oid]

        if q_name is None:
            # Barrier synchronization: awaits all active parallel queues + prior barrier
            if active_queue_tails:
                for q_tail in active_queue_tails.values():
                    _add_edge(q_tail, oid)
                active_queue_tails.clear()
            elif last_barrier_op is not None:
                _add_edge(last_barrier_op, oid)
            for v_name in vessels:
                prev_v = last_on_vessel.get(v_name)
                if prev_v is not None:
                    _add_edge(prev_v, oid)
                last_on_vessel[v_name] = oid
            last_barrier_op = oid
        else:
            # Parallel queue branch: depends on last barrier, prior op in SAME queue, and shared vessels
            if q_name in active_queue_tails:
                _add_edge(active_queue_tails[q_name], oid)
            elif last_barrier_op is not None:
                _add_edge(last_barrier_op, oid)
            for v_name in vessels:
                prev_v = last_on_vessel.get(v_name)
                if prev_v is not None:
                    _add_edge(prev_v, oid)
                last_on_vessel[v_name] = oid
            active_queue_tails[q_name] = oid

    scheduled_ops = schedule_fuzzy_steps_dag(unscheduled, edges)
    ver = verify_fuzzy_workcell_schedule(scheduled_ops, edges)
    def_ident = _sanitize_lean_ident(f"xdl_{default_name}")
    lean_src = render_lean_protocol_module(
        default_name,
        scheduled_ops,
        edges,
        def_name=def_ident,
        required_sensors=(),
        expected_verdict=ver.verdict,
        expected_slack_s=ver.preserved_slack_s,
    )

    return TranspiledLeanProtocol(
        protocol_name=default_name,
        lean_def_name=def_ident,
        source_format="xdl",
        source_path=source_path_str,
        ops=scheduled_ops,
        edges=tuple(edges),
        required_sensors=(),
        preserved_slack_s=ver.preserved_slack_s,
        crisp_baseline_slack_s=0,
        slack_gain_over_crisp_s=ver.preserved_slack_s,
        lean_module_source=lean_src,
        verification=ver,
        metadata={
            "invoked_blueprints": invoked_blueprints,
            "vessel_pools": dict(vessel_to_pool),
            "parallel_queues": sorted({q for q in op_queues.values() if q is not None}),
        },
    )


__all__ = [
    "ContentionComparisonReport",
    "FuzzyLexicon",
    "FuzzyPrecedenceEdge",
    "FuzzySchedOp",
    "FuzzyScheduleVerificationResult",
    "FuzzyVal",
    "FuzzyWorkcellCaps",
    "Interval",
    "LeanKernelCheckReport",
    "RegimeViolationMirror",
    "TranspiledLeanProtocol",
    "UnscheduledFuzzyStep",
    "VerdictKind",
    "build_wlp106_silver_stain_protocol",
    "check_fuzzy_schedule_at_alpha",
    "compare_fuzzy_vs_crisp_contention",
    "find_lake_executable",
    "find_missing_workcell_sensor",
    "parse_fuzzy_duration_from_wlp_line",
    "preserved_fuzzy_slack_s",
    "render_lean_protocol_module",
    "resolve_corpus_path",
    "schedule_fuzzy_steps_dag",
    "transpile_wlp_to_lean",
    "transpile_xdl_to_lean",
    "verify_fuzzy_workcell_schedule",
    "verify_lean_module_with_lake",
]
