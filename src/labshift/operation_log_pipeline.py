"""Modular Workcell, Chemputer XDL & Event-Stream Operation-Log Pipeline.

Supports 4 public laboratory automation & workcell operation-log formats:
  - Format A: Cronin Group Chemputer XDL + Hardware Topology Graph JSON
              (`10.5281/zenodo.15080399`, `CC-BY-4.0`)
  - Format B: Self-Driving Lab Gantry & Pump Serial Operation Logs
              (`10.5281/zenodo.16901298`, `CC-BY-4.0`, `LOG_Campaign*.txt`)
  - Format C: Argonne WEI (`AD-SDL/wei`, `MIT`) & A-Lab OS (`CederGroupHub/alabos`, `MIT`)
              YAML/JSON Workcell Workflow Execution Logs
  - Format D: Brookhaven Bluesky `RunEngine` (`BSD-3-Clause`) Event-Model JSONL Streams

Extracts empirical machine occupancy intervals, duration quantiles (`mean`, `p50`, `p95`),
inter-step queue wait times, `max_wait_s` deadline violations, and robot active duty cycle,
and compiles real operation logs into `labshift` `Instance` and `Schedule` objects.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from labshift.bench import BenchRow, format_benchmark_table, solve_instance
from labshift.checker import check_schedule
from labshift.metrics import compute_metrics
from labshift.models import Instance, Job, Operation, Schedule, ScheduledOp

DEFAULT_PUMP_FLOW_RATE_ML_MIN: float = 25.0
DEFAULT_VALVE_OVERHEAD_S: float = 4.0

_TIME_RE = re.compile(
    r"(?P<val>[+-]?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>ms|milliseconds?|s|sec|secs|seconds?|m|min|mins|minutes?|"
    r"h|hr|hrs|hours?|d|days?)?\b",
    re.IGNORECASE,
)
_VOLUME_RE = re.compile(
    r"(?P<val>[+-]?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>nl|ul|\u03bcl|\u00b5l|ml|l)?(?:\s*/\s*(?P<per_eq>eq))?",
    re.IGNORECASE,
)
_AMOUNT_MMOL_RE = re.compile(
    r"(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?P<unit>mmol|mol|umol|\u03bcmol|\u00b5mol)"
    r"(?:\s*/\s*(?P<per_eq>eq))?",
    re.IGNORECASE,
)
_CONC_MOL_L_RE = re.compile(
    r"(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?P<unit>mol/l|mmol/l|m|mm)\b",
    re.IGNORECASE,
)
_TEMP_RE = re.compile(
    r"(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?:\u00b0\s*)?(?P<unit>c|k|f)\b",
    re.IGNORECASE,
)
_SDL_LINE_RE = re.compile(
    r"^(?P<ts>\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}:\d{2}|\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}"
    r"(?:\.\d+)?)\s*-\s*(?P<level>[A-Z]+)\s*-\s*(?P<msg>.*)$"
)
_SDL_RUN_START_RE = re.compile(r"^RUN\s+(?P<r>\d+)\s*x\s*(?P<c>\d+)\s*$", re.IGNORECASE)
_SDL_RUN_DONE_RE = re.compile(
    r"^RUN\s+(?P<r>\d+)\s*x\s*(?P<c>\d+)\s*:\s*COMPLETED\b", re.IGNORECASE
)
_SDL_CMD_RE = re.compile(r"^Command\s+sent:\s*(?P<cmd>\S+)", re.IGNORECASE)
_SDL_PUMP_START_RE = re.compile(
    r"^Starting\s+(?P<kind>withdrawal|infusion|mixing)\s+of\s+"
    r"(?P<vol>\d+(?:\.\d+)?)\s*mL\s+at\s+(?P<rate>\d+(?:\.\d+)?)\s*mL/min",
    re.IGNORECASE,
)
_SDL_PUMP_FINISH_RE = re.compile(
    r"^(?P<kind>Withdrawal|Infusion|Mixing)\s+finished\b",
    re.IGNORECASE,
)
_SDL_CELL_SAVED_RE = re.compile(
    r"^(?P<assay>Deposition|Impedance|LPR)\s+CSV\s+saved\s+for\s+CELL(?P<cell>\d+)",
    re.IGNORECASE,
)
_REAGNET_OPEN_RE = re.compile(r"<\s*Reagnet\b")
_REAGNET_CLOSE_RE = re.compile(r"</\s*Reagnet\s*>")


_CHEMPUTER_CLASS_TO_POOL: dict[str, str] = {
    "chemputervalve": "valve",
    "chemputerpump": "pump",
    "chemputerreactor": "reactor",
    "chemputersparator": "separator",
    "chemputerseparator": "separator",
    "r300rotovap": "rotavap",
    "rotavap": "rotavap",
    "chemputernmr": "nmr",
    "c815flashchromatographysystem": "chromatography",
    "chromatography_system": "chromatography",
    "chemputercartridge": "cartridge",
    "chemputerflask": "flask",
    "chemputerwaste": "waste",
    "rzr2052controlstirrer": "stirrer",
    "heitorque100precisionstirrer": "stirrer",
    "rctdigitalhotplate": "hotplate",
    "conductivitysensor": "sensor",
    "chemputertray": "tray",
}

_ROBOT_ACTIVE_CLASSES: frozenset[str] = frozenset(
    {
        "add",
        "transfer",
        "clean_vessel",
        "reset_handling",
        "separate",
        "flow_cell_sampling",
        "gantry_move",
        "pump_withdrawal",
        "pump_infusion",
        "pump_mixing",
        "robot_transfer",
        "powder_dosing",
        "bluesky_motor_move",
    }
)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkcellHardwareNode:
    """Hardware node in a modular workcell or Chemputer fluidic topology."""

    node_id: str
    node_class: str
    instrument_pool: str
    address: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_class": self.node_class,
            "instrument_pool": self.instrument_pool,
            "address": self.address,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class FluidicLink:
    """Directed fluidic tubing or transport edge between two workcell nodes."""

    source: str
    target: str
    port: str | None = None
    tube_length: float = 0.0
    tube_diameter: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "port": self.port,
            "tube_length": self.tube_length,
            "tube_diameter": self.tube_diameter,
        }


@dataclass(frozen=True)
class WorkcellTopology:
    """Parsed workcell or Chemputer hardware topology graph."""

    name: str
    nodes: tuple[WorkcellHardwareNode, ...]
    links: tuple[FluidicLink, ...]

    def capacities_by_pool(self, *, active_pools_only: bool = True) -> dict[str, int]:
        """Count hardware units per instrument pool."""
        passive = {"flask", "waste", "cartridge", "sensor", "tray"}
        counts: Counter[str] = Counter()
        for node in self.nodes:
            if active_pools_only and node.instrument_pool in passive:
                continue
            counts[node.instrument_pool] += 1
        return dict(counts)

    def node_by_id(self) -> dict[str, WorkcellHardwareNode]:
        return {node.node_id: node for node in self.nodes}

    def shortest_hop_distance(self, source: str, target: str) -> int | None:
        """Compute shortest directed hop count over fluidic links via BFS."""
        if source == target:
            return 0
        adj: dict[str, list[str]] = defaultdict(list)
        for link in self.links:
            adj[link.source].append(link.target)
        if source not in adj:
            return None
        visited: set[str] = {source}
        queue: deque[tuple[str, int]] = deque([(source, 0)])
        while queue:
            curr, dist = queue.popleft()
            for nxt in adj.get(curr, ()):
                if nxt == target:
                    return dist + 1
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, dist + 1))
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "nodes": [n.to_dict() for n in self.nodes],
            "links": [e.to_dict() for e in self.links],
            "capacities": self.capacities_by_pool(active_pools_only=False),
        }


@dataclass(frozen=True)
class OperationInterval:
    """Normalized timed operation interval extracted from a workcell log."""

    job_id: str
    step_index: int
    op_name: str
    op_class: str
    instrument: str
    start_s: float
    end_s: float
    duration_s: float
    unit_id: str | None = None
    inter_step_wait_s: float = 0.0
    max_wait_s: float | None = None
    volume_ml: float | None = None
    temperature_c: float | None = None
    flow_rate_ml_min: float | None = None
    is_robot_active: bool = False
    status: str = "completed"
    source_format: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "step_index": self.step_index,
            "op_name": self.op_name,
            "op_class": self.op_class,
            "instrument": self.instrument,
            "unit_id": self.unit_id,
            "start_s": round(self.start_s, 6),
            "end_s": round(self.end_s, 6),
            "duration_s": round(self.duration_s, 6),
            "inter_step_wait_s": round(self.inter_step_wait_s, 6),
            "max_wait_s": self.max_wait_s,
            "volume_ml": self.volume_ml,
            "temperature_c": self.temperature_c,
            "flow_rate_ml_min": self.flow_rate_ml_min,
            "is_robot_active": self.is_robot_active,
            "status": self.status,
            "source_format": self.source_format,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class DurationDistributionStats:
    """Empirical duration distribution statistics for one operation class."""

    op_class: str
    count: int
    mean_s: float
    p50_s: float
    p95_s: float
    min_s: float
    max_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_class": self.op_class,
            "count": self.count,
            "mean_s": round(self.mean_s, 4),
            "p50_s": round(self.p50_s, 4),
            "p95_s": round(self.p95_s, 4),
            "min_s": round(self.min_s, 4),
            "max_s": round(self.max_s, 4),
        }


@dataclass(frozen=True)
class DeadlineViolationRecord:
    """Empirical `max_wait_s` hold-time deadline violation between two steps."""

    job_id: str
    step_index: int
    op_name: str
    observed_wait_s: float
    max_wait_s: float
    excess_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "step_index": self.step_index,
            "op_name": self.op_name,
            "observed_wait_s": round(self.observed_wait_s, 4),
            "max_wait_s": round(self.max_wait_s, 4),
            "excess_s": round(self.excess_s, 4),
        }


@dataclass(frozen=True)
class OperationLogSummary:
    """Empirical telemetry, occupancy, wait-lag, and duty-cycle summary."""

    log_name: str
    source_format: str
    spdx_license: str
    total_intervals: int
    job_count: int
    horizon_s: float
    machine_occupancy_s: dict[str, float]
    machine_cumulative_work_s: dict[str, float]
    machine_peak_concurrency: dict[str, int]
    machine_utilization: dict[str, float]
    duration_stats_by_class: dict[str, DurationDistributionStats]
    inter_step_wait_stats_s: dict[str, float]
    max_wait_violations: tuple[DeadlineViolationRecord, ...]
    robot_active_s: float
    robot_active_duty_cycle: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_name": self.log_name,
            "source_format": self.source_format,
            "spdx_license": self.spdx_license,
            "total_intervals": self.total_intervals,
            "job_count": self.job_count,
            "horizon_s": round(self.horizon_s, 4),
            "machine_occupancy_s": {
                k: round(v, 4) for k, v in self.machine_occupancy_s.items()
            },
            "machine_cumulative_work_s": {
                k: round(v, 4) for k, v in self.machine_cumulative_work_s.items()
            },
            "machine_peak_concurrency": dict(self.machine_peak_concurrency),
            "machine_utilization": {
                k: round(v, 6) for k, v in self.machine_utilization.items()
            },
            "duration_stats_by_class": {
                k: v.to_dict() for k, v in self.duration_stats_by_class.items()
            },
            "inter_step_wait_stats_s": {
                k: round(v, 4) for k, v in self.inter_step_wait_stats_s.items()
            },
            "max_wait_violations": [v.to_dict() for v in self.max_wait_violations],
            "robot_active_s": round(self.robot_active_s, 4),
            "robot_active_duty_cycle": round(self.robot_active_duty_cycle, 6),
        }


@dataclass(frozen=True)
class ParsedOperationLog:
    """Canonical parsed representation of a workcell or SDL operation log."""

    name: str
    source_format: str
    spdx_license: str
    intervals: tuple[OperationInterval, ...]
    topology: WorkcellTopology | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def summarize(
        self,
        *,
        default_max_wait_s: float | None = None,
        max_wait_by_op_class: Mapping[str, float] | None = None,
    ) -> OperationLogSummary:
        """Compute occupancy, duration quantiles, wait lags, and robot duty cycle."""
        return summarize_operation_log(
            self,
            default_max_wait_s=default_max_wait_s,
            max_wait_by_op_class=max_wait_by_op_class,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_format": self.source_format,
            "spdx_license": self.spdx_license,
            "intervals": [iv.to_dict() for iv in self.intervals],
            "topology": self.topology.to_dict() if self.topology is not None else None,
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Unit & Timestamp Parsing Helpers
# ---------------------------------------------------------------------------


def parse_duration_seconds(raw: Any, *, default_unit: str = "s") -> float | None:
    """Parse human-readable duration strings (e.g. ``'15 mins'``, ``'16 h'``, ``'30 s'``)."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) and val >= 0.0 else None
    text = str(raw).strip()
    if not text:
        return None
    match = _TIME_RE.search(text)
    if match is None:
        return None
    val = float(match.group("val"))
    if val < 0:
        return None
    unit = (match.group("unit") or default_unit).lower()
    scale_map = {
        "ms": 0.001,
        "millisecond": 0.001,
        "milliseconds": 0.001,
        "s": 1.0,
        "sec": 1.0,
        "secs": 1.0,
        "second": 1.0,
        "seconds": 1.0,
        "m": 60.0,
        "min": 60.0,
        "mins": 60.0,
        "minute": 60.0,
        "minutes": 60.0,
        "h": 3600.0,
        "hr": 3600.0,
        "hrs": 3600.0,
        "hour": 3600.0,
        "hours": 3600.0,
        "d": 86400.0,
        "day": 86400.0,
        "days": 86400.0,
    }
    return val * scale_map.get(unit, 1.0)


def parse_volume_ml(raw: Any, *, equiv_scale: float = 1.0) -> float | None:
    """Parse XDL/workcell volume strings (e.g. ``'30 mL'``, ``'3 mL / eq'``, ``'250 uL'``)."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) and val >= 0.0 else None
    text = str(raw).strip()
    if not text:
        return None
    if text.lower() == "all":
        return 50.0
    # Do not misparse molar amounts ('1.0 mmol / eq') as volumes
    if _AMOUNT_MMOL_RE.search(text) is not None and not any(
        tok in text.lower() for tok in ("ml", "ul", "\u03bcl", "\u00b5l", "nl")
    ):
        return None
    match = _VOLUME_RE.search(text)
    if match is None:
        return None
    val = float(match.group("val"))
    if val < 0:
        return None
    unit = (match.group("unit") or "ml").lower()
    if unit in ("ul", "\u03bcl", "\u00b5l"):
        vol_ml = val * 0.001
    elif unit == "nl":
        vol_ml = val * 1e-6
    elif unit == "l":
        vol_ml = val * 1000.0
    else:
        vol_ml = val
    if match.group("per_eq"):
        vol_ml *= equiv_scale
    return vol_ml


def parse_amount_mmol(raw: Any, *, equiv_scale: float = 1.0) -> float | None:
    """Parse molar amount strings like ``'1.2 mmol / eq'`` or ``'0.3 mmol'``."""
    if raw is None:
        return None
    text = str(raw).strip()
    match = _AMOUNT_MMOL_RE.search(text)
    if match is None:
        return None
    val = float(match.group("val"))
    unit = match.group("unit").lower()
    if unit == "mol":
        mmol = val * 1000.0
    elif unit in ("umol", "\u03bcmol", "\u00b5mol"):
        mmol = val * 0.001
    else:
        mmol = val
    if match.group("per_eq"):
        mmol *= equiv_scale
    return mmol


def parse_concentration_mol_l(raw: Any) -> float | None:
    """Parse reagent concentration strings like ``'0.06 mol/L'`` or ``'0.5 M'``."""
    if raw is None:
        return None
    match = _CONC_MOL_L_RE.search(str(raw).strip())
    if match is None:
        return None
    val = float(match.group("val"))
    unit = match.group("unit").lower()
    if unit in ("mmol/l", "mm"):
        return val * 0.001
    return val


def parse_temperature_c(raw: Any) -> float | None:
    """Parse temperature strings like ``'25 °C'``, ``'40 C'``, ``'298 K'``, or ``'rt'``."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if not text:
        return None
    if text.lower() in ("rt", "r.t.", "room temp", "room temperature", "ambient"):
        return 25.0
    if text.lower() == "reflux":
        return 80.0
    match = _TEMP_RE.search(text)
    if match is not None:
        val = float(match.group("val"))
        unit = match.group("unit").lower()
        if unit == "k":
            return val - 273.15
        if unit == "f":
            return (val - 32.0) * (5.0 / 9.0)
        return val
    try:
        return float(text)
    except ValueError:
        return None


def _parse_timestamp_epoch(raw: Any) -> float | None:
    """Parse ISO-8601, ``DD-MM-YYYY HH:MM:SS``, or numeric epoch timestamps into seconds."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    for fmt in (
        "%d-%m-%Y %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
    ):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    iso_candidate = text.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(iso_candidate).timestamp()
    except ValueError:
        return None


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Compute linear-interpolated empirical quantile on pre-sorted values."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _merged_span_duration(spans: Sequence[tuple[float, float]]) -> float:
    """Compute total union length of potentially overlapping ``[start, end]`` intervals."""
    valid = sorted((s, e) for s, e in spans if e > s)
    if not valid:
        return 0.0
    total = 0.0
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _peak_concurrency(spans: Sequence[tuple[float, float]]) -> int:
    """Compute maximum simultaneous occupancy across ``[start, end)`` intervals."""
    events: list[tuple[float, int]] = []
    for s, e in spans:
        if e > s:
            events.append((s, 1))
            events.append((e, -1))
    if not events:
        return 0
    # Process end (-1) before start (+1) at identical boundary timestamps
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    peak = 0
    for _, delta in events:
        active += delta
        if active > peak:
            peak = active
    return peak


# ---------------------------------------------------------------------------
# Format A: Cronin Group Chemputer Graph JSON + XDL Synthesis Procedures
# ---------------------------------------------------------------------------


def _classify_chemputer_pool(node_class: str, node_type: str = "") -> str:
    norm_cls = re.sub(r"[^a-z0-9_]", "", node_class.lower())
    if norm_cls in _CHEMPUTER_CLASS_TO_POOL:
        return _CHEMPUTER_CLASS_TO_POOL[norm_cls]
    norm_type = re.sub(r"[^a-z0-9_]", "", node_type.lower())
    if norm_type in _CHEMPUTER_CLASS_TO_POOL:
        return _CHEMPUTER_CLASS_TO_POOL[norm_type]
    for key, pool in (
        ("valve", "valve"),
        ("pump", "pump"),
        ("reactor", "reactor"),
        ("separator", "separator"),
        ("rotavap", "rotavap"),
        ("rotovap", "rotavap"),
        ("chromatography", "chromatography"),
        ("nmr", "nmr"),
        ("stirrer", "stirrer"),
        ("hotplate", "hotplate"),
        ("cartridge", "cartridge"),
        ("waste", "waste"),
        ("flask", "flask"),
    ):
        if key in norm_cls or key in norm_type:
            return pool
    return norm_type or norm_cls or "workcell_module"


def parse_chemputer_graph(
    source: Mapping[str, Any] | str | Path,
    *,
    name: str | None = None,
) -> WorkcellTopology:
    """Parse a Chemputer hardware topology JSON (`Graph_*.json`, `10.5281/zenodo.15080399`)."""
    graph_name = name or "chemputer_graph"
    if isinstance(source, Path) or (
        isinstance(source, str) and not source.lstrip().startswith("{")
    ):
        path = Path(source)
        graph_name = name or path.stem
        raw_data = json.loads(path.read_text(encoding="utf-8"))
    elif isinstance(source, str):
        raw_data = json.loads(source)
    else:
        raw_data = dict(source)

    if not isinstance(raw_data, Mapping):
        raise TypeError("Chemputer graph JSON must be a dictionary.")

    raw_nodes = raw_data.get("nodes", [])
    if not isinstance(raw_nodes, Sequence):
        raise ValueError("Chemputer graph 'nodes' must be a list.")

    nodes: list[WorkcellHardwareNode] = []
    internal_to_id: dict[Any, str] = {}
    for idx, entry in enumerate(raw_nodes):
        if not isinstance(entry, Mapping):
            continue
        node_id = str(entry.get("id") or entry.get("name") or f"node_{idx}")
        node_cls = str(entry.get("class") or entry.get("type") or "ChemputerNode")
        node_type = str(entry.get("type") or "")
        pool = _classify_chemputer_pool(node_cls, node_type)
        addr_raw = entry.get("address")
        address = str(addr_raw).strip() if addr_raw is not None and str(addr_raw).strip() else None
        if "internalId" in entry:
            internal_to_id[entry["internalId"]] = node_id
        meta = {
            k: v
            for k, v in entry.items()
            if k not in ("id", "class", "address")
        }
        nodes.append(
            WorkcellHardwareNode(
                node_id=node_id,
                node_class=node_cls,
                instrument_pool=pool,
                address=address,
                metadata=meta,
            )
        )

    raw_links = raw_data.get("links", raw_data.get("edges", []))
    links: list[FluidicLink] = []
    if isinstance(raw_links, Sequence):
        for edge in raw_links:
            if not isinstance(edge, Mapping):
                continue
            src = edge.get("source")
            dst = edge.get("target")
            if src is None and "sourceInternal" in edge:
                src = internal_to_id.get(edge["sourceInternal"])
            if dst is None and "targetInternal" in edge:
                dst = internal_to_id.get(edge["targetInternal"])
            if src is None or dst is None:
                continue
            port_raw = edge.get("port")
            links.append(
                FluidicLink(
                    source=str(src),
                    target=str(dst),
                    port=str(port_raw) if port_raw is not None else None,
                    tube_length=float(edge.get("tubeLength", 0.0) or 0.0),
                    tube_diameter=float(edge.get("tubeDiameter", 0.0) or 0.0),
                )
            )

    return WorkcellTopology(name=graph_name, nodes=tuple(nodes), links=tuple(links))


def _parse_xdl_reagents_section(
    parent: ET.Element,
) -> tuple[dict[str, dict[str, str]], int]:
    """Extract `<Reagents>` entries while tolerating `<Reagnet>` upstream tag typos."""
    reagents: dict[str, dict[str, str]] = {}
    typo_count = 0
    for section in parent.findall("Reagents"):
        for child in section:
            tag_lower = child.tag.lower()
            if tag_lower == "reagnet":
                typo_count += 1
            elif tag_lower != "reagent":
                continue
            r_name = child.attrib.get("name") or child.attrib.get("id")
            if r_name:
                reagents[r_name] = dict(child.attrib)
    return reagents, typo_count


def _parse_xdl_hardware_section(parent: ET.Element) -> dict[str, str]:
    """Map XDL `<Component id='...' type='...'/>` to canonical instrument pools."""
    comp_pools: dict[str, str] = {}
    for section in parent.findall("Hardware"):
        for comp in section.findall("Component"):
            cid = comp.attrib.get("id")
            ctype = comp.attrib.get("type", cid or "reactor")
            if cid:
                comp_pools[cid] = _classify_chemputer_pool(ctype, ctype)
    return comp_pools


def _parse_xdl_parameters_section(parent: ET.Element) -> dict[str, str]:
    params: dict[str, str] = {}
    for section in parent.findall("Parameters"):
        for param in section.findall("Parameter"):
            pid = param.attrib.get("id")
            pval = param.attrib.get("value")
            if pid and pval is not None:
                params[pid] = pval
    return params


def _estimate_chromatography_duration_s(attrib: Mapping[str, str]) -> float:
    """Estimate preparative chromatography run time from gradient coordinates + dissolution."""
    total_min = 0.0
    for key in ("equilibration_gradient_coordinates", "gradient_coordinates"):
        raw = attrib.get(key)
        if not raw:
            continue
        try:
            coords = ast.literal_eval(raw)
            if isinstance(coords, list) and coords:
                times = [
                    float(pt[0])
                    for pt in coords
                    if isinstance(pt, (list, tuple)) and pt
                ]
                if times:
                    total_min += max(times)
        except (ValueError, SyntaxError, TypeError):
            pass
    diss_s = parse_duration_seconds(attrib.get("dissolution_time"), default_unit="min") or 0.0
    base_s = total_min * 60.0 + diss_s
    return max(base_s, 300.0)


def _resolve_vessel_pool(
    vessel_id: str | None,
    comp_pools: Mapping[str, str],
    topology_nodes: Mapping[str, WorkcellHardwareNode],
) -> str:
    if not vessel_id:
        return "pump"
    if vessel_id in comp_pools:
        pool = comp_pools[vessel_id]
        if pool not in ("flask", "waste", "cartridge"):
            return pool
    if vessel_id in topology_nodes:
        pool = topology_nodes[vessel_id].instrument_pool
        if pool not in ("flask", "waste", "cartridge"):
            return pool
    inferred = _classify_chemputer_pool(vessel_id, vessel_id)
    if inferred in ("flask", "waste", "cartridge", "workcell_module"):
        return "reactor"
    return inferred


def _xdl_step_to_interval(
    tag: str,
    attrib: Mapping[str, str],
    *,
    job_id: str,
    step_index: int,
    cursor_s: float,
    equiv_scale: float,
    reagents: Mapping[str, Mapping[str, str]],
    comp_pools: Mapping[str, str],
    topology_nodes: Mapping[str, WorkcellHardwareNode],
    flow_rate_ml_min: float,
) -> OperationInterval:
    """Lower a primitive XDL step element into a timed `OperationInterval`."""
    tag_l = tag.lower()
    vol_ml = parse_volume_ml(
        attrib.get("volume")
        or attrib.get("solvent_volume")
        or attrib.get("crude_material_volume"),
        equiv_scale=equiv_scale,
    )
    if vol_ml is None and "amount" in attrib:
        vol_ml = parse_volume_ml(attrib.get("amount"), equiv_scale=equiv_scale)
        if vol_ml is None:
            mmol = parse_amount_mmol(attrib.get("amount"), equiv_scale=equiv_scale)
            reagent_name = attrib.get("reagent", "")
            r_meta = reagents.get(reagent_name, {})
            conc = parse_concentration_mol_l(r_meta.get("concentration"))
            if mmol is not None and conc is not None and conc > 0:
                vol_ml = mmol / conc  # mmol / (mol/L) == mL

    temp_c = parse_temperature_c(attrib.get("temp") or attrib.get("temperature"))
    explicit_time_s = parse_duration_seconds(
        attrib.get("time") or attrib.get("stir_time"),
        default_unit="min",
    )
    repeats = max(1, int(float(attrib.get("repeats", "1") or 1)))
    rinsing_repeats = int(float(attrib.get("rinsing_repeats", "0") or 0))
    rinsing_vol_ml = parse_volume_ml(attrib.get("rinsing_volume")) or 0.0

    vessel = (
        attrib.get("vessel")
        or attrib.get("separation_vessel")
        or attrib.get("to_vessel")
        or attrib.get("from_vessel")
        or attrib.get("chromatography_system")
        or attrib.get("analysis_node")
        or attrib.get("nmr")
        or attrib.get("sample_vessel")
    )
    instrument = _resolve_vessel_pool(vessel, comp_pools, topology_nodes)

    if tag_l == "add":
        op_class = "add"
        pump_s = (
            (vol_ml / max(flow_rate_ml_min, 1e-6)) * 60.0 + DEFAULT_VALVE_OVERHEAD_S
            if vol_ml is not None and vol_ml > 0
            else 30.0
        )
        duration_s = explicit_time_s if explicit_time_s and explicit_time_s > 0 else pump_s
    elif tag_l in ("heatchill", "heatchilltotemp", "startheatchill", "stopheatchill"):
        op_class = "heat_chill"
        duration_s = explicit_time_s if explicit_time_s and explicit_time_s > 0 else 300.0
    elif tag_l in ("stir", "startstir", "stopstir"):
        op_class = "stir"
        duration_s = explicit_time_s if explicit_time_s and explicit_time_s > 0 else 60.0
    elif tag_l == "wait":
        op_class = "wait"
        duration_s = explicit_time_s if explicit_time_s and explicit_time_s > 0 else 60.0
    elif tag_l == "evaporate":
        op_class = "evaporate"
        if vessel is None:
            instrument = "rotavap"
        duration_s = explicit_time_s if explicit_time_s and explicit_time_s > 0 else 900.0
    elif tag_l == "separate":
        op_class = "separate"
        instrument = _resolve_vessel_pool(
            attrib.get("separation_vessel") or "separator",
            comp_pools,
            topology_nodes,
        )
        sep_vol = (vol_ml or 25.0) * repeats
        duration_s = (sep_vol / max(flow_rate_ml_min, 1e-6)) * 60.0 + 180.0 * repeats
    elif tag_l == "transfer":
        op_class = "transfer"
        instrument = "pump"
        total_vol = (vol_ml or 20.0) + rinsing_vol_ml * rinsing_repeats
        vol_ml = total_vol
        pump_s = (total_vol / max(flow_rate_ml_min, 1e-6)) * 60.0 + DEFAULT_VALVE_OVERHEAD_S
        duration_s = explicit_time_s if explicit_time_s and explicit_time_s > 0 else pump_s
    elif tag_l == "cleanvessel":
        op_class = "clean_vessel"
        clean_vol = (vol_ml or 25.0) * repeats
        vol_ml = clean_vol
        stir_s = (explicit_time_s or 30.0) * repeats
        duration_s = (clean_vol / max(flow_rate_ml_min, 1e-6)) * 60.0 * 2.0 + stir_s
    elif tag_l == "dissolve":
        op_class = "dissolve"
        pump_s = ((vol_ml or 10.0) / max(flow_rate_ml_min, 1e-6)) * 60.0
        duration_s = pump_s + (explicit_time_s if explicit_time_s is not None else 120.0)
    elif tag_l == "preparativechromatography":
        op_class = "chromatography"
        instrument = "chromatography"
        duration_s = _estimate_chromatography_duration_s(attrib)
    elif tag_l in ("flowcellsampling", "determinenmrratio"):
        op_class = "nmr_sampling"
        instrument = "nmr"
        duration_s = 240.0 if tag_l == "flowcellsampling" else 30.0
    elif tag_l == "resethandling":
        op_class = "reset_handling"
        instrument = "pump"
        duration_s = 25.0 * repeats
    else:
        op_class = re.sub(r"(?<!^)(?=[A-Z])", "_", tag).lower()
        duration_s = explicit_time_s if explicit_time_s and explicit_time_s > 0 else 60.0

    duration_s = max(1.0, float(duration_s))
    max_wait_s = parse_duration_seconds(attrib.get("max_wait"), default_unit="s")
    op_label = f"{tag}_{vessel}" if vessel else tag
    return OperationInterval(
        job_id=job_id,
        step_index=step_index,
        op_name=op_label,
        op_class=op_class,
        instrument=instrument,
        unit_id=vessel,
        start_s=cursor_s,
        end_s=cursor_s + duration_s,
        duration_s=duration_s,
        inter_step_wait_s=0.0,
        max_wait_s=max_wait_s,
        volume_ml=round(vol_ml, 6) if vol_ml is not None else None,
        temperature_c=round(temp_c, 3) if temp_c is not None else None,
        flow_rate_ml_min=flow_rate_ml_min if op_class in _ROBOT_ACTIVE_CLASSES else None,
        is_robot_active=op_class in _ROBOT_ACTIVE_CLASSES,
        status="completed",
        source_format="chemputer_xdl",
        metadata=dict(attrib),
    )


def parse_chemputer_xdl(
    source: str | Path,
    *,
    topology: WorkcellTopology | None = None,
    expand_blueprints: bool = True,
    default_flow_rate_ml_min: float = DEFAULT_PUMP_FLOW_RATE_ML_MIN,
    log_name: str | None = None,
) -> ParsedOperationLog:
    """Parse a Cronin Group Chemputer `.xdl` synthesis file (`10.5281/zenodo.15080399`).

    Resiliently recovers from the upstream `<Reagnet>` tag typo in `XDL_2_5ax_Synthesis.xdl`
    and `XDL_2_5bx_Synthesis.xdl`, expands `<Blueprint>` macros and `<Repeat>` loops, and
    resolves `<Parameters>` and molar reagent concentrations into fluidic intervals.
    """
    if isinstance(source, Path) or (
        isinstance(source, str) and not source.lstrip().startswith("<")
    ):
        path = Path(source)
        raw_xml = path.read_text(encoding="utf-8")
        resolved_name = log_name or path.stem
    else:
        raw_xml = str(source)
        resolved_name = log_name or "chemputer_xdl"

    repaired_mismatched_tags = 0
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError:
        # Repair mismatched <Reagnet>...</Reagent> closing tags if encountered
        repaired_xml, n_open = _REAGNET_OPEN_RE.subn("<Reagent", raw_xml)
        repaired_xml, n_close = _REAGNET_CLOSE_RE.subn("</Reagent>", repaired_xml)
        repaired_mismatched_tags = n_open + n_close
        root = ET.fromstring(repaired_xml)

    topology_nodes = topology.node_by_id() if topology is not None else {}
    total_reagnet_typos = repaired_mismatched_tags

    blueprints: dict[str, ET.Element] = {}
    bp_reagents: dict[str, dict[str, dict[str, str]]] = {}
    bp_hardware: dict[str, dict[str, str]] = {}
    for bp in root.findall("Blueprint"):
        bp_id = bp.attrib.get("id")
        if not bp_id:
            continue
        blueprints[bp_id] = bp
        r_map, typos = _parse_xdl_reagents_section(bp)
        total_reagnet_typos += typos
        bp_reagents[bp_id] = r_map
        bp_hardware[bp_id] = _parse_xdl_hardware_section(bp)

    synthesis_el = root.find("Synthesis")
    target_root = synthesis_el if synthesis_el is not None else root
    syn_reagents, syn_typos = _parse_xdl_reagents_section(target_root)
    total_reagnet_typos += syn_typos
    syn_hardware = _parse_xdl_hardware_section(target_root)
    syn_params = _parse_xdl_parameters_section(target_root)

    all_reagents: dict[str, dict[str, str]] = {}
    for r_dict in bp_reagents.values():
        all_reagents.update(r_dict)
    all_reagents.update(syn_reagents)

    all_hardware: dict[str, str] = {}
    for h_dict in bp_hardware.values():
        all_hardware.update(h_dict)
    all_hardware.update(syn_hardware)
    if topology is not None and topology.capacities_by_pool().get("pump", 0) > 0:
        all_hardware.setdefault("pump", "pump")

    invoked_blueprints: set[str] = set()

    def _expand_elements(
        elements: Sequence[ET.Element],
        *,
        bindings: Mapping[str, str],
        equiv_scale: float,
    ) -> list[tuple[str, dict[str, str], float]]:
        expanded: list[tuple[str, dict[str, str], float]] = []
        for el in elements:
            subst_attrib = {
                k: bindings.get(v, syn_params.get(v, v)) for k, v in el.attrib.items()
            }
            if el.tag.lower() == "repeat":
                rep = max(1, int(float(subst_attrib.get("repeats", "1") or 1)))
                for _ in range(rep):
                    expanded.extend(
                        _expand_elements(
                            list(el), bindings=bindings, equiv_scale=equiv_scale
                        )
                    )
                continue
            if expand_blueprints and el.tag in blueprints:
                invoked_blueprints.add(el.tag)
                bp_el = blueprints[el.tag]
                bp_proc = bp_el.find("Procedure")
                if bp_proc is None:
                    continue
                base_mmol = parse_amount_mmol(bp_proc.attrib.get("base_scale")) or 1.0
                call_equiv_raw = subst_attrib.get("equiv_amount")
                if call_equiv_raw in syn_params:
                    call_equiv_raw = syn_params[call_equiv_raw]
                call_mmol = parse_amount_mmol(call_equiv_raw)
                sub_scale = (
                    (call_mmol / base_mmol)
                    if (call_mmol is not None and base_mmol > 0)
                    else equiv_scale
                )
                merged_bindings = dict(bindings)
                merged_bindings.update(subst_attrib)
                expanded.extend(
                    _expand_elements(
                        list(bp_proc),
                        bindings=merged_bindings,
                        equiv_scale=sub_scale,
                    )
                )
                continue
            expanded.append((el.tag, subst_attrib, equiv_scale))
        return expanded

    intervals: list[OperationInterval] = []

    def _emit_procedure(job_id: str, proc_el: ET.Element, start_offset_s: float = 0.0) -> float:
        base_scale = parse_amount_mmol(proc_el.attrib.get("base_scale")) or 1.0
        flat_steps = _expand_elements(list(proc_el), bindings={}, equiv_scale=base_scale)
        cursor_s = start_offset_s
        for idx, (s_tag, s_attr, s_scale) in enumerate(flat_steps):
            iv = _xdl_step_to_interval(
                s_tag,
                s_attr,
                job_id=job_id,
                step_index=idx,
                cursor_s=cursor_s,
                equiv_scale=s_scale,
                reagents=all_reagents,
                comp_pools=all_hardware,
                topology_nodes=topology_nodes,
                flow_rate_ml_min=default_flow_rate_ml_min,
            )
            intervals.append(iv)
            cursor_s = iv.end_s
        return cursor_s

    syn_proc = synthesis_el.find("Procedure") if synthesis_el is not None else root.find("Procedure")
    if syn_proc is not None:
        _emit_procedure(f"{resolved_name}_synthesis", syn_proc, 0.0)

    # Emit any standalone Blueprints that were not macro-expanded (or all if expand_blueprints=False)
    for bp_id, bp_el in blueprints.items():
        if expand_blueprints and syn_proc is not None and bp_id in invoked_blueprints:
            continue
        bp_proc = bp_el.find("Procedure")
        if bp_proc is not None:
            _emit_procedure(f"{resolved_name}_blueprint_{bp_id}", bp_proc, 0.0)

    return ParsedOperationLog(
        name=resolved_name,
        source_format="chemputer_xdl",
        spdx_license="CC-BY-4.0",
        intervals=tuple(intervals),
        topology=topology,
        metadata={
            "doi": "10.5281/zenodo.15080399",
            "blueprint_ids": list(blueprints.keys()),
            "invoked_blueprints": sorted(invoked_blueprints),
            "reagent_count": len(all_reagents),
            "reagent_tag_typos_repaired": total_reagnet_typos,
            "parameters": syn_params,
        },
    )


# ---------------------------------------------------------------------------
# Format B: Self-Driving Lab Gantry & Pump Serial Operation Logs
# ---------------------------------------------------------------------------


@dataclass
class _OpenPumpOp:
    kind: str
    start_s: float
    volume_ml: float
    rate_ml_min: float
    expected_end_s: float
    channel_idx: int
    job_id: str


def parse_sdl_serial_log(
    source: str | Path,
    *,
    log_name: str | None = None,
) -> ParsedOperationLog:
    """Parse SDL gantry & syringe-pump serial operation logs (`10.5281/zenodo.16901298`).

    Reconstructs:
      - `RUN r x c` campaign run jobs,
      - Gantry controller (`@M1`) and axis (`$E1,Y130000`, `$E2,Z-113300`) move intervals,
      - Multi-channel concurrent syringe-pump `withdrawal`, `infusion`, and `mixing`
        occupancy intervals matched by expected fluidic stroke completion time,
      - `EmStat` potentiostat `Deposition`, `Impedance` (EIS), and `LPR` runs,
      - Exact empirical inter-operation wait lags within each `RUN r x c` job.
    """
    if isinstance(source, Path) or (
        isinstance(source, str) and "\n" not in source and Path(source).exists()
    ):
        path = Path(source)
        text = path.read_text(encoding="utf-8", errors="replace")
        resolved_name = log_name or path.stem
    else:
        text = str(source)
        resolved_name = log_name or "sdl_serial_campaign"

    parsed_lines: list[tuple[float, str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _SDL_LINE_RE.match(line)
        if m is None:
            continue
        ts = _parse_timestamp_epoch(m.group("ts"))
        if ts is None:
            continue
        parsed_lines.append((ts, m.group("level"), m.group("msg").strip()))

    if not parsed_lines:
        raise ValueError(f"No timestamped serial log lines found in '{resolved_name}'.")

    t0 = parsed_lines[0][0]
    current_job = "init_calibration"
    run_markers: list[str] = []
    completed_runs: list[str] = []

    open_pumps: dict[str, list[_OpenPumpOp]] = defaultdict(list)
    active_pump_channels: set[int] = set()
    pending_gantry: tuple[float, str, str] | None = None  # (start_rel_s, cmd, job_id)
    pending_emstat_start: tuple[float, str] | None = None  # (start_rel_s, job_id)

    raw_events_by_job: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _close_pending_gantry(now_rel_s: float) -> None:
        nonlocal pending_gantry
        if pending_gantry is None:
            return
        g_start, g_cmd, g_job = pending_gantry
        dur = max(1.0, now_rel_s - g_start)
        raw_events_by_job[g_job].append(
            {
                "op_name": f"gantry_{g_cmd}",
                "op_class": "gantry_move",
                "instrument": "gantry",
                "unit_id": "gantry_0",
                "start_s": g_start,
                "end_s": g_start + dur,
                "duration_s": dur,
                "volume_ml": None,
                "flow_rate_ml_min": None,
                "is_robot_active": True,
                "metadata": {"serial_command": g_cmd},
            }
        )
        pending_gantry = None

    for abs_ts, _level, msg in parsed_lines:
        rel_s = abs_ts - t0

        m_run = _SDL_RUN_START_RE.match(msg)
        if m_run is not None:
            _close_pending_gantry(rel_s)
            current_job = f"run_{m_run.group('r')}x{m_run.group('c')}"
            run_markers.append(current_job)
            continue

        m_done = _SDL_RUN_DONE_RE.match(msg)
        if m_done is not None:
            _close_pending_gantry(rel_s)
            completed_runs.append(f"run_{m_done.group('r')}x{m_done.group('c')}")
            continue

        m_cmd = _SDL_CMD_RE.match(msg)
        if m_cmd is not None:
            _close_pending_gantry(rel_s)
            pending_gantry = (rel_s, m_cmd.group("cmd"), current_job)
            continue

        m_pstart = _SDL_PUMP_START_RE.match(msg)
        if m_pstart is not None:
            _close_pending_gantry(rel_s)
            kind = m_pstart.group("kind").lower()
            vol = float(m_pstart.group("vol"))
            rate = float(m_pstart.group("rate"))
            est_dur_s = (vol / max(rate, 1e-6)) * 60.0
            ch_idx = 0
            while ch_idx in active_pump_channels:
                ch_idx += 1
            active_pump_channels.add(ch_idx)
            open_pumps[kind].append(
                _OpenPumpOp(
                    kind=kind,
                    start_s=rel_s,
                    volume_ml=vol,
                    rate_ml_min=rate,
                    expected_end_s=rel_s + est_dur_s,
                    channel_idx=ch_idx,
                    job_id=current_job,
                )
            )
            continue

        m_pfin = _SDL_PUMP_FINISH_RE.match(msg)
        if m_pfin is not None:
            kind = m_pfin.group("kind").lower()
            candidates = open_pumps.get(kind, [])
            if candidates:
                # Match earliest expected physical stroke completion first
                candidates.sort(key=lambda item: (item.expected_end_s, item.channel_idx))
                matched = candidates.pop(0)
                active_pump_channels.discard(matched.channel_idx)
                end_s = max(rel_s, matched.start_s + 1.0)
                dur_s = end_s - matched.start_s
                raw_events_by_job[matched.job_id].append(
                    {
                        "op_name": f"{kind}_{matched.volume_ml:g}mL",
                        "op_class": f"pump_{kind}",
                        "instrument": "syringe_pump",
                        "unit_id": f"pump_ch_{matched.channel_idx}",
                        "start_s": matched.start_s,
                        "end_s": end_s,
                        "duration_s": dur_s,
                        "volume_ml": matched.volume_ml,
                        "flow_rate_ml_min": matched.rate_ml_min,
                        "is_robot_active": True,
                        "metadata": {
                            "theoretical_duration_s": round(
                                matched.expected_end_s - matched.start_s, 3
                            ),
                        },
                    }
                )
            continue

        if msg.startswith("Connected to EmStat"):
            _close_pending_gantry(rel_s)
            pending_emstat_start = (rel_s, current_job)
            continue

        m_cell = _SDL_CELL_SAVED_RE.match(msg)
        if m_cell is not None and pending_emstat_start is not None:
            assay = m_cell.group("assay").lower()
            cell_id = m_cell.group("cell")
            if cell_id == "2" or (cell_id == "1" and assay not in ("deposition", "impedance", "lpr")):
                pass
            if cell_id == "2":
                em_start, em_job = pending_emstat_start
                end_s = max(rel_s, em_start + 1.0)
                raw_events_by_job[em_job].append(
                    {
                        "op_name": f"emstat_{assay}",
                        "op_class": f"electrochem_{assay}",
                        "instrument": "potentiostat",
                        "unit_id": "EmStat_DualCell",
                        "start_s": em_start,
                        "end_s": end_s,
                        "duration_s": end_s - em_start,
                        "volume_ml": None,
                        "flow_rate_ml_min": None,
                        "is_robot_active": False,
                        "metadata": {"assay": assay, "cells": ["CELL1", "CELL2"]},
                    }
                )
                pending_emstat_start = None
            continue

        # Any other non-command planning/status message terminates an open gantry move
        if pending_gantry is not None and rel_s > pending_gantry[0]:
            _close_pending_gantry(rel_s)

    if pending_gantry is not None:
        _close_pending_gantry(parsed_lines[-1][0] - t0 + 1.0)

    intervals: list[OperationInterval] = []
    job_order = ["init_calibration"] + run_markers if "init_calibration" in raw_events_by_job else run_markers
    seen_jobs: set[str] = set()
    for jid in job_order:
        if jid in seen_jobs or jid not in raw_events_by_job:
            continue
        seen_jobs.add(jid)
        job_evs = sorted(
            raw_events_by_job[jid],
            key=lambda e: (float(e["start_s"]), float(e["end_s"])),
        )
        prev_end_s: float | None = None
        for idx, ev in enumerate(job_evs):
            wait_s = max(0.0, float(ev["start_s"]) - prev_end_s) if prev_end_s is not None else 0.0
            intervals.append(
                OperationInterval(
                    job_id=jid,
                    step_index=idx,
                    op_name=str(ev["op_name"]),
                    op_class=str(ev["op_class"]),
                    instrument=str(ev["instrument"]),
                    unit_id=str(ev["unit_id"]) if ev["unit_id"] is not None else None,
                    start_s=float(ev["start_s"]),
                    end_s=float(ev["end_s"]),
                    duration_s=float(ev["duration_s"]),
                    inter_step_wait_s=wait_s,
                    max_wait_s=None,
                    volume_ml=ev["volume_ml"],
                    temperature_c=None,
                    flow_rate_ml_min=ev["flow_rate_ml_min"],
                    is_robot_active=bool(ev["is_robot_active"]),
                    status="completed",
                    source_format="sdl_serial_log",
                    metadata=dict(ev["metadata"]),
                )
            )
            prev_end_s = max(prev_end_s or 0.0, float(ev["end_s"]))

    return ParsedOperationLog(
        name=resolved_name,
        source_format="sdl_serial_log",
        spdx_license="CC-BY-4.0",
        intervals=tuple(intervals),
        topology=None,
        metadata={
            "doi": "10.5281/zenodo.16901298",
            "line_count": len(parsed_lines),
            "run_count": len(run_markers),
            "completed_run_count": len(completed_runs),
        },
    )


# ---------------------------------------------------------------------------
# Format C: Argonne WEI (`AD-SDL/wei`) & A-Lab OS (`CederGroupHub/alabos`) Logs
# ---------------------------------------------------------------------------


def _parse_minimal_yaml(text: str) -> Any:
    """Stdlib fallback parser for block-indented WEI / alabos YAML workflow files."""
    try:
        import yaml  # type: ignore[import-untyped]

        return yaml.safe_load(text)
    except ImportError:
        pass

    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        return json.loads(stripped)

    def _scalar(val: str) -> Any:
        v = val.strip()
        if not v or v in ("null", "~", "None"):
            return None
        if v in ("true", "True"):
            return True
        if v in ("false", "False"):
            return False
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            return v[1:-1]
        try:
            return int(v)
        except ValueError:
            pass
        try:
            return float(v)
        except ValueError:
            return v

    raw_lines: list[tuple[int, str]] = []
    for ln in text.splitlines():
        clean = ln.split("#", 1)[0].rstrip()
        if not clean.strip():
            continue
        indent = len(clean) - len(clean.lstrip(" "))
        raw_lines.append((indent, clean.strip()))

    def _parse_block(pos: int, min_indent: int) -> tuple[Any, int]:
        if pos >= len(raw_lines):
            return {}, pos
        first_indent, first_content = raw_lines[pos]
        if first_indent < min_indent:
            return {}, pos
        if first_content.startswith("- ") or first_content == "-":
            items: list[Any] = []
            while pos < len(raw_lines):
                ind, content = raw_lines[pos]
                if ind < first_indent or not (content.startswith("- ") or content == "-"):
                    break
                if ind > first_indent:
                    break
                rest = content[1:].strip()
                pos += 1
                if not rest:
                    sub, pos = _parse_block(pos, ind + 1)
                    items.append(sub)
                elif ":" in rest:
                    k, v = rest.split(":", 1)
                    obj: dict[str, Any] = {}
                    if v.strip():
                        obj[k.strip()] = _scalar(v)
                    else:
                        sub, pos = _parse_block(pos, ind + 1)
                        obj[k.strip()] = sub
                    while pos < len(raw_lines) and raw_lines[pos][0] > ind:
                        sub_ind, sub_c = raw_lines[pos]
                        if sub_c.startswith("- "):
                            break
                        if ":" in sub_c:
                            sk, sv = sub_c.split(":", 1)
                            pos += 1
                            if sv.strip():
                                obj[sk.strip()] = _scalar(sv)
                            else:
                                sub_val, pos = _parse_block(pos, sub_ind + 1)
                                obj[sk.strip()] = sub_val
                        else:
                            pos += 1
                    items.append(obj)
                else:
                    items.append(_scalar(rest))
            return items, pos

        mapping: dict[str, Any] = {}
        while pos < len(raw_lines):
            ind, content = raw_lines[pos]
            if ind < first_indent or content.startswith("- "):
                break
            if ind > first_indent:
                pos += 1
                continue
            if ":" in content:
                k, v = content.split(":", 1)
                pos += 1
                if v.strip():
                    mapping[k.strip()] = _scalar(v)
                else:
                    sub, pos = _parse_block(pos, ind + 1)
                    mapping[k.strip()] = sub
            else:
                pos += 1
        return mapping, pos

    parsed, _ = _parse_block(0, 0)
    return parsed


def _is_wei_robot_step(module_name: str, action_name: str) -> bool:
    mod_l = module_name.lower()
    act_l = action_name.lower()
    if any(r in mod_l for r in ("pf400", "sciclops", "ur5", "ur3", "robot", "gantry", "arm")):
        return True
    if any(a in act_l for a in ("transfer", "move_plate", "pick_and_place", "powderdosing", "dosing")):
        return True
    return False


def parse_wei_alabos_log(
    source: Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path,
    *,
    log_name: str | None = None,
) -> ParsedOperationLog:
    """Parse Argonne `WEI` (`AD-SDL/wei`) or `A-Lab OS` (`CederGroupHub/alabos`) workflow logs."""
    resolved_name = log_name or "wei_workflow"
    if isinstance(source, Path) or (
        isinstance(source, str)
        and "\n" not in source
        and not source.lstrip().startswith(("{", "["))
        and Path(source).exists()
    ):
        path = Path(source)
        resolved_name = log_name or path.stem
        raw = _parse_minimal_yaml(path.read_text(encoding="utf-8"))
    elif isinstance(source, str):
        raw = _parse_minimal_yaml(source)
    else:
        raw = source

    workflows: list[tuple[str, Sequence[Mapping[str, Any]]]] = []
    dialect = "wei"
    if isinstance(raw, Mapping):
        wf_name = str(raw.get("name") or raw.get("workflow_id") or raw.get("experiment_id") or resolved_name)
        if "tasks" in raw and isinstance(raw["tasks"], Sequence):
            dialect = "alabos"
            workflows.append((wf_name, raw["tasks"]))
        elif "workflows" in raw and isinstance(raw["workflows"], Sequence):
            for idx, wf in enumerate(raw["workflows"]):
                if isinstance(wf, Mapping):
                    sub_name = str(wf.get("name") or wf.get("workflow_id") or f"{wf_name}_{idx}")
                    steps = wf.get("steps") or wf.get("flowdef") or wf.get("tasks") or []
                    if isinstance(steps, Sequence):
                        workflows.append((sub_name, steps))
        else:
            steps_seq = raw.get("steps") or raw.get("flowdef") or raw.get("history") or []
            if isinstance(steps_seq, Sequence):
                workflows.append((wf_name, steps_seq))
    elif isinstance(raw, Sequence):
        # Group list of task/step records by workflow_id / experiment_id if present
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for item in raw:
            if isinstance(item, Mapping):
                if "task_id" in item or "device" in item:
                    dialect = "alabos"
                jid = str(
                    item.get("workflow_id")
                    or item.get("experiment_id")
                    or item.get("sample_id")
                    or resolved_name
                )
                grouped[jid].append(item)
        for jid, items in grouped.items():
            workflows.append((jid, items))

    if not workflows:
        raise ValueError(f"No WEI/alabos workflow steps found in '{resolved_name}'.")

    # Find earliest epoch across all workflows to normalize relative seconds
    all_starts: list[float] = []
    for _, steps in workflows:
        for st in steps:
            if isinstance(st, Mapping):
                ts = _parse_timestamp_epoch(st.get("start_time") or st.get("started_at"))
                if ts is not None:
                    all_starts.append(ts)
    epoch0 = min(all_starts) if all_starts else 0.0

    intervals: list[OperationInterval] = []
    for job_id, steps in workflows:
        cursor_s = 0.0
        prev_end_s: float | None = None
        for idx, st in enumerate(steps):
            if not isinstance(st, Mapping):
                continue
            module = str(
                st.get("module")
                or st.get("device")
                or st.get("node")
                or "workcell_module"
            )
            action = str(
                st.get("action")
                or st.get("command")
                or st.get("type")
                or st.get("name")
                or f"step_{idx}"
            )
            step_name = str(st.get("name") or st.get("id") or st.get("task_id") or action)
            status = str(st.get("status") or "completed").lower()

            s_epoch = _parse_timestamp_epoch(st.get("start_time") or st.get("started_at"))
            e_epoch = _parse_timestamp_epoch(
                st.get("end_time") or st.get("completed_at") or st.get("finished_at")
            )
            explicit_dur = parse_duration_seconds(
                st.get("duration_s") or st.get("duration"), default_unit="s"
            )

            if s_epoch is not None and e_epoch is not None:
                start_s = max(0.0, s_epoch - epoch0)
                end_s = max(start_s + 1.0, e_epoch - epoch0)
            elif s_epoch is not None:
                start_s = max(0.0, s_epoch - epoch0)
                dur = max(1.0, explicit_dur or 30.0)
                end_s = start_s + dur
            else:
                start_s = cursor_s
                dur = max(1.0, explicit_dur or 30.0)
                end_s = start_s + dur

            dur_s = end_s - start_s
            wait_s = max(0.0, start_s - prev_end_s) if prev_end_s is not None else 0.0
            args_map = st.get("args") if isinstance(st.get("args"), Mapping) else {}
            max_wait_s = parse_duration_seconds(
                st.get("max_wait_s")
                or st.get("max_wait")
                or (args_map.get("max_wait_s") if isinstance(args_map, Mapping) else None),
                default_unit="s",
            )
            temp_c = parse_temperature_c(
                st.get("temperature")
                or (args_map.get("temperature") if isinstance(args_map, Mapping) else None)
                or (args_map.get("temp") if isinstance(args_map, Mapping) else None)
            )
            vol_ml = parse_volume_ml(
                st.get("volume")
                or (args_map.get("volume") if isinstance(args_map, Mapping) else None)
            )

            op_class = re.sub(r"[^a-z0-9_]+", "_", action.lower()).strip("_") or "wei_action"
            is_robot = _is_wei_robot_step(module, action)
            intervals.append(
                OperationInterval(
                    job_id=job_id,
                    step_index=idx,
                    op_name=step_name,
                    op_class="robot_transfer" if is_robot and "transfer" in op_class else op_class,
                    instrument=module,
                    unit_id=str(st.get("device_id") or module),
                    start_s=start_s,
                    end_s=end_s,
                    duration_s=dur_s,
                    inter_step_wait_s=wait_s,
                    max_wait_s=max_wait_s,
                    volume_ml=vol_ml,
                    temperature_c=temp_c,
                    flow_rate_ml_min=None,
                    is_robot_active=is_robot,
                    status=status,
                    source_format="wei_alabos",
                    metadata={"action": action, "dialect": dialect},
                )
            )
            cursor_s = end_s
            prev_end_s = max(prev_end_s or 0.0, end_s)

    return ParsedOperationLog(
        name=resolved_name,
        source_format="wei_alabos",
        spdx_license="MIT",
        intervals=tuple(intervals),
        topology=None,
        metadata={"dialect": dialect, "workflow_count": len(workflows)},
    )


# ---------------------------------------------------------------------------
# Format D: Brookhaven Bluesky `RunEngine` Event-Model JSONL Streams
# ---------------------------------------------------------------------------


def _unpack_bluesky_entry(entry: Any) -> tuple[str, dict[str, Any]] | None:
    """Normalize `{'name': ..., 'doc': ...}`, `[name, doc]`, or flat event-model dicts."""
    if isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[1], Mapping):
        return str(entry[0]).lower(), dict(entry[1])
    if not isinstance(entry, Mapping):
        return None
    if "name" in entry and isinstance(entry.get("doc"), Mapping):
        return str(entry["name"]).lower(), dict(entry["doc"])
    if "schema" in entry and isinstance(entry.get("data"), Mapping):
        return str(entry["schema"]).split("/")[0].lower(), dict(entry["data"])
    # Heuristic fallback for flat documents
    if "plan_name" in entry or "scan_id" in entry:
        return "start", dict(entry)
    if "data_keys" in entry and "run_start" in entry:
        return "descriptor", dict(entry)
    if "seq_num" in entry and "descriptor" in entry:
        return "event", dict(entry)
    if "exit_status" in entry and "run_start" in entry:
        return "stop", dict(entry)
    return None


def parse_bluesky_event_stream(
    source: Sequence[Any] | str | Path,
    *,
    log_name: str | None = None,
) -> ParsedOperationLog:
    """Parse Brookhaven `Bluesky` `RunEngine` (`BSD-3-Clause`) event-model JSONL streams.

    Reconstructs `start` -> `descriptor` -> `event` / `event_page` -> `stop` documents
    into timed motor-positioning (`bluesky_motor_move`) and detector-acquisition
    (`bluesky_acquisition`) intervals per scan run.
    """
    resolved_name = log_name or "bluesky_stream"
    raw_entries: list[Any] = []
    if isinstance(source, Path) or (
        isinstance(source, str) and "\n" not in source and Path(source).exists()
    ):
        path = Path(source)
        resolved_name = log_name or path.stem
        text = path.read_text(encoding="utf-8")
        for ln in text.splitlines():
            s = ln.strip()
            if s:
                raw_entries.append(json.loads(s))
    elif isinstance(source, str):
        stripped = source.strip()
        if stripped.startswith("[") and "\n" not in stripped:
            loaded = json.loads(stripped)
            raw_entries = loaded if isinstance(loaded, list) else [loaded]
        else:
            for ln in stripped.splitlines():
                s = ln.strip()
                if s:
                    raw_entries.append(json.loads(s))
    else:
        raw_entries = list(source)

    docs: list[tuple[str, dict[str, Any]]] = []
    for entry in raw_entries:
        unpacked = _unpack_bluesky_entry(entry)
        if unpacked is not None:
            docs.append(unpacked)

    if not docs:
        raise ValueError(f"No Bluesky RunEngine documents found in '{resolved_name}'.")

    starts: dict[str, dict[str, Any]] = {}
    descriptors: dict[str, dict[str, Any]] = {}
    events_by_run: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    stops: dict[str, dict[str, Any]] = {}
    all_times: list[float] = []

    for doc_name, doc in docs:
        t_val = _parse_timestamp_epoch(doc.get("time"))
        if t_val is not None:
            all_times.append(t_val)
        if doc_name == "start":
            uid = str(doc.get("uid") or f"run_{len(starts) + 1}")
            starts[uid] = doc
        elif doc_name == "descriptor":
            d_uid = str(doc.get("uid") or f"desc_{len(descriptors) + 1}")
            descriptors[d_uid] = doc
        elif doc_name == "event":
            d_uid = str(doc.get("descriptor") or "")
            desc = descriptors.get(d_uid, {})
            run_uid = str(desc.get("run_start") or next(iter(starts), "run_1"))
            events_by_run[run_uid].append((d_uid, doc))
            for ts_v in (doc.get("timestamps") or {}).values():
                tv = _parse_timestamp_epoch(ts_v)
                if tv is not None:
                    all_times.append(tv)
        elif doc_name == "event_page":
            d_uid = str(doc.get("descriptor") or "")
            desc = descriptors.get(d_uid, {})
            run_uid = str(desc.get("run_start") or next(iter(starts), "run_1"))
            seq_nums = doc.get("seq_num") or []
            times = doc.get("time") or []
            data_cols = doc.get("data") or {}
            ts_cols = doc.get("timestamps") or {}
            for i, seq_n in enumerate(seq_nums):
                ev_doc = {
                    "seq_num": seq_n,
                    "time": times[i] if i < len(times) else None,
                    "data": {k: v[i] for k, v in data_cols.items() if i < len(v)},
                    "timestamps": {k: v[i] for k, v in ts_cols.items() if i < len(v)},
                }
                events_by_run[run_uid].append((d_uid, ev_doc))
        elif doc_name == "stop":
            run_uid = str(doc.get("run_start") or next(iter(starts), "run_1"))
            stops[run_uid] = doc

    epoch0 = min(all_times) if all_times else 0.0
    intervals: list[OperationInterval] = []

    for run_uid, start_doc in starts.items():
        scan_id = start_doc.get("scan_id", 1)
        plan_name = str(start_doc.get("plan_name") or "scan")
        job_id = f"{plan_name}_{scan_id}_{run_uid[:8]}"
        motors = [str(m) for m in (start_doc.get("motors") or [])]
        detectors = [str(d) for d in (start_doc.get("detectors") or [])]
        motor_inst = motors[0] if motors else "beamline_stage"
        det_inst = detectors[0] if detectors else "beamline_detector"

        stop_doc = stops.get(run_uid, {})
        exit_status = str(stop_doc.get("exit_status") or "success")
        op_status = "completed" if exit_status == "success" else exit_status

        run_start_s = max(0.0, (_parse_timestamp_epoch(start_doc.get("time")) or epoch0) - epoch0)
        cursor_s = run_start_s
        step_idx = 0

        run_events = events_by_run.get(run_uid, [])
        for d_uid, ev in run_events:
            desc = descriptors.get(d_uid, {})
            stream_name = str(desc.get("name") or "primary")
            ev_time = max(0.0, (_parse_timestamp_epoch(ev.get("time")) or (epoch0 + cursor_s + 1.0)) - epoch0)
            ts_map: dict[str, float] = {}
            for k, v in (ev.get("timestamps") or {}).items():
                parsed_t = _parse_timestamp_epoch(v)
                if parsed_t is not None:
                    ts_map[str(k)] = max(0.0, parsed_t - epoch0)

            motor_ts_vals = [
                t for sig, t in ts_map.items()
                if any(sig == m or sig.startswith(f"{m}_") for m in motors)
            ]
            det_ts_vals = [
                t for sig, t in ts_map.items()
                if any(sig == d or sig.startswith(f"{d}_") for d in detectors)
            ]

            if motors and stream_name == "primary":
                motor_end_s = max(motor_ts_vals) if motor_ts_vals else (cursor_s + max(0.2, 0.4 * (ev_time - cursor_s)))
                motor_start_s = min(cursor_s, motor_end_s)
                if motor_end_s - motor_start_s >= 1e-3:
                    intervals.append(
                        OperationInterval(
                            job_id=job_id,
                            step_index=step_idx,
                            op_name=f"move_{motor_inst}_pt{ev.get('seq_num', step_idx + 1)}",
                            op_class="bluesky_motor_move",
                            instrument=motor_inst,
                            unit_id=motor_inst,
                            start_s=motor_start_s,
                            end_s=motor_end_s,
                            duration_s=motor_end_s - motor_start_s,
                            inter_step_wait_s=max(0.0, motor_start_s - cursor_s),
                            is_robot_active=True,
                            status=op_status,
                            source_format="bluesky_event_stream",
                            metadata={
                                "stream": stream_name,
                                "seq_num": ev.get("seq_num"),
                                "setpoint": (ev.get("data") or {}).get(motor_inst),
                            },
                        )
                    )
                    step_idx += 1
                    cursor_s = motor_end_s

            acq_end_s = max([ev_time, *det_ts_vals]) if det_ts_vals else ev_time
            acq_start_s = cursor_s if acq_end_s > cursor_s else max(0.0, acq_end_s - 0.5)
            acq_dur_s = max(0.05, acq_end_s - acq_start_s)
            intervals.append(
                OperationInterval(
                    job_id=job_id,
                    step_index=step_idx,
                    op_name=f"acquire_{stream_name}_pt{ev.get('seq_num', step_idx + 1)}",
                    op_class="bluesky_acquisition",
                    instrument=det_inst,
                    unit_id=det_inst,
                    start_s=acq_start_s,
                    end_s=acq_start_s + acq_dur_s,
                    duration_s=acq_dur_s,
                    inter_step_wait_s=max(0.0, acq_start_s - cursor_s),
                    is_robot_active=False,
                    status=op_status,
                    source_format="bluesky_event_stream",
                    metadata={"stream": stream_name, "seq_num": ev.get("seq_num")},
                )
            )
            step_idx += 1
            cursor_s = acq_start_s + acq_dur_s

    return ParsedOperationLog(
        name=resolved_name,
        source_format="bluesky_event_stream",
        spdx_license="BSD-3-Clause",
        intervals=tuple(intervals),
        topology=None,
        metadata={
            "run_count": len(starts),
            "descriptor_count": len(descriptors),
            "stop_count": len(stops),
        },
    )


# ---------------------------------------------------------------------------
# Auto-Detection Dispatcher
# ---------------------------------------------------------------------------


def parse_workcell_log(
    path: str | Path,
    *,
    fmt: str = "auto",
    topology_path: str | Path | None = None,
) -> ParsedOperationLog:
    """Auto-detect format and parse a workcell operation log file."""
    target = Path(path)
    topo = parse_chemputer_graph(topology_path) if topology_path is not None else None
    norm_fmt = fmt.lower().strip()

    if norm_fmt == "auto":
        suffix = target.suffix.lower()
        if suffix == ".xdl":
            norm_fmt = "chemputer_xdl"
        elif suffix in (".yaml", ".yml"):
            norm_fmt = "wei_alabos"
        elif suffix == ".jsonl":
            norm_fmt = "bluesky"
        else:
            sample = target.read_text(encoding="utf-8", errors="replace")[:2048].lstrip()
            if sample.startswith("<"):
                norm_fmt = "chemputer_xdl"
            elif _SDL_LINE_RE.match(sample.splitlines()[0] if sample.splitlines() else ""):
                norm_fmt = "sdl_serial"
            elif sample.startswith("{") and ("\n{" in sample or '"doc"' in sample or '"plan_name"' in sample):
                first_line = sample.splitlines()[0]
                try:
                    first_obj = json.loads(first_line)
                    if isinstance(first_obj, Mapping) and (
                        ("name" in first_obj and "doc" in first_obj)
                        or "plan_name" in first_obj
                    ):
                        norm_fmt = "bluesky"
                    else:
                        norm_fmt = "wei_alabos"
                except json.JSONDecodeError:
                    norm_fmt = "wei_alabos"
            else:
                norm_fmt = "wei_alabos"

    if norm_fmt in ("chemputer_xdl", "xdl"):
        return parse_chemputer_xdl(target, topology=topo)
    if norm_fmt in ("sdl_serial", "sdl_serial_log", "sdl"):
        return parse_sdl_serial_log(target)
    if norm_fmt in ("wei_alabos", "wei", "alabos"):
        return parse_wei_alabos_log(target)
    if norm_fmt in ("bluesky", "bluesky_event_stream"):
        return parse_bluesky_event_stream(target)
    raise ValueError(f"Unsupported workcell log format: {fmt!r}.")


# ---------------------------------------------------------------------------
# Telemetry Analytics & Empirical Distributions
# ---------------------------------------------------------------------------


def summarize_operation_log(
    log: ParsedOperationLog,
    *,
    default_max_wait_s: float | None = None,
    max_wait_by_op_class: Mapping[str, float] | None = None,
) -> OperationLogSummary:
    """Compute machine occupancy, empirical duration quantiles, wait lags, and robot duty cycle."""
    if not log.intervals:
        return OperationLogSummary(
            log_name=log.name,
            source_format=log.source_format,
            spdx_license=log.spdx_license,
            total_intervals=0,
            job_count=0,
            horizon_s=0.0,
            machine_occupancy_s={},
            machine_cumulative_work_s={},
            machine_peak_concurrency={},
            machine_utilization={},
            duration_stats_by_class={},
            inter_step_wait_stats_s={"count": 0.0, "mean_s": 0.0, "p50_s": 0.0, "p95_s": 0.0, "max_s": 0.0},
            max_wait_violations=(),
            robot_active_s=0.0,
            robot_active_duty_cycle=0.0,
        )

    min_start = min(iv.start_s for iv in log.intervals)
    max_end = max(iv.end_s for iv in log.intervals)
    horizon_s = max(0.0, max_end - min_start)
    jobs: set[str] = {iv.job_id for iv in log.intervals}

    spans_by_inst: dict[str, list[tuple[float, float]]] = defaultdict(list)
    cum_work_by_inst: dict[str, float] = defaultdict(float)
    durs_by_class: dict[str, list[float]] = defaultdict(list)
    robot_spans: list[tuple[float, float]] = []
    inter_waits: list[float] = []
    violations: list[DeadlineViolationRecord] = []

    for iv in log.intervals:
        spans_by_inst[iv.instrument].append((iv.start_s, iv.end_s))
        cum_work_by_inst[iv.instrument] += iv.duration_s
        durs_by_class[iv.op_class].append(iv.duration_s)
        if iv.is_robot_active:
            robot_spans.append((iv.start_s, iv.end_s))
        if iv.step_index > 0:
            inter_waits.append(iv.inter_step_wait_s)

        eff_max_wait = iv.max_wait_s
        if eff_max_wait is None and max_wait_by_op_class is not None:
            eff_max_wait = max_wait_by_op_class.get(iv.op_class)
        if eff_max_wait is None:
            eff_max_wait = default_max_wait_s
        if iv.step_index > 0 and eff_max_wait is not None and iv.inter_step_wait_s > eff_max_wait + 1e-9:
            violations.append(
                DeadlineViolationRecord(
                    job_id=iv.job_id,
                    step_index=iv.step_index,
                    op_name=iv.op_name,
                    observed_wait_s=iv.inter_step_wait_s,
                    max_wait_s=eff_max_wait,
                    excess_s=iv.inter_step_wait_s - eff_max_wait,
                )
            )

    occ_by_inst: dict[str, float] = {}
    peak_by_inst: dict[str, int] = {}
    util_by_inst: dict[str, float] = {}
    topo_caps = log.topology.capacities_by_pool(active_pools_only=False) if log.topology else {}
    for inst in sorted(spans_by_inst):
        spans = spans_by_inst[inst]
        occ_by_inst[inst] = _merged_span_duration(spans)
        peak = _peak_concurrency(spans)
        peak_by_inst[inst] = max(1, peak)
        cap = max(peak_by_inst[inst], topo_caps.get(inst, 1))
        util_by_inst[inst] = (
            min(1.0, cum_work_by_inst[inst] / (horizon_s * cap)) if horizon_s > 0 else 0.0
        )

    dur_stats: dict[str, DurationDistributionStats] = {}
    for op_cls in sorted(durs_by_class):
        s_vals = sorted(durs_by_class[op_cls])
        dur_stats[op_cls] = DurationDistributionStats(
            op_class=op_cls,
            count=len(s_vals),
            mean_s=sum(s_vals) / len(s_vals),
            p50_s=_quantile(s_vals, 0.50),
            p95_s=_quantile(s_vals, 0.95),
            min_s=s_vals[0],
            max_s=s_vals[-1],
        )

    s_waits = sorted(inter_waits)
    wait_stats = {
        "count": float(len(s_waits)),
        "mean_s": (sum(s_waits) / len(s_waits)) if s_waits else 0.0,
        "p50_s": _quantile(s_waits, 0.50),
        "p95_s": _quantile(s_waits, 0.95),
        "max_s": s_waits[-1] if s_waits else 0.0,
    }

    robot_active_s = _merged_span_duration(robot_spans)
    duty_cycle = min(1.0, robot_active_s / horizon_s) if horizon_s > 0 else 0.0

    return OperationLogSummary(
        log_name=log.name,
        source_format=log.source_format,
        spdx_license=log.spdx_license,
        total_intervals=len(log.intervals),
        job_count=len(jobs),
        horizon_s=horizon_s,
        machine_occupancy_s=occ_by_inst,
        machine_cumulative_work_s=dict(cum_work_by_inst),
        machine_peak_concurrency=peak_by_inst,
        machine_utilization=util_by_inst,
        duration_stats_by_class=dur_stats,
        inter_step_wait_stats_s=wait_stats,
        max_wait_violations=tuple(violations),
        robot_active_s=robot_active_s,
        robot_active_duty_cycle=duty_cycle,
    )


# ---------------------------------------------------------------------------
# Compiler to `labshift` Scheduling Problem Instances & Empirical Schedules
# ---------------------------------------------------------------------------


def to_labshift_instance(
    logs: ParsedOperationLog | Sequence[ParsedOperationLog],
    *,
    instance_name: str | None = None,
    time_quantum_s: float = 1.0,
    topology: WorkcellTopology | None = None,
    capacity_overrides: Mapping[str, int] | None = None,
    default_max_wait_ticks: int | None = None,
    preserve_releases: bool = False,
    deadline_slack_factor: float | None = None,
    max_jobs: int | None = None,
    collapse_concurrent_job_ops: bool = True,
) -> Instance:
    """Compile one or more parsed workcell operation logs into a valid `labshift` `Instance`.

    Args:
        logs: Single `ParsedOperationLog` or sequence of logs to combine into a workload.
        instance_name: Name for the resulting `Instance`.
        time_quantum_s: Seconds per integer scheduling tick (e.g. `1.0` for 1s, `60.0` for 1m).
        topology: Optional `WorkcellTopology` providing hardware pool capacities and hop distances.
        capacity_overrides: Explicit instrument pool capacities overriding inferred defaults.
        default_max_wait_ticks: Optional maximum inter-step wait window (in ticks) applied to steps.
        preserve_releases: Whether to keep empirical job start offsets as `Job.release`.
        deadline_slack_factor: If set (e.g. `1.5`), sets each `Job.deadline` to
            `release + ceil(deadline_slack_factor * sum_job_durations)`.
        max_jobs: Optional cap on number of jobs compiled (useful for sub-campaign slices).
        collapse_concurrent_job_ops: Merge identical-instrument simultaneous strokes within the
            same job (e.g. parallel multi-syringe withdrawals in `LOG_Campaign1.txt`) into a
            sequentializable multi-channel block when needed so every `Job` satisfies chain
            precedence while preserving empirical durations.
    """
    if time_quantum_s <= 0 or not math.isfinite(time_quantum_s):
        raise ValueError(f"time_quantum_s must be positive and finite, got {time_quantum_s!r}.")

    log_list = [logs] if isinstance(logs, ParsedOperationLog) else list(logs)
    if not log_list:
        raise ValueError("At least one ParsedOperationLog is required.")

    eff_topo = topology
    if eff_topo is None:
        for lg in log_list:
            if lg.topology is not None:
                eff_topo = lg.topology
                break

    grouped_jobs: list[tuple[str, str, list[OperationInterval]]] = []
    seen_job_ids: set[str] = set()
    for lg in log_list:
        by_job: dict[str, list[OperationInterval]] = defaultdict(list)
        job_seq: list[str] = []
        for iv in lg.intervals:
            if iv.job_id not in by_job:
                job_seq.append(iv.job_id)
            by_job[iv.job_id].append(iv)
        for jid in job_seq:
            unique_id = jid if jid not in seen_job_ids else f"{lg.name}_{jid}"
            suffix = 2
            while unique_id in seen_job_ids:
                unique_id = f"{lg.name}_{jid}_{suffix}"
                suffix += 1
            seen_job_ids.add(unique_id)
            grouped_jobs.append((unique_id, lg.source_format, by_job[jid]))

    if max_jobs is not None:
        grouped_jobs = grouped_jobs[:max_jobs]

    if not grouped_jobs:
        raise ValueError("Parsed logs contain zero operations to compile.")

    spans_by_inst: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for _, _, ivs in grouped_jobs:
        for iv in ivs:
            spans_by_inst[iv.instrument].append((iv.start_s, iv.end_s))

    topo_caps = eff_topo.capacities_by_pool(active_pools_only=False) if eff_topo else {}
    capacities: dict[str, int] = {}
    for inst, spans in spans_by_inst.items():
        if collapse_concurrent_job_ops:
            # Under chain jobs, 1 unit or topology pool capacity suffices; keep multi-unit pools
            capacities[inst] = max(1, topo_caps.get(inst, 1))
        else:
            capacities[inst] = max(1, _peak_concurrency(spans), topo_caps.get(inst, 1))

    if capacity_overrides:
        for inst, cap in capacity_overrides.items():
            capacities[inst] = max(1, int(cap))

    global_min_start = min(iv.start_s for _, _, ivs in grouped_jobs for iv in ivs)
    built_jobs: list[Job] = []

    for job_id, src_fmt, raw_ivs in grouped_jobs:
        sorted_ivs = sorted(raw_ivs, key=lambda item: (item.start_s, item.step_index))
        effective_ivs: list[OperationInterval] = []
        if collapse_concurrent_job_ops and len(sorted_ivs) > 1:
            for iv in sorted_ivs:
                if (
                    effective_ivs
                    and effective_ivs[-1].instrument == iv.instrument
                    and effective_ivs[-1].op_class == iv.op_class
                    and abs(iv.start_s - effective_ivs[-1].start_s) <= 1e-6
                ):
                    prev = effective_ivs[-1]
                    merged_end = max(prev.end_s, iv.end_s)
                    effective_ivs[-1] = OperationInterval(
                        job_id=prev.job_id,
                        step_index=prev.step_index,
                        op_name=f"{prev.op_name}_parallel",
                        op_class=prev.op_class,
                        instrument=prev.instrument,
                        unit_id=prev.unit_id,
                        start_s=prev.start_s,
                        end_s=merged_end,
                        duration_s=merged_end - prev.start_s,
                        inter_step_wait_s=prev.inter_step_wait_s,
                        max_wait_s=prev.max_wait_s or iv.max_wait_s,
                        volume_ml=(prev.volume_ml or 0.0) + (iv.volume_ml or 0.0)
                        if (prev.volume_ml is not None or iv.volume_ml is not None)
                        else None,
                        temperature_c=prev.temperature_c,
                        flow_rate_ml_min=prev.flow_rate_ml_min,
                        is_robot_active=prev.is_robot_active or iv.is_robot_active,
                        status=prev.status,
                        source_format=prev.source_format,
                    )
                else:
                    effective_ivs.append(iv)
        else:
            effective_ivs = sorted_ivs

        ops: list[Operation] = []
        for k, iv in enumerate(effective_ivs):
            dur_ticks = max(1, int(round(iv.duration_s / time_quantum_s)))
            max_w_ticks: int | None = None
            if k > 0:
                if iv.max_wait_s is not None:
                    max_w_ticks = max(0, int(math.ceil(iv.max_wait_s / time_quantum_s)))
                elif default_max_wait_ticks is not None:
                    max_w_ticks = max(0, int(default_max_wait_ticks))
            ops.append(
                Operation(
                    name=iv.op_name,
                    instrument=iv.instrument,
                    duration=dur_ticks,
                    min_wait=0,
                    max_wait=max_w_ticks,
                    transfer_time=0,
                    setup_tag=iv.op_class,
                )
            )

        rel_ticks = (
            max(0, int(round((effective_ivs[0].start_s - global_min_start) / time_quantum_s)))
            if preserve_releases
            else 0
        )
        deadline_ticks: int | None = None
        if deadline_slack_factor is not None:
            chain_ticks = sum(op.duration for op in ops)
            deadline_ticks = rel_ticks + max(
                chain_ticks, int(math.ceil(deadline_slack_factor * chain_ticks))
            )

        built_jobs.append(
            Job(
                job_id=job_id,
                ops=tuple(ops),
                release=rel_ticks,
                deadline=deadline_ticks,
                assay_tag=src_fmt,
            )
        )

    # Derive fluidic/transport transit_matrix from WorkcellTopology if available
    transit_matrix: dict[str, dict[str, int]] | None = None
    if eff_topo is not None and eff_topo.links:
        pool_rep_node: dict[str, str] = {}
        for node in eff_topo.nodes:
            pool_rep_node.setdefault(node.instrument_pool, node.node_id)
        t_mat: dict[str, dict[str, int]] = {}
        for src_pool in capacities:
            row: dict[str, int] = {}
            src_node = pool_rep_node.get(src_pool)
            for dst_pool in capacities:
                if src_pool == dst_pool:
                    row[dst_pool] = 0
                    continue
                dst_node = pool_rep_node.get(dst_pool)
                hops = (
                    eff_topo.shortest_hop_distance(src_node, dst_node)
                    if src_node and dst_node
                    else None
                )
                if hops is not None and hops > 0:
                    # 3 seconds fluidic routing per valve/pump hop quantized to ticks
                    row[dst_pool] = max(0, int(round((hops * 3.0) / time_quantum_s)))
                else:
                    row[dst_pool] = 0
            if any(v > 0 for v in row.values()):
                t_mat[src_pool] = row
        if t_mat:
            transit_matrix = t_mat

    resolved_inst_name = instance_name or (
        log_list[0].name if len(log_list) == 1 else f"workcell_workload_{len(log_list)}logs"
    )
    return Instance(
        name=resolved_inst_name,
        preset="workcell_log",
        capacities=capacities,
        jobs=tuple(built_jobs),
        transit_matrix=transit_matrix,
        blocking_handoff=False,
    )


def build_empirical_schedule_trace(
    log: ParsedOperationLog,
    instance: Instance,
    *,
    time_quantum_s: float = 1.0,
) -> Schedule:
    """Project a `ParsedOperationLog`'s empirical timestamps onto an `Instance` `Schedule`."""
    by_job: dict[str, list[OperationInterval]] = defaultdict(list)
    for iv in log.intervals:
        by_job[iv.job_id].append(iv)

    min_start = min((iv.start_s for iv in log.intervals), default=0.0)
    sched_ops: list[ScheduledOp] = []
    for job in instance.jobs:
        raw_ivs = sorted(
            by_job.get(job.job_id, []), key=lambda item: (item.start_s, item.step_index)
        )
        cursor_tick = job.release
        for idx, op in enumerate(job.ops):
            if idx < len(raw_ivs):
                obs_tick = max(
                    cursor_tick,
                    int(round((raw_ivs[idx].start_s - min_start) / time_quantum_s)),
                )
            else:
                obs_tick = cursor_tick
            end_tick = obs_tick + op.duration
            sched_ops.append(
                ScheduledOp(
                    job_id=job.job_id,
                    op_index=idx,
                    name=op.name,
                    instrument=op.instrument,
                    start=obs_tick,
                    end=end_tick,
                )
            )
            cursor_tick = end_tick

    return Schedule(
        instance_name=instance.name,
        solver="empirical_log",
        ops=tuple(sched_ops),
        status="EMPIRICAL",
        solve_time_s=0.0,
    )


def benchmark_log_instance(
    instance: Instance,
    *,
    solvers: Sequence[str] = ("greedy", "greedy_repair", "lns"),
    time_limit_s: float = 2.0,
    seed: int = 0,
) -> list[BenchRow]:
    """Run `labshift` schedulers on a compiled workcell-log `Instance` and verify feasibility."""
    rows: list[BenchRow] = []
    for solver_name in solvers:
        sched = solve_instance(
            instance,
            solver=solver_name,
            time_limit=time_limit_s,
            num_workers=2,
            seed=seed,
        )
        chk = check_schedule(instance, sched)
        metrics = compute_metrics(instance, sched, check=chk)
        rows.append(
            BenchRow(
                instance_name=instance.name,
                preset=instance.preset or "workcell_log",
                solver=solver_name,
                status=sched.status,
                metrics=metrics,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Command-Line Interface (`python -m labshift.operation_log_pipeline`)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for parsing, summarizing, compiling, and benchmarking workcell logs."""
    parser = argparse.ArgumentParser(
        prog="python -m labshift.operation_log_pipeline",
        description="Parse modular workcell, Chemputer XDL, SDL serial, WEI, and Bluesky logs.",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more operation-log files (.xdl, .txt, .yaml, .json, .jsonl).",
    )
    parser.add_argument(
        "--format",
        default="auto",
        choices=("auto", "chemputer_xdl", "sdl_serial", "wei_alabos", "bluesky"),
        help="Input log format (default: auto-detect).",
    )
    parser.add_argument(
        "--graph",
        default=None,
        help="Optional Chemputer hardware topology Graph_*.json file.",
    )
    parser.add_argument(
        "--time-quantum-s",
        type=float,
        default=60.0,
        help="Seconds per integer scheduling tick when compiling to Instance (default: 60.0).",
    )
    parser.add_argument(
        "--max-wait-s",
        type=float,
        default=None,
        help="Optional max inter-step wait threshold in seconds for deadline-violation audit.",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Optional cap on number of jobs compiled into the labshift Instance.",
    )
    parser.add_argument(
        "--compile-instance",
        default=None,
        help="Optional output path to save the compiled labshift Instance JSON.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run labshift schedulers on the compiled Instance.",
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        default=["greedy", "greedy_repair", "lns"],
        help="Solvers to evaluate when --benchmark is enabled.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON summary to stdout.",
    )
    args = parser.parse_args(argv)

    parsed_logs = [
        parse_workcell_log(p, fmt=args.format, topology_path=args.graph)
        for p in args.input
    ]
    summaries = [
        summarize_operation_log(lg, default_max_wait_s=args.max_wait_s)
        for lg in parsed_logs
    ]

    topo = parse_chemputer_graph(args.graph) if args.graph else None
    instance = to_labshift_instance(
        parsed_logs,
        time_quantum_s=args.time_quantum_s,
        topology=topo,
        max_jobs=args.max_jobs,
    )
    if args.compile_instance:
        instance.save_json(args.compile_instance)

    bench_rows: list[BenchRow] = []
    if args.benchmark:
        bench_rows = benchmark_log_instance(instance, solvers=args.solvers)

    if args.json:
        payload = {
            "summaries": [s.to_dict() for s in summaries],
            "compiled_instance": {
                "name": instance.name,
                "job_count": len(instance.jobs),
                "total_operations": instance.total_operations,
                "capacities": dict(instance.capacities),
            },
            "benchmark": [r.to_dict() for r in bench_rows],
        }
        print(json.dumps(payload, indent=2))
    else:
        for s in summaries:
            print(
                f"[{s.source_format}] {s.log_name} ({s.spdx_license}): "
                f"jobs={s.job_count}, intervals={s.total_intervals}, "
                f"horizon={s.horizon_s:.1f}s, duty_cycle={s.robot_active_duty_cycle:.3f}, "
                f"max_wait_violations={len(s.max_wait_violations)}"
            )
        print(
            f"Compiled Instance '{instance.name}': "
            f"{len(instance.jobs)} jobs, {instance.total_operations} ops, "
            f"capacities={instance.capacities}"
        )
        if bench_rows:
            print(format_benchmark_table(bench_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
