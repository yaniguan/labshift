"""Multi-instrument workcell & XDL precedence DAG compiler, LLM SOP parser, and formal DBM verifier.

Implements canonical ``autolab-protocol-dag/v1`` fork-join protocol precedence DAGs for ``labshift``:
1. ``ProtocolPrecedenceDAG``: Compiles multi-vessel Chemputer XDL procedures (``<Async>``/``<Await>``,
   ``<Transfer>``/``<Separate>`` join/split nodes, ``<Repeat>`` loop unrolling, hardware topology
   graphs), Argonne WEI workcell workflows, and ``labshift`` instances into ``RAW``/``WAR``/``WAW``
   precedence DAGs with transitive reduction and critical-path lower bounds (``critical_path_s``).
2. ``WorkcellLLMProtocolCompiler``: Pluggable OpenAI/Gemini/Anthropic JSON-schema client plus
   offline discourse/clause SOP parser and CEGAR verifier-feedback repair loop, rejecting vague
   durations (e.g., ``"incubate for a while"``) fail-closed.
3. ``FormalTemporalDAGVerifier``: Deterministic resource/deadline rules, topological rank acyclicity
   certificate (``tau(u) < tau(v)``), Bernstein resource-race freedom, and Difference-Bound Matrix
   (DBM) / Bellman-Ford potential verification emitting either a machine-checkable timestamp witness
   or a minimal negative-cycle certificate (``DeadlineCycleCertificate``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from labshift.checker import CheckResult, check_schedule
from labshift.greedy import _PoolTracker, solve_greedy_repair
from labshift.metrics import Metrics, compute_metrics
from labshift.models import BASELINE_INSTRUMENTS, Instance, Job, Operation, Schedule, ScheduledOp


def _resolve_llm_model(model: "str | None") -> str:
    """Return the explicit model name, else ``$LLM_MODEL``; no vendor model is assumed."""
    resolved = model or os.environ.get("LLM_MODEL")
    if not resolved:
        raise ValueError(
            "No LLM model configured: pass model=... or set the LLM_MODEL environment variable."
        )
    return resolved


SCHEMA_VERSION = "autolab-protocol-dag/v1"
_ORIGIN_VERTEX = "__origin__"
_EPS = 1e-9

VALID_HAZARDS: frozenset[str] = frozenset(
    {
        "RAW",
        "WAR",
        "WAW",
        "EXPLICIT",
        "SYNC_JOIN",
        "JOB_CHAIN",
        "LOOP_ORDER",
        "PORT_SERIAL",
        "TEMPORAL",
    }
)

_TIME_UNIT_TO_SECONDS: dict[str, float] = {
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

_VOLUME_UNIT_TO_NL: dict[str, float] = {
    "nl": 1.0,
    "ul": 1_000.0,
    "μl": 1_000.0,
    "µl": 1_000.0,
    "ml": 1_000_000.0,
    "l": 1_000_000_000.0,
}

_VAGUE_DURATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfor\s+a\s+while\b", re.IGNORECASE),
    re.compile(r"\bbriefly\b", re.IGNORECASE),
    re.compile(r"\bsome\s+time\b", re.IGNORECASE),
    re.compile(r"\ba\s+few\s+(?:seconds|secs|minutes|mins|hours|hrs)\b", re.IGNORECASE),
    re.compile(r"\bseveral\s+(?:seconds|secs|minutes|mins|hours|hrs)\b", re.IGNORECASE),
    re.compile(r"\buntil\s+ready\b", re.IGNORECASE),
    re.compile(r"\bas\s+needed\b", re.IGNORECASE),
    re.compile(r"\ba\s+short\s+time\b", re.IGNORECASE),
    re.compile(r"\ba\s+moment\b", re.IGNORECASE),
    re.compile(r"\ba\s+splash\s+of\b", re.IGNORECASE),
    re.compile(r"\bsome\s+amount\s+of\b", re.IGNORECASE),
)


class ProtocolDAGError(ValueError):
    """Base error for malformed or unverifiable protocol precedence DAGs."""


class CyclicProtocolDAGError(ProtocolDAGError):
    """Raised when a protocol precedence graph contains a directed cycle."""


class VagueSOPParameterError(ProtocolDAGError):
    """Raised when a non-standard SOP contains ambiguous/unquantified durations or quantities."""


def _clean_float(val: Any, field_name: str, *, min_value: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"'{field_name}' must be a finite real number, got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"'{field_name}' must be finite, got {val!r}.")
    if min_value is not None and fval < min_value - _EPS:
        raise ValueError(f"'{field_name}' must be >= {min_value}, got {fval}.")
    if abs(fval) <= _EPS:
        return 0.0
    return round(fval, 6)


def _clean_nonempty_str(val: Any, field_name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"'{field_name}' must be a non-empty string, got {val!r}.")
    return val.strip()


def parse_duration_seconds(raw: Any, *, default_s: float | None = None) -> float:
    """Parse XDL / SOP duration expressions (e.g. ``'30 min'``, ``'120s'``, ``'1.5 h'``) to seconds."""
    if raw is None:
        if default_s is not None:
            return default_s
        raise ValueError("Missing duration value.")
    if not isinstance(raw, bool) and isinstance(raw, (int, float)):
        return _clean_float(raw, "duration_s", min_value=0.0)
    text = str(raw).strip()
    if not text:
        if default_s is not None:
            return default_s
        raise ValueError("Empty duration string.")
    for pat in _VAGUE_DURATION_PATTERNS:
        if pat.search(text):
            raise VagueSOPParameterError(f"Vague/unquantified duration expression: {text!r}.")
    low = text.lower()
    if low in ("overnight", "o/n"):
        return 43200.0
    if low in ("instant", "immediately", "0", "0s"):
        return 0.0
    match = re.fullmatch(
        r"([+-]?\d+(?:\.\d+)?)\s*([a-zA-Z]+)?",
        text,
    )
    if match is None:
        raise ValueError(f"Cannot parse duration expression {text!r}.")
    val = float(match.group(1))
    if val < 0:
        raise ValueError(f"Negative duration is not allowed: {text!r}.")
    unit = (match.group(2) or "s").lower()
    factor = _TIME_UNIT_TO_SECONDS.get(unit)
    if factor is None:
        raise ValueError(f"Unsupported time unit {unit!r} in {text!r}.")
    return round(val * factor, 6)


def parse_volume_nl(raw: Any, *, default_nl: int = 0) -> int:
    """Parse volume strings (e.g. ``'15 mL'``, ``'200 uL'``, ``'50 μL'``) into integer nanoliters."""
    if raw is None:
        return default_nl
    if not isinstance(raw, bool) and isinstance(raw, (int, float)):
        return int(round(float(raw)))
    text = str(raw).strip()
    if not text:
        return default_nl
    for pat in _VAGUE_DURATION_PATTERNS:
        if pat.search(text):
            raise VagueSOPParameterError(f"Vague/unquantified volume expression: {text!r}.")
    match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(nl|ul|μl|µl|ml|l)\b", text, re.IGNORECASE)
    if match is None:
        num_match = re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text)
        if num_match is not None:
            return int(round(float(text) * 1_000_000.0))
        return default_nl
    val = float(match.group(1))
    unit = match.group(2).lower()
    factor = _VOLUME_UNIT_TO_NL[unit]
    return int(round(val * factor))


def parse_temperature_c(raw: Any) -> float | None:
    """Parse XDL / SOP temperature strings (``'37C'``, ``'25 °C'``, ``'RT'``, ``'on ice'``)."""
    if raw is None:
        return None
    if not isinstance(raw, bool) and isinstance(raw, (int, float)):
        return round(float(raw), 3)
    text = str(raw).strip()
    if not text:
        return None
    low = text.lower()
    if low in ("rt", "room temperature", "room temp", "ambient"):
        return 25.0
    if low in ("on ice", "ice", "ice-cold", "ice bath"):
        return 4.0
    if low == "reflux":
        return 80.0
    match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*°?\s*c?\b", low)
    if match is not None:
        return round(float(match.group(1)), 3)
    return None


@dataclass(frozen=True)
class DAGNode:
    """Single protocol operation node in an ``autolab-protocol-dag/v1`` DAG."""

    node_id: str
    op: str
    instrument: str
    duration_s: float
    reads_resources: tuple[str, ...] = ()
    writes_resources: tuple[str, ...] = ()
    volume_deltas_nl: dict[str, int] = field(default_factory=dict)
    release_s: float = 0.0
    deadline_s: float | None = None
    setup_tag: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", _clean_nonempty_str(self.node_id, "node_id"))
        object.__setattr__(self, "op", _clean_nonempty_str(self.op, "op"))
        object.__setattr__(self, "instrument", _clean_nonempty_str(self.instrument, "instrument"))
        if isinstance(self.duration_s, bool) or not isinstance(self.duration_s, (int, float)):
            raise TypeError(f"'duration_s' must be numeric, got {self.duration_s!r}.")
        dur_f = float(self.duration_s)
        if not math.isfinite(dur_f):
            raise ValueError(f"'duration_s' must be finite, got {self.duration_s!r}.")
        object.__setattr__(self, "duration_s", round(dur_f, 6))

        reads = tuple(sorted({str(r).strip() for r in self.reads_resources if str(r).strip()}))
        writes = tuple(sorted({str(w).strip() for w in self.writes_resources if str(w).strip()}))
        object.__setattr__(self, "reads_resources", reads)
        object.__setattr__(self, "writes_resources", writes)
        object.__setattr__(
            self,
            "volume_deltas_nl",
            {str(k): int(v) for k, v in sorted(self.volume_deltas_nl.items())},
        )
        object.__setattr__(self, "release_s", _clean_float(self.release_s, "release_s"))
        if self.deadline_s is not None:
            object.__setattr__(self, "deadline_s", _clean_float(self.deadline_s, "deadline_s"))
        if self.setup_tag is not None:
            object.__setattr__(self, "setup_tag", _clean_nonempty_str(self.setup_tag, "setup_tag"))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "node_id": self.node_id,
            "op": self.op,
            "instrument": self.instrument,
            "duration_s": self.duration_s,
            "reads_resources": list(self.reads_resources),
            "writes_resources": list(self.writes_resources),
            "volume_deltas_nl": dict(self.volume_deltas_nl),
            "release_s": self.release_s,
            "deadline_s": self.deadline_s,
        }
        if self.setup_tag is not None:
            out["setup_tag"] = self.setup_tag
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DAGNode:
        raw_dl = data.get("deadline_s")
        raw_tag = data.get("setup_tag")
        raw_deltas = data.get("volume_deltas_nl")
        raw_meta = data.get("metadata")
        return cls(
            node_id=str(data["node_id"]),
            op=str(data.get("op", data.get("name", "step"))),
            instrument=str(data["instrument"]),
            duration_s=float(data["duration_s"]),
            reads_resources=tuple(str(x) for x in data.get("reads_resources", ())),
            writes_resources=tuple(str(x) for x in data.get("writes_resources", ())),
            volume_deltas_nl=(
                {str(k): int(v) for k, v in raw_deltas.items()}
                if isinstance(raw_deltas, Mapping)
                else {}
            ),
            release_s=float(data.get("release_s", 0.0)),
            deadline_s=float(raw_dl) if raw_dl is not None else None,
            setup_tag=str(raw_tag) if raw_tag is not None else None,
            metadata=dict(raw_meta) if isinstance(raw_meta, Mapping) else {},
        )


@dataclass(frozen=True)
class DAGEdge:
    """Directed precedence and difference-bound lag constraint edge ``src -> dst``."""

    src: str
    dst: str
    hazard: str = "EXPLICIT"
    resource: str | None = None
    min_lag_s: float = 0.0
    max_lag_s: float | None = None
    transfer_time_s: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "src", _clean_nonempty_str(self.src, "src"))
        object.__setattr__(self, "dst", _clean_nonempty_str(self.dst, "dst"))
        haz = _clean_nonempty_str(self.hazard, "hazard").upper()
        if haz not in VALID_HAZARDS:
            raise ValueError(f"Unsupported hazard kind {self.hazard!r}; expected {sorted(VALID_HAZARDS)}.")
        object.__setattr__(self, "hazard", haz)
        if self.resource is not None:
            object.__setattr__(self, "resource", _clean_nonempty_str(self.resource, "resource"))
        object.__setattr__(self, "min_lag_s", _clean_float(self.min_lag_s, "min_lag_s"))
        if self.max_lag_s is not None:
            object.__setattr__(self, "max_lag_s", _clean_float(self.max_lag_s, "max_lag_s"))
        object.__setattr__(
            self, "transfer_time_s", _clean_float(self.transfer_time_s, "transfer_time_s")
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "src": self.src,
            "dst": self.dst,
            "hazard": self.hazard,
            "min_lag_s": self.min_lag_s,
            "max_lag_s": self.max_lag_s,
        }
        if self.resource is not None:
            out["resource"] = self.resource
        if self.transfer_time_s > 0.0:
            out["transfer_time_s"] = self.transfer_time_s
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DAGEdge:
        raw_max = data.get("max_lag_s")
        raw_res = data.get("resource")
        return cls(
            src=str(data["src"]),
            dst=str(data["dst"]),
            hazard=str(data.get("hazard", "EXPLICIT")),
            resource=str(raw_res) if raw_res is not None else None,
            min_lag_s=float(data.get("min_lag_s", 0.0)),
            max_lag_s=float(raw_max) if raw_max is not None else None,
            transfer_time_s=float(data.get("transfer_time_s", 0.0)),
        )


def _merge_parallel_edges(edges: Sequence[DAGEdge]) -> tuple[DAGEdge, ...]:
    """Coalesce multiple edges on the same ``(src, dst)`` pair by taking tightest lag bounds."""
    grouped: dict[tuple[str, str], DAGEdge] = {}
    order: list[tuple[str, str]] = []
    priority = {
        "SYNC_JOIN": 0,
        "RAW": 1,
        "WAW": 2,
        "WAR": 3,
        "PORT_SERIAL": 4,
        "JOB_CHAIN": 5,
        "LOOP_ORDER": 6,
        "TEMPORAL": 7,
        "EXPLICIT": 8,
    }
    for edge in edges:
        key = (edge.src, edge.dst)
        prev = grouped.get(key)
        if prev is None:
            grouped[key] = edge
            order.append(key)
            continue
        merged_min = max(prev.min_lag_s, edge.min_lag_s)
        merged_trans = max(prev.transfer_time_s, edge.transfer_time_s)
        if prev.max_lag_s is None:
            merged_max = edge.max_lag_s
        elif edge.max_lag_s is None:
            merged_max = prev.max_lag_s
        else:
            merged_max = min(prev.max_lag_s, edge.max_lag_s)
        chosen_haz = (
            prev.hazard
            if priority.get(prev.hazard, 99) <= priority.get(edge.hazard, 99)
            else edge.hazard
        )
        chosen_res = prev.resource if prev.resource is not None else edge.resource
        grouped[key] = DAGEdge(
            src=edge.src,
            dst=edge.dst,
            hazard=chosen_haz,
            resource=chosen_res,
            min_lag_s=merged_min,
            max_lag_s=merged_max,
            transfer_time_s=merged_trans,
        )
    return tuple(grouped[k] for k in order)


def build_bernstein_hazard_edges(nodes: Sequence[DAGNode]) -> list[DAGEdge]:
    """Construct ``RAW``, ``WAR``, and ``WAW`` dependency edges from node read/write sets."""
    last_writer: dict[str, str] = {}
    readers_since_write: dict[str, list[str]] = defaultdict(list)
    edges: list[DAGEdge] = []

    for node in nodes:
        nid = node.node_id
        for res in node.reads_resources:
            writer = last_writer.get(res)
            if writer is not None and writer != nid:
                edges.append(DAGEdge(src=writer, dst=nid, hazard="RAW", resource=res))
            if res not in node.writes_resources:
                if nid not in readers_since_write[res]:
                    readers_since_write[res].append(nid)

        for res in node.writes_resources:
            active_readers = [r for r in readers_since_write.get(res, []) if r != nid]
            if active_readers:
                for reader_id in active_readers:
                    edges.append(DAGEdge(src=reader_id, dst=nid, hazard="WAR", resource=res))
            else:
                writer = last_writer.get(res)
                if writer is not None and writer != nid:
                    edges.append(DAGEdge(src=writer, dst=nid, hazard="WAW", resource=res))
            last_writer[res] = nid
            readers_since_write[res] = []

    return edges


@dataclass(frozen=True)
class ProtocolPrecedenceDAG:
    """Canonical ``autolab-protocol-dag/v1`` fork-join workcell & XDL protocol precedence DAG."""

    dag_id: str
    nodes: tuple[DAGNode, ...]
    edges: tuple[DAGEdge, ...]
    capacities: dict[str, int]
    transit_matrix_s: dict[str, dict[str, float]] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dag_id", _clean_nonempty_str(self.dag_id, "dag_id"))
        object.__setattr__(self, "nodes", tuple(self.nodes))
        seen: set[str] = set()
        for node in self.nodes:
            if node.node_id in seen:
                raise ProtocolDAGError(f"Duplicate node_id {node.node_id!r} in DAG {self.dag_id!r}.")
            seen.add(node.node_id)
        object.__setattr__(self, "edges", _merge_parallel_edges(self.edges))
        clean_caps = {str(k).strip(): int(v) for k, v in self.capacities.items() if str(k).strip()}
        object.__setattr__(self, "capacities", clean_caps)
        clean_transit: dict[str, dict[str, float]] = {}
        for src_i, row in self.transit_matrix_s.items():
            clean_transit[str(src_i)] = {
                str(dst_i): _clean_float(val, f"transit[{src_i}][{dst_i}]", min_value=0.0)
                for dst_i, val in row.items()
            }
        object.__setattr__(self, "transit_matrix_s", clean_transit)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def node_map(self) -> dict[str, DAGNode]:
        """Map ``node_id`` to ``DAGNode``."""
        return {n.node_id: n for n in self.nodes}

    def effective_edge_min_lag_s(self, edge: DAGEdge) -> float:
        """Compute effective minimum finish-to-start lag including station transit time."""
        nmap = self.node_map()
        u_node = nmap.get(edge.src)
        v_node = nmap.get(edge.dst)
        transit = 0.0
        if u_node is not None and v_node is not None and u_node.instrument != v_node.instrument:
            transit = self.transit_matrix_s.get(u_node.instrument, {}).get(v_node.instrument, 0.0)
        return max(edge.min_lag_s, edge.transfer_time_s, transit)

    def find_cycle(self) -> tuple[str, ...] | None:
        """Return a minimal directed cycle ``(v0, v1, ..., v0)`` if cyclic, else ``None``."""
        nmap = self.node_map()
        adj: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        for edge in self.edges:
            if edge.src in nmap and edge.dst in nmap:
                if edge.src == edge.dst:
                    return (edge.src, edge.dst)
                adj[edge.src].append(edge.dst)

        color: dict[str, int] = {n.node_id: 0 for n in self.nodes}
        parent: dict[str, str] = {}

        for start in adj:
            if color[start] != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            color[start] = 1
            while stack:
                u, idx = stack[-1]
                neighbors = adj[u]
                if idx < len(neighbors):
                    stack[-1] = (u, idx + 1)
                    v = neighbors[idx]
                    if color[v] == 1:
                        cycle = [v]
                        cur = u
                        while cur != v:
                            cycle.append(cur)
                            cur = parent[cur]
                        cycle.append(v)
                        cycle.reverse()
                        return tuple(cycle)
                    if color[v] == 0:
                        parent[v] = u
                        color[v] = 1
                        stack.append((v, 0))
                else:
                    color[u] = 2
                    stack.pop()
        return None

    def topological_order(self) -> tuple[str, ...]:
        """Compute deterministic topological ordering, raising ``CyclicProtocolDAGError`` on cycles."""
        nmap = self.node_map()
        node_pos = {n.node_id: i for i, n in enumerate(self.nodes)}
        indeg: dict[str, int] = {n.node_id: 0 for n in self.nodes}
        adj: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}

        for edge in self.edges:
            if edge.src not in nmap or edge.dst not in nmap:
                raise ProtocolDAGError(
                    f"Edge ({edge.src!r} -> {edge.dst!r}) references unknown node."
                )
            adj[edge.src].append(edge.dst)
            indeg[edge.dst] += 1

        ready = sorted((nid for nid, deg in indeg.items() if deg == 0), key=lambda x: node_pos[x])
        q = deque(ready)
        order: list[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            newly_ready: list[str] = []
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    newly_ready.append(v)
            for v in sorted(newly_ready, key=lambda x: node_pos[x]):
                q.append(v)

        if len(order) != len(self.nodes):
            cyc = self.find_cycle()
            cyc_str = " -> ".join(cyc) if cyc else "unknown"
            raise CyclicProtocolDAGError(
                f"ProtocolPrecedenceDAG {self.dag_id!r} contains a cycle: {cyc_str}"
            )
        return tuple(order)

    def topological_ranks(self) -> dict[str, int]:
        """Compute integer rank certificate ``tau(u)`` satisfying ``tau(u) < tau(v)`` for all edges."""
        topo = self.topological_order()
        ranks: dict[str, int] = {nid: 0 for nid in topo}
        preds: dict[str, list[str]] = defaultdict(list)
        for edge in self.edges:
            preds[edge.dst].append(edge.src)
        for nid in topo:
            if preds[nid]:
                ranks[nid] = 1 + max(ranks[p] for p in preds[nid])
        return ranks

    def depth_layers(self) -> tuple[tuple[str, ...], ...]:
        """Group nodes into parallel execution wavefront layers by ``topological_ranks``."""
        if not self.nodes:
            return ()
        ranks = self.topological_ranks()
        node_pos = {n.node_id: i for i, n in enumerate(self.nodes)}
        max_r = max(ranks.values(), default=0)
        layers: list[tuple[str, ...]] = []
        for r in range(max_r + 1):
            layer = tuple(
                sorted(
                    (nid for nid, rk in ranks.items() if rk == r),
                    key=lambda x: node_pos[x],
                )
            )
            layers.append(layer)
        return tuple(layers)

    def critical_path(self) -> tuple[float, tuple[str, ...]]:
        """Return ``(critical_path_s, critical_node_ids)`` infinite-capacity lower bound."""
        if not self.nodes:
            return 0.0, ()
        topo = self.topological_order()
        nmap = self.node_map()
        incoming: dict[str, list[DAGEdge]] = defaultdict(list)
        for edge in self.edges:
            incoming[edge.dst].append(edge)

        earliest_start: dict[str, float] = {}
        pred_on_cp: dict[str, str | None] = {}
        for nid in topo:
            node = nmap[nid]
            best_s = max(0.0, node.release_s)
            best_p: str | None = None
            for edge in incoming[nid]:
                p_node = nmap[edge.src]
                cand = (
                    earliest_start[edge.src]
                    + max(0.0, p_node.duration_s)
                    + max(0.0, self.effective_edge_min_lag_s(edge))
                )
                if cand > best_s + _EPS:
                    best_s = cand
                    best_p = edge.src
            earliest_start[nid] = best_s
            pred_on_cp[nid] = best_p

        sink = max(
            topo,
            key=lambda nid: earliest_start[nid] + max(0.0, nmap[nid].duration_s),
        )
        cp_len = round(earliest_start[sink] + max(0.0, nmap[sink].duration_s), 6)
        path: list[str] = []
        cur: str | None = sink
        while cur is not None:
            path.append(cur)
            cur = pred_on_cp[cur]
        path.reverse()
        return cp_len, tuple(path)

    @property
    def critical_path_s(self) -> float:
        """Critical-path lower bound in seconds across precedence, release, and minimum lags."""
        return self.critical_path()[0]

    @property
    def total_work_s(self) -> float:
        """Sum of node durations in seconds."""
        return round(sum(max(0.0, n.duration_s) for n in self.nodes), 6)

    @property
    def parallelism_width(self) -> int:
        """Maximum concurrent node count across topological depth layers."""
        layers = self.depth_layers()
        return max((len(layer) for layer in layers), default=0)

    @property
    def parallel_speedup(self) -> float:
        """Ratio ``total_work_s / critical_path_s`` (>= 1.0 when non-empty)."""
        cp = self.critical_path_s
        if cp <= _EPS:
            return 1.0
        return round(self.total_work_s / cp, 6)

    def transitive_reduction(self) -> ProtocolPrecedenceDAG:
        """Return Hasse transitive reduction while preserving tight min/max temporal lag edges."""
        topo = self.topological_order()
        nmap = self.node_map()
        adj: dict[str, list[DAGEdge]] = defaultdict(list)
        for edge in self.edges:
            adj[edge.src].append(edge)

        topo_idx = {nid: i for i, nid in enumerate(topo)}
        kept: list[DAGEdge] = []

        for u in topo:
            out_edges = adj[u]
            if len(out_edges) <= 1:
                kept.extend(out_edges)
                continue

            # Compute longest finish-of-u-to-start-of-x indirect path (at least 2 hops from u)
            direct_neighbors = {e.dst: e for e in out_edges}
            best_indirect: dict[str, float] = {}
            best_any: dict[str, float] = {}

            start_pos = topo_idx[u]
            for e in out_edges:
                best_any[e.dst] = self.effective_edge_min_lag_s(e)

            for pos in range(start_pos + 1, len(topo)):
                mid = topo[pos]
                if mid not in best_any and mid not in best_indirect:
                    continue
                mid_reach = max(
                    best_any.get(mid, -float("inf")),
                    best_indirect.get(mid, -float("inf")),
                )
                mid_dur = max(0.0, nmap[mid].duration_s)
                for e2 in adj[mid]:
                    cand_lag = mid_reach + mid_dur + self.effective_edge_min_lag_s(e2)
                    prev_ind = best_indirect.get(e2.dst, -float("inf"))
                    if cand_lag > prev_ind:
                        best_indirect[e2.dst] = cand_lag

            for dst, edge in direct_neighbors.items():
                if edge.max_lag_s is not None:
                    # Never drop a finite upper-bound deadline constraint edge
                    kept.append(edge)
                    continue
                ind_lag = best_indirect.get(dst)
                req_lag = self.effective_edge_min_lag_s(edge)
                if ind_lag is not None and ind_lag + _EPS >= req_lag:
                    # Implied by multi-hop path with >= minimum lag
                    continue
                kept.append(edge)

        return ProtocolPrecedenceDAG(
            dag_id=self.dag_id,
            nodes=self.nodes,
            edges=tuple(kept),
            capacities=self.capacities,
            transit_matrix_s=self.transit_matrix_s,
            schema_version=self.schema_version,
            metadata=self.metadata,
        )

    @property
    def dag_sha256(self) -> str:
        """Canonical 64-hex SHA-256 of the ``autolab-protocol-dag/v1`` core graph payload."""
        core = {
            "schema_version": self.schema_version,
            "dag_id": self.dag_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "capacities": dict(sorted(self.capacities.items())),
            "transit_matrix_s": {
                k: dict(sorted(v.items())) for k, v in sorted(self.transit_matrix_s.items())
            },
        }
        blob = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize DAG to canonical ``autolab-protocol-dag/v1`` JSON dictionary."""
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "dag_id": self.dag_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "capacities": dict(self.capacities),
            "transit_matrix_s": {k: dict(v) for k, v in self.transit_matrix_s.items()},
            "dag_sha256": self.dag_sha256,
        }
        if self.find_cycle() is None:
            out["topological_order"] = list(self.topological_order())
            out["topological_ranks"] = self.topological_ranks()
            out["depth_layers"] = [list(layer) for layer in self.depth_layers()]
            out["critical_path_s"] = self.critical_path_s
            out["parallel_speedup"] = self.parallel_speedup
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtocolPrecedenceDAG:
        """Deserialize ``ProtocolPrecedenceDAG`` from a dictionary."""
        raw_transit = data.get("transit_matrix_s")
        raw_meta = data.get("metadata")
        return cls(
            dag_id=str(data.get("dag_id", "protocol_dag")),
            nodes=tuple(DAGNode.from_dict(n) for n in data.get("nodes", ())),
            edges=tuple(DAGEdge.from_dict(e) for e in data.get("edges", ())),
            capacities={str(k): int(v) for k, v in dict(data.get("capacities", {})).items()},
            transit_matrix_s=(
                {
                    str(s): {str(d): float(val) for d, val in dict(row).items()}
                    for s, row in raw_transit.items()
                }
                if isinstance(raw_transit, Mapping)
                else {}
            ),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            metadata=dict(raw_meta) if isinstance(raw_meta, Mapping) else {},
        )

    def to_mermaid(self) -> str:
        """Render the precedence DAG as a Mermaid ``flowchart TD`` diagram."""
        lines = ["flowchart TD"]
        for node in self.nodes:
            label = f"{node.node_id}: {node.op} [{node.instrument}, {node.duration_s:g}s]"
            safe_label = label.replace('"', "'")
            lines.append(f'    {node.node_id}["{safe_label}"]')
        for edge in self.edges:
            lag_parts = [edge.hazard]
            if edge.min_lag_s > 0:
                lag_parts.append(f">={edge.min_lag_s:g}s")
            if edge.max_lag_s is not None:
                lag_parts.append(f"<={edge.max_lag_s:g}s")
            edge_lbl = " ".join(lag_parts)
            lines.append(f'    {edge.src} -->|"{edge_lbl}"| {edge.dst}')
        return "\n".join(lines)

    @classmethod
    def from_steps(
        cls,
        dag_id: str,
        nodes: Sequence[DAGNode],
        *,
        explicit_edges: Sequence[DAGEdge] = (),
        capacities: Mapping[str, int] | None = None,
        transit_matrix_s: Mapping[str, Mapping[str, float]] | None = None,
        reduce_transitive: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> ProtocolPrecedenceDAG:
        """Build a fork-join DAG by combining Bernstein resource hazard edges + explicit edges."""
        hazard_edges = build_bernstein_hazard_edges(nodes)
        all_edges = list(hazard_edges) + list(explicit_edges)
        if capacities is not None:
            caps = {str(k): int(v) for k, v in capacities.items()}
        else:
            caps = {n.instrument: 1 for n in nodes}
        transit: dict[str, dict[str, float]] = (
            {str(s): {str(d): float(val) for d, val in row.items()} for s, row in transit_matrix_s.items()}
            if transit_matrix_s is not None
            else {}
        )
        dag = cls(
            dag_id=dag_id,
            nodes=tuple(nodes),
            edges=tuple(all_edges),
            capacities=caps,
            transit_matrix_s=transit,
            metadata=dict(metadata) if metadata is not None else {},
        )
        if reduce_transitive and dag.find_cycle() is None:
            return dag.transitive_reduction()
        return dag

    @classmethod
    def from_xdl(
        cls,
        xdl_source: str | Path,
        *,
        hardware_graph: Mapping[str, Any] | str | Path | None = None,
        dag_id: str | None = None,
        reduce_transitive: bool = True,
    ) -> ProtocolPrecedenceDAG:
        """Compile a multi-vessel Chemputer XDL XML synthesis procedure into a fork-join DAG.

        Supports ``<Hardware>``, ``<Reagents>`` (including upstream ``<Reagnet>`` tag typos),
        ``<Async pid="...">`` parallel branches, ``<Await pid="..."/>`` barriers,
        ``<Transfer from_vessel="A" to_vessel="B">`` join nodes, ``<Separate>`` phase splits,
        and ``<Repeat repeats="N">`` deterministic loop unrolling.
        """
        if isinstance(xdl_source, Path) or (
            isinstance(xdl_source, str)
            and "<" not in xdl_source
            and Path(xdl_source).is_file()
        ):
            p = Path(xdl_source)
            xml_text = p.read_text(encoding="utf-8")
            resolved_id = dag_id or p.stem
        else:
            xml_text = str(xdl_source)
            resolved_id = dag_id or "xdl_protocol"

        hw_vessel_to_station: dict[str, str] = {}
        hw_fluidic_ports: dict[str, str] = {}
        capacities: dict[str, int] = {}

        if hardware_graph is not None:
            if isinstance(hardware_graph, (str, Path)):
                hw_data = json.loads(Path(hardware_graph).read_text(encoding="utf-8"))
            else:
                hw_data = dict(hardware_graph)
            for node_obj in hw_data.get("nodes", ()):
                if not isinstance(node_obj, Mapping):
                    continue
                nid = str(node_obj.get("id", "")).strip()
                ntype = str(node_obj.get("type", node_obj.get("class", ""))).strip()
                if not nid:
                    continue
                low_t = ntype.lower()
                if any(k in low_t for k in ("reactor", "separator", "rotavap", "filter", "flask", "chiller", "heater")):
                    station_name = f"station_{nid}"
                    hw_vessel_to_station[nid] = station_name
                    capacities[station_name] = 1
            for link_obj in hw_data.get("links", hw_data.get("edges", ())):
                if not isinstance(link_obj, Mapping):
                    continue
                src_n = str(link_obj.get("source", "")).strip()
                dst_n = str(link_obj.get("target", "")).strip()
                port = link_obj.get("port")
                if src_n and dst_n and port is not None:
                    hw_fluidic_ports[f"{src_n}->{dst_n}"] = f"port:{src_n}:{port}"

        root = ET.fromstring(xml_text)
        synthesis_el = root
        if root.tag.lower() == "xdl":
            found_syn = root.find("Synthesis")
            if found_syn is not None:
                synthesis_el = found_syn

        for hw_comp in synthesis_el.findall(".//Hardware/Component"):
            cid = (hw_comp.attrib.get("id") or "").strip()
            ctype = (hw_comp.attrib.get("type") or "reactor").strip().lower()
            if cid and cid not in hw_vessel_to_station:
                station_name = f"{ctype}_{cid}"
                hw_vessel_to_station[cid] = station_name
                capacities[station_name] = 1

        declared_reagents: set[str] = set()
        reagents_parent = synthesis_el.find("Reagents")
        if reagents_parent is not None:
            for r_el in list(reagents_parent):
                # Resilient to real Chemputer <Reagnet> XML tag typo
                if r_el.tag.lower() in ("reagent", "reagnet"):
                    rname = (r_el.attrib.get("id") or r_el.attrib.get("name") or "").strip()
                    if rname:
                        declared_reagents.add(rname)

        proc_el = synthesis_el.find("Procedure")
        if proc_el is None:
            proc_el = synthesis_el

        nodes: list[DAGNode] = []
        explicit_edges: list[DAGEdge] = []
        async_tail_nodes: dict[str, list[str]] = defaultdict(list)
        pending_await_sources: list[str] = []
        step_counter = 0

        def _station_for_vessel(vessel_id: str | None, fallback_op: str) -> str:
            if vessel_id:
                if vessel_id in hw_vessel_to_station:
                    return hw_vessel_to_station[vessel_id]
                st = f"vessel_{vessel_id}"
                hw_vessel_to_station[vessel_id] = st
                capacities.setdefault(st, 1)
                return st
            st_fb = f"workcell_{fallback_op}"
            capacities.setdefault(st_fb, 1)
            return st_fb

        def _estimate_xdl_duration_s(tag: str, attrib: Mapping[str, str]) -> float:
            for key in ("time", "duration", "stir_time", "wait_time"):
                if key in attrib and attrib[key].strip():
                    return max(1.0, parse_duration_seconds(attrib[key]))
            vol_nl = parse_volume_nl(attrib.get("volume"))
            vol_ml = vol_nl / 1_000_000.0
            low_tag = tag.lower()
            if low_tag in ("add", "transfer"):
                return max(10.0, round(15.0 + 2.0 * vol_ml, 3))
            if low_tag == "separate":
                return 180.0
            if low_tag == "evaporate":
                return 600.0
            if low_tag == "cleanvessel":
                return 120.0
            if low_tag in ("heatchill", "heatchilltocomp", "heatchilltort"):
                return 300.0
            if low_tag in ("stir", "startstir", "stopstir"):
                return 60.0
            return 60.0

        def _compile_elements(
            elements: Sequence[ET.Element],
            *,
            async_pid: str | None = None,
            loop_prefix: str = "",
        ) -> list[str]:
            nonlocal step_counter, pending_await_sources
            emitted_ids: list[str] = []
            for el in elements:
                tag = el.tag.strip()
                low_tag = tag.lower()
                if low_tag in ("prep", "reaction", "workup", "procedure"):
                    emitted_ids.extend(
                        _compile_elements(
                            list(el), async_pid=async_pid, loop_prefix=loop_prefix
                        )
                    )
                    continue
                if low_tag == "repeat":
                    reps_raw = el.attrib.get("repeats", el.attrib.get("count", "1"))
                    reps = int(reps_raw)
                    if reps < 1:
                        raise ProtocolDAGError(f"<Repeat> count must be >= 1, got {reps}.")
                    prev_iter_last: str | None = None
                    for it_idx in range(1, reps + 1):
                        sub_prefix = f"{loop_prefix}r{it_idx}_"
                        iter_ids = _compile_elements(
                            list(el), async_pid=async_pid, loop_prefix=sub_prefix
                        )
                        if prev_iter_last is not None and iter_ids:
                            explicit_edges.append(
                                DAGEdge(
                                    src=prev_iter_last,
                                    dst=iter_ids[0],
                                    hazard="LOOP_ORDER",
                                )
                            )
                        if iter_ids:
                            prev_iter_last = iter_ids[-1]
                        emitted_ids.extend(iter_ids)
                    continue
                if low_tag == "async":
                    pid = (el.attrib.get("pid") or f"async_{step_counter + 1}").strip()
                    branch_ids = _compile_elements(
                        list(el), async_pid=pid, loop_prefix=loop_prefix
                    )
                    if branch_ids:
                        async_tail_nodes[pid].append(branch_ids[-1])
                    emitted_ids.extend(branch_ids)
                    continue
                if low_tag == "await":
                    pid = (el.attrib.get("pid") or "").strip()
                    if pid and pid in async_tail_nodes:
                        pending_await_sources.extend(async_tail_nodes[pid])
                    continue

                step_counter += 1
                nid = f"xdl_{loop_prefix}{step_counter:03d}_{low_tag}"
                attrib = dict(el.attrib)
                dur_s = _estimate_xdl_duration_s(tag, attrib)
                vol_nl = parse_volume_nl(attrib.get("volume"))

                reads: list[str] = []
                writes: list[str] = []
                vol_deltas: dict[str, int] = {}

                vessel = (attrib.get("vessel") or "").strip()
                from_vessel = (attrib.get("from_vessel") or "").strip()
                to_vessel = (attrib.get("to_vessel") or "").strip()
                waste_vessel = (attrib.get("waste_phase_to_vessel") or "").strip()
                through_cart = (attrib.get("through") or "").strip()
                reagent = (attrib.get("reagent") or "").strip()
                port_attr = (
                    attrib.get("port")
                    or attrib.get("from_port")
                    or attrib.get("to_port")
                    or ""
                ).strip()

                if low_tag in ("transfer", "separate"):
                    if from_vessel:
                        reads.append(f"vessel:{from_vessel}")
                        writes.append(f"vessel:{from_vessel}")
                        if vol_nl > 0:
                            vol_deltas[f"vessel:{from_vessel}"] = -vol_nl
                    if to_vessel:
                        reads.append(f"vessel:{to_vessel}")
                        writes.append(f"vessel:{to_vessel}")
                        if vol_nl > 0:
                            vol_deltas[f"vessel:{to_vessel}"] = vol_nl
                    if waste_vessel:
                        reads.append(f"vessel:{waste_vessel}")
                        writes.append(f"vessel:{waste_vessel}")
                    link_key = f"{from_vessel}->{to_vessel}"
                    if link_key in hw_fluidic_ports:
                        port_res = hw_fluidic_ports[link_key]
                        reads.append(port_res)
                        writes.append(port_res)
                    primary_vessel = to_vessel or from_vessel
                    station = _station_for_vessel(primary_vessel or None, low_tag)
                else:
                    if vessel:
                        reads.append(f"vessel:{vessel}")
                        writes.append(f"vessel:{vessel}")
                        if low_tag == "add" and vol_nl > 0:
                            vol_deltas[f"vessel:{vessel}"] = vol_nl
                    if reagent:
                        reads.append(f"reagent:{reagent}")
                    station = _station_for_vessel(vessel or None, low_tag)

                if through_cart:
                    reads.append(f"port:{through_cart}")
                    writes.append(f"port:{through_cart}")
                if port_attr and vessel:
                    p_res = f"port:{vessel}:{port_attr}"
                    reads.append(p_res)
                    writes.append(p_res)

                min_lag = (
                    parse_duration_seconds(attrib["min_lag"])
                    if "min_lag" in attrib
                    else 0.0
                )
                max_lag = (
                    parse_duration_seconds(attrib["max_lag"])
                    if "max_lag" in attrib
                    else None
                )
                temp_c = parse_temperature_c(attrib.get("temp"))

                meta: dict[str, Any] = {"xdl_tag": tag, "attrib": attrib}
                if async_pid is not None:
                    meta["async_pid"] = async_pid
                if temp_c is not None:
                    meta["temp_c"] = temp_c

                node = DAGNode(
                    node_id=nid,
                    op=low_tag,
                    instrument=station,
                    duration_s=dur_s,
                    reads_resources=tuple(reads),
                    writes_resources=tuple(writes),
                    volume_deltas_nl=vol_deltas,
                    metadata=meta,
                )
                nodes.append(node)

                if pending_await_sources and async_pid is None:
                    for aw_src in pending_await_sources:
                        explicit_edges.append(
                            DAGEdge(
                                src=aw_src,
                                dst=nid,
                                hazard="SYNC_JOIN",
                                min_lag_s=min_lag,
                                max_lag_s=max_lag,
                            )
                        )
                    pending_await_sources = []
                elif (min_lag > 0.0 or max_lag is not None) and emitted_ids:
                    explicit_edges.append(
                        DAGEdge(
                            src=emitted_ids[-1],
                            dst=nid,
                            hazard="TEMPORAL",
                            min_lag_s=min_lag,
                            max_lag_s=max_lag,
                        )
                    )

                emitted_ids.append(nid)
            return emitted_ids

        _compile_elements(list(proc_el))
        return cls.from_steps(
            resolved_id,
            nodes,
            explicit_edges=explicit_edges,
            capacities=capacities,
            reduce_transitive=reduce_transitive,
            metadata={"source_format": "xdl", "declared_reagents": sorted(declared_reagents)},
        )

    @classmethod
    def from_wei_workflow(
        cls,
        workflow: Mapping[str, Any] | str | Path,
        *,
        dag_id: str | None = None,
        reduce_transitive: bool = True,
    ) -> ProtocolPrecedenceDAG:
        """Compile an Argonne WEI workcell workflow JSON/dict into a ``ProtocolPrecedenceDAG``."""
        if isinstance(workflow, (str, Path)):
            p = Path(workflow)
            wf_data = json.loads(p.read_text(encoding="utf-8"))
            fallback_id = p.stem
        else:
            wf_data = dict(workflow)
            fallback_id = "wei_workflow"

        meta_block = wf_data.get("metadata")
        wf_name = (
            dag_id
            or wf_data.get("name")
            or (meta_block.get("name") if isinstance(meta_block, Mapping) else None)
            or fallback_id
        )

        capacities: dict[str, int] = {}
        for mod in wf_data.get("modules", ()):
            if isinstance(mod, Mapping):
                mname = str(mod.get("name", mod.get("id", ""))).strip()
                if mname:
                    capacities[mname] = int(mod.get("capacity", 1))

        steps_raw = wf_data.get("flowdef", wf_data.get("steps", ()))
        nodes: list[DAGNode] = []
        explicit_edges: list[DAGEdge] = []

        for idx, step in enumerate(steps_raw):
            if not isinstance(step, Mapping):
                continue
            sid = str(step.get("id") or step.get("name") or f"wei_step_{idx + 1:02d}").strip()
            module = str(step.get("module") or step.get("instrument") or "workcell_module").strip()
            action = str(step.get("action") or step.get("command") or "execute").strip()
            capacities.setdefault(module, 1)

            raw_args = step.get("args")
            args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}
            raw_dur = step.get("duration_s", args.get("duration_s", args.get("duration", 60.0)))
            dur_s = parse_duration_seconds(raw_dur)

            reads = [str(r) for r in step.get("reads_resources", ())]
            writes = [str(w) for w in step.get("writes_resources", ())]
            for key in ("source", "plate", "vessel", "from_vessel"):
                val = args.get(key, step.get(key))
                if isinstance(val, str) and val.strip():
                    reads.append(f"{key}:{val.strip()}")
                    if key in ("plate", "vessel"):
                        writes.append(f"{key}:{val.strip()}")
            for key in ("target", "destination", "to_vessel"):
                val = args.get(key, step.get(key))
                if isinstance(val, str) and val.strip():
                    reads.append(f"vessel:{val.strip()}")
                    writes.append(f"vessel:{val.strip()}")

            nodes.append(
                DAGNode(
                    node_id=sid,
                    op=action,
                    instrument=module,
                    duration_s=dur_s,
                    reads_resources=tuple(reads),
                    writes_resources=tuple(writes),
                    release_s=float(step.get("release_s", 0.0)),
                    deadline_s=(
                        float(step["deadline_s"])
                        if step.get("deadline_s") is not None
                        else None
                    ),
                    metadata={"wei_args": dict(args)},
                )
            )

            deps = step.get("depends_on", step.get("prereqs", ()))
            min_lag = float(step.get("min_lag_s", 0.0))
            raw_max_lag = step.get("max_lag_s")
            max_lag = float(raw_max_lag) if raw_max_lag is not None else None
            if isinstance(deps, (list, tuple)):
                for dep_entry in deps:
                    if isinstance(dep_entry, str):
                        explicit_edges.append(
                            DAGEdge(
                                src=dep_entry,
                                dst=sid,
                                hazard="EXPLICIT",
                                min_lag_s=min_lag,
                                max_lag_s=max_lag,
                            )
                        )
                    elif isinstance(dep_entry, Mapping):
                        d_src = str(dep_entry["src"])
                        d_min = float(dep_entry.get("min_lag_s", min_lag))
                        d_max_raw = dep_entry.get("max_lag_s", max_lag)
                        explicit_edges.append(
                            DAGEdge(
                                src=d_src,
                                dst=sid,
                                hazard=str(dep_entry.get("hazard", "EXPLICIT")),
                                min_lag_s=d_min,
                                max_lag_s=float(d_max_raw) if d_max_raw is not None else None,
                            )
                        )

        return cls.from_steps(
            str(wf_name),
            nodes,
            explicit_edges=explicit_edges,
            capacities=capacities,
            reduce_transitive=reduce_transitive,
            metadata={"source_format": "wei"},
        )

    @classmethod
    def from_labshift_instance(
        cls,
        instance: Instance,
        *,
        time_scale_s: float = 60.0,
    ) -> ProtocolPrecedenceDAG:
        """Convert a ``labshift.models.Instance`` into a ``ProtocolPrecedenceDAG``."""
        scale = _clean_float(time_scale_s, "time_scale_s", min_value=1e-6)
        nodes: list[DAGNode] = []
        edges: list[DAGEdge] = []

        for job in instance.jobs:
            res_token = f"job_plate:{job.job_id}"
            for idx, op in enumerate(job.ops):
                nid = f"{job.job_id}__op_{idx:02d}"
                rel_s = float(job.release) * scale if idx == 0 else 0.0
                dl_s = (
                    float(job.deadline) * scale
                    if (job.deadline is not None and idx == len(job.ops) - 1)
                    else None
                )
                tag = instance.effective_setup_tag(job, op)
                nodes.append(
                    DAGNode(
                        node_id=nid,
                        op=op.name,
                        instrument=op.instrument,
                        duration_s=float(op.duration) * scale,
                        reads_resources=(res_token,),
                        writes_resources=(res_token,),
                        release_s=rel_s,
                        deadline_s=dl_s,
                        setup_tag=tag,
                        metadata={"job_id": job.job_id, "op_index": idx},
                    )
                )
                if idx > 0:
                    prev_nid = f"{job.job_id}__op_{idx - 1:02d}"
                    prev_op = job.ops[idx - 1]
                    eff_t = instance.effective_transfer_time(prev_op.instrument, op)
                    edges.append(
                        DAGEdge(
                            src=prev_nid,
                            dst=nid,
                            hazard="JOB_CHAIN",
                            resource=res_token,
                            min_lag_s=float(op.min_wait) * scale,
                            max_lag_s=(
                                float(op.max_wait) * scale if op.max_wait is not None else None
                            ),
                            transfer_time_s=float(eff_t) * scale,
                        )
                    )

        transit_s: dict[str, dict[str, float]] = {}
        if instance.transit_matrix is not None:
            for src_i, row in instance.transit_matrix.items():
                transit_s[src_i] = {dst_i: float(v) * scale for dst_i, v in row.items()}

        return cls(
            dag_id=instance.name,
            nodes=tuple(nodes),
            edges=tuple(edges),
            capacities=dict(instance.capacities),
            transit_matrix_s=transit_s,
            metadata={"source_format": "labshift_instance", "time_scale_s": scale},
        )


# ---------------------------------------------------------------------------
# Deterministic Rules + Formal DBM / Bellman-Ford Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuleViolation:
    """Single deterministic rule violation on a ``ProtocolPrecedenceDAG``."""

    rule_id: str
    message: str
    node_id: str | None = None
    edge: tuple[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"rule_id": self.rule_id, "message": self.message}
        if self.node_id is not None:
            out["node_id"] = self.node_id
        if self.edge is not None:
            out["edge"] = list(self.edge)
        return out


@dataclass(frozen=True)
class DeadlineCycleCertificate:
    """Minimal infeasible negative-cycle certificate in the Difference-Bound Matrix (DBM).

    Encodes a closed sequence of difference constraints ``d(v_{i+1}) - d(v_i) <= w_i`` whose
    weights sum to ``total_cycle_weight_s < 0``, proving no real-valued start-time assignment
    ``t_start: V -> R`` can satisfy all minimum-lag, maximum-lag, release, and deadline bounds.
    """

    cycle_vertices: tuple[str, ...]
    cycle_constraints: tuple[dict[str, Any], ...]
    total_cycle_weight_s: float

    def verify_self(self) -> bool:
        """Machine-check closure and strictly negative weight sum of the certificate."""
        if len(self.cycle_vertices) < 2 or self.cycle_vertices[0] != self.cycle_vertices[-1]:
            return False
        if len(self.cycle_constraints) != len(self.cycle_vertices) - 1:
            return False
        weight_sum = 0.0
        for idx, c in enumerate(self.cycle_constraints):
            if c.get("src") != self.cycle_vertices[idx]:
                return False
            if c.get("dst") != self.cycle_vertices[idx + 1]:
                return False
            weight_sum += float(c["weight_s"])
        return abs(weight_sum - self.total_cycle_weight_s) <= 1e-5 and weight_sum < -_EPS

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_vertices": list(self.cycle_vertices),
            "cycle_constraints": [dict(c) for c in self.cycle_constraints],
            "total_cycle_weight_s": self.total_cycle_weight_s,
            "self_verified": self.verify_self(),
        }


@dataclass(frozen=True)
class TemporalScheduleWitness:
    """Machine-checkable feasible timestamp witness and Bellman-Ford DBM potentials."""

    start_times_s: dict[str, float]
    end_times_s: dict[str, float]
    potentials_s: dict[str, float]
    makespan_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_times_s": dict(self.start_times_s),
            "end_times_s": dict(self.end_times_s),
            "potentials_s": dict(self.potentials_s),
            "makespan_s": self.makespan_s,
        }


@dataclass(frozen=True)
class DAGVerificationReport:
    """Complete deterministic + formal verification report for a ``ProtocolPrecedenceDAG``."""

    verified: bool
    rule_violations: tuple[RuleViolation, ...]
    topological_ranks: dict[str, int] | None
    rank_certificate_valid: bool
    cycle_witness: tuple[str, ...] | None
    bernstein_races: tuple[dict[str, Any], ...]
    race_free: bool
    dbm_feasible: bool
    schedule_witness: TemporalScheduleWitness | None
    deadline_cycle_certificate: DeadlineCycleCertificate | None
    critical_path_s: float | None

    def format_cegar_feedback(self) -> str:
        """Render concise counterexample feedback for LLM CEGAR self-repair."""
        if self.verified:
            return "VERIFIED: all deterministic rules and formal DBM/Bernstein checks passed."
        parts: list[str] = []
        for rv in self.rule_violations:
            parts.append(f"[RULE:{rv.rule_id}] {rv.message}")
        if self.cycle_witness is not None:
            parts.append(f"[CYCLE] Precedence cycle detected: {' -> '.join(self.cycle_witness)}")
        for race in self.bernstein_races:
            parts.append(
                f"[BERNSTEIN_RACE:{race['hazard']}] Unordered conflict on resource "
                f"{race['resource']!r} between {race['node_u']!r} and {race['node_v']!r}."
            )
        if self.deadline_cycle_certificate is not None:
            cert = self.deadline_cycle_certificate
            parts.append(
                f"[DBM_NEGATIVE_CYCLE] Infeasible temporal deadline cycle "
                f"{' -> '.join(cert.cycle_vertices)} (sum={cert.total_cycle_weight_s:g}s < 0)."
            )
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "rule_violations": [rv.to_dict() for rv in self.rule_violations],
            "topological_ranks": (
                dict(self.topological_ranks) if self.topological_ranks is not None else None
            ),
            "rank_certificate_valid": self.rank_certificate_valid,
            "cycle_witness": list(self.cycle_witness) if self.cycle_witness is not None else None,
            "bernstein_races": [dict(r) for r in self.bernstein_races],
            "race_free": self.race_free,
            "dbm_feasible": self.dbm_feasible,
            "schedule_witness": (
                self.schedule_witness.to_dict() if self.schedule_witness is not None else None
            ),
            "deadline_cycle_certificate": (
                self.deadline_cycle_certificate.to_dict()
                if self.deadline_cycle_certificate is not None
                else None
            ),
            "critical_path_s": self.critical_path_s,
        }


class DeterministicWorkcellRuleEngine:
    """Deterministic hygiene, duration, capability, and lag-sanity rules for workcell DAGs."""

    def evaluate(self, dag: ProtocolPrecedenceDAG) -> tuple[RuleViolation, ...]:
        violations: list[RuleViolation] = []
        nmap = dag.node_map()

        if not dag.nodes:
            violations.append(
                RuleViolation(
                    rule_id="NON_EMPTY_DAG",
                    message=f"DAG {dag.dag_id!r} contains zero operation nodes.",
                )
            )

        for node in dag.nodes:
            if node.duration_s < 0.0:
                violations.append(
                    RuleViolation(
                        rule_id="NON_NEGATIVE_DURATION",
                        message=f"Node {node.node_id!r} has negative duration_s={node.duration_s}.",
                        node_id=node.node_id,
                    )
                )
            if node.release_s < 0.0:
                violations.append(
                    RuleViolation(
                        rule_id="NON_NEGATIVE_RELEASE",
                        message=f"Node {node.node_id!r} has negative release_s={node.release_s}.",
                        node_id=node.node_id,
                    )
                )
            if node.metadata.get("vague_duration"):
                violations.append(
                    RuleViolation(
                        rule_id="NO_VAGUE_DURATION",
                        message=(
                            f"Node {node.node_id!r} uses ambiguous/unquantified duration: "
                            f"{node.metadata.get('raw_clause', node.op)!r}."
                        ),
                        node_id=node.node_id,
                    )
                )
            raw_text = str(node.metadata.get("raw_clause", ""))
            for pat in _VAGUE_DURATION_PATTERNS:
                if pat.search(raw_text):
                    violations.append(
                        RuleViolation(
                            rule_id="NO_VAGUE_DURATION",
                            message=f"Node {node.node_id!r} contains vague phrase in {raw_text!r}.",
                            node_id=node.node_id,
                        )
                    )
                    break

            cap = dag.capacities.get(node.instrument)
            if cap is None:
                violations.append(
                    RuleViolation(
                        rule_id="VALID_MACHINE_CAPABILITY",
                        message=(
                            f"Node {node.node_id!r} references unmapped instrument "
                            f"{node.instrument!r} (available: {sorted(dag.capacities)})."
                        ),
                        node_id=node.node_id,
                    )
                )
            elif cap <= 0 and node.duration_s > 0.0:
                violations.append(
                    RuleViolation(
                        rule_id="POSITIVE_MACHINE_CAPACITY",
                        message=(
                            f"Node {node.node_id!r} requires positive-duration execution on "
                            f"instrument {node.instrument!r} with capacity={cap}."
                        ),
                        node_id=node.node_id,
                    )
                )

        for edge in dag.edges:
            if edge.src not in nmap or edge.dst not in nmap:
                violations.append(
                    RuleViolation(
                        rule_id="VALID_EDGE_ENDPOINTS",
                        message=f"Edge ({edge.src!r} -> {edge.dst!r}) references missing node.",
                        edge=(edge.src, edge.dst),
                    )
                )
            if edge.min_lag_s < 0.0:
                violations.append(
                    RuleViolation(
                        rule_id="NON_NEGATIVE_MIN_LAG",
                        message=(
                            f"Edge ({edge.src!r} -> {edge.dst!r}) has negative "
                            f"min_lag_s={edge.min_lag_s}."
                        ),
                        edge=(edge.src, edge.dst),
                    )
                )
            if edge.transfer_time_s < 0.0:
                violations.append(
                    RuleViolation(
                        rule_id="NON_NEGATIVE_TRANSFER_TIME",
                        message=(
                            f"Edge ({edge.src!r} -> {edge.dst!r}) has negative "
                            f"transfer_time_s={edge.transfer_time_s}."
                        ),
                        edge=(edge.src, edge.dst),
                    )
                )
            if edge.max_lag_s is not None and edge.max_lag_s < 0.0:
                violations.append(
                    RuleViolation(
                        rule_id="NON_NEGATIVE_MAX_LAG",
                        message=(
                            f"Edge ({edge.src!r} -> {edge.dst!r}) has negative "
                            f"max_lag_s={edge.max_lag_s}."
                        ),
                        edge=(edge.src, edge.dst),
                    )
                )

        return tuple(violations)


@dataclass(frozen=True)
class _DBMConstraintEdge:
    """Difference-bound constraint ``d(dst) - d(src) <= weight_s`` (directed edge ``src -> dst``)."""

    src: str
    dst: str
    weight_s: float
    kind: str
    formula: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "weight_s": round(self.weight_s, 6),
            "kind": self.kind,
            "formula": self.formula,
        }


class FormalTemporalDAGVerifier:
    """Formal verifier for precedence acyclicity, Bernstein race-freedom, and DBM deadlines."""

    def __init__(self, rule_engine: DeterministicWorkcellRuleEngine | None = None) -> None:
        self.rule_engine = rule_engine or DeterministicWorkcellRuleEngine()

    @staticmethod
    def check_topological_rank_certificate(
        dag: ProtocolPrecedenceDAG,
        ranks: Mapping[str, int],
    ) -> bool:
        """Verify ``forall (u, v) in E: ranks[u] < ranks[v]``."""
        nmap = dag.node_map()
        if any(nid not in ranks for nid in nmap):
            return False
        return all(ranks[e.src] < ranks[e.dst] for e in dag.edges if e.src in ranks and e.dst in ranks)

    @staticmethod
    def check_bernstein_race_freedom(
        dag: ProtocolPrecedenceDAG,
        topo: Sequence[str],
    ) -> tuple[dict[str, Any], ...]:
        """Verify all conflicting read/write or write/write node pairs are causally ordered."""
        idx_map = {nid: i for i, nid in enumerate(topo)}
        nmap = dag.node_map()
        adj_idx: list[list[int]] = [[] for _ in topo]
        for edge in dag.edges:
            if edge.src in idx_map and edge.dst in idx_map:
                adj_idx[idx_map[edge.src]].append(idx_map[edge.dst])

        # Exact transitive reachability bitsets computed bottom-up along topological order
        reach_bits: list[int] = [1 << i for i in range(len(topo))]
        for i in range(len(topo) - 1, -1, -1):
            mask = reach_bits[i]
            for j in adj_idx[i]:
                mask |= reach_bits[j]
            reach_bits[i] = mask

        res_users: dict[str, list[tuple[int, bool, bool]]] = defaultdict(list)
        for i, nid in enumerate(topo):
            node = nmap[nid]
            r_set = set(node.reads_resources)
            w_set = set(node.writes_resources)
            for res in sorted(r_set | w_set):
                res_users[res].append((i, res in r_set, res in w_set))

        races: list[dict[str, Any]] = []
        seen_pairs: set[tuple[int, int, str]] = set()
        for res, users in sorted(res_users.items()):
            k = len(users)
            for a_pos in range(k):
                i, r_i, w_i = users[a_pos]
                for b_pos in range(a_pos + 1, k):
                    j, r_j, w_j = users[b_pos]
                    if not (w_i or w_j):
                        continue  # Read-after-read commutes safely
                    ordered = ((reach_bits[i] >> j) & 1) or ((reach_bits[j] >> i) & 1)
                    if not ordered and (i, j, res) not in seen_pairs:
                        seen_pairs.add((i, j, res))
                        if w_i and w_j:
                            haz = "WAW"
                        elif w_i and r_j:
                            haz = "RAW"
                        else:
                            haz = "WAR"
                        races.append(
                            {
                                "node_u": topo[i],
                                "node_v": topo[j],
                                "resource": res,
                                "hazard": haz,
                            }
                        )
        return tuple(races)

    @staticmethod
    def build_dbm_constraints(dag: ProtocolPrecedenceDAG) -> list[_DBMConstraintEdge]:
        """Encode release, deadline, min_lag, transit, and max_lag into DBM inequalities.

        Each constraint ``t(dst) - t(src) <= weight_s`` corresponds to directed edge ``src -> dst``:
          - Release ``t(u) >= r_u`` <=> ``t(0) - t(u) <= -r_u`` (edge ``u -> 0``, weight ``-r_u``)
          - Deadline ``t(u) + dur(u) <= dl_u`` <=> ``t(u) - t(0) <= dl_u - dur(u)`` (edge ``0 -> u``)
          - Min lag ``t(v) >= t(u) + dur(u) + L_min`` <=> ``t(u) - t(v) <= -(dur(u) + L_min)`` (``v -> u``)
          - Max lag ``t(v) <= t(u) + dur(u) + L_max`` <=> ``t(v) - t(u) <= dur(u) + L_max`` (``u -> v``)
        """
        nmap = dag.node_map()
        dbm: list[_DBMConstraintEdge] = []

        for node in dag.nodes:
            u = node.node_id
            rel = node.release_s
            dbm.append(
                _DBMConstraintEdge(
                    src=u,
                    dst=_ORIGIN_VERTEX,
                    weight_s=-rel,
                    kind="release",
                    formula=f"t_start({u}) >= {rel:g}s",
                )
            )
            if node.deadline_s is not None:
                ub = node.deadline_s - node.duration_s
                dbm.append(
                    _DBMConstraintEdge(
                        src=_ORIGIN_VERTEX,
                        dst=u,
                        weight_s=ub,
                        kind="deadline",
                        formula=f"t_end({u}) <= {node.deadline_s:g}s",
                    )
                )

        for edge in dag.edges:
            if edge.src not in nmap or edge.dst not in nmap:
                continue
            u_node = nmap[edge.src]
            eff_min = dag.effective_edge_min_lag_s(edge)
            min_rhs = u_node.duration_s + eff_min
            dbm.append(
                _DBMConstraintEdge(
                    src=edge.dst,
                    dst=edge.src,
                    weight_s=-min_rhs,
                    kind="min_lag",
                    formula=(
                        f"t_start({edge.dst}) >= t_end({edge.src}) + {eff_min:g}s "
                        f"(dur={u_node.duration_s:g}s)"
                    ),
                )
            )
            if edge.max_lag_s is not None:
                max_rhs = u_node.duration_s + edge.max_lag_s
                dbm.append(
                    _DBMConstraintEdge(
                        src=edge.src,
                        dst=edge.dst,
                        weight_s=max_rhs,
                        kind="max_lag",
                        formula=(
                            f"t_start({edge.dst}) <= t_end({edge.src}) + {edge.max_lag_s:g}s "
                            f"(dur={u_node.duration_s:g}s)"
                        ),
                    )
                )
        return dbm

    @classmethod
    def solve_dbm_bellman_ford(
        cls,
        dag: ProtocolPrecedenceDAG,
    ) -> tuple[TemporalScheduleWitness | None, DeadlineCycleCertificate | None]:
        """Solve shortest paths TO ``__origin__`` via Bellman-Ford.

        When feasible, ``d(x) = dist_DBM(x, __origin__)`` satisfies ``d(b) - d(a) <= w(a, b)``
        for every DBM constraint, and ``t_start*(x) = -d(x)`` is the unique component-wise
        minimum (earliest-start) schedule respecting all lower and upper lag/deadline bounds.
        When infeasible, extracts a minimal simple negative cycle ``DeadlineCycleCertificate``.
        """
        vertices = [_ORIGIN_VERTEX] + [n.node_id for n in dag.nodes]
        n_verts = len(vertices)
        dbm_edges = cls.build_dbm_constraints(dag)

        # Compute shortest paths TO _ORIGIN_VERTEX (relax d[e.src] > e.weight_s + d[e.dst]).
        # Initialize d[_ORIGIN_VERTEX] = 0.0 and d[u] = 0.0 (equivalent to virtual sink at 0)
        # while tracking exact shortest paths to _ORIGIN_VERTEX.
        dist_to_origin: dict[str, float] = {v: float("inf") for v in vertices}
        dist_to_origin[_ORIGIN_VERTEX] = 0.0
        next_hop: dict[str, tuple[str, _DBMConstraintEdge]] = {}

        # Also maintain general negative-cycle detector initialized at 0.0 across all components
        pot: dict[str, float] = {v: 0.0 for v in vertices}
        pred_edge: dict[str, _DBMConstraintEdge] = {}
        last_updated: str | None = None

        for iteration in range(n_verts):
            last_updated = None
            updated_to_z = False
            for e in dbm_edges:
                if dist_to_origin[e.dst] < float("inf"):
                    cand_to_z = e.weight_s + dist_to_origin[e.dst]
                    if cand_to_z < dist_to_origin[e.src] - _EPS:
                        dist_to_origin[e.src] = cand_to_z
                        next_hop[e.src] = (e.dst, e)
                        updated_to_z = True

                cand_pot = pot[e.src] + e.weight_s
                if cand_pot < pot[e.dst] - _EPS:
                    pot[e.dst] = cand_pot
                    pred_edge[e.dst] = e
                    last_updated = e.dst

            if last_updated is None and not updated_to_z and iteration > 0:
                break

        if last_updated is not None:
            # Walk back n_verts steps along pred_edge to land strictly inside the negative cycle
            cur = last_updated
            for _ in range(n_verts):
                cur = pred_edge[cur].src

            # Trace forward in reverse-predecessor order to extract an elementary simple cycle
            visited_pos: dict[str, int] = {}
            chain_edges: list[_DBMConstraintEdge] = []
            walk = cur
            while walk not in visited_pos:
                visited_pos[walk] = len(chain_edges)
                pe = pred_edge[walk]
                chain_edges.append(pe)
                walk = pe.src

            cyc_slice = list(reversed(chain_edges[visited_pos[walk] :]))
            cyc_verts = [cyc_slice[0].src] + [ce.dst for ce in cyc_slice]
            total_w = round(sum(ce.weight_s for ce in cyc_slice), 6)
            cert = DeadlineCycleCertificate(
                cycle_vertices=tuple(cyc_verts),
                cycle_constraints=tuple(ce.to_dict() for ce in cyc_slice),
                total_cycle_weight_s=total_w,
            )
            return None, cert

        nmap = dag.node_map()
        potentials: dict[str, float] = {}
        starts: dict[str, float] = {}
        ends: dict[str, float] = {}
        for v in vertices:
            d_val = dist_to_origin[v]
            if not math.isfinite(d_val):
                d_val = 0.0
            t_val = -d_val
            potentials[v] = 0.0 if abs(t_val) <= _EPS else round(t_val, 6)

        # Independent machine-check of every DBM difference inequality d(dst) - d(src) <= w
        for e in dbm_edges:
            lhs = potentials[e.dst] - potentials[e.src]
            if lhs > e.weight_s + 1e-5:
                raise ProtocolDAGError(
                    f"Internal DBM witness check failed on {e.formula}: {lhs} > {e.weight_s}."
                )

        for node in dag.nodes:
            nid = node.node_id
            s_clean = potentials[nid]
            starts[nid] = s_clean
            ends[nid] = round(s_clean + nmap[nid].duration_s, 6)

        makespan = round(max(ends.values(), default=0.0), 6)
        witness = TemporalScheduleWitness(
            start_times_s=starts,
            end_times_s=ends,
            potentials_s=potentials,
            makespan_s=makespan,
        )
        return witness, None

    def verify(self, dag: ProtocolPrecedenceDAG) -> DAGVerificationReport:
        """Run all deterministic rules, rank witness, Bernstein confluence, and DBM verification."""
        rule_violations = self.rule_engine.evaluate(dag)

        cycle = dag.find_cycle()
        topo: tuple[str, ...] = ()
        ranks: dict[str, int] | None = None
        rank_ok = False
        races: tuple[dict[str, Any], ...] = ()
        cp_s: float | None = None

        if cycle is None and not any(
            rv.rule_id == "VALID_EDGE_ENDPOINTS" for rv in rule_violations
        ):
            topo = dag.topological_order()
            ranks = dag.topological_ranks()
            rank_ok = self.check_topological_rank_certificate(dag, ranks)
            races = self.check_bernstein_race_freedom(dag, topo)
            cp_s = dag.critical_path_s

        witness: TemporalScheduleWitness | None = None
        cert: DeadlineCycleCertificate | None = None
        dbm_ok = False
        if not any(
            rv.rule_id in ("VALID_EDGE_ENDPOINTS", "NON_NEGATIVE_DURATION")
            for rv in rule_violations
        ):
            witness, cert = self.solve_dbm_bellman_ford(dag)
            dbm_ok = witness is not None and cert is None

        verified = (
            len(rule_violations) == 0
            and cycle is None
            and rank_ok
            and len(races) == 0
            and dbm_ok
        )
        return DAGVerificationReport(
            verified=verified,
            rule_violations=rule_violations,
            topological_ranks=ranks,
            rank_certificate_valid=rank_ok,
            cycle_witness=cycle,
            bernstein_races=races,
            race_free=(len(races) == 0 and cycle is None),
            dbm_feasible=dbm_ok,
            schedule_witness=witness,
            deadline_cycle_certificate=cert,
            critical_path_s=cp_s,
        )


# ---------------------------------------------------------------------------
# Capacity-Aware DAG Scheduler + labshift Evaluator Integration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DAGScheduleResult:
    """Capacity- and window-feasible schedule on a ``ProtocolPrecedenceDAG`` + ``labshift`` metrics."""

    feasible: bool
    start_times_s: dict[str, int]
    end_times_s: dict[str, int]
    makespan_s: int
    critical_path_s: float
    labshift_instance: Instance
    labshift_schedule: Schedule
    labshift_check: CheckResult
    labshift_metrics: Metrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "start_times_s": dict(self.start_times_s),
            "end_times_s": dict(self.end_times_s),
            "makespan_s": self.makespan_s,
            "critical_path_s": self.critical_path_s,
            "labshift_feasible": self.labshift_check.feasible,
            "labshift_makespan": self.labshift_metrics.makespan,
            "labshift_lower_bound": self.labshift_metrics.lower_bound,
            "labshift_violations": len(self.labshift_check.violations),
        }


def _decompose_dag_into_chains(dag: ProtocolPrecedenceDAG) -> list[list[str]]:
    """Partition DAG nodes into vertex-disjoint directed chains for ``labshift`` Job projection."""
    topo = dag.topological_order()
    adj: dict[str, list[DAGEdge]] = defaultdict(list)
    for edge in dag.edges:
        adj[edge.src].append(edge)

    # Prefer chaining along max_lag-coupled or same-vessel edges first
    for u in adj:
        adj[u].sort(
            key=lambda e: (
                0 if e.max_lag_s is not None else 1,
                0 if e.hazard in ("JOB_CHAIN", "RAW", "WAW") else 1,
                e.dst,
            )
        )

    visited: set[str] = set()
    chains: list[list[str]] = []
    for nid in topo:
        if nid in visited:
            continue
        chain = [nid]
        visited.add(nid)
        cur = nid
        while True:
            nxt_edge = next((e for e in adj[cur] if e.dst not in visited), None)
            if nxt_edge is None:
                break
            chain.append(nxt_edge.dst)
            visited.add(nxt_edge.dst)
            cur = nxt_edge.dst
        chains.append(chain)
    return chains


def schedule_protocol_dag(
    dag: ProtocolPrecedenceDAG,
    *,
    verifier: FormalTemporalDAGVerifier | None = None,
) -> DAGScheduleResult:
    """Schedule a ``ProtocolPrecedenceDAG`` under finite station capacities and ``max_lag_s`` windows,
    evaluating the result directly through ``labshift``'s ``check_schedule`` & ``compute_metrics``.
    """
    ver = verifier or FormalTemporalDAGVerifier()
    report = ver.verify(dag)
    nmap = dag.node_map()

    chains = _decompose_dag_into_chains(dag) if dag.find_cycle() is None else [[n.node_id] for n in dag.nodes]
    edge_lookup = {(e.src, e.dst): e for e in dag.edges}

    jobs: list[Job] = []
    node_to_job_op: dict[str, tuple[str, int]] = {}
    for c_idx, chain in enumerate(chains):
        jid = f"{dag.dag_id}_branch_{c_idx + 1:02d}"
        ops: list[Operation] = []
        first_node = nmap[chain[0]]
        last_node = nmap[chain[-1]]
        rel_int = max(0, int(math.ceil(first_node.release_s)))
        dl_int = int(math.floor(last_node.deadline_s)) if last_node.deadline_s is not None else None
        if dl_int is not None and dl_int < rel_int:
            dl_int = rel_int

        for pos, nid in enumerate(chain):
            node = nmap[nid]
            dur_int = max(1, int(math.ceil(node.duration_s)))
            min_w = 0
            max_w: int | None = None
            trans_w = 0
            if pos > 0:
                prev_nid = chain[pos - 1]
                edge = edge_lookup.get((prev_nid, nid))
                if edge is not None:
                    min_w = max(0, int(math.ceil(edge.min_lag_s)))
                    trans_w = max(0, int(math.ceil(edge.transfer_time_s)))
                    if edge.max_lag_s is not None:
                        max_w = max(max(min_w, trans_w), int(math.floor(edge.max_lag_s)))
            ops.append(
                Operation(
                    name=f"{nid}:{node.op}",
                    instrument=node.instrument,
                    duration=dur_int,
                    min_wait=min_w,
                    max_wait=max_w,
                    transfer_time=trans_w,
                    setup_tag=node.setup_tag,
                )
            )
            node_to_job_op[nid] = (jid, pos)

        jobs.append(Job(job_id=jid, ops=tuple(ops), release=rel_int, deadline=dl_int))

    caps = {k: max(0, int(v)) for k, v in dag.capacities.items()}
    for n in dag.nodes:
        caps.setdefault(n.instrument, 1)
    transit_int = {
        s: {d: int(math.ceil(val)) for d, val in row.items()}
        for s, row in dag.transit_matrix_s.items()
    }
    ls_instance = Instance(
        name=dag.dag_id,
        capacities=caps,
        jobs=tuple(jobs),
        transit_matrix=transit_int if transit_int else None,
        blocking_handoff=False,
    )

    if not report.verified or report.schedule_witness is None:
        empty_sched = Schedule(
            instance_name=ls_instance.name,
            solver="dag_dbm_scheduler",
            ops=(),
            status="INFEASIBLE",
            solve_time_s=0.0,
        )
        chk = check_schedule(ls_instance, empty_sched)
        met = compute_metrics(ls_instance, empty_sched, check=chk)
        return DAGScheduleResult(
            feasible=False,
            start_times_s={},
            end_times_s={},
            makespan_s=0,
            critical_path_s=report.critical_path_s or 0.0,
            labshift_instance=ls_instance,
            labshift_schedule=empty_sched,
            labshift_check=chk,
            labshift_metrics=met,
        )

    t0 = time.perf_counter()
    topo = dag.topological_order()
    incoming: dict[str, list[DAGEdge]] = defaultdict(list)
    for edge in dag.edges:
        incoming[edge.dst].append(edge)

    # Coupled topological list scheduling with DBM-propagated backward slack tightening
    working_dag = dag
    dbm_starts = dict(report.schedule_witness.start_times_s)
    trackers = {inst: _PoolTracker(ls_instance, inst) for inst in ls_instance.capacities}

    starts_int: dict[str, int] = {}
    ends_int: dict[str, int] = {}
    units_assigned: dict[str, int | None] = {}

    idx = 0
    repair_steps = 0
    max_repair_steps = max(8, 4 * len(topo))
    capacity_window_failed = False

    while idx < len(topo):
        nid = topo[idx]
        node = nmap[nid]
        dur_int = max(1, int(math.ceil(node.duration_s)))
        lo = max(int(math.ceil(node.release_s)), int(math.ceil(dbm_starts[nid])))
        hi = int(math.floor(node.deadline_s)) - dur_int if node.deadline_s is not None else 10**12

        tight_pred: tuple[str, int] | None = None
        for edge in incoming[nid]:
            eff_min = int(math.ceil(dag.effective_edge_min_lag_s(edge)))
            lo = max(lo, ends_int[edge.src] + eff_min)
            if edge.max_lag_s is not None:
                cand_hi = ends_int[edge.src] + int(math.floor(edge.max_lag_s))
                if cand_hi < hi:
                    hi = cand_hi
                    tight_pred = (edge.src, int(math.floor(edge.max_lag_s)))

        s_cand, u_idx, _ = trackers[node.instrument].earliest_slot(lo, dur_int, node.setup_tag)

        if s_cand > hi and tight_pred is not None and repair_steps < max_repair_steps:
            repair_steps += 1
            pred_id, max_lag_int = tight_pred
            needed_pred_end = s_cand - max_lag_int
            pred_node = nmap[pred_id]
            pred_dur = max(1, int(math.ceil(pred_node.duration_s)))
            new_pred_rel = float(max(int(math.ceil(dbm_starts[pred_id])), needed_pred_end - pred_dur))
            updated_nodes = tuple(
                DAGNode(
                    node_id=n.node_id,
                    op=n.op,
                    instrument=n.instrument,
                    duration_s=n.duration_s,
                    reads_resources=n.reads_resources,
                    writes_resources=n.writes_resources,
                    volume_deltas_nl=n.volume_deltas_nl,
                    release_s=max(n.release_s, new_pred_rel) if n.node_id == pred_id else n.release_s,
                    deadline_s=n.deadline_s,
                    setup_tag=n.setup_tag,
                    metadata=n.metadata,
                )
                for n in working_dag.nodes
            )
            working_dag = ProtocolPrecedenceDAG(
                dag_id=working_dag.dag_id,
                nodes=updated_nodes,
                edges=working_dag.edges,
                capacities=working_dag.capacities,
                transit_matrix_s=working_dag.transit_matrix_s,
                schema_version=working_dag.schema_version,
                metadata=working_dag.metadata,
            )
            new_wit, new_cert = ver.solve_dbm_bellman_ford(working_dag)
            if new_wit is None or new_cert is not None:
                capacity_window_failed = True
            else:
                dbm_starts = dict(new_wit.start_times_s)
                trackers = {inst: _PoolTracker(ls_instance, inst) for inst in ls_instance.capacities}
                starts_int.clear()
                ends_int.clear()
                units_assigned.clear()
                idx = 0
                continue

        if s_cand > hi:
            capacity_window_failed = True

        trackers[node.instrument].push_interval(s_cand, s_cand + dur_int, u_idx, node.setup_tag)
        starts_int[nid] = s_cand
        ends_int[nid] = s_cand + dur_int
        units_assigned[nid] = (
            u_idx if (u_idx is not None and ls_instance.capacities.get(node.instrument, 0) > 1) else None
        )
        idx += 1

    sched_ops: list[ScheduledOp] = []
    for nid in topo:
        jid, op_i = node_to_job_op[nid]
        node = nmap[nid]
        sched_ops.append(
            ScheduledOp(
                job_id=jid,
                op_index=op_i,
                name=f"{nid}:{node.op}",
                instrument=node.instrument,
                start=starts_int[nid],
                end=ends_int[nid],
                unit_index=units_assigned[nid],
            )
        )

    ls_sched = Schedule(
        instance_name=ls_instance.name,
        solver="dag_dbm_scheduler",
        ops=tuple(sched_ops),
        status="OK",
        solve_time_s=time.perf_counter() - t0,
        best_bound=dag.critical_path_s,
    )
    ls_chk = check_schedule(ls_instance, ls_sched)
    if not ls_chk.feasible and len(dag.edges) == sum(max(0, len(c) - 1) for c in chains):
        # Pure job-forest fallback to solve_greedy_repair
        ls_sched = solve_greedy_repair(ls_instance)
        ls_chk = check_schedule(ls_instance, ls_sched)
    ls_met = compute_metrics(ls_instance, ls_sched, check=ls_chk)

    # Also verify cross-branch DAG edges not inside the same chain
    cross_ok = not capacity_window_failed
    for edge in dag.edges:
        wait = starts_int[edge.dst] - ends_int[edge.src]
        eff_min = int(math.ceil(dag.effective_edge_min_lag_s(edge)))
        if wait < eff_min:
            cross_ok = False
        if edge.max_lag_s is not None and wait > int(math.floor(edge.max_lag_s)):
            cross_ok = False

    makespan_int = max(ends_int.values(), default=0)
    return DAGScheduleResult(
        feasible=(ls_chk.feasible and cross_ok),
        start_times_s=starts_int,
        end_times_s=ends_int,
        makespan_s=makespan_int,
        critical_path_s=dag.critical_path_s,
        labshift_instance=ls_instance,
        labshift_schedule=ls_sched,
        labshift_check=ls_chk,
        labshift_metrics=ls_met,
    )


# ---------------------------------------------------------------------------
# LLM Non-Standard SOP / Workcell Note Parser + CEGAR Repair Loop
# ---------------------------------------------------------------------------


WORKCELL_SOP_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["dag_id", "nodes", "edges", "capacities"],
    "properties": {
        "dag_id": {"type": "string"},
        "capacities": {"type": "object", "additionalProperties": {"type": "integer"}},
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["node_id", "op", "instrument", "duration_s"],
                "properties": {
                    "node_id": {"type": "string"},
                    "op": {"type": "string"},
                    "instrument": {"type": "string"},
                    "duration_s": {"type": "number"},
                    "reads_resources": {"type": "array", "items": {"type": "string"}},
                    "writes_resources": {"type": "array", "items": {"type": "string"}},
                    "release_s": {"type": "number"},
                    "deadline_s": {"type": ["number", "null"]},
                },
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["src", "dst"],
                "properties": {
                    "src": {"type": "string"},
                    "dst": {"type": "string"},
                    "hazard": {"type": "string"},
                    "resource": {"type": ["string", "null"]},
                    "min_lag_s": {"type": "number"},
                    "max_lag_s": {"type": ["number", "null"]},
                },
            },
        },
    },
}


class WorkcellLLMBackend(Protocol):
    """Pluggable structured-JSON LLM backend protocol for ``WorkcellLLMProtocolCompiler``."""

    def extract_dag_payload(
        self,
        sop_text: str,
        *,
        capacities: Mapping[str, int] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Extract or repair a ``ProtocolPrecedenceDAG`` JSON payload from ``sop_text``."""


class OpenAICompatibleSOPClient:
    """Stdlib HTTPS OpenAI-compatible structured JSON-schema client."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout_s = timeout_s

    def extract_dag_payload(
        self,
        sop_text: str,
        *,
        capacities: Mapping[str, int] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ProtocolDAGError("OPENAI_API_KEY is required for OpenAICompatibleSOPClient.")
        sys_msg = (
            "Compile the laboratory workcell SOP into an autolab-protocol-dag/v1 JSON object. "
            "Extract parallel branches ('meanwhile'), max_lag_s deadlines, and resource hazards. "
            "Never hallucinate numeric durations for vague phrases like 'for a while'."
        )
        user_msg = f"SOP:\n{sop_text}\nCapacities: {dict(capacities or {})}"
        if cegar_feedback:
            user_msg += f"\n\nVerifier counterexample to repair:\n{cegar_feedback}\nPrevious:\n{json.dumps(dict(previous_payload or {}))}"

        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "workcell_protocol_dag",
                    "schema": WORKCELL_SOP_JSON_SCHEMA,
                },
            },
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        content = parsed["choices"][0]["message"]["content"]
        return dict(json.loads(content))


class GeminiSOPClient:
    """Stdlib HTTPS Google Gemini structured JSON-schema client."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout_s = timeout_s

    def extract_dag_payload(
        self,
        sop_text: str,
        *,
        capacities: Mapping[str, int] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ProtocolDAGError("GEMINI_API_KEY is required for GeminiSOPClient.")
        prompt = f"Compile this workcell SOP into autolab-protocol-dag/v1 JSON:\n{sop_text}"
        if cegar_feedback:
            prompt += f"\nRepair verifier counterexamples:\n{cegar_feedback}\nPrevious:\n{json.dumps(dict(previous_payload or {}))}"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        text = parsed["candidates"][0]["content"]["parts"][0]["text"]
        return dict(json.loads(text))


class AnthropicSOPClient:
    """Stdlib HTTPS Anthropic Messages API structured tool-JSON client."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.timeout_s = timeout_s

    def extract_dag_payload(
        self,
        sop_text: str,
        *,
        capacities: Mapping[str, int] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ProtocolDAGError("ANTHROPIC_API_KEY is required for AnthropicSOPClient.")
        prompt = f"Compile this workcell SOP into autolab-protocol-dag/v1 JSON:\n{sop_text}"
        if cegar_feedback:
            prompt += f"\nRepair verifier counterexamples:\n{cegar_feedback}"
        body = {
            "model": self.model,
            "max_tokens": 4096,
            "tools": [
                {
                    "name": "emit_protocol_dag",
                    "description": "Emit canonical autolab-protocol-dag/v1 JSON",
                    "input_schema": WORKCELL_SOP_JSON_SCHEMA,
                }
            ],
            "tool_choice": {"type": "tool", "name": "emit_protocol_dag"},
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        for block in parsed.get("content", ()):
            if block.get("type") == "tool_use" and block.get("name") == "emit_protocol_dag":
                return dict(block["input"])
        raise ProtocolDAGError("Anthropic response did not return emit_protocol_dag tool input.")


class CallableSOPClient:
    """Adapter wrapping a Python callable ``fn(sop_text, feedback, prev) -> dict`` for testing."""

    def __init__(
        self,
        fn: Callable[[str, str | None, Mapping[str, Any] | None], dict[str, Any]],
    ) -> None:
        self._fn = fn

    def extract_dag_payload(
        self,
        sop_text: str,
        *,
        capacities: Mapping[str, int] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        _ = capacities
        return self._fn(sop_text, cegar_feedback, previous_payload)


_INSTRUMENT_SYNONYMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:^|[\s_-])plate[\s_-]+washer(?:$|[\s_-])", re.IGNORECASE), "washer"),
    (re.compile(r"(?:^|[\s_-])washer(?:$|[\s_-])|\bwash\b", re.IGNORECASE), "washer"),
    (re.compile(r"(?:^|[\s_-])plate[\s_-]+reader(?:$|[\s_-])", re.IGNORECASE), "plate_reader"),
    (re.compile(r"(?:^|[\s_-])reader(?:$|[\s_-])|\bread\b|\bmeasure\b", re.IGNORECASE), "plate_reader"),
    (re.compile(r"(?:^|[\s_-])heater(?:$|[\s_-])", re.IGNORECASE), "heater"),
    (re.compile(r"(?:^|[\s_-])incubator(?:$|[\s_-])", re.IGNORECASE), "incubator"),
    (re.compile(r"\bincubat(?:e|ion|ing)\b|\bthermocycle\b", re.IGNORECASE), "incubator"),
    (re.compile(r"\bequilibrat(?:e|ion|ing)\b", re.IGNORECASE), "heater"),
    (re.compile(r"\bcentrifug(?:e|ing)\b|\bspin(?:\s+down)?\b|\bpellet\b", re.IGNORECASE), "centrifuge"),
    (re.compile(r"(?:^|[\s_-])raman(?:$|[\s_-])", re.IGNORECASE), "raman_spectrometer"),
    (re.compile(r"(?:^|[\s_-])lc[-_\s]?ms(?:$|[\s_-])", re.IGNORECASE), "lc_ms"),
    (re.compile(r"\bdispens(?:e|ing)\b|\bpipett(?:e|ing)\b|\baliquot\b|\bmix\b|\badd\b", re.IGNORECASE), "liquid_handler"),
)


def _canonical_op_and_instrument(
    clause: str,
    available_caps: Mapping[str, int] | None,
) -> tuple[str, str]:
    main_clause = re.sub(
        r"^(?:within\s+(?:at\s+most\s+)?|at\s+most\s+|no\s+more\s+than\s+|<=?\s*)"
        r"\d+(?:\.\d+)?\s*[a-zA-Z]+\s+after\s+[a-zA-Z0-9_]+(?:\s+ends|\s+completes)?\s*,?\s*",
        "",
        clause.strip(),
        flags=re.IGNORECASE,
    )
    low = main_clause.lower()
    op = "execute"
    for verb in (
        "incubate",
        "equilibrate",
        "wash",
        "transfer",
        "centrifuge",
        "spin",
        "read",
        "measure",
        "dispense",
        "mix",
        "add",
        "raman",
    ):
        stem = verb[:-1] if verb.endswith("e") else verb
        if re.search(rf"\b(?:{verb}|{stem}(?:s|d|ed|ing|ion))\b", low):
            op = "centrifuge" if verb == "spin" else ("plate_read" if verb in ("read", "measure") else verb)
            break

    # Check if explicit named station like H1, W1, R1, C1 matches declared capacities
    if available_caps:
        for cap_key in available_caps:
            if re.search(rf"\b{re.escape(cap_key)}\b", clause, re.IGNORECASE):
                return op, cap_key

    # Check specific station IDs such as heater H1 -> heater_H1 or washer W1 -> washer
    heater_m = re.search(r"\bheater\s+([A-Za-z]\d+)\b", clause, re.IGNORECASE)
    if heater_m and (not available_caps or f"heater_{heater_m.group(1)}" in available_caps or "heater" not in available_caps):
        cand = f"heater_{heater_m.group(1)}"
        if not available_caps or cand in available_caps:
            return op, cand

    washer_m = re.search(r"\b(?:plate\s+)?washer\s+([A-Za-z]\d+)\b", clause, re.IGNORECASE)
    if washer_m and available_caps and f"washer_{washer_m.group(1)}" in available_caps:
        return (op if op != "transfer" else "wash"), f"washer_{washer_m.group(1)}"

    for pat, inst in _INSTRUMENT_SYNONYMS:
        if pat.search(clause):
            if inst == "washer" and op == "transfer":
                op = "wash"
            if inst == "plate_reader" and op == "transfer":
                op = "plate_read"
            return op, inst

    return op, "liquid_handler"


def _extract_clause_resources(clause: str, known_buffers: set[str], op: str, inst: str) -> tuple[list[str], list[str]]:
    reads: list[str] = []
    writes: list[str] = []

    for pm in re.finditer(r"\bplate\s+([A-Za-z0-9_]+)\b|\b(P\d+)\b", clause, re.IGNORECASE):
        pid = (pm.group(1) or pm.group(2) or "").upper()
        if pid:
            tok = f"plate:{pid}"
            reads.append(tok)
            writes.append(tok)

    for vm in re.finditer(r"\b(?:vessel|flask|reactor|tube)\s+([A-Za-z0-9_]+)\b", clause, re.IGNORECASE):
        vid = vm.group(1)
        tok = f"vessel:{vid}"
        reads.append(tok)
        writes.append(tok)

    buf_m = re.search(r"\b(wash\s+buffer|lysis\s+buffer|elution\s+buffer|substrate\s+buffer|buffer)\b", clause, re.IGNORECASE)
    if buf_m:
        bname = re.sub(r"\s+", "_", buf_m.group(1).strip().lower())
        tok = f"reagent:{bname}"
        reads.append(tok)
        if op in ("equilibrate", "prepare", "mix", "heat"):
            writes.append(tok)
            known_buffers.add(tok)
    elif ("washer" in inst or op == "wash") and "reagent:wash_buffer" in known_buffers:
        # Plate washer step consumes the equilibrated wash buffer prepared on the parallel branch
        reads.append("reagent:wash_buffer")

    if not reads and not writes:
        reads.append("workpiece:default")
        writes.append("workpiece:default")
    return reads, writes


def _extract_clause_duration_s(clause: str, op: str) -> tuple[float, bool]:
    """Return ``(duration_s, is_vague)`` from a single SOP clause."""
    for pat in _VAGUE_DURATION_PATTERNS:
        if pat.search(clause):
            return 60.0, True

    # Strip "within at most X" / "after X" lag prefixes so we match the step's own duration
    cleaned = re.sub(
        r"\b(?:within\s+(?:at\s+most\s+)?|at\s+most\s+|no\s+more\s+than\s+|<=?\s*)"
        r"\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hours)\b",
        " ",
        clause,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\bafter\s+(?:waiting\s+)?(?:at\s+least\s+|>=?\s*)?"
        r"\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hours)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )

    dur_m = re.search(
        r"\bfor\s+(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b",
        cleaned,
        re.IGNORECASE,
    )
    if dur_m is None:
        dur_m = re.search(
            r"\((\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\)",
            cleaned,
            re.IGNORECASE,
        )
    if dur_m is not None:
        val = float(dur_m.group(1))
        unit = dur_m.group(2).lower()
        return round(val * _TIME_UNIT_TO_SECONDS[unit], 6), False

    if re.search(r"\b(?:overnight|o/n)\b", cleaned, re.IGNORECASE):
        return 43200.0, False

    if op in ("transfer", "wash", "plate_read", "dispense"):
        # Short robotic transfer/wash/read action when no explicit 'for X min' is written
        defaults = {"transfer": 60.0, "wash": 120.0, "plate_read": 120.0, "dispense": 45.0}
        return defaults[op], False

    # Timed step (e.g. "Incubate plate P1 at 37C" with no duration at all) is underspecified!
    if op in ("incubate", "equilibrate", "centrifuge"):
        return 0.0, True

    return 60.0, False


def _extract_temporal_lags(clause: str) -> tuple[float, float | None, str | None]:
    """Extract ``(min_lag_s, max_lag_s, anchor_keyword)`` from lag phrases in ``clause``."""
    min_lag = 0.0
    max_lag: float | None = None
    anchor: str | None = None

    max_m = re.search(
        r"(?:within\s+(?:at\s+most\s+)?|at\s+most\s+|no\s+more\s+than\s+|immediately\s*\(\s*<=?\s*|<=?\s*)"
        r"(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)"
        r"(?:\s*\)?\s*after\s+([a-zA-Z_]+))?",
        clause,
        re.IGNORECASE,
    )
    if max_m is not None:
        max_lag = round(
            float(max_m.group(1)) * _TIME_UNIT_TO_SECONDS[max_m.group(2).lower()],
            6,
        )
        if max_m.group(3):
            anchor = max_m.group(3).lower()

    min_m = re.search(
        r"(?:at\s+least\s+|wait\s+(?:at\s+least\s+)?|>=?\s*)"
        r"(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)",
        clause,
        re.IGNORECASE,
    )
    if min_m is not None:
        min_lag = round(
            float(min_m.group(1)) * _TIME_UNIT_TO_SECONDS[min_m.group(2).lower()],
            6,
        )

    return min_lag, max_lag, anchor


def _apply_cegar_structural_repairs(
    payload: Mapping[str, Any],
    feedback: str,
    capacities: Mapping[str, int] | None,
) -> dict[str, Any]:
    """Deterministic counterexample-guided graph repairer for structural LLM draft errors."""
    repaired = json.loads(json.dumps(dict(payload)))
    caps = dict(repaired.get("capacities", {}))
    if capacities:
        for k, v in capacities.items():
            caps[str(k)] = int(v)

    nodes_raw: list[dict[str, Any]] = list(repaired.get("nodes", []))
    edges_raw: list[dict[str, Any]] = list(repaired.get("edges", []))

    # 1. Repair unmapped machine capability aliases (e.g. "plate_washer_W1" -> "washer")
    if "[RULE:VALID_MACHINE_CAPABILITY]" in feedback:
        for n in nodes_raw:
            inst = str(n.get("instrument", ""))
            if inst not in caps:
                _, mapped = _canonical_op_and_instrument(inst, caps if caps else None)
                if mapped in caps:
                    n["instrument"] = mapped
                else:
                    caps[inst] = 1
        repaired["capacities"] = caps

    # 2. Break precedence cycles by dropping back-edges relative to node list order
    if "[CYCLE]" in feedback:
        pos_map = {str(n["node_id"]): idx for idx, n in enumerate(nodes_raw)}
        cleaned_edges: list[dict[str, Any]] = []
        for e in edges_raw:
            edge_u, edge_v = str(e["src"]), str(e["dst"])
            if edge_u == edge_v:
                continue
            if pos_map.get(edge_u, 0) > pos_map.get(edge_v, 0):
                # Flip inverted retroactive edge to forward causal direction
                flipped = dict(e)
                flipped["src"], flipped["dst"] = edge_v, edge_u
                cleaned_edges.append(flipped)
            else:
                cleaned_edges.append(e)
        edges_raw = cleaned_edges

    # 3. Repair missing Bernstein hazard edges by adding canonical RAW/WAR/WAW edges
    if "[BERNSTEIN_RACE:" in feedback:
        temp_nodes = [DAGNode.from_dict(n) for n in nodes_raw]
        bern_edges = build_bernstein_hazard_edges(temp_nodes)
        existing_pairs = {(str(e["src"]), str(e["dst"])) for e in edges_raw}
        for be in bern_edges:
            if (be.src, be.dst) not in existing_pairs and (be.dst, be.src) not in existing_pairs:
                edges_raw.append(be.to_dict())
                existing_pairs.add((be.src, be.dst))

    repaired["nodes"] = nodes_raw
    repaired["edges"] = edges_raw
    repaired["capacities"] = caps
    return repaired


class OfflineWorkcellSOPBackend:
    """Rich deterministic natural-language SOP parser supporting parallel branches, retroactive
    clauses, bounded repeats, shorthand temperatures, ``max_lag_s`` windows, and CEGAR repair.
    """

    def extract_dag_payload(
        self,
        sop_text: str,
        *,
        capacities: Mapping[str, int] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if cegar_feedback and previous_payload is not None:
            return _apply_cegar_structural_repairs(previous_payload, cegar_feedback, capacities)

        text = sop_text.strip()
        if not text:
            raise ProtocolDAGError("SOP text cannot be empty.")

        raw_sentences = [
            seg.strip()
            for seg in re.split(r"[;\n]+|(?<!\d)\.(?!\d)\s*", text)
            if seg and seg.strip()
        ]

        # Expand retroactive "Do B after <gerund> A" and "Prior to B, do A" within a sentence
        ordered_clauses: list[tuple[str, bool]] = []
        for sent in raw_sentences:
            is_parallel = bool(
                re.match(
                    r"^(?:meanwhile|in\s+parallel|concurrently|at\s+the\s+same\s+time|separately)\b",
                    sent,
                    re.IGNORECASE,
                )
            )
            clean_sent = re.sub(
                r"^(?:meanwhile|in\s+parallel|concurrently|at\s+the\s+same\s+time|separately)\s*,?\s*",
                "",
                sent,
                flags=re.IGNORECASE,
            )

            # Retroactivegerund: "<Main clause> after <gerund clause>" (excluding "within X after <noun> ends")
            retro_m = re.match(
                r"^(?!within\b|at\s+most\b|no\s+more\s+than\b)(.+?)\s+after\s+"
                r"((?:incubating|equilibrating|washing|centrifuging|spinning|mixing|heating|cooling|preparing|adding)\b.+)$",
                clean_sent,
                re.IGNORECASE,
            )
            if retro_m is not None:
                later_c = retro_m.group(1).strip()
                earlier_c = retro_m.group(2).strip()
                ordered_clauses.append((earlier_c, is_parallel))
                ordered_clauses.append((later_c, False))
                continue

            ordered_clauses.append((clean_sent, is_parallel))

        caps: dict[str, int] = (
            {str(k): int(v) for k, v in capacities.items()}
            if capacities is not None
            else {inst: (2 if inst == "incubator" else 1) for inst in BASELINE_INSTRUMENTS}
        )

        nodes: list[DAGNode] = []
        explicit_edges: list[DAGEdge] = []
        known_buffers: set[str] = set()
        op_history: list[tuple[str, str]] = []  # (node_id, op)

        step_idx = 0
        for clause, is_parallel in ordered_clauses:
            # Check bounded repeat e.g. "Wash plate P1 3x for 60s"
            rep_m = re.search(r"\b(\d+)\s*(?:x|times)\b", clause, re.IGNORECASE)
            repeats = int(rep_m.group(1)) if rep_m is not None else 1

            op, inst = _canonical_op_and_instrument(clause, capacities)
            caps.setdefault(inst, 1)
            dur_s, is_vague = _extract_clause_duration_s(clause, op)
            min_lag, max_lag, anchor_kw = _extract_temporal_lags(clause)
            reads, writes = _extract_clause_resources(clause, known_buffers, op, inst)
            temp_c = parse_temperature_c(clause)

            prev_rep_id: str | None = None
            for r_i in range(repeats):
                step_idx += 1
                nid = f"sop_{step_idx:02d}_{op}"
                meta: dict[str, Any] = {
                    "raw_clause": clause,
                    "parallel_branch": is_parallel,
                }
                if is_vague:
                    meta["vague_duration"] = True
                if temp_c is not None:
                    meta["temp_c"] = temp_c
                if repeats > 1:
                    meta["repeat_index"] = r_i + 1

                node = DAGNode(
                    node_id=nid,
                    op=op,
                    instrument=inst,
                    duration_s=dur_s,
                    reads_resources=tuple(reads),
                    writes_resources=tuple(writes),
                    metadata=meta,
                )
                nodes.append(node)

                if r_i == 0 and (min_lag > 0.0 or max_lag is not None):
                    target_src: str | None = None
                    if anchor_kw:
                        for prev_nid, prev_op in reversed(op_history):
                            if anchor_kw.startswith(prev_op[:5]) or prev_op.startswith(anchor_kw[:5]):
                                target_src = prev_nid
                                break
                    if target_src is None:
                        # Match most recent node sharing a read resource
                        for prev_node in reversed(nodes[:-1]):
                            if set(prev_node.writes_resources) & set(reads):
                                target_src = prev_node.node_id
                                break
                    if target_src is None and len(nodes) >= 2:
                        target_src = nodes[-2].node_id
                    if target_src is not None:
                        explicit_edges.append(
                            DAGEdge(
                                src=target_src,
                                dst=nid,
                                hazard="TEMPORAL",
                                min_lag_s=min_lag,
                                max_lag_s=max_lag,
                            )
                        )
                elif prev_rep_id is not None:
                    explicit_edges.append(
                        DAGEdge(src=prev_rep_id, dst=nid, hazard="LOOP_ORDER")
                    )

                prev_rep_id = nid
                op_history.append((nid, op))

        dag = ProtocolPrecedenceDAG.from_steps(
            "sop_compiled_dag",
            nodes,
            explicit_edges=explicit_edges,
            capacities=caps,
            reduce_transitive=True,
            metadata={"source_format": "sop_prose"},
        )
        return dag.to_dict()


@dataclass(frozen=True)
class SOPCompilationResult:
    """Output of ``WorkcellLLMProtocolCompiler.compile`` including CEGAR repair trace."""

    verified: bool
    dag: ProtocolPrecedenceDAG | None
    report: DAGVerificationReport | None
    cegar_iterations: int
    cegar_trace: tuple[dict[str, Any], ...]
    halted_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "dag": self.dag.to_dict() if self.dag is not None else None,
            "report": self.report.to_dict() if self.report is not None else None,
            "cegar_iterations": self.cegar_iterations,
            "cegar_trace": [dict(t) for t in self.cegar_trace],
            "halted_reason": self.halted_reason,
        }


class WorkcellLLMProtocolCompiler:
    """Compiles non-standard scheduling SOPs into formally verified ``ProtocolPrecedenceDAG``s
    using a pluggable LLM JSON-schema backend + CEGAR verifier-feedback repair loop.
    """

    def __init__(
        self,
        backend: WorkcellLLMBackend | None = None,
        verifier: FormalTemporalDAGVerifier | None = None,
    ) -> None:
        self.backend: WorkcellLLMBackend = backend or OfflineWorkcellSOPBackend()
        self.verifier = verifier or FormalTemporalDAGVerifier()

    def compile(
        self,
        sop_text: str,
        *,
        capacities: Mapping[str, int] | None = None,
        max_repairs: int = 3,
        strict: bool = False,
    ) -> SOPCompilationResult:
        """Compile ``sop_text`` with up to ``max_repairs`` CEGAR verifier-feedback iterations."""
        # Pre-screen source SOP for non-repairable vague duration/quantity traps
        for pat in _VAGUE_DURATION_PATTERNS:
            m = pat.search(sop_text)
            if m is not None:
                reason = (
                    f"VAGUE_SOP_PARAMETER: refusing to hallucinate numeric value for "
                    f"ambiguous SOP phrase {m.group(0)!r}."
                )
                if strict:
                    raise VagueSOPParameterError(reason)
                return SOPCompilationResult(
                    verified=False,
                    dag=None,
                    report=None,
                    cegar_iterations=0,
                    cegar_trace=({"iteration": 0, "verified": False, "feedback": reason},),
                    halted_reason=reason,
                )

        feedback: str | None = None
        prev_payload: dict[str, Any] | None = None
        trace: list[dict[str, Any]] = []
        last_dag: ProtocolPrecedenceDAG | None = None
        last_report: DAGVerificationReport | None = None

        for attempt in range(max_repairs + 1):
            try:
                payload = self.backend.extract_dag_payload(
                    sop_text,
                    capacities=capacities,
                    cegar_feedback=feedback,
                    previous_payload=prev_payload,
                )
                if attempt > 0 and feedback and payload == prev_payload:
                    # Apply deterministic structural CEGAR fallback when external LLM stalls
                    payload = _apply_cegar_structural_repairs(payload, feedback, capacities)
                last_dag = ProtocolPrecedenceDAG.from_dict(payload)
                last_report = self.verifier.verify(last_dag)
            except VagueSOPParameterError as exc:
                if strict:
                    raise
                return SOPCompilationResult(
                    verified=False,
                    dag=None,
                    report=None,
                    cegar_iterations=attempt + 1,
                    cegar_trace=tuple(
                        trace + [{"iteration": attempt, "verified": False, "feedback": str(exc)}]
                    ),
                    halted_reason=str(exc),
                )
            except Exception as exc:
                feedback = f"[SCHEMA_ERROR] {exc}"
                trace.append({"iteration": attempt, "verified": False, "feedback": feedback})
                continue

            feedback = last_report.format_cegar_feedback()
            trace.append(
                {
                    "iteration": attempt,
                    "verified": last_report.verified,
                    "feedback": feedback,
                }
            )
            if last_report.verified:
                return SOPCompilationResult(
                    verified=True,
                    dag=last_dag,
                    report=last_report,
                    cegar_iterations=attempt + 1,
                    cegar_trace=tuple(trace),
                    halted_reason=None,
                )

            # Fail closed immediately on non-repairable specification ambiguity or impossible DBM
            if any(rv.rule_id == "NO_VAGUE_DURATION" for rv in last_report.rule_violations):
                reason = f"NO_VAGUE_DURATION: {feedback}"
                if strict:
                    raise VagueSOPParameterError(reason)
                return SOPCompilationResult(
                    verified=False,
                    dag=last_dag,
                    report=last_report,
                    cegar_iterations=attempt + 1,
                    cegar_trace=tuple(trace),
                    halted_reason=reason,
                )

            prev_payload = payload

        halt_msg = feedback or "Verification failed after max_repairs."
        if strict:
            raise ProtocolDAGError(halt_msg)
        return SOPCompilationResult(
            verified=False,
            dag=last_dag,
            report=last_report,
            cegar_iterations=len(trace),
            cegar_trace=tuple(trace),
            halted_reason=halt_msg,
        )


# ---------------------------------------------------------------------------
# CLI Entrypoint (python -m labshift.protocol_dag)
# ---------------------------------------------------------------------------


def _build_backend_from_name(name: str) -> WorkcellLLMBackend:
    norm = name.strip().lower()
    if norm == "offline":
        return OfflineWorkcellSOPBackend()
    if norm == "openai":
        return OpenAICompatibleSOPClient()
    if norm == "gemini":
        return GeminiSOPClient()
    if norm == "anthropic":
        return AnthropicSOPClient()
    raise ValueError(f"Unsupported backend {name!r}; expected offline, openai, gemini, or anthropic.")


def _run_demo() -> dict[str, Any]:
    demo_xdl = """
    <Synthesis>
      <Hardware>
        <Component id="reactor_A" type="reactor"/>
        <Component id="reactor_B" type="reactor"/>
      </Hardware>
      <Reagents>
        <Reagent id="substrate_1"/>
        <Reagnet id="catalyst_2"/>
      </Reagents>
      <Procedure>
        <Async pid="prep_A">
          <Add vessel="reactor_A" reagent="substrate_1" volume="15 mL"/>
          <HeatChill vessel="reactor_A" temp="60 °C" time="10 mins"/>
        </Async>
        <Add vessel="reactor_B" reagent="catalyst_2" volume="10 mL"/>
        <Stir vessel="reactor_B" time="5 mins"/>
        <Await pid="prep_A"/>
        <Transfer from_vessel="reactor_A" to_vessel="reactor_B" volume="15 mL" max_lag="120 s"/>
        <Repeat repeats="2">
          <Stir vessel="reactor_B" time="3 mins"/>
        </Repeat>
      </Procedure>
    </Synthesis>
    """
    xdl_dag = ProtocolPrecedenceDAG.from_xdl(demo_xdl, dag_id="demo_convergent_xdl")
    verifier = FormalTemporalDAGVerifier()
    xdl_report = verifier.verify(xdl_dag)
    xdl_sched = schedule_protocol_dag(xdl_dag, verifier=verifier)

    demo_sop = (
        "Incubate plate P1 at 37C for 30 min; meanwhile equilibrate wash buffer on heater H1 for 10 min. "
        "Within at most 120s after incubation ends, transfer P1 to plate washer W1 for 3 min."
    )
    compiler = WorkcellLLMProtocolCompiler()
    sop_res = compiler.compile(demo_sop)

    return {
        "schema_version": SCHEMA_VERSION,
        "xdl_demo": {
            "dag_id": xdl_dag.dag_id,
            "num_nodes": len(xdl_dag.nodes),
            "num_edges": len(xdl_dag.edges),
            "critical_path_s": xdl_dag.critical_path_s,
            "parallel_speedup": xdl_dag.parallel_speedup,
            "verified": xdl_report.verified,
            "scheduled_makespan_s": xdl_sched.makespan_s,
        },
        "sop_demo": {
            "verified": sop_res.verified,
            "cegar_iterations": sop_res.cegar_iterations,
            "critical_path_s": sop_res.dag.critical_path_s if sop_res.dag else None,
            "edges": [e.to_dict() for e in sop_res.dag.edges] if sop_res.dag else [],
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m labshift.protocol_dag",
        description="Compile and formally verify workcell/XDL fork-join protocol precedence DAGs.",
    )
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("demo", help="Run built-in XDL + non-standard SOP DAG verification demo.")

    p_xdl = sub.add_parser("xdl", help="Compile and verify a Chemputer .xdl file.")
    p_xdl.add_argument("path", type=Path, help="Path to .xdl XML file.")
    p_xdl.add_argument("--hardware-graph", type=Path, default=None, help="Optional Graph_*.json.")

    p_wei = sub.add_parser("wei", help="Compile and verify a WEI workflow JSON file.")
    p_wei.add_argument("path", type=Path, help="Path to WEI workflow JSON.")

    p_sop = sub.add_parser("sop", help="Compile and verify a natural-language workcell SOP.")
    p_sop.add_argument("text_or_path", type=str, help="SOP text string or path to .txt file.")
    p_sop.add_argument("--backend", default="offline", choices=["offline", "openai", "gemini", "anthropic"])
    p_sop.add_argument("--max-repairs", type=int, default=3)

    p_inst = sub.add_parser("instance", help="Convert and verify a labshift instance JSON as a DAG.")
    p_inst.add_argument("path", type=Path, help="Path to labshift instance JSON.")

    args = parser.parse_args(list(argv) if argv is not None else None)
    verifier = FormalTemporalDAGVerifier()

    if args.cmd in (None, "demo"):
        print(json.dumps(_run_demo(), indent=2))
        return 0

    if args.cmd == "xdl":
        dag = ProtocolPrecedenceDAG.from_xdl(args.path, hardware_graph=args.hardware_graph)
        rep = verifier.verify(dag)
        sched = schedule_protocol_dag(dag, verifier=verifier)
        print(json.dumps({"dag": dag.to_dict(), "report": rep.to_dict(), "schedule": sched.to_dict()}, indent=2))
        return 0 if rep.verified else 1

    if args.cmd == "wei":
        dag = ProtocolPrecedenceDAG.from_wei_workflow(args.path)
        rep = verifier.verify(dag)
        sched = schedule_protocol_dag(dag, verifier=verifier)
        print(json.dumps({"dag": dag.to_dict(), "report": rep.to_dict(), "schedule": sched.to_dict()}, indent=2))
        return 0 if rep.verified else 1

    if args.cmd == "sop":
        cand_path = Path(args.text_or_path)
        sop_text = cand_path.read_text(encoding="utf-8") if cand_path.is_file() else args.text_or_path
        compiler = WorkcellLLMProtocolCompiler(
            backend=_build_backend_from_name(args.backend),
            verifier=verifier,
        )
        res = compiler.compile(sop_text, max_repairs=args.max_repairs)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.verified else 1

    if args.cmd == "instance":
        inst = Instance.load_json(args.path)
        dag = ProtocolPrecedenceDAG.from_labshift_instance(inst)
        rep = verifier.verify(dag)
        sched = schedule_protocol_dag(dag, verifier=verifier)
        print(json.dumps({"dag": dag.to_dict(), "report": rep.to_dict(), "schedule": sched.to_dict()}, indent=2))
        return 0 if rep.verified else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
