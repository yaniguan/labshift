"""Batched parallel priority-dispatch rollout portfolio and sub-15ms live delay repair.

Provides:
  1. ``batched_priority_rollout`` / ``solve_batched_rollout``:
     Vectorized ``[K, N_ops]`` parallel schedule rollout (``NumPy`` SIMD + optional
     ``PyTorch`` CPU/CUDA tensor execution + zero-dependency stdlib fallback) evaluating
     ``K = 256`` deterministic priority rules and randomized weight/tie-break perturbations
     simultaneously in milliseconds to produce tight conflict-free ``max_wait``-valid
     upper-bound warm-start schedules for ``CP-SAT`` (``AddHint``) and ``LNS``.
  2. ``repair_live_instrument_delay``:
     Sub-15ms online contingency rescheduler for mid-run physical hardware delays
     (``delta_s``) or unit/pool breakdowns (``offline=True``). Freezes completed and
     in-flight operations, reroutes live chemical incubations within strict ``max_wait``
     bounds (zero sample spoilage), holds unstarted upstream plates when recoverable, and
     triggers immediate ``SAFE_HOLD`` before starting doomed upstream transfers whenever
     ``delta_s`` makes downstream ``max_wait`` or hard deadlines mathematically infeasible.
"""

from __future__ import annotations

import bisect
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from labshift.bounds import makespan_lower_bound
from labshift.checker import check_schedule
from labshift.greedy import (
    _compute_job_lct_starts,
    _coupled_segment_end,
    _find_op_slot_tracked,
    _has_infeasible_capacity,
    _PoolTracker,
    solve_greedy_repair,
)
from labshift.models import Instance, Job, Operation, Schedule, ScheduledOp

try:
    import numpy as _np
except (ImportError, OSError):  # pragma: no cover - stdlib-only / minimal env
    _np = None  # type: ignore[assignment]

_torch: Any = None
_TORCH_PROBED: bool = False


def _ensure_torch() -> Any:
    """Lazily import ``torch`` on demand so ``import labshift`` stays sub-50ms and
    works inside minimal Windows subprocess environments lacking ``SYSTEMROOT``."""
    global _torch, _TORCH_PROBED
    if not _TORCH_PROBED:
        _TORCH_PROBED = True
        try:
            import torch as _th

            _torch = _th
        except (ImportError, OSError):  # pragma: no cover - optional GPU backend
            _torch = None
    return _torch

_INF_INT: int = 1_000_000_000
_INF_HALF: int = 500_000_000


@dataclass(frozen=True)
class BatchedRolloutResult:
    """Detailed result from a ``[K, N_ops]`` batched parallel schedule rollout."""

    schedule: Schedule
    batch_size: int
    backend_used: str
    device: str
    feasible_count: int
    min_window_violations: int
    min_makespan: int | None
    lower_bound: int
    rollout_time_ms: float
    elite_job_orders: tuple[tuple[str, ...], ...]
    starts_matrix: Any | None = None


@dataclass(frozen=True)
class LiveRepairResult:
    """Outcome of sub-15ms online hardware delay or mid-run breakdown repair."""

    status: str  # "REPAIRED" or "SAFE_HOLD"
    safe_hold: bool
    reason: str | None
    schedule: Schedule
    repaired_instance: Instance
    delayed_instrument: str
    delta_s: float
    delta_ticks: int
    current_time: int
    doomed_job_ids: tuple[str, ...]
    held_job_ids: tuple[str, ...]
    rerouted_ops: int
    max_wait_violations: int
    latency_ms: float


@dataclass
class _CompiledRolloutInstance:
    """Flat integer arrays encoding an ``Instance`` for ``[K, N_ops]`` SIMD/CUDA rollout."""

    job_ids: tuple[str, ...]
    jobs_ne: tuple[Job, ...]
    n_jobs: int
    n_ops: int
    n_segs: int
    n_insts: int
    n_units: int
    c_max: int
    d_max: int
    arm_inst_id: int
    has_any_setup: bool
    has_any_arm: bool
    has_any_blocking: bool
    inst_names: tuple[str, ...]
    inst_caps: list[int]
    inst_units: list[list[int]]
    inst_unit_mask: list[list[bool]]
    setup_lut: list[list[list[int]]]
    # Per-op arrays [n_ops]
    op_job: list[int]
    op_idx_in_job: list[int]
    op_name: tuple[str, ...]
    op_inst_str: tuple[str, ...]
    op_inst: list[int]
    op_dur: list[int]
    op_eff_min_wait: list[int]
    op_max_wait: list[int]
    op_uses_arm: list[bool]
    op_arm_eff_t: list[int]
    op_blocking_prev: list[bool]
    op_tag: list[int]
    op_emit_unit: list[bool]
    # Per-job arrays [n_jobs]
    job_release: list[int]
    job_deadline: list[int]
    job_has_deadline: list[bool]
    job_first_op: list[int]
    job_last_op: list[int]
    job_chain_len: list[int]
    job_seg_offset: list[int]
    job_num_segs: list[int]
    # Per-segment arrays [n_segs]
    seg_job: list[int]
    seg_op_start: list[int]
    seg_len: list[int]
    seg_ops: list[list[int]]
    seg_valid_d: list[list[bool]]
    seg_dur_sum: list[float]
    seg_rem_work: list[float]
    seg_rem_ops: list[float]
    seg_is_coupled: list[float]
    seg_min_win_slack: list[float]
    seg_out_setup: list[float]
    max_ops_per_unit_bound: int


_COMPILED_CACHE: dict[int, tuple[Instance, _CompiledRolloutInstance]] = {}


def _compile_instance(instance: Instance) -> _CompiledRolloutInstance:
    """Compile ``Instance`` into flat integer tables for vectorized rollout (cached)."""
    cached = _COMPILED_CACHE.get(id(instance))
    if cached is not None and cached[0] is instance:
        return cached[1]

    jobs_ne = tuple(j for j in instance.jobs if j.ops)
    job_ids = tuple(j.job_id for j in jobs_ne)
    n_jobs = len(jobs_ne)

    inst_names_list = list(instance.capacities.keys())
    arm_inst_id = inst_names_list.index("robot_arm") if "robot_arm" in instance.capacities else -1
    inst_to_id = {name: idx for idx, name in enumerate(inst_names_list)}
    n_insts = len(inst_names_list)
    inst_caps = [max(0, instance.capacities[name]) for name in inst_names_list]
    c_max = max(1, max(inst_caps, default=1))

    inst_units: list[list[int]] = []
    inst_unit_mask: list[list[bool]] = []
    u_cursor = 0
    for m_id in range(n_insts):
        cap_m = inst_caps[m_id]
        row_u: list[int] = []
        row_m: list[bool] = []
        for c in range(c_max):
            if c < cap_m:
                row_u.append(u_cursor)
                row_m.append(True)
                u_cursor += 1
            else:
                row_u.append(max(0, u_cursor - 1))
                row_m.append(False)
        inst_units.append(row_u)
        inst_unit_mask.append(row_m)
    n_units = max(1, u_cursor)

    tag_to_id: dict[str, int] = {}
    has_any_setup = bool(instance.setup_times) and any(
        instance.has_setup_times_for(name) for name in inst_names_list
    )
    if has_any_setup:
        for job in jobs_ne:
            for op in job.ops:
                t_str = instance.effective_setup_tag(job, op)
                if t_str is not None and t_str not in tag_to_id:
                    tag_to_id[t_str] = len(tag_to_id) + 1
    n_tags = len(tag_to_id)
    id_to_tag = {v: k for k, v in tag_to_id.items()}
    setup_lut: list[list[list[int]]] = [
        [[0] * (n_tags + 1) for _ in range(n_tags + 1)] for _ in range(n_insts)
    ]
    if has_any_setup:
        for m_id, inst_name in enumerate(inst_names_list):
            if not instance.has_setup_times_for(inst_name):
                continue
            for f_id in range(1, n_tags + 1):
                for t_id in range(1, n_tags + 1):
                    setup_lut[m_id][f_id][t_id] = instance.required_setup_time(
                        inst_name, id_to_tag[f_id], id_to_tag[t_id]
                    )

    outgoing_by_job = [0.0] * n_jobs
    if has_any_setup:
        tags_on_inst: dict[int, set[int]] = defaultdict(set)
        for job in jobs_ne:
            for op in job.ops:
                t_str = instance.effective_setup_tag(job, op)
                if t_str is not None:
                    tags_on_inst[inst_to_id[op.instrument]].add(tag_to_id[t_str])
        for j_idx, job in enumerate(jobs_ne):
            tot_out = 0.0
            for op in job.ops:
                t_str = instance.effective_setup_tag(job, op)
                m_id = inst_to_id[op.instrument]
                if t_str is not None and m_id in tags_on_inst:
                    t_id = tag_to_id[t_str]
                    others = [oid for oid in tags_on_inst[m_id] if oid != t_id]
                    if others:
                        tot_out += max(setup_lut[m_id][t_id][oid] for oid in others)
            outgoing_by_job[j_idx] = tot_out

    op_job: list[int] = []
    op_idx_in_job: list[int] = []
    op_name: list[str] = []
    op_inst_str: list[str] = []
    op_inst: list[int] = []
    op_dur: list[int] = []
    op_eff_min_wait: list[int] = []
    op_max_wait: list[int] = []
    op_uses_arm: list[bool] = []
    op_arm_eff_t: list[int] = []
    op_blocking_prev: list[bool] = []
    op_tag: list[int] = []
    op_emit_unit: list[bool] = []

    job_release: list[int] = []
    job_deadline: list[int] = []
    job_has_deadline: list[bool] = []
    job_first_op: list[int] = []
    job_last_op: list[int] = []
    job_chain_len: list[int] = []
    job_seg_offset: list[int] = []
    job_num_segs: list[int] = []

    seg_job: list[int] = []
    seg_op_start: list[int] = []
    seg_len: list[int] = []
    seg_dur_sum: list[float] = []
    seg_rem_work: list[float] = []
    seg_rem_ops: list[float] = []
    seg_is_coupled: list[float] = []
    seg_min_win_slack: list[float] = []
    seg_out_setup: list[float] = []

    ops_per_inst = [0] * n_insts
    arm_op_count = 0
    has_any_arm = False
    has_any_blocking = False

    for j_idx, job in enumerate(jobs_ne):
        m = len(job.ops)
        first_global = len(op_job)
        job_release.append(job.release)
        job_deadline.append(job.deadline if job.deadline is not None else _INF_INT)
        job_has_deadline.append(job.deadline is not None)
        job_first_op.append(first_global)

        rem_work = [0] * (m + 1)
        for k in range(m - 1, -1, -1):
            wait_after = (
                max(
                    job.ops[k + 1].min_wait,
                    instance.effective_transfer_time(job.ops[k].instrument, job.ops[k + 1]),
                )
                if k + 1 < m
                else 0
            )
            rem_work[k] = job.ops[k].duration + wait_after + rem_work[k + 1]

        for k, op in enumerate(job.ops):
            m_id = inst_to_id[op.instrument]
            ops_per_inst[m_id] += 1
            op_job.append(j_idx)
            op_idx_in_job.append(k)
            op_name.append(op.name)
            op_inst_str.append(op.instrument)
            op_inst.append(m_id)
            op_dur.append(op.duration)
            t_str = instance.effective_setup_tag(job, op)
            op_tag.append(tag_to_id[t_str] if (has_any_setup and t_str in tag_to_id) else 0)
            op_emit_unit.append(has_any_setup and inst_caps[m_id] > 1)

            if k == 0:
                op_eff_min_wait.append(0)
                op_max_wait.append(_INF_INT)
                op_uses_arm.append(False)
                op_arm_eff_t.append(0)
                op_blocking_prev.append(False)
            else:
                prev_inst = job.ops[k - 1].instrument
                eff_t = instance.effective_transfer_time(prev_inst, op)
                uses_arm = instance.uses_robot_arm(prev_inst, op)
                blocking = uses_arm and instance.blocking_handoff
                if uses_arm:
                    has_any_arm = True
                    arm_op_count += 1
                if blocking:
                    has_any_blocking = True
                op_eff_min_wait.append(max(op.min_wait, eff_t))
                op_max_wait.append(op.max_wait if op.max_wait is not None else _INF_INT)
                op_uses_arm.append(uses_arm)
                op_arm_eff_t.append(eff_t if uses_arm else 0)
                op_blocking_prev.append(blocking)

        job_last_op.append(len(op_job) - 1)
        job_chain_len.append(rem_work[0])

        seg_start_idx = len(seg_job)
        job_seg_offset.append(seg_start_idx)
        a = 0
        while a < m:
            b = _coupled_segment_end(instance, job, a)
            length = b - a + 1
            seg_job.append(j_idx)
            seg_op_start.append(first_global + a)
            seg_len.append(length)
            seg_dur_sum.append(float(sum(job.ops[r].duration for r in range(a, b + 1))))
            seg_rem_work.append(float(rem_work[a]))
            seg_rem_ops.append(float(m - a))
            seg_is_coupled.append(1.0 if b > a else 0.0)
            win_slacks: list[int] = []
            for r in range(a + 1, b + 1):
                mw_r = job.ops[r].max_wait
                if mw_r is not None:
                    win_slacks.append(
                        mw_r
                        - max(
                            job.ops[r].min_wait,
                            instance.effective_transfer_time(
                                job.ops[r - 1].instrument, job.ops[r]
                            ),
                        )
                    )
            seg_min_win_slack.append(float(min(win_slacks)) if win_slacks else 1000.0)
            seg_out_setup.append(outgoing_by_job[j_idx])
            a = b + 1
        job_num_segs.append(len(seg_job) - seg_start_idx)

    if arm_inst_id >= 0:
        ops_per_inst[arm_inst_id] += arm_op_count

    n_ops = len(op_job)
    n_segs = len(seg_job)
    d_max = max(seg_len, default=1)
    seg_ops: list[list[int]] = []
    seg_valid_d: list[list[bool]] = []
    for s_idx in range(n_segs):
        base_op = seg_op_start[s_idx]
        ln = seg_len[s_idx]
        seg_ops.append([base_op + min(d, ln - 1) for d in range(d_max)])
        seg_valid_d.append([d < ln for d in range(d_max)])

    max_per_unit = max(ops_per_inst, default=1) + 2

    compiled = _CompiledRolloutInstance(
        job_ids=job_ids,
        jobs_ne=jobs_ne,
        n_jobs=n_jobs,
        n_ops=n_ops,
        n_segs=n_segs,
        n_insts=n_insts,
        n_units=n_units,
        c_max=c_max,
        d_max=d_max,
        arm_inst_id=arm_inst_id,
        has_any_setup=has_any_setup,
        has_any_arm=has_any_arm,
        has_any_blocking=has_any_blocking,
        inst_names=tuple(inst_names_list),
        inst_caps=inst_caps,
        inst_units=inst_units,
        inst_unit_mask=inst_unit_mask,
        setup_lut=setup_lut,
        op_job=op_job,
        op_idx_in_job=op_idx_in_job,
        op_name=tuple(op_name),
        op_inst_str=tuple(op_inst_str),
        op_inst=op_inst,
        op_dur=op_dur,
        op_eff_min_wait=op_eff_min_wait,
        op_max_wait=op_max_wait,
        op_uses_arm=op_uses_arm,
        op_arm_eff_t=op_arm_eff_t,
        op_blocking_prev=op_blocking_prev,
        op_tag=op_tag,
        op_emit_unit=op_emit_unit,
        job_release=job_release,
        job_deadline=job_deadline,
        job_has_deadline=job_has_deadline,
        job_first_op=job_first_op,
        job_last_op=job_last_op,
        job_chain_len=job_chain_len,
        job_seg_offset=job_seg_offset,
        job_num_segs=job_num_segs,
        seg_job=seg_job,
        seg_op_start=seg_op_start,
        seg_len=seg_len,
        seg_ops=seg_ops,
        seg_valid_d=seg_valid_d,
        seg_dur_sum=seg_dur_sum,
        seg_rem_work=seg_rem_work,
        seg_rem_ops=seg_rem_ops,
        seg_is_coupled=seg_is_coupled,
        seg_min_win_slack=seg_min_win_slack,
        seg_out_setup=seg_out_setup,
        max_ops_per_unit_bound=max_per_unit,
    )
    if len(_COMPILED_CACHE) >= 64:
        _COMPILED_CACHE.clear()
    _COMPILED_CACHE[id(instance)] = (instance, compiled)
    return compiled


def _rank_to_seg_prio(job_perm: Any, seg_job: Any) -> Any:
    assert _np is not None
    ranks = _np.empty_like(job_perm)
    ranks[job_perm] = _np.arange(len(job_perm), dtype=job_perm.dtype)
    return ranks[seg_job].astype(_np.float64) * 100_000.0


def _build_portfolio_weights_numpy(
    comp: _CompiledRolloutInstance,
    batch_size: int,
    seed: int,
) -> tuple[Any, Any, Any]:
    """Construct ``(w_ready[K], w_slack[K], static_seg_prio[K, N_segs])`` in float64.

    Float64 preserves exact lexicographic tie-breaking on deterministic anchor rules
    (``earliest``, ``tight_first``, ``shift_coupled``, ``slack``, ``edf``, ``MWKR``,
    ``MOPNR``, ``SPT``, and pure job-order permutations) while diversifying ``K - 14``
    trajectories across multi-scale job-permutation perturbations, interleaved slack
    mixtures, and JSSP/RCPSP makespan-compaction rules.
    """
    assert _np is not None
    rng = _np.random.default_rng(seed)
    K = batch_size
    J = comp.n_jobs
    S = comp.n_segs

    w_ready = _np.zeros(K, dtype=_np.float64)
    w_slack = _np.zeros(K, dtype=_np.float64)
    static_prio = _np.zeros((K, S), dtype=_np.float64)

    seg_job = _np.asarray(comp.seg_job, dtype=_np.int32)
    seg_dur = _np.asarray(comp.seg_dur_sum, dtype=_np.float64)
    seg_rem = _np.asarray(comp.seg_rem_work, dtype=_np.float64)
    seg_rops = _np.asarray(comp.seg_rem_ops, dtype=_np.float64)
    seg_cpl = _np.asarray(comp.seg_is_coupled, dtype=_np.float64)  # 1.0 if coupled else 0.0
    seg_uncpl = 1.0 - seg_cpl  # 0.0 if coupled else 1.0 (matches greedy_repair c_flag!)
    seg_out = _np.asarray(comp.seg_out_setup, dtype=_np.float64)

    has_dl = _np.asarray(comp.job_has_deadline, dtype=bool)
    raw_dl = _np.asarray(comp.job_deadline, dtype=_np.float64)
    finite_max_dl = float(raw_dl[has_dl].max()) if has_dl.any() else 1000.0
    eff_job_dl = _np.where(has_dl, raw_dl, finite_max_dl * 8.0 + 10000.0)
    job_rel = _np.asarray(comp.job_release, dtype=_np.float64)
    job_chain = _np.asarray(comp.job_chain_len, dtype=_np.float64)
    job_static_slack = eff_job_dl - (job_rel + job_chain)
    # Lexicographic job_id order rank in [0, J-1]
    id_order = sorted(range(J), key=lambda idx: comp.job_ids[idx])
    id_rank = _np.empty(J, dtype=_np.float64)
    for r_pos, j_pos in enumerate(id_order):
        id_rank[j_pos] = float(r_pos)

    seg_dl = eff_job_dl[seg_job]
    seg_tie = id_rank[seg_job] * 1e-9 + seg_dur * 1e-7
    mean_chain = float(max(4.0, job_chain.mean()))

    # Exact lexicographic anchor rules matching greedy_repair + JSSP/LNS anchors
    det_rules: list[tuple[float, float, Any]] = [
        # 0: earliest -> (r_t, dl, c_flag, seg_dur, job_id)
        (1.0, 0.0, 1e-4 * seg_dl + 1e-6 * seg_uncpl + seg_tie),
        # 1: tight_first -> (r_t, c_flag, slack, seg_dur, job_id)
        (1.0, 1e-5, 1e-2 * seg_uncpl - 1e-5 * seg_rem + seg_tie),
        # 2: shift_coupled -> (r_t, 1 - c_flag, dl, seg_dur, job_id)
        (1.0, 0.0, 1e-2 * seg_cpl + 1e-5 * seg_dl + seg_tie),
        # 3: slack -> (slack, r_t, c_flag, seg_dur, job_id) where slack = dl - r_t - rem_work
        (1e-3, 1.0, -1.0 * seg_rem + 1e-5 * seg_uncpl + seg_tie),
        # 4: edf -> (dl, r_t, c_flag, seg_dur, job_id)
        (1e-3, 0.0, 1.0 * seg_dl + 1e-5 * seg_uncpl + seg_tie),
        # 5: MWKR (longest remaining work tie-broken with ready time — strong on JSSP)
        (1.0, 0.0, -0.45 * seg_rem + seg_tie),
        # 6: Aggressive MWKR (non-delay / bottleneck lookahead)
        (0.25, 0.0, -1.0 * seg_rem + seg_tie),
        # 7: MOPNR (most remaining ops) + MWKR
        (0.45, 0.0, -8.0 * seg_rops - 0.30 * seg_rem + seg_tie),
        # 8: SPT (shortest segment duration)
        (1.0, 0.0, 0.45 * seg_dur + seg_tie),
        # 9: Setup clean-first (lowest outgoing setup penalty)
        (0.35, 0.02, 2.0 * seg_out + seg_tie),
        # 10: Pure job-permutation by static slack (planted witness recovery anchor!)
        (0.0, 0.0, _rank_to_seg_prio(_np.argsort(job_static_slack + 1e-3 * job_rel + 1e-6 * id_rank), seg_job)),
        # 11: Pure job-permutation by EDF
        (0.0, 0.0, _rank_to_seg_prio(_np.argsort(eff_job_dl + 1e-3 * job_rel + 1e-6 * id_rank), seg_job)),
        # 12: Pure job-permutation by release then LPT
        (0.0, 0.0, _rank_to_seg_prio(_np.argsort(job_rel - 1e-2 * job_chain + 1e-6 * id_rank), seg_job)),
        # 13: Pure job-permutation by LPT
        (0.0, 0.0, _rank_to_seg_prio(_np.argsort(-job_chain + 1e-3 * job_rel + 1e-6 * id_rank), seg_job)),
    ]

    n_det = min(K, len(det_rules))
    for k in range(n_det):
        wr, ws, sp = det_rules[k]
        w_ready[k] = wr
        w_slack[k] = ws
        static_prio[k] = sp

    if K <= n_det:
        return w_ready, w_slack, static_prio

    rem_k = K - n_det
    # Allocate portfolio:
    #   50% multi-scale perturbed job permutations (fine 2..15m slack/EDF scales + broad scales)
    #   25% interleaved dynamic slack / window / setup rule mixtures
    #   25% JSSP/RCPSP makespan-compaction rules (MWKR / MOPNR / SPT + Gumbel perturbations)
    n_perm = int(round(rem_k * 0.50))
    n_inter = int(round(rem_k * 0.25))
    n_jssp = rem_k - n_perm - n_inter

    cursor = n_det

    if n_perm > 0:
        sl_a = slice(cursor, cursor + n_perm)
        noise_j = rng.normal(0.0, 1.0, size=(n_perm, J))
        keys_a = _np.empty((n_perm, J), dtype=_np.float64)
        # Log-spaced perturbation scales from 2.0m (tight planted slack) up to 0.7 * mean_chain
        scales_a = _np.geomspace(2.0, max(6.0, 0.75 * mean_chain), num=n_perm)
        rng.shuffle(scales_a)
        for idx_a in range(n_perm):
            sc = float(scales_a[idx_a])
            m_a = idx_a % 5
            if m_a == 0:
                # Perturbed static slack (directly searches neighborhood of planted witness order)
                keys_a[idx_a] = job_static_slack + 0.15 * job_rel + sc * noise_j[idx_a]
            elif m_a == 1:
                # Perturbed EDF + release
                keys_a[idx_a] = eff_job_dl + 0.20 * job_rel + sc * noise_j[idx_a]
            elif m_a == 2:
                # Hybrid deadline + static slack
                keys_a[idx_a] = 0.5 * eff_job_dl + 0.5 * job_static_slack + sc * noise_j[idx_a]
            elif m_a == 3:
                # Release + tightest slack
                keys_a[idx_a] = 0.65 * job_rel + 0.35 * job_static_slack + sc * noise_j[idx_a]
            else:
                # Broad LPT / chain-weighted order
                keys_a[idx_a] = job_rel - 0.35 * job_chain + (sc * 1.4) * noise_j[idx_a]

        orders_a = _np.argsort(keys_a, axis=1)
        ranks_a = _np.empty_like(orders_a)
        ranks_a[_np.arange(n_perm)[:, None], orders_a] = _np.arange(J)[None, :]
        # 70% pure job-permutation (w_ready=0), 30% soft-biased interleaved
        pure_mask = (_np.arange(n_perm) % 10) < 7
        w_ready[sl_a] = _np.where(pure_mask, 0.0, 1.0)
        w_slack[sl_a] = 0.0
        bias_step = _np.where(pure_mask, 100_000.0, 0.30 * mean_chain)[:, None]
        static_prio[sl_a] = ranks_a[:, seg_job].astype(_np.float64) * bias_step
        cursor += n_perm

    if n_inter > 0:
        sl_b = slice(cursor, cursor + n_inter)
        wr_b = rng.uniform(0.05, 1.4, size=n_inter)
        ws_b = rng.uniform(0.0, 1.3, size=n_inter)
        wdl_b = rng.uniform(0.0, 0.5, size=n_inter)[:, None]
        wrem_b = rng.uniform(-1.1, 0.2, size=n_inter)[:, None]
        wcpl_b = rng.uniform(-4.0, 3.0, size=n_inter)[:, None]
        wout_b = rng.uniform(0.0, 1.5, size=n_inter)[:, None]
        jitter_b = rng.normal(0.0, 0.16 * mean_chain, size=(n_inter, S))
        w_ready[sl_b] = wr_b
        w_slack[sl_b] = ws_b
        static_prio[sl_b] = (
            wdl_b * seg_dl[None, :]
            + wrem_b * seg_rem[None, :]
            + wcpl_b * seg_cpl[None, :]
            + wout_b * seg_out[None, :]
            + jitter_b
        )
        cursor += n_inter

    if n_jssp > 0:
        sl_c = slice(cursor, cursor + n_jssp)
        wr_c = rng.uniform(0.20, 1.6, size=n_jssp)
        wrem_c = rng.uniform(-1.5, -0.05, size=n_jssp)[:, None]
        wrops_c = rng.uniform(-9.0, 0.0, size=n_jssp)[:, None]
        wdur_c = rng.uniform(-0.35, 0.55, size=n_jssp)[:, None]
        nscale_c = rng.uniform(0.04, 0.42, size=(n_jssp, 1)) * mean_chain
        gumbel_c = rng.gumbel(0.0, 1.0, size=(n_jssp, S)) * nscale_c
        w_ready[sl_c] = wr_c
        w_slack[sl_c] = 0.0
        static_prio[sl_c] = (
            wrem_c * seg_rem[None, :]
            + wrops_c * seg_rops[None, :]
            + wdur_c * seg_dur[None, :]
            + gumbel_c
        )

    return w_ready, w_slack, static_prio


def _rollout_batch_numpy(
    comp: _CompiledRolloutInstance,
    w_ready: Any,
    w_slack: Any,
    static_prio: Any,
) -> tuple[Any, Any, Any]:
    """Execute ``[K, N_ops]`` parallel rollout in NumPy SIMD with exact pool-concurrency sweep."""
    assert _np is not None
    if comp.has_any_setup:
        return _rollout_batch_numpy_with_setup(comp, w_ready, w_slack, static_prio)

    K = int(w_ready.shape[0])
    J = comp.n_jobs
    N = comp.n_ops
    M = comp.n_insts
    L_cap = comp.max_ops_per_unit_bound

    k_all = _np.arange(K, dtype=_np.int32)
    k_all_col = k_all[:, None]

    inst_caps = _np.asarray(comp.inst_caps, dtype=_np.int32)
    op_inst = _np.asarray(comp.op_inst, dtype=_np.int32)
    op_dur = _np.asarray(comp.op_dur, dtype=_np.int32)
    op_min_w = _np.asarray(comp.op_eff_min_wait, dtype=_np.int32)
    op_max_w = _np.asarray(comp.op_max_wait, dtype=_np.int32)
    op_uses_arm = _np.asarray(comp.op_uses_arm, dtype=bool)
    op_arm_t = _np.asarray(comp.op_arm_eff_t, dtype=_np.int32)
    op_blocking = _np.asarray(comp.op_blocking_prev, dtype=bool)

    job_seg_offset = _np.asarray(comp.job_seg_offset, dtype=_np.int32)
    job_num_segs = _np.asarray(comp.job_num_segs, dtype=_np.int32)
    has_dl_arr = _np.asarray(comp.job_has_deadline, dtype=bool)
    raw_dl_arr = _np.asarray(comp.job_deadline, dtype=_np.float64)
    fmax_dl = float(raw_dl_arr[has_dl_arr].max()) if has_dl_arr.any() else 1000.0
    job_dl_f = _np.where(has_dl_arr, raw_dl_arr, fmax_dl * 8.0 + 10000.0)

    seg_len = _np.asarray(comp.seg_len, dtype=_np.int32)
    seg_ops = _np.asarray(comp.seg_ops, dtype=_np.int32)

    # O(1)-append anonymous pool intervals [K, M, L_cap] + O(L)-incremental occ_at_sq
    iv_s = _np.full((K, M, L_cap), _INF_INT, dtype=_np.int32)
    iv_e = _np.zeros((K, M, L_cap), dtype=_np.int32)
    iv_occ_sq = _np.zeros((K, M, L_cap), dtype=_np.int32)
    inst_cnt = _np.zeros((K, M), dtype=_np.int32)
    l_cur = 0

    out_starts = _np.zeros((K, N), dtype=_np.int32)
    out_ends = _np.zeros((K, N), dtype=_np.int32)
    out_units = _np.zeros((K, N), dtype=_np.int32)

    ready = _np.broadcast_to(
        _np.asarray(comp.job_release, dtype=_np.int32)[None, :], (K, J)
    ).copy()
    cur_seg_pos = _np.zeros((K, J), dtype=_np.int32)
    active = _np.ones((K, J), dtype=bool)

    def _find_pool_slot_sub(
        sub_k: Any,
        m_ids: Any,
        earliest: Any,
        durs: Any,
    ) -> tuple[Any, Any]:
        """Exact half-open pool concurrency earliest-slot query over ``sub_k`` rollouts."""
        ks = int(sub_k.shape[0])
        if l_cur == 0:
            return earliest.copy(), _np.full(ks, _INF_INT, dtype=_np.int32)

        l_m = int(_np.max(inst_cnt[sub_k, m_ids]))
        if l_m == 0:
            return earliest.copy(), _np.full(ks, _INF_INT, dtype=_np.int32)

        s_arr = iv_s[sub_k, m_ids, :l_m]  # [Ks, Lm]
        e_arr = iv_e[sub_k, m_ids, :l_m]  # [Ks, Lm]
        caps = inst_caps[m_ids]  # [Ks]

        min_ear = int(_np.min(earliest))
        if l_m > 4:
            live_cols = _np.max(e_arr, axis=0) > min_ear
            if not bool(live_cols.any()):
                return earliest.copy(), _np.full(ks, _INF_INT, dtype=_np.int32)
            if not bool(live_cols.all()):
                s_arr = s_arr[:, live_cols]
                e_arr = e_arr[:, live_cols]
                occ_sq_live = iv_occ_sq[sub_k, m_ids, :l_m][:, live_cols]
                l_live = int(s_arr.shape[1])
            else:
                occ_sq_live = iv_occ_sq[sub_k, m_ids, :l_m]
                l_live = l_m
        else:
            occ_sq_live = iv_occ_sq[sub_k, m_ids, :l_m]
            l_live = l_m

        cands = _np.empty((ks, l_live + 1), dtype=_np.int32)
        cands[:, 0] = earliest
        _np.maximum(earliest[:, None], e_arr, out=cands[:, 1:])
        cand_end = cands + durs[:, None]  # [Ks, L_live+1]

        if int(_np.max(caps)) == 1:
            valid_c = ~(
                (s_arr[:, None, :] < cand_end[:, :, None])
                & (e_arr[:, None, :] > cands[:, :, None])
            ).any(axis=2)
            best_p = _np.where(valid_c, cands, _INF_INT).argmin(axis=1)
            chosen_s = cands[_np.arange(ks), best_p]
            if not comp.has_any_blocking:
                return chosen_s, _np.full(ks, _INF_INT, dtype=_np.int32)
            future_full = (s_arr < _INF_HALF) & (s_arr > chosen_s[:, None])
            max_re = _np.where(future_full, s_arr, _INF_INT).min(axis=1)
            return chosen_s, max_re

        occ_c = _np.sum(
            (s_arr[:, None, :] <= cands[:, :, None])
            & (cands[:, :, None] < e_arr[:, None, :]),
            axis=2,
            dtype=_np.int32,
        )
        valid_c = occ_c < caps[:, None]

        # O(1) lookup of incrementally maintained arrival-point occupancy!
        full_sq = (s_arr < _INF_HALF) & (occ_sq_live >= caps[:, None])

        blocked = (
            (cands[:, :, None] < s_arr[:, None, :])
            & (s_arr[:, None, :] < cand_end[:, :, None])
            & full_sq[:, None, :]
        ).any(axis=2)
        valid_c &= ~blocked

        best_p = _np.where(valid_c, cands, _INF_INT).argmin(axis=1)
        chosen_s = cands[_np.arange(ks), best_p]

        if not comp.has_any_blocking:
            return chosen_s, _np.full(ks, _INF_INT, dtype=_np.int32)

        future_full = full_sq & (s_arr > chosen_s[:, None])
        max_re = _np.where(future_full, s_arr, _INF_INT).min(axis=1)
        return chosen_s, max_re

    def _find_op_sub(sub_k: Any, op_ids: Any, earliest: Any) -> tuple[Any, Any]:
        m_ids = op_inst[op_ids]
        durs = op_dur[op_ids]
        if not comp.has_any_arm:
            return _find_pool_slot_sub(sub_k, m_ids, earliest, durs)
        uses_arm = op_uses_arm[op_ids]
        if not bool(uses_arm.any()):
            return _find_pool_slot_sub(sub_k, m_ids, earliest, durs)

        ks = int(sub_k.shape[0])
        eff_t = op_arm_t[op_ids]
        arm_m = _np.full(ks, comp.arm_inst_id, dtype=_np.int32)
        t_cur = earliest.copy()
        sv = earliest.copy()
        mrev = _np.full(ks, _INF_INT, dtype=_np.int32)
        for _ in range(16):
            arm_s, _ = _find_pool_slot_sub(sub_k, arm_m, t_cur - eff_t, eff_t)
            t_after = _np.where(uses_arm, arm_s + eff_t, t_cur)
            sv, mrev = _find_pool_slot_sub(sub_k, m_ids, t_after, durs)
            if bool(_np.all(sv == t_after)):
                break
            t_cur = sv
        return sv, mrev

    def _append_pool_interval(active_mask: Any, m_target: Any, s_new: Any, e_new: Any) -> None:
        nonlocal l_cur
        pos_dur = active_mask & (e_new > s_new)
        if not bool(pos_dur.any()):
            return
        pos = inst_cnt[k_all, m_target]
        if l_cur > 0:
            s_prev = iv_s[k_all, m_target, :l_cur]
            e_prev = iv_e[k_all, m_target, :l_cur]
            # Existing arrivals inside [s_new, e_new) gain +1 active interval
            inc_old = pos_dur[:, None] & (s_new[:, None] <= s_prev) & (s_prev < e_new[:, None])
            iv_occ_sq[k_all, m_target, :l_cur] += inc_old.astype(_np.int32)
            # New arrival at s_new counts existing intervals covering s_new + 1 (itself)
            occ_new = (
                _np.sum(
                    (s_prev <= s_new[:, None]) & (s_new[:, None] < e_prev),
                    axis=1,
                    dtype=_np.int32,
                )
                + 1
            )
        else:
            occ_new = _np.ones(K, dtype=_np.int32)

        iv_s[k_all, m_target, pos] = _np.where(pos_dur, s_new, iv_s[k_all, m_target, pos])
        iv_e[k_all, m_target, pos] = _np.where(pos_dur, e_new, iv_e[k_all, m_target, pos])
        iv_occ_sq[k_all, m_target, pos] = _np.where(
            pos_dur, occ_new, iv_occ_sq[k_all, m_target, pos]
        )
        inst_cnt[k_all, m_target] = pos + pos_dur.astype(_np.int32)
        max_c = int(_np.max(inst_cnt))
        if max_c > l_cur:
            l_cur = max_c

    for _ in range(comp.n_segs):
        clamped_pos = _np.minimum(cur_seg_pos, job_num_segs[None, :] - 1)
        seg_mat = job_seg_offset[None, :] + clamped_pos
        ready_f = ready.astype(_np.float64)
        dyn_prio = (
            w_ready[:, None] * ready_f
            + w_slack[:, None] * (job_dl_f[None, :] - ready_f)
            + static_prio[k_all_col, seg_mat]
        )
        dyn_prio = _np.where(active, dyn_prio, 1e30)
        j_pick = dyn_prio.argmin(axis=1)
        s_pick = seg_mat[k_all, j_pick]
        ready_a = ready[k_all, j_pick]
        lens = seg_len[s_pick]
        d_cur_max = int(_np.max(lens))

        if d_cur_max == 1:
            op0 = seg_ops[s_pick, 0]
            s0, _ = _find_op_sub(k_all, op0, ready_a)
            e0 = s0 + op_dur[op0]
            if comp.has_any_arm:
                use_arm0 = op_uses_arm[op0]
                if bool(use_arm0.any()):
                    eff_t0 = op_arm_t[op0]
                    _append_pool_interval(
                        use_arm0, _np.full(K, comp.arm_inst_id, dtype=_np.int32), s0 - eff_t0, s0
                    )
            _append_pool_interval(_np.ones(K, dtype=bool), op_inst[op0], s0, e0)
            out_starts[k_all, op0] = s0
            out_ends[k_all, op0] = e0
            last_op = op0
            last_end = e0
        else:
            ops_seg = seg_ops[s_pick, :d_cur_max]
            valid_d = _np.arange(d_cur_max, dtype=_np.int32)[None, :] < lens[:, None]

            lo_d = _np.zeros((K, d_cur_max), dtype=_np.int32)
            lo_d[:, 0] = ready_a
            s_d = _np.zeros((K, d_cur_max), dtype=_np.int32)
            mre_d = _np.full((K, d_cur_max), _INF_INT, dtype=_np.int32)

            sub_k = k_all
            max_shift_iters = 40 if d_cur_max <= 6 else 12
            for _shift_it in range(max_shift_iters):
                ops_sub = ops_seg[sub_k]
                val_sub = valid_d[sub_k]
                for d in range(d_cur_max):
                    op_d = ops_sub[:, d]
                    if d > 0:
                        prev_op = ops_sub[:, d - 1]
                        min_lag = s_d[sub_k, d - 1] + op_dur[prev_op] + op_min_w[op_d]
                        lo_d[sub_k, d] = _np.where(
                            val_sub[:, d], _np.maximum(lo_d[sub_k, d], min_lag), lo_d[sub_k, d]
                        )
                    sd, mred = _find_op_sub(sub_k, op_d, lo_d[sub_k, d])
                    v_m = val_sub[:, d]
                    s_d[sub_k, d] = _np.where(v_m, sd, s_d[sub_k, d])
                    mre_d[sub_k, d] = _np.where(v_m, mred, mre_d[sub_k, d])

                ks = int(sub_k.shape[0])
                tightened_sub = _np.zeros(ks, dtype=bool)
                for d in range(d_cur_max - 1, 0, -1):
                    v_m = val_sub[:, d]
                    if not bool(v_m.any()):
                        continue
                    op_d = ops_sub[:, d]
                    prev_op = ops_sub[:, d - 1]
                    prev_dur = op_dur[prev_op]
                    prev_s = s_d[sub_k, d - 1]
                    prev_e = prev_s + prev_dur
                    cur_s = _np.maximum(s_d[sub_k, d], lo_d[sub_k, d])
                    mw = op_max_w[op_d]
                    win_over = v_m & (mw < _INF_HALF) & (cur_s - prev_e > mw)
                    need_from_win = _np.maximum(prev_s + 1, cur_s - mw - prev_dur)

                    if comp.has_any_blocking:
                        blk = v_m & op_blocking[op_d]
                        eff_td = op_arm_t[op_d]
                        hold_over = blk & (cur_s - eff_td > mre_d[sub_k, d - 1])
                        need_from_hold = _np.maximum(
                            prev_s + 1, mre_d[sub_k, d - 1] - prev_dur + 1
                        )
                    else:
                        hold_over = _np.zeros(ks, dtype=bool)
                        need_from_hold = prev_s

                    over = win_over | hold_over
                    if bool(over.any()):
                        target_lo = _np.where(
                            win_over & hold_over,
                            _np.maximum(need_from_win, need_from_hold),
                            _np.where(win_over, need_from_win, need_from_hold),
                        )
                        old_lo = lo_d[sub_k, d - 1]
                        upd_lo = _np.where(over, _np.maximum(old_lo, target_lo), old_lo)
                        changed = upd_lo > old_lo
                        if bool(changed.any()):
                            tightened_sub |= changed
                            lo_d[sub_k, d - 1] = upd_lo
                            for d_sub in range(d, d_cur_max):
                                lo_d[sub_k, d_sub] = _np.where(changed, 0, lo_d[sub_k, d_sub])

                if not bool(tightened_sub.any()):
                    break
                sub_k = sub_k[tightened_sub]

            arm_m_full = _np.full(K, comp.arm_inst_id, dtype=_np.int32)
            for d in range(d_cur_max):
                v_mask = valid_d[:, d]
                op_d = ops_seg[:, d]
                sd = s_d[:, d]
                ed = sd + op_dur[op_d]
                res_ed = ed
                if comp.has_any_blocking and d + 1 < d_cur_max:
                    has_next = valid_d[:, d + 1]
                    op_next = ops_seg[:, d + 1]
                    blk_next = has_next & op_blocking[op_next]
                    pickup_next = s_d[:, d + 1] - op_arm_t[op_next]
                    res_ed = _np.where(blk_next, _np.maximum(ed, pickup_next), ed)

                if comp.has_any_arm:
                    use_arm_d = v_mask & op_uses_arm[op_d]
                    if bool(use_arm_d.any()):
                        eff_td = op_arm_t[op_d]
                        _append_pool_interval(use_arm_d, arm_m_full, sd - eff_td, sd)
                _append_pool_interval(v_mask, op_inst[op_d], sd, res_ed)
                out_starts[k_all, op_d] = _np.where(v_mask, sd, out_starts[k_all, op_d])
                out_ends[k_all, op_d] = _np.where(v_mask, ed, out_ends[k_all, op_d])

            last_d = lens - 1
            last_op = ops_seg[k_all, last_d]
            last_end = out_ends[k_all, last_op]

        nxt_seg_pos = cur_seg_pos[k_all, j_pick] + 1
        cur_seg_pos[k_all, j_pick] = nxt_seg_pos
        still_has_seg = nxt_seg_pos < job_num_segs[j_pick]
        active[k_all, j_pick] = still_has_seg
        if bool(still_has_seg.any()):
            nxt_seg_clamped = _np.minimum(nxt_seg_pos, job_num_segs[j_pick] - 1)
            nxt_seg_id = job_seg_offset[j_pick] + nxt_seg_clamped
            nxt_first_op = seg_ops[nxt_seg_id, 0]
            nxt_ready = last_end + op_min_w[nxt_first_op]
            ready[k_all, j_pick] = _np.where(still_has_seg, nxt_ready, ready[k_all, j_pick])

    return out_starts, out_ends, out_units


def _rollout_batch_numpy_with_setup(
    comp: _CompiledRolloutInstance,
    w_ready: Any,
    w_slack: Any,
    static_prio: Any,
) -> tuple[Any, Any, Any]:
    """Execute ``[K, N_ops]`` parallel rollout in NumPy SIMD when sequence-dependent setups exist."""
    assert _np is not None
    K = int(w_ready.shape[0])
    J = comp.n_jobs
    N = comp.n_ops
    U = comp.n_units
    C = comp.c_max
    L_cap = comp.max_ops_per_unit_bound

    k_all = _np.arange(K, dtype=_np.int32)
    k_all_col = k_all[:, None]

    inst_units = _np.asarray(comp.inst_units, dtype=_np.int32)
    inst_unit_mask = _np.asarray(comp.inst_unit_mask, dtype=bool)
    setup_lut = _np.asarray(comp.setup_lut, dtype=_np.int32) if comp.has_any_setup else None

    op_inst = _np.asarray(comp.op_inst, dtype=_np.int32)
    op_dur = _np.asarray(comp.op_dur, dtype=_np.int32)
    op_min_w = _np.asarray(comp.op_eff_min_wait, dtype=_np.int32)
    op_max_w = _np.asarray(comp.op_max_wait, dtype=_np.int32)
    op_uses_arm = _np.asarray(comp.op_uses_arm, dtype=bool)
    op_arm_t = _np.asarray(comp.op_arm_eff_t, dtype=_np.int32)
    op_blocking = _np.asarray(comp.op_blocking_prev, dtype=bool)
    op_tag = _np.asarray(comp.op_tag, dtype=_np.int32)

    job_seg_offset = _np.asarray(comp.job_seg_offset, dtype=_np.int32)
    job_num_segs = _np.asarray(comp.job_num_segs, dtype=_np.int32)
    has_dl_arr = _np.asarray(comp.job_has_deadline, dtype=bool)
    raw_dl_arr = _np.asarray(comp.job_deadline, dtype=_np.float64)
    fmax_dl = float(raw_dl_arr[has_dl_arr].max()) if has_dl_arr.any() else 1000.0
    job_dl_f = _np.where(has_dl_arr, raw_dl_arr, fmax_dl * 8.0 + 10000.0)

    seg_len = _np.asarray(comp.seg_len, dtype=_np.int32)
    seg_ops = _np.asarray(comp.seg_ops, dtype=_np.int32)

    slot_s = _np.full((K, U, L_cap), _INF_INT, dtype=_np.int32)
    slot_e = _np.full((K, U, L_cap), _INF_INT, dtype=_np.int32)
    slot_tag = _np.zeros((K, U, L_cap), dtype=_np.int32)
    unit_cnt = _np.zeros((K, U), dtype=_np.int32)
    l_cur = 0

    out_starts = _np.zeros((K, N), dtype=_np.int32)
    out_ends = _np.zeros((K, N), dtype=_np.int32)
    out_units = _np.zeros((K, N), dtype=_np.int32)

    ready = _np.broadcast_to(
        _np.asarray(comp.job_release, dtype=_np.int32)[None, :], (K, J)
    ).copy()
    cur_seg_pos = _np.zeros((K, J), dtype=_np.int32)
    active = _np.ones((K, J), dtype=bool)

    def _find_slot_sub(
        sub_k: Any,
        m_ids: Any,
        earliest: Any,
        durs: Any,
        tags: Any,
    ) -> tuple[Any, Any, Any, Any]:
        """Vectorized gap query over ``sub_k`` rollouts of length ``Ks <= K``."""
        ks = int(sub_k.shape[0])
        u_g = inst_units[m_ids]  # [Ks, C]
        u_ok = inst_unit_mask[m_ids]  # [Ks, C]
        if l_cur == 0:
            return (
                earliest.copy(),
                _np.zeros(ks, dtype=_np.int32),
                u_g[:, 0],
                _np.full(ks, _INF_INT, dtype=_np.int32),
            )

        sub_col = sub_k[:, None]
        s_g = slot_s[sub_col, u_g, :l_cur]  # [Ks, C, L]
        e_g = slot_e[sub_col, u_g, :l_cur]  # [Ks, C, L]
        ear_3d = earliest[:, None, None]
        dur_3d = durs[:, None, None]

        if setup_lut is None:
            g_lo = _np.empty((ks, C, l_cur + 1), dtype=_np.int32)
            g_lo[:, :, 0] = earliest[:, None]
            _np.maximum(ear_3d, e_g, out=g_lo[:, :, 1:])

            max_re_3d = _np.empty((ks, C, l_cur + 1), dtype=_np.int32)
            max_re_3d[:, :, :l_cur] = s_g
            max_re_3d[:, :, l_cur] = _INF_INT

            valid = _np.empty((ks, C, l_cur + 1), dtype=bool)
            valid[:, :, 0] = u_ok
            valid[:, :, 1:] = u_ok[:, :, None] & (s_g < _INF_HALF)
            valid &= (g_lo + dur_3d) <= max_re_3d
            cand_key = _np.where(valid, g_lo, _INF_INT)
        else:
            t_g = slot_tag[sub_col, u_g, :l_cur]
            tag_3d = tags[:, None, None]
            m_3d = m_ids[:, None, None]
            req_before = setup_lut[m_3d, t_g, tag_3d]
            req_after_0 = setup_lut[m_ids[:, None], tags[:, None], t_g[:, :, 0]]
            req_after = _np.zeros((ks, C, l_cur + 1), dtype=_np.int32)
            req_after[:, :, 0] = req_after_0
            if l_cur > 1:
                req_after[:, :, 1:l_cur] = setup_lut[m_3d, tag_3d, t_g[:, :, 1:]]

            s_next_all = _np.empty((ks, C, l_cur + 1), dtype=_np.int32)
            s_next_all[:, :, :l_cur] = s_g
            s_next_all[:, :, l_cur] = _INF_INT
            req_after = _np.where(s_next_all < _INF_HALF, req_after, 0)

            g_lo = _np.empty((ks, C, l_cur + 1), dtype=_np.int32)
            g_lo[:, :, 0] = earliest[:, None]
            _np.maximum(ear_3d, e_g + req_before, out=g_lo[:, :, 1:])
            max_re_3d = s_next_all - req_after

            valid = _np.empty((ks, C, l_cur + 1), dtype=bool)
            valid[:, :, 0] = u_ok
            valid[:, :, 1:] = u_ok[:, :, None] & (s_g < _INF_HALF)
            valid &= (g_lo + dur_3d) <= max_re_3d

            inc_setup_all = _np.zeros((ks, C, l_cur + 1), dtype=_np.int32)
            inc_setup_all[:, :, 1:] = req_before
            cand_key = _np.where(
                valid,
                g_lo * 64 + _np.minimum(63, inc_setup_all),
                _INF_INT * 2,
            )

        flat_best = cand_key.reshape(ks, -1).argmin(axis=1)
        g_width = l_cur + 1
        best_c = (flat_best // g_width).astype(_np.int32)
        best_g = flat_best % g_width
        sub_local = _np.arange(ks, dtype=_np.int32)
        return (
            g_lo[sub_local, best_c, best_g],
            best_c,
            u_g[sub_local, best_c],
            max_re_3d[sub_local, best_c, best_g],
        )

    def _find_op_with_arm_sub(
        sub_k: Any,
        op_ids: Any,
        earliest: Any,
    ) -> tuple[Any, Any, Any, Any, Any]:
        ks = int(sub_k.shape[0])
        m_ids = op_inst[op_ids]
        durs = op_dur[op_ids]
        tags = op_tag[op_ids]
        if not comp.has_any_arm:
            sv, cv, uv, mrev = _find_slot_sub(sub_k, m_ids, earliest, durs, tags)
            return sv, cv, uv, mrev, _np.zeros(ks, dtype=_np.int32)

        uses_arm = op_uses_arm[op_ids]
        if not bool(uses_arm.any()):
            sv, cv, uv, mrev = _find_slot_sub(sub_k, m_ids, earliest, durs, tags)
            return sv, cv, uv, mrev, _np.zeros(ks, dtype=_np.int32)

        eff_t = op_arm_t[op_ids]
        arm_m = _np.full(ks, comp.arm_inst_id, dtype=_np.int32)
        zero_tags = _np.zeros(ks, dtype=_np.int32)
        t_cur = earliest.copy()
        sv = earliest.copy()
        cv = _np.zeros(ks, dtype=_np.int32)
        uv = _np.zeros(ks, dtype=_np.int32)
        mrev = _np.full(ks, _INF_INT, dtype=_np.int32)
        arm_u = _np.zeros(ks, dtype=_np.int32)

        for _ in range(16):
            arm_s, _, arm_u_cand, _ = _find_slot_sub(
                sub_k, arm_m, t_cur - eff_t, eff_t, zero_tags
            )
            t_after_arm = _np.where(uses_arm, arm_s + eff_t, t_cur)
            sv, cv, uv, mrev = _find_slot_sub(sub_k, m_ids, t_after_arm, durs, tags)
            arm_u = _np.where(uses_arm, arm_u_cand, 0)
            if bool(_np.all(sv == t_after_arm)):
                break
            t_cur = sv
        return sv, cv, uv, mrev, arm_u

    def _insert_interval_vec(
        active_mask: Any,
        u_target: Any,
        s_new: Any,
        e_new: Any,
        t_new: Any,
    ) -> None:
        nonlocal l_cur
        pos_dur = active_mask & (e_new > s_new)
        if not bool(pos_dur.any()):
            return
        rows_s = slot_s[k_all, u_target, :l_cur]
        ins_pos = (
            (rows_s <= s_new[:, None]).sum(axis=1)
            if l_cur > 0
            else _np.zeros(K, dtype=_np.int32)
        )
        new_len = l_cur + 1
        col_idx = _np.arange(new_len, dtype=_np.int32)[None, :]
        old_s_pad = slot_s[k_all, u_target, :new_len]
        old_e_pad = slot_e[k_all, u_target, :new_len]
        prev_idx = _np.maximum(0, col_idx - 1)
        shifted_s = old_s_pad[k_all_col, prev_idx]
        shifted_e = old_e_pad[k_all_col, prev_idx]

        before_m = col_idx < ins_pos[:, None]
        eq_m = col_idx == ins_pos[:, None]
        upd_s = _np.where(before_m, old_s_pad, _np.where(eq_m, s_new[:, None], shifted_s))
        upd_e = _np.where(before_m, old_e_pad, _np.where(eq_m, e_new[:, None], shifted_e))

        slot_s[k_all, u_target, :new_len] = _np.where(pos_dur[:, None], upd_s, old_s_pad)
        slot_e[k_all, u_target, :new_len] = _np.where(pos_dur[:, None], upd_e, old_e_pad)

        if setup_lut is not None:
            old_t_pad = slot_tag[k_all, u_target, :new_len]
            shifted_t = old_t_pad[k_all_col, prev_idx]
            upd_t = _np.where(
                before_m, old_t_pad, _np.where(eq_m, t_new[:, None], shifted_t)
            )
            slot_tag[k_all, u_target, :new_len] = _np.where(pos_dur[:, None], upd_t, old_t_pad)

        unit_cnt[k_all, u_target] += pos_dur.astype(_np.int32)
        max_cnt = int(_np.max(unit_cnt))
        if max_cnt > l_cur:
            l_cur = max_cnt

    for _ in range(comp.n_segs):
        clamped_pos = _np.minimum(cur_seg_pos, job_num_segs[None, :] - 1)
        seg_mat = job_seg_offset[None, :] + clamped_pos
        ready_f = ready.astype(_np.float64)
        dyn_prio = (
            w_ready[:, None] * ready_f
            + w_slack[:, None] * (job_dl_f[None, :] - ready_f)
            + static_prio[k_all_col, seg_mat]
        )
        dyn_prio = _np.where(active, dyn_prio, 1e30)
        j_pick = dyn_prio.argmin(axis=1)
        s_pick = seg_mat[k_all, j_pick]
        ready_a = ready[k_all, j_pick]
        lens = seg_len[s_pick]
        d_cur_max = int(_np.max(lens))

        if d_cur_max == 1:
            op0 = seg_ops[s_pick, 0]
            s0, c0, u0, _, arm_u0 = _find_op_with_arm_sub(k_all, op0, ready_a)
            e0 = s0 + op_dur[op0]
            if comp.has_any_arm:
                use_arm0 = op_uses_arm[op0]
                if bool(use_arm0.any()):
                    eff_t0 = op_arm_t[op0]
                    _insert_interval_vec(
                        use_arm0, arm_u0, s0 - eff_t0, s0, _np.zeros(K, dtype=_np.int32)
                    )
            _insert_interval_vec(_np.ones(K, dtype=bool), u0, s0, e0, op_tag[op0])
            out_starts[k_all, op0] = s0
            out_ends[k_all, op0] = e0
            out_units[k_all, op0] = c0
            last_op = op0
            last_end = e0
        else:
            ops_seg = seg_ops[s_pick, :d_cur_max]
            valid_d = _np.arange(d_cur_max, dtype=_np.int32)[None, :] < lens[:, None]

            lo_d = _np.zeros((K, d_cur_max), dtype=_np.int32)
            lo_d[:, 0] = ready_a
            s_d = _np.zeros((K, d_cur_max), dtype=_np.int32)
            c_d = _np.zeros((K, d_cur_max), dtype=_np.int32)
            u_d = _np.zeros((K, d_cur_max), dtype=_np.int32)
            mre_d = _np.full((K, d_cur_max), _INF_INT, dtype=_np.int32)
            arm_u_d = _np.zeros((K, d_cur_max), dtype=_np.int32)

            # Active-subset right-shift propagation: shrinks sub_k dynamically (256 -> ~15 -> 0)
            sub_k = k_all
            max_shift_iters = 40 if d_cur_max <= 6 else 12
            for _shift_it in range(max_shift_iters):
                ops_sub = ops_seg[sub_k]
                val_sub = valid_d[sub_k]
                for d in range(d_cur_max):
                    op_d = ops_sub[:, d]
                    if d > 0:
                        prev_op = ops_sub[:, d - 1]
                        prev_e = s_d[sub_k, d - 1] + op_dur[prev_op]
                        min_lag = prev_e + op_min_w[op_d]
                        if setup_lut is not None:
                            same_inst = op_inst[op_d] == op_inst[prev_op]
                            req_intra = setup_lut[
                                op_inst[op_d], op_tag[prev_op], op_tag[op_d]
                            ]
                            min_lag = _np.where(
                                same_inst, _np.maximum(min_lag, prev_e + req_intra), min_lag
                            )
                        lo_d[sub_k, d] = _np.where(
                            val_sub[:, d],
                            _np.maximum(lo_d[sub_k, d], min_lag),
                            lo_d[sub_k, d],
                        )
                    sd, cd, ud, mred, armud = _find_op_with_arm_sub(
                        sub_k, op_d, lo_d[sub_k, d]
                    )
                    v_m = val_sub[:, d]
                    s_d[sub_k, d] = _np.where(v_m, sd, s_d[sub_k, d])
                    c_d[sub_k, d] = _np.where(v_m, cd, c_d[sub_k, d])
                    u_d[sub_k, d] = _np.where(v_m, ud, u_d[sub_k, d])
                    mre_d[sub_k, d] = _np.where(v_m, mred, mre_d[sub_k, d])
                    arm_u_d[sub_k, d] = _np.where(v_m, armud, arm_u_d[sub_k, d])

                ks = int(sub_k.shape[0])
                tightened_sub = _np.zeros(ks, dtype=bool)
                for d in range(d_cur_max - 1, 0, -1):
                    v_m = val_sub[:, d]
                    if not bool(v_m.any()):
                        continue
                    op_d = ops_sub[:, d]
                    prev_op = ops_sub[:, d - 1]
                    prev_dur = op_dur[prev_op]
                    prev_s = s_d[sub_k, d - 1]
                    prev_e = prev_s + prev_dur
                    cur_s = _np.maximum(s_d[sub_k, d], lo_d[sub_k, d])
                    mw = op_max_w[op_d]
                    win_over = v_m & (mw < _INF_HALF) & (cur_s - prev_e > mw)
                    need_from_win = _np.maximum(prev_s + 1, cur_s - mw - prev_dur)

                    if comp.has_any_blocking:
                        blk = v_m & op_blocking[op_d]
                        eff_td = op_arm_t[op_d]
                        hold_over = blk & (cur_s - eff_td > mre_d[sub_k, d - 1])
                        need_from_hold = _np.maximum(
                            prev_s + 1, mre_d[sub_k, d - 1] - prev_dur + 1
                        )
                    else:
                        hold_over = _np.zeros(ks, dtype=bool)
                        need_from_hold = prev_s

                    over = win_over | hold_over
                    if bool(over.any()):
                        target_lo = _np.where(
                            win_over & hold_over,
                            _np.maximum(need_from_win, need_from_hold),
                            _np.where(win_over, need_from_win, need_from_hold),
                        )
                        old_lo = lo_d[sub_k, d - 1]
                        upd_lo = _np.where(over, _np.maximum(old_lo, target_lo), old_lo)
                        changed = upd_lo > old_lo
                        if bool(changed.any()):
                            tightened_sub |= changed
                            lo_d[sub_k, d - 1] = upd_lo
                            for d_sub in range(d, d_cur_max):
                                lo_d[sub_k, d_sub] = _np.where(changed, 0, lo_d[sub_k, d_sub])

                if not bool(tightened_sub.any()):
                    break
                sub_k = sub_k[tightened_sub]

            for d in range(d_cur_max):
                v_mask = valid_d[:, d]
                op_d = ops_seg[:, d]
                sd = s_d[:, d]
                ed = sd + op_dur[op_d]
                res_ed = ed
                if comp.has_any_blocking and d + 1 < d_cur_max:
                    has_next = valid_d[:, d + 1]
                    op_next = ops_seg[:, d + 1]
                    blk_next = has_next & op_blocking[op_next]
                    pickup_next = s_d[:, d + 1] - op_arm_t[op_next]
                    res_ed = _np.where(blk_next, _np.maximum(ed, pickup_next), ed)

                if comp.has_any_arm:
                    use_arm_d = v_mask & op_uses_arm[op_d]
                    if bool(use_arm_d.any()):
                        eff_td = op_arm_t[op_d]
                        _insert_interval_vec(
                            use_arm_d,
                            arm_u_d[:, d],
                            sd - eff_td,
                            sd,
                            _np.zeros(K, dtype=_np.int32),
                        )
                _insert_interval_vec(v_mask, u_d[:, d], sd, res_ed, op_tag[op_d])

                out_starts[k_all, op_d] = _np.where(v_mask, sd, out_starts[k_all, op_d])
                out_ends[k_all, op_d] = _np.where(v_mask, ed, out_ends[k_all, op_d])
                out_units[k_all, op_d] = _np.where(v_mask, c_d[:, d], out_units[k_all, op_d])

            last_d = lens - 1
            last_op = ops_seg[k_all, last_d]
            last_end = out_ends[k_all, last_op]

        nxt_seg_pos = cur_seg_pos[k_all, j_pick] + 1
        cur_seg_pos[k_all, j_pick] = nxt_seg_pos
        still_has_seg = nxt_seg_pos < job_num_segs[j_pick]
        active[k_all, j_pick] = still_has_seg
        if bool(still_has_seg.any()):
            nxt_seg_clamped = _np.minimum(nxt_seg_pos, job_num_segs[j_pick] - 1)
            nxt_seg_id = job_seg_offset[j_pick] + nxt_seg_clamped
            nxt_first_op = seg_ops[nxt_seg_id, 0]
            nxt_ready = last_end + op_min_w[nxt_first_op]
            ready[k_all, j_pick] = _np.where(still_has_seg, nxt_ready, ready[k_all, j_pick])

    return out_starts, out_ends, out_units


def _rollout_batch_torch(
    comp: _CompiledRolloutInstance,
    w_ready_np: Any,
    w_slack_np: Any,
    static_prio_np: Any,
    device_str: str,
) -> tuple[Any, Any, Any]:
    """Execute ``[K, N_ops]`` parallel rollout in PyTorch (CPU or CUDA GPU tensors)."""
    assert _torch is not None
    if comp.has_any_setup:
        return _rollout_batch_torch_with_setup(
            comp, w_ready_np, w_slack_np, static_prio_np, device_str
        )

    dev = _torch.device(device_str)
    K = int(w_ready_np.shape[0])
    J = comp.n_jobs
    N = comp.n_ops
    M = comp.n_insts
    L_cap = comp.max_ops_per_unit_bound

    k_all = _torch.arange(K, device=dev, dtype=_torch.long)
    k_all_col = k_all.unsqueeze(1)

    w_ready = _torch.as_tensor(w_ready_np, device=dev, dtype=_torch.float64)
    w_slack = _torch.as_tensor(w_slack_np, device=dev, dtype=_torch.float64)
    static_prio = _torch.as_tensor(static_prio_np, device=dev, dtype=_torch.float64)

    inst_caps = _torch.tensor(comp.inst_caps, device=dev, dtype=_torch.int32)
    op_inst = _torch.tensor(comp.op_inst, device=dev, dtype=_torch.long)
    op_dur = _torch.tensor(comp.op_dur, device=dev, dtype=_torch.int32)
    op_min_w = _torch.tensor(comp.op_eff_min_wait, device=dev, dtype=_torch.int32)
    op_max_w = _torch.tensor(comp.op_max_wait, device=dev, dtype=_torch.int32)
    op_uses_arm = _torch.tensor(comp.op_uses_arm, device=dev, dtype=_torch.bool)
    op_arm_t = _torch.tensor(comp.op_arm_eff_t, device=dev, dtype=_torch.int32)
    op_blocking = _torch.tensor(comp.op_blocking_prev, device=dev, dtype=_torch.bool)

    job_seg_offset = _torch.tensor(comp.job_seg_offset, device=dev, dtype=_torch.long)
    job_num_segs = _torch.tensor(comp.job_num_segs, device=dev, dtype=_torch.long)
    job_dl_raw = _torch.tensor(comp.job_deadline, device=dev, dtype=_torch.float64)
    job_has_dl = _torch.tensor(comp.job_has_deadline, device=dev, dtype=_torch.bool)
    fmax_dl = (
        float(job_dl_raw[job_has_dl].max().item())
        if bool(job_has_dl.any().item())
        else 1000.0
    )
    job_dl_f = _torch.where(
        job_has_dl, job_dl_raw, _torch.full_like(job_dl_raw, fmax_dl * 8.0 + 10000.0)
    )

    seg_len = _torch.tensor(comp.seg_len, device=dev, dtype=_torch.long)
    seg_ops = _torch.tensor(comp.seg_ops, device=dev, dtype=_torch.long)

    iv_s = _torch.full((K, M, L_cap), _INF_INT, device=dev, dtype=_torch.int32)
    iv_e = _torch.zeros((K, M, L_cap), device=dev, dtype=_torch.int32)
    inst_cnt = _torch.zeros((K, M), device=dev, dtype=_torch.long)
    l_cur = 0

    out_starts = _torch.zeros((K, N), device=dev, dtype=_torch.int32)
    out_ends = _torch.zeros((K, N), device=dev, dtype=_torch.int32)
    out_units = _torch.zeros((K, N), device=dev, dtype=_torch.int32)

    ready = (
        _torch.tensor(comp.job_release, device=dev, dtype=_torch.int32)
        .unsqueeze(0)
        .expand(K, J)
        .clone()
    )
    cur_seg_pos = _torch.zeros((K, J), device=dev, dtype=_torch.long)
    active = _torch.ones((K, J), device=dev, dtype=_torch.bool)
    ones_mask_k = _torch.ones(K, device=dev, dtype=_torch.bool)

    def _find_pool_slot_sub_t(
        sub_k: Any, m_ids: Any, earliest: Any, durs: Any
    ) -> tuple[Any, Any]:
        ks = int(sub_k.shape[0])
        if l_cur == 0:
            return earliest.clone(), _torch.full((ks,), _INF_INT, device=dev, dtype=_torch.int32)

        s_arr = iv_s[sub_k, m_ids, :l_cur]
        e_arr = iv_e[sub_k, m_ids, :l_cur]
        caps = inst_caps[m_ids]

        cands = _torch.cat([earliest.unsqueeze(1), _torch.maximum(earliest.unsqueeze(1), e_arr)], dim=1)
        occ_c = (
            (s_arr.unsqueeze(1) <= cands.unsqueeze(2))
            & (cands.unsqueeze(2) < e_arr.unsqueeze(1))
        ).sum(dim=2)
        valid_c = occ_c < caps.unsqueeze(1)

        occ_at_sq = (
            (s_arr.unsqueeze(2) <= s_arr.unsqueeze(1))
            & (s_arr.unsqueeze(1) < e_arr.unsqueeze(2))
        ).sum(dim=1)
        full_sq = (s_arr < _INF_HALF) & (occ_at_sq >= caps.unsqueeze(1))

        cand_end = cands + durs.unsqueeze(1)
        blocked = (
            (cands.unsqueeze(2) < s_arr.unsqueeze(1))
            & (s_arr.unsqueeze(1) < cand_end.unsqueeze(2))
            & full_sq.unsqueeze(1)
        ).any(dim=2)
        valid_c = valid_c & (~blocked)

        best_p = _torch.where(valid_c, cands, _INF_INT).argmin(dim=1)
        sub_local = _torch.arange(ks, device=dev, dtype=_torch.long)
        chosen_s = cands[sub_local, best_p]
        if not comp.has_any_blocking:
            return chosen_s, _torch.full((ks,), _INF_INT, device=dev, dtype=_torch.int32)

        future_full = full_sq & (s_arr > chosen_s.unsqueeze(1))
        max_re = _torch.where(future_full, s_arr, _INF_INT).amin(dim=1)
        return chosen_s, max_re

    def _find_op_sub_t(sub_k: Any, op_ids: Any, earliest: Any) -> tuple[Any, Any]:
        m_ids = op_inst[op_ids]
        durs = op_dur[op_ids]
        if not comp.has_any_arm:
            return _find_pool_slot_sub_t(sub_k, m_ids, earliest, durs)
        uses_arm = op_uses_arm[op_ids]
        if not bool(uses_arm.any().item()):
            return _find_pool_slot_sub_t(sub_k, m_ids, earliest, durs)

        ks = int(sub_k.shape[0])
        eff_t = op_arm_t[op_ids]
        arm_m = _torch.full((ks,), comp.arm_inst_id, device=dev, dtype=_torch.long)
        t_cur = earliest.clone()
        sv = earliest
        mrev = _torch.full((ks,), _INF_INT, device=dev, dtype=_torch.int32)
        for _ in range(16):
            arm_s, _ = _find_pool_slot_sub_t(sub_k, arm_m, t_cur - eff_t, eff_t)
            t_after = _torch.where(uses_arm, arm_s + eff_t, t_cur)
            sv, mrev = _find_pool_slot_sub_t(sub_k, m_ids, t_after, durs)
            if bool((sv == t_after).all().item()):
                break
            t_cur = sv
        return sv, mrev

    def _append_pool_interval_t(
        active_mask: Any, m_target: Any, s_new: Any, e_new: Any
    ) -> None:
        nonlocal l_cur
        pos_dur = active_mask & (e_new > s_new)
        if not bool(pos_dur.any().item()):
            return
        pos = inst_cnt[k_all, m_target]
        iv_s[k_all, m_target, pos] = _torch.where(pos_dur, s_new, iv_s[k_all, m_target, pos])
        iv_e[k_all, m_target, pos] = _torch.where(pos_dur, e_new, iv_e[k_all, m_target, pos])
        inst_cnt[k_all, m_target] = pos + pos_dur.to(_torch.long)
        max_c = int(inst_cnt.max().item())
        if max_c > l_cur:
            l_cur = max_c

    for _ in range(comp.n_segs):
        clamped_pos = _torch.minimum(cur_seg_pos, job_num_segs.unsqueeze(0) - 1)
        seg_mat = job_seg_offset.unsqueeze(0) + clamped_pos
        ready_f = ready.to(_torch.float64)
        dyn_prio = (
            w_ready.unsqueeze(1) * ready_f
            + w_slack.unsqueeze(1) * (job_dl_f.unsqueeze(0) - ready_f)
            + static_prio[k_all_col, seg_mat]
        )
        dyn_prio = _torch.where(active, dyn_prio, 1e30)
        j_pick = dyn_prio.argmin(dim=1)
        s_pick = seg_mat[k_all, j_pick]
        ready_a = ready[k_all, j_pick]
        lens = seg_len[s_pick]
        d_cur_max = int(lens.max().item())

        if d_cur_max == 1:
            op0 = seg_ops[s_pick, 0]
            s0, _ = _find_op_sub_t(k_all, op0, ready_a)
            e0 = s0 + op_dur[op0]
            if comp.has_any_arm:
                use_arm0 = op_uses_arm[op0]
                if bool(use_arm0.any().item()):
                    eff_t0 = op_arm_t[op0]
                    _append_pool_interval_t(
                        use_arm0,
                        _torch.full((K,), comp.arm_inst_id, device=dev, dtype=_torch.long),
                        s0 - eff_t0,
                        s0,
                    )
            _append_pool_interval_t(ones_mask_k, op_inst[op0], s0, e0)
            out_starts[k_all, op0] = s0
            out_ends[k_all, op0] = e0
            last_op = op0
            last_end = e0
        else:
            ops_seg = seg_ops[s_pick, :d_cur_max]
            valid_d = _torch.arange(d_cur_max, device=dev).unsqueeze(0) < lens.unsqueeze(1)
            lo_d = _torch.zeros((K, d_cur_max), device=dev, dtype=_torch.int32)
            lo_d[:, 0] = ready_a
            s_d = _torch.zeros((K, d_cur_max), device=dev, dtype=_torch.int32)
            mre_d = _torch.full((K, d_cur_max), _INF_INT, device=dev, dtype=_torch.int32)

            sub_k = k_all
            max_shift_iters = 40 if d_cur_max <= 6 else 12
            for _shift_it in range(max_shift_iters):
                ops_sub = ops_seg[sub_k]
                val_sub = valid_d[sub_k]
                for d in range(d_cur_max):
                    op_d = ops_sub[:, d]
                    if d > 0:
                        prev_op = ops_sub[:, d - 1]
                        min_lag = s_d[sub_k, d - 1] + op_dur[prev_op] + op_min_w[op_d]
                        lo_d[sub_k, d] = _torch.where(
                            val_sub[:, d], _torch.maximum(lo_d[sub_k, d], min_lag), lo_d[sub_k, d]
                        )
                    sd, mred = _find_op_sub_t(sub_k, op_d, lo_d[sub_k, d])
                    v_m = val_sub[:, d]
                    s_d[sub_k, d] = _torch.where(v_m, sd, s_d[sub_k, d])
                    mre_d[sub_k, d] = _torch.where(v_m, mred, mre_d[sub_k, d])

                ks = int(sub_k.shape[0])
                tightened_sub = _torch.zeros(ks, device=dev, dtype=_torch.bool)
                for d in range(d_cur_max - 1, 0, -1):
                    v_m = val_sub[:, d]
                    if not bool(v_m.any().item()):
                        continue
                    op_d = ops_sub[:, d]
                    prev_op = ops_sub[:, d - 1]
                    prev_dur = op_dur[prev_op]
                    prev_s = s_d[sub_k, d - 1]
                    prev_e = prev_s + prev_dur
                    cur_s = _torch.maximum(s_d[sub_k, d], lo_d[sub_k, d])
                    mw = op_max_w[op_d]
                    win_over = v_m & (mw < _INF_HALF) & (cur_s - prev_e > mw)
                    need_from_win = _torch.maximum(prev_s + 1, cur_s - mw - prev_dur)
                    if comp.has_any_blocking:
                        blk = v_m & op_blocking[op_d]
                        eff_td = op_arm_t[op_d]
                        hold_over = blk & (cur_s - eff_td > mre_d[sub_k, d - 1])
                        need_from_hold = _torch.maximum(
                            prev_s + 1, mre_d[sub_k, d - 1] - prev_dur + 1
                        )
                    else:
                        hold_over = _torch.zeros(ks, device=dev, dtype=_torch.bool)
                        need_from_hold = prev_s

                    over = win_over | hold_over
                    if bool(over.any().item()):
                        target_lo = _torch.where(
                            win_over & hold_over,
                            _torch.maximum(need_from_win, need_from_hold),
                            _torch.where(win_over, need_from_win, need_from_hold),
                        )
                        old_lo = lo_d[sub_k, d - 1]
                        upd_lo = _torch.where(over, _torch.maximum(old_lo, target_lo), old_lo)
                        changed = upd_lo > old_lo
                        if bool(changed.any().item()):
                            tightened_sub |= changed
                            lo_d[sub_k, d - 1] = upd_lo
                            for d_sub in range(d, d_cur_max):
                                lo_d[sub_k, d_sub] = _torch.where(changed, 0, lo_d[sub_k, d_sub])
                if not bool(tightened_sub.any().item()):
                    break
                sub_k = sub_k[tightened_sub]

            arm_m_full = _torch.full((K,), comp.arm_inst_id, device=dev, dtype=_torch.long)
            for d in range(d_cur_max):
                v_mask = valid_d[:, d]
                op_d = ops_seg[:, d]
                sd = s_d[:, d]
                ed = sd + op_dur[op_d]
                res_ed = ed
                if comp.has_any_blocking and d + 1 < d_cur_max:
                    has_next = valid_d[:, d + 1]
                    op_next = ops_seg[:, d + 1]
                    blk_next = has_next & op_blocking[op_next]
                    pickup_next = s_d[:, d + 1] - op_arm_t[op_next]
                    res_ed = _torch.where(blk_next, _torch.maximum(ed, pickup_next), ed)

                if comp.has_any_arm:
                    use_arm_d = v_mask & op_uses_arm[op_d]
                    if bool(use_arm_d.any().item()):
                        eff_td = op_arm_t[op_d]
                        _append_pool_interval_t(use_arm_d, arm_m_full, sd - eff_td, sd)
                _append_pool_interval_t(v_mask, op_inst[op_d], sd, res_ed)
                out_starts[k_all, op_d] = _torch.where(v_mask, sd, out_starts[k_all, op_d])
                out_ends[k_all, op_d] = _torch.where(v_mask, ed, out_ends[k_all, op_d])

            last_d = lens - 1
            last_op = ops_seg[k_all, last_d]
            last_end = out_ends[k_all, last_op]

        nxt_seg_pos = cur_seg_pos[k_all, j_pick] + 1
        cur_seg_pos[k_all, j_pick] = nxt_seg_pos
        still_has_seg = nxt_seg_pos < job_num_segs[j_pick]
        active[k_all, j_pick] = still_has_seg
        if bool(still_has_seg.any().item()):
            nxt_seg_clamped = _torch.minimum(nxt_seg_pos, job_num_segs[j_pick] - 1)
            nxt_seg_id = job_seg_offset[j_pick] + nxt_seg_clamped
            nxt_first_op = seg_ops[nxt_seg_id, 0]
            nxt_ready = last_end + op_min_w[nxt_first_op]
            ready[k_all, j_pick] = _torch.where(still_has_seg, nxt_ready, ready[k_all, j_pick])

    return (
        out_starts.detach().cpu().numpy(),
        out_ends.detach().cpu().numpy(),
        out_units.detach().cpu().numpy(),
    )


def _rollout_batch_torch_with_setup(
    comp: _CompiledRolloutInstance,
    w_ready_np: Any,
    w_slack_np: Any,
    static_prio_np: Any,
    device_str: str,
) -> tuple[Any, Any, Any]:
    """Execute ``[K, N_ops]`` parallel rollout in PyTorch when sequence-dependent setups exist."""
    assert _torch is not None
    dev = _torch.device(device_str)
    K = int(w_ready_np.shape[0])
    J = comp.n_jobs
    N = comp.n_ops
    U = comp.n_units
    C = comp.c_max
    L_cap = comp.max_ops_per_unit_bound

    k_all = _torch.arange(K, device=dev, dtype=_torch.long)
    k_all_col = k_all.unsqueeze(1)

    w_ready = _torch.as_tensor(w_ready_np, device=dev, dtype=_torch.float64)
    w_slack = _torch.as_tensor(w_slack_np, device=dev, dtype=_torch.float64)
    static_prio = _torch.as_tensor(static_prio_np, device=dev, dtype=_torch.float64)

    inst_units = _torch.tensor(comp.inst_units, device=dev, dtype=_torch.long)
    inst_unit_mask = _torch.tensor(comp.inst_unit_mask, device=dev, dtype=_torch.bool)
    setup_lut = (
        _torch.tensor(comp.setup_lut, device=dev, dtype=_torch.int32)
        if comp.has_any_setup
        else None
    )

    op_inst = _torch.tensor(comp.op_inst, device=dev, dtype=_torch.long)
    op_dur = _torch.tensor(comp.op_dur, device=dev, dtype=_torch.int32)
    op_min_w = _torch.tensor(comp.op_eff_min_wait, device=dev, dtype=_torch.int32)
    op_max_w = _torch.tensor(comp.op_max_wait, device=dev, dtype=_torch.int32)
    op_uses_arm = _torch.tensor(comp.op_uses_arm, device=dev, dtype=_torch.bool)
    op_arm_t = _torch.tensor(comp.op_arm_eff_t, device=dev, dtype=_torch.int32)
    op_blocking = _torch.tensor(comp.op_blocking_prev, device=dev, dtype=_torch.bool)
    op_tag = _torch.tensor(comp.op_tag, device=dev, dtype=_torch.long)

    job_seg_offset = _torch.tensor(comp.job_seg_offset, device=dev, dtype=_torch.long)
    job_num_segs = _torch.tensor(comp.job_num_segs, device=dev, dtype=_torch.long)
    job_dl_raw = _torch.tensor(comp.job_deadline, device=dev, dtype=_torch.float64)
    job_has_dl = _torch.tensor(comp.job_has_deadline, device=dev, dtype=_torch.bool)
    fmax_dl = float(job_dl_raw[job_has_dl].max().item()) if bool(job_has_dl.any().item()) else 1000.0
    job_dl_f = _torch.where(job_has_dl, job_dl_raw, _torch.full_like(job_dl_raw, fmax_dl * 8.0 + 10000.0))

    seg_len = _torch.tensor(comp.seg_len, device=dev, dtype=_torch.long)
    seg_ops = _torch.tensor(comp.seg_ops, device=dev, dtype=_torch.long)

    slot_s = _torch.full((K, U, L_cap), _INF_INT, device=dev, dtype=_torch.int32)
    slot_e = _torch.full((K, U, L_cap), _INF_INT, device=dev, dtype=_torch.int32)
    slot_tag = _torch.zeros((K, U, L_cap), device=dev, dtype=_torch.long)
    unit_cnt = _torch.zeros((K, U), device=dev, dtype=_torch.int32)
    l_cur = 0

    out_starts = _torch.zeros((K, N), device=dev, dtype=_torch.int32)
    out_ends = _torch.zeros((K, N), device=dev, dtype=_torch.int32)
    out_units = _torch.zeros((K, N), device=dev, dtype=_torch.int32)

    ready = (
        _torch.tensor(comp.job_release, device=dev, dtype=_torch.int32)
        .unsqueeze(0)
        .expand(K, J)
        .clone()
    )
    cur_seg_pos = _torch.zeros((K, J), device=dev, dtype=_torch.long)
    active = _torch.ones((K, J), device=dev, dtype=_torch.bool)
    zero_tags_k = _torch.zeros(K, device=dev, dtype=_torch.long)
    ones_mask_k = _torch.ones(K, device=dev, dtype=_torch.bool)

    def _find_slot_sub_t(
        sub_k: Any,
        m_ids: Any,
        earliest: Any,
        durs: Any,
        tags: Any,
    ) -> tuple[Any, Any, Any, Any]:
        ks = int(sub_k.shape[0])
        u_g = inst_units[m_ids]
        u_ok = inst_unit_mask[m_ids]
        if l_cur == 0:
            return (
                earliest.clone(),
                _torch.zeros(ks, device=dev, dtype=_torch.int32),
                u_g[:, 0],
                _torch.full((ks,), _INF_INT, device=dev, dtype=_torch.int32),
            )

        sub_col = sub_k.unsqueeze(1)
        s_g = slot_s[sub_col, u_g, :l_cur]
        e_g = slot_e[sub_col, u_g, :l_cur]
        ear_3d = earliest.view(ks, 1, 1)
        dur_3d = durs.view(ks, 1, 1)

        if setup_lut is None:
            g_lo = _torch.cat([ear_3d.expand(ks, C, 1), _torch.maximum(ear_3d, e_g)], dim=2)
            max_re_3d = _torch.cat(
                [s_g, _torch.full((ks, C, 1), _INF_INT, device=dev, dtype=_torch.int32)],
                dim=2,
            )
            slot_exists = _torch.cat(
                [_torch.ones((ks, C, 1), device=dev, dtype=_torch.bool), s_g < _INF_HALF],
                dim=2,
            )
            valid = u_ok.unsqueeze(2) & slot_exists & (g_lo + dur_3d <= max_re_3d)
            cand_key = _torch.where(valid, g_lo, _INF_INT)
        else:
            t_g = slot_tag[sub_col, u_g, :l_cur]
            tag_3d = tags.view(ks, 1, 1)
            m_3d = m_ids.view(ks, 1, 1)
            req_before = setup_lut[m_3d, t_g, tag_3d]
            req_after_0 = setup_lut[m_ids.unsqueeze(1), tags.unsqueeze(1), t_g[:, :, 0]]
            if l_cur > 1:
                req_after_mid = setup_lut[m_3d, tag_3d, t_g[:, :, 1:]]
                req_after = _torch.cat(
                    [
                        req_after_0.unsqueeze(2),
                        req_after_mid,
                        _torch.zeros((ks, C, 1), device=dev, dtype=_torch.int32),
                    ],
                    dim=2,
                )
            else:
                req_after = _torch.cat(
                    [
                        req_after_0.unsqueeze(2),
                        _torch.zeros((ks, C, 1), device=dev, dtype=_torch.int32),
                    ],
                    dim=2,
                )
            s_next_all = _torch.cat(
                [s_g, _torch.full((ks, C, 1), _INF_INT, device=dev, dtype=_torch.int32)],
                dim=2,
            )
            req_after = _torch.where(s_next_all < _INF_HALF, req_after, 0)
            g_lo = _torch.cat(
                [ear_3d.expand(ks, C, 1), _torch.maximum(ear_3d, e_g + req_before)], dim=2
            )
            max_re_3d = s_next_all - req_after
            slot_exists = _torch.cat(
                [_torch.ones((ks, C, 1), device=dev, dtype=_torch.bool), s_g < _INF_HALF],
                dim=2,
            )
            valid = u_ok.unsqueeze(2) & slot_exists & (g_lo + dur_3d <= max_re_3d)
            inc_setup_all = _torch.cat(
                [_torch.zeros((ks, C, 1), device=dev, dtype=_torch.int32), req_before], dim=2
            )
            cand_key = _torch.where(
                valid,
                g_lo.to(_torch.int64) * 64 + _torch.clamp(inc_setup_all.to(_torch.int64), max=63),
                _INF_INT * 128,
            )

        flat_best = cand_key.reshape(ks, -1).argmin(dim=1)
        g_width = l_cur + 1
        best_c = flat_best // g_width
        best_g = flat_best % g_width
        sub_local = _torch.arange(ks, device=dev, dtype=_torch.long)
        return (
            g_lo[sub_local, best_c, best_g],
            best_c.to(_torch.int32),
            u_g[sub_local, best_c],
            max_re_3d[sub_local, best_c, best_g],
        )

    def _find_op_with_arm_sub_t(
        sub_k: Any, op_ids: Any, earliest: Any
    ) -> tuple[Any, Any, Any, Any, Any]:
        ks = int(sub_k.shape[0])
        m_ids = op_inst[op_ids]
        durs = op_dur[op_ids]
        tags = op_tag[op_ids]
        if not comp.has_any_arm:
            sv, cv, uv, mrev = _find_slot_sub_t(sub_k, m_ids, earliest, durs, tags)
            return sv, cv, uv, mrev, _torch.zeros(ks, device=dev, dtype=_torch.long)

        uses_arm = op_uses_arm[op_ids]
        if not bool(uses_arm.any().item()):
            sv, cv, uv, mrev = _find_slot_sub_t(sub_k, m_ids, earliest, durs, tags)
            return sv, cv, uv, mrev, _torch.zeros(ks, device=dev, dtype=_torch.long)

        eff_t = op_arm_t[op_ids]
        arm_m = _torch.full((ks,), comp.arm_inst_id, device=dev, dtype=_torch.long)
        zero_tags = _torch.zeros(ks, device=dev, dtype=_torch.long)
        t_cur = earliest.clone()
        sv = earliest
        cv = _torch.zeros(ks, device=dev, dtype=_torch.int32)
        uv = _torch.zeros(ks, device=dev, dtype=_torch.long)
        mrev = _torch.full((ks,), _INF_INT, device=dev, dtype=_torch.int32)
        arm_u = _torch.zeros(ks, device=dev, dtype=_torch.long)
        for _ in range(16):
            arm_s, _, arm_u_cand, _ = _find_slot_sub_t(
                sub_k, arm_m, t_cur - eff_t, eff_t, zero_tags
            )
            t_after = _torch.where(uses_arm, arm_s + eff_t, t_cur)
            sv, cv, uv, mrev = _find_slot_sub_t(sub_k, m_ids, t_after, durs, tags)
            arm_u = _torch.where(uses_arm, arm_u_cand, 0)
            if bool((sv == t_after).all().item()):
                break
            t_cur = sv
        return sv, cv, uv, mrev, arm_u

    def _insert_interval_t(
        active_mask: Any, u_target: Any, s_new: Any, e_new: Any, t_new: Any
    ) -> None:
        nonlocal l_cur
        pos_dur = active_mask & (e_new > s_new)
        if not bool(pos_dur.any().item()):
            return
        rows_s = slot_s[k_all, u_target, :l_cur]
        ins_pos = (
            (rows_s <= s_new.unsqueeze(1)).sum(dim=1)
            if l_cur > 0
            else _torch.zeros(K, device=dev, dtype=_torch.long)
        )
        new_len = l_cur + 1
        col_idx = _torch.arange(new_len, device=dev, dtype=_torch.long).unsqueeze(0)
        old_s_pad = slot_s[k_all, u_target, :new_len]
        old_e_pad = slot_e[k_all, u_target, :new_len]
        prev_idx = _torch.clamp(col_idx - 1, min=0)
        shifted_s = old_s_pad[k_all_col, prev_idx]
        shifted_e = old_e_pad[k_all_col, prev_idx]
        before_m = col_idx < ins_pos.unsqueeze(1)
        eq_m = col_idx == ins_pos.unsqueeze(1)
        upd_s = _torch.where(before_m, old_s_pad, _torch.where(eq_m, s_new.unsqueeze(1), shifted_s))
        upd_e = _torch.where(before_m, old_e_pad, _torch.where(eq_m, e_new.unsqueeze(1), shifted_e))
        slot_s[k_all, u_target, :new_len] = _torch.where(pos_dur.unsqueeze(1), upd_s, old_s_pad)
        slot_e[k_all, u_target, :new_len] = _torch.where(pos_dur.unsqueeze(1), upd_e, old_e_pad)
        if setup_lut is not None:
            old_t_pad = slot_tag[k_all, u_target, :new_len]
            shifted_t = old_t_pad[k_all_col, prev_idx]
            upd_t = _torch.where(
                before_m, old_t_pad, _torch.where(eq_m, t_new.unsqueeze(1), shifted_t)
            )
            slot_tag[k_all, u_target, :new_len] = _torch.where(
                pos_dur.unsqueeze(1), upd_t, old_t_pad
            )
        unit_cnt[k_all, u_target] += pos_dur.to(_torch.int32)
        max_cnt = int(unit_cnt.max().item())
        if max_cnt > l_cur:
            l_cur = max_cnt

    for _ in range(comp.n_segs):
        clamped_pos = _torch.minimum(cur_seg_pos, job_num_segs.unsqueeze(0) - 1)
        seg_mat = job_seg_offset.unsqueeze(0) + clamped_pos
        ready_f = ready.to(_torch.float64)
        dyn_prio = (
            w_ready.unsqueeze(1) * ready_f
            + w_slack.unsqueeze(1) * (job_dl_f.unsqueeze(0) - ready_f)
            + static_prio[k_all_col, seg_mat]
        )
        dyn_prio = _torch.where(active, dyn_prio, 1e30)
        j_pick = dyn_prio.argmin(dim=1)
        s_pick = seg_mat[k_all, j_pick]
        ready_a = ready[k_all, j_pick]
        lens = seg_len[s_pick]
        d_cur_max = int(lens.max().item())

        if d_cur_max == 1:
            op0 = seg_ops[s_pick, 0]
            s0, c0, u0, _, arm_u0 = _find_op_with_arm_sub_t(k_all, op0, ready_a)
            e0 = s0 + op_dur[op0]
            if comp.has_any_arm:
                use_arm0 = op_uses_arm[op0]
                if bool(use_arm0.any().item()):
                    eff_t0 = op_arm_t[op0]
                    _insert_interval_t(use_arm0, arm_u0, s0 - eff_t0, s0, zero_tags_k)
            _insert_interval_t(ones_mask_k, u0, s0, e0, op_tag[op0])
            out_starts[k_all, op0] = s0
            out_ends[k_all, op0] = e0
            out_units[k_all, op0] = c0
            last_op = op0
            last_end = e0
        else:
            ops_seg = seg_ops[s_pick, :d_cur_max]
            valid_d = _torch.arange(d_cur_max, device=dev).unsqueeze(0) < lens.unsqueeze(1)
            lo_d = _torch.zeros((K, d_cur_max), device=dev, dtype=_torch.int32)
            lo_d[:, 0] = ready_a
            s_d = _torch.zeros((K, d_cur_max), device=dev, dtype=_torch.int32)
            c_d = _torch.zeros((K, d_cur_max), device=dev, dtype=_torch.int32)
            u_d = _torch.zeros((K, d_cur_max), device=dev, dtype=_torch.long)
            mre_d = _torch.full((K, d_cur_max), _INF_INT, device=dev, dtype=_torch.int32)
            arm_u_d = _torch.zeros((K, d_cur_max), device=dev, dtype=_torch.long)

            sub_k = k_all
            max_shift_iters = 40 if d_cur_max <= 6 else 12
            for _shift_it in range(max_shift_iters):
                ops_sub = ops_seg[sub_k]
                val_sub = valid_d[sub_k]
                for d in range(d_cur_max):
                    op_d = ops_sub[:, d]
                    if d > 0:
                        prev_op = ops_sub[:, d - 1]
                        prev_e = s_d[sub_k, d - 1] + op_dur[prev_op]
                        min_lag = prev_e + op_min_w[op_d]
                        if setup_lut is not None:
                            same_inst = op_inst[op_d] == op_inst[prev_op]
                            req_intra = setup_lut[
                                op_inst[op_d], op_tag[prev_op], op_tag[op_d]
                            ]
                            min_lag = _torch.where(
                                same_inst, _torch.maximum(min_lag, prev_e + req_intra), min_lag
                            )
                        lo_d[sub_k, d] = _torch.where(
                            val_sub[:, d], _torch.maximum(lo_d[sub_k, d], min_lag), lo_d[sub_k, d]
                        )
                    sd, cd, ud, mred, armud = _find_op_with_arm_sub_t(
                        sub_k, op_d, lo_d[sub_k, d]
                    )
                    v_m = val_sub[:, d]
                    s_d[sub_k, d] = _torch.where(v_m, sd, s_d[sub_k, d])
                    c_d[sub_k, d] = _torch.where(v_m, cd, c_d[sub_k, d])
                    u_d[sub_k, d] = _torch.where(v_m, ud, u_d[sub_k, d])
                    mre_d[sub_k, d] = _torch.where(v_m, mred, mre_d[sub_k, d])
                    arm_u_d[sub_k, d] = _torch.where(v_m, armud, arm_u_d[sub_k, d])

                ks = int(sub_k.shape[0])
                tightened_sub = _torch.zeros(ks, device=dev, dtype=_torch.bool)
                for d in range(d_cur_max - 1, 0, -1):
                    v_m = val_sub[:, d]
                    if not bool(v_m.any().item()):
                        continue
                    op_d = ops_sub[:, d]
                    prev_op = ops_sub[:, d - 1]
                    prev_dur = op_dur[prev_op]
                    prev_s = s_d[sub_k, d - 1]
                    prev_e = prev_s + prev_dur
                    cur_s = _torch.maximum(s_d[sub_k, d], lo_d[sub_k, d])
                    mw = op_max_w[op_d]
                    win_over = v_m & (mw < _INF_HALF) & (cur_s - prev_e > mw)
                    need_from_win = _torch.maximum(prev_s + 1, cur_s - mw - prev_dur)
                    if comp.has_any_blocking:
                        blk = v_m & op_blocking[op_d]
                        eff_td = op_arm_t[op_d]
                        hold_over = blk & (cur_s - eff_td > mre_d[sub_k, d - 1])
                        need_from_hold = _torch.maximum(
                            prev_s + 1, mre_d[sub_k, d - 1] - prev_dur + 1
                        )
                    else:
                        hold_over = _torch.zeros(ks, device=dev, dtype=_torch.bool)
                        need_from_hold = prev_s

                    over = win_over | hold_over
                    if bool(over.any().item()):
                        target_lo = _torch.where(
                            win_over & hold_over,
                            _torch.maximum(need_from_win, need_from_hold),
                            _torch.where(win_over, need_from_win, need_from_hold),
                        )
                        old_lo = lo_d[sub_k, d - 1]
                        upd_lo = _torch.where(over, _torch.maximum(old_lo, target_lo), old_lo)
                        changed = upd_lo > old_lo
                        if bool(changed.any().item()):
                            tightened_sub |= changed
                            lo_d[sub_k, d - 1] = upd_lo
                            for d_sub in range(d, d_cur_max):
                                lo_d[sub_k, d_sub] = _torch.where(changed, 0, lo_d[sub_k, d_sub])
                if not bool(tightened_sub.any().item()):
                    break
                sub_k = sub_k[tightened_sub]

            for d in range(d_cur_max):
                v_mask = valid_d[:, d]
                op_d = ops_seg[:, d]
                sd = s_d[:, d]
                ed = sd + op_dur[op_d]
                res_ed = ed
                if comp.has_any_blocking and d + 1 < d_cur_max:
                    has_next = valid_d[:, d + 1]
                    op_next = ops_seg[:, d + 1]
                    blk_next = has_next & op_blocking[op_next]
                    pickup_next = s_d[:, d + 1] - op_arm_t[op_next]
                    res_ed = _torch.where(blk_next, _torch.maximum(ed, pickup_next), ed)

                if comp.has_any_arm:
                    use_arm_d = v_mask & op_uses_arm[op_d]
                    if bool(use_arm_d.any().item()):
                        eff_td = op_arm_t[op_d]
                        _insert_interval_t(
                            use_arm_d, arm_u_d[:, d], sd - eff_td, sd, zero_tags_k
                        )
                _insert_interval_t(v_mask, u_d[:, d], sd, res_ed, op_tag[op_d])
                out_starts[k_all, op_d] = _torch.where(v_mask, sd, out_starts[k_all, op_d])
                out_ends[k_all, op_d] = _torch.where(v_mask, ed, out_ends[k_all, op_d])
                out_units[k_all, op_d] = _torch.where(v_mask, c_d[:, d], out_units[k_all, op_d])

            last_d = lens - 1
            last_op = ops_seg[k_all, last_d]
            last_end = out_ends[k_all, last_op]

        nxt_seg_pos = cur_seg_pos[k_all, j_pick] + 1
        cur_seg_pos[k_all, j_pick] = nxt_seg_pos
        still_has_seg = nxt_seg_pos < job_num_segs[j_pick]
        active[k_all, j_pick] = still_has_seg
        if bool(still_has_seg.any().item()):
            nxt_seg_clamped = _torch.minimum(nxt_seg_pos, job_num_segs[j_pick] - 1)
            nxt_seg_id = job_seg_offset[j_pick] + nxt_seg_clamped
            nxt_first_op = seg_ops[nxt_seg_id, 0]
            nxt_ready = last_end + op_min_w[nxt_first_op]
            ready[k_all, j_pick] = _torch.where(still_has_seg, nxt_ready, ready[k_all, j_pick])

    return (
        out_starts.detach().cpu().numpy(),
        out_ends.detach().cpu().numpy(),
        out_units.detach().cpu().numpy(),
    )


def _score_rollout_matrices_numpy(
    comp: _CompiledRolloutInstance,
    starts: Any,
    ends: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Vectorized ``[K]`` evaluation of window violations, deadline violations, tardiness,
    makespan, and sum of job flow times across all ``K`` rollouts simultaneously."""
    assert _np is not None
    K = int(starts.shape[0])
    op_idx = _np.asarray(comp.op_idx_in_job, dtype=_np.int32)
    has_pred = op_idx > 0
    if bool(has_pred.any()):
        succ_cols = _np.nonzero(has_pred)[0]
        pred_cols = succ_cols - 1
        waits = starts[:, succ_cols] - ends[:, pred_cols]
        mw = _np.asarray(comp.op_max_wait, dtype=_np.int32)[succ_cols][None, :]
        min_w = _np.asarray(comp.op_eff_min_wait, dtype=_np.int32)[succ_cols][None, :]
        win_viols = ((waits < min_w) | ((mw < _INF_HALF) & (waits > mw))).sum(axis=1)
    else:
        win_viols = _np.zeros(K, dtype=_np.int32)

    last_ops = _np.asarray(comp.job_last_op, dtype=_np.int32)
    job_ends = ends[:, last_ops]
    job_rels = _np.asarray(comp.job_release, dtype=_np.int32)[None, :]
    flow_sum = (job_ends - job_rels).sum(axis=1)
    makespans = ends.max(axis=1)

    has_dl = _np.asarray(comp.job_has_deadline, dtype=bool)
    if bool(has_dl.any()):
        dl_vals = _np.asarray(comp.job_deadline, dtype=_np.int32)[has_dl][None, :]
        je_dl = job_ends[:, has_dl]
        over_dl = _np.maximum(0, je_dl - dl_vals)
        dl_viols = (over_dl > 0).sum(axis=1)
        tardiness = over_dl.sum(axis=1)
    else:
        dl_viols = _np.zeros(K, dtype=_np.int32)
        tardiness = _np.zeros(K, dtype=_np.int32)

    return win_viols, dl_viols, tardiness, makespans, flow_sum


def _materialize_schedule_from_row(
    instance: Instance,
    comp: _CompiledRolloutInstance,
    starts_row: Any,
    ends_row: Any,
    units_row: Any,
    *,
    solver_name: str,
    status: str,
    solve_time_s: float,
    best_bound: float | None,
) -> Schedule:
    ops_list: list[ScheduledOp] = []
    for g_idx in range(comp.n_ops):
        j_id = comp.job_ids[comp.op_job[g_idx]]
        emit_u = int(units_row[g_idx]) if comp.op_emit_unit[g_idx] else None
        ops_list.append(
            ScheduledOp(
                job_id=j_id,
                op_index=comp.op_idx_in_job[g_idx],
                name=comp.op_name[g_idx],
                instrument=comp.op_inst_str[g_idx],
                start=int(starts_row[g_idx]),
                end=int(ends_row[g_idx]),
                unit_index=emit_u,
            )
        )
    return Schedule(
        instance_name=instance.name,
        solver=solver_name,
        ops=tuple(ops_list),
        status=status,
        solve_time_s=solve_time_s,
        best_bound=best_bound,
    )


def _stdlib_fallback_rollout(
    instance: Instance,
    comp: _CompiledRolloutInstance,
    batch_size: int,
    seed: int,
    top_k_orders: int,
    lb: int,
    t0: float,
) -> BatchedRolloutResult:
    """Pure-stdlib fallback when neither NumPy nor PyTorch is installed."""
    from labshift.lns import _decode_job_order, _precompute, _score_candidate

    rng = random.Random(seed)
    pre = _precompute(instance)
    rep = solve_greedy_repair(instance)
    best_ops = rep.ops
    best_sc, best_feas, best_ms = _score_candidate(instance, best_ops)
    feas_cnt = 1 if best_feas else 0
    min_wv = best_sc[2]
    orders_seen: list[tuple[str, ...]] = []

    n_trials = min(batch_size, 32)
    base_ids = list(pre.nonempty_ids)
    for idx in range(n_trials):
        trial = sorted(
            base_ids,
            key=lambda jid: (
                (pre.job_map[jid].deadline or 10**6) - (pre.job_map[jid].release + pre.chain_lens[jid])
                + rng.gauss(0.0, 8.0),
                jid,
            ),
        )
        ops_t, wv_t, dv_t, _, ms_t, _ = _decode_job_order(
            instance, trial, pre, allow_deadline_prune=(idx % 2 == 0)
        )
        min_wv = min(min_wv, wv_t)
        if wv_t + dv_t == 0:
            feas_cnt += 1
        if wv_t + dv_t == 0 or not best_feas:
            sc_t, feas_t, rms_t = _score_candidate(instance, ops_t)
            if sc_t < best_sc:
                best_sc, best_feas, best_ms = sc_t, feas_t, rms_t
                best_ops = tuple(ops_t)
        tup = tuple(trial)
        if len(orders_seen) < top_k_orders and tup not in orders_seen:
            orders_seen.append(tup)

    elapsed = time.perf_counter() - t0
    is_opt = best_feas and best_ms <= lb
    sched = Schedule(
        instance_name=instance.name,
        solver="batched_rollout",
        ops=best_ops,
        status="OPTIMAL" if is_opt else "OK",
        solve_time_s=elapsed,
        best_bound=float(lb) if is_opt else None,
    )
    return BatchedRolloutResult(
        schedule=sched,
        batch_size=batch_size,
        backend_used="python",
        device="cpu",
        feasible_count=feas_cnt,
        min_window_violations=min_wv,
        min_makespan=best_ms,
        lower_bound=lb,
        rollout_time_ms=elapsed * 1000.0,
        elite_job_orders=tuple(orders_seen),
        starts_matrix=None,
    )


def batched_priority_rollout(
    instance: Instance,
    *,
    batch_size: int = 256,
    seed: int | None = 0,
    backend: str = "auto",
    device: str | None = None,
    top_k_orders: int = 6,
    return_tensors: bool = False,
    allow_second_wave: bool = True,
) -> BatchedRolloutResult:
    """Evaluate ``K = batch_size`` parallel priority/tie-break rollouts in ``[K, N_ops]`` tensors."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"'batch_size' must be an integer >= 1, got {batch_size!r}.")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError(f"'seed' must be an integer or None, got {seed!r}.")
    if backend not in ("auto", "numpy", "torch", "python"):
        raise ValueError(
            f"Unsupported backend {backend!r}. Expected 'auto', 'numpy', 'torch', or 'python'."
        )

    t0 = time.perf_counter()
    eff_seed = 0 if seed is None else int(seed)
    lb = makespan_lower_bound(instance)

    if instance.total_operations == 0:
        empty_sched = Schedule(
            instance_name=instance.name,
            solver="batched_rollout",
            ops=(),
            status="OPTIMAL",
            solve_time_s=time.perf_counter() - t0,
            best_bound=0.0,
        )
        return BatchedRolloutResult(
            schedule=empty_sched,
            batch_size=batch_size,
            backend_used="noop",
            device="cpu",
            feasible_count=batch_size,
            min_window_violations=0,
            min_makespan=0,
            lower_bound=0,
            rollout_time_ms=(time.perf_counter() - t0) * 1000.0,
            elite_job_orders=(),
            starts_matrix=None,
        )

    if _has_infeasible_capacity(instance):
        infeas_sched = Schedule(
            instance_name=instance.name,
            solver="batched_rollout",
            ops=(),
            status="INFEASIBLE",
            solve_time_s=time.perf_counter() - t0,
            best_bound=None,
        )
        return BatchedRolloutResult(
            schedule=infeas_sched,
            batch_size=batch_size,
            backend_used="noop",
            device="cpu",
            feasible_count=0,
            min_window_violations=0,
            min_makespan=None,
            lower_bound=lb,
            rollout_time_ms=(time.perf_counter() - t0) * 1000.0,
            elite_job_orders=(),
            starts_matrix=None,
        )

    comp = _compile_instance(instance)

    chosen_backend = backend
    chosen_device = device or "cpu"
    if chosen_backend == "auto":
        if device is not None and str(device).startswith("cuda"):
            th = _ensure_torch()
            if th is not None and _np is not None:
                chosen_backend = "torch"
                chosen_device = str(device)
            elif _np is not None:
                chosen_backend = "numpy"
                chosen_device = "cpu"
            else:
                chosen_backend = "python"
                chosen_device = "cpu"
        elif _np is not None:
            # Check CUDA lazily only if torch is already loaded or explicitly requested,
            # or probe once safely when OS env is normal.
            th = _ensure_torch()
            if th is not None and bool(th.cuda.is_available()):
                chosen_backend = "torch"
                chosen_device = "cuda:0"
            else:
                chosen_backend = "numpy"
                chosen_device = "cpu"
        else:
            chosen_backend = "python"
            chosen_device = "cpu"
    elif chosen_backend == "torch":
        th = _ensure_torch()
        if th is None or _np is None:
            raise ImportError("Install torch and numpy to use backend='torch'.")
        if device is None:
            chosen_device = "cuda:0" if bool(th.cuda.is_available()) else "cpu"
    elif chosen_backend == "numpy":
        if _np is None:
            raise ImportError("Install numpy to use backend='numpy'.")
        chosen_device = "cpu"

    if chosen_backend == "python":
        return _stdlib_fallback_rollout(
            instance, comp, batch_size, eff_seed, top_k_orders, lb, t0
        )

    assert _np is not None
    w_ready, w_slack, static_prio = _build_portfolio_weights_numpy(comp, batch_size, eff_seed)

    if chosen_backend == "torch":
        starts, ends, units = _rollout_batch_torch(
            comp, w_ready, w_slack, static_prio, chosen_device
        )
        backend_label = (
            "torch_cuda" if str(chosen_device).startswith("cuda") else "torch_cpu"
        )
    else:
        starts, ends, units = _rollout_batch_numpy(comp, w_ready, w_slack, static_prio)
        backend_label = "numpy"

    win_v, dl_v, tard, ms, flow_sum = _score_rollout_matrices_numpy(comp, starts, ends)
    tot_v = win_v + dl_v

    # Violation-directed parallel Wave 2 when tight planted deadlines missed in Wave 1
    if (
        allow_second_wave
        and not return_tensors
        and comp.n_ops <= 120
        and int((tot_v == 0).sum()) == 0
        and batch_size >= 32
        and any(comp.job_has_deadline)
    ):
        seg_job_arr = _np.asarray(comp.seg_job, dtype=_np.int32)
        first_ops_arr = _np.asarray(comp.job_first_op, dtype=_np.int32)
        last_ops_arr = _np.asarray(comp.job_last_op, dtype=_np.int32)
        job_dls_arr = _np.asarray(comp.job_deadline, dtype=_np.int32)
        rng2 = _np.random.default_rng(eff_seed + 7919)

        # Single fast violation-directed parallel wave (k2=64) promoting late jobs ahead of blockers
        for _wave in range(1):
            order_cur = _np.lexsort((flow_sum, ms, tard, win_v, tot_v))
            n_elites = min(8, len(order_cur))
            k2 = min(64, batch_size // 2)
            w_r2 = _np.zeros(k2, dtype=_np.float64)
            w_s2 = _np.zeros(k2, dtype=_np.float64)
            sp2 = _np.zeros((k2, comp.n_segs), dtype=_np.float64)

            for idx2 in range(k2):
                src_k = int(order_cur[idx2 % n_elites])
                j_starts = starts[src_k, first_ops_arr]
                j_ends = ends[src_k, last_ops_arr]
                base_perm = _np.argsort(j_starts * 1000 + _np.arange(comp.n_jobs))
                pos_in_perm = _np.empty(comp.n_jobs, dtype=_np.float64)
                pos_in_perm[base_perm] = _np.arange(comp.n_jobs, dtype=_np.float64)

                over_j = _np.maximum(0, j_ends - job_dls_arr)
                # Jump violating jobs forward by 1..6 positions in the permutation + small jitter
                jump = _np.where(
                    over_j > 0,
                    -rng2.uniform(1.5, 6.5, size=comp.n_jobs) - over_j * 0.15,
                    rng2.normal(0.0, 0.65, size=comp.n_jobs),
                )
                perm2 = _np.argsort(pos_in_perm + jump)
                ranks2 = _np.empty_like(perm2)
                ranks2[perm2] = _np.arange(comp.n_jobs)
                if idx2 % 4 == 3:
                    w_r2[idx2] = 1.0
                    sp2[idx2] = ranks2[seg_job_arr].astype(_np.float64) * 12.0
                else:
                    w_r2[idx2] = 0.0
                    sp2[idx2] = ranks2[seg_job_arr].astype(_np.float64) * 100_000.0

            if chosen_backend == "torch":
                s2, e2, u2 = _rollout_batch_torch(comp, w_r2, w_s2, sp2, chosen_device)
            else:
                s2, e2, u2 = _rollout_batch_numpy(comp, w_r2, w_s2, sp2)
            wv2, dv2, tard2, ms2, flow2 = _score_rollout_matrices_numpy(comp, s2, e2)

            starts = _np.concatenate([starts, s2], axis=0)
            ends = _np.concatenate([ends, e2], axis=0)
            units = _np.concatenate([units, u2], axis=0)
            win_v = _np.concatenate([win_v, wv2], axis=0)
            dl_v = _np.concatenate([dl_v, dv2], axis=0)
            tard = _np.concatenate([tard, tard2], axis=0)
            ms = _np.concatenate([ms, ms2], axis=0)
            flow_sum = _np.concatenate([flow_sum, flow2], axis=0)
            tot_v = win_v + dl_v
            if int((tot_v == 0).sum()) > 0:
                break

    ranking = _np.lexsort((flow_sum, ms, tard, win_v, tot_v))
    best_k = int(ranking[0])
    feas_count = int((tot_v == 0).sum())
    min_wv = int(win_v.min())

    elite_orders: list[tuple[str, ...]] = []
    seen_orders: set[tuple[str, ...]] = set()
    first_ops = _np.asarray(comp.job_first_op, dtype=_np.int32)
    last_ops = _np.asarray(comp.job_last_op, dtype=_np.int32)
    for rk in ranking[: min(len(ranking), top_k_orders * 6)]:
        rk_i = int(rk)
        s_first = starts[rk_i, first_ops]
        e_last = ends[rk_i, last_ops]
        order_idx = sorted(
            range(comp.n_jobs), key=lambda j: (int(s_first[j]), int(e_last[j]), comp.job_ids[j])
        )
        tup = tuple(comp.job_ids[j] for j in order_idx)
        if tup not in seen_orders:
            seen_orders.add(tup)
            elite_orders.append(tup)
            if len(elite_orders) >= top_k_orders:
                break

    cand_ms = int(ms[best_k])
    cand_sched = _materialize_schedule_from_row(
        instance,
        comp,
        starts[best_k],
        ends[best_k],
        units[best_k],
        solver_name="batched_rollout",
        status="OK",
        solve_time_s=0.0,
        best_bound=None,
    )
    chk = check_schedule(instance, cand_sched)

    if not chk.feasible:
        rep = solve_greedy_repair(instance)
        rep_chk = check_schedule(instance, rep)
        if rep_chk.feasible or len(rep_chk.violations) < len(chk.violations):
            cand_sched = rep
            chk = rep_chk
            cand_ms = max((op.end for op in rep.ops), default=0)

    elapsed = time.perf_counter() - t0
    is_optimal = chk.feasible and cand_ms <= lb
    final_sched = Schedule(
        instance_name=instance.name,
        solver="batched_rollout",
        ops=cand_sched.ops,
        status="OPTIMAL" if is_optimal else "OK",
        solve_time_s=elapsed,
        best_bound=float(lb) if is_optimal else None,
    )

    return BatchedRolloutResult(
        schedule=final_sched,
        batch_size=batch_size,
        backend_used=backend_label,
        device=chosen_device,
        feasible_count=feas_count if chk.feasible else 0,
        min_window_violations=min_wv,
        min_makespan=cand_ms,
        lower_bound=lb,
        rollout_time_ms=elapsed * 1000.0,
        elite_job_orders=tuple(elite_orders),
        starts_matrix=starts[:batch_size] if return_tensors else None,
    )


def solve_batched_rollout(
    instance: Instance,
    *,
    batch_size: int = 256,
    seed: int | None = 0,
    backend: str = "auto",
    device: str | None = None,
) -> Schedule:
    """Solve an ``Instance`` via the ``K = 256`` batched parallel priority-dispatch portfolio."""
    return batched_priority_rollout(
        instance,
        batch_size=batch_size,
        seed=seed,
        backend=backend,
        device=device,
    ).schedule


# ---------------------------------------------------------------------------
# Sub-15ms Live Hardware Contingency & Delay Repair
# ---------------------------------------------------------------------------


def _assign_nominal_units(
    instance: Instance,
    schedule: Schedule,
) -> dict[tuple[str, int], int]:
    """Deterministically assign concrete ``0 .. cap - 1`` unit indices to ``schedule.ops``."""
    by_key = schedule.by_key()
    job_map = {j.job_id: j for j in instance.jobs}
    res_ends: dict[tuple[str, int], int] = {k: sop.end for k, sop in by_key.items()}
    if instance.blocking_handoff and "robot_arm" in instance.capacities:
        for job in instance.jobs:
            for idx in range(len(job.ops) - 1):
                pk = (job.job_id, idx)
                nk = (job.job_id, idx + 1)
                if pk in by_key and nk in by_key and instance.uses_robot_arm(
                    job.ops[idx].instrument, job.ops[idx + 1]
                ):
                    eff_t = instance.effective_transfer_time(
                        job.ops[idx].instrument, job.ops[idx + 1]
                    )
                    res_ends[pk] = max(res_ends[pk], by_key[nk].start - eff_t)

    by_inst: dict[str, list[ScheduledOp]] = defaultdict(list)
    for sop in schedule.ops:
        by_inst[sop.instrument].append(sop)

    assigned: dict[tuple[str, int], int] = {}
    for inst, sops in by_inst.items():
        cap = max(1, instance.capacities.get(inst, 1))
        if cap == 1:
            for sop in sops:
                assigned[(sop.job_id, sop.op_index)] = 0
            continue
        sops.sort(key=lambda o: (o.start, o.end, o.job_id, o.op_index))
        unit_free: list[tuple[int, str | None]] = [(0, None) for _ in range(cap)]
        for sop in sops:
            key = (sop.job_id, sop.op_index)
            job_ref = job_map.get(sop.job_id)
            tag = (
                instance.effective_setup_tag(job_ref, job_ref.ops[sop.op_index])
                if (job_ref is not None and sop.op_index < len(job_ref.ops))
                else None
            )
            r_end = res_ends.get(key, sop.end)
            if sop.unit_index is not None and 0 <= sop.unit_index < cap:
                chosen_u = sop.unit_index
            else:
                best_u = 0
                best_key: tuple[int, int, int] | None = None
                for u_idx in range(cap):
                    f_t, prev_tag = unit_free[u_idx]
                    req = instance.required_setup_time(inst, prev_tag, tag)
                    feasible_fit = 0 if f_t + req <= sop.start else 1
                    same_tag = 0 if (prev_tag is not None and prev_tag == tag) else 1
                    cand_k = (feasible_fit, same_tag, -f_t if feasible_fit == 0 else f_t)
                    if best_key is None or cand_k < best_key:
                        best_key = cand_k
                        best_u = u_idx
                chosen_u = best_u
            assigned[key] = chosen_u
            unit_free[chosen_u] = (r_end, tag)
    return assigned


def _place_bounded_segment(
    trackers: dict[str, _PoolTracker],
    instance: Instance,
    job: Job,
    a: int,
    b: int,
    lo_a: int,
    hi_a: int,
    prev_job_op: tuple[int, int, int | None, str | None] | None,
    lct_starts: list[int] | None,
    *,
    enforce_deadline: bool = True,
    max_visits: int = 800,
) -> list[tuple[int, int, int, int | None]] | None:
    """Place ``job.ops[a..b]`` with an explicit upper bound ``hi_a`` on ``s_a``."""
    ops = job.ops
    visits = 0

    def _rec(
        r: int,
        prev_info: tuple[int, int, int | None, str | None] | None,
    ) -> tuple[list[tuple[int, int, int, int | None]] | None, int | None]:
        nonlocal visits
        op_r = ops[r]
        tag_r = instance.effective_setup_tag(job, op_r)
        dl_hi = (
            lct_starts[r]
            if (enforce_deadline and lct_starts is not None)
            else _INF_INT
        )

        if r == a:
            lo_r = lo_a
            win_hi = hi_a
            if (
                a > 0
                and prev_info is not None
                and instance.blocking_handoff
                and instance.uses_robot_arm(ops[a - 1].instrument, op_r)
            ):
                eff_t_a = instance.effective_transfer_time(ops[a - 1].instrument, op_r)
                max_hold_a = trackers[ops[a - 1].instrument].max_valid_extension_end(
                    prev_info[1],
                    (min(win_hi, dl_hi) - eff_t_a)
                    if min(win_hi, dl_hi) < _INF_HALF
                    else prev_info[1] + 10**7,
                    prev_info[2],
                    prev_info[3],
                )
                win_hi = min(win_hi, max_hold_a + eff_t_a)
        else:
            assert prev_info is not None
            _, prev_e, prev_u, prev_tag = prev_info
            eff_t = instance.effective_transfer_time(ops[r - 1].instrument, op_r)
            lo_r = prev_e + max(op_r.min_wait, eff_t)
            win_hi = (prev_e + op_r.max_wait) if op_r.max_wait is not None else _INF_INT
            if instance.blocking_handoff and instance.uses_robot_arm(
                ops[r - 1].instrument, op_r
            ):
                max_hold = trackers[ops[r - 1].instrument].max_valid_extension_end(
                    prev_e,
                    (win_hi - eff_t) if win_hi < _INF_HALF else prev_e + 10**7,
                    prev_u,
                    prev_tag,
                )
                win_hi = min(win_hi, max_hold + eff_t)

        eff_hi = min(win_hi, dl_hi)
        if lo_r > eff_hi:
            if r == a or lo_r > dl_hi:
                return None, None
            eff_t_r = instance.effective_transfer_time(ops[r - 1].instrument, op_r)
            return None, lo_r - eff_t_r + 1

        cand_r = lo_r
        while True:
            visits += 1
            if visits > max_visits:
                return None, None

            s_r, u_r, _ = _find_op_slot_tracked(trackers, instance, job, r, cand_r)
            if s_r >= _INF_HALF or s_r > dl_hi:
                return None, None
            if s_r > win_hi:
                if r == a:
                    return None, None
                assert prev_info is not None
                if op_r.max_wait is not None and s_r > (prev_info[1] + op_r.max_wait):
                    return None, s_r - op_r.max_wait
                eff_t_r = instance.effective_transfer_time(ops[r - 1].instrument, op_r)
                return None, s_r - eff_t_r

            e_r = s_r + op_r.duration
            if r == b:
                return [(r, s_r, e_r, u_r)], None

            pushed: list[str] = []
            if r > 0 and instance.uses_robot_arm(ops[r - 1].instrument, op_r):
                eff_t_r = instance.effective_transfer_time(ops[r - 1].instrument, op_r)
                pickup_r = s_r - eff_t_r
                trackers["robot_arm"].push_interval(pickup_r, s_r)
                pushed.append("robot_arm")
                if (
                    instance.blocking_handoff
                    and prev_info is not None
                    and pickup_r > prev_info[1]
                ):
                    trackers[ops[r - 1].instrument].extend_residence(
                        prev_info[0], prev_info[1], pickup_r, prev_info[2], prev_info[3]
                    )
                    pushed.append(ops[r - 1].instrument)

            trackers[op_r.instrument].push_interval(s_r, e_r, u_r, tag_r)
            pushed.append(op_r.instrument)

            tail, needed_end_r = _rec(r + 1, (s_r, e_r, u_r, tag_r))

            for inst_name in reversed(pushed):
                trackers[inst_name].pop_last()

            if tail is not None:
                return [(r, s_r, e_r, u_r)] + tail, None
            if needed_end_r is None:
                return None, None

            cand_r = max(s_r + 1, needed_end_r - op_r.duration)
            if cand_r > dl_hi:
                return None, None
            if cand_r > win_hi:
                if r == a:
                    return None, None
                assert prev_info is not None
                if op_r.max_wait is not None and cand_r > (prev_info[1] + op_r.max_wait):
                    return None, cand_r - op_r.max_wait
                eff_t_r = instance.effective_transfer_time(ops[r - 1].instrument, op_r)
                return None, cand_r - eff_t_r

    sol, _ = _rec(a, prev_job_op)
    if sol is None:
        return None

    cur_prev = prev_job_op
    for r, s_r, e_r, u_r in sol:
        op_r = ops[r]
        tag_r = instance.effective_setup_tag(job, op_r)
        if r > 0 and instance.uses_robot_arm(ops[r - 1].instrument, op_r):
            eff_t_r = instance.effective_transfer_time(ops[r - 1].instrument, op_r)
            pickup_r = s_r - eff_t_r
            trackers["robot_arm"].push_interval(pickup_r, s_r)
            if instance.blocking_handoff and cur_prev is not None and pickup_r > cur_prev[1]:
                trackers[ops[r - 1].instrument].extend_residence(
                    cur_prev[0], cur_prev[1], pickup_r, cur_prev[2], cur_prev[3]
                )
        trackers[op_r.instrument].push_interval(s_r, e_r, u_r, tag_r)
        cur_prev = (s_r, e_r, u_r, tag_r)
    return sol


def _push_blackout(
    tracker: _PoolTracker,
    start: int,
    end: int,
    unit_index: int | None,
) -> None:
    """Reserve a hardware outage/delay blackout ``[start, end)`` on ``tracker``."""
    if end <= start or tracker.capacity <= 0:
        return
    if not tracker.has_setup:
        if unit_index is None:
            for _ in range(tracker.capacity):
                tracker.push_interval(start, end)
        else:
            tracker.push_interval(start, end)
    else:
        if unit_index is None:
            for u in range(tracker.capacity):
                slots = tracker.unit_slots[u]
                pos = bisect.bisect_left(slots, (start, end, None))
                slots.insert(pos, (start, end, None))
        else:
            slots = tracker.unit_slots[unit_index]
            pos = bisect.bisect_left(slots, (start, end, None))
            slots.insert(pos, (start, end, None))


def repair_live_instrument_delay(
    instance: Instance,
    active_schedule: Schedule,
    *,
    instrument: str,
    delta_s: float = 0.0,
    current_time: int | float = 0,
    time_scale_s: float = 1.0,
    unit_index: int | None = None,
    delayed_op: tuple[str, int] | None = None,
    offline: bool = False,
    offline_duration_s: float | None = None,
    hard_deadlines: bool = True,
) -> LiveRepairResult:
    """Repair an active lab schedule in ``< 15 ms`` after a live hardware delay or outage."""
    t0 = time.perf_counter()

    if instrument not in instance.capacities:
        raise ValueError(
            f"Unknown instrument {instrument!r}; expected one of {tuple(instance.capacities)}."
        )
    if (
        isinstance(delta_s, bool)
        or not isinstance(delta_s, (int, float))
        or not math.isfinite(delta_s)
        or delta_s < 0
    ):
        raise ValueError(f"'delta_s' must be a finite number >= 0, got {delta_s!r}.")
    if (
        isinstance(time_scale_s, bool)
        or not isinstance(time_scale_s, (int, float))
        or not math.isfinite(time_scale_s)
        or time_scale_s <= 0
    ):
        raise ValueError(f"'time_scale_s' must be a finite number > 0, got {time_scale_s!r}.")
    if (
        isinstance(current_time, bool)
        or not isinstance(current_time, (int, float))
        or not math.isfinite(current_time)
        or current_time < 0
    ):
        raise ValueError(f"'current_time' must be a finite number >= 0, got {current_time!r}.")

    cap_inst = instance.capacities[instrument]
    if unit_index is not None:
        if (
            isinstance(unit_index, bool)
            or not isinstance(unit_index, int)
            or not (0 <= unit_index < max(1, cap_inst))
        ):
            raise ValueError(
                f"'unit_index' {unit_index!r} out of range for '{instrument}' (capacity={cap_inst})."
            )

    t_now = int(math.floor(float(current_time) / float(time_scale_s) + 1e-9))
    delta_ticks = (
        int(math.ceil(float(delta_s) / float(time_scale_s) - 1e-12)) if delta_s > 0 else 0
    )

    offline_end: int | None = None
    if offline:
        if offline_duration_s is not None:
            if (
                isinstance(offline_duration_s, bool)
                or not isinstance(offline_duration_s, (int, float))
                or not math.isfinite(offline_duration_s)
                or offline_duration_s < 0
            ):
                raise ValueError(
                    f"'offline_duration_s' must be a finite number >= 0, got {offline_duration_s!r}."
                )
            off_ticks = int(math.ceil(float(offline_duration_s) / float(time_scale_s) - 1e-12))
            offline_end = t_now + max(delta_ticks, off_ticks)
            delta_ticks = max(delta_ticks, off_ticks)
        else:
            offline_end = _INF_HALF

    nom_by_key = active_schedule.by_key()
    unit_map = _assign_nominal_units(instance, active_schedule)

    elongated_key: tuple[str, int] | None = None
    blackout_span: tuple[int, int] | None = None
    blackout_unit: int | None = unit_index

    if offline:
        assert offline_end is not None
        blackout_span = (t_now, offline_end)
        blackout_unit = unit_index
    elif delta_ticks > 0:
        if delayed_op is not None:
            if delayed_op not in nom_by_key:
                raise ValueError(f"'delayed_op' {delayed_op!r} not found in active_schedule.")
            if nom_by_key[delayed_op].instrument != instrument:
                raise ValueError(
                    f"'delayed_op' {delayed_op!r} runs on "
                    f"{nom_by_key[delayed_op].instrument!r}, not on {instrument!r}."
                )
            elongated_key = delayed_op
        else:
            running_cands = [
                sop
                for sop in active_schedule.ops
                if sop.instrument == instrument
                and sop.start <= t_now < sop.end
                and (
                    unit_index is None
                    or unit_map.get((sop.job_id, sop.op_index), 0) == unit_index
                )
            ]
            if running_cands:
                running_cands.sort(key=lambda o: (o.end, o.start, o.job_id, o.op_index))
                picked = running_cands[0]
                elongated_key = (picked.job_id, picked.op_index)
            else:
                blackout_span = (t_now, t_now + delta_ticks)
                blackout_unit = (
                    unit_index if unit_index is not None else (0 if cap_inst > 0 else None)
                )

    if elongated_key is not None and delta_ticks > 0:
        ej_id, eo_idx = elongated_key
        new_jobs: list[Job] = []
        for job in instance.jobs:
            if job.job_id != ej_id:
                new_jobs.append(job)
                continue
            upd_ops = list(job.ops)
            old_op = upd_ops[eo_idx]
            upd_ops[eo_idx] = Operation(
                name=old_op.name,
                instrument=old_op.instrument,
                duration=old_op.duration + delta_ticks,
                min_wait=old_op.min_wait,
                max_wait=old_op.max_wait,
                transfer_time=old_op.transfer_time,
                setup_tag=old_op.setup_tag,
            )
            new_jobs.append(
                Job(
                    job_id=job.job_id,
                    ops=tuple(upd_ops),
                    release=job.release,
                    deadline=job.deadline,
                    assay_tag=job.assay_tag,
                )
            )
        rep_inst = Instance(
            name=instance.name,
            capacities=dict(instance.capacities),
            jobs=tuple(new_jobs),
            seed=instance.seed,
            preset=instance.preset,
            transit_matrix=instance.transit_matrix,
            setup_times=instance.setup_times,
            blocking_handoff=instance.blocking_handoff,
        )
    else:
        rep_inst = instance

    if delta_ticks == 0 and not offline:
        chk0 = check_schedule(rep_inst, active_schedule)
        if chk0.feasible:
            return LiveRepairResult(
                status="REPAIRED",
                safe_hold=False,
                reason=None,
                schedule=active_schedule,
                repaired_instance=rep_inst,
                delayed_instrument=instrument,
                delta_s=float(delta_s),
                delta_ticks=0,
                current_time=t_now,
                doomed_job_ids=(),
                held_job_ids=(),
                rerouted_ops=0,
                max_wait_violations=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    rep_job_map = {j.job_id: j for j in rep_inst.jobs}
    rep_lcts = {
        j.job_id: (_compute_job_lct_starts(rep_inst, j) if hard_deadlines else None)
        for j in rep_inst.jobs
    }

    frozen_by_job: dict[str, list[ScheduledOp]] = {}
    first_pending: dict[str, int] = {}
    immediate_doomed: list[str] = []
    immediate_reason: str | None = None

    for job in rep_inst.jobs:
        jid = job.job_id
        m = len(job.ops)
        f_list: list[ScheduledOp] = []
        p_idx = m
        for idx in range(m):
            key = (jid, idx)
            sop = nom_by_key.get(key)
            if sop is None:
                p_idx = idx
                break
            u_assigned = unit_map.get(key, 0)
            hits_hard_offline = (
                offline
                and sop.instrument == instrument
                and sop.end > t_now
                and (blackout_unit is None or u_assigned == blackout_unit)
            )
            is_locked = (sop.start < t_now and not hits_hard_offline) or (key == elongated_key)
            if not is_locked:
                p_idx = idx
                break
            e_actual = sop.end + (delta_ticks if key == elongated_key else 0)
            emit_u = (
                u_assigned
                if rep_inst.capacities.get(sop.instrument, 0) > 1
                else None
            )
            f_list.append(
                ScheduledOp(
                    job_id=jid,
                    op_index=idx,
                    name=sop.name,
                    instrument=sop.instrument,
                    start=sop.start,
                    end=e_actual,
                    unit_index=emit_u,
                )
            )
        frozen_by_job[jid] = f_list
        first_pending[jid] = p_idx

        for f_i in range(1, len(f_list)):
            op_spec = job.ops[f_i]
            w_f = f_list[f_i].start - f_list[f_i - 1].end
            eff_min = max(
                op_spec.min_wait,
                rep_inst.effective_transfer_time(job.ops[f_i - 1].instrument, op_spec),
            )
            if w_f < eff_min or (op_spec.max_wait is not None and w_f > op_spec.max_wait):
                immediate_doomed.append(jid)
                immediate_reason = immediate_reason or "IN_FLIGHT_WINDOW_OVERRUN"
                break
        if (
            jid not in immediate_doomed
            and hard_deadlines
            and job.deadline is not None
            and f_list
            and f_list[-1].end > job.deadline
        ):
            immediate_doomed.append(jid)
            immediate_reason = immediate_reason or "DEADLINE_WINDOW_CONFLICT"

        if jid not in immediate_doomed and p_idx < m:
            for rem_i in range(p_idx, m):
                req_inst = job.ops[rem_i].instrument
                rem_cap = rep_inst.capacities.get(req_inst, 0)
                if rem_cap <= 0 or (
                    offline
                    and offline_end == _INF_HALF
                    and req_inst == instrument
                    and (blackout_unit is None or rem_cap <= 1)
                ):
                    immediate_doomed.append(jid)
                    immediate_reason = immediate_reason or "INSTRUMENT_OFFLINE_CAPACITY_ZERO"
                    break

    doomed_set = set(immediate_doomed)
    tight_inflight: list[str] = []
    loose_inflight: list[str] = []
    unstarted: list[str] = []

    for job in rep_inst.jobs:
        jid = job.job_id
        if not job.ops or jid in doomed_set:
            continue
        a0 = first_pending[jid]
        if a0 >= len(job.ops):
            continue
        if a0 > 0:
            if job.ops[a0].max_wait is not None:
                tight_inflight.append(jid)
            else:
                loose_inflight.append(jid)
        else:
            unstarted.append(jid)

    def _init_trackers_with_frozen_and_blackout() -> dict[str, _PoolTracker]:
        trks = {inst_k: _PoolTracker(rep_inst, inst_k) for inst_k in rep_inst.capacities}
        if blackout_span is not None:
            _push_blackout(trks[instrument], blackout_span[0], blackout_span[1], blackout_unit)
        for job in rep_inst.jobs:
            jid = job.job_id
            f_ops = frozen_by_job[jid]
            for f_idx, fsop in enumerate(f_ops):
                u_f = unit_map.get((jid, fsop.op_index), 0)
                tag_f = rep_inst.effective_setup_tag(job, job.ops[fsop.op_index])
                r_end_f = fsop.end
                if (
                    f_idx + 1 < len(f_ops)
                    and rep_inst.blocking_handoff
                    and rep_inst.uses_robot_arm(
                        job.ops[fsop.op_index].instrument, job.ops[fsop.op_index + 1]
                    )
                ):
                    eff_tf = rep_inst.effective_transfer_time(
                        job.ops[fsop.op_index].instrument, job.ops[fsop.op_index + 1]
                    )
                    r_end_f = max(r_end_f, f_ops[f_idx + 1].start - eff_tf)
                trks[fsop.instrument].push_interval(fsop.start, r_end_f, u_f, tag_f)
                if fsop.op_index > 0 and rep_inst.uses_robot_arm(
                    job.ops[fsop.op_index - 1].instrument, job.ops[fsop.op_index]
                ):
                    eff_tp = rep_inst.effective_transfer_time(
                        job.ops[fsop.op_index - 1].instrument, job.ops[fsop.op_index]
                    )
                    trks["robot_arm"].push_interval(fsop.start - eff_tp, fsop.start)
        return trks

    def _schedule_job_suffix(
        trks: dict[str, _PoolTracker],
        jid: str,
    ) -> list[ScheduledOp] | None:
        job = rep_job_map[jid]
        m = len(job.ops)
        a = first_pending[jid]
        f_ops = frozen_by_job[jid]
        lcts = rep_lcts[jid]

        if f_ops:
            last_f = f_ops[-1]
            prev_info: tuple[int, int, int | None, str | None] | None = (
                last_f.start,
                last_f.end,
                unit_map.get((jid, last_f.op_index), 0),
                rep_inst.effective_setup_tag(job, job.ops[last_f.op_index]),
            )
            eff_t0 = rep_inst.effective_transfer_time(job.ops[a - 1].instrument, job.ops[a])
            lo_a = max(t_now, last_f.end + max(job.ops[a].min_wait, eff_t0))
            mw_a = job.ops[a].max_wait
            hi_a = (last_f.end + mw_a) if mw_a is not None else _INF_INT
        else:
            prev_info = None
            lo_a = max(t_now, job.release)
            hi_a = _INF_INT

        placed_sops: list[ScheduledOp] = []
        while a < m:
            b = _coupled_segment_end(rep_inst, job, a)
            seg_sol = _place_bounded_segment(
                trks,
                rep_inst,
                job,
                a,
                b,
                lo_a,
                hi_a,
                prev_info,
                lcts,
                enforce_deadline=hard_deadlines,
                max_visits=600,
            )
            if seg_sol is None:
                return None

            for r, s_r, e_r, u_r in seg_sol:
                op_r = job.ops[r]
                emit_u = (
                    u_r
                    if (u_r is not None and rep_inst.capacities.get(op_r.instrument, 0) > 1)
                    else None
                )
                placed_sops.append(
                    ScheduledOp(
                        job_id=jid,
                        op_index=r,
                        name=op_r.name,
                        instrument=op_r.instrument,
                        start=s_r,
                        end=e_r,
                        unit_index=emit_u,
                    )
                )
            last_r, last_s, last_e, last_u = seg_sol[-1]
            prev_info = (
                last_s,
                last_e,
                last_u,
                rep_inst.effective_setup_tag(job, job.ops[last_r]),
            )
            a = b + 1
            if a < m:
                eff_tn = rep_inst.effective_transfer_time(job.ops[b].instrument, job.ops[a])
                lo_a = max(t_now, last_e + max(job.ops[a].min_wait, eff_tn))
                hi_a = _INF_INT

        return placed_sops

    def _tight_exp_key(jid: str) -> tuple[int, int, str]:
        job = rep_job_map[jid]
        a0 = first_pending[jid]
        prev_e = frozen_by_job[jid][-1].end
        mw = job.ops[a0].max_wait
        assert mw is not None
        dl = job.deadline if job.deadline is not None else _INF_INT
        return (prev_e + mw, dl, jid)

    def _tight_chain_key(jid: str) -> tuple[int, int, str]:
        job = rep_job_map[jid]
        a0 = first_pending[jid]
        prev_e = frozen_by_job[jid][-1].end
        b0 = _coupled_segment_end(rep_inst, job, a0)
        rem_max = prev_e
        for r in range(a0, b0 + 1):
            rem_max += (job.ops[r].max_wait or 0) + job.ops[r].duration
        return (rem_max, prev_e + (job.ops[a0].max_wait or 0), jid)

    tight_orders: list[list[str]] = [sorted(tight_inflight, key=_tight_exp_key)]
    alt_tight = sorted(tight_inflight, key=_tight_chain_key)
    if alt_tight != tight_orders[0]:
        tight_orders.append(alt_tight)
    if len(tight_inflight) >= 2:
        rev_pair = list(tight_orders[0])
        rev_pair[0], rev_pair[1] = rev_pair[1], rev_pair[0]
        tight_orders.append(rev_pair)

    best_trks: dict[str, _PoolTracker] | None = None
    best_tight_placed: dict[str, list[ScheduledOp]] = {}
    best_tight_failed: list[str] = list(tight_inflight)

    for cand_order in tight_orders:
        if (time.perf_counter() - t0) * 1000.0 > 9.0 and best_trks is not None:
            break
        trks_try = _init_trackers_with_frozen_and_blackout()
        placed_try: dict[str, list[ScheduledOp]] = {}
        failed_try: list[str] = []
        for jid in cand_order:
            res_j = _schedule_job_suffix(trks_try, jid)
            if res_j is None:
                failed_try.append(jid)
            else:
                placed_try[jid] = res_j
        if best_trks is None or len(failed_try) < len(best_tight_failed):
            best_trks = trks_try
            best_tight_placed = placed_try
            best_tight_failed = failed_try
            if not failed_try:
                break

    assert best_trks is not None
    if best_tight_failed:
        doomed_set.update(best_tight_failed)
        immediate_reason = immediate_reason or "DOWNSTREAM_MAX_WAIT_INFEASIBLE"

    loose_inflight.sort(
        key=lambda jid: (
            rep_job_map[jid].deadline if rep_job_map[jid].deadline is not None else _INF_INT,
            rep_job_map[jid].release,
            jid,
        )
    )
    placed_all: dict[str, list[ScheduledOp]] = dict(best_tight_placed)
    for jid in loose_inflight:
        res_l = _schedule_job_suffix(best_trks, jid)
        if res_l is None:
            doomed_set.add(jid)
            immediate_reason = immediate_reason or "DOWNSTREAM_MAX_WAIT_INFEASIBLE"
        else:
            placed_all[jid] = res_l

    unstarted.sort(
        key=lambda jid: (
            rep_job_map[jid].deadline if rep_job_map[jid].deadline is not None else _INF_INT,
            rep_job_map[jid].release,
            jid,
        )
    )
    for jid in unstarted:
        res_u = _schedule_job_suffix(best_trks, jid)
        if res_u is None:
            doomed_set.add(jid)
            immediate_reason = immediate_reason or "DOWNSTREAM_MAX_WAIT_INFEASIBLE"
        else:
            placed_all[jid] = res_u

    out_ops: list[ScheduledOp] = []
    held_jobs: list[str] = []
    rerouted_ops = 0

    for job in rep_inst.jobs:
        jid = job.job_id
        for fsop in frozen_by_job[jid]:
            out_ops.append(fsop)
            nom_sop = nom_by_key.get((jid, fsop.op_index))
            if nom_sop is not None and (fsop.start != nom_sop.start or fsop.end != nom_sop.end):
                rerouted_ops += 1
        if jid in doomed_set:
            continue
        for psop in placed_all.get(jid, []):
            out_ops.append(psop)
            nom_sop = nom_by_key.get((jid, psop.op_index))
            if nom_sop is not None:
                nom_u = unit_map.get((jid, psop.op_index), 0)
                new_u = psop.unit_index if psop.unit_index is not None else 0
                if psop.start != nom_sop.start or psop.end != nom_sop.end or (
                    rep_inst.capacities.get(psop.instrument, 0) > 1 and new_u != nom_u
                ):
                    rerouted_ops += 1
                if psop.op_index == 0 and psop.start > nom_sop.start:
                    held_jobs.append(jid)

    if doomed_set:
        by_out = {(o.job_id, o.op_index): o for o in out_ops}
        mw_viols = 0
        for job in rep_inst.jobs:
            for idx in range(1, len(job.ops)):
                prev_o = by_out.get((job.job_id, idx - 1))
                curr_o = by_out.get((job.job_id, idx))
                mw_chk = job.ops[idx].max_wait
                if prev_o is not None and curr_o is not None and mw_chk is not None:
                    if curr_o.start - prev_o.end > mw_chk:
                        mw_viols += 1
        doomed_sorted = tuple(sorted(doomed_set))
        elapsed = time.perf_counter() - t0
        hold_sched = Schedule(
            instance_name=rep_inst.name,
            solver="live_repair",
            ops=tuple(out_ops),
            status="SAFE_HOLD",
            solve_time_s=elapsed,
            best_bound=None,
        )
        return LiveRepairResult(
            status="SAFE_HOLD",
            safe_hold=True,
            reason=immediate_reason or "DOWNSTREAM_MAX_WAIT_INFEASIBLE",
            schedule=hold_sched,
            repaired_instance=rep_inst,
            delayed_instrument=instrument,
            delta_s=float(delta_s),
            delta_ticks=delta_ticks,
            current_time=t_now,
            doomed_job_ids=doomed_sorted,
            held_job_ids=tuple(sorted(set(held_jobs))),
            rerouted_ops=rerouted_ops,
            max_wait_violations=mw_viols,
            latency_ms=elapsed * 1000.0,
        )

    elapsed = time.perf_counter() - t0
    rep_sched = Schedule(
        instance_name=rep_inst.name,
        solver="live_repair",
        ops=tuple(out_ops),
        status="OK",
        solve_time_s=elapsed,
        best_bound=None,
    )
    chk = check_schedule(rep_inst, rep_sched)
    mw_viols = chk.counts_by_kind().get("max_wait", 0)
    non_dl_ok = all(v.kind == "deadline" for v in chk.violations)
    valid_ok = chk.feasible if hard_deadlines else non_dl_ok

    if not valid_ok or mw_viols > 0:
        viol_jobs = sorted({v.job_id for v in chk.violations if v.job_id is not None})
        hold_sched = Schedule(
            instance_name=rep_inst.name,
            solver="live_repair",
            ops=tuple(o for o in out_ops if o.job_id not in set(viol_jobs) or o.start < t_now),
            status="SAFE_HOLD",
            solve_time_s=time.perf_counter() - t0,
            best_bound=None,
        )
        return LiveRepairResult(
            status="SAFE_HOLD",
            safe_hold=True,
            reason="VERIFIER_FAIL_CLOSED_SAFE_HOLD",
            schedule=hold_sched,
            repaired_instance=rep_inst,
            delayed_instrument=instrument,
            delta_s=float(delta_s),
            delta_ticks=delta_ticks,
            current_time=t_now,
            doomed_job_ids=tuple(viol_jobs),
            held_job_ids=tuple(sorted(set(held_jobs))),
            rerouted_ops=rerouted_ops,
            max_wait_violations=0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return LiveRepairResult(
        status="REPAIRED",
        safe_hold=False,
        reason=None,
        schedule=rep_sched,
        repaired_instance=rep_inst,
        delayed_instrument=instrument,
        delta_s=float(delta_s),
        delta_ticks=delta_ticks,
        current_time=t_now,
        doomed_job_ids=(),
        held_job_ids=tuple(sorted(set(held_jobs))),
        rerouted_ops=rerouted_ops,
        max_wait_violations=0,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )
