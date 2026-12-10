"""A schedule from an untrusted producer must not be able to set its own bound or status."""
from __future__ import annotations

from dataclasses import replace

from labshift.bounds import makespan_lower_bound
from labshift.generator import generate_instance
from labshift.greedy import solve_greedy
from labshift.metrics import compute_metrics


def _feasible_schedule():
    inst = generate_instance("small", seed=3, ensure_feasible=True)
    return inst, solve_greedy(inst)


def test_injected_bound_is_ignored_when_untrusted():
    inst, sched = _feasible_schedule()
    honest = compute_metrics(inst, sched, trust_solver_fields=False)
    makespan = max(op.end for op in sched.ops)
    injected = replace(sched, best_bound=float(makespan), status="OPTIMAL")
    m = compute_metrics(inst, injected, trust_solver_fields=False)
    assert m.gap_pct == honest.gap_pct
    assert m.best_bound == float(makespan_lower_bound(inst))


def test_impossible_bound_discarded_even_when_trusted():
    inst, sched = _feasible_schedule()
    makespan = max(op.end for op in sched.ops)
    m = compute_metrics(inst, replace(sched, best_bound=float(makespan) * 10))
    assert m.feasible
    assert m.gap_pct is not None and m.gap_pct >= 0.0


def test_injected_unsolved_status_ignored_when_untrusted():
    inst, sched = _feasible_schedule()
    m = compute_metrics(inst, replace(sched, status="INFEASIBLE"), trust_solver_fields=False)
    assert m.makespan == max(op.end for op in sched.ops)
