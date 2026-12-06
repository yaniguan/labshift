"""Regression tests for the rollout greedy_repair fallback and live-repair input validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from labshift import (
    Instance,
    Job,
    Operation,
    batched_priority_rollout,
    check_schedule,
    repair_live_instrument_delay,
    solve_batched_rollout,
    solve_greedy_repair,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _small_instance() -> Instance:
    return Instance(
        name="repair_validation",
        capacities={"liquid_handler": 1, "incubator": 1},
        jobs=(
            Job(
                "j1",
                ops=(
                    Operation("prep", "liquid_handler", 4),
                    Operation("incubate", "incubator", 5),
                ),
            ),
        ),
    )


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_numpy_rollout_falls_back_to_feasible_greedy_repair(batch_size: int) -> None:
    pytest.importorskip("numpy")
    inst = Instance.load_json(REPO_ROOT / "benchmarks" / "medium_02.json")
    assert check_schedule(inst, solve_greedy_repair(inst)).feasible is True

    res = batched_priority_rollout(inst, batch_size=batch_size, seed=0, backend="numpy")
    assert check_schedule(inst, res.schedule).feasible is True
    assert check_schedule(inst, solve_batched_rollout(inst, batch_size=batch_size)).feasible


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -1.0])
def test_offline_duration_must_be_finite(bad: float) -> None:
    inst = _small_instance()
    sched = solve_batched_rollout(inst, batch_size=8, seed=0)
    with pytest.raises(ValueError, match="offline_duration_s"):
        repair_live_instrument_delay(
            inst, sched, instrument="incubator", offline=True, offline_duration_s=bad
        )


def test_delayed_op_must_run_on_given_instrument() -> None:
    inst = _small_instance()
    sched = solve_batched_rollout(inst, batch_size=8, seed=0)
    with pytest.raises(ValueError, match="delayed_op"):
        repair_live_instrument_delay(
            inst, sched, instrument="incubator", delta_s=2.0, delayed_op=("j1", 0)
        )

    res = repair_live_instrument_delay(
        inst, sched, instrument="liquid_handler", delta_s=2.0, delayed_op=("j1", 0)
    )
    assert res.delayed_instrument == "liquid_handler"
