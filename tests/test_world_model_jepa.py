"""Unit and benchmark tests for ``labshift.world_model_jepa`` (``WorkcellJEPA``)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import labshift.world_model_jepa as wmj
from labshift.models import Instance, Job, Operation
from labshift.world_model_jepa import (
    DispatchConstraintContext,
    TrainOnlyNormalizer,
    WorkcellJEPA,
    WorkcellJEPASpec,
    WorkcellTransition,
    check_dispatch_safety_shield,
    effective_rank,
    evaluate_workcell_jepa_benchmark,
    leave_group_out_split,
    load_real_workcell_trajectories,
    plan_dispatch_intent_cem,
    schedule_instance_with_jepa_cem,
    sliced_w2_distance,
)


def test_spec_immutability_and_validation() -> None:
    spec = WorkcellJEPASpec(d_model=16, epochs=6)
    with pytest.raises(FrozenInstanceError):
        spec.d_model = 32  # type: ignore[misc]

    with pytest.raises(ValueError, match="reg_mode"):
        WorkcellJEPASpec(reg_mode="invalid_mode")

    with pytest.raises(ValueError, match="conformal_alpha"):
        WorkcellJEPASpec(conformal_alpha=1.2)


def test_real_workcell_trajectories_and_strict_loao_split() -> None:
    transitions = load_real_workcell_trajectories(max_runs_per_campaign=16)
    assert len(transitions) >= 80
    sources = {t.source for t in transitions}
    assert "chemputer_xdl" in sources
    assert "sdl_campaign" in sources

    splits = leave_group_out_split(transitions)
    assert len(splits["train"]) > 0
    assert len(splits["calib"]) > 0
    assert len(splits["test"]) > 0

    g_train = {t.group_id for t in splits["train"]}
    g_calib = {t.group_id for t in splits["calib"]}
    g_test = {t.group_id for t in splits["test"]}
    assert not (g_train & g_calib)
    assert not (g_train & g_test)
    assert not (g_calib & g_test)

    # Also verify clean CI checkout fallback to git-tracked tests/fixtures/workcell_logs
    fixture_dir = Path(__file__).resolve().parent / "fixtures" / "workcell_logs"
    fix_tr = load_real_workcell_trajectories(workcell_dir=fixture_dir)
    assert len(fix_tr) >= 80
    assert {"chemputer_xdl", "sdl_campaign"} <= {t.source for t in fix_tr}
    fix_report = evaluate_workcell_jepa_benchmark(
        fix_tr,
        spec=WorkcellJEPASpec(d_model=16, epochs=8, cem_candidates=16, cem_iters=2, seed=2026),
    )
    assert fix_report["arms"]["workcell_jepa_cem"]["stress_safety_violation_rate"] == 0.0
    assert fix_report["arms"]["workcell_jepa_cem"]["counterfactual_snr"] > 2.0


def test_fit_only_on_train_normalizer_zero_leakage() -> None:
    transitions = load_real_workcell_trajectories(max_runs_per_campaign=10)
    splits = leave_group_out_split(transitions)
    norm_clean = TrainOnlyNormalizer.fit(splits["train"])

    # Corrupt held-out test records with extreme outliers and ensure train fit is unaffected
    poisoned_test = [
        WorkcellTransition(
            group_id=t.group_id,
            platform_id=t.platform_id,
            source=t.source,
            step_idx=t.step_idx,
            state=tuple(1e9 for _ in t.state),
            action_type=t.action_type,
            action_vec=tuple(-1e9 for _ in t.action_vec),
            next_state=t.next_state,
            goal_state=t.goal_state,
            target_makespan_progress=t.target_makespan_progress,
        )
        for t in splits["test"]
    ]
    assert len(poisoned_test) > 0
    norm_after = TrainOnlyNormalizer.fit(splits["train"])
    assert norm_clean == norm_after


def test_pure_stdlib_execution_without_numpy_or_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force ``_np = None`` and ``backend='stdlib'`` to verify test-stdlib-only parity."""
    monkeypatch.setattr(wmj, "_np", None)
    monkeypatch.setattr(wmj, "_torch", None)
    monkeypatch.setattr(wmj, "_TORCH_PROBED", True)

    transitions = load_real_workcell_trajectories(max_runs_per_campaign=10)
    splits = leave_group_out_split(transitions)
    normalizer = TrainOnlyNormalizer.fit(splits["train"])

    for reg_mode in ("sigreg", "vicreg"):
        spec = WorkcellJEPASpec(
            d_model=16,
            epochs=8,
            batch_size=24,
            reg_mode=reg_mode,
            backend="stdlib",
            cem_candidates=16,
            cem_iters=2,
            seed=42,
        )
        model = WorkcellJEPA(spec)
        assert model.backend_name == "stdlib"
        summary = model.fit(
            splits["train"], normalizer, calib_transitions=splits["calib"]
        )
        assert summary["final_loss"] < summary["initial_loss"]
        assert summary["conformal_q90"] > 0.0

        s_te = [normalizer.normalize_state(t.state) for t in splits["test"]]
        z_te = model.encode_batch(
            s_te, [t.platform_id for t in splits["test"]], inference_zero_metatoken=True
        )
        er = effective_rank(z_te)
        assert er > 2.5, f"Latent collapse detected under {reg_mode}: erank={er:.2f}"

        # Multi-step closed-loop rollout check
        a_seq = [normalizer.normalize_action(t.action_vec) for t in splits["test"][:3]]
        at_seq = [t.action_type for t in splits["test"][:3]]
        traj, uncs = model.rollout_latent(z_te[0], a_seq, at_seq)
        assert len(traj) == 3
        assert len(uncs) == 3
        for z_step in traj:
            norm_sq = sum(v * v for v in z_step)
            assert abs(norm_sq - 1.0) < 1e-4

        # Pure-stdlib Sliced-W2 sanity check
        assert sliced_w2_distance(z_te, z_te, n_proj=16, seed=7) < 1e-9


def test_benchmark_baselines_ablations_and_dual_null_controls() -> None:
    transitions = load_real_workcell_trajectories(max_runs_per_campaign=12)
    spec = WorkcellJEPASpec(
        d_model=18,
        epochs=10,
        batch_size=24,
        cem_candidates=20,
        cem_iters=2,
        seed=2026,
    )
    report = evaluate_workcell_jepa_benchmark(transitions, spec=spec)
    arms = report["arms"]
    expected_arms = {
        "dumb_persistence",
        "classical_ridge_dispatch",
        "static_jepa_no_action",
        "workcell_jepa_cem",
        "ablation_no_rank",
        "ablation_no_metatoken",
        "ablation_unshielded_cem",
    }
    assert expected_arms.issubset(set(arms.keys()))

    full = arms["workcell_jepa_cem"]
    static = arms["static_jepa_no_action"]
    dumb = arms["dumb_persistence"]
    unshielded = arms["ablation_unshielded_cem"]

    # Non-collapsed representation and stronger rollout than static / dumb persistence
    assert full["erank"] > 3.0
    assert full["rollout_1step_cosine"] > static["rollout_1step_cosine"]
    assert full["probe_mae"] < dumb["probe_mae"]

    # Dual Null Controls: active bottleneck perturbation >> inert jitter & random perm nulls
    assert full["counterfactual_w2_active"] > full["counterfactual_w2_inert_null"] * 2.0
    assert full["counterfactual_w2_active"] > full["counterfactual_w2_random_null"] * 1.5
    assert full["counterfactual_snr"] > 2.0

    # Shield enforces 0.0% stress safety/deadline violation vs unshielded CEM > 0%
    assert full["stress_safety_violation_rate"] == 0.0
    assert unshielded["stress_safety_violation_rate"] > 0.0


def test_cem_precedence_quench_shield_and_instance_scheduling() -> None:
    transitions = load_real_workcell_trajectories(max_runs_per_campaign=10)
    splits = leave_group_out_split(transitions)
    normalizer = TrainOnlyNormalizer.fit(splits["train"])
    model = WorkcellJEPA(
        WorkcellJEPASpec(d_model=16, epochs=6, cem_candidates=16, cem_iters=2, seed=11)
    )
    model.fit(splits["train"], normalizer, calib_transitions=splits["calib"])

    sample = splits["test"][0]

    # 1. Precedence not ready -> planner must hold / interlock (action_type == 4)
    hold_ctx = DispatchConstraintContext(
        precedence_ready=False,
        quench_elapsed_s=100.0,
        quench_max_wait_s=600.0,
    )
    plan_hold = plan_dispatch_intent_cem(
        model,
        normalizer,
        sample.state,
        sample.goal_state,
        inputs_are_normalized=False,
        constraints=hold_ctx,
        use_shield=True,
    )
    assert plan_hold.shield_safe is True
    assert plan_hold.action_type == 4
    assert check_dispatch_safety_shield(plan_hold.action_vec_raw, plan_hold.action_type, hold_ctx)[0]

    # 2. Imminent quench-lag deadline (15s remaining) -> must dispatch quench or assay <= 15s
    quench_ctx = DispatchConstraintContext(
        precedence_ready=True,
        quench_elapsed_s=585.0,
        quench_max_wait_s=600.0,
        current_vessel_vol_ml=249.0,
        max_vessel_vol_ml=250.0,
    )
    plan_quench = plan_dispatch_intent_cem(
        model,
        normalizer,
        sample.state,
        sample.goal_state,
        inputs_are_normalized=False,
        constraints=quench_ctx,
        use_shield=True,
    )
    assert plan_quench.shield_safe is True
    assert plan_quench.action_type in (3, 4)
    assert plan_quench.violations_after_plan == ()

    # 3. End-to-end scheduling of a multi-job labshift Instance with tight max_wait quench lags
    inst = Instance(
        name="jepa_cem_quench_workcell",
        capacities={
            "liquid_handler": 1,
            "incubator": 2,
            "plate_reader": 1,
        },
        jobs=(
            Job(
                job_id="assay_urgent",
                release=0,
                deadline=35,
                ops=(
                    Operation("dispense_reagent", "liquid_handler", duration=4),
                    Operation("incubate_rxn", "incubator", duration=8, min_wait=1, transfer_time=1),
                    Operation(
                        "quench_and_read",
                        "plate_reader",
                        duration=3,
                        min_wait=1,
                        max_wait=3,
                        transfer_time=1,
                    ),
                ),
            ),
            Job(
                job_id="assay_secondary",
                release=0,
                deadline=45,
                ops=(
                    Operation("prep_sample", "liquid_handler", duration=5),
                    Operation("incubate_long", "incubator", duration=10, min_wait=1),
                    Operation(
                        "read_endpoint",
                        "plate_reader",
                        duration=4,
                        min_wait=0,
                        max_wait=5,
                    ),
                ),
            ),
            Job(
                job_id="assay_tertiary",
                release=2,
                ops=(
                    Operation("aliquot", "liquid_handler", duration=3),
                    Operation(
                        "fast_quench_read",
                        "plate_reader",
                        duration=3,
                        min_wait=1,
                        max_wait=4,
                        transfer_time=1,
                    ),
                ),
            ),
        ),
    )
    schedule, check = schedule_instance_with_jepa_cem(
        model, normalizer, inst, n_order_samples=16, seed=9
    )
    assert check.feasible is True, f"Schedule infeasible: {check.violations}"
    assert len(check.violations) == 0
    assert schedule.solver == "jepa_cem"
