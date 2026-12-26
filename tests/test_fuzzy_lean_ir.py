"""Tests for Lean 4 FuzzyDBM workcell schedule IR and WLP / Chemputer XDL -> .lean transpiler (#55)."""

from __future__ import annotations

import os
import random
import re
import subprocess
from pathlib import Path

from labshift.fuzzy_lean_ir import (
    FuzzyLexicon,
    FuzzyPrecedenceEdge,
    FuzzySchedOp,
    FuzzyVal,
    FuzzyWorkcellCaps,
    UnscheduledFuzzyStep,
    build_wlp106_silver_stain_protocol,
    check_fuzzy_schedule_at_alpha,
    compare_fuzzy_vs_crisp_contention,
    find_lake_executable,
    preserved_fuzzy_slack_s,
    render_lean_protocol_module,
    transpile_wlp_to_lean,
    transpile_xdl_to_lean,
    verify_fuzzy_workcell_schedule,
    verify_lean_module_with_lake,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def test_fuzzy_val_alpha_cuts_antitone_and_contextual_meet() -> None:
    stain_dur = FuzzyVal(300, 1800, 1800, 57600, "30min[5m..overnight]")
    assert stain_dur.wf() is True
    assert stain_dur.alpha_cut(0) == stain_dur.support_interval
    assert stain_dur.alpha_cut(1000) == stain_dur.core_interval
    assert stain_dur.core_interval.mem(stain_dur.defuzz_core)
    assert stain_dur.support_interval.mem(stain_dur.defuzz_core)
    assert stain_dur.slack_s == 57_300

    # Verify antitone nesting [q]_{a2} subseteq [q]_{a1} across alpha grid
    alphas = [0, 50, 137, 250, 500, 750, 999, 1000]
    for idx in range(len(alphas) - 1):
        iv_lo = stain_dur.alpha_cut(alphas[idx])
        iv_hi = stain_dur.alpha_cut(alphas[idx + 1])
        assert iv_hi.subset_of(iv_lo), f"Failed antitone nesting at {alphas[idx]} <= {alphas[idx + 1]}"

    # Contextual meet: WLP-103 "Dry the pellets briefly (10-15 min)" vs contradictory "(24 h)"
    hint_10_15m = FuzzyVal(600, 600, 900, 900, "(10-15min)")
    refined = FuzzyVal.meet(FuzzyLexicon.BRIEFLY_DRY, hint_10_15m)
    assert refined is not None
    assert (refined.supp_lo, refined.core_lo, refined.core_hi, refined.supp_hi) == (600, 600, 900, 900)

    hint_24h = FuzzyVal.crisp(86400, "(24h)")
    assert FuzzyVal.meet(FuzzyLexicon.BRIEFLY_DRY, hint_24h) is None


def test_four_valued_fuzzy_workcell_verdicts_and_quench_narrowing() -> None:
    # 1. WLP-106 Pierce Silver Stain: blocked without camera, necessarilyFeasible with camera (57,534 s slack)
    wlp106 = build_wlp106_silver_stain_protocol()
    blind_res = verify_fuzzy_workcell_schedule(wlp106.ops, wlp106.edges, caps=FuzzyWorkcellCaps())
    assert blind_res.verdict == "epistemicSensorRequired"
    assert blind_res.sensor_message is not None
    assert "gel_tray_camera_rgb" in blind_res.sensor_message

    human_res = verify_fuzzy_workcell_schedule(
        wlp106.ops,
        wlp106.edges,
        caps=FuzzyWorkcellCaps(human_watchpoint=True),
    )
    assert human_res.verdict == "necessarilyFeasible"
    assert human_res.preserved_slack_s == 57_534
    assert human_res.slack_gain_over_crisp_s == 57_534

    assert wlp106.verification.verdict == "necessarilyFeasible"
    assert wlp106.preserved_slack_s == 57_534

    # 2. Core-feasible needs narrowing: "Quickly" (~quickly = <0,5,15,30> s) vs 20 s quench deadline
    ops_narrow = (
        FuzzySchedOp(0, "hydrolysis", 1, 0, 1, 0, 300, FuzzyVal.with_tol(300, 30), deadline_s=1000),
        FuzzySchedOp(1, "quench", 0, 0, 1, 310, 15, FuzzyVal.crisp(15), deadline_s=1000),
    )
    edges_narrow = (
        FuzzyPrecedenceEdge(0, 1, FuzzyLexicon.QUICKLY_LAG, max_quench_lag_s=20, hazard="QUENCH"),
    )
    nar_res = verify_fuzzy_workcell_schedule(ops_narrow, edges_narrow)
    assert nar_res.verdict == "coreFeasibleNeedsNarrowing"
    assert nar_res.violation is not None
    assert nar_res.violation.rule == "fuzzy_dbm_precedence_or_quench"
    assert nar_res.narrowed_ops is not None and nar_res.narrowed_edges is not None
    assert check_fuzzy_schedule_at_alpha(0, nar_res.narrowed_ops, nar_res.narrowed_edges) is None

    # 3. Infeasible: scheduled quench delayed by 45 s > 20 s deadline fails even at 1-cut core
    ops_infeas = (
        FuzzySchedOp(0, "hydrolysis", 1, 0, 1, 0, 300, FuzzyVal.crisp(300), deadline_s=1000),
        FuzzySchedOp(1, "late_quench", 0, 0, 1, 345, 15, FuzzyVal.crisp(15), deadline_s=1000),
    )
    edges_infeas = (
        FuzzyPrecedenceEdge(0, 1, FuzzyLexicon.IMMEDIATELY_LAG, max_quench_lag_s=20, hazard="QUENCH"),
    )
    inf_res = verify_fuzzy_workcell_schedule(ops_infeas, edges_infeas)
    assert inf_res.verdict == "infeasible"
    assert inf_res.violation is not None
    assert inf_res.violation.rule == "fuzzy_dbm_precedence_or_quench"


def test_contention_resolution_fuzzy_slack_beats_premature_crisp_deadlock() -> None:
    steps = [
        UnscheduledFuzzyStep(0, "xfer_sensitizer", "liquid_handler", 0, 1, FuzzyVal.crisp(15)),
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
            "incubate_stain",
            "incubator_shaker",
            1,
            2,
            FuzzyVal(300, 1800, 1800, 57600, "30min[5m..overnight]"),
        ),
        UnscheduledFuzzyStep(3, "xfer_developer", "liquid_handler", 0, 1, FuzzyVal.crisp(15)),
        UnscheduledFuzzyStep(
            4,
            "observe_bands",
            "imaging_camera",
            2,
            1,
            FuzzyVal(30, 120, 180, 180, "bands_2_to_3_min"),
            required_sensor="gel_tray_camera_rgb",
        ),
        UnscheduledFuzzyStep(5, "xfer_stop", "liquid_handler", 0, 1, FuzzyVal.crisp(15)),
        UnscheduledFuzzyStep(6, "briefly_wash", "incubator_shaker", 1, 2, FuzzyLexicon.BRIEFLY_WASH),
    ]
    edges = [
        FuzzyPrecedenceEdge(0, 1),
        FuzzyPrecedenceEdge(1, 2),
        FuzzyPrecedenceEdge(2, 3, FuzzyLexicon.IMMEDIATELY_LAG, max_quench_lag_s=20, hazard="QUENCH"),
        FuzzyPrecedenceEdge(3, 4),
        FuzzyPrecedenceEdge(4, 5, FuzzyLexicon.IMMEDIATELY_LAG, max_quench_lag_s=15, hazard="QUENCH"),
        FuzzyPrecedenceEdge(5, 6),
    ]
    # Background batch saturates the single liquid handler (pool 0) across [1860, 4200)
    bg_ops = [
        FuzzySchedOp(100, "bg_liquid_batch", 0, 0, 1, 1860, 2340, FuzzyVal.crisp(2340), deadline_s=65000)
    ]
    cmp = compare_fuzzy_vs_crisp_contention(
        steps,
        edges,
        background_ops=bg_ops,
        caps=FuzzyWorkcellCaps(available_sensors=("gel_tray_camera_rgb",)),
    )
    assert cmp.crisp_feasible is False
    assert cmp.crisp_result.verdict == "infeasible"
    assert cmp.fuzzy_feasible is True
    assert cmp.fuzzy_result.verdict == "necessarilyFeasible"
    assert 2 in cmp.stretched_op_ids
    assert cmp.slack_utilized_s > 2000
    assert cmp.slack_preserved_s == 57_534


def test_transpile_real_wlp_103_106_and_chemputer_xdl_1_4a_corpus() -> None:
    # 1. Full WLP protocol_106.txt transpilation
    wlp106_full = transpile_wlp_to_lean("data/open_benchmarks/raw/wlp/protocol_106.txt")
    assert wlp106_full.source_format == "wlp"
    assert wlp106_full.verification.verdict == "necessarilyFeasible"
    assert wlp106_full.required_sensors == ("gel_tray_camera_rgb",)
    assert wlp106_full.metadata["stain_assay_slack_s"] == 57_534
    assert wlp106_full.preserved_slack_s >= 57_534
    assert "fuzzy_workcell_protocol" in wlp106_full.lean_module_source
    assert "sensor_op" in wlp106_full.lean_module_source
    assert "quench_fedge" in wlp106_full.lean_module_source

    # Canonical slice mode yields exact 7-step WLP-106 witness
    wlp106_slice = transpile_wlp_to_lean(
        "data/open_benchmarks/raw/wlp/protocol_106.txt",
        canonical_silver_stain_slice=True,
    )
    assert len(wlp106_slice.ops) == 7
    assert wlp106_slice.preserved_slack_s == 57_534

    # 2. Full WLP protocol_103.txt transpilation (Chlorella total DNA extraction)
    wlp103 = transpile_wlp_to_lean("data/open_benchmarks/raw/wlp/protocol_103.txt")
    assert wlp103.source_format == "wlp"
    assert wlp103.verification.verdict == "necessarilyFeasible"
    assert len(wlp103.ops) >= 35
    # Must capture "Dry the pellets briefly (10-15 min)" contextual meet + "overnight" dialysis
    assert wlp103.metadata["contextual_meets_count"] >= 1
    assert "~overnight" in wlp103.lean_module_source
    assert wlp103.preserved_slack_s > 36_000

    # 3. Full Chemputer XDL_1_4a_Synthesis.xdl transpilation with Blueprint & queue expansion
    xdl_4a = transpile_xdl_to_lean("data/workcell_logs/zenodo_15080399/XDL_1_4a_Synthesis.xdl")
    assert xdl_4a.source_format == "xdl"
    assert xdl_4a.verification.verdict == "necessarilyFeasible"
    assert {"Freebase", "SeparateEvaporate", "RedAmination"} <= set(
        xdl_4a.metadata["invoked_blueprints"]
    )
    assert {"A", "B", "C"} <= set(xdl_4a.metadata["parallel_queues"])
    assert len(xdl_4a.ops) >= 75
    assert xdl_4a.preserved_slack_s > 20_000
    assert "~xdlStir24h" in xdl_4a.lean_module_source
    assert "~xdlStir12h" in xdl_4a.lean_module_source
    assert "~xdlEvap15m" in xdl_4a.lean_module_source


def test_random_schedules_nonnegative_slack_and_render_roundtrip() -> None:
    rng = random.Random(20261215)
    for trial in range(40):
        t = 0
        ops: list[FuzzySchedOp] = []
        edges: list[FuzzyPrecedenceEdge] = []
        for k in range(5):
            lo = rng.randint(10, 100)
            c_lo = lo + rng.randint(0, 40)
            c_hi = c_lo + rng.randint(0, 40)
            hi = c_hi + rng.randint(0, 120)
            fv = FuzzyVal(lo, c_lo, c_hi, hi, f"step_{k}")
            exec_d = fv.defuzz_core
            ops.append(
                FuzzySchedOp(
                    op_id=k,
                    name=f"rand_op_{k}",
                    pool_id=k % 2,
                    machine_idx=0,
                    pool_cap=1,
                    start_s=t,
                    scheduled_dur_s=exec_d,
                    dur_s=fv,
                    deadline_s=100_000,
                )
            )
            if k > 0:
                edges.append(FuzzyPrecedenceEdge(k - 1, k, FuzzyVal.crisp(0)))
            t += exec_d + 5
        assert preserved_fuzzy_slack_s(ops) >= 0
        ver = verify_fuzzy_workcell_schedule(ops, edges)
        assert ver.verdict == "necessarilyFeasible"
        if trial == 0:
            src = render_lean_protocol_module("Random_Trial_0", ops, edges)
            assert "import LabShiftLean" in src


def test_lean_file_theorems_pure_english_and_lake_kernel_verification() -> None:
    lean_file = REPO_ROOT / "lean" / "LabShiftLean.lean"
    lean_src = lean_file.read_text(encoding="utf-8")

    # Verify required FuzzyDBM declarations and theorems exist in LabShiftLean.lean
    for decl in (
        "structure FuzzyVal",
        "structure FuzzySchedOp",
        "structure FuzzyPrecedenceEdge",
        "def checkFuzzyScheduleAtAlpha",
        "def preservedFuzzySlackS",
        "def verifyFuzzyWorkcellSchedule",
        "theorem alphaCut_antitone",
        "theorem core_schedule_valid_in_support",
        "theorem fuzzy_quench_deadline_sound",
        "theorem preserved_slack_nonneg",
        "def wlp106SilverStainSchedule",
        "def xdl14aSynthesisSchedule",
    ):
        assert decl in lean_src, f"Missing declaration {decl!r} in LabShiftLean.lean"

    for path in (
        lean_file,
        REPO_ROOT / "src" / "labshift" / "fuzzy_lean_ir.py",
        REPO_ROOT / "docs" / "LEAN_FUZZY_SCHEDULE_IR.md",
        Path(__file__).resolve(),
    ):
        txt = path.read_text(encoding="utf-8")
        assert CJK_RE.search(txt) is None, f"Unexpected non-English CJK character in {path}"

    # When Lean 4 `lake` is installed locally, compile transpiled WLP & XDL .lean modules
    # AND verify `#print axioms` on all FuzzyDBM soundness theorems!
    lake_exe = find_lake_executable()
    if lake_exe is None:
        return

    wlp106_slice = build_wlp106_silver_stain_protocol()
    wlp106_full = transpile_wlp_to_lean("data/open_benchmarks/raw/wlp/protocol_106.txt")
    wlp103 = transpile_wlp_to_lean("data/open_benchmarks/raw/wlp/protocol_103.txt")
    xdl_4a = transpile_xdl_to_lean("data/workcell_logs/zenodo_15080399/XDL_1_4a_Synthesis.xdl")

    for proto in (wlp106_slice, wlp106_full, wlp103, xdl_4a):
        rep = verify_lean_module_with_lake(proto.lean_module_source)
        assert rep.ok, f"Lean kernel failed on {proto.protocol_name}:\n{rep.stdout}\n{rep.stderr}"

    # Verify zero custom axioms / zero sorryAx on all FuzzyDBM theorems
    checked_theorems = [
        "alphaCut_antitone",
        "core_schedule_valid_in_support",
        "support_feasible_implies_alpha_feasible",
        "fuzzy_quench_deadline_sound",
        "preserved_slack_nonneg",
        "coreFeasibleNarrowing_implies_narrowed_verified",
        "undischarged_sensor_blocks_fuzzy_schedule",
    ]
    axiom_probe = "\n".join(
        ["import LabShiftLean"] + [f"#print axioms LabShiftLean.{t}" for t in checked_theorems]
    )
    ax_rep = verify_lean_module_with_lake(axiom_probe)
    assert ax_rep.ok, f"Axiom probe failed:\n{ax_rep.stdout}\n{ax_rep.stderr}"
    combined_out = ax_rep.stdout + "\n" + ax_rep.stderr
    assert "sorryAx" not in combined_out
    for thm in checked_theorems:
        assert f"LabShiftLean.{thm}" in combined_out
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    for m in re.finditer(r"depends on axioms:\s*\[([^\]]*)\]", combined_out, re.DOTALL):
        used = {a.strip() for a in m.group(1).split(",") if a.strip()}
        assert used <= allowed, f"Disallowed axioms: {used - allowed}"

    # Also run `lake build` in lean/
    env = dict(os.environ)
    env["PATH"] = str(Path(lake_exe).parent) + os.pathsep + env.get("PATH", "")
    build_proc = subprocess.run(
        [lake_exe, "build"],
        cwd=str(REPO_ROOT / "lean"),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_proc.returncode == 0, f"lake build failed:\n{build_proc.stdout}\n{build_proc.stderr}"


def test_extended_fuzzy_lexicon_v1_alignment() -> None:
    expected = {
        "BRIEFLY_SPIN": (2, 5, 10, 15),
        "BRIEFLY_VORTEX": (2, 5, 10, 20),
        "DRY_ICE": (-800, -790, -780, -760),
        "FREEZER_20": (-250, -220, -180, -150),
        "ULTRA_LOW_80": (-860, -820, -780, -700),
        "WARM": (300, 350, 420, 500),
    }
    for attr, bounds in expected.items():
        val = getattr(FuzzyLexicon, attr)
        assert val.wf() is True
        assert (val.supp_lo, val.core_lo, val.core_hi, val.supp_hi) == bounds
    assert FuzzyLexicon.OVERNIGHT_CANONICAL_SUPP_HI_S == 64800
    assert FuzzyLexicon.OVERNIGHT_CANONICAL_SUPP_HI_S == FuzzyLexicon.OVERNIGHT.supp_hi
