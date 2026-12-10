"""Tests for the modular workcell, Chemputer XDL, SDL serial, WEI, and Bluesky log pipeline."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from labshift.checker import check_schedule
from labshift.operation_log_pipeline import (
    benchmark_log_instance,
    build_empirical_schedule_trace,
    main,
    parse_bluesky_event_stream,
    parse_chemputer_graph,
    parse_chemputer_xdl,
    parse_duration_seconds,
    parse_sdl_serial_log,
    parse_temperature_c,
    parse_volume_ml,
    parse_wei_alabos_log,
    parse_workcell_log,
    summarize_operation_log,
    to_labshift_instance,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "workcell_logs"


def test_unit_parsers_cover_chemputer_and_workcell_conventions() -> None:
    assert parse_duration_seconds("15 mins") == pytest.approx(900.0)
    assert parse_duration_seconds("16 h") == pytest.approx(57600.0)
    assert parse_duration_seconds("500 ms") == pytest.approx(0.5)
    assert parse_volume_ml("30 mL") == pytest.approx(30.0)
    assert parse_volume_ml("3 mL / eq", equiv_scale=4.0) == pytest.approx(12.0)
    assert parse_volume_ml("250 uL") == pytest.approx(0.25)
    assert parse_volume_ml("1.2 mmol / eq", equiv_scale=2.0) is None
    assert parse_temperature_c("25 °C") == pytest.approx(25.0)
    assert parse_temperature_c("-78 °C") == pytest.approx(-78.0)
    assert parse_temperature_c("298.15 K") == pytest.approx(25.0)
    assert parse_temperature_c("rt") == pytest.approx(25.0)


def test_format_a_chemputer_graph_and_xdl_reagnet_typo_and_blueprint_expansion() -> None:
    topo = parse_chemputer_graph(FIXTURES_DIR / "chemputer_graph_excerpt.json")
    caps = topo.capacities_by_pool()
    assert caps["valve"] >= 1
    assert caps["pump"] >= 1
    assert caps["reactor"] >= 1
    assert caps["separator"] >= 1
    assert caps["rotavap"] >= 1
    # Verify IP addresses and directed fluidic BFS hops
    valve_nodes = [n for n in topo.nodes if n.node_class == "ChemputerValve"]
    assert any(n.address and n.address.startswith("192.168.1.") for n in valve_nodes)

    # XDL_2_5ax_Synthesis.xdl contains the real upstream <Reagnet> tag typo!
    log_5ax = parse_chemputer_xdl(FIXTURES_DIR / "XDL_2_5ax_Synthesis.xdl", topology=topo)
    assert log_5ax.source_format == "chemputer_xdl"
    assert log_5ax.spdx_license == "CC-BY-4.0"
    assert log_5ax.metadata["reagent_tag_typos_repaired"] == 1
    assert "ThreadAndCap" in log_5ax.metadata["invoked_blueprints"]

    op_classes_5ax = {iv.op_class for iv in log_5ax.intervals}
    assert {"add", "stir", "evaporate", "chromatography", "nmr_sampling", "reset_handling"} <= op_classes_5ax
    # Verify molar concentration -> volume resolution on TFA (0.3 eq * 2 mmol/eq / 0.06 mol/L = 10 mL)
    tfa_adds = [
        iv for iv in log_5ax.intervals if iv.metadata.get("reagent") == "TFA" and iv.op_class == "add"
    ]
    assert len(tfa_adds) == 1
    assert tfa_adds[0].volume_ml == pytest.approx(10.0)

    # XDL_1_4a_Synthesis.xdl exercises Separate, Transfer, CleanVessel, Dissolve, Freebase, RedAmination
    log_4a = parse_chemputer_xdl(FIXTURES_DIR / "XDL_1_4a_Synthesis.xdl", topology=topo)
    op_classes_4a = {iv.op_class for iv in log_4a.intervals}
    assert {"add", "stir", "transfer", "separate", "evaporate", "clean_vessel", "dissolve"} <= op_classes_4a
    summary_4a = log_4a.summarize()
    assert summary_4a.total_intervals >= 80
    assert 0.0 < summary_4a.robot_active_duty_cycle < 1.0
    assert summary_4a.duration_stats_by_class["stir"].p95_s >= 3600.0


def test_format_a_handles_heatchill_wait_and_mismatched_reagnet_closing_tag() -> None:
    raw_xdl = """<XDL>
      <Hardware>
        <Component id="reactor1" type="reactor" />
      </Hardware>
      <Reagents>
        <Reagnet name="thf" role="solvent"></Reagent>
      </Reagents>
      <Procedure>
        <Add reagent="thf" vessel="reactor1" volume="30 mL" />
        <HeatChill vessel="reactor1" temp="65 °C" time="15 mins" />
        <Stir vessel="reactor1" time="30 min" />
        <Wait time="10 mins" />
        <CleanVessel vessel="reactor1" solvent="thf" volume="20 mL" repeats="2" />
      </Procedure>
    </XDL>"""
    parsed = parse_chemputer_xdl(raw_xdl, log_name="synthetic_heatchill")
    assert parsed.metadata["reagent_tag_typos_repaired"] >= 1
    classes = [iv.op_class for iv in parsed.intervals]
    assert classes == ["add", "heat_chill", "stir", "wait", "clean_vessel"]
    assert parsed.intervals[1].temperature_c == pytest.approx(65.0)
    assert parsed.intervals[1].duration_s == pytest.approx(900.0)
    assert parsed.intervals[3].duration_s == pytest.approx(600.0)


def test_format_b_sdl_serial_log_reconstructs_gantry_pumps_and_wait_lags() -> None:
    sdl_log = parse_sdl_serial_log(FIXTURES_DIR / "LOG_Campaign1_2runs_excerpt.txt")
    assert sdl_log.source_format == "sdl_serial_log"
    assert sdl_log.spdx_license == "CC-BY-4.0"
    assert sdl_log.metadata["run_count"] == 2
    assert sdl_log.metadata["completed_run_count"] == 2

    classes = {iv.op_class for iv in sdl_log.intervals}
    assert {
        "gantry_move",
        "pump_withdrawal",
        "pump_infusion",
        "pump_mixing",
        "electrochem_deposition",
        "electrochem_impedance",
        "electrochem_lpr",
    } <= classes

    # Check concurrent 3-syringe withdrawal in RUN 1 x 1 at 10:07:02:
    # 28.464 mL finishes at +18s (10:07:20), 35.829 mL at +22s (10:07:24), 40 mL at +25s (10:07:27)
    run1_withdrawals = [
        iv
        for iv in sdl_log.intervals
        if iv.job_id == "run_1x1" and iv.op_class == "pump_withdrawal"
    ][:3]
    by_vol = {round(iv.volume_ml or 0.0, 3): iv.duration_s for iv in run1_withdrawals}
    assert by_vol[28.464] == pytest.approx(18.0)
    assert by_vol[35.829] == pytest.approx(22.0)
    assert by_vol[40.0] == pytest.approx(25.0)

    # Check deadline violation detection when max_wait_s threshold is tight (e.g. 5s)
    summary = summarize_operation_log(sdl_log, default_max_wait_s=5.0)
    assert summary.job_count == 3  # init_calibration + run_1x1 + run_1x2
    assert summary.machine_peak_concurrency["syringe_pump"] == 3
    assert 0.1 < summary.robot_active_duty_cycle < 0.95
    assert len(summary.max_wait_violations) >= 1


def test_format_c_wei_yaml_and_alabos_json_workflow_logs() -> None:
    wei_yaml = """
name: pcr_plate_workflow
steps:
  - name: move_to_thermocycler
    module: pf400
    action: transfer
    start_time: 2026-04-01T09:00:00Z
    end_time: 2026-04-01T09:00:18Z
    status: succeeded
  - name: run_pcr_program
    module: biometra_pcr
    action: run_program
    start_time: 2026-04-01T09:00:25Z
    end_time: 2026-04-01T09:30:25Z
    max_wait_s: 5
    status: succeeded
  - name: move_to_reader
    module: pf400
    action: transfer
    start_time: 2026-04-01T09:30:40Z
    end_time: 2026-04-01T09:30:55Z
    max_wait_s: 10
    status: succeeded
"""
    wei_log = parse_wei_alabos_log(wei_yaml, log_name="wei_pcr_run")
    assert wei_log.source_format == "wei_alabos"
    assert wei_log.spdx_license == "MIT"
    assert len(wei_log.intervals) == 3
    assert wei_log.intervals[0].is_robot_active is True
    assert wei_log.intervals[1].is_robot_active is False
    assert wei_log.intervals[1].inter_step_wait_s == pytest.approx(7.0)
    assert wei_log.intervals[2].inter_step_wait_s == pytest.approx(15.0)

    wei_summary = wei_log.summarize()
    # Both step 1 (7s > 5s) and step 2 (15s > 10s) violate max_wait_s!
    assert len(wei_summary.max_wait_violations) == 2
    assert wei_summary.robot_active_s == pytest.approx(33.0)

    alabos_json = {
        "experiment_id": "alab_sintering_042",
        "tasks": [
            {
                "task_id": "t1",
                "device": "quantos_dosing",
                "type": "PowderDosing",
                "start_time": 1000.0,
                "completed_at": 1120.0,
                "status": "COMPLETED",
            },
            {
                "task_id": "t2",
                "device": "robot_arm",
                "type": "SampleTransfer",
                "start_time": 1125.0,
                "completed_at": 1145.0,
                "status": "COMPLETED",
            },
            {
                "task_id": "t3",
                "device": "box_furnace_1",
                "type": "Heating",
                "start_time": 1150.0,
                "completed_at": 4750.0,
                "temperature": "900 °C",
                "status": "COMPLETED",
            },
        ],
    }
    alab_log = parse_wei_alabos_log(alabos_json)
    assert alab_log.metadata["dialect"] == "alabos"
    assert alab_log.intervals[2].temperature_c == pytest.approx(900.0)
    assert alab_log.intervals[2].duration_s == pytest.approx(3600.0)


def test_format_d_bluesky_runengine_event_model_stream() -> None:
    docs = [
        {
            "name": "start",
            "doc": {
                "uid": "8f3c12ab-0001-4000-8000-000000000001",
                "time": 1700000000.0,
                "scan_id": 104,
                "plan_name": "rel_scan",
                "motors": ["theta_stage"],
                "detectors": ["pilatus_2m"],
            },
        },
        {
            "name": "descriptor",
            "doc": {
                "uid": "desc-primary-001",
                "run_start": "8f3c12ab-0001-4000-8000-000000000001",
                "name": "primary",
                "time": 1700000000.2,
                "data_keys": {
                    "theta_stage": {"source": "PV:THETA", "dtype": "number"},
                    "pilatus_2m_stats1_total": {"source": "PV:PIL", "dtype": "number"},
                },
            },
        },
        {
            "name": "event",
            "doc": {
                "uid": "ev-001",
                "descriptor": "desc-primary-001",
                "seq_num": 1,
                "time": 1700000002.5,
                "data": {"theta_stage": -0.5, "pilatus_2m_stats1_total": 14200},
                "timestamps": {
                    "theta_stage": 1700000001.0,
                    "pilatus_2m_stats1_total": 1700000002.4,
                },
            },
        },
        {
            "name": "event",
            "doc": {
                "uid": "ev-002",
                "descriptor": "desc-primary-001",
                "seq_num": 2,
                "time": 1700000005.2,
                "data": {"theta_stage": 0.0, "pilatus_2m_stats1_total": 28910},
                "timestamps": {
                    "theta_stage": 1700000003.3,
                    "pilatus_2m_stats1_total": 1700000005.1,
                },
            },
        },
        {
            "name": "stop",
            "doc": {
                "uid": "stop-001",
                "run_start": "8f3c12ab-0001-4000-8000-000000000001",
                "time": 1700000005.4,
                "exit_status": "success",
            },
        },
    ]
    jsonl_text = "\n".join(json.dumps(d) for d in docs)
    bs_log = parse_bluesky_event_stream(jsonl_text, log_name="nsls2_xrd_scan")
    assert bs_log.source_format == "bluesky_event_stream"
    assert bs_log.spdx_license == "BSD-3-Clause"
    assert len(bs_log.intervals) == 4
    assert [iv.op_class for iv in bs_log.intervals] == [
        "bluesky_motor_move",
        "bluesky_acquisition",
        "bluesky_motor_move",
        "bluesky_acquisition",
    ]
    assert bs_log.intervals[0].duration_s == pytest.approx(1.0)
    assert bs_log.intervals[1].duration_s == pytest.approx(1.5)
    summary = bs_log.summarize()
    assert summary.robot_active_s == pytest.approx(1.8)
    assert 0.2 < summary.robot_active_duty_cycle < 0.5


def test_compile_to_labshift_instance_empirical_trace_and_stdlib_solvers(tmp_path: Path) -> None:
    topo = parse_chemputer_graph(FIXTURES_DIR / "chemputer_graph_excerpt.json")
    log_4a = parse_workcell_log(FIXTURES_DIR / "XDL_1_4a_Synthesis.xdl", topology_path=FIXTURES_DIR / "chemputer_graph_excerpt.json")
    log_5ax = parse_workcell_log(FIXTURES_DIR / "XDL_2_5ax_Synthesis.xdl", topology_path=FIXTURES_DIR / "chemputer_graph_excerpt.json")

    inst = to_labshift_instance(
        [log_4a, log_5ax],
        instance_name="chemputer_fixture_pair",
        time_quantum_s=60.0,
        topology=topo,
        deadline_slack_factor=2.5,
    )
    assert len(inst.jobs) == 2
    assert inst.total_operations == len(log_4a.intervals) + len(log_5ax.intervals)

    # Roundtrip JSON serialization
    inst_json = tmp_path / "chemputer_fixture_pair.json"
    inst.save_json(inst_json)
    reloaded = inst.load_json(inst_json)
    assert reloaded == inst

    # Single-job empirical schedule trace check
    single_inst = to_labshift_instance(log_5ax, time_quantum_s=60.0)
    emp_sched = build_empirical_schedule_trace(log_5ax, single_inst, time_quantum_s=60.0)
    assert check_schedule(single_inst, emp_sched).feasible is True

    # Run stdlib solvers (greedy, greedy_repair, lns) on both Chemputer and SDL instances
    rows = benchmark_log_instance(inst, solvers=("greedy", "greedy_repair", "lns"), time_limit_s=0.5)
    assert len(rows) == 3
    assert all(r.metrics.feasible for r in rows)

    sdl_log = parse_sdl_serial_log(FIXTURES_DIR / "LOG_Campaign1_2runs_excerpt.txt")
    sdl_inst = to_labshift_instance(sdl_log, instance_name="sdl_2runs", time_quantum_s=1.0)
    sdl_rows = benchmark_log_instance(sdl_inst, solvers=("greedy", "lns"), time_limit_s=0.5)
    assert all(r.metrics.feasible for r in sdl_rows)
    assert sdl_rows[1].metrics.makespan is not None
    assert sdl_rows[0].metrics.makespan is not None
    assert sdl_rows[1].metrics.makespan <= sdl_rows[0].metrics.makespan


def test_cpsat_on_compiled_workcell_instance() -> None:
    pytest.importorskip("ortools")
    log_5ax = parse_chemputer_xdl(FIXTURES_DIR / "XDL_2_5ax_Synthesis.xdl")
    inst = to_labshift_instance(log_5ax, instance_name="chemputer_5ax_cpsat", time_quantum_s=60.0)
    rows = benchmark_log_instance(inst, solvers=("cpsat",), time_limit_s=2.0)
    assert len(rows) == 1
    assert rows[0].metrics.feasible is True


def test_cli_and_fetch_script_sha256_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_inst = tmp_path / "compiled.json"
    rc = main(
        [
            "--input",
            str(FIXTURES_DIR / "LOG_Campaign1_2runs_excerpt.txt"),
            "--time-quantum-s",
            "1.0",
            "--compile-instance",
            str(out_inst),
            "--benchmark",
            "--solvers",
            "greedy",
            "--json",
        ]
    )
    assert rc == 0
    assert out_inst.exists()
    payload = json.loads(capsys.readouterr().out)
    assert payload["summaries"][0]["source_format"] == "sdl_serial_log"
    assert payload["benchmark"][0]["feasible"] is True

    # Verify fetch_workcell_logs.py SHA-256 guard fails closed on tampered file
    spec = importlib.util.spec_from_file_location(
        "fetch_workcell_logs", REPO_ROOT / "scripts" / "fetch_workcell_logs.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    tampered = tmp_path / "tampered.json"
    tampered.write_text("{\"corrupted\": true}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.verify_sha256(tampered, "0" * 64)
