"""Unit tests for workcell/XDL protocol precedence DAGs, LLM SOP compiler, and formal DBM verifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from labshift.models import Instance, Job, Operation
from labshift.protocol_dag import (
    SCHEMA_VERSION,
    CallableSOPClient,
    CyclicProtocolDAGError,
    DAGEdge,
    DAGNode,
    FormalTemporalDAGVerifier,
    ProtocolPrecedenceDAG,
    VagueSOPParameterError,
    WorkcellLLMProtocolCompiler,
    main,
    schedule_protocol_dag,
)


def test_xdl_convergent_async_transfer_repeat_and_reagnet_typo() -> None:
    xdl_xml = """
    <Synthesis>
      <Hardware>
        <Component id="reactor_A" type="reactor"/>
        <Component id="reactor_B" type="reactor"/>
        <Component id="sep_C" type="separator"/>
        <Component id="org_D" type="rotavap"/>
        <Component id="aq_E" type="reactor"/>
      </Hardware>
      <Reagents>
        <Reagent id="ketone_1"/>
        <Reagnet id="grignard_rmgbr"/>
      </Reagents>
      <Procedure>
        <Async pid="prep_A">
          <Add vessel="reactor_A" reagent="grignard_rmgbr" volume="20 mL"/>
          <Stir vessel="reactor_A" time="10 mins"/>
        </Async>
        <Add vessel="reactor_B" reagent="ketone_1" volume="15 mL"/>
        <HeatChill vessel="reactor_B" temp="0 °C" time="5 mins"/>
        <Await pid="prep_A"/>
        <Transfer from_vessel="reactor_A" to_vessel="reactor_B" volume="20 mL" max_lag="90 s"/>
        <Repeat repeats="3">
          <Stir vessel="reactor_B" time="2 mins"/>
        </Repeat>
        <Separate from_vessel="reactor_B" to_vessel="org_D" waste_phase_to_vessel="aq_E" volume="35 mL"/>
        <Evaporate vessel="org_D" time="8 mins"/>
        <Stir vessel="aq_E" time="4 mins"/>
      </Procedure>
    </Synthesis>
    """
    hw_graph = {
        "nodes": [
            {"id": "reactor_A", "type": "ChemputerReactor"},
            {"id": "reactor_B", "type": "ChemputerReactor"},
            {"id": "org_D", "type": "ChemputerRotavap"},
            {"id": "aq_E", "type": "ChemputerReactor"},
        ],
        "links": [
            {"source": "reactor_A", "target": "reactor_B", "port": "valve_backbone_1"},
        ],
    }

    dag = ProtocolPrecedenceDAG.from_xdl(
        xdl_xml, hardware_graph=hw_graph, dag_id="xdl_fork_join"
    )
    assert dag.schema_version == SCHEMA_VERSION
    assert set(dag.metadata["declared_reagents"]) == {"grignard_rmgbr", "ketone_1"}
    # 2 (prep_A) + 2 (prep_B) + 1 (Transfer) + 3 (Repeat unrolled) + 1 (Separate) + 2 (split branches) = 11
    assert len(dag.nodes) == 11
    assert dag.parallelism_width >= 2
    assert dag.parallel_speedup > 1.15

    # Verify Transfer joins both reactor_A and reactor_B branches
    transfer_node = next(n for n in dag.nodes if n.op == "transfer")
    incoming_srcs = {e.src for e in dag.edges if e.dst == transfer_node.node_id}
    assert len(incoming_srcs) == 2

    # Verify Separate diverges into parallel org_D and aq_E branches
    evap_node = next(n for n in dag.nodes if n.op == "evaporate")
    aq_stir_node = dag.nodes[-1]
    ranks = dag.topological_ranks()
    assert ranks[evap_node.node_id] == ranks[aq_stir_node.node_id]

    verifier = FormalTemporalDAGVerifier()
    report = verifier.verify(dag)
    assert report.verified
    assert report.rank_certificate_valid
    assert report.race_free
    assert report.dbm_feasible
    assert report.schedule_witness is not None

    # Round-trip JSON + Mermaid rendering
    rt = ProtocolPrecedenceDAG.from_dict(dag.to_dict())
    assert rt.dag_sha256 == dag.dag_sha256
    assert "flowchart TD" in dag.to_mermaid()


def test_transitive_reduction_preserves_tight_lags_and_max_lag() -> None:
    nodes = (
        DAGNode("n0", "prep", "liquid_handler", 30.0, writes_resources=("plate:P1",)),
        DAGNode("n1", "incubate", "incubator", 100.0, reads_resources=("plate:P1",), writes_resources=("plate:P1",)),
        DAGNode("n2", "read", "plate_reader", 20.0, reads_resources=("plate:P1",)),
    )
    # Case A: redundant transitive edge n0 -> n2 (0 lag) is pruned because n0 -> n1 -> n2 implies >= 100s lag
    dag_redundant = ProtocolPrecedenceDAG(
        dag_id="red_test",
        nodes=nodes,
        edges=(
            DAGEdge("n0", "n1", hazard="RAW", resource="plate:P1"),
            DAGEdge("n1", "n2", hazard="RAW", resource="plate:P1"),
            DAGEdge("n0", "n2", hazard="EXPLICIT"),
        ),
        capacities={"liquid_handler": 1, "incubator": 1, "plate_reader": 1},
    ).transitive_reduction()
    assert {(e.src, e.dst) for e in dag_redundant.edges} == {("n0", "n1"), ("n1", "n2")}

    # Case B: edge n0 -> n2 carrying a finite max_lag_s=150s MUST be preserved
    dag_deadline = ProtocolPrecedenceDAG(
        dag_id="keep_max_lag",
        nodes=nodes,
        edges=(
            DAGEdge("n0", "n1", hazard="RAW", resource="plate:P1"),
            DAGEdge("n1", "n2", hazard="RAW", resource="plate:P1"),
            DAGEdge("n0", "n2", hazard="TEMPORAL", max_lag_s=150.0),
        ),
        capacities={"liquid_handler": 1, "incubator": 1, "plate_reader": 1},
    ).transitive_reduction()
    assert ("n0", "n2") in {(e.src, e.dst) for e in dag_deadline.edges}


def test_wei_workflow_and_labshift_instance_compilation() -> None:
    wei_wf = {
        "name": "wei_assay_fork_join",
        "modules": [
            {"name": "peeler", "capacity": 1},
            {"name": "heater", "capacity": 1},
            {"name": "biometra", "capacity": 1},
        ],
        "flowdef": [
            {"id": "unseal_p1", "module": "peeler", "action": "peel", "args": {"plate": "P1", "duration_s": 25}},
            {"id": "preheat_block", "module": "heater", "action": "heat", "args": {"vessel": "H_block", "duration_s": 60}},
            {
                "id": "pcr_run",
                "module": "biometra",
                "action": "run_pcr",
                "args": {"plate": "P1", "source": "H_block", "duration_s": 300},
                "depends_on": [
                    {"src": "unseal_p1", "max_lag_s": 90.0},
                    "preheat_block",
                ],
            },
        ],
    }
    wei_dag = ProtocolPrecedenceDAG.from_wei_workflow(wei_wf)
    assert wei_dag.parallelism_width == 2
    assert wei_dag.critical_path_s == 360.0
    rep = FormalTemporalDAGVerifier().verify(wei_dag)
    assert rep.verified
    assert rep.schedule_witness is not None
    # unseal_p1 (25s) must be right-shifted or start at 0s? Wait: 60 - 25 = 35s <= max_lag 90s!
    assert rep.schedule_witness.start_times_s["pcr_run"] == 60.0

    # Convert a labshift Instance to ProtocolPrecedenceDAG and schedule it
    inst = Instance(
        name="ls_two_job",
        capacities={"liquid_handler": 1, "incubator": 2, "plate_reader": 1},
        jobs=(
            Job(
                job_id="j1",
                release=2,
                deadline=40,
                ops=(
                    Operation("prep", "liquid_handler", duration=3),
                    Operation("inc", "incubator", duration=10, max_wait=5),
                    Operation("read", "plate_reader", duration=2, max_wait=4),
                ),
            ),
            Job(
                job_id="j2",
                release=0,
                ops=(
                    Operation("prep", "liquid_handler", duration=4),
                    Operation("inc", "incubator", duration=8, max_wait=6),
                ),
            ),
        ),
    )
    ls_dag = ProtocolPrecedenceDAG.from_labshift_instance(inst, time_scale_s=1.0)
    sched_res = schedule_protocol_dag(ls_dag)
    assert sched_res.feasible
    assert sched_res.labshift_check.feasible
    assert sched_res.labshift_metrics.window_violations == 0


def test_sop_compiler_fork_join_max_lag_and_retroactive_clauses() -> None:
    sop = (
        "Incubate plate P1 at 37C for 30 min; meanwhile equilibrate wash buffer on heater H1 for 10 min. "
        "Within at most 120s after incubation ends, transfer P1 to plate washer W1 for 3 min."
    )
    compiler = WorkcellLLMProtocolCompiler()
    res = compiler.compile(sop)
    assert res.verified
    assert res.dag is not None
    assert res.report is not None and res.report.verified

    dag = res.dag
    assert len(dag.nodes) == 3
    # Parallel roots: incubate P1 (1800s) || equilibrate wash buffer (600s) -> join at washer (180s)
    layers = dag.depth_layers()
    assert len(layers) == 2
    assert len(layers[0]) == 2
    assert len(layers[1]) == 1
    assert dag.critical_path_s == 1980.0

    inc_node = next(n for n in dag.nodes if n.op == "incubate")
    wash_node = next(n for n in dag.nodes if n.op == "wash")
    edge_inc_wash = next(e for e in dag.edges if e.src == inc_node.node_id and e.dst == wash_node.node_id)
    assert edge_inc_wash.max_lag_s == 120.0

    # Retroactive gerund + 3x bounded loop unrolling
    retro_sop = (
        "Read plate P2 on plate reader for 2 min after incubating plate P2 at 37C for 15 min; "
        "Wash plate P2 3x for 30s."
    )
    retro_res = compiler.compile(retro_sop)
    assert retro_res.verified
    assert retro_res.dag is not None
    topo_ops = [retro_res.dag.node_map()[nid].op for nid in retro_res.dag.topological_order()]
    assert topo_ops[:2] == ["incubate", "plate_read"]
    assert topo_ops.count("wash") == 3


@pytest.mark.parametrize(
    "vague_sop",
    [
        "Incubate plate P1 at 37C for a while; transfer P1 to plate washer W1 for 2 min.",
        "Spin plate P1 in centrifuge briefly before reading on plate reader for 2 min.",
        "Add a splash of buffer to plate P1 for 1 min.",
    ],
)
def test_sop_compiler_rejects_vague_durations_fail_closed(vague_sop: str) -> None:
    compiler = WorkcellLLMProtocolCompiler()
    res = compiler.compile(vague_sop)
    assert not res.verified
    assert res.halted_reason is not None
    with pytest.raises(VagueSOPParameterError):
        compiler.compile(vague_sop, strict=True)


def test_cegar_verifier_feedback_repair_loop_fixes_llm_draft_faults() -> None:
    calls: list[str | None] = []

    def faulty_then_repaired_llm(
        sop_text: str,
        feedback: str | None,
        prev_payload: Any,
    ) -> dict[str, Any]:
        _ = sop_text
        calls.append(feedback)
        if feedback is None:
            # Draft 0 has 3 deliberate faults:
            # 1) unmapped instrument 'unregistered_washer_arm'
            # 2) inverted cyclic edges n0 -> n1 -> n0
            # 3) missing Bernstein RAW edge between n1 (writes plate:P1) and n2 (reads plate:P1)
            return {
                "dag_id": "llm_draft_buggy",
                "capacities": {"incubator": 1, "washer": 1, "plate_reader": 1},
                "nodes": [
                    {
                        "node_id": "n0",
                        "op": "incubate",
                        "instrument": "incubator",
                        "duration_s": 600.0,
                        "reads_resources": ["plate:P1"],
                        "writes_resources": ["plate:P1"],
                    },
                    {
                        "node_id": "n1",
                        "op": "wash",
                        "instrument": "unregistered_washer_arm",
                        "duration_s": 120.0,
                        "reads_resources": ["plate:P1"],
                        "writes_resources": ["plate:P1"],
                    },
                    {
                        "node_id": "n2",
                        "op": "plate_read",
                        "instrument": "plate_reader",
                        "duration_s": 60.0,
                        "reads_resources": ["plate:P1"],
                        "writes_resources": [],
                    },
                ],
                "edges": [
                    {"src": "n0", "dst": "n1", "hazard": "RAW", "max_lag_s": 90.0},
                    {"src": "n1", "dst": "n0", "hazard": "EXPLICIT"},
                ],
            }
        # Simulate stalled LLM returning previous payload so deterministic CEGAR repair kicks in,
        # or LLM utilizing feedback on subsequent step
        assert prev_payload is not None
        return dict(prev_payload)

    compiler = WorkcellLLMProtocolCompiler(backend=CallableSOPClient(faulty_then_repaired_llm))
    res = compiler.compile(
        "Incubate plate P1 for 10 min; within 90s wash P1 for 2 min; read P1 for 1 min.",
        capacities={"incubator": 1, "washer": 1, "plate_reader": 1},
        max_repairs=3,
    )
    assert res.verified
    assert res.cegar_iterations >= 2
    assert calls[1] is not None
    assert "[RULE:VALID_MACHINE_CAPABILITY]" in calls[1]
    assert "[CYCLE]" in calls[1]
    assert res.dag is not None
    assert res.dag.node_map()["n1"].instrument == "washer"


def test_formal_verifier_catches_cycle_bernstein_race_and_dbm_negative_cycle() -> None:
    verifier = FormalTemporalDAGVerifier()

    # 1. Cycle rejection
    cyclic_dag = ProtocolPrecedenceDAG(
        dag_id="cyclic",
        nodes=(
            DAGNode("a", "prep", "liquid_handler", 10.0),
            DAGNode("b", "wash", "washer", 10.0),
        ),
        edges=(DAGEdge("a", "b"), DAGEdge("b", "a")),
        capacities={"liquid_handler": 1, "washer": 1},
    )
    with pytest.raises(CyclicProtocolDAGError):
        cyclic_dag.topological_order()
    rep_cyc = verifier.verify(cyclic_dag)
    assert not rep_cyc.verified
    assert rep_cyc.cycle_witness is not None

    # 2. Bernstein race rejection (two unordered writes to vessel:V1) vs RAR acceptance
    racy_dag = ProtocolPrecedenceDAG(
        dag_id="racy",
        nodes=(
            DAGNode("u", "add", "liquid_handler", 15.0, writes_resources=("vessel:V1",)),
            DAGNode("v", "heat", "incubator", 30.0, reads_resources=("vessel:V1",), writes_resources=("vessel:V1",)),
        ),
        edges=(),
        capacities={"liquid_handler": 1, "incubator": 1},
    )
    rep_race = verifier.verify(racy_dag)
    assert not rep_race.verified
    assert not rep_race.race_free
    assert len(rep_race.bernstein_races) == 1
    assert rep_race.bernstein_races[0]["resource"] == "vessel:V1"

    # RAR (shared immutable stock read) commutes safely without edge
    rar_dag = ProtocolPrecedenceDAG(
        dag_id="rar_safe",
        nodes=(
            DAGNode("u", "aliquot_1", "liquid_handler", 15.0, reads_resources=("reagent:PBS",), writes_resources=("plate:P1",)),
            DAGNode("v", "aliquot_2", "liquid_handler", 15.0, reads_resources=("reagent:PBS",), writes_resources=("plate:P2",)),
        ),
        edges=(),
        capacities={"liquid_handler": 2},
    )
    assert verifier.verify(rar_dag).verified

    # 3. DBM feasible right-shift witness: u (dur 60s) -> v (release 300s) with max_lag_s=30s
    # Forces t_start(u) >= 300 - 30 - 60 = 210s!
    shift_dag = ProtocolPrecedenceDAG(
        dag_id="dbm_right_shift",
        nodes=(
            DAGNode("u", "incubate", "incubator", 60.0, writes_resources=("plate:P1",)),
            DAGNode("v", "wash", "washer", 30.0, reads_resources=("plate:P1",), release_s=300.0),
        ),
        edges=(DAGEdge("u", "v", hazard="RAW", resource="plate:P1", max_lag_s=30.0),),
        capacities={"incubator": 1, "washer": 1},
    )
    rep_shift = verifier.verify(shift_dag)
    assert rep_shift.verified
    assert rep_shift.schedule_witness is not None
    assert rep_shift.schedule_witness.start_times_s["u"] == pytest.approx(210.0)
    assert rep_shift.schedule_witness.start_times_s["v"] == pytest.approx(300.0)

    # 4. DBM infeasible diamond deadline -> minimal negative-cycle certificate
    # Branch u -> m -> w requires w >= u_end + 400s, while u -> w requires w <= u_end + 120s!
    infeasible_dbm_dag = ProtocolPrecedenceDAG(
        dag_id="dbm_diamond_conflict",
        nodes=(
            DAGNode("u", "incubate", "incubator", 100.0, writes_resources=("plate:P1",)),
            DAGNode("m", "equilibrate", "incubator", 400.0, reads_resources=("plate:P1",), writes_resources=("reagent:buf",)),
            DAGNode("w", "wash", "washer", 60.0, reads_resources=("plate:P1", "reagent:buf")),
        ),
        edges=(
            DAGEdge("u", "m", hazard="RAW", resource="plate:P1"),
            DAGEdge("m", "w", hazard="RAW", resource="reagent:buf"),
            DAGEdge("u", "w", hazard="TEMPORAL", max_lag_s=120.0),
        ),
        capacities={"incubator": 2, "washer": 1},
    )
    rep_inf = verifier.verify(infeasible_dbm_dag)
    assert not rep_inf.verified
    assert not rep_inf.dbm_feasible
    assert rep_inf.deadline_cycle_certificate is not None
    assert rep_inf.deadline_cycle_certificate.verify_self()
    assert rep_inf.deadline_cycle_certificate.total_cycle_weight_s == pytest.approx(-280.0)


def test_cli_entrypoints(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    rc_demo = main(["demo"])
    assert rc_demo == 0
    out_demo = json.loads(capsys.readouterr().out)
    assert out_demo["xdl_demo"]["verified"] is True
    assert out_demo["sop_demo"]["verified"] is True

    sop_file = tmp_path / "sop.txt"
    sop_file.write_text(
        "Incubate plate P1 at 37C for 20 min; within at most 60s after incubation, wash P1 on plate washer for 2 min.",
        encoding="utf-8",
    )
    rc_sop = main(["sop", str(sop_file)])
    assert rc_sop == 0
    out_sop = json.loads(capsys.readouterr().out)
    assert out_sop["verified"] is True
