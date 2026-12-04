# Modular Workcell, Chemputer XDL & Event-Stream Operation-Log Pipeline

`labshift.operation_log_pipeline` ingests real public laboratory workcell, fluidic synthesis, self-driving lab (SDL), and beamline event-stream operation logs, computes empirical hardware telemetry, and compiles multi-run logs directly into `labshift` `Instance` and `Schedule` objects for benchmarking `greedy`, `greedy_repair`, `lns`, and `cpsat`.

## Supported Public Log Formats & Provenance

| Format | Ecosystem / Source | Public Dataset / Repository | SPDX License |
| :--- | :--- | :--- | :--- |
| **Format A** (`chemputer_xdl`) | Cronin Group Modular Chemputer XDL + Hardware Topology Graph JSON | [`10.5281/zenodo.15080399`](https://doi.org/10.5281/zenodo.15080399) (`Graph_*.json`, `XDL_1_4a_Synthesis.xdl`, `XDL_2_5ax_Synthesis.xdl`) | `CC-BY-4.0` |
| **Format B** (`sdl_serial_log`) | Self-Driving Lab Gantry & Multi-Channel Syringe-Pump Serial Logs | [`10.5281/zenodo.16901298`](https://doi.org/10.5281/zenodo.16901298) (`Experiment_Data.zip` -> `LOG_Campaign1.txt`, `LOG_Campaign2.txt`) | `CC-BY-4.0` |
| **Format C** (`wei_alabos`) | Argonne WEI & Berkeley/Ceder A-Lab OS Workflow Execution Logs | [`AD-SDL/wei`](https://github.com/AD-SDL/wei) / [`CederGroupHub/alabos`](https://github.com/CederGroupHub/alabos) | `MIT` |
| **Format D** (`bluesky_event_stream`) | Brookhaven National Laboratory `Bluesky` `RunEngine` Event-Model Streams | [`bluesky/bluesky`](https://github.com/bluesky/bluesky) (`start` -> `descriptor` -> `event` -> `stop` JSONL) | `BSD-3-Clause` |

## Key Capabilities

1. **Chemputer Hardware Topology & Resilient XDL Lowering (`parse_chemputer_graph`, `parse_chemputer_xdl`)**:
   - Extracts `ChemputerValve`, `ChemputerPump`, `ChemputerReactor`, `ChemputerSeparator`, `R300Rotovap`, `C815FlashChromatographySystem`, and `ChemputerNMR` nodes with IP `address` metadata and directed fluidic `links`/`edges`, computing shortest fluidic hop distances via BFS to populate `Instance.transit_matrix`.
   - Expands `<Blueprint>` macros (`<Freebase>`, `<RedAmination>`, `<SeparateEvaporate>`, `<ThreadAndCap>`), `<Repeat>` blocks, and `<Parameters>`, resolving molar reagent `concentration` (`mol/L`) and `amount` (`mmol / eq`) into fluidic dispense volumes (`mL`).
   - Resiliently repairs the real upstream `<Reagnet>` XML tag typo in `XDL_2_5ax_Synthesis.xdl` and `XDL_2_5bx_Synthesis.xdl` while recording `reagent_tag_typos_repaired` in log metadata.

2. **Empirical SDL Gantry & Multi-Channel Syringe-Pump Stroke Reconstruction (`parse_sdl_serial_log`)**:
   - Parses `DD-MM-YYYY HH:MM:SS - INFO - ...` serial traces across `RUN r x c` campaign jobs, controller/axis gantry moves (`@M1`, `$E1,Y130000`, `$E2,Z-113300`), and `EmStat` potentiostat assays (`Deposition`, `Impedance`, `LPR`).
   - Matches concurrent multi-syringe `Starting withdrawal/infusion/mixing of X mL at Y mL/min` commands against `Withdrawal/Infusion/Mixing finished` acknowledgments ordered by expected physical stroke completion `start_s + 60 * X / Y`, reconstructing per-channel occupancy and inter-operation wait lags.

3. **WEI / A-Lab OS & Bluesky `RunEngine` Streams (`parse_wei_alabos_log`, `parse_bluesky_event_stream`)**:
   - Parses YAML/JSON step execution histories (`module`/`device`, `action`, `start_time`, `end_time`, `status`) with zero external dependencies (stdlib YAML fallback when `PyYAML` is absent).
   - Reconstructs `Bluesky` `start` -> `descriptor` -> `event` / `event_page` -> `stop` JSONL documents into paired `bluesky_motor_move` (`is_robot_active=True`) and `bluesky_acquisition` intervals.

4. **Telemetry & `labshift` Compiler (`summarize_operation_log`, `to_labshift_instance`)**:
   - Computes union machine occupancy (`machine_occupancy_s`), peak concurrency, utilization, empirical duration quantiles (`mean_s`, `p50_s`, `p95_s` per `op_class`), inter-step queue wait distributions, `max_wait_s` deadline violations, and merged `robot_active_duty_cycle`.
   - Compiles single or multi-log campaigns into valid `labshift` `Instance` problems and empirical `Schedule` traces (`build_empirical_schedule_trace`).

## CLI Usage

```bash
# Fetch and SHA-256 verify Zenodo 15080399 & 16901298 into gitignored data/workcell_logs/
python scripts/fetch_workcell_logs.py --benchmark

# Parse, summarize, compile, and benchmark via module CLI
python -m labshift.operation_log_pipeline \
  --input tests/fixtures/workcell_logs/XDL_1_4a_Synthesis.xdl \
          tests/fixtures/workcell_logs/XDL_2_5ax_Synthesis.xdl \
  --graph tests/fixtures/workcell_logs/chemputer_graph_excerpt.json \
  --time-quantum-s 60 \
  --benchmark
```

## Empirical Benchmark Snapshot (Zenodo `15080399` & `16901298`)

- **Chemputer Synthesis Pair (`XDL_1_4a` + `XDL_2_5ax` on `Graph_3_Full_Platform`, 1-min quantum)**:
  `XDL_1_4a` expands to `88` operations (`robot_active_duty_cycle = 0.087`); `XDL_2_5ax` expands to `22` operations (`robot_active_duty_cycle = 0.006`, `1` `<Reagnet>` typo repaired). `lns` reaches the proven `2,567`-min lower bound (`0.0%` optimality gap).
- **SDL Alloy Thin-Film Campaign (`LOG_Campaign1.txt`, 1-sec quantum)**:
  Extracts `37` jobs and `2,436` hardware intervals (`robot_active_duty_cycle = 0.517`). Across an 8-run slice (`sdl_zenodo_16901298_campaign1_8runs`), `lns` reduces makespan from `10,779 s` (`greedy`) to `8,896 s` (`-17.5%`) and mean flow time from `8,375.4 s` to `4,987.6 s` (`-40.4%`).
