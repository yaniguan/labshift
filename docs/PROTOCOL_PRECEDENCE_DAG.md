# Multi-Instrument Workcell & XDL Protocol Precedence DAGs (`labshift.protocol_dag`)

`labshift.protocol_dag` extends `labshift` beyond sequential single-plate job chains to arbitrary fork-join **Protocol Precedence DAGs** (`autolab-protocol-dag/v1`) with LLM non-standard SOP compilation, deterministic machine/hygiene rules, and formal Difference-Bound Matrix (DBM) verification.

## Architecture Overview

```mermaid
flowchart LR
    XDL["Multi-Vessel XDL\n(<Async>, <Transfer>, <Repeat>)"] --> Builder["ProtocolPrecedenceDAG\n(RAW/WAR/WAW + Transitive Reduction)"]
    WEI["Argonne WEI Workflow\n(flowdef + modules)"] --> Builder
    SOP["Non-Standard Bench SOP"] --> LLM["WorkcellLLMProtocolCompiler\n(OpenAI/Gemini/Anthropic + Offline)"]
    LLM --> Verifier["FormalTemporalDAGVerifier\n(Rules + Rank + Bernstein + DBM)"]
    Verifier -->|"Counterexample\n(CEGAR Repair)"| LLM
    Builder --> Verifier
    Verifier -->|"Verified Witness"| Sched["schedule_protocol_dag\n(labshift Scheduler & Checker)"]
    Verifier -->|"Negative Cycle"| Cert["DeadlineCycleCertificate\n(sum w_i < 0)"]
```

## Core Capabilities

### 1. Fork-Join Workcell & XDL Precedence DAGs (`ProtocolPrecedenceDAG`)
- **Chemputer XDL Compiler (`ProtocolPrecedenceDAG.from_xdl`)**:
  - Compiles `<Async pid="...">` / `<Await pid="..."/>` asynchronous reactor preparation branches, `<Transfer from_vessel="A" to_vessel="B">` join nodes, `<Separate>` liquid-liquid extraction phase splits, and `<Repeat repeats="N">` deterministic loop unrolling.
  - Resiliently parses real upstream Chemputer `<Reagnet>` tag typos and optional hardware topology graphs (`Graph_*.json` nodes and fluidic port links).
- **Bernstein Hazard Synthesis & Transitive Reduction**:
  - Synthesizes exact `RAW`, `WAR`, and `WAW` edges over vessels, plates, reagents, and fluidic ports while allowing read-only (`RAR`) reagent reservoirs to commute in parallel.
  - Applies lag-preserving transitive reduction (`transitive_reduction()`) that prunes redundant multi-hop edges without ever dropping tighter `min_lag_s` or finite `max_lag_s` upper-bound edges.
  - Computes exact infinite-capacity critical-path lower bounds (`critical_path_s`), parallel wavefronts (`depth_layers()`), and `parallel_speedup`.

### 2. Non-Standard SOP Compiler & CEGAR Loop (`WorkcellLLMProtocolCompiler`)
- **Pluggable Structured-JSON Backends**:
  - Stdlib HTTPS clients for OpenAI-compatible (`OpenAICompatibleSOPClient`), Gemini (`GeminiSOPClient`), and Anthropic (`AnthropicSOPClient`) endpoints enforcing `WORKCELL_SOP_JSON_SCHEMA`, plus `OfflineWorkcellSOPBackend`. HTTP LLM backends have no default model: pass `model=...` (or `--model`) or set the `LLM_MODEL` environment variable.
- **Natural-Language Scheduling Idioms & Vague-Duration Gate**:
  - Parses parallel fork markers (`"meanwhile"`, `"in parallel"`, `"concurrently"`), retroactive clauses (`"Read P1 ... after incubating P1 ..."`), bounded repeats (`"3x"`), and deadline windows (`"Within at most 120s after incubation ends..."` $\to$ `max_lag_s=120.0`).
  - **Fail-Closed Ambiguity Rejection**: Refuses to hallucinate durations for vague SOP phrases such as `"incubate for a while"`, `"briefly"`, or `"a splash of buffer"`.
- **CEGAR Verifier-Feedback Self-Repair**:
  - Feeds `FormalTemporalDAGVerifier` counterexamples (`VALID_MACHINE_CAPABILITY`, `CYCLE`, `BERNSTEIN_RACE`) back into the compiler for bounded structural self-repair.

### 3. Deterministic Rules & Formal DBM Verifier (`FormalTemporalDAGVerifier`)
Encodes all temporal scheduling bounds over start timestamps $t(u)$ and reference origin $t(z) = 0$ as difference constraints $d(b) - d(a) \le w(a, b)$:

| Physical Constraint | Inequality | DBM Directed Edge | Weight $w$ |
| :--- | :--- | :--- | :--- |
| Release time | $t(u) \ge r_u$ | $u \to z$ | $-r_u$ |
| Hard deadline | $t(u) + \text{dur}(u) \le D_u$ | $z \to u$ | $D_u - \text{dur}(u)$ |
| Precedence + min lag / transit | $t(v) \ge t(u) + \text{dur}(u) + L_{\min}(u,v)$ | $v \to u$ | $-(\text{dur}(u) + L_{\min}(u,v))$ |
| Perishability / max lag | $t(v) \le t(u) + \text{dur}(u) + L_{\max}(u,v)$ | $u \to v$ | $\text{dur}(u) + L_{\max}(u,v)$ |

Solving shortest paths to $z$ via Bellman-Ford yields either:
1. **`TemporalScheduleWitness`**: Exact component-wise earliest feasible start times $t^*(u) = -d(u)$ (automatically right-shifting upstream operations to satisfy tight `max_lag_s` handoffs) and machine-checked potentials $d(b) - d(a) \le w(a, b)$, or
2. **`DeadlineCycleCertificate`**: A minimal closed negative-weight cycle $(v_0, v_1, \dots, v_k = v_0)$ with $\sum_{i=0}^{k-1} w_i < 0$, proving temporal infeasibility independently of solver heuristics.

## CLI Usage

```bash
python -m labshift.protocol_dag demo
python -m labshift.protocol_dag sop "Incubate plate P1 at 37C for 30 min; meanwhile equilibrate wash buffer on heater H1 for 10 min. Within at most 120s after incubation ends, transfer P1 to plate washer W1 for 3 min."
python -m labshift.protocol_dag xdl path/to/synthesis.xdl --hardware-graph path/to/Graph_1.json
python -m labshift.protocol_dag wei path/to/wei_workflow.json
python -m labshift.protocol_dag instance benchmarks/small_00.json
```
