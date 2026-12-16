# Lean 4 `FuzzyDBM` Slack-Preserving Workcell Schedule IR & Protocol Transpiler

## Motivation: Preventing Premature Defuzzification in L5 Workcell Scheduling

Wet-lab natural-language standard operating procedures (WLP) and automated chemical synthesis programs (Chemputer XDL) carry intentional **epistemic and chemical flexibility** that crisp single-point schedulers destroy:

1. **Lost Scheduling Slack (Artificial Contention Deadlocks)**:
   In WLP `protocol_106.txt` (*Pierce Silver Stain Kit*), lines 14–15 specify:
   > *"Incubate gel in Stain Working Solution for 30 minutes. Note: Gel may be incubated in Stain Working Solution for as short as 5 minutes or as long as overnight without affecting stain performance."*
   
   Prematurely collapsing this duration to a crisp point `1800 s` (`30 min`) discards a **`57,300 s` (`~15.9 h`) chemically invariant holding window**. When a shared liquid handler (`pool 0`, `capacity = 1`) is busy executing a background plate batch around `t = 1875 s`, a crisp schedule violates the downstream `20 s` developer quench deadline and declares a false deadlock, whereas preserving the trapezoidal envelope `⟨300, 1800, 1800, 57600⟩ s` allows `FuzzyDBM` to stretch the stain hold cleanly inside its certified `0`-cut chemical support.

2. **Hidden Tail Overruns (`Π = 1, N < 1`) & Open-Loop Sensor Blindness**:
   - Causal adverbs such as `"Quickly"` (`⟨0, 5, 15, 30⟩ s`) vs `"Immediately"` (`⟨0, 0, 5, 15⟩ s`) against a `20 s` quench deadline satisfy `1`-cut core feasibility (`15 s ≤ 20 s`, `Π = 1`) while failing `0`-cut worst-case necessity (`30 s > 20 s`, `N < 1`). `FuzzyDBM` detects the tail hazard and automatically narrows the handoff contract to its verified `1`-cut core `[5, 15] s`.
   - Open-world phenomenological observations (*"incubate until protein bands appear (2-3 minutes)"*) carry a live sensor watchpoint requirement (`requiredSensor = some "gel_tray_camera_rgb"`), blocking blind open-loop compilation on uninstrumented workcells.

---

## Architecture & Mathematical Model

### 1. Outward-Rounded Permille `α`-Cuts (`lean/LabShiftLean.lean`)

All durations, timestamps, and lags are represented in exact integer seconds (`Int`) without floating-point arithmetic. A trapezoidal fuzzy quantity $\tilde{q} = \langle a, b, c, d \rangle$ ($a \le b \le c \le d$) defines:
- **`1`-cut core** ($\alpha = 1000\text{‰}$): $\text{Core}(\tilde{q}) = [b, c]$, with canonical defuzzified midpoint $q^* = \lfloor (b + c) / 2 \rfloor$.
- **`0`-cut support** ($\alpha = 0\text{‰}$): $\text{Supp}(\tilde{q}) = [a, d]$, the full chemical validity or worst-case physical drift envelope.
- **Conservative permille $\alpha$-cut** ($\alpha \in \{0, \dots, 1000\}$):
  $$[\tilde{q}]_\alpha = \left[\, a + \left\lfloor \frac{(b - a)\min(\alpha, 1000)}{1000} \right\rfloor,\; d - \left\lfloor \frac{(d - c)\min(\alpha, 1000)}{1000} \right\rfloor \,\right]$$

### 2. Four-Valued Possibilistic Schedule Classifier (`verifyFuzzyWorkcellSchedule`)

| Verdict | Possibilistic Semantics | L5 Workcell Action |
| :--- | :--- | :--- |
| `.necessarilyFeasible` | $N(\text{Feasible}) = 1,\; \Pi(\text{Feasible}) = 1$ | Passes full `0`-cut `FuzzyDBM` verification while preserving `preservedFuzzySlackS` seconds of holding slack. |
| `.coreFeasibleNeedsNarrowing` | $\Pi(\text{Feasible}) = 1,\; N(\text{Feasible}) < 1$ | `0`-cut tail violates a quench lag, jitter deadline, or lane handoff; automatically clamps intervals to the `1`-cut core and re-verifies `0`-cut soundness. |
| `.epistemicSensorRequired` | Modal sensor guard undischarged | Blocks open-loop execution until the required live sensor (e.g., `gel_tray_camera_rgb`) or `humanWatchpoint` is enabled. |
| `.infeasible` | $\Pi(\text{Feasible}) = 0$ | Even the `1`-cut core violates precedence, deadline, quench window, or instrument mutual exclusion. |

### 3. Machine-Checked Soundness Theorems (`0` incomplete proofs, `0` custom postulates)

All theorems are kernel-checked in Lean `v4.36.0` inside `lean/LabShiftLean.lean`:
- **`alphaCut_antitone`**: Proves $0 \le \alpha_1 \le \alpha_2 \implies [\tilde{q}]_{\alpha_2} \subseteq [\tilde{q}]_{\alpha_1}$ for every well-formed `FuzzyVal`.
- **`core_schedule_valid_in_support`**: Proves that any schedule targeting `1`-cut core durations (`isCoreTargetedSchedule`) lies inside the `0`-cut chemical validity support envelope (`isWithinChemicalSupportEnvelope`).
- **`support_feasible_implies_alpha_feasible`**: Proves monotonicity of `checkFuzzyScheduleAtAlpha` from `α = 0‰` to all `α ∈ [0, 1000]`.
- **`fuzzy_quench_deadline_sound`**: Proves that whenever `checkFuzzyScheduleAtAlpha α ops edges = none`, no concrete actuation lag realization $\delta \in [\text{lagS}]_\alpha$ can exceed `maxQuenchLagS`, and the scheduled handoff gap satisfies `succ.startS - pred.scheduledEndS ≤ maxQuenchLagS`.
- **`preserved_slack_nonneg` & `preserved_slack_pos_of_wide_op`**: Proves `0 ≤ preservedFuzzySlackS ops` for all well-formed fuzzy operations and strict positivity whenever at least one operation has `suppLo < suppHi`.
- **`coreFeasibleNarrowing_implies_narrowed_verified` & `undischarged_sensor_blocks_fuzzy_schedule`**: Proves auto-narrowing soundness and the epistemic sensor firewall.

---

## WLP & Chemputer XDL -> `.lean` Protocol Transpiler (`src/labshift/fuzzy_lean_ir.py`)

`src/labshift/fuzzy_lean_ir.py` provides a pure-stdlib, strictly typed (`mypy` & `ruff` clean) transpiler and verifier mirror:

```python
from labshift.fuzzy_lean_ir import (
    FuzzyWorkcellCaps,
    build_wlp106_silver_stain_protocol,
    transpile_wlp_to_lean,
    transpile_xdl_to_lean,
    verify_lean_module_with_lake,
)

# 1. Canonical WLP-106 Pierce Silver Stain assay (preserves 57,534 s of holding slack)
wlp106 = build_wlp106_silver_stain_protocol()
assert wlp106.verification.verdict == "necessarilyFeasible"
assert wlp106.preserved_slack_s == 57_534

# 2. Full WLP-103 Chlorella Genomic DNA Extraction (with ~brieflyDry meet (10-15 min) & ~overnight)
wlp103 = transpile_wlp_to_lean("data/open_benchmarks/raw/wlp/protocol_103.txt")
assert wlp103.verification.verdict == "necessarilyFeasible"
assert wlp103.metadata["contextual_meets_count"] >= 1

# 3. Multi-vessel Chemputer XDL synthesis with <Blueprint> & parallel queue='A'/'B'/'C' expansion
xdl_4a = transpile_xdl_to_lean("data/workcell_logs/zenodo_15080399/XDL_1_4a_Synthesis.xdl")
assert xdl_4a.verification.verdict == "necessarilyFeasible"
assert {"Freebase", "SeparateEvaporate", "RedAmination"} <= set(xdl_4a.metadata["invoked_blueprints"])

# 4. Optional Lean 4.36.0 kernel verification of the emitted .lean DSL module
report = verify_lean_module_with_lake(wlp106.lean_module_source)
if report.lake_available:
    assert report.ok
```
