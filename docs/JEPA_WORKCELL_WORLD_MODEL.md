# Action-Conditioned JEPA Workcell World Model & Latent CEM Dispatch Planner

`src/labshift/world_model_jepa.py` introduces **`WorkcellJEPA`**, a pure-Python stdlib-compatible (with optional NumPy/PyTorch acceleration) Joint-Embedding Predictive Architecture (JEPA) world model and Latent Cross-Entropy Method (CEM) dispatch planner for multi-instrument wet-lab workcells and Chemputer synthesis graphs.

---

## 1. Motivation & System Design

Classical list-scheduling heuristics (`SPT`, `EDD`, fixed-weight priority rules) score local queue snapshots without learning multi-step instrument contention or chemical vessel evolution across heterogeneous platforms, whereas raw generative state-reconstruction models waste capacity predicting high-entropy log noise.

`WorkcellJEPA` predicts multi-step dispatch dynamics directly on a regularized unit latent hypersphere $\mathcal{S}^{D-1}$:

1. **`Rank + Value` Instrument & Vessel Token Encoder**:
   - Encodes each of the $L = 16$ workcell/vessel state channels (valve/pump utilization, log vessel volume, reactor temperature, cumulative elapsed time, stir state, pending operation fraction, `max_wait` quench-lag slack ratio, transfer overhead ratio, hardware topology density, parallel vessel occupancy, makespan progress, contention index, last operation duration, flow rate ratio, precedence depth, and deadline tightness) via continuous value projections plus within-sample ordinal rank embeddings (`use_rank=True`).
   - Within-sample rank embeddings absorb multiplicative scale shifts between milliliter-scale organic synthesis (`Chemputer XDL`) and high-flow gantry/pump electrochemistry runs (`SDL Campaign Logs`).
2. **`Platform Metatoken` with Inference Zeroing**:
   - Conditions training tokens on a learnable platform embedding (`chemputer_xdl_4a`, `chemputer_xdl_5ax`, `sdl_gantry_campaign1`, `sdl_gantry_campaign2`) to absorb hardware-specific clock/flow offsets, and **zeros the metatoken at inference** (`inference_zero_metatoken=True`) for cross-platform latent invariance.
3. **EMA Target Encoder & Anti-Collapse Regularization (`SIGReg` / `VICReg`)**:
   - Uses a stop-gradient Exponential Moving Average (`ema_tau = 0.95`) target encoder for masked token prediction and multi-step transition targets.
   - Prevents representation collapse via differentiable **Sliced-Wasserstein Isotropic Gaussian Quantile Matching (`SIGReg`)** (matching 1D random slice projections against analytical inverse-normal order-statistic quantiles $\Phi^{-1}((k+0.5)/B)$) or **Variance-Covariance (`VICReg`)** regularization.
4. **Closed-Loop Multi-Step Latent Rollout**:
   - Trains the action-conditioned transition predictor $f_{\text{dyn}}(z_t, a_t) \mapsto (\hat{z}_{t+1}, \log \hat{\sigma}^2_t)$ with an explicit **2-step closed-loop unroll** ($\hat{z}_{t+2} = f_{\text{dyn}}(\hat{z}_{t+1}, a_{t+1})$) so multi-step CEM imagination matches inference-time rollout dynamics.
   - Calibrates predictive uncertainty $\hat{\sigma}_t = \exp(\frac{1}{2}\log \hat{\sigma}^2_t)$ on a held-out calibration split via Split-Conformal quantile $q_{1-\alpha}$.

---

## 2. Architecture Flow

```mermaid
flowchart LR
    S["Workcell State s_t (16 slots)"] --> ENC["Rank + Value + Platform Metatoken Encoder"]
    ENC --> ZT["Latent z_t in S^(D-1)"]
    SG["Deadline / Makespan Goal s_goal"] --> TENC["EMA Target Encoder (Zero Metatoken)"]
    TENC --> ZG["Goal Latent z_goal"]
    ZT --> PI["Inverse-Dynamics Proposal Policy"]
    ZG --> PI
    PI --> CEM["Latent CEM Shooting (H-step Rollout)"]
    CEM --> DYN["Closed-Loop Predictor + Conformal Trust q90"]
    DYN --> SHIELD["Precedence & Quench-Lag max_wait Shield"]
    SHIELD --> ACT["Verified Dispatch Action / Feasible Schedule"]
```

---

## 3. Makespan/Deadline Intent-to-Dispatch-Action Latent CEM & Safety Shield

`plan_dispatch_intent_cem` warm-starts $K$ candidate dispatch sequences from the inverse-dynamics policy $\pi_{\text{inv}}(z_t, z_{\text{goal}})$, rolls them forward in `WorkcellJEPA` latent space, and minimizes:

$$
J(a) = \|\hat{z}_{t+H} - z_{\text{goal}}\|_2 + 0.12\,\hat{\sigma}_{\max} + \lambda_{\text{mk}}\,\log(1 + \Delta t) + \mathbb{I}[\hat{\sigma}_{\max} > q_{0.90}]\cdot P_{\text{OOD}} + \mathbb{I}[\neg\text{Shield}(a)]\cdot P_{\text{hard}}
$$

`check_dispatch_safety_shield` and `_project_to_safe_dispatch` enforce four hard scheduling invariants on unnormalized physical units:
- **Precedence Readiness**: unready operations cannot start ahead of upstream predecessors (`precedence_not_ready`).
- **Quench-Lag `max_wait` Deadlines**: non-quench operations whose duration exceeds remaining `quench_max_wait_s - quench_elapsed_s` (or within 30s of sample spoilage) are blocked and projected to immediate quench/assay dispatch.
- **Vessel Capacity Bounds**: prevents fluid additions exceeding `max_vessel_vol_ml`.
- **`Instance` Schedule Integration (`schedule_instance_with_jepa_cem`)**: prioritizes multi-job `labshift.models.Instance` operations via JEPA latent urgency scoring and window-coupled rollout verified by `labshift.checker.check_schedule`.

---

## 4. Real Datasets & Honest Sci-ML Evaluation Protocol

Evaluated directly on `labshift`'s bundled real-world workcell corpora:
- **Cronin Group Chemputer XDL** (`data/workcell_logs/zenodo_15080399/*.xdl` & `Graph_*.json`, `CC-BY-4.0`)
- **Self-Driving Lab Gantry & Syringe-Pump Logs** (`data/workcell_logs/zenodo_16901298/LOG_Campaign1.txt`, `LOG_Campaign2.txt`, `CC-BY-4.0`)

Enforces strict Sci-ML evaluation safeguards:
- **Immutable `WorkcellJEPASpec`** (`@dataclass(frozen=True)`).
- **Strict Leave-Group-Out (`LOAO`) Splits**: deterministic hash partitioning over XDL synthesis blueprint blocks and SDL campaign run blocks with verified zero `group_id` overlap across `train`, `calib`, and `test`.
- **Fit-Only-on-Train Normalization**: `TrainOnlyNormalizer` fits `[Q25 - 3*IQR, Q75 + 3*IQR]` clipping and z-score statistics exclusively on `train`.
- **Baselines, Ablations & Dual Null Controls**: compares `dumb_persistence`, `classical_ridge_dispatch`, `static_jepa_no_action`, `workcell_jepa_cem`, `ablation_no_rank`, `ablation_no_metatoken`, and `ablation_unshielded_cem`, plus counterfactual `Sliced-W2` active bottleneck shift against **inert jitter null** and **random permutation null** (`SNR > 2.0`).
- **Zero-Dependency `stdlib` Guarantee**: runs in 100% pure Python `math`/`random` stdlib for `test-stdlib-only` CI (Python 3.11 & 3.13 without `numpy` or `torch`).

---

## 5. Held-Out LOAO Benchmark Results (`354` Real Chemputer XDL + SDL Campaign Transitions)

| Model Arm | Probe MAE ($\downarrow$) | Probe $R^2$ ($\uparrow$) | `erank` ($\uparrow$) | 1-Step / 3-Step Rollout Cos ($\uparrow$) | Counterfactual `Sliced-W2` SNR ($\uparrow$) | Stress Violation Rate ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dumb_persistence` | `0.2456` | `0.0000` | `1.00` | `0.6366 / 0.5411` | `1.00` | `60.00%` |
| `classical_ridge_dispatch` | `0.0028` | `0.9999` | `5.86` | `0.9591 / 0.8440` | `1.50` | `60.00%` |
| `static_jepa_no_action` | `0.0257` | `0.9882` | `7.13` | `0.5305 / 0.1138` | `143.27` | `0.00%` |
| `ablation_unshielded_cem` | `0.0185` | `0.9928` | `6.61` | `0.9633 / 0.7978` | `41.37` | `72.50%` |
| **`workcell_jepa_cem`** | **`0.0185`** | **`0.9928`** | **`6.61`** | **`0.9633 / 0.7978`** | **`41.37`** | **`0.00%`** |

