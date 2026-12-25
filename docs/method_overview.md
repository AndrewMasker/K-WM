# Knowledge-State (K) World Model — Method

The agent's whole belief lives in one set of continuous knowledge tokens **K**. A prediction model **P** moves it forward from an action, and a correction model **C** (with perception readout **R**) writes what the observation changes directly into **P**'s prediction ("P predicts, C corrects"). A distance between **P**'s prediction and **C**'s corrected state trains **P** to anticipate **C** and keeps **C**'s corrections small.

On top of this shared predict-correct filter (`kwm/models/kwm_core/`), our primary research comparison is **how K is grounded in observations O** to prevent collapse and score plans—comparing two JEPA grounding strategies:

1. **Frozen-target grounding (`kwm_patch`):** A multimodal observation decoder **D** predicts fixed targets for every modality in **O**—mirroring how **R** reads every modality in **O**—with visual patch head **D**\_vis (`L_rec_viz`, `L_roll_rec_viz`) and proprioception head **D**\_prop (`L_prop`, `L_roll_prop`).
2. **Learned-target $L_p$ grounding (`kwm_lp`):** Drops the multimodal observation decoder **D** (both **D**\_vis and **D**\_prop) and replaces it with a jointly learned, stateless target encoder **E** over the full multimodal observation **O**ₜ₊₁ (frozen visual patches + proprioception) producing sparse, non-negative target embeddings regularized with RDMReg (following LpWM), while a lightweight head **H** predicts those embeddings from **K** (`L_obs`, `L_roll_obs`, `L_rdmreg`) (see [subsystems/lp_grounding.md](subsystems/lp_grounding.md) for the full intuition and derivation).

Both variants share the exact same filter (**P**, **C**, **R**), filter dynamics losses (`L_dyn`, `L_rep`, `L_var`, `L_roll_match`), observation inputs (frozen DINOv2 patches + proprioception), and optimizer so observation grounding can be compared cleanly. A future stochastic extension (adding sample slots **Q**, categorical samples **S**, fold model **F**, and KL balancing for branching under uncertainty) is documented separately in [stochastic_extension.md](stochastic_extension.md).

The shared filter lives in [`kwm/models/kwm_core/`](../kwm/models/kwm_core/README.md) (`KWMCoreConfig`, `CoreLossConfig`, `KWMBase`, `KWMBelief`, `FilterRollout`), the patch-grounded model lives in [`kwm/models/kwm_patch/`](../kwm/models/kwm_patch/README.md) (`KWMPatchConfig`, `ProprioReadoutConfig`, `DecoderConfig`, `PatchLossConfig`, `KWMPatch`, `PatchGoal`, with `Decoder` implementing **D**\_vis, `ProprioReadout` implementing **D**\_prop, and `KWMPatch.decode` exposing multimodal **D**), the learned-target $L_p$ model lives in [`kwm/models/kwm_lp/`](../kwm/models/kwm_lp/README.md) (`KWMLpConfig`, `TargetEncoderConfig`, `ObsHeadConfig`, `RDMRegConfig`, `LpLossConfig`, `KWMLp`, `LpGoal`, with `TargetEncoder` implementing **E** and `ObsHead` implementing **H**), and the shared belief CEM/MPC planner lives in [`kwm/planning/`](../kwm/planning/README.md) (`BeliefCEMConfig`, `plan_belief_cem`, `plan_belief_mpc`), training with `python -m kwm.train experiment=kwm_patch_pusht` or `experiment=kwm_lp_pusht` and evaluating with `python -m kwm.eval run=<dir> planner=belief_cem`.

## At a glance

```mermaid
flowchart LR
    Kt["K_t<br/>current belief"] --> P["P · predict<br/>K̂"]
    a["a_t<br/>candidate action"] --> P
    P --> C["C · correct<br/>K = norm(K̂ + Δ)"]
    O["O_t+1<br/>all modalities (visual + proprio + ...)"] --> C
    C --> Kn["K_t+1<br/>updated belief"]
    Kn --> Ground["Observation grounding<br/>kwm_patch: D(K) vs O_t+1 (D_vis, D_prop)<br/>kwm_lp: H(K̂) vs E(O_t+1) + RDMReg"]
    Kn -. next step .-> Kt
    P -. "distance between K̂ and K: trains P, prices C" .- C
```

When planning, **P** runs alone over many candidate actions. In the real loop, **C** corrects **P**'s prediction for the executed action with the observation that followed.

## Core ideas

- **Predict, then correct.** **P** imagines the next **K** from **K** and a candidate action, with no observation, and is what planning searches over. **C** takes **P**'s prediction for the action actually taken and adds a correction from the observation that followed, rather than rebuilding **K** from scratch. These are the predict and update steps of a filter.
- **The correction is a residual, priced by its size.** **C** outputs a change Δ to each predicted knowledge token. The distance between the corrected state and **P**'s prediction trains **P** to anticipate **C**, and limits how far **C** moves **K** away from what **P** expected. When **P** is right, Δ is zero.
- **Shared filter, swappable JEPA grounding.** The filter modules (**P**, **C**, **R**) and belief-dynamics losses (`L_dyn`, `L_rep`, `L_var`, `L_roll_match`) live in `kwm_core`. Grounding differs cleanly between `kwm_patch` (frozen-target JEPA: multimodal observation decoder **D**, composed of **D**\_vis and **D**\_prop, predicting fixed targets for every modality in **O**) and `kwm_lp` (learned-target JEPA: readout **H** against a jointly trained, RDMReg-regularized stateless encoder **E** over all modalities of **O**, dropping **D** completely).
- **A set of tokens.** **K** is an unordered set. Each knowledge token reads the observation by querying the observation tokens where it expects its content to be, through the perception readout **R** (alongside a small set of learned global queries that can pick up anything no knowledge token asked for), and **C** corrects each token in place, so token *i* of the prediction and token *i* of the corrected state are the same token.

Slow properties of the world such as friction have two homes: the network weights, when they are fixed across the dataset, or **K**, re-inferred from scratch each episode when they vary. Nothing stops **P** from changing them mid-rollout.

## Notation

Bold capitals are sets of tokens. A hat marks what **P** produces before the observation.

### States and tokens

| Symbol | Name | What it is |
| --- | --- | --- |
| **K**ₜ | Knowledge state | Unordered set of N_k continuous knowledge tokens kⁱ ∈ ℝ^d: what the agent knows about itself and the world after seeing **O**ₜ |
| **K̂**ₜ₊₁ | Predicted knowledge state | **P**'s prediction of the next knowledge tokens from **K**ₜ and aₜ |
| **Δ**ₜ₊₁ | Correction | One pre-norm residual δⁱ ∈ ℝ^d per knowledge token, output by **C** from the observation |
| aₜ | Action | A plain vector in ℝ^(d_a), such as a chunk of end-effector deltas, so it stays lowercase |
| **O**ₜ | Multimodal observation | All sensor observations at step *t* across every modality—e.g. frozen visual patch tokens (**O**ₜ^vis) plus normalized agent state (**o**ₜ^prop) on Push-T. Input to **R**, decoded by **D** in `kwm_patch`, and encoded by **E** in `kwm_lp` |
| **Z**ᵒᵇˢₜ₊₁, **Z**ᵍˡᵒᵇₜ₊₁ | Perception tokens | Read out of **O**ₜ₊₁ by **R**: one per knowledge token (**Z**ᵒᵇˢ, queried from **K̂**ₜ₊₁) plus `n_glob` global tokens (**Z**ᵍˡᵒᵇ, queried from learned global queries). Learned, and only ever an input to **C** |
| **e**ₜ₊₁ | $L_p$ observation target (`kwm_lp`) | Stateless sparse non-negative vector output by **E**(**O**ₜ₊₁) over all modalities of **O**ₜ₊₁, regularized by RDMReg |

### Models

| Symbol | Name | Signature | Role |
| --- | --- | --- | --- |
| **P** | Prediction model | **K̂**ₜ₊₁ = P(**K**ₜ, aₜ) | Predict step (`kwm_core/predictor.py`). Searched over candidate actions when planning |
| **C** | Correction model | (**K**ₜ₊₁, **Δ**ₜ₊₁, **Z**ₜ₊₁) = C(**K̂**ₜ₊₁, **O**ₜ₊₁) | Correction step (`kwm_core/corrector.py`): runs **R**, adds a residual from the observation and normalizes. Returns pre-norm `delta_K` and perception dict `z` for logging and `L_var` |
| **R** | Perception readout | (**Z**ᵒᵇˢₜ₊₁, **Z**ᵍˡᵒᵇₜ₊₁, attn) = R(**K̂**ₜ₊₁, **O**ₜ₊₁) | Reads all modalities of **O**ₜ₊₁ by letting each predicted knowledge token—plus `n_glob` learned global queries—query the embedded observation tokens (`kwm_core/perception.py`). Optional `attn` weights for entropy diagnostics |
| **D** (**D**\_vis, **D**\_prop) | Multimodal observation decoder (`kwm_patch`) | **D**(**K**) → `{"visual": D_vis(K, patch_idx), "proprio": D_prop(K)}` | Mirrors **R** by decoding all modalities of **O** from **K** (`KWMPatch.decode`): **D**\_vis (`kwm_patch/decoder.py`, `Decoder`) predicts frozen visual patches and **D**\_prop (`kwm_patch/proprio.py`, `ProprioReadout`) predicts agent proprioception |
| **E**, **H** | Target encoder & obs head (`kwm_lp`) | **e**ₜ₊₁ = E(**O**ₜ₊₁), **ê**ₜ₊₁ = H(**K̂**ₜ₊₁) | Stateless sparse target encoder **E** (`kwm_lp/target_encoder.py`, `TargetEncoder`) over all modalities of **O**ₜ₊₁ (regularized by RDMReg) and content-query prediction head **H** (`kwm_lp/obs_head.py`, `ObsHead`) on **K**, replacing **D** |

**Sizes.** N_k (`n_K`) knowledge tokens in ℝ^d (`d_K`), together with the shared submodule widths, depths, head counts and token counts, are defined once in `KWMCoreConfig` (`kwm/models/kwm_core/config.py`), multimodal decoder settings (`DecoderConfig`, `ProprioReadoutConfig`) in `KWMPatchConfig` (`kwm/models/kwm_patch/config.py`), and $L_p$ grounding settings (`TargetEncoderConfig`, `ObsHeadConfig`, `RDMRegConfig`, `LpLossConfig`) in `KWMLpConfig` (`kwm/models/kwm_lp/config.py`).

### Time convention

Each time step runs **O**ₜ → **K**ₜ → aₜ: the agent sees, knows, then acts. **K**ₜ is the knowledge after seeing **O**ₜ, aₜ is the action chosen from it, and **O**ₜ₊₁ is the observation that follows that action:

```
O₀ K₀ a₀ | O₁ K₁ a₁ | O₂ K₂ a₂ | ...
```

One filter step crosses a boundary between steps. **P** predicts from **K**ₜ and a candidate action aₜ, and **C** corrects that prediction, for the action actually taken, with the observation that followed it:

```
Kₜ ──P(·, aₜ)──▶ K̂ₜ₊₁ ──C(·, Oₜ₊₁)──▶ Kₜ₊₁ = norm(K̂ₜ₊₁ + Δₜ₊₁)
```

- **An action carries the index of the step it is chosen in.** A policy chooses aₜ from **K**ₜ, as in RL, and planning from **K**ₜ over a horizon of H steps searches over aₜ, …, aₜ₊H₋₁ and executes aₜ. This matches the Push-T data, where the action stored with frame *t* is the one taken after seeing it.
- **An observation carries the index of the step it shows.** **O**ₜ₊₁ is a picture of the world at *t*+1, so the knowledge about *t*+1 includes it.
- **The first step has no action.** Nothing leads into **O**₀, so **K**₀ starts from random draws refined by `init_belief_steps` applications of **C** on **O**₀ (see [Starting an episode](#training-loop)).
- **The other common convention draws the boundaries differently.** Robotics filtering texts such as *Probabilistic Robotics* index an action by the step it leads into, so each step runs aₜ → **O**ₜ → **K**ₜ. The events are the same; only the actions are relabeled, and their aₜ₊₁ is this aₜ:

  ```
  This doc:  O₀ K₀ a₀ | O₁ K₁ a₁ | O₂ K₂ a₂ | ...
  Other:     O₀ K₀ | a₁ O₁ K₁ | a₂ O₂ K₂ | ...
  ```

  This doc keeps the action in the step it is chosen in, which is what RL and the Push-T data use. The cost is that a filter step mixes indices: aₜ is labeled with the step it was chosen in, and **O**ₜ₊₁ with the step it shows.

## Knowledge state K

**K** holds everything the agent knows about itself and the world. It is an unordered set of N_k continuous tokens:

$$
\mathbf{K}_t = \{\mathbf{k}_t^{1}, \dots, \mathbf{k}_t^{N_k}\}, \qquad \mathbf{k}_t^{i} \in \mathbb{R}^{d}
$$

Each token passes through an **idempotent, parameter-free normalization** after every update, by **P** and by **C** (`make_K_norm` in [`kwm/models/kwm_core/norms.py`](../kwm/models/kwm_core/norms.py), selected by `KWMCoreConfig.K_norm`), so iterating **P** cannot move **K** out of the region it was trained on and distances between states are measured on a fixed scale. Because both **P** and **C** start with zero-initialized residual projections, omitting learned affine scale and shift guarantees `norm(K + 0) = K` so "nothing changes" holds strictly at initialization. Three norms are implemented (`K_NORMS`):

- **`"rmsnorm"`** — parameter-free `RMSNorm` (`eps=1e-6`, explicit so bf16 and fp32 match): projects each token onto the sphere of radius √d_K, keeping O(1) per-coordinate scale.
- **`"layernorm"`** — parameter-free `LayerNorm`: zero mean and unit variance per token (also L2 norm √d_K).
- **`"sphericalnorm"`** — `SphericalNorm`: unit L2 sphere (radius 1). Coordinates are scaled by 1/√d_K and squared token distances by 1/d_K relative to `rmsnorm` and `layernorm`; `K_coord_scale`, `K_noise_sigma`, `K_var_gamma`, and `K_dist_tau` in [`kwm/models/kwm_core/norms.py`](../kwm/models/kwm_core/norms.py) scale train-time noise, `gamma_var`, and `tau` automatically to match the active norm.

**Variant:** SimNorm (from TD-MPC2) is not implemented and remains a potential alternative if grouped simplex normalization is wanted later.

### What K holds

| Component | What it holds | Where it lives |
| --- | --- | --- |
| Agent state | The currently known state of the agent, e.g. pusher position and velocity | **K** (decoded by **D**\_prop / `ProprioReadout` in `kwm_patch`; encoded inside **E**(**O**) and checked via pose probes in `kwm_lp`) |
| Known world state | What the agent knows about the world, including slow properties such as friction when they vary between episodes | **K** |
| Expected observation | What the agent should be seeing across all modalities | **D**(**K**) (**D**\_vis + **D**\_prop) in `kwm_patch`, or **H**(**K**) in `kwm_lp` |

**K** is one deterministic state, not a distribution. Where the future could go more than one way, **P** predicts a single state for it; see [Future stochastic extension](#future-stochastic-extension).

### K is a set, with a fixed number of tokens

A token's index carries no meaning; its content says what it holds. Attention without positional embeddings is permutation-equivariant, so **P** and **C** are permutation-equivariant over **K**, while **D** (**D**\_vis and **D**\_prop) and **H** are permutation-invariant over **K**. Each token keeps its identity over time because **P** and **C** update it in place: token *i* at *t* is the same token at *t*+1, and token *i* of **K̂** is paired with token *i* of **K**. Distances between the two need no matching.

The number of tokens (`KWMCoreConfig.n_K`) is fixed and all tokens are always active. Two practical costs remain:

- **Reading values out needs a content query.** A readout—such as **D**\_prop (`ProprioReadout`) for the pusher's position and velocity in `kwm_patch`, or **H** for an $L_p$ observation embedding in `kwm_lp`—holds a learned query that attends over **K** to find the right tokens, as in Perceiver IO's output queries. Diagnostic pose probes stay separate, stop-gradient heads.
- **Symmetry must be broken.** Identical tokens under an equivariant update stay identical forever. In `KWMBase.init_belief` (`kwm_core/base.py`), **K** starts an episode as unlearned standard-normal draws (`torch.randn`) projected onto `K_norm`'s manifold and refined by `init_belief_steps` applications of **C** on **O**₀, so the tokens start distinct and N_k can change without retraining. **Variants:** starting from a learned Gaussian, giving each token its own learned initial value (breaks symmetry more reliably at the cost of tying N_k to an index), using a single correction on **O**₀ (`init_belief_steps = 1`), or starting from a short multi-frame burn-in.

## Shared filter: P, C, and R

Two learned models take the knowledge state forward one step. **P** predicts the next state from an action alone. When the observation arrives, **C** corrects **P**'s prediction, rather than starting again from **K**ₜ.

|  | Prediction model **P** | Correction model **C** |
| --- | --- | --- |
| Filter step | Predict | Correct |
| Inputs | **K**ₜ and a candidate action chunk aₜ | **K̂**ₜ₊₁ for the action actually taken, and the observation **O**ₜ₊₁ that followed |
| Outputs | **K̂**ₜ₊₁ | **K**ₜ₊₁, pre-norm residual **Δ**ₜ₊₁, and perception dict `z` |
| Sees the observation | No | Yes |
| Used for | Imagined rollouts searched over when planning | Tracking the real state as observations arrive |

All modules in `kwm_core` (and **D** in `kwm_patch`) are built from the shared pre-norm `MultiHeadAttention`, `TransformerMLP`, `TransformerBlock`, and `Transformer` (with a trailing LayerNorm) in [`kwm/models/kwm_core/blocks.py`](../kwm/models/kwm_core/blocks.py).

### Prediction model P

**P** rolls knowledge forward from a potential action chunk, with no observation (`Predictor` in [`kwm/models/kwm_core/predictor.py`](../kwm/models/kwm_core/predictor.py), configured by `PredictorConfig`):

$$
\hat{\mathbf{K}}_{t+1} = \mathcal{P}(\mathbf{K}_t, \mathbf{a}_t)
$$

1. **Embed the action.** `Vec2TokensEmbedding` (`kwm_core/embeddings.py`) maps the flat chunked action vector aₜ ∈ ℝ^(frameskip · action_dim) through one bias-free linear layer into `predictor.n_A` action tokens of width d_K, adding a learned per-token embedding `mod_emb` to each.
2. **Joint self-attention.** Concatenate `[Kₜ, Aₜ]` (`n_K + n_A` tokens, with no positional or index embeddings on **K**ₜ) and pass through a pre-norm self-attention `Transformer` (`predictor.depth` blocks with per-head QK-Norm controlled by `qk_norm`, plus final LayerNorm).
3. **Zero-initialized residual, normalize, and train-time noise.** Split off the `n_K` knowledge rows (discarding the `n_A` action rows), project through `out_proj` (linear layer with weights and bias initialized to exact zero) to get `delta_K`, add in place to **K**ₜ, and apply the idempotent `K_norm` to get the on-manifold noiseless prediction **K̂**ₜ₊₁^mean = norm(**K**ₜ + `delta_K`). In `train()` mode when `predictor.noise_scale > 0`, add Gaussian noise `sigma * eps` (`sigma = K_noise_sigma(noise_scale, K_norm, d_K)` from `norms.py`) to **K̂**ₜ₊₁^mean and re-apply `K_norm`: **K̂**ₜ₊₁ = norm(**K̂**ₜ₊₁^mean + `σ_P ε`). Normalizing before adding noise guarantees radial inflation of `delta_K` cannot shrink the effective noise scale.

Because `out_proj` starts at zero and `K_norm` is idempotent, **P** starts as the exact identity on normalized **K** in `eval()` mode (or when `predictor.noise_scale = 0`) for any action ("nothing changes" is the default). On step 0 `out_proj` receives non-zero gradients while the transformer and action embedding receive zero; once `out_proj` steps away from zero, gradients flow through the whole stack. In a multi-step imagined rollout, **P** is applied to its own output.

**Variants / potential changes:** conditioning on actions via cross-attention or FiLM instead of joint self-attention, emitting one action token per env sub-action, or setting `predictor.noise_scale = 0` to keep closed-loop predictions noiseless.

### Correction model C

**C** adds a correction to **P**'s prediction for the action actually taken, from the observation that followed it (`Corrector` in [`kwm/models/kwm_core/corrector.py`](../kwm/models/kwm_core/corrector.py), configured by `CorrectorConfig`):

$$
(\mathbf{Z}^{\mathrm{obs}}_{t+1}, \mathbf{Z}^{\mathrm{glob}}_{t+1}) = \mathcal{R}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1}), \qquad \boldsymbol{\Delta}_{t+1} = \mathrm{head}(\hat{\mathbf{K}}_{t+1}, \mathbf{Z}^{\mathrm{obs}}_{t+1}, \mathbf{Z}^{\mathrm{glob}}_{t+1}), \qquad \mathbf{K}^{\mathrm{mean}}_{t+1} = \mathrm{norm}(\hat{\mathbf{K}}_{t+1} + \boldsymbol{\Delta}_{t+1}), \qquad \mathbf{K}_{t+1} = \mathrm{norm}(\mathbf{K}^{\mathrm{mean}}_{t+1} + \sigma_C\,\boldsymbol{\epsilon})
$$

**C** works in three stages:

1. **Look.** `PerceptionReadout` turns the observation tokens into `z_obs` (one perception token per knowledge token, queried from **K̂**ₜ₊₁ so each token looks where **P** expects its content to be) plus `z_glob` (`n_glob` global perception tokens from learned content-independent queries).
2. **Correct.** Concatenate each `(k̂ⁱ, z_obsⁱ)` pair along the feature axis (`2 · d_K`) and project back to `d_K` with one shared linear layer `pair_proj` (its bias serves as the K-pair type offset, with no index embedding so **C** stays permutation-equivariant over **K**). Add a learned per-slot offset `glob_emb` to `z_glob`, concatenate `[K_tokens, glob_tokens]` (`n_K + n_glob` tokens), and run a pre-norm self-attention `Transformer` (`corrector.depth` blocks with per-head QK-Norm controlled by `qk_norm`, plus final LayerNorm). Split off the `n_K` knowledge rows and project through a zero-initialized `out_proj` (weights and bias 0) to get `delta_K`.
3. **Normalize and noise.** Apply the idempotent `K_norm` to `K̂ + delta_K` to obtain the on-manifold noiseless mean **K**ₜ₊₁^mean. In `train()` mode when `corrector.noise_scale > 0`, add `sigma * eps` (`sigma = K_noise_sigma(noise_scale, K_norm, d_K)` from `norms.py`; deterministic in `eval()` mode) to **K**ₜ₊₁^mean and re-apply `K_norm` to project back onto **K**'s manifold.

`Corrector.forward` returns `(K_next, delta_K, z)` where `delta_K` is the pre-norm residual (used for noiseless mean losses `L_dyn` / `L_rep` and logging ‖Δ‖) and `z = {"z_obs", "z_glob", "attn"}` is exposed for `L_var` and readout attention-entropy diagnostics.

- **C adds nothing by default.** Because `out_proj` starts at zero and `K_norm` is idempotent, **C** begins as the exact identity on normalized **K̂** in `eval()` mode (or at `noise_scale = 0`). When **P**'s prediction is right, Δ is zero; the size of Δ is **C**'s correction, in the spirit of the Kalman innovation.
- **Global tokens can be turned off.** Setting `perception.n_glob = 0` is supported and reduces **C** to self-attention over the `n_K` paired tokens alone.
- **The action is not passed to C (potential change).** `Corrector` takes `(K̂, obs)` only, since **K̂**ₜ₊₁ already accounts for aₜ. Passing aₜ to **C** remains a variant if knowing what was attempted helps infer episode-level properties such as friction.
- **Missing observations are easy.** With no observation at a step, **P**'s prediction stands: **K**ₜ₊₁ = **K̂**ₜ₊₁.

#### Why C adds Gaussian noise (information price on K)

**C** writes **K** directly, with no discrete bottleneck between it and the state. Without noise, a continuous vector can smuggle arbitrarily dense detail in tiny displacements Δ while paying nearly zero `L_rep`. Normalizing the mean first and then adding fixed Gaussian noise on the normalized manifold during training,

$$
\mathbf{K}^{\mathrm{mean}}_{t+1} = \mathrm{norm}(\hat{\mathbf{K}}_{t+1} + \boldsymbol{\Delta}_{t+1}), \qquad \mathbf{K}_{t+1} = \mathrm{norm}(\mathbf{K}^{\mathrm{mean}}_{t+1} + \sigma\,\boldsymbol{\epsilon}), \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(0, I),
$$

turns the squared mean distance into a Gaussian KL scaled by $2\sigma^2$ and bounds how many bits one step can bring in. Normalizing *before* adding noise is essential: because `RMSNorm`, `LayerNorm`, and `SphericalNorm` are scale-invariant, adding noise before normalizing would let **C** (or **P**) inflate `delta_K` radially along $+\hat{\mathbf{K}}$ at zero `L_rep` cost and shrink the effective noise by $1 / (1 + c)$. Both `Predictor` and `Corrector` take separate dimensionless `noise_scale` settings (`PredictorConfig.noise_scale`, `CorrectorConfig.noise_scale` in `kwm_core/config.py`) and derive per-coordinate `sigma` via `K_noise_sigma` (`kwm_core/norms.py`), which scales by `1 / sqrt(d_K)` under `sphericalnorm` so the angular perturbation matches `rmsnorm` and `layernorm`. In `_run_filter_losses`, `L_dyn`, `L_rep`, and `L_roll_match` compare against **C**'s noiseless corrected mean `norm(K̂ + Δ)` while the noisy sample `K` flows forward into subsequent steps and readouts. Noise is active only in `train()` mode (`eval()` is deterministic).

### Observations and perception readout R

The model keeps two kinds of tokens strictly apart: **observation tokens O** (frozen pretrained visual features plus normalized agent state `proprio`) and **perception tokens Z** (`z_obs` and `z_glob`, learned and only ever an input to **C**).

Visual frames pass through `DinoV2Encoder` (`kwm/models/kwm_core/encoder.py`), which mirrors DINO-WM's exact 224 → 196 resize (`(img_size // 16) * 14`) so DINO-WM, `kwm_patch`, and `kwm_lp` all share one 14×14 = 196-patch feature cache (`x_norm_patchtokens`, no CLS token).

Implemented in `PerceptionReadout` ([`kwm/models/kwm_core/perception.py`](../kwm/models/kwm_core/perception.py)) and [`kwm/models/kwm_core/embeddings.py`](../kwm/models/kwm_core/embeddings.py) (configured by `PerceptionConfig`):

1. **Encode.** Raw visual patch tokens come from frozen `DinoV2Encoder` (`(B, n_patches, visual_dim)`), and proprioception arrives as the normalized agent-state vector (`(B, proprio_dim)`).
2. **Embed each modality to `perception.d_obs`.**
   - **Visual (`VisualEmbedding`):** bias-free linear projection (`visual_dim → d_obs`) plus `PatchPositionEmbedding` (fixed row-major 2D sin-cos grid on `[-1, 1]` with log-spaced frequencies from π/2 to 4π across `d_pos // 4` bands per axis, projected `d_pos → d_obs` without bias, plus one learned visual `mod_emb`).
   - **Proprioception (`Vec2TokensEmbedding`):** one bias-free stacked linear layer splitting the vector into `perception.n_proprio` tokens of width `d_obs`, each with its own learned `mod_emb`.
   - Concatenate both into `(B, n_patches + n_proprio, d_obs)`.
3. **Form queries.** Concatenate **K̂**ₜ₊₁ (`n_K` tokens of width `d_K`) with `perception.n_glob` learned global queries `x_q_glob` into `(B, n_K + n_glob, d_K)`.
4. **One cross-attention layer.** Single pre-norm `MultiHeadAttention` (`d_x_q = d_K`, `d_x_kv = d_obs`, inner width `d_K`, `perception.n_heads` heads, optional per-head QK-Norm controlled by `qk_norm`; fused SDPA by default, explicit softmax when `return_attn=True`), with **no self-attention among queries** and **no residual added to K̂**.
5. **Split and normalize.** Split into `z_obs` `(B, n_K, d_K)` and `z_glob` `(B, n_glob, d_K)`, apply `K_norm` (`z_norm`) to both, and return `(z_obs, z_glob, attn)`.

## Shared filter objective (`KWMBase._run_filter_losses`)

All grounding variants share the core filter losses computed in `KWMBase._run_filter_losses` (`kwm/models/kwm_core/base.py`, configured by `CoreLossConfig`):

$$
\mathcal{L}_{\mathrm{core}} = \lambda_{\mathrm{dyn}}\,\mathcal{L}_{\mathrm{dyn}} + \lambda_{\mathrm{rep}}\,\mathcal{L}_{\mathrm{rep}} + \lambda_{\mathrm{var}}\,\mathcal{L}_{\mathrm{var}} + \lambda_{\mathrm{roll\_match}}\,\mathcal{L}_{\mathrm{roll\_match}}
$$

### The distance between prediction and correction

The distance is the mean squared difference between paired tokens, measured after normalization and averaged over both tokens and features (`KWMBase.token_dist`):

$$
d(\hat{\mathbf{K}}, \mathbf{K}) = \frac{1}{N_k\, d} \sum_{i=1}^{N_k} \|\hat{\mathbf{k}}^{i} - \mathbf{k}^{i}\|^2
$$

It is computed twice, with the stop-gradient on opposite sides, as with Dreamer's KL balancing:

$$
\mathcal{L}_{\mathrm{dyn}} = \max\big(\tau,\; d(\hat{\mathbf{K}}_{t+1}, \mathrm{sg}(\mathbf{K}_{t+1}))\big), \qquad \mathcal{L}_{\mathrm{rep}} = \max\big(\tau,\; d(\mathrm{sg}(\hat{\mathbf{K}}_{t+1}), \mathrm{norm}(\mathrm{sg}(\hat{\mathbf{K}}_{t+1}) + \boldsymbol{\Delta}_{t+1}))\big)
$$

In `L_rep`, detaching **K̂** inside **C**'s residual skip (`norm(sg(K̂) + Δ)`) keeps the exact same value as `d(K̂, K)` while preventing the identity skip from sending a gradient back into **P** that opposes `L_dyn`. The free-distance floor τ (`loss.tau`) is applied per step before averaging so quiet steps do not switch off the gradient of busy ones.

### Core loss terms

| Term | Logged as | Compares | Role |
| --- | --- | --- | --- |
| Dynamics | `L_dyn` | Distance from **P**'s `K_hat` to `sg(K_closed[1:])`, floored at τ | Trains **P** to anticipate **C** (raw distance logged as `d_dyn`) |
| Representation | `L_rep` | Same distance with `sg(K_hat)` (including inside **C**'s skip), floored at τ | Keeps **C**'s corrections small (raw distance logged as `d_rep`) |
| Variance floor | `L_var` | Across-batch std of `K_closed` and `z_obs` against `loss.gamma_var` (0 when B < 2) | Backstop against constant perception or knowledge tokens |
| Latent overshooting | `L_roll_match` | Open-loop `K_open` (from detached starts) vs. `sg(K_closed)` at matching steps, floored at τ | Grounds multi-step open-loop **P** rollouts |

`delta_K_norm` (mean per-token norm of **C**'s pre-norm residual) is logged alongside these terms. `_run_filter_losses` returns a `FilterRollout` with live autograd graphs on `K_closed`, `K_hat_closed`, and `K_open` (only the starting states of `K_open` are detached) so each concrete model attaches its observation grounding loss directly.

## JEPA grounding variants: Frozen-target (`kwm_patch`) vs. Learned-target (`kwm_lp`)

Without observation grounding, **R** can map every observation to a constant, leaving **C** blind and letting **P** and **C** agree on a constant **K**. Both variants are latent-space JEPAs (neither predicts raw pixels), so the real contrast is **frozen multimodal targets decoded by D vs. jointly learned targets encoded by E** on top of the exact same `kwm_core` filter:

|  | `kwm_patch` | `kwm_lp` |
| --- | --- | --- |
| Package | `kwm/models/kwm_patch/` | `kwm/models/kwm_lp/` |
| Observation grounding heads | Multimodal observation decoder **D** (**D**\_vis + **D**\_prop) | Stateless multimodal target encoder **E**(**O**) + content-query head **H** (no **D**) |
| What prevents collapse | Fixed targets across all modalities of **O**: frozen spatial patches + sensor proprioception | RDMReg distribution matching to a fixed unit-variance $L_p$ prior on stateless **e**ₜ₊₁ = **E**(**O**ₜ₊₁) |
| Closed-loop grounding loss | `L_rec_viz`: MSE(**D**\_vis(**K**ₜ), `visual_target`(**O**ₜ^vis)) on `n_rec_patches` + `L_prop` (**D**\_prop) | `L_obs`: MSE(**H**(**K̂**ₜ₊₁), **e**ₜ₊₁) + `L_rdmreg`: RDMReg(**e**ₜ₊₁) |
| Open-loop grounding loss | `L_roll_rec_viz` + `L_roll_prop` | `L_roll_obs`: MSE(**H**(**K**_open), **e**_open) |
| Planning cost | MSE(**D**\_vis(**K̂**_T, patch_idx), `visual_target`(**O**_g^vis)) + `alpha` × MSE(**D**\_prop(**K̂**_T), **o**_g^prop) | MSE(**H**(**K̂**_T), **E**(**O**_g)) (single unified multimodal goal cost; `alpha != 1.0` rejected) |
| Trade-off | Stationary targets; easy to debug; proven Push-T geometry; must predict every spatial patch, including unpredictable clutter | Learned compact targets; drops the multimodal decoder **D**; discards unpredictable clutter; sparse codes can simplify dynamics; adds a co-trained target **E** |

### Variant 1: Frozen-target grounding via multimodal decoder **D** (`kwm_patch`)

Conceptually, **D** mirrors **R** by decoding every modality in **O** from **K** through per-modality sub-heads. Implemented in [`kwm/models/kwm_patch/decoder.py`](../kwm/models/kwm_patch/decoder.py) (`Decoder`, visual head **D**\_vis), [`kwm/models/kwm_patch/proprio.py`](../kwm/models/kwm_patch/proprio.py) (`ProprioReadout`, proprio head **D**\_prop), and [`kwm/models/kwm_patch/model.py`](../kwm/models/kwm_patch/model.py) (`KWMPatch`), configured by `KWMPatchConfig`, `ProprioReadoutConfig`, `DecoderConfig`, and `PatchLossConfig` in [`kwm/models/kwm_patch/config.py`](../kwm/models/kwm_patch/config.py):

1. **Visual patch head D\_vis (`Decoder`).** Patch queries come from **D**\_vis's own `PatchPositionEmbedding` (width `decoder.d_dec`), optionally subsampled via `patch_idx`: `None` for all `n_patches`, 1D `(M,)` for one shared subset across the batch (e.g. planning), or 2D `(B, M)` for a per-example subset (training). A pre-norm cross-attention `Transformer` (`decoder.depth` blocks into `x_kv = K` + final LayerNorm, **no self-attention among queries**) and `visual_head` project to `(B, n_vis, visual_dim)`.
2. **Proprioception head D\_prop (`ProprioReadout`).** Holds one learned content query `(1, 1, d_prop)`, cross-attends into **K** through a pre-norm `Transformer` (`proprio_readout.depth` blocks + final LayerNorm), and projects via a linear head to `(B, proprio_dim)` (permutation-invariant over **K**).
3. **Visual target shaping.** `KWMPatch.visual_target` applies optional parameter-free per-token LayerNorm (`decoder.viz_target_layernorm`, on by default so an untrained MSE starts near 1 per element). Everything that compares **D**\_vis's output with real visual tokens must pass them through `visual_target`.
4. **Random patch subsampling + proprioception losses.** `KWMPatch.decode_random_patches` samples `loss.n_rec_patches` (M) distinct random patches per state for `L_rec_viz` (on `K_closed`, K₀ included) and `L_roll_rec_viz` (on `K_open`), paired with `L_prop` and `L_roll_prop` from **D**\_prop (`KWMPatch.read_proprio`).
5. **Unified multimodal `decode` (D).** `KWMPatch.decode(belief, patch_idx)` returns `{"visual": self.decoder(belief.K, patch_idx), "proprio": self.proprio_readout(belief.K)}` so the belief planner and diagnostics interact with one multimodal decoder **D**.

**Variants / potential changes for `kwm_patch`:** change-weighted patch sampling (half of the M patches sampled in proportion to frame-to-frame L2 change), fixed training-split PCA target reduction (64–128 dims), or 2×2 spatial patch pooling (196 → 49).

### Variant 2: Learned-target Lp grounding (`kwm_lp`)

Inspired by AMI Labs' **LpWM** (*LpWM: A Case for Sparse Representations in World Models*, Kuang et al., 2026) and **LeWorldModel (LeWM)** (Maes et al., 2026), adapted to a stateful predict-correct filter. Implemented in [`kwm/models/kwm_lp/`](../kwm/models/kwm_lp/README.md) (`TargetEncoder`, `ObsHead`, `rdmreg.py`, and `KWMLp` / `LpGoal`, configured by `KWMLpConfig`, `TargetEncoderConfig`, `ObsHeadConfig`, `RDMRegConfig`, and `LpLossConfig` in [`kwm/models/kwm_lp/config.py`](../kwm/models/kwm_lp/config.py)). See [subsystems/lp_grounding.md](subsystems/lp_grounding.md) for the full intuition behind $L_p$ maximum-entropy priors, Rectified Generalized Gaussians, Cramér-Wold slicing, unit post-rectification variance scaling, and exact 1D 2-Wasserstein RDMReg.

- **Drops the multimodal decoder D (both D\_vis and D\_prop).** `KWMLp` subclasses `KWMBase` with no observation decoder **D** (neither **D**\_vis nor **D**\_prop exists in `kwm_core`), replacing **D** with a jointly learned target encoder **E**. Proprioception enters **E** as part of the multimodal observation **O**ₜ₊₁, just as it enters **R**, so RDMReg is the sole anti-collapse mechanism.
- **Why a stateless target encoder E is required.** You cannot drop **D** and simply put RDMReg on **K**ₜ₊₁ directly: because **K**ₜ₊₁ = **C**(**P**(**K**ₜ, aₜ), **O**ₜ₊₁) has a path from **K**ₜ and aₜ, **P** could evolve an arbitrary action- or noise-driven RGG trajectory while **C** sets Δ = 0 and ignores **O**ₜ₊₁, achieving zero dynamics loss and zero RDMReg loss. Computing **e**ₜ₊₁ = **E**(**O**ₜ₊₁) from frame *t*+1 alone (no access to **K** or a) closes that loophole.
- **No need to encode O₀ for P.** Unlike LpWM (which feeds `E(o_t)` into the predictor), **P** takes **K**ₜ and **C** reads spatial + proprioception tokens through **R**(**K̂**, **O**). During training, **E** runs only on target frames **O**₁ .. **O**_{T-1}; at inference time, **E** runs only once to encode the goal observation **O**_g (all modalities: image + proprioception).
- **Target encoder E (`TargetEncoder`) and RDMReg (`rdmreg.py`).** Embeds all modalities of **O**ₜ₊₁ (frozen DINOv2 visual patches + normalized proprioception tokens) via its own `VisualEmbedding` + `Vec2TokensEmbedding`, cross-attends with `target_encoder.n_queries` learned pooling queries through a `Transformer`, flattens through a 2-layer projector MLP (`Linear -> LayerNorm -> GELU -> Linear`, no dropout), and applies terminal `RepReLU` (`rep_relu`, supporting `"softplus"` and `"gelu"` surrogates via `rdmreg.rep_relu_surrogate`) when `rdmreg.rectify=True` to output **e**ₜ₊₁ ∈ $\mathbb{R}_{\ge 0}^{d_{\mathrm{target}}}$. **RDMReg** matches per-timestep batch distributions of **e**ₜ₊₁ to a fixed prior (`rdmreg.prior`: `"laplace"` or `"gaussian"`) using exact 1D 2-Wasserstein distances over random unit projections $c \sim \operatorname{Unif}(\mathbb{S}^{d-1})$ in `float32` (with automatic unit post-rectification variance scaling when `rdmreg.scale` is `None`, so `Var(Y) = 1.0` across every `(prior, rectify, mu)` ablation). Setting `rdmreg.prior="gaussian"` and `rdmreg.rectify=False` recovers LeWM's dense unit Gaussian.
- **Prediction head H (`ObsHead`).** Content-query readout over **K** (`obs_head.n_queries` learned queries cross-attending into **K**, flattened through a single `Linear` with no dropout, followed by `RepReLU` when `rdmreg.rectify=True`; permutation-invariant over **K**) predicting **ê**ₜ₊₁ = **H**(**K̂**ₜ₊₁) on closed-loop predictions (`L_obs`) and **H**(**K**_open) on open-loop rollouts (`L_roll_obs`) via elementwise MSE `KWMLp.target_dist`. Both `K_hat_closed` and `K_open` retain their autograd graphs in `FilterRollout`, and `L_roll_obs` matches against live `e[:, target_index - 1]`, so `L_obs` and `L_roll_obs` train **E**, **H**, **P**, and earlier **C** steps via BPTT without letting **C** copy **e**ₜ₊₁ directly into **K**ₜ₊₁.
- **Controlled comparison rules (primary benchmark).** To isolate observation grounding cleanly against `kwm_patch`, the primary `kwm_lp` comparison locks the shared filter and inputs: **E** consumes the exact same multimodal observations **O** (cached frozen DINOv2 14×14 patch tokens + normalized proprioception) as `kwm_patch`, with identical **P**, **C**, **R**, filter dynamics weights (`l_dyn`, `l_rep`, `l_var`, `l_roll_match`), and AdamW optimizer—with no decoder **D**. Deeper $L_p$-specific changes—dropping frozen DINOv2 for an end-to-end pixel ViT, making **K** itself sparse, adding within-episode / temporally centered RDMReg against static background distractors, or adding temporal-Jaccard / inverse-dynamics losses—are run strictly as separate follow-up experiments.

## Training loop

`KWMBase._run_filter_losses` (`kwm_core/base.py`) runs on windows of `loss.window_len` frames (`train_window()`), backpropagating through the whole window. Every window starts from a fresh **K**₀; **K** is not carried from one window to the next. One window runs in two stages:

1. **Closed loop.** From **K**₀, **P** predicts **K̂** from **K** and the executed action chunk, and **C** corrects it with the next observation, returning `(K_next, delta_K, z)`. Across all steps: the paired token distances produce `L_dyn` and `L_rep`, and `L_var` floors `K_closed` and `z_obs`.
2. **Open loop.** From detached closed-loop states every `loss.rollout_stride` frames, **P** rolls `loss.rollout_steps` steps with the executed actions and no corrections (skipped when `loss.rollout_steps = 0`). All chunks are folded into the batch and rolled together, producing `L_roll_match`.
3. **Observation grounding (subclass).** `KWMPatch.loss` attaches multimodal decoder **D** terms `L_rec_viz`, `L_prop` (on `K_closed`), `L_roll_rec_viz`, and `L_roll_prop` (on `K_open`). `KWMLp.loss` attaches `L_obs` (on `K_hat_closed`), `L_roll_obs` (on `K_open`), and `L_rdmreg` (on `E(O[1:])`).

```python
# Shared filter pass (KWMBase._run_filter_losses)
K = C(...C(norm(randn(B, n_K, d_K)), O[0])...)        # init_belief_steps corrections on O[0] (_init_K)
for t in range(T - 1):                                # closed loop
    K_hat[t + 1] = P(K[t], a[t])                      # predict
    K[t + 1], delta_K, z = C(K_hat[t + 1], O[t + 1])  # correct: norm(K_hat + delta_K)

L_dyn  = mean(max(tau, d(K_hat, sg(K[1:]))))          # tau floor per step, then the mean
L_rep  = mean(max(tau, d(sg(K_hat), norm(sg(K_hat) + delta_K))))
L_var  = var_floor(K) + var_floor(z_obs)

for s in range(0, T - h, stride):                     # open loop: in the code, all chunks at once
    K_roll = [P^1(sg(K[s])), ..., P^h(sg(K[s]))]      # with a[s], ..., a[s + h - 1]
    L_roll_match += mean(max(tau, d(K_roll, sg(K[s + 1 : s + h + 1]))))

# Observation grounding — kwm_patch (multimodal decoder D: D_vis + D_prop)
L_rec_viz      = mse(D_vis(K[0:T], patch_idx), visual_target(O[0:T]["visual"] at patch_idx))
L_prop         = mse(D_prop(K[0:T]), O[0:T]["proprio"])
L_roll_rec_viz = mse(D_vis(K_roll, patch_idx), visual_target(O_roll["visual"] at patch_idx))
L_roll_prop    = mse(D_prop(K_roll), O_roll["proprio"])

# Observation grounding — kwm_lp (no D; E sees all modalities of O)
e          = E(O[1:T])
L_obs      = target_dist(H(K_hat), e)
L_roll_obs = target_dist(H(K_roll), e_roll)
L_rdmreg   = rdmreg(e)
```

**Not implemented yet** (variants): noise on **P**'s inputs, a rollout horizon that grows during training, change-weighted patch sampling, and carrying **K** (detached) from one window into the next window of the same episode.

**Starting an episode.** In `KWMBase._init_K` (used by both `init_belief` and `loss`), **K** starts as unlearned standard-normal draws (`torch.randn`) projected onto `K_norm`'s manifold and runs **C** iteratively `KWMCoreConfig.init_belief_steps` times on the first frame **O**₀ so the random tokens specialize and bring in the scene over multiple rounds of cross-attention and mixing. Because the initial draw is random noise rather than a prediction, `L_rep` is skipped during initialization.

## Planning

Planning (`kwm/planning/belief_cem.py`, `planner=belief_cem`) searches over candidate action sequences by rolling **P** forward from the current belief, scoring the imagined states against a goal, and executing the first `chunks_per_replan` chunks of the best sequence. **P** and **C** then step through every executed chunk and its resulting observation, and the search runs again (receding-horizon MPC).

### The goal and its cost

To let one shared belief-based CEM planner evaluate every K-WM variant (and `DinoWM`) without branching on model type, each model maps the goal observation (goal image + goal proprioception) via `encode_goal(obs_g)` and scores terminal imagined beliefs via `goal_cost(belief, goal, alpha)`:

- **`kwm_patch`**: encodes the goal observation (visual frame via `DinoV2Encoder` + `visual_target`, plus normalized goal proprio) into `PatchGoal`, decodes the final imagined state with the multimodal decoder **D**—visual patches via `D_vis(K_final, goal.patch_idx)` (all `n_patches` by default, or a shared 1D subset when `decoder.n_plan_patches` is set) plus `alpha` × `D_prop(K_final)` MSE (skipped when `alpha == 0`).
- **`kwm_lp`**: encodes the full goal observation (all modalities: image + proprioception) once into `LpGoal(target=E(O_g))` and scores elementwise MSE `KWMLp.target_dist(H(K_final), goal.target)`, with no decoder **D** inside CEM (`goal_cost` raises `ValueError` if `alpha != 1.0`).

Two known limitations of feature-space image goals: a goal image also fixes the pusher's final position, and a cost measured only at the end of the horizon is myopic when Push-T needs the pusher to go around the T first. Short horizons with replanning handle much of the second; a learned distance-to-goal head is the real fix.

### Search and guarding against exploitation

CEM samples candidate action sequences from a Gaussian, scores them, refits the Gaussian to the top elites, and repeats, warm-starting each replan from the unexecuted tail of the previous plan. Each candidate is rolled out once. To guard against planner exploitation: keep actions near the training distribution and replan with short horizons; add an ensemble of **P** with a disagreement penalty if imagined plans look good and fail on execution.

### Settings

CEM settings and defaults live once in `BeliefCEMConfig` (`kwm/planning/config.py`, `configs/planner/belief_cem.yaml`), matching DINO-WM's Push-T search budget (`CEMConfig` in `kwm/models/dino_wm/config.py`), with `planner.opt_steps=4` kept as a fast-budget ablation (see [experiments/dino_wm_comparison.md](experiments/dino_wm_comparison.md)).

## Rollout stability

| Risk | What goes wrong | Mitigations |
| --- | --- | --- |
| Compounding error | **P** is trained on corrected states but rolled out on its own predictions | `L_roll_match` and open-loop grounding (`L_roll_rec_viz` + `L_roll_prop` via **D** in `kwm_patch`; `L_roll_obs` in `kwm_lp`). Input noise on **P** (variant). Zero-init residual update |
| Moving target | There is no ground-truth **K**; **P**'s target is whatever **C** produces (and in `kwm_lp`, **E** also trains) | Stop-gradients on opposite sides with different weights (`L_dyn`, `L_rep`); RDMReg on stateless **E** |
| Collapse | A constant **K** is perfectly predictable, so **P** and **C** agree on nothing | `kwm_patch`: **D** (**D**\_vis + **D**\_prop) against fixed targets in **O**. `kwm_lp`: `L_obs` + RDMReg on stateless **E**(**O**ₜ₊₁). Both: `L_var` on **K** and `z_obs` |
| Correction shrinkage | `L_rep` pushes Δ to zero and **C** stops using the observation | Free-distance floor τ (`loss.tau`). Lower `l_rep` |
| Hidden detail | **C** encodes detail **P** cannot predict in small displacements | Raise `l_rep` or `corrector.noise_scale` (train-time noise before `K_norm`) |
| Scale drift | Iterating a learned map can explode or shrink **K** | Idempotent per-token norm (`K_norm`) after **P** and after **C** |
| Static-background cheat (`kwm_lp`) | Batch-level RDMReg can be satisfied by episode-constant background features | Clean on Push-T (fixed background); for cluttered scenes, add within-episode temporal centering or inverse-dynamics regularization |
| Planner exploitation | Search finds sequences where **P** is wrong in a way that looks like the goal | Short horizons, replanning, action bounds; ensemble of **P** with disagreement penalty |
| Drift in static quantities | Episode-level properties (e.g. friction) live in **K**, so **P** can alter them mid-rollout | Watch linear probes along open-loop rollouts |

## Diagnostics

- **Rollout error against horizon:** roll **P** open-loop from a real-loop state and measure grounding prediction error (`D_vis(K)` vs. `O["visual"]` and `D_prop(K)` vs. `O["proprio"]` for `kwm_patch`; `H(K)` vs. `E(O)` for `kwm_lp`) as a function of horizon, plus stop-gradient pose probes for both variants.
- **Collapse signals:** readout attention entropy (`return_attn=True`) near `log(n_patches + n_proprio)`; per-dimension std of `z_obs`, `z_glob`, or **K** falling toward zero; effective rank of **K** (RankMe) shrinking; `L_rec_viz` stuck near predicting the mean patch; or (for `kwm_lp`) `e` std / RankMe collapsing, `L_obs` stuck near the mean-target baseline, or active-coordinate fractions (`e_l0`, `e_hat_l0`) collapsing or saturating.
- **Correction health:** `delta_K_norm` should be large on step 0, small during smooth motion, and spike at contacts. `d_dyn` stuck at or below `tau` while visual loss stays high means **C** is ignoring observations (lower `l_rep` or raise `tau`).
- **Capacity and pose probes:** train a stop-gradient linear readout from **K** to T-block pose and pusher pose (plus patch error maps in `kwm_patch` and `lp_target_health.png` in `kwm_lp`). If training loss falls without improving pose probes, **K** is spending capacity on irrelevant variation.

## Future stochastic extension

The core method above is deterministic: **K** is a single state, **P** predicts a single next state (averaging under ambiguity), and **C** writes a continuous residual priced by squared distance rather than bits. Under partial observability or genuinely branching contacts, [stochastic_extension.md](stochastic_extension.md) extends the same predict-correct filter with sample slots **Q**, categorical samples **S**, a fold model **F**, KL balancing with per-slot free bits, and multi-world planning.

## Open questions and variants to ablate

Shared filter defaults (`n_K`, `d_K`, `K_norm`, `init_belief_steps`, `PerceptionConfig`, `PredictorConfig`, `CorrectorConfig`, `CoreLossConfig`) live in [`kwm/models/kwm_core/config.py`](../kwm/models/kwm_core/config.py), patch-decoding defaults (`ProprioReadoutConfig`, `DecoderConfig`, `PatchLossConfig`) live in [`kwm/models/kwm_patch/config.py`](../kwm/models/kwm_patch/config.py), and $L_p$ grounding defaults (`TargetEncoderConfig`, `ObsHeadConfig`, `RDMRegConfig`, `LpLossConfig`) live in [`kwm/models/kwm_lp/config.py`](../kwm/models/kwm_lp/config.py). Open items:

- **JEPA grounding (`kwm_patch` vs. `kwm_lp`):** how does frozen-target grounding via multimodal **D** (**D**\_vis + **D**\_prop) compare to learned-target RDMReg-regularized $L_p$ embeddings over multimodal **O** on Push-T planning success, open-loop rollout horizon, pose probe accuracy, and robustness to added background distractors?
- **$L_p$ target geometry (`kwm_lp`):** Rectified Laplace (`rdmreg.prior="laplace"`, `rectify=True`) vs. dense Gaussian (`prior="gaussian"`, `rectify=False`), target dimension `d_target`, `loss.l_rdmreg`, `rdmreg.rep_relu_surrogate` (`"softplus"` vs. `"gelu"`), and whether matching **H**(**K̂**ₜ₊₁) alone vs. adding a detached posterior check on **H**(**K**ₜ₊₁) works better.
- **Proprioception ablations (`l_prop`, `l_roll_prop`):** test `kwm_patch` with `l_prop = l_roll_prop = 0` (visual-only **D**\_vis), and test whether adding an auxiliary **D**\_prop head to `kwm_lp` helps or hurts relative to folding proprioception into **E**(**O**) alone.
- **Distance & floor τ:** squared token distance vs. cosine or Huber; how to scale τ with `n_K` (scaling with `K_norm` is now automatic via `K_dist_tau` in `norms.py`).
- **State noise (`predictor.noise_scale`, `corrector.noise_scale`):** sweep separate train-time noise scales (including `0.0` on **P** and/or **C**) for long open-loop rollouts and static-property retention.
- **Action input to C & global queries in R:** whether passing `aₜ` into **C** helps infer static properties like friction, and `perception.n_glob > 0` vs. `0`.
- **Episode initialization:** `torch.randn` + `init_belief_steps` applications of **C** vs. learned Gaussian start, per-token learned initial values, `init_belief_steps = 1`, or multi-frame burn-in.
- **Decoder target shaping (`kwm_patch`):** full `visual_dim` vs. fixed PCA (64–128), random vs. change-weighted patch subsampling, and 2×2 spatial pooling in **D**\_vis.
