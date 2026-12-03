# Deterministic Knowledge-State (K) World Model — Method

The agent's whole belief lives in one set of continuous knowledge tokens **K**. A prediction model P moves it forward from an action, and a correction model C writes what the observation changes directly into P's prediction ("P predicts, C corrects"). A distance between P's prediction and C's corrected state trains P to anticipate C and keeps C's corrections small.

This is the deterministic variant of K-WM: no sample tokens, no probabilities and no fold model. It is the simplest version of the method, and the baseline the stochastic version is compared against.

The model's core modules live in [`kwm/models/kwm_det/`](../kwm/models/kwm_det/README.md), and every implemented architectural setting, type and default lives in [`kwm/models/kwm_det/config.py`](../kwm/models/kwm_det/config.py) (`KWMDetConfig` and its nested `PerceptionConfig`, `PredictorConfig`, `CorrectorConfig` and `DecoderConfig`). The training loss is `KWMDet.loss` in [`kwm/models/kwm_det/model.py`](../kwm/models/kwm_det/model.py), with its settings (loss weights, τ, window length, rollout length, patch subsampling) in the nested `LossConfig`, and it trains with `python -m kwm.train experiment=kwm_det_pusht`. Planner integration is not wired up yet; its settings remain in [method_overview.md](method_overview.md) until its code is written.

## At a glance

```mermaid
flowchart LR
    Kt["K_t<br/>current belief"] --> P["P · predict<br/>K̂"]
    a["a_t<br/>candidate action"] --> P
    P --> C["C · correct<br/>K = norm(K̂ + Δ)"]
    O["O_t+1<br/>frozen visual + proprio"] --> C
    C --> Kn["K_t+1<br/>updated belief"]
    Kn --> D["D · decode<br/>visual + proprio: L_rec, L_prop"]
    Kn -. next step .-> Kt
    P -. "distance between K̂ and K: trains P, prices C" .- C
```

When planning, P runs alone over many candidate actions. In the real loop, C corrects P's prediction for the executed action with the observation that followed.

## Core ideas

- **Predict, then correct.** P imagines the next K from K and a candidate action, with no observation, and is what planning searches over. C takes P's prediction for the action actually taken and adds a correction from the observation that followed, rather than rebuilding K from scratch. These are the predict and update steps of a filter, with a deterministic update.
- **The correction is a residual, priced by its size.** C outputs a change Δ to each predicted knowledge token. The distance between the corrected state and P's prediction trains P to anticipate C, and limits how far C moves K away from what P expected. When P is right, Δ is zero.
- **Grounded on a fixed target.** A decoder D must recover the frozen encoders' observation tokens (and measured agent state) from the corrected state. No trained parameter can make O easier to predict, so it is the one target that keeps K from collapsing; every other loss is a stabilizer.
- **A set of tokens.** K is an unordered set. Each knowledge token reads the observation by querying the observation tokens where it expects its content to be, through the perception readout R (alongside a small set of learned global queries that can pick up anything no knowledge token asked for), and C corrects each token in place, so token i of the prediction and token i of the corrected state are the same token.

Slow properties of the world such as friction have two homes: the network weights, when they are fixed across the dataset, or K, re-inferred from scratch each episode when they vary. Nothing stops P from changing them mid-rollout.

## Notation

Bold capitals are sets of tokens. A hat marks what P produces before the observation.

### States and tokens

| Symbol | Name | What it is |
| --- | --- | --- |
| **K**ₜ | Knowledge state | Unordered set of N_k continuous knowledge tokens kⁱ ∈ ℝ^d: what the agent knows about itself and the world after seeing **O**ₜ |
| **K̂**ₜ₊₁ | Predicted knowledge state | P's prediction of the next knowledge tokens from **K**ₜ and aₜ |
| **Δ**ₜ₊₁ | Correction | One pre-norm residual δⁱ ∈ ℝ^d per knowledge token, output by C from the observation |
| aₜ | Action | A plain vector in ℝ^(d_a), such as a chunk of end-effector deltas, so it stays lowercase |
| **O**ₜ | Observation tokens | Frozen encoder outputs (visual patches on Push-T) plus normalized agent state (`proprio`). Fixed, and the target of the grounding losses |
| **Z**ᵒᵇˢₜ₊₁, **Z**ᵍˡᵒᵇₜ₊₁ | Perception tokens | Read out of **O**ₜ₊₁ by R: one per knowledge token (**Z**ᵒᵇˢ, queried from **K̂**ₜ₊₁) plus `n_glob` global tokens (**Z**ᵍˡᵒᵇ, queried from learned global queries). Learned, and only ever an input to C |

### Models

| Symbol | Name | Signature | Role |
| --- | --- | --- | --- |
| P | Prediction model | **K̂**ₜ₊₁ = P(**K**ₜ, aₜ) | Predict step (`predictor.py`). Searched over candidate actions when planning |
| C | Correction model | (**K**ₜ₊₁, **Δ**ₜ₊₁, **Z**ₜ₊₁) = C(**K̂**ₜ₊₁, **O**ₜ₊₁) | Correction step (`corrector.py`): runs R, adds a residual from the observation and normalizes. Also returns pre-norm `delta_K` and perception dict `z` for logging and `L_var` |
| R | Perception readout | (**Z**ᵒᵇˢₜ₊₁, **Z**ᵍˡᵒᵇₜ₊₁, attn) = R(**K̂**ₜ₊₁, **O**ₜ₊₁) | Lets each predicted knowledge token—plus `n_glob` learned global queries—query the observation tokens (`perception.py`). Optional `attn` weights for entropy diagnostics |
| D | Observation decoder | D(**K**, patch_idx) → `{"visual", "proprio"}` | Predicts visual observation tokens (all or a subset) and agent state from a knowledge state (`decoder.py`). The main guard against collapse, and the planning cost |

**Sizes.** N_k (`n_K`) knowledge tokens in ℝ^d (`d_K`), together with the submodule widths, depths, head counts and token counts, are defined once in `KWMDetConfig` and its nested sub-configs in [`kwm/models/kwm_det/config.py`](../kwm/models/kwm_det/config.py). The stochastic overview's starting `N_k` and comparison sweeps remain variants to evaluate.

### Time convention

Each time step runs **O**ₜ → **K**ₜ → aₜ: the agent sees, knows, then acts. **K**ₜ is the knowledge after seeing **O**ₜ, aₜ is the action chosen from it, and **O**ₜ₊₁ is the observation that follows that action:

```
O₀ K₀ a₀ | O₁ K₁ a₁ | O₂ K₂ a₂ | ...
```

One filter step crosses a boundary between steps. P predicts from **K**ₜ and a candidate action aₜ, and C corrects that prediction, for the action actually taken, with the observation that followed it:

```
Kₜ ──P(·, aₜ)──▶ K̂ₜ₊₁ ──C(·, Oₜ₊₁)──▶ Kₜ₊₁ = norm(K̂ₜ₊₁ + Δₜ₊₁)
```

- **An action carries the index of the step it is chosen in.** A policy chooses aₜ from **K**ₜ, as in RL, and planning from **K**ₜ over a horizon of H steps searches over aₜ, …, aₜ₊H₋₁ and executes aₜ. This matches the Push-T data, where the action stored with frame t is the one taken after seeing it.
- **An observation carries the index of the step it shows.** **O**ₜ₊₁ is a picture of the world at t+1, so the knowledge about t+1 includes it.
- **The first step has no action.** Nothing leads into **O**₀, so **K**₀ starts from random draws refined by `init_belief_steps` applications of C on **O**₀ (see [Starting an episode](#training-loop)).
- **The other common convention draws the boundaries differently.** Robotics filtering texts such as *Probabilistic Robotics* index an action by the step it leads into, so each step runs aₜ → **O**ₜ → **K**ₜ. The events are the same; only the actions are relabeled, and their aₜ₊₁ is this aₜ:

  ```
  This doc:  O₀ K₀ a₀ | O₁ K₁ a₁ | O₂ K₂ a₂ | ...
  Other:     O₀ K₀ | a₁ O₁ K₁ | a₂ O₂ K₂ | ...
  ```

  This doc keeps the action in the step it is chosen in, which is what RL and the Push-T data use. The cost is that a filter step mixes indices: aₜ is labeled with the step it was chosen in, and **O**ₜ₊₁ with the step it shows.

The convention is the same as the [method overview's](method_overview.md#time-convention).

## Knowledge state K

K holds everything the agent knows about itself and the world. It is an unordered set of N_k continuous tokens:

$$
\mathbf{K}_t = \{\mathbf{k}_t^{1}, \dots, \mathbf{k}_t^{N_k}\}, \qquad \mathbf{k}_t^{i} \in \mathbb{R}^{d}
$$

Each token passes through an **idempotent, parameter-free normalization** after every update, by P and by C (`make_K_norm` in [`kwm/models/kwm_det/norms.py`](../kwm/models/kwm_det/norms.py), selected by `KWMDetConfig.K_norm`), so iterating P cannot move K out of the region it was trained on and distances between states are measured on a fixed scale. Because both P and C start with zero-initialized residual projections, omitting learned affine scale and shift guarantees `norm(K + 0) = K` so "nothing changes" holds strictly at initialization. Three norms are implemented (`K_NORMS`):

- **`"rmsnorm"`** — parameter-free `RMSNorm` (`eps=1e-6`, explicit so bf16 and fp32 match): projects each token onto the sphere of radius √d_K, keeping O(1) per-coordinate scale.
- **`"layernorm"`** — parameter-free `LayerNorm`: zero mean and unit variance per token (also L2 norm √d_K).
- **`"sphericalnorm"`** — `SphericalNorm`: unit L2 sphere (radius 1). Coordinates are scaled by 1/√d_K and squared token distances by 1/d_K relative to `rmsnorm` and `layernorm`, which must be accounted for when setting τ, loss weights and L_var.

**Variant:** SimNorm (from TD-MPC2) is not implemented and remains a potential alternative if grouped simplex normalization is wanted later.

### What K holds

| Component | What it holds | Where it lives |
| --- | --- | --- |
| Agent state | The currently known state of the agent, e.g. pusher position and velocity | K |
| Known world state | What the agent knows about the world, including slow properties such as friction when they vary between episodes | K |
| Expected observation | What the agent should be seeing (visual patches and proprioception) | D applied to K |

K is one state, not a distribution. Where the future could go more than one way, P predicts a single state for it; see [What the deterministic version gives up](#what-the-deterministic-version-gives-up).

### K is a set, with a fixed number of tokens

A token's index carries no meaning; its content says what it holds. Attention without positional embeddings is permutation-equivariant, so P, C and D treat K as a set naturally (P and C are permutation-equivariant over K; D is permutation-invariant over K). Each token keeps its identity over time because P and C update it in place: token i at t is the same token at t+1, and token i of K̂ is paired with token i of K. Distances between the two need no matching.

The number of tokens (`KWMDetConfig.n_K`) is fixed and all tokens are always active. Two practical costs remain:

- **Reading values out needs a content query.** A readout, such as for the pusher's position and velocity, holds a learned query that attends over K to find the right token, as in Perceiver IO's output queries. In `kwm_det`, the proprioception query lives inside `Decoder` alongside the visual patch queries (sharing its cross-attention trunk); standalone per-target readout heads remain a variant (and diagnostic probes stay separate, stop-gradient linear heads).
- **Symmetry must be broken.** Identical tokens under an equivariant update stay identical forever. In `KWMDet.init_belief` (`model.py`), K starts an episode as unlearned standard-normal draws (`torch.randn`) refined by `init_belief_steps` applications of C on **O**₀, so the tokens start distinct and N_k can change without retraining. **Variants:** starting from a learned Gaussian (with L_dyn training the start distribution toward typical scenes), giving each token its own learned initial value (breaks symmetry more reliably at the cost of tying N_k to an index), using a single correction on **O**₀ (`init_belief_steps = 1`), or starting from a short multi-frame burn-in.

## Predict and correct: P and C

Two learned models take the knowledge state forward one step. P predicts the next state from an action alone. When the observation arrives, C corrects P's prediction, rather than starting again from Kₜ.

|  | Prediction model P | Correction model C |
| --- | --- | --- |
| Filter step | Predict | Correct |
| Inputs | Kₜ and a candidate action chunk aₜ | K̂ₜ₊₁ for the action actually taken, and the observation Oₜ₊₁ that followed |
| Outputs | K̂ₜ₊₁ | Kₜ₊₁, pre-norm residual Δₜ₊₁, and perception dict z |
| Sees the observation | No | Yes |
| Used for | Imagined rollouts searched over when planning | Tracking the real state as observations arrive |

Both models (and D) are built from the shared pre-norm `MultiHeadAttention`, `TransformerMLP`, `TransformerBlock` and `Transformer` (with a trailing LayerNorm) in [`kwm/models/kwm_det/blocks.py`](../kwm/models/kwm_det/blocks.py).

### Prediction model P

P rolls knowledge forward from a potential action chunk, with no observation (`Predictor` in [`kwm/models/kwm_det/predictor.py`](../kwm/models/kwm_det/predictor.py), configured by `PredictorConfig`):

$$
\hat{\mathbf{K}}_{t+1} = \mathcal{P}(\mathbf{K}_t, \mathbf{a}_t)
$$

1. **Embed the action.** `Vec2TokensEmbedding` (`embeddings.py`) maps the flat chunked action vector aₜ ∈ ℝ^(frameskip · action_dim) through one bias-free linear layer into `predictor.n_A` action tokens of width d_K, adding a learned per-token embedding `mod_emb` to each.
2. **Joint self-attention.** Concatenate `[Kₜ, Aₜ]` (`n_K + n_A` tokens, with no positional or index embeddings on Kₜ) and pass through a pre-norm self-attention `Transformer` (`predictor.depth` blocks + final LayerNorm).
3. **Zero-initialized residual and norm.** Split off the `n_K` knowledge rows (discarding the `n_A` action rows), project through `out_proj` (linear layer with weights and bias initialized to exact zero) to get Δ_K, add in place to Kₜ, and apply the idempotent `K_norm`: K̂ₜ₊₁ = norm(Kₜ + Δ_K).

Because `out_proj` starts at zero and `K_norm` is idempotent, P starts as the exact identity on normalized K for any action ("nothing changes" is the default). On the very first training step `out_proj` receives non-zero gradients while the transformer and action embedding receive zero; once `out_proj` steps away from zero, gradients flow through the whole stack. In a multi-step imagined rollout, P is applied to its own output.

**Variants / potential changes:** conditioning on actions via cross-attention or FiLM instead of joint self-attention, emitting one action token per env sub-action instead of projecting the whole chunk together, and adding input noise to Kₜ in the training loop (`Predictor.forward` itself is deterministic and does not inject noise).

### Correction model C

C adds a correction to P's prediction for the action actually taken, from the observation that followed it (`Corrector` in [`kwm/models/kwm_det/corrector.py`](../kwm/models/kwm_det/corrector.py), configured by `CorrectorConfig`):

$$
(\mathbf{Z}^{\mathrm{obs}}_{t+1}, \mathbf{Z}^{\mathrm{glob}}_{t+1}) = \mathcal{R}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1}), \qquad \boldsymbol{\Delta}_{t+1} = \mathrm{head}(\hat{\mathbf{K}}_{t+1}, \mathbf{Z}^{\mathrm{obs}}_{t+1}, \mathbf{Z}^{\mathrm{glob}}_{t+1}), \qquad \mathbf{K}_{t+1} = \mathrm{norm}(\hat{\mathbf{K}}_{t+1} + \boldsymbol{\Delta}_{t+1})
$$

C works in three stages:

1. **Look.** `PerceptionReadout` turns the observation tokens into `z_obs` (one perception token per knowledge token, queried from K̂ₜ₊₁ so each token looks where P expects its content to be) plus `z_glob` (`n_glob` global perception tokens from learned content-independent queries).
2. **Correct.** Concatenate each `(k̂ⁱ, z_obsⁱ)` pair along the feature axis (`2 · d_K`) and project back to `d_K` with one shared linear layer `pair_proj` (its bias serves as the K-pair type offset, with no index embedding so C stays permutation-equivariant over K). Add a learned per-slot offset `glob_emb` to `z_glob`, concatenate `[K_tokens, glob_tokens]` (`n_K + n_glob` tokens), and run a pre-norm self-attention `Transformer` (`corrector.depth` blocks + final LayerNorm) so each token's correction can depend on what other knowledge tokens and the global queries saw. Split off the `n_K` knowledge rows (discarding the `n_glob` global rows) and project through a zero-initialized `out_proj` (weights and bias 0) to get `delta_K`.
3. **Normalize.** Apply the same idempotent `K_norm` to `K̂ₜ₊₁ + delta_K`.

`Corrector.forward` returns `(K_next, delta_K, z)` where `delta_K` is the pre-norm residual (for logging ‖Δ‖) and `z = {"z_obs", "z_glob", "attn"}` is exposed for L_var on perception tokens and readout attention-entropy diagnostics.

**C adds nothing by default.** Because `out_proj` starts at zero and `K_norm` is idempotent, C begins as the exact identity on normalized K̂ and has to learn to move away from it. When P's prediction is right, Δ is zero; the size of Δ is C's correction, in the spirit of the Kalman innovation.

- **Global tokens can be turned off.** Setting `perception.n_glob = 0` is supported and reduces C to self-attention over the `n_K` paired tokens alone.
- **The action is not passed to C (potential change).** `Corrector` takes `(K̂, obs)` only, since K̂ₜ₊₁ already accounts for aₜ. Passing aₜ to C (for example as action tokens concatenated alongside `[K_tokens, glob_tokens]`) remains a variant if knowing what was attempted helps infer episode-level properties such as friction.
- **Missing observations are easy.** With no observation at a step, P's prediction stands: Kₜ₊₁ = K̂ₜ₊₁.

### Why C may write K directly

C writes K directly, with no bottleneck between it and the state. Two losses keep that from becoming free: L_dyn trains P to land where C lands, so whatever C adds is anticipated from then on, and L_rep pulls C's corrected state toward P's prediction, so a correction costs something in proportion to its size. Without these, C would rebuild K from the observation at every step, P would never learn to anticipate it, and imagined rollouts would drift into states the decoder never saw.

The price is a distance, not an information measure; see [What the deterministic version gives up](#what-the-deterministic-version-gives-up).

### Optional: a noisy correction

Adding fixed Gaussian noise to the correction before normalizing,

$$
\mathbf{K}_{t+1} = \mathrm{norm}(\hat{\mathbf{K}}_{t+1} + \boldsymbol{\Delta}_{t+1} + \sigma\,\boldsymbol{\epsilon}), \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(0, I),
$$

turns the distance into a true information price. For two Gaussians of equal fixed variance,

$$
\mathrm{KL}\big(\mathcal{N}(\mu_C,\sigma^2 I)\,\|\,\mathcal{N}(\mu_P,\sigma^2 I)\big) = \frac{\|\mu_C-\mu_P\|^2}{2\sigma^2},
$$

so the squared distance between C's and P's states is a KL scaled by 2σ², and with normalized tokens the noise bounds how many bits one step can bring in. Without the noise, C can carry arbitrary detail in small displacements that cost almost nothing. `Corrector` currently implements σ = 0 (no noise); the noisy version is an ablation/potential change, and the first thing to try if C starts encoding detail P can never predict.

## Observations and perception

The model handles two kinds of tokens, kept strictly apart. Observation tokens O are the actual observations: frozen pretrained visual features and normalized agent state (`proprio`). Perception tokens Z (`z_obs` and `z_glob`) are what the model reads out of them.

| Tokens | Symbol | What they are | Learned? | Role |
| --- | --- | --- | --- | --- |
| Observation tokens | Oₜ = `{"visual", "proprio"}` | Frozen DINOv2 ViT-S/14 patch tokens (raw, non-PCA'd) plus normalized agent-state vector (`proprio`) | No | Input to the perception readout R, and the fixed targets of the grounding losses |
| Perception tokens | Zᵒᵇˢₜ₊₁, Zᵍˡᵒᵇₜ₊₁ | Read out of Oₜ₊₁ by one cross-attention queried from K̂ₜ₊₁ (one per knowledge token) plus `n_glob` learned global queries | Yes | Input to C only; never a training target |

Visual frames pass through `DinoV2Encoder` (`kwm/models/kwm_det/encoder.py`), which mirrors DINO-WM's exact 224 → 196 resize (`(img_size // 16) * 14`) so both models share one 14×14 = 196-patch feature cache (`x_norm_patchtokens`, no CLS token). Other vision encoder options (V-JEPA 2, I-JEPA) are listed in the [method overview](method_overview.md#vision-encoder-options).

### The perception readout R

Implemented in `PerceptionReadout` ([`kwm/models/kwm_det/perception.py`](../kwm/models/kwm_det/perception.py)) and [`kwm/models/kwm_det/embeddings.py`](../kwm/models/kwm_det/embeddings.py) (configured by `PerceptionConfig`):

1. **Encode.** Raw visual patch tokens come from frozen `DinoV2Encoder` (`(B, n_patches, visual_dim)`), and proprioception arrives as the normalized agent-state vector (`(B, proprio_dim)`).
2. **Embed each modality to `perception.d_obs`.**
   - **Visual (`VisualEmbedding`):** a bias-free linear projection of the raw patch features (`visual_dim → d_obs`) added to `PatchPositionEmbedding` (a fixed row-major 2D sin-cos grid on `[-1, 1]` with log-spaced frequencies from π/2 to 4π across `d_pos // 4` bands per axis, projected `d_pos → d_obs` without bias, plus one learned visual modality offset `mod_emb`). Linear layers omit bias so `mod_emb` is the single constant offset per token.
   - **Proprioception (`Vec2TokensEmbedding`):** one bias-free stacked linear layer splitting the vector into `perception.n_proprio` tokens of width `d_obs`, each with its own learned `mod_emb`.
   - Concatenate both along the token axis into one shared key/value set `(B, n_patches + n_proprio, d_obs)`.
3. **Form queries.** Concatenate K̂ₜ₊₁ (`n_K` tokens of width `d_K`) with `perception.n_glob` learned global queries `x_q_glob` (expanded over the batch) to form `(B, n_K + n_glob, d_K)`.
4. **One cross-attention layer.** Run a single pre-norm `MultiHeadAttention` (`d_x_q = d_K`, `d_x_kv = d_obs`, inner width `d_K`, `perception.n_heads` heads; bias-free `to_q`/`to_kv`, biased `to_out`), using fused SDPA by default and an explicit softmax fallback when `return_attn=True` for entropy diagnostics. There is **no self-attention among queries** and **no residual added to K̂**, so each perception token depends only on its own query and the observation.
5. **Split and normalize.** Split into `z_obs` `(B, n_K, d_K)` paired one-to-one with K̂ and `z_glob` `(B, n_glob, d_K)`, apply the same idempotent `K_norm` (`z_norm`) to both so perception tokens share K's scale, and return `(z_obs, z_glob, attn)`.

Because the vision encoder is frozen, observation tokens can be precomputed and cached, so only P, C (including R's embeddings and cross-attention) and D are trained.

**Variants / potential changes:**
- **Visual-only input to R** (keeping proprioception strictly as a decoder target L_prop rather than feeding it into R).
- **No global queries** (`perception.n_glob = 0`, already supported).
- **Pre-projection embeddings** (adding position and modality embeddings before a single shared projection, rather than projecting features and position separately into `d_obs`).
- **Additional modalities** (text, audio) or video encoders (V-JEPA 2).

## Training objective

The main defense against collapse is a grounding loss: the decoder D reads the corrected knowledge state and must recover the actual observation tokens O, not the perception tokens Z. The other terms are stabilizers around this one.

$$
\mathcal{L} = \mathcal{L}_{rec} + \lambda_{roll}\,\mathcal{L}_{roll} + \lambda_{dyn}\,\mathcal{L}_{dyn} + \lambda_{rep}\,\mathcal{L}_{rep} + \lambda_{prop}\,\mathcal{L}_{prop} + \lambda_{var}\,\mathcal{L}_{var}
$$

### Why collapse is possible

Constant values in the readout map every observation to the same vector, so Z carries no information. Once Z is blind, C cannot keep K informative, and a constant K perfectly satisfies any loss that compares only learned quantities, such as P's prediction against C's corrected state. The rule: learned quantities (Z, K) may be inputs, but at least one target must be fixed. That target is O.

### The distance between prediction and correction

The distance is the mean squared difference between paired tokens, measured after normalization and averaged over both tokens and features (`KWMDet.token_dist`):

$$
d(\hat{\mathbf{K}}, \mathbf{K}) = \frac{1}{N_k\, d} \sum_{i=1}^{N_k} \|\hat{\mathbf{k}}^{i} - \mathbf{k}^{i}\|^2
$$

Averaging over the d features too keeps its scale from growing with `d_K`: it is O(1) under `rmsnorm` and `layernorm`.

It is computed twice, with the stop-gradient on a different side each time, as with Dreamer's KL balancing:

$$
\mathcal{L}_{dyn} = \max\big(\tau,\; d(\hat{\mathbf{K}}_{t+1}, \mathrm{sg}(\mathbf{K}_{t+1}))\big), \qquad \mathcal{L}_{rep} = \max\big(\tau,\; d(\mathrm{sg}(\hat{\mathbf{K}}_{t+1}), \mathrm{norm}(\mathrm{sg}(\hat{\mathbf{K}}_{t+1}) + \boldsymbol{\Delta}_{t+1}))\big)
$$

In `L_rep`, detaching `K̂` inside C's residual skip (`norm(sg(K̂) + Δ)`) keeps the exact same value as `d(K̂, K)` while preventing the identity skip from sending a gradient back into P that opposes `L_dyn`. (`L_rec` still uses the un-detached `K = norm(K̂ + Δ)` so it trains both C and P.)

**Free distance.** The floor τ (`loss.tau`) switches the gradient off once P and C roughly agree. It is applied per step before averaging, so quiet steps do not switch off the gradient of busy ones. It plays the role of free bits: without it, L_rep wins early in training, shrinks Δ to zero, and C stops using the observation. Unlike free bits, τ has no meaning in bits, so set it relative to the typical distance between consecutive real states, for example a tenth of it, and tune from there.

### Loss terms

| Term | Compares | Role |
| --- | --- | --- |
| Observation reconstruction, L_rec | D's visual output on the corrected state Kₜ₊₁, against stop-gradient visual observation tokens Oₜ₊₁ (normalized if target normalization is used) | Main collapse guard. Trains C directly and P through K̂ |
| Open-loop rollout, L_roll | D applied to each state of an open-loop rollout of P from a real-loop state, against the real observations | Grounds multi-step prediction. Low weight; horizon grows during training |
| Dynamics, L_dyn | Distance from P's prediction to C's corrected state (stop-gradient) | Trains P to anticipate C |
| Representation, L_rep | The same distance with P's prediction under stop-gradient (including inside C's residual skip) | Keeps C's corrections small, so it does not encode details P could never anticipate |
| Proprioception, L_prop | D's proprioception output (a learned content query sharing D's cross-attention trunk) against measured agent state (position and velocity in Push-T) | Grounds the agent-state content of K in real values |
| Variance floor, L_var | Per-dimension standard deviation of Z (`z_obs` and `z_glob`) and of the knowledge tokens across the batch, for each token, against a threshold | Backstop against constant perception or knowledge tokens |

In `KWMDet.loss`, each term is logged under its own name and weighted by the `LossConfig` field `l_<name>`:

| Term above | Logged as | Notes |
| --- | --- | --- |
| L_rec | `L_rec_viz` | On every corrected state of the window, K₀ included |
| L_prop | `L_rec_proprio` | |
| L_roll | `L_roll_rec_viz`, `L_roll_rec_proprio` | Fixed `loss.rollout_steps` (`0` disables Stage 2); the growing horizon is not implemented |
| Latent overshooting | `L_roll_match` | See [Training P's rollouts](#training-ps-rollouts) |
| L_dyn, L_rep | `L_dyn`, `L_rep` | Also logged before the τ floor as `d_dyn` and `d_rep` (the same value: the stop-gradient changes only where the gradient goes) |
| L_var | `L_var` | On the knowledge tokens and `z_obs`; `z_glob` is not floored. Returns 0 when batch size < 2 |

`delta_K_norm`, the mean size of C's pre-norm correction per token, is logged alongside them.

The starting weights in `LossConfig` follow the overview's [loss weights](method_overview.md#loss-terms). Those were set against a KL, and the distance is on a different scale (and depends on `K_norm`, especially `sphericalnorm` vs. `rmsnorm`/`layernorm`), so λ_dyn, λ_rep and τ will need retuning.

### Training P's rollouts

- **A plain observation loss on imagined states is allowed here.** P predicts one state per step and does not branch, so decoding an imagined state against the real next observation punishes nothing P could have done differently. Under uncertainty this teaches P the average outcome, which is what a deterministic P predicts anyway.
- **Latent overshooting.** The same distance between P's k-step open-loop prediction and C's corrected state k steps later, at a lower weight: d(Pᵏ(Kₜ, aₜ:ₜ₊ₖ), sg(Kₜ₊ₖ)). Token identity is kept by in-place updates, so the pairing holds over k steps too.

### The observation decoder D

Implemented in `Decoder` ([`kwm/models/kwm_det/decoder.py`](../kwm/models/kwm_det/decoder.py), configured by `DecoderConfig`):

1. **Queries.** Visual patch queries come from D's own `PatchPositionEmbedding` (separate from R's, at width `decoder.d_dec`), optionally subsampled via `patch_idx`: `None` for all `n_patches`, 1D `(M,)` for one shared subset across the batch (e.g. planning), or 2D `(B, M)` for a per-example subset (e.g. change-weighted training). One learned content query `proprio_emb` is concatenated onto the visual queries, giving `(B, n_vis + 1, d_dec)`.
2. **Cross-attention trunk.** A `Transformer` (`decoder.depth` pre-norm blocks of cross-attention from queries into `x_kv = K` followed by a GELU MLP, plus a final LayerNorm; `decoder.d_dec` may differ from `d_K`). Queries **never self-attend to each other**, so visual and proprio queries do not interfere and subsampled decodes match full decodes identically at cost linear in the number of queried patches. K carries no positional embeddings, so D is permutation-invariant over K.
3. **Per-modality linear heads.** Split the visual and proprio rows and project them with separate linear layers: `visual_head` (`d_dec → visual_dim`) outputs `(B, n_vis, visual_dim)` and `proprio_head` (`d_dec → proprio_dim`) outputs `(B, proprio_dim)`.

**Variants / potential changes:** giving proprioception its own standalone content-query readout head instead of sharing D's cross-attention trunk, or adding extra learned queries for additional modalities or a learned goal head. (Diagnostic pose probes stay separate, stop-gradient linear heads.)

### Shaping the grounding target

L_rec (with L_prop) is the grounding loss, so what it rewards is what K holds. Currently `Decoder.visual_head` outputs the **full frozen encoder feature width** (`visual_dim`, 384 for DINOv2 ViT-S/14) rather than a PCA-reduced width, and `Decoder.forward` accepts `patch_idx`, so the training loss decodes only `loss.n_rec_patches` patches per state. `KWMDet.decode_random_patches` chooses them uniformly at random; the planned change-weighted half (patches weighted by how much they changed since the last frame) is not implemented yet. `KWMDet.visual_target` applies the target shaping, and everything that compares D's visual output with real tokens (the reconstruction losses, and the planning cost once it exists) must pass the real tokens through it.

**Variants / potential changes** (from the [method overview](method_overview.md#shaping-the-grounding-target)):
- **Parameter-free LayerNorm** on each visual target token so the loss starts near 1 per element. Implemented, and on by default: `decoder.viz_target_layernorm`.
- **Fixed PCA reduction** (top 64–128 components fitted on the training split) if full-width DINOv2 targets make K spend capacity on irrelevant variation or slow training down.
- **2×2 spatial patch pooling** (196 → 49 targets on a 14×14 grid) as a reserve option if fewer visual targets are preferred.

## Training loop

`KWMDet.loss(batch)` (`model.py`) trains on windows of `loss.window_len` frames (`train_window()`), backpropagating through the whole window. Every window starts from a fresh K₀; K is not carried from one window to the next. One window runs in two stages:

1. **Closed loop.** From K₀, P predicts K̂ from K and the executed action chunk, and C corrects it with the next observation, returning `(K_next, delta_K, z)`. This runs for every step of the window. Then, once over all steps: D decodes `loss.n_rec_patches` random patches and the proprioception from every corrected state (L_rec, L_prop), the distance terms train P and price C's correction (L_dyn, L_rep), and L_var checks K and `z_obs`.
2. **Open loop.** From detached closed-loop states every `loss.rollout_stride` frames, P rolls `loss.rollout_steps` steps with the executed actions and no corrections (skipped when `loss.rollout_steps = 0`). Every chunk is independent, so all of them are folded into the batch and rolled together. The imagined states are compared with the detached closed-loop states at the same steps (latent overshooting) and, through D, with the real observations (L_roll). Both detaches keep these terms training P and D only.

```python
K = C(...C(norm(randn(B, n_K, d_K)), O[0])...)        # init_belief_steps corrections on O[0] (_init_K)
for t in range(T - 1):                                # closed loop
    K_hat[t + 1] = P(K[t], a[t])                      # predict
    K[t + 1], delta_K, z = C(K_hat[t + 1], O[t + 1])  # correct: norm(K_hat + delta_K)

L_rec  = mse(D(K[0:T], patch_idx)["visual"], visual_target(O[0:T]["visual"] at patch_idx))
L_prop = mse(D(K[0:T])["proprio"], O[0:T]["proprio"])
L_dyn  = mean(max(tau, d(K_hat, sg(K[1:]))))          # tau floor per step, then the mean
L_rep  = mean(max(tau, d(sg(K_hat), norm(sg(K_hat) + delta_K))))
L_var  = var_floor(K) + var_floor(z_obs)

for s in range(0, T - h, stride):                     # open loop: in the code, all chunks at once
    K_roll = [P^1(sg(K[s])), ..., P^h(sg(K[s]))]      # with a[s], ..., a[s + h - 1]
    L_roll_match += mean(max(tau, d(K_roll, sg(K[s + 1 : s + h + 1]))))
    L_roll       += mse(D(K_roll), O[s + 1 : s + h + 1])

loss = sum(l_term * L_term)                           # LossConfig weights
```

**Not implemented yet** (variants): noise on P's inputs, a rollout horizon that grows during training, change-weighted patch sampling, and carrying K (detached) from one window into the next window of the same episode.

**Starting an episode.** In `KWMDet._init_K` (`model.py`, used by both `init_belief` and `loss`), K starts as unlearned standard-normal draws (`torch.randn`) projected onto `K_norm`'s manifold and runs C iteratively `KWMDetConfig.init_belief_steps` times on the first frame O₀ so the random tokens specialize and bring in the scene over multiple rounds of cross-attention and mixing. Because the initial draw is random noise rather than a prediction, L_rep is skipped during initialization.

**Variants / potential changes for initialization:**
- **Learned Gaussian start** (trained by L_dyn on the first step toward what scenes usually hold).
- **Per-token learned initial values** (breaks symmetry more reliably, at the cost of tying `n_K` to an index).
- **Single-step initialization** (`init_belief_steps = 1`), since C has no hard bit limit on how much one residual can add.
- **Short multi-frame burn-in** over a few frames and actions, matching DINO-WM's 3-frame history.

## Planning

Planning searches over candidate action sequences by rolling P forward from the current state, scoring the imagined states against a goal, and executing the first action of the best sequence. C corrects P's prediction for that action with the observation that follows, and the search runs again (receding-horizon MPC).

### The goal and its cost

For the first tests the goal is an image (plus optionally goal proprioception, matching DINO-WM's α = 1 proprio cost), compared in feature space. The goal frame is encoded by the frozen `DinoV2Encoder` (and normalized/PCA-reduced if target shaping uses those). The cost of a rollout is the distance between `D(K_final, patch_idx)` and those goal tokens, over either all patches (DINO-WM parity) or a fixed 1D `patch_idx` subset per planning step.

Two known limitations of this cost: a goal image also fixes the pusher's final position, and a cost measured only at the end of the horizon is myopic when Push-T needs the pusher to go around the T first. Short horizons with replanning handle much of the second; a learned distance-to-goal head is the real fix.

### Search

CEM samples many action sequences from a Gaussian, scores them, refits the Gaussian to the best few, and repeats. PlaNet, DINO-WM and V-JEPA 2-AC all use it, so it keeps comparisons fair. Each planning step warm-starts from the previous plan, shifted by one step.

Each candidate is rolled out once: the model is deterministic, so there are no sampled worlds to score over, and no uncertainty penalty on the cost.

### Guarding against exploitation

The search will find P's mistakes where it can. For the first tests: clamp and smooth the actions so they stay near what the training data covered, and replan every step. Add an ensemble of P with a disagreement penalty if plans look good when imagined and fail when executed; with a deterministic model, the ensemble is also the only source of uncertainty the planner has.

### Starting settings

The CEM settings are the [method overview's](method_overview.md#starting-settings), with one world per candidate instead of several. That makes the number of P steps per plan the same as DINO-WM's Push-T planner, each over K's tokens instead of DINO-WM's frame history.

## Rollout stability

| Risk | What goes wrong | Mitigations |
| --- | --- | --- |
| Compounding error | P is trained on corrected states but rolled out on its own predictions, and small errors push it off the training distribution | Latent overshooting and L_roll with a horizon that grows during training. Noise on P's inputs. A residual update, so "nothing changes" is the default |
| Moving target | There is no ground-truth K; P's target is whatever C produces, and C is still training | Stop-gradients on opposite sides with different weights (L_dyn and L_rep) |
| Collapse | A constant K is perfectly predictable, so P and C can agree on nothing | Main guard: L_rec against frozen observation tokens. L_prop on agent state. Variance floors on Z (`z_obs`, `z_glob`) and the knowledge tokens |
| Correction shrinkage | L_rep pushes Δ to zero and C stops using the observation | The free-distance floor τ. Lower λ_rep |
| Hidden detail | C encodes detail P cannot predict in small displacements that cost almost nothing | Raise λ_rep. The noisy correction, which turns the distance into an information price |
| Scale drift | Iterating a learned map can explode or shrink K out of the region P was trained on | Idempotent per-token norm (`K_norm`) after P and after C. Track token norms against rollout length |
| Planner exploitation | The search finds sequences where P is wrong in a way that looks like reaching the goal | Short horizons and replanning every step. An ensemble of P with a disagreement penalty. Keep actions near the training data |
| Too many steps | Compounding grows with the number of autoregressive steps | Coarser time steps, each taking a chunk of actions |
| Drift in static quantities | Friction and other episode-level properties live in K, so P can change them mid-rollout | No structural guard. Watch probes of these properties along open-loop rollouts |
| Averaging under uncertainty | P is trained toward C's states with a squared distance, so it predicts the mean of possible outcomes | Not handled; see below |

## What the deterministic version gives up

- **Branching.** Where the future could go more than one way, P learns the mean of C's corrected states. Because the tokens are normalized, the mean of two outcomes is renormalized to a direction between them that corresponds to neither, and it decodes to a blur. In a near-deterministic, fully observed task such as Push-T this costs little; under occlusion or uncertain contact it is the main expected failure.
- **An information price.** The distance prices how far C moves K, not how much it tells K. Without the noisy correction there is no bound on what one step brings in.
- **Matching real and imagined states.** Real states come from C, imagined ones from P's means. Under uncertainty they differ by the spread of outcomes, so the decoder and P see inputs in planning they rarely saw in training.
- **A belief.** There is no representation of what the agent does not know, so planning cannot score candidates over several possible worlds or penalize unpredictable outcomes, except through an ensemble.

These are exactly what the stochastic K-WM adds, which makes the deterministic version its natural ablation.

## Diagnostics

### First diagnostic: rollout error against horizon

Roll P open-loop from a real-loop state, decode each imagined state with D, and compare against the real observations as a function of rollout horizon. Compare against the same curve for the stochastic version's best and average samples.

### Watching for collapse

- Readout attention entropy (enabled via `return_attn=True` on `Corrector` / `PerceptionReadout`) near log of the number of observation tokens (`n_patches + n_proprio`) means the keys have gone uniform.
- Per-dimension standard deviation of `z_obs`, `z_glob`, or of the knowledge tokens falling toward zero.
- Effective rank of K (as in RankMe) shrinking to a few directions.
- L_rec stuck near the error of simply predicting the average observation token.

### Watching the correction

- **Correction size over an episode.** ‖Δ‖ (from `Corrector`'s returned `delta_K`; its training-window mean is logged as `delta_K_norm`) should be large on the first step, small while the world is predictable, and spike at contacts and other surprises.
- **Distance stuck at the floor while L_rec stays high** (`d_dyn` at or below `loss.tau`). C is copying P and ignoring the observation. Lower λ_rep or raise τ.
- **Distance high and open-loop rollouts poor.** C is encoding detail P cannot predict. Raise λ_rep a little, or add the noisy correction.
- **Correction in static scenes.** If ‖Δ‖ stays well above τ every step while nothing moves, C is encoding noise. Lower L_rec's weight relative to the distance terms, or add PCA target reduction.

### Checking what K spends its capacity on

- **Error map.** L_rec per patch, averaged over a batch and shown on the image. The remaining error should sit on hard-to-predict, task-relevant regions.
- **Probes.** A linear, stop-gradient readout of the T block's pose and the pusher's from K. If L_rec falls but these probes do not improve, K is spending its capacity on the wrong things.
- **Blur under ambiguity.** Decode open-loop rollouts through contacts with two plausible outcomes. A blurred T is the averaging failure showing up.

## Comparison with the stochastic K-WM

|  | Deterministic K-WM | Stochastic K-WM |
| --- | --- | --- |
| Models | P, C (with R), D | P, C (with R), F, D |
| How the observation enters K | C writes a residual Δ directly | C picks categorical samples; F folds them in |
| Price of a correction | Squared distance between K̂ and K | KL between C's and P's probabilities |
| Gradient into C from L_rec | Direct | Through a straight-through sample |
| Information per step | Unbounded (bounded with the noisy correction) | At most N_s · n_g · log₂ n_c bits |
| Multiple possible futures | Averaged | One branch per rollout |
| Uncertainty | None (or an ensemble) | Spread of C's probabilities |
| Rollouts per candidate when planning | One | One per sampled world |

The expected result: little difference on fully observed Push-T, and a clear gap wherever the future can branch or the scene is partly hidden.

## Open questions and variants to ablate

Architectural starting defaults (`n_K`, `d_K`, `K_norm`, `init_belief_steps`, and submodule widths/depths/heads/token counts) and the training-loss settings (`LossConfig`) are set in [`kwm/models/kwm_det/config.py`](../kwm/models/kwm_det/config.py); the items below remain open for ablations:

- **Which distance?** Squared distance on normalized tokens is the default plan. Cosine distance ignores the remaining scale entirely, and a per-token Huber loss is less sensitive to a few large corrections at contacts.
- **How to set τ**, given that it has no meaning in bits, whether it should scale with `n_K`, and how it changes under `sphericalnorm` vs. `rmsnorm`/`layernorm`.
- **Is the noisy correction worth it**, and with what σ relative to the token scale?
- **Should C also get the action?** C currently takes `(K̂, obs)` only; passing aₜ is a potential change if inferring episode-level friction needs what was attempted.
- **Global queries in R (`perception.n_glob`).** Compare the implemented global queries against `n_glob = 0` (pure per-knowledge-token readout).
- **Episode initialization.** Compare `torch.randn` + `init_belief_steps` applications of C against a learned Gaussian start, per-token learned initial values, single-step init (`init_belief_steps = 1`), or a short multi-frame burn-in.
- **Normalization ablation.** Compare the three implemented norms (`rmsnorm`, `layernorm`, `sphericalnorm`) and whether SimNorm is worth adding.
- **Decoder targets and proprioception.** `Decoder` currently predicts full-width visual features (`visual_dim`) and proprioception through one shared cross-attention trunk. Open: whether target LayerNorm alone is enough or fixed PCA (64–128) / 2×2 spatial pooling is needed, and whether a separate proprioception readout head or visual-only R (proprio as target only) helps.
- **Training settings not in `LossConfig` yet:** the input-noise scale on P, a horizon schedule for the open-loop rollouts, and change-weighted patch sampling.
