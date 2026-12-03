# Knowledge-State (K) World Model — Stochastic Extension

> **Status: future extension (no code yet).** The repository's main method and current development axis—shared predict-correct filter (`kwm_core`) comparing frozen patch-token grounding (`kwm_patch`) against learned $L_p$ distribution-matched grounding (`kwm_lp`)—live in [method_overview.md](method_overview.md). This document preserves the full stochastic extension (sample slots **Q**, categorical samples **S**, fold model **F**, KL balancing, and multi-world planning) for when branching under uncertainty becomes the focus.

The agent's whole belief lives in one set of continuous knowledge tokens **K**. A prediction model P moves it forward, a correction model C chooses what the observation changes, and a fold model F writes that change into **K** ("P predicts, C corrects").

Working doc (Claude Docs): https://claude.ai/artifact/2uDgCkJvYZ2sFWqPyNJ3Qp

## At a glance

```mermaid
flowchart LR
    Kt["K_t<br/>current belief"] --> P["P · predict<br/>K̂, slots Q, π̂"]
    a["a_t<br/>candidate action"] --> P
    P --> C["C · correct<br/>π from O_t+1"]
    O["O_t+1<br/>frozen encoder"] --> C
    C -->|"sample S ~ π"| F["F · fold<br/>S into K̂"]
    P -->|"K̂, Q"| F
    F --> Kn["K_t+1<br/>updated belief"]
    Kn --> D["D · decode<br/>vs O_t+1: L_rec"]
    Kn -. next step .-> Kt
    P -. "KL between π and π̂: trains P, prices C" .- C
```

When planning, P and F run alone over many candidate actions, with the samples drawn from P's own probabilities. In the real loop, C draws the samples instead, from what the observation that followed the executed action shows.

## Core ideas

Five choices define the method; the sections below develop each one.

- **Predict, then correct.** P imagines the next K from K and a candidate action, with no observation, and is what planning searches over. C takes P's prediction for the action actually taken and corrects it with the observation that followed, rather than rebuilding K from scratch. These are the predict and update steps of a Bayes filter, as in Dreamer's RSSM.
- **Continuous memory, sampled possibilities.** K is made only of continuous vectors, which carry memory reliably over long rollouts. What could turn out more than one way enters through a separate set of sample tokens **S**, each a set of categorical picks. A sample exists for one step: the fold F writes it into K and it is discarded. An imagined rollout samples one coherent branch at each step, so P can imagine several distinct futures instead of blurring them into an average.
- **New information enters only through samples, at a price.** K depends on the observation only through the samples C draws. A KL between C's and P's probabilities prices every pick: it trains P to anticipate C and limits what C lets in. Once folded into K, the new information is predicted from then on, so keeping it costs nothing.
- **Grounded on a fixed target.** A decoder D must recover the frozen encoders' observation tokens O from the folded state. No trained parameter can make O easier to predict, so it is the one target that keeps K from collapsing; every other loss is a stabilizer.
- **Sets of tokens, sized freely.** K and S are both unordered sets, and their sizes are independent. Each knowledge token reads the observation by querying the encoder tokens where it expects its content to be, through the perception readout R. The sample slots are made fresh at each step from the prediction, so their number can change without retraining.

Slow properties of the world such as friction have two homes: the network weights, when they are fixed across the dataset, or K, re-inferred from scratch each episode when they vary. Nothing stops P from changing them mid-rollout.

## Notation

Bold capitals are sets of tokens. A hat marks what P produces before the observation.

### States and tokens

| Symbol | Name | What it is |
| --- | --- | --- |
| **K**ₜ | Knowledge state | Unordered set of N_k continuous knowledge tokens kⁱ ∈ ℝ^d: what the agent knows about itself and the world after seeing **O**ₜ |
| **K̂**ₜ₊₁ | Predicted knowledge state | P's prediction of the next knowledge tokens from **K**ₜ and aₜ, before any sample is folded in |
| **Q**ₜ₊₁ | Sample slots | Unordered set of N_s continuous slot vectors qʲ ∈ ℝ^d, made from **K̂**ₜ₊₁ and fresh noise. They say which part of the prediction each sample is about, and carry no information from the observation |
| **S**ₜ₊₁ | Sample tokens | One per slot: sʲ ∈ {0,1}^(n_g × n_c), n_g groups each a one-hot pick from n_c options. Drawn from C's probabilities in the real loop, from P's when imagining. Folded into **K** and then discarded |
| aₜ | Action | A plain vector in ℝ^(d_a), such as an end-effector delta, so it stays lowercase |
| **O**ₜ | Observation tokens | Outputs of frozen encoders in any modality (image patches, text, audio). Fixed, and the target of the grounding loss |
| **Z**ₜ₊₁ | Perception tokens | Read out of **O**ₜ₊₁ by queries from **K̂**ₜ₊₁: one per knowledge token. Learned, and only ever an input to C |

### Probabilities

| Symbol | Name | What it is |
| --- | --- | --- |
| π̂ₜ₊₁, πₜ₊₁ | P's and C's probabilities | Per slot and group, over the n_c options: from P before the observation, from C after it. Kept beside the state, never folded into it |

### Models

| Symbol | Name | Signature | Role |
| --- | --- | --- | --- |
| P | Prediction model | (**K̂**ₜ₊₁, **Q**ₜ₊₁, π̂ₜ₊₁) = P(**K**ₜ, aₜ, εₜ₊₁) | Predict step: the next knowledge tokens, the sample slots and P's probabilities. Searched over candidate actions when planning |
| C | Correction model | πₜ₊₁ = C(**K̂**ₜ₊₁, **Q**ₜ₊₁, **O**ₜ₊₁) | Correction step: C's probabilities for each slot, from the observation. The perception readout R is its first stage |
| F | Fold model | **K**ₜ₊₁ = F(**K̂**ₜ₊₁, **Q**ₜ₊₁, **S**ₜ₊₁) | Writes the samples into the predicted knowledge tokens. The same F serves the real loop and imagination, and never sees the observation |
| R | Perception readout | **Z**ₜ₊₁ = R(**K̂**ₜ₊₁, **O**ₜ₊₁) | Lets each predicted knowledge token query the observation tokens |
| D | Observation decoder | D(**K**), compared against **O** | Predicts observation tokens from a knowledge state. The main guard against collapse, and the planning cost |

**Sizes.** N_k knowledge tokens in ℝ^d, and N_s sample slots, each with n_g groups of n_c options. N_k and N_s are independent. The starting sizes are N_k = 64, N_s = 16, n_g = 8 and n_c = 16, all tunable.

### Time convention

Each time step runs **O**ₜ → **K**ₜ → aₜ: the agent sees, knows, then acts. **K**ₜ is the knowledge after seeing **O**ₜ, aₜ is the action chosen from it, and **O**ₜ₊₁ is the observation that follows that action:

```
O₀ K₀ a₀ | O₁ K₁ a₁ | O₂ K₂ a₂ | ...
```

One filter step crosses a boundary between steps. P predicts from **K**ₜ and a candidate action aₜ, and C corrects that prediction, for the action actually taken, with the observation that followed it:

```
Kₜ ──P(·, aₜ, εₜ₊₁)──▶ K̂ₜ₊₁, Qₜ₊₁, π̂ₜ₊₁ ──C(·, Oₜ₊₁)──▶ πₜ₊₁ ──sample, F──▶ Kₜ₊₁
```

- **An action carries the index of the step it is chosen in.** A policy chooses aₜ from **K**ₜ, as in RL, and planning from **K**ₜ over a horizon of H steps searches over aₜ, …, aₜ₊H₋₁ and executes aₜ. This matches the Push-T data, where the action stored with frame t is the one taken after seeing it.
- **An observation carries the index of the step it shows.** **O**ₜ₊₁ is a picture of the world at t+1, so the knowledge about t+1 includes it.
- **The first step has no action.** Nothing leads into **O**₀, so **K**₀ is the learned start corrected with **O**₀.
- **The other common convention draws the boundaries differently.** Robotics filtering texts such as *Probabilistic Robotics* index an action by the step it leads into, so each step runs aₜ → **O**ₜ → **K**ₜ. The events are the same; only the actions are relabeled, and their aₜ₊₁ is this aₜ:

  ```
  This doc:  O₀ K₀ a₀ | O₁ K₁ a₁ | O₂ K₂ a₂ | ...
  Other:     O₀ K₀ | a₁ O₁ K₁ | a₂ O₂ K₂ | ...
  ```

  This doc keeps the action in the step it is chosen in, which is what RL and the Push-T data use. The cost is that a filter step mixes indices: aₜ is labeled with the step it was chosen in, and **O**ₜ₊₁ with the step it shows.

εₜ₊₁ is the noise that seeds the slots for the step that ends at t+1. Without the hat, π is C's version, made once the observation arrives.

## Knowledge state K

K holds everything the agent knows about itself and the world. It is an unordered set of N_k continuous tokens:

$$
\mathbf{K}_t = \{\mathbf{k}_t^{1}, \dots, \mathbf{k}_t^{N_k}\}, \qquad \mathbf{k}_t^{i} \in \mathbb{R}^{d}
$$

Each token is normalized after every update, so iterating P cannot move it out of the region it was trained on.

### Uncertainty lives in the samples, not in K

K itself is deterministic given its inputs. Whatever could turn out more than one way, such as which way the T rotates or whether an occluded object is still there, is a choice among options in a sample token, made fresh at each step and folded in. PlaNet found both parts are needed: a purely stochastic state forgets over long horizons, and a purely deterministic one cannot branch. Here the memory is K and the branching is S.

### Folding a sample, not the probabilities

P gives probabilities π̂ for each slot's groups, and C gives its own probabilities π after seeing the observation. F folds a sample from them into K, never the probabilities themselves:

- **A sample is one coherent world.** Probabilities are per group, so folding them in would allow combinations that never happen. P would then predict the future of a blend of worlds, which brings back averaging.
- **A sample is a bottleneck.** A pick from n_c options carries at most log₂ n_c bits, so one step can add at most N_s · n_g · log₂ n_c bits to K. Probabilities are real numbers and would let C pass anything into the state unpriced.

The probabilities live beside the state instead. π̂ can be recomputed from the prediction at any time. C's latest π are kept with the current belief: their spread is what the agent does not know, and planning samples starting worlds from them.

### Categorical groups

The groups are categorical rather than Gaussian because a group can split its probability between distinct options, so a sample can pick between futures with several outcomes. DreamerV3 also found categoricals more stable to train. Sampling uses a straight-through gradient and a 1% uniform mix, so no option ever has zero probability. A starting size is n_g = 8 groups of n_c = 16 options per slot, 32 bits per slot per step. With N_s = 16 slots that is at most 512 bits per step. All three are to be tuned.

In a deterministic world the method needs no change: P's probabilities sharpen to one option per group, C agrees, and the model behaves like a deterministic one with a little sampling noise. A camera view still leaves things the agent cannot know, such as sub-pixel contact details that decide which way the T rotates, and the samples capture those.

### What K holds

| Component | What it holds | Where it lives |
| --- | --- | --- |
| Agent state | The currently known state of the agent, e.g. pusher position, joint angles | K |
| Known world state | What the agent knows about the world, including slow properties such as friction when they vary between episodes | K |
| Unknown world state | What the agent does not know | Slots and groups where C's probabilities π are spread out |
| Possible world state | What may be there or happen | Samples from π for the present, from π̂ for imagined futures, each folded into K̂ |
| Expected observation | What the agent should be seeing | D applied to K |

### The belief and one world drawn from it

Folding a sample commits K to one world. The full belief after seeing **O**ₜ₊₁ is therefore (**K̂**ₜ₊₁, **Q**ₜ₊₁, πₜ₊₁): the prediction, the slots, and C's probabilities. **K**ₜ₊₁ is one world drawn from it. The real loop carries that one world forward; planning draws several from the same belief.

### K is a set, with a fixed number of tokens

A token's index carries no meaning; its content says what it holds. Attention without positional embeddings is permutation-equivariant, so P, C, F and D treat K as a set naturally. Each token keeps its identity over time because P and F update it in place: token i at t is the same token at t+1.

This version uses a fixed set of N_k = 64 tokens, all always active. Push-T has only three things to track (the agent, the T block and the goal), but one token per object is likely too coarse for its success test, which needs the T's position within 20 pixels and its angle within π/9. DINO-WM's own encoder ablation points the same way: a single global DINOv2 token reached 0.44 success where the full patch grid reached 0.90 (paper Table 2). DINO-WM's state is 196 DINOv2 patch tokens of 384 dimensions per frame (it resizes 224×224 frames to 196×196, a 14×14 grid), with a 3-frame history, so 588 tokens in all. K-WM uses the same 196×196 resize and 14×14 = 196 patch tokens on Push-T so both models train and plan on the exact same cached features. Sixty-four tokens is on the order of a 2×2 pooled patch grid (49 for 14×14, 64 for 16×16) while staying a set. P and F run hundreds of thousands of times per plan, and attention over 64 tokens costs far less per step than DINO-WM's ViT over 588. N_k is tunable, and the DINO-WM comparison sweeps 16, 64 and 196, the last matching one frame's patch count. Two practical costs remain:

- **Reading values out needs a content query.** A readout head, for example for the pusher's position, holds a learned query that attends over K to find the right token, as in Perceiver IO's output queries.
- **Symmetry must be broken.** Identical tokens under an equivariant update stay identical forever. K's tokens start an episode as draws from a learned Gaussian, so they differ, and N_k can change without retraining; the first correction on **O**₀ tells them apart. Giving each token its own learned initial value breaks the symmetry more reliably, at the cost of tying N_k to an index, and is the fallback.

With a fixed set, per-token losses need no matching. A gated pool, where tokens are switched on and off, is left for multi-object scenes.

## Sample slots and sample tokens

The samples are their own set, so their number need not match the number of knowledge tokens. Two problems have to be solved for that: P's slot j and C's slot j must be the same slot, so the KL compares like with like, and a one-hot pick must become something attention can read.

### Slots made from the prediction

P makes the slots after predicting K̂, with Slot Attention: N_s initial slot vectors are drawn from a learned Gaussian with the noise εₜ₊₁, then refined by a few iterations of attention over K̂ₜ₊₁, with the softmax taken over slots so that slots compete for different parts of K̂:

$$
\mathbf{Q}_{t+1} = \mathrm{SlotAttn}(\hat{\mathbf{K}}_{t+1}, \boldsymbol{\varepsilon}_{t+1}), \qquad \mathbf{Q}_{t+1} = \{\mathbf{q}^{1}, \dots, \mathbf{q}^{N_s}\}
$$

- **A true set.** The noise breaks the symmetry between slots, and no slot has an index. N_s is only the number of initial slots drawn, so it can change between runs, grow during training, or differ at test time.
- **P and C agree on the slots by construction.** Both read the same **Q**ₜ₊₁, so π̂ʲ and πʲ are about the same slot and the KL is well defined. The noise is drawn once per step and shared by P, C and F.
- **The slots carry nothing from the observation.** **Q** depends only on K̂ and the noise, so F can use it freely as each sample's identity.
- **Starting size.** N_s = 16 slots over N_k = 64 knowledge tokens, about four tokens per slot. Slot Attention divides a set poorly when there are only a few tokens to compete over, which is one more reason for the larger K. Sixteen slots give 512 bits per step, enough for several things to change at once, and idle slots are expected and cost nothing. N_s is tunable, and the DINO-WM comparison sweeps 8, 16 and 32.

### Embedding a pick

Each group has a learned table of n_c vectors, Eᵍ ∈ ℝ^(n_c × d). A one-hot pick passed through that table is a lookup, and the sample token's embedding is the sum over groups, added to its slot:

$$
\mathbf{e}^{j} = \sum_{g=1}^{n_g} {\mathbf{E}^{g}}^{\top} \mathbf{s}^{j,g}, \qquad \tilde{\mathbf{s}}^{j} = \mathbf{q}^{j} + \mathbf{e}^{j}
$$

With the straight-through sample, gradients reach both the tables and the probabilities. After this step each sample is an ordinary vector in ℝ^d, and attention reads it like any other token.

## Predict, correct, fold: P, C and F

Three learned models take the knowledge state forward one step, in sequence. P predicts the next state from an action alone. When the observation arrives, C gives probabilities for each slot, a sample is drawn from them, and F folds it into P's prediction, rather than starting again from Kₜ. P and C are the predict and update steps of a Bayes filter and match Dreamer's RSSM; F is where the update is written.

|  | Prediction model P | Correction model C | Fold model F |
| --- | --- | --- | --- |
| Filter step | Predict | Correct | Write the correction |
| Inputs | Kₜ, a candidate action aₜ, slot noise εₜ₊₁ | K̂ₜ₊₁ and Qₜ₊₁ for the action actually taken, and the observation Oₜ₊₁ that followed | K̂ₜ₊₁, Qₜ₊₁ and the sample tokens Sₜ₊₁ |
| Outputs | K̂ₜ₊₁, Qₜ₊₁ and probabilities π̂ₜ₊₁ | Probabilities πₜ₊₁ | Kₜ₊₁ |
| Sees the observation | No | Yes | No |
| Used for | Imagined rollouts searched over when planning | Choosing the samples as observations arrive, to track the real state | Both loops, identically |

### Prediction model P

P rolls knowledge forward from a potential action, with no observation. The actions given to P are candidates searched over when planning, not actions already taken:

$$
(\hat{\mathbf{K}}_{t+1}, \mathbf{Q}_{t+1}, \hat{\boldsymbol{\pi}}_{t+1}) = \mathcal{P}(\mathbf{K}_t, \mathbf{a}_t, \boldsymbol{\varepsilon}_{t+1})
$$

P works in three stages:

1. **Update.** A residual update of every knowledge token from Kₜ and aₜ, then normalization, gives K̂ₜ₊₁. "Nothing changes" is the default.
2. **Slots.** Slot Attention over K̂ₜ₊₁, seeded by εₜ₊₁, gives Qₜ₊₁.
3. **Probabilities.** A head in which each slot attends over K̂ₜ₊₁ outputs n_g × n_c logits per slot, and a softmax per group with the 1% uniform mix gives π̂ₜ₊₁.

Everything P knows about the next outcome is in K̂ and Q, and C conditions on the same K̂ and Q, so the gap between their probabilities measures exactly what the observation added. In a multi-step imagined rollout, a sample is drawn from π̂, folded in by F, and P is applied to the result, so each rollout follows one coherent branch.

### Correction model C

C gives probabilities for each slot from P's prediction for the action actually taken and the observation that followed it:

$$
\boldsymbol{\pi}_{t+1} = \mathcal{C}(\hat{\mathbf{K}}_{t+1}, \mathbf{Q}_{t+1}, \mathbf{O}_{t+1}), \qquad \mathbf{S}_{t+1} \sim \boldsymbol{\pi}_{t+1}
$$

C works in two stages:

1. **Look.** The perception readout R turns the observation tokens into perception tokens, one per knowledge token. Its queries come from K̂ₜ₊₁, so each token looks where P expects its content to be.
2. **Correct.** A head in which each slot attends over the predicted knowledge tokens and their perception tokens outputs logits per slot, and a softmax per group with the 1% uniform mix gives π.

$$
\mathbf{Z}_{t+1} = \mathcal{R}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1}), \qquad \boldsymbol{\pi}_{t+1} = \mathrm{head}(\mathbf{Q}_{t+1}, \hat{\mathbf{K}}_{t+1}, \mathbf{Z}_{t+1})
$$

**C outputs only probabilities.** It has no way to change K except by choosing the sample. A ball C is sure of becomes a confident pick in some slot, and F writes it into K at once. The route matters because the KL terms price only what passes through the samples. If C could write K directly, it would put everything there for free: the samples and the KL would go unused, P would never learn to anticipate C's changes, and imagined rollouts would drift into states the decoder never saw.

When P's prediction is right, π matches π̂ and C adds nothing; the difference between them is C's correction, in the spirit of the Kalman update.

- **The action is optional for C.** K̂ₜ₊₁ already accounts for aₜ. Pass it to C as well only if knowing what was attempted helps: C is the only place an episode's friction can be inferred, and a push that moved nothing says something about it.
- **Missing observations are easy.** With no observation at a step, P's prediction stands: the sample is drawn from π̂ instead of π.

### Fold model F

F writes the sample tokens into the predicted knowledge tokens:

$$
\mathbf{K}_{t+1} = \mathcal{F}(\hat{\mathbf{K}}_{t+1}, \mathbf{Q}_{t+1}, \mathbf{S}_{t+1})
$$

1. **Embed.** Each sample becomes a vector s̃ʲ = qʲ + eʲ, as above.
2. **Attend.** Each predicted knowledge token queries the embedded samples by cross-attention and adds the result as a residual.
3. **Mix.** A self-attention layer over the knowledge tokens lets them pass the update between each other.
4. **Normalize** each token, as after P's update.

With no positional embeddings, F is permutation-equivariant over K and permutation-invariant over S, so either set can be resized.

Two properties of F carry the method:

- **F never sees the observation.** K̂, Q and the embedding tables carry nothing from O, so K depends on the observation only through the picks in S, and every bit that enters is priced.
- **One F for both loops.** The real loop and imagination fold their samples with the same F, so imagined states come from the same map the real loop trains, and F must use its samples in imagination because the real loop needs them to land. Two separate fold functions would lose both properties.

## Observations and perception

The model handles two kinds of tokens, kept strictly apart. Observation tokens O are the actual observations: outputs of frozen pretrained encoders, in any modality. Perception tokens Z are what the model reads out of them, one per knowledge token.

| Tokens | Symbol | What they are | Learned? | Role |
| --- | --- | --- | --- | --- |
| Observation tokens | Oₜ = {Oₜᵐ} | Frozen encoder outputs for each modality m: image patch embeddings, text-encoder tokens, audio-encoder tokens | No | Input to the perception readout, and the fixed target of the grounding loss |
| Perception tokens | Zₜ₊₁ | Read out of Oₜ₊₁ by cross-attention queried from P's prediction K̂ₜ₊₁: one per knowledge token | Yes | Input to C only; never a training target |

The first test uses one modality, the patch tokens of a frozen vision encoder: DINOv2 ViT-S, the encoder DINO-WM plans Push-T with. V-JEPA 2 comes in once motion matters.

### The perception readout R

R is the first stage of C:

$$
\mathbf{Z}_{t+1} = \mathcal{R}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1})
$$

1. Encode each available modality m with its frozen encoder, giving Oₜ₊₁ᵐ ∈ ℝ^(N_m×d_m).
2. Add position and modality embeddings to every observation token, and project each modality to a shared key and value width.
3. Each predicted knowledge token issues a query ("this is what I am looking for, and where I expect it now"). The query is compared against the keys of all observation tokens and returns a weighted mix of their values.
4. The result is one perception token per knowledge token, paired one-to-one with the tokens of K̂.

Because the encoders are frozen, observation tokens can be precomputed and cached, so only P, C, F and the decoder heads are trained.

### Vision encoder options

| Encoder | Tokens per frame | Parameters | Notes |
| --- | --- | --- | --- |
| DINOv2 ViT-S/14 — first test | 196 × 384 at 196×196 | 21M | Used by DINO-WM, which resizes 224×224 frames to 196×196 and plans on Push-T from frozen patch features; K-WM uses the same pipeline so both share one cache. About 150 KB per frame cached at FP16, roughly a fifth of V-JEPA 2's. Image-only |
| V-JEPA 2 (ViT-g) — once motion matters | 256 × 1408 (16×16 map at 256×256) | ~1B | Pretrained on 1M+ hours of video. A clip encoder, so check how V-JEPA 2-AC feeds it single frames |
| I-JEPA ViT-H/14 | 256 × 1280 at 224×224 | 631M | Image-only, no notion of motion |

## Training objective

The main defense against collapse is a grounding loss: the decoder D reads the folded knowledge state and must recover the actual observation tokens O, not the perception tokens Z. O comes from frozen encoders, so no trained parameter can make it easier to predict. The other terms are stabilizers around this one.

$$
\mathcal{L} = \mathcal{L}_{rec} + \lambda_{roll}\,\mathcal{L}_{roll} + \lambda_{dyn}\,\mathcal{L}_{dyn} + \lambda_{rep}\,\mathcal{L}_{rep} + \lambda_{prop}\,\mathcal{L}_{prop} + \lambda_{var}\,\mathcal{L}_{var}
$$

### Why collapse is possible

Constant values in the readout map every observation to the same vector, so Z carries no information. Once Z is blind, C cannot keep K informative, and a constant K perfectly satisfies any loss that compares only learned quantities, such as P's probabilities against C's. The rule: learned quantities (Z, K) may be inputs, but at least one target must be fixed. That target is O.

### Loss terms

| Term | Compares | Role |
| --- | --- | --- |
| Observation reconstruction, L_rec | D applied to the folded state Kₜ₊₁, against normalized, stop-gradient Oₜ₊₁ | Main collapse guard. Trains P through K̂, C through the straight-through sample, and F |
| Best-of-N rollout, L_roll | D applied to N imagined open-loop rollouts from the same belief; only the rollout closest to the real observations counts | Grounds long open-loop rollouts without punishing other plausible branches. Low weight; horizon grows during training |
| Dynamics, L_dyn | KL from C's probabilities π (stop-gradient) to P's π̂, per slot and group | Trains P to put probability on every outcome C actually sees |
| Representation, L_rep | The same KL with P's probabilities under stop-gradient | Nudges C to stay predictable, so it does not encode details P could never anticipate |
| Proprioception, L_prop | A content-based readout head on K against measured agent state (pusher position in Push-T) | Grounds the agent-state content of K in real values |
| Variance floor, L_var | Per-dimension standard deviation of Z and of the knowledge tokens across the batch, for each token, against a threshold | Backstop against constant perception or knowledge tokens |

Starting weights: λ_dyn = 0.5, λ_rep = 0.1, with L_rec, L_prop and L_var at 1. λ_roll is set per run.

### The KL terms

The KL compares P's and C's probabilities slot by slot and group by group: zero when they match, growing when C lands on options P thought unlikely. It is computed once and used twice, with the stop-gradient on a different side each time. DreamerV3's weights are a good start. This balancing replaces an EMA copy of C as the way to give P a stable target; the EMA copy stays a fallback.

**Free bits.** The KL is clipped below a floor so its gradient switches off once P and C roughly agree. The floor is set per slot, so changing N_s does not change what a bit costs; start at 0.0625 nat per slot, which is 1 nat per step in total at the starting N_s = 16 (DreamerV3's total) and scales with N_s from there. Without the clip the KL wins early in training, squashes the samples to "always say what P says", and C stops using the observation.

### Training P's imagined rollouts

- **No plain observation loss on P's imagined states.** Decoding one imagined state against the real next observation would punish a rollout that sampled one branch whenever the data took another, so P would learn to stop branching. P learns its probabilities only through the KL. Its prediction K̂ is still grounded every step, because the real-loop state is F(K̂, Q, S) and L_rec on it trains P's prediction directly.
- **Best of N for long rollouts.** Imagine N futures from the same belief and apply the decoder loss only to the one closest to what happened. Samples that never win can go stale; a small loss on all samples, or watching the entropy of P's probabilities, guards against that.
- **Multi-step accuracy.** If open-loop rollouts drift, add PlaNet's latent overshooting: the same KL between P's k-step prediction and C's probabilities k steps later, at a lower weight. This needs the k-step slots to match C's, so make both from the same imagined K̂ and noise.

### The observation decoder D

For each target observation token, D forms a query from that token's position and modality embedding, attends over K, and predicts the token's frozen features. Each step predicts a subset of tokens, half chosen at random and half by how much they changed.

### Shaping the grounding target

L_rec is the only grounding loss, so what it rewards is what K holds. Anything constant across the dataset costs K nothing, because D learns it as background. The cost is variation that does not matter, such as lighting or sensor noise, which K must encode for D to reproduce it.

- **Normalize the targets.** LayerNorm each target token, with no learned parameters, so the loss starts near 1 per element and the KL weights mean something relative to it.
- **Shrink each token with a fixed PCA.** Keep the top 64 to 128 components, computed once over the cached dataset.
- **Weight toward what changes.** Half the sampled patches by change since the last frame, half at random, so static but relevant things stay answerable.
- **In reserve: fewer target tokens.** Averaging 2×2 neighboring patches turns 196 tokens (14×14) into 49 (or 256 into 64 for a 16×16 encoder).

## Training loop

Training runs over single episodes, with backpropagation through a window of a few dozen steps. Each real step runs in this order:

1. P predicts K̂, makes the slots Q and gives its probabilities π̂, with noise added to its inputs.
2. C reads the next observation and gives its probabilities π, and a sample S is drawn from them.
3. F folds the sample into K̂.
4. The decoder and proprioception losses ground the folded state, and the KL terms train P and price C's correction.
5. Every few steps, a best-of-N imagined rollout adds L_roll.

Noise on P's inputs, a residual update and per-step normalization of the knowledge tokens carry three of the rollout-stability mitigations.

**Starting an episode.** The knowledge tokens start as draws from a learned Gaussian. P makes slots from them, and its probabilities say what scenes usually hold. One correction on the first frame O₀ draws a sample from C's probabilities, and F folds it in. The KL terms apply to this first step too, so the start is trained like any other step.

The first step has to bring in the whole scene, and one step can add at most N_s · n_g · log₂ n_c bits, 512 at the starting sizes. Because the slots are a set, the first step can draw more slots than later steps. K can also start from a short burn-in of a few frames and actions, as DINO-WM conditions on frame history.

## Planning

Planning searches over candidate action sequences by rolling P and F forward from the current belief, scoring the imagined states against a goal, and executing the first action of the best sequence. C corrects P's prediction for that action with the observation that follows, and the search runs again (receding-horizon MPC).

### The goal and its cost

For the first tests the goal is an image, compared in feature space. The goal frame is encoded by the frozen encoder and normalized and PCA-reduced like the grounding target. The cost of a rollout is the distance between D applied to its final imagined state and those goal tokens, over a fixed subset of patches per planning step, for example 64. This needs no extra training and makes the comparison with DINO-WM direct.

| Goal option | How it works | Strength | Weakness |
| --- | --- | --- | --- |
| Goal image, feature space (first tests) | Distance between D(final imagined state) and the goal frame's normalized tokens | No extra training; comparable with DINO-WM | Fixes everything in the image, including where the pusher ends up; decoding costs compute |
| Goal image, K-space | Run C and F on the goal frame from the learned start, compare K directly | No decoding at plan time | Tokens may bind to objects differently; different sampled worlds blur a raw distance |
| Learned goal head | A head on K that predicts, for example, the number of steps to the goal | Can see past local minima | Needs its own training signal |

Two known limitations of the feature-space cost: a goal image also fixes the pusher's final position, and a cost measured only at the end of the horizon is myopic when Push-T needs the pusher to go around the T first. Short horizons with replanning handle much of the second; a learned distance-to-goal head is the real fix.

### Search

CEM samples many action sequences from a Gaussian, scores them, refits the Gaussian to the best few, and repeats. PlaNet, DINO-WM and V-JEPA 2-AC all use it, so it keeps comparisons fair. MPPI is a smoother alternative. Each planning step warm-starts from the previous plan, shifted by one step.

### Sampled futures: the same worlds for every candidate

Each candidate is scored over N sampled futures. The planner draws one set of N worlds per planning step and scores every candidate against the same N worlds (common random numbers), so differences in score come from the actions alone.

| Sampled | From | Random numbers |
| --- | --- | --- |
| Starting world | A sample from C's latest probabilities π, folded into the current prediction K̂: what the agent is unsure of now | One set per world, shared by all candidates |
| Slot noise at each imagined step | The learned slot Gaussian | One set per world and step, shared by all candidates |
| Sample at each imagined step | P's probabilities π̂ | One set per world and step, shared by all candidates |

A candidate's N costs are then combined. Start with the mean plus a small β times the standard deviation, which penalizes unpredictable outcomes, and compare against β = 0.

### Guarding against exploitation

The search will find P's mistakes where it can. For the first tests: clamp and smooth the actions so they stay near what the training data covered, and replan every step. Add an ensemble of P with a disagreement penalty if plans look good when imagined and fail when executed.

### Starting settings

| Setting | Start at |
| --- | --- |
| Candidates per iteration | 300 |
| Elites | 30 |
| CEM iterations | 30 |
| Worlds per candidate | 4 |
| Horizon | 5 action chunks |
| Patches in the cost | 64 |

Thirty iterations matches DINO-WM's Push-T planner (300 × 30 × 5 = 45,000 model steps per plan). With 4 worlds per candidate, K-WM takes 300 × 4 × 30 × 5 = 180,000 P and F steps per plan, each over 64 knowledge tokens, plus 36,000 decoder calls. The DINO-WM comparison also runs both methods at 4 iterations as an ablation.

## Rollout stability

Rolling K forward with P and F is an autoregressive rollout of a continuous latent state, so errors compound. The P/C pair matches Dreamer's RSSM, so most failure modes have known fixes.

| Risk | What goes wrong | Mitigations |
| --- | --- | --- |
| Compounding error | P is trained on states folded from C's samples but rolled out on states folded from its own, and small errors push it off the training distribution | Latent overshooting with a horizon that grows during training. Noise on P's inputs. A residual update, so "nothing changes" is the default |
| Moving target | There is no ground-truth K; P's target is whatever C produces, and C is still training | Stop-gradients on opposite sides with different weights (L_dyn and L_rep) |
| Collapse | A constant K is perfectly predictable, so P and C can agree on nothing | Main guard: L_rec against frozen observation tokens. The priced sample bottleneck. L_prop on agent state. Variance floors on Z and the knowledge tokens |
| Scale drift | Iterating a learned map can explode or shrink K out of the region P was trained on | Normalize each knowledge token after P's update and after F (SimNorm, LayerNorm or a sphere projection). Track token norms against rollout length |
| Fold ignores its samples | F learns to pass K̂ through almost unchanged, so imagined rollouts stop branching | One F for both loops, so the real loop's need for C's samples to land keeps F using them. Check that one K̂ folded with different samples decodes differently |
| Slot collapse | Several slots bind to the same part of K̂ and carry the same pick | Slot Attention's softmax over slots and a few refinement iterations. Watch for slots with nearly identical probabilities |
| Planner exploitation | The search finds sequences where P is wrong in a way that looks like reaching the goal | Short horizons and replanning every step. An ensemble of P with a disagreement penalty. Keep actions near the training data |
| Too many steps | Compounding grows with the number of autoregressive steps | Coarser time steps, each taking a chunk of actions |
| Drift in static quantities | Friction and other episode-level properties live in K, so P can change them mid-rollout | No structural guard. Watch probes of these properties along open-loop rollouts; the residual update makes leaving them alone the default |
| Averaging under uncertainty | A deterministic P trained with L1/L2 predicts the mean of possible outcomes | Handled by the samples: each rollout folds in one branch |
| Belief certainty | Without observations, belief should get less certain | Handled by C's probabilities π: spread-out slots and groups are what the agent does not know |

## Diagnostics

### First diagnostic: rollout error against horizon

Roll P and F open-loop from the belief, decode each imagined state with D, and compare against the real observations as a function of rollout horizon. With several samples per start, plot both the best and the average sample. A small best error with a large average means P has found the real branches; both large means it has not.

### Watching for collapse

- Readout attention entropy near log of the number of observation tokens means the keys have gone uniform.
- Per-dimension standard deviation of Z or of the knowledge tokens falling toward zero.
- Effective rank of K (as in RankMe) shrinking to a few directions.
- L_rec stuck near the error of simply predicting the average observation token.

### Watching the samples

- **KL stuck at the free-bits floor while L_rec stays high.** C is copying P and ignoring the observation. Lower the KL weights or raise the free bits.
- **KL high and open-loop rollouts poor.** C is encoding detail P cannot predict. Raise λ_rep a little.
- **Option usage.** If most groups use only one or two of their n_c options across a batch, the samples are effectively deterministic; fewer, wider groups often help.
- **Active slots.** Count the slots whose π differs from π̂ or whose probabilities are not sharp. Idle slots are expected and make adding slots safe; if every slot is always active, N_s is too small.
- **Slot duplication.** Slots with nearly identical probabilities across a batch mean they have bound to the same thing.
- **Fold sensitivity.** Fold one K̂ with several different samples and decode each. If the decoded observations barely differ, F is ignoring its samples.
- **Entropy of P's probabilities.** It should be sharp where the world is predictable, such as the pusher, and spread only where it is not, such as contact outcomes.

### Checking what K spends its capacity on

- **Error map.** L_rec per patch, averaged over a batch and shown on the image. The remaining error should sit on hard-to-predict, task-relevant regions.
- **Probes.** A linear readout of the T block's pose and the pusher's from K. If L_rec falls but these probes do not improve, K is spending its capacity on the wrong things.
- **KL in static scenes.** If the samples keep paying KL every step while nothing moves, C is encoding noise. Lower L_rec's weight relative to the KL, or cut the PCA further.

## Open questions

### Design

- **Does uncertainty survive more than one step?** F folds one sample into K, so after the fold neither P nor C can tell a confident pick from a lucky draw. Under occlusion the belief can lock onto one guess, and nothing penalizes that until the object reappears. Folding the probabilities π themselves is not an option, since real numbers from C would bring the observation in unpriced. Options: carry M belief particles in the real loop, fold a coarsely quantized entropy of each group beside its sample and price it, or accept Dreamer's behavior and test it with an occlusion diagnostic.
- **Should C's logits be a residual on P's?** C's head reads K̂, Q and Z but not π̂, so "C adds nothing when P is right" must be learned rather than being the default. One option: C's logits = P's logits + a learned correction.
- **Should C also get the action?** C is the only place an episode's friction can be inferred, and what was attempted matters for that.
- **Should the slots read the observation directly?** C's head now reads the perception tokens, which are per knowledge token. Letting each slot query the observation tokens itself would let a slot look for something no knowledge token expected.
- **How many slots, groups and options?** N_s, n_g and n_c set the bits per step together; the split between them is open. Whether the first step of an episode should draw more slots is part of this.
- **Should the knowledge tokens start from noise or from per-token learned values?** Noise keeps N_k resizable; per-token values break the symmetry more reliably.
- **Which normalization for the knowledge tokens** (SimNorm, LayerNorm or a sphere projection), and the variance-floor threshold to match it. A floor set too high for the normalization is always active, and it forces noise into tokens that hold something truly constant, such as Push-T's fixed goal.

### Training details

- Should the KL use the same 1% uniform mix as the sampling? DreamerV3 applies it in both places; without it the KL can spike when C picks an option P gave near-zero probability.
- Action chunk size, and how a chunk enters P.
- Values still to set: d, the number of Slot Attention iterations, λ_roll and its horizon schedule, the input-noise scale, the PCA size, and the scale of L_prop. N_k = 64, N_s = 16 and 0.0625 free nats per slot are starting values, to be tuned.

### Perception

- How does V-JEPA 2-AC feed single frames to a clip encoder?
- Which text or audio encoders to add, and, if a VLM is used, which layers and tokens to take?

### Planning

- How should a learned distance-to-goal head be trained, so the cost can see past local minima of the feature distance?

### Experiments

- What is the DINO-WM comparison: dataset, success metric, matched planning budget, and ablations?
- Which further test scenarios, beyond fully observed Push-T, show the object-permanence benefit, preferably ones with DINO-WM pretrained checkpoints?
