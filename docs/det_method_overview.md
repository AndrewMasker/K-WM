# Deterministic Knowledge-State (K) World Model — Method

The agent's whole belief lives in one set of continuous knowledge tokens **K**. A prediction model P moves it forward from an action, and a correction model C writes what the observation changes directly into P's prediction ("P predicts, C corrects"). A distance between P's prediction and C's corrected state trains P to anticipate C and keeps C's corrections small.

This is the deterministic variant of K-WM: no sample tokens, no probabilities and no fold model. It is the simplest version of the method, and the baseline the stochastic version is compared against.

Everything this doc does not change (the starting sizes, the encoders, the decoder's targets and the planner's settings) is as in [method_overview.md](method_overview.md), and those numbers live there only.

## At a glance

```mermaid
flowchart LR
    Kt["K_t<br/>current belief"] --> P["P · predict<br/>K̂"]
    a["a_t<br/>candidate action"] --> P
    P --> C["C · correct<br/>K = norm(K̂ + Δ)"]
    O["O_t+1<br/>frozen encoder"] --> C
    C --> Kn["K_t+1<br/>updated belief"]
    Kn --> D["D · decode<br/>vs O_t+1: L_rec"]
    Kn -. next step .-> Kt
    P -. "distance between K̂ and K: trains P, prices C" .- C
```

When planning, P runs alone over many candidate actions. In the real loop, C corrects P's prediction for the executed action with the observation that followed.

## Core ideas

- **Predict, then correct.** P imagines the next K from K and a candidate action, with no observation, and is what planning searches over. C takes P's prediction for the action actually taken and adds a correction from the observation that followed, rather than rebuilding K from scratch. These are the predict and update steps of a filter, with a deterministic update.
- **The correction is a residual, priced by its size.** C outputs a change Δ to each predicted knowledge token. The distance between the corrected state and P's prediction trains P to anticipate C, and limits how far C moves K away from what P expected. When P is right, Δ is zero.
- **Grounded on a fixed target.** A decoder D must recover the frozen encoders' observation tokens O from the corrected state. No trained parameter can make O easier to predict, so it is the one target that keeps K from collapsing; every other loss is a stabilizer.
- **A set of tokens.** K is an unordered set. Each knowledge token reads the observation by querying the encoder tokens where it expects its content to be, through the perception readout R, and C corrects each token in place, so token i of the prediction and token i of the corrected state are the same token.

Slow properties of the world such as friction have two homes: the network weights, when they are fixed across the dataset, or K, re-inferred from scratch each episode when they vary. Nothing stops P from changing them mid-rollout.

## Notation

Bold capitals are sets of tokens. A hat marks what P produces before the observation.

### States and tokens

| Symbol | Name | What it is |
| --- | --- | --- |
| **K**ₜ | Knowledge state | Unordered set of N_k continuous knowledge tokens kⁱ ∈ ℝ^d: what the agent knows about itself and the world after seeing **O**ₜ |
| **K̂**ₜ₊₁ | Predicted knowledge state | P's prediction of the next knowledge tokens from **K**ₜ and aₜ |
| **Δ**ₜ₊₁ | Correction | One residual δⁱ ∈ ℝ^d per knowledge token, output by C from the observation |
| aₜ | Action | A plain vector in ℝ^(d_a), such as an end-effector delta, so it stays lowercase |
| **O**ₜ | Observation tokens | Outputs of frozen encoders in any modality (image patches, text, audio). Fixed, and the target of the grounding loss |
| **Z**ₜ₊₁ | Perception tokens | Read out of **O**ₜ₊₁ by queries from **K̂**ₜ₊₁: one per knowledge token. Learned, and only ever an input to C |

### Models

| Symbol | Name | Signature | Role |
| --- | --- | --- | --- |
| P | Prediction model | **K̂**ₜ₊₁ = P(**K**ₜ, aₜ) | Predict step. Searched over candidate actions when planning |
| C | Correction model | **K**ₜ₊₁ = C(**K̂**ₜ₊₁, **O**ₜ₊₁) | Correction step: adds a residual from the observation and normalizes. The perception readout R is its first stage |
| R | Perception readout | **Z**ₜ₊₁ = R(**K̂**ₜ₊₁, **O**ₜ₊₁) | Lets each predicted knowledge token query the observation tokens |
| D | Observation decoder | D(**K**), compared against **O** | Predicts observation tokens from a knowledge state. The main guard against collapse, and the planning cost |

**Sizes.** N_k knowledge tokens in ℝ^d, with the starting value given in the [method overview](method_overview.md#notation).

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
- **The first step has no action.** Nothing leads into **O**₀, so **K**₀ is the learned start corrected with **O**₀.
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

Each token is normalized after every update, by P and by C, so iterating P cannot move it out of the region it was trained on, and distances between states are measured on a fixed scale.

### What K holds

| Component | What it holds | Where it lives |
| --- | --- | --- |
| Agent state | The currently known state of the agent, e.g. pusher position, joint angles | K |
| Known world state | What the agent knows about the world, including slow properties such as friction when they vary between episodes | K |
| Expected observation | What the agent should be seeing | D applied to K |

K is one state, not a distribution. Where the future could go more than one way, P predicts a single state for it; see [What the deterministic version gives up](#what-the-deterministic-version-gives-up).

### K is a set, with a fixed number of tokens

A token's index carries no meaning; its content says what it holds. Attention without positional embeddings is permutation-equivariant, so P, C and D treat K as a set naturally. Each token keeps its identity over time because P and C update it in place: token i at t is the same token at t+1, and token i of K̂ is paired with token i of K. Distances between the two need no matching.

The number of tokens is fixed, all always active, and chosen as in the [method overview](method_overview.md#k-is-a-set-with-a-fixed-number-of-tokens). Two practical costs remain:

- **Reading values out needs a content query.** A readout head, for example for the pusher's position, holds a learned query that attends over K to find the right token, as in Perceiver IO's output queries.
- **Symmetry must be broken.** Identical tokens under an equivariant update stay identical forever. K's tokens start an episode as draws from a learned Gaussian, so they differ, and N_k can change without retraining; the first correction on **O**₀ tells them apart. Giving each token its own learned initial value breaks the symmetry more reliably, at the cost of tying N_k to an index, and is the fallback.

## Predict and correct: P and C

Two learned models take the knowledge state forward one step. P predicts the next state from an action alone. When the observation arrives, C corrects P's prediction, rather than starting again from Kₜ.

|  | Prediction model P | Correction model C |
| --- | --- | --- |
| Filter step | Predict | Correct |
| Inputs | Kₜ and a candidate action aₜ | K̂ₜ₊₁ for the action actually taken, and the observation Oₜ₊₁ that followed |
| Outputs | K̂ₜ₊₁ | Kₜ₊₁ |
| Sees the observation | No | Yes |
| Used for | Imagined rollouts searched over when planning | Tracking the real state as observations arrive |

### Prediction model P

P rolls knowledge forward from a potential action, with no observation:

$$
\hat{\mathbf{K}}_{t+1} = \mathcal{P}(\mathbf{K}_t, \mathbf{a}_t)
$$

P is a residual update of every knowledge token from Kₜ and aₜ, then normalization. Its output projection starts at zero, so "nothing changes" is the default. In a multi-step imagined rollout, P is applied to its own output.

### Correction model C

C adds a correction to P's prediction for the action actually taken, from the observation that followed it:

$$
\mathbf{Z}_{t+1} = \mathcal{R}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1}), \qquad \boldsymbol{\Delta}_{t+1} = \mathrm{head}(\hat{\mathbf{K}}_{t+1}, \mathbf{Z}_{t+1}), \qquad \mathbf{K}_{t+1} = \mathrm{norm}(\hat{\mathbf{K}}_{t+1} + \boldsymbol{\Delta}_{t+1})
$$

C works in three stages:

1. **Look.** The perception readout R turns the observation tokens into perception tokens, one per knowledge token. Its queries come from K̂ₜ₊₁, so each token looks where P expects its content to be.
2. **Correct.** A few attention layers over the predicted knowledge tokens and their perception tokens output one residual δⁱ per knowledge token, letting a token's correction depend on what other tokens saw.
3. **Normalize** each corrected token, as after P's update.

**C adds nothing by default.** The head's output projection starts at zero, so C begins as the identity on P's prediction and has to learn to move away from it. When P's prediction is right, Δ is zero; the size of Δ is C's correction, in the spirit of the Kalman innovation.

- **The action is optional for C.** K̂ₜ₊₁ already accounts for aₜ. Pass it to C as well only if knowing what was attempted helps: C is the only place an episode's friction can be inferred, and a push that moved nothing says something about it.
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

so the squared distance between C's and P's states is a KL scaled by 2σ², and with normalized tokens the noise bounds how many bits one step can bring in. Without the noise, C can carry arbitrary detail in small displacements that cost almost nothing. σ = 0 is the default; the noisy version is an ablation, and the first thing to try if C starts encoding detail P can never predict.

## Observations and perception

The model handles two kinds of tokens, kept strictly apart. Observation tokens O are the actual observations: outputs of frozen pretrained encoders, in any modality. Perception tokens Z are what the model reads out of them, one per knowledge token.

| Tokens | Symbol | What they are | Learned? | Role |
| --- | --- | --- | --- | --- |
| Observation tokens | Oₜ = {Oₜᵐ} | Frozen encoder outputs for each modality m | No | Input to the perception readout, and the fixed target of the grounding loss |
| Perception tokens | Zₜ₊₁ | Read out of Oₜ₊₁ by cross-attention queried from K̂ₜ₊₁: one per knowledge token | Yes | Input to C only; never a training target |

The encoders are those of the [method overview](method_overview.md#vision-encoder-options).

### The perception readout R

1. Encode each available modality m with its frozen encoder, giving Oₜ₊₁ᵐ ∈ ℝ^(N_m×d_m).
2. Add position and modality embeddings to every observation token, and project each modality to a shared key and value width.
3. Each predicted knowledge token issues a query ("this is what I am looking for, and where I expect it now"). The query is compared against the keys of all observation tokens and returns a weighted mix of their values.
4. The result is one perception token per knowledge token, paired one-to-one with the tokens of K̂.

Because the encoders are frozen, observation tokens can be precomputed and cached, so only P, C and the decoder heads are trained.

## Training objective

The main defense against collapse is a grounding loss: the decoder D reads the corrected knowledge state and must recover the actual observation tokens O, not the perception tokens Z. The other terms are stabilizers around this one.

$$
\mathcal{L} = \mathcal{L}_{rec} + \lambda_{roll}\,\mathcal{L}_{roll} + \lambda_{dyn}\,\mathcal{L}_{dyn} + \lambda_{rep}\,\mathcal{L}_{rep} + \lambda_{prop}\,\mathcal{L}_{prop} + \lambda_{var}\,\mathcal{L}_{var}
$$

### Why collapse is possible

Constant values in the readout map every observation to the same vector, so Z carries no information. Once Z is blind, C cannot keep K informative, and a constant K perfectly satisfies any loss that compares only learned quantities, such as P's prediction against C's corrected state. The rule: learned quantities (Z, K) may be inputs, but at least one target must be fixed. That target is O.

### The distance between prediction and correction

The distance is the mean squared difference between paired tokens, measured after normalization:

$$
d(\hat{\mathbf{K}}, \mathbf{K}) = \frac{1}{N_k} \sum_{i=1}^{N_k} \|\hat{\mathbf{k}}^{i} - \mathbf{k}^{i}\|^2
$$

It is computed once and used twice, with the stop-gradient on a different side each time, as with Dreamer's KL balancing:

$$
\mathcal{L}_{dyn} = \max\big(\tau,\; d(\hat{\mathbf{K}}_{t+1}, \mathrm{sg}(\mathbf{K}_{t+1}))\big), \qquad \mathcal{L}_{rep} = \max\big(\tau,\; d(\mathrm{sg}(\hat{\mathbf{K}}_{t+1}), \mathbf{K}_{t+1})\big)
$$

**Free distance.** The floor τ switches the gradient off once P and C roughly agree. It plays the role of free bits: without it, L_rep wins early in training, shrinks Δ to zero, and C stops using the observation. Unlike free bits, τ has no meaning in bits, so set it relative to the typical distance between consecutive real states, for example a tenth of it, and tune from there.

### Loss terms

| Term | Compares | Role |
| --- | --- | --- |
| Observation reconstruction, L_rec | D applied to the corrected state Kₜ₊₁, against normalized, stop-gradient Oₜ₊₁ | Main collapse guard. Trains C directly and P through K̂ |
| Open-loop rollout, L_roll | D applied to each state of an open-loop rollout of P from a real-loop state, against the real observations | Grounds multi-step prediction. Low weight; horizon grows during training |
| Dynamics, L_dyn | Distance from P's prediction to C's corrected state (stop-gradient) | Trains P to anticipate C |
| Representation, L_rep | The same distance with P's prediction under stop-gradient | Keeps C's corrections small, so it does not encode details P could never anticipate |
| Proprioception, L_prop | A content-based readout head on K against measured agent state (pusher position in Push-T) | Grounds the agent-state content of K in real values |
| Variance floor, L_var | Per-dimension standard deviation of Z and of the knowledge tokens across the batch, for each token, against a threshold | Backstop against constant perception or knowledge tokens |

Start from the overview's [loss weights](method_overview.md#loss-terms). They were set against a KL, and the distance is on a different scale, so λ_dyn and λ_rep will need retuning.

### Training P's rollouts

- **A plain observation loss on imagined states is allowed here.** P predicts one state per step and does not branch, so decoding an imagined state against the real next observation punishes nothing P could have done differently. Under uncertainty this teaches P the average outcome, which is what a deterministic P predicts anyway.
- **Latent overshooting.** The same distance between P's k-step open-loop prediction and C's corrected state k steps later, at a lower weight: d(Pᵏ(Kₜ, aₜ:ₜ₊ₖ), sg(Kₜ₊ₖ)). Token identity is kept by in-place updates, so the pairing holds over k steps too.

### The observation decoder D

For each target observation token, D forms a query from that token's position and modality embedding, attends over K, and predicts the token's frozen features. Each step predicts a subset of tokens, half chosen at random and half by how much they changed.

### Shaping the grounding target

L_rec is the only grounding loss, so what it rewards is what K holds. The targets are shaped exactly as in the [method overview](method_overview.md#shaping-the-grounding-target): normalized, reduced with a fixed PCA, and sampled partly by how much they changed.

## Training loop

Training runs over single episodes, with backpropagation through a window of a few dozen steps. Each real step runs in this order:

1. P predicts K̂ from K and the executed action, with noise added to its inputs.
2. C reads the next observation and corrects K̂ into K.
3. The decoder and proprioception losses ground K, and the distance terms train P and price C's correction.
4. Every few steps, an open-loop rollout of P adds L_roll and latent overshooting.

```python
K = init_tokens(batch)                         # draws from the learned Gaussian
K = C(K, O[0])                                 # first correction
for t in range(T):
    K_hat = P(K + noise(), a[t])               # predict
    K_next = C(K_hat, O[t + 1])                # correct: norm(K_hat + delta)

    L_rec = mse(D(K_next), target(O[t + 1]))
    d_dyn = token_dist(K_hat, K_next.detach())
    d_rep = token_dist(K_hat.detach(), K_next)
    L_dyn = torch.clamp(d_dyn, min=tau)
    L_rep = torch.clamp(d_rep, min=tau)

    loss += L_rec + lam_dyn * L_dyn + lam_rep * L_rep + L_prop(K_next) + L_var(K_next, Z)
    K = K_next
```

**Starting an episode.** The knowledge tokens start as draws from a learned Gaussian, and one correction on the first frame O₀ brings in the scene. There is no limit on how much one correction can add, so the first step can bring in the whole scene at once. The first correction is large by necessity, so L_rep is skipped on it; L_dyn still applies, training the learned start toward what scenes usually hold. K can also start from a short burn-in of a few frames and actions, as DINO-WM conditions on frame history.

## Planning

Planning searches over candidate action sequences by rolling P forward from the current state, scoring the imagined states against a goal, and executing the first action of the best sequence. C corrects P's prediction for that action with the observation that follows, and the search runs again (receding-horizon MPC).

### The goal and its cost

For the first tests the goal is an image, compared in feature space. The goal frame is encoded by the frozen encoder and normalized and PCA-reduced like the grounding target. The cost of a rollout is the distance between D applied to its final imagined state and those goal tokens, over a fixed subset of patches per planning step.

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
| Collapse | A constant K is perfectly predictable, so P and C can agree on nothing | Main guard: L_rec against frozen observation tokens. L_prop on agent state. Variance floors on Z and the knowledge tokens |
| Correction shrinkage | L_rep pushes Δ to zero and C stops using the observation | The free-distance floor τ. Lower λ_rep |
| Hidden detail | C encodes detail P cannot predict in small displacements that cost almost nothing | Raise λ_rep. The noisy correction, which turns the distance into an information price |
| Scale drift | Iterating a learned map can explode or shrink K out of the region P was trained on | Normalize each knowledge token after P and after C. Track token norms against rollout length |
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

- Readout attention entropy near log of the number of observation tokens means the keys have gone uniform.
- Per-dimension standard deviation of Z or of the knowledge tokens falling toward zero.
- Effective rank of K (as in RankMe) shrinking to a few directions.
- L_rec stuck near the error of simply predicting the average observation token.

### Watching the correction

- **Correction size over an episode.** ‖Δ‖ should be large on the first step, small while the world is predictable, and spike at contacts and other surprises.
- **Distance stuck at the floor while L_rec stays high.** C is copying P and ignoring the observation. Lower λ_rep or raise τ.
- **Distance high and open-loop rollouts poor.** C is encoding detail P cannot predict. Raise λ_rep a little, or add the noisy correction.
- **Correction in static scenes.** If ‖Δ‖ stays well above τ every step while nothing moves, C is encoding noise. Lower L_rec's weight relative to the distance terms, or cut the PCA further.

### Checking what K spends its capacity on

- **Error map.** L_rec per patch, averaged over a batch and shown on the image. The remaining error should sit on hard-to-predict, task-relevant regions.
- **Probes.** A linear readout of the T block's pose and the pusher's from K. If L_rec falls but these probes do not improve, K is spending its capacity on the wrong things.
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

## Open questions

- **Which distance?** Squared distance on normalized tokens is the default. Cosine distance ignores the remaining scale entirely, and a per-token Huber loss is less sensitive to a few large corrections at contacts.
- **How to set τ**, given that it has no meaning in bits, and whether it should scale with N_k.
- **Is the noisy correction worth it**, and with what σ relative to the token scale?
- **Should C also get the action?** C is the only place an episode's friction can be inferred, and what was attempted matters for that.
- **Should the knowledge tokens start from noise or from per-token learned values?**
- **Which normalization for the knowledge tokens** (SimNorm, LayerNorm or a sphere projection). It sets the geometry the distance is measured in.
- Values still to set: d, the number of attention layers in C's head, λ_roll and its horizon schedule, the input-noise scale, the PCA size, and the scale of L_prop.
