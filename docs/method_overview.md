# Knowledge-State (K) World Model — K-only Method

This is the stripped-down version of the method: the agent's whole belief lives in one set of knowledge tokens **K**, moved forward by a prediction model P and a correction model C ("P predicts, C corrects"). There is no world-model state **W**; what the full design kept in W is either re-inferred into K each episode or learned into the network weights.

Working doc (Claude Docs): https://claude.ai/artifact/2uDgCkJvYZ2sFWqPyNJ3Qp

## At a glance

```mermaid
flowchart LR
    Kt["K_t<br/>current belief"] --> P["P · predict<br/>from K_t and a_t"]
    a["a_t<br/>candidate action"] --> P
    P --> Khat["K̂_t+1<br/>new K_d and π̂"]
    Khat --> C["C · correct<br/>samples K_s ~ π"]
    O["O_t+1<br/>frozen encoder"] --> C
    C --> Kn["K_t+1<br/>updated belief"]
    Kn --> D["D · decode<br/>vs O_t+1: L_rec"]
    Kn -. next step .-> Kt
    P -. "KL between π and π̂: trains P, prices C" .- C
```

When planning, P runs alone over many candidate actions; in the real loop, C corrects P's prediction for the executed action once the observation arrives.

## Core ideas

Five choices define the K-only method; the sections below develop each one.

- **Predict, then correct.** P imagines the next K from K and a candidate action, with no observation, and is what planning searches over. C takes P's prediction for the action actually taken and corrects it with the observation that followed, rather than rebuilding K from scratch. These are the predict and update steps of a Bayes filter, as in Dreamer's RSSM.
- **Memory plus sampled possibilities.** Each token has a deterministic part that carries memory and a stochastic part of categorical picks that carries what could turn out more than one way. An imagined rollout samples one coherent branch, so P can imagine several distinct futures instead of blurring them into an average.
- **New information enters only through samples, at a price.** C writes only the stochastic part K_s. A KL between C's and P's probabilities prices every change: it trains P to anticipate C and limits what C lets in. What enters is absorbed into the deterministic part at the next step, and from then on is predicted, so keeping it costs nothing.
- **Grounded on a fixed target.** A decoder D must recover the frozen encoders' observation tokens O from the state C built. No trained parameter can make O easier to predict, so it is the one target that keeps K from collapsing; every other loss is a stabilizer.
- **A set of tokens that look for their content.** K is an unordered set of tokens. Each knowledge token reads the observation by querying the encoder tokens where it expects its content to be, through the perception readout R.

Without W, slow properties of the world such as friction have two homes: the network weights, when they are fixed across the dataset, or K_d, re-inferred from scratch each episode when they vary. Nothing stops P from changing them mid-rollout.

## Notation

Bold capitals are states, held as sets of tokens. A hat marks what P produces before the observation, and subscripts d and s mark the deterministic and stochastic parts of a token.

### States and tokens

| Symbol | Name | What it is |
| --- | --- | --- |
| **K**ₜ | Knowledge state | Unordered set of N_k knowledge tokens: what the agent knows about itself and the world after seeing **O**ₜ |
| **K**_d, **K**_s | Deterministic and stochastic parts of **K** | **K**_d: plain vectors, the agent's memory, written by P. **K**_s: per token, G groups, each a one-hot pick from C options; sampled |
| **K̂**ₜ₊₁ | Predicted knowledge state | P's output before the observation: the new **K**_d and P's probabilities π̂ₜ₊₁ for **K**_s, not a sample. Imagined rollouts sample **K**_s from π̂ |
| aₜ | Action | A plain vector in ℝ^(d_a), such as an end-effector delta, so it stays lowercase |
| **O**ₜ | Observation tokens | Outputs of frozen encoders in any modality (image patches, text, audio). Fixed, and the target of the grounding loss |
| **Z**ₜ₊₁ | Perception tokens | Read out of **O**ₜ₊₁ by queries from **K̂**ₜ₊₁: one per knowledge token. Learned, and only ever an input to C |

### Probabilities

| Symbol | Name | What it is |
| --- | --- | --- |
| π̂ₜ₊₁, πₜ₊₁ | P's and C's probabilities | Per group, over the options for **K**_s: from P before the observation, from C after it. Kept beside the state, never stored in it |

### Models

| Symbol | Name | Signature | Role |
| --- | --- | --- | --- |
| P | Prediction model | (**K**_d,ₜ₊₁, π̂ₜ₊₁) = P(**K**ₜ, aₜ) | Predict step. Searched over candidate actions when planning |
| C | Correction model | (**K**ₜ₊₁, πₜ₊₁) = C(**K̂**ₜ₊₁, **O**ₜ₊₁) | Correction step: corrects P's prediction by sampling **K**_s from its own probabilities. The perception readout R is its first stage |
| R | Perception readout | **Z**ₜ₊₁ = R(**K̂**ₜ₊₁, **O**ₜ₊₁) | Lets each predicted knowledge token query the observation tokens |
| D | Observation decoder | D(**K**), compared against **O** | Predicts observation tokens from a knowledge state. The main guard against collapse, and the planning cost |

**Sizes.** N_k knowledge tokens, each with a deterministic part in ℝ^d and a stochastic part of G groups of C options.

**Time convention.** **K**ₜ is the knowledge after seeing **O**ₜ, aₜ is the action at step t, and **O**ₜ₊₁ is the observation that follows it. Without the hat, **K** and π are C's versions, made once the observation arrives. C never changes the deterministic part, so **K**_d is the same in **K̂**ₜ₊₁ and **K**ₜ₊₁.

## Knowledge state K

K holds everything the agent knows about itself and the world. It is an unordered set of N_k knowledge tokens, each split into a deterministic part and a stochastic part whose G rows are each one-hot:

$$
\mathbf{K}_t = \{\mathbf{k}_t^{1}, \dots, \mathbf{k}_t^{N_k}\}, \quad \mathbf{k}_t^{i} = [\,\mathbf{k}_{d,t}^{i} \mid \mathbf{k}_{s,t}^{i}\,], \quad \mathbf{k}_{d,t}^{i} \in \mathbb{R}^{d}, \quad \mathbf{k}_{s,t}^{i} \in \{0,1\}^{G \times C}
$$

### Two parts per token

The deterministic part k_d is a plain vector updated without sampling, so it carries memory reliably over long rollouts. The stochastic part k_s is G groups, each a one-hot pick from C options. It carries whatever could turn out more than one way: which way the T rotates, or whether an occluded object is still there. PlaNet found both are needed: a purely stochastic state forgets over long horizons, and a purely deterministic one cannot branch.

### The token stores a sample, not the probabilities

P gives probabilities π̂ for each group's options, and C gives its own probabilities π after seeing the observation. The token stores a sample from them, not the probabilities themselves:

- **A sample is one coherent world.** Probabilities are per group, so storing them would allow combinations that never happen. P would then predict the future of a blend of worlds, which brings back averaging.
- **A sample is a bottleneck.** A pick from C options carries at most log₂ C bits, so C can add at most G·log₂ C bits per token per step, 32 at the starting size below. Probabilities are real numbers and would let C pass anything into the state unpriced.

The probabilities live beside the state instead. P's are computed from the new k_d, so they can be recomputed at any time. C's latest π are kept with the current belief: their spread is what the agent does not know, and planning samples starting states from them.

### Categorical groups

The groups are categorical rather than Gaussian because a group can split its probability between distinct options, so K_s can represent futures with several outcomes. DreamerV3 also found categoricals more stable to train. Sampling uses a straight-through gradient and a 1% uniform mix, so no option ever has zero probability. A starting size is G = 8 groups of C = 16 options per token, to be tuned.

In a deterministic world the method needs no change: P's probabilities sharpen to one option per group, C agrees, and the model behaves like a deterministic one with a little sampling noise. A camera view still leaves things the agent cannot know, such as sub-pixel contact details that decide which way the T rotates, and K_s captures those.

### What K holds

| Component | What it holds | Where it lives |
| --- | --- | --- |
| Agent state | The currently known state of the agent, e.g. pusher position, joint angles | K_d, and groups of K_s that C is confident about |
| Known world state | What the agent knows about the world, including slow properties such as friction when they vary between episodes | K_d, and groups of K_s that C is confident about |
| Unknown world state | What the agent does not know | Groups where C's probabilities π are spread out |
| Possible world state | What may be there or happen | Samples of K_s: from π for the present, from π̂ for imagined futures |
| Expected observation | What the agent should be seeing | D applied to a sampled state |

### K is a set, with a fixed number of tokens

A token's index carries no meaning; its content says what it holds. Attention without positional embeddings is permutation-equivariant, so P and C treat K as a set naturally. Each token keeps its identity over time because P and C update it in place: token i at t is the same token at t+1.

This version uses a fixed set of about 4–8 tokens, all always active, which suits Push-T (the agent, the T block and the goal). Two practical costs remain:

- **Reading values out needs a content query.** A readout head, for example for the pusher's position, holds a learned query that attends over K to find the right token, as in Perceiver IO's output queries.
- **Symmetry must be broken.** Identical tokens under an equivariant update stay identical forever, so each token starts from its own learned initial value before C reads the first frame.

With a fixed set, per-token losses need no matching. A gated pool, where C switches object slots on and off, is left for multi-object scenes.

## Predict and correct: P and C

Two learned models take the knowledge state forward one step, in sequence. P predicts the next state from an action alone; when the observation arrives, C corrects that prediction rather than starting again from Kₜ. They are the predict and update steps of a Bayes filter, and match Dreamer's RSSM.

|  | Prediction model P | Correction model C |
| --- | --- | --- |
| Filter step | Predict | Correct |
| Inputs | Kₜ and a candidate action aₜ | P's prediction K̂ₜ₊₁ for the action actually taken, and the observation Oₜ₊₁ that followed |
| Outputs | K̂ₜ₊₁: the new K_d and probabilities π̂ for K_s | Kₜ₊₁ and its probabilities πₜ₊₁ |
| Writes | K_d; samples K_s from π̂ only when imagining | K_s only, sampled from π; never K_d |
| Used for | Imagined rollouts searched over when planning | Correcting each prediction as observations arrive, to track the real state |

### Prediction model P

P rolls knowledge forward from a potential action, with no observation. The actions given to P are candidates searched over when planning, not actions already taken:

$$
(\mathbf{K}_{d,t+1}, \hat{\boldsymbol{\pi}}_{t+1}) = \mathcal{P}(\mathbf{K}_t, \mathbf{a}_t), \qquad \hat{\mathbf{K}}_{t+1} = (\mathbf{K}_{d,t+1}, \hat{\boldsymbol{\pi}}_{t+1})
$$

P first updates the deterministic part, then computes its probabilities from the new K_d alone. Everything P knows about the next outcome is therefore in K_d, and nothing is lost when the probabilities are discarded. P and C both condition on the same K_d, so the gap between their probabilities measures exactly what the observation added.

The update of K_d is residual, so "nothing changes" is the default, and each token's K_d is normalized after every step. In a multi-step rollout P samples K_s from its own probabilities and is applied to that state, so each rollout follows one coherent branch.

### Correction model C

C corrects P's prediction for the action actually taken, using the observation that followed it:

$$
(\mathbf{K}_{t+1}, \boldsymbol{\pi}_{t+1}) = \mathcal{C}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1}), \qquad \mathbf{K}_{t+1} = (\mathbf{K}_{d,t+1},\ \mathbf{K}_{s,t+1} \sim \boldsymbol{\pi}_{t+1})
$$

C works in two stages:

1. **Look.** The perception readout R turns the observation tokens into perception tokens. Its queries come from K̂ₜ₊₁, the new K_d plus P's probabilities rather than a sample, so each token looks where P expects its content probably is.
2. **Correct.** A head reads the perception tokens and outputs C's probabilities π for each group, and K_s is sampled from them.

$$
\boldsymbol{\pi}_{t+1} = \mathrm{head}(\mathbf{K}_{d,t+1}, \mathbf{Z}_{t+1}), \qquad \mathbf{K}_{s,t+1} \sim \boldsymbol{\pi}_{t+1}
$$

**C writes only K_s, never K_d.** Information from the observation enters the state only through K_s, then flows into K_d at the next step through P's update. A ball C is sure of becomes a confident pick in K_s now, and part of K_d from the next step on. The route matters because the KL terms price only what passes through K_s. If C could write K_d, it would put everything there for free: K_s and the KL would go unused, P would never learn to anticipate C's changes, and imagined rollouts would drift into states the decoder never saw.

When P's prediction is right, π matches π̂ and C adds nothing; the difference between them is C's correction, in the spirit of the Kalman update.

- **The action is optional for C.** K̂ₜ₊₁ already accounts for aₜ. Pass it to C as well only if knowing what was attempted helps: without W, C is now the only place an episode's friction can be inferred, and a push that moved nothing says something about it.
- **Missing observations are easy.** With no observation at a step, P's prediction stands: K_s is sampled from π̂ instead of π.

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
4. The result is one perception token per knowledge token, paired one-to-one with the tokens of K.

Because the encoders are frozen, observation tokens can be precomputed and cached, so only P, C and the decoder heads are trained. The full design's static queries, which surface new objects for the gated pool, are not needed with a fixed token set.

### Vision encoder options

| Encoder | Tokens per frame | Parameters | Notes |
| --- | --- | --- | --- |
| DINOv2 ViT-S/14 — first test | 256 × 384 at 224×224 | 21M | Used by DINO-WM, which plans on Push-T from frozen patch features. About 196 KB per frame cached at FP16, roughly a quarter of V-JEPA 2's. Image-only |
| V-JEPA 2 (ViT-g) — once motion matters | 256 × 1408 (16×16 map at 256×256) | ~1B | Pretrained on 1M+ hours of video. A clip encoder, so check how V-JEPA 2-AC feeds it single frames |
| I-JEPA ViT-H/14 | 256 × 1280 at 224×224 | 631M | Image-only, no notion of motion |

## Training objective

The main defense against collapse is a grounding loss: the decoder D reads C's corrected knowledge state and must recover the actual observation tokens O, not the perception tokens Z. O comes from frozen encoders, so no trained parameter can make it easier to predict. The other terms are stabilizers around this one.

$$
\mathcal{L} = \mathcal{L}_{rec} + \lambda_{roll}\,\mathcal{L}_{roll} + \lambda_{dyn}\,\mathcal{L}_{dyn} + \lambda_{rep}\,\mathcal{L}_{rep} + \lambda_{prop}\,\mathcal{L}_{prop} + \lambda_{var}\,\mathcal{L}_{var}
$$

### Why collapse is possible

Constant values in the readout map every observation to the same vector, so Z carries no information. Once Z is blind, C cannot keep K informative, and a constant K perfectly satisfies any loss that compares only learned quantities, such as P's prediction against C's state. The rule: learned quantities (Z, K) may be inputs, but at least one target must be fixed. That target is O.

### Loss terms

| Term | Compares | Role |
| --- | --- | --- |
| Observation reconstruction, L_rec | D applied to C's corrected state Kₜ₊₁, against normalized, stop-gradient Oₜ₊₁ | Main collapse guard. Also trains P, since K_d comes from P |
| Best-of-N rollout, L_roll | D applied to N imagined open-loop rollouts from the same updated state; only the rollout closest to the real observations counts | Grounds long open-loop rollouts without punishing other plausible branches. Low weight; horizon grows during training |
| Dynamics, L_dyn | KL from C's probabilities π (stop-gradient) to P's π̂ | Trains P to put probability on every outcome C actually sees |
| Representation, L_rep | The same KL with P's probabilities under stop-gradient | Nudges C to stay predictable, so it does not encode details P could never anticipate |
| Proprioception, L_prop | A content-based readout head on K against measured agent state (pusher position in Push-T) | Grounds the agent-state content of K in real values |
| Variance floor, L_var | Per-dimension standard deviation of Z and K_d across the batch, for each token, against a threshold | Backstop against constant perception tokens or deterministic parts |

Starting weights: λ_dyn = 0.5, λ_rep = 0.1, with L_rec, L_prop and L_var at 1. λ_roll is set per run.

### The KL terms

The KL compares P's and C's probabilities group by group: zero when they match, growing when C lands on options P thought unlikely. It is computed once and used twice, with the stop-gradient on a different side each time. DreamerV3's weights are a good start. This balancing replaces an EMA copy of C as the way to give P a stable target; the EMA copy stays a fallback.

**Free bits.** The KL, summed over tokens, is clipped below 1 nat per step, so its gradient switches off once P and C roughly agree. Without the clip the KL wins early in training, squashes K_s to "always say what P says", and C stops using the observation.

### Training P's imagined rollouts

- **No plain observation loss on P's imagined states.** Decoding one imagined state against the real next observation would punish a rollout that sampled one branch whenever the data took another, so P would learn to stop branching. P learns its probabilities only through the KL. K_d is still grounded every step, because C never changes it and L_rec on C's state trains P's prediction of K_d directly.
- **Best of N for long rollouts.** Imagine N futures from the same updated state and apply the decoder loss only to the one closest to what happened. Samples that never win can go stale; a small loss on all samples, or watching the entropy of P's probabilities, guards against that.
- **Multi-step accuracy.** If open-loop rollouts drift, add PlaNet's latent overshooting: the same KL between P's k-step prediction and C's probabilities k steps later, at a lower weight.

### The observation decoder D

For each target observation token, D forms a query from that token's position and modality embedding, attends over K, and predicts the token's frozen features. Each step predicts a subset of tokens, half chosen at random and half by how much they changed.

### Shaping the grounding target

L_rec is the only grounding loss, so what it rewards is what K holds. Anything constant across the dataset costs K nothing, because D learns it as background. The cost is variation that does not matter, such as lighting or sensor noise, which K must encode for D to reproduce it.

- **Normalize the targets.** LayerNorm each target token, with no learned parameters, so the loss starts near 1 per element and the KL weights mean something relative to it.
- **Shrink each token with a fixed PCA.** Keep the top 64 to 128 components, computed once over the cached dataset.
- **Weight toward what changes.** Half the sampled patches by change since the last frame, half at random, so static but relevant things stay answerable.
- **In reserve: fewer target tokens.** Averaging 2×2 neighbouring patches turns 256 tokens into 64.

## Training loop

Training runs over single episodes, with backpropagation through a window of a few dozen steps. With no W there are no chains of episodes, no dice carried between them and no cross-episode backpropagation. Each real step runs in this order:

1. P predicts K, with noise added to its inputs.
2. C corrects the prediction with the next observation and samples K_s.
3. The decoder and proprioception losses ground the updated state, and the KL terms train P and price C's correction.
4. Every few steps, a best-of-N imagined rollout adds L_roll.

Noise on P's inputs, a residual update and per-step normalization of K_d carry three of the rollout-stability mitigations.

**Starting an episode.** K_d starts from a learned initial value for each token slot, which breaks the symmetry between tokens. P's probabilities from it say what scenes usually hold, and one C step on the first frame O₀ samples K_s from C's probabilities. The KL terms apply to this first step too, so the start is trained like any other step.

The full design started K from a single still frame to keep physics out of K. Without W that reason is gone, so K could also start from a short burn-in of a few frames and actions, as DINO-WM conditions on frame history.

## Planning

Planning searches over candidate action sequences by rolling P forward from the current updated state, scoring the imagined states against a goal, and executing the first action of the best sequence. C corrects P's prediction for that action with the observation that follows, and the search runs again (receding-horizon MPC).

### The goal and its cost

For the first tests the goal is an image, compared in feature space. The goal frame is encoded by the frozen encoder and normalized and PCA-reduced like the grounding target. The cost of a rollout is the distance between D applied to its final imagined state and those goal tokens, over a fixed subset of patches per planning step, for example 64. This needs no extra training and makes the comparison with DINO-WM direct.

| Goal option | How it works | Strength | Weakness |
| --- | --- | --- | --- |
| Goal image, feature space (first tests) | Distance between D(final imagined state) and the goal frame's normalized tokens | No extra training; comparable with DINO-WM | Fixes everything in the image, including where the pusher ends up; decoding costs compute |
| Goal image, K-space | Run C on the goal frame from the learned start, compare K directly | No decoding at plan time | Tokens may bind to objects differently; K_s samples blur a raw distance |
| Learned goal head | A head on K that predicts, for example, the number of steps to the goal | Can see past local minima | Needs its own training signal |

Two known limitations of the feature-space cost: a goal image also fixes the pusher's final position, and a cost measured only at the end of the horizon is myopic when Push-T needs the pusher to go around the T first. Short horizons with replanning handle much of the second; a learned distance-to-goal head is the real fix.

### Search

CEM samples many action sequences from a Gaussian, scores them, refits the Gaussian to the best few, and repeats. PlaNet, DINO-WM and V-JEPA 2-AC all use it, so it keeps comparisons fair. MPPI is a smoother alternative. Each planning step warm-starts from the previous plan, shifted by one step.

### Sampled futures: the same worlds for every candidate

Each candidate is scored over N sampled futures. The planner draws one set of N worlds per planning step and scores every candidate against the same N worlds (common random numbers), so differences in score come from the actions alone.

| Sampled | From | Random numbers |
| --- | --- | --- |
| Starting K_s | C's latest probabilities π: what the agent is unsure of now | One set per world, shared by all candidates |
| K_s at each imagined step | P's probabilities π̂ | One set per world and step, shared by all candidates |

A candidate's N costs are then combined. Start with the mean plus a small β times the standard deviation, which penalizes unpredictable outcomes, and compare against β = 0. Without W, the worlds differ only in what K is unsure of, not in the physics.

### Guarding against exploitation

The search will find P's mistakes where it can. For the first tests: clamp and smooth the actions so they stay near what the training data covered, and replan every step. Add an ensemble of P with a disagreement penalty if plans look good when imagined and fail when executed.

### Starting settings

| Setting | Start at |
| --- | --- |
| Candidates per iteration | 300 |
| Elites | 30 |
| CEM iterations | 4 |
| Worlds per candidate | 4 |
| Horizon | 5 action chunks |
| Patches in the cost | 64 |

## Rollout stability

Rolling K forward with P is an autoregressive rollout of a continuous latent state, so errors compound. The P/C pair matches Dreamer's RSSM, so most failure modes have known fixes. Dropping W reopens one risk the full design handled: drift in static quantities.

| Risk | What goes wrong | Mitigations |
| --- | --- | --- |
| Compounding error | P is trained on states produced by C but rolled out on its own outputs, and small errors push it off the training distribution | Latent overshooting with a horizon that grows during training. Noise on P's inputs. A residual update of K_d, so "nothing changes" is the default |
| Moving target | There is no ground-truth K; P's target is whatever C produces, and C is still training | Stop-gradients on opposite sides with different weights (L_dyn and L_rep) |
| Collapse | A constant K is perfectly predictable, so P and C can agree on nothing | Main guard: L_rec against frozen observation tokens. The priced K_s bottleneck. L_prop on agent state. Variance floors on Z and K_d |
| Scale drift | Iterating a learned map can explode or shrink K out of the region P was trained on | Normalize each token's K_d after every step (SimNorm, LayerNorm or a sphere projection). Track token norms against rollout length |
| Planner exploitation | The search finds sequences where P is wrong in a way that looks like reaching the goal | Short horizons and replanning every step. An ensemble of P with a disagreement penalty. Keep actions near the training data |
| Too many steps | Compounding grows with the number of autoregressive steps | Coarser time steps, each taking a chunk of actions |
| Drift in static quantities | Friction and other episode-level properties now live in K_d, so P can change them mid-rollout | None by design. Watch probes of these properties along open-loop rollouts; the residual update makes leaving them alone the default |
| Averaging under uncertainty | A deterministic P trained with L1/L2 predicts the mean of possible outcomes | Handled by K_s: each rollout samples one branch |
| Belief certainty | Without observations, belief should get less certain | Handled by C's probabilities π: spread-out groups are what the agent does not know |

## Diagnostics

### First diagnostic: rollout error against horizon

Roll P open-loop from C's states, decode each imagined state with D, and compare against the real observations as a function of rollout horizon. With several samples per start, plot both the best and the average sample. A small best error with a large average means P has found the real branches; both large means it has not.

### Watching for collapse

- Readout attention entropy near log of the number of observation tokens means the keys have gone uniform.
- Per-dimension standard deviation of Z or K_d falling toward zero.
- Effective rank of K_d (as in RankMe) shrinking to a few directions.
- L_rec stuck near the error of simply predicting the average observation token.

### Watching the stochastic part

- **KL stuck at the free-bits floor while L_rec stays high.** C is copying P and ignoring the observation. Lower the KL weights or raise the free bits.
- **KL high and open-loop rollouts poor.** C is encoding detail P cannot predict. Raise λ_rep a little.
- **Option usage.** If most groups use only one or two of their C options across a batch, K_s is effectively deterministic; fewer, wider groups often help.
- **Entropy of P's probabilities.** It should be sharp where the world is predictable, such as the pusher, and spread only where it is not, such as contact outcomes.

### Checking what K spends its capacity on

- **Error map.** L_rec per patch, averaged over a batch and shown on the image. The remaining error should sit on hard-to-predict, task-relevant regions.
- **Probes.** A linear readout of the T block's pose and the pusher's from K. If L_rec falls but these probes do not improve, K is spending its capacity on the wrong things.
- **KL in static scenes.** If K_s keeps paying KL every step while nothing moves, C is encoding noise. Lower L_rec's weight relative to the KL, or cut the PCA further.

## Open questions

### Design

- **Does uncertainty survive more than one step?** K keeps one sample of K_s, and P folds it into K_d, so neither P nor C can tell a confident pick from a lucky draw. Under occlusion the belief can lock onto one guess, and nothing penalizes that until the object reappears. Options: pass each group's entropy beside the sample, carry M belief particles in the real loop, or accept Dreamer's behavior and test it with an occlusion diagnostic.
- **Should C's correction be a residual on P's logits?** C's head reads K_d and Z but not π̂, so "C adds nothing when P is right" must be learned rather than being the default. One option: C's logits = P's logits + a learned correction.
- **Should C also get the action?** Without W, C is the only place an episode's friction can be inferred, and what was attempted matters for that.
- **How many groups and options does K_s need?**
- **Which normalization for K_d** (SimNorm, LayerNorm or a sphere projection), and the variance-floor threshold to match it. A floor set too high for the normalization is always active, and it forces noise into tokens that hold something truly constant, such as Push-T's fixed goal.

### Training details

- Should the KL use the same 1% uniform mix as the sampling? DreamerV3 applies it in both places; without it the KL can spike when C picks an option P gave near-zero probability.
- Action chunk size, and how a chunk enters P.
- Values still to set: d, N_k within 4–8, the free-bits value, λ_roll and its horizon schedule, the input-noise scale, the PCA size, and the scale of L_prop.

### Perception

- How does V-JEPA 2-AC feed single frames to a clip encoder?
- Which text or audio encoders to add, and, if a VLM is used, which layers and tokens to take?

### Planning

- How should a learned distance-to-goal head be trained, so the cost can see past local minima of the feature distance?

### Experiments

- What is the DINO-WM comparison: dataset, success metric, matched planning budget, and ablations?
- Which further test scenarios, beyond fully observed Push-T, show the object-permanence benefit, preferably ones with DINO-WM pretrained checkpoints?
- When should W come back, and with which randomized-physics data?
