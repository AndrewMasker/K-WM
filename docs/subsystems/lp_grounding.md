# Lp Visual Grounding and RDMReg (`kwm_lp`)

> **Implemented in [`kwm/models/kwm_lp/`](../../kwm/models/kwm_lp/README.md)** (visual-only `TargetEncoder` for **E**, `ObsHead` for **H**, `rdmreg.py` for `RepReLU`, exact quantiles, and RDMReg, and `KWMLp` / `LpGoal` in `model.py`; settings and defaults live once in [`kwm/models/kwm_lp/config.py`](../../kwm/models/kwm_lp/config.py)). Agent proprioception is grounded separately on **K** via `kwm_core`'s shared `ProprioReadout` (**D**\_prop). This document explains the math and intuition behind `kwm_lp`'s learned-target visual grounding—where "$L_p$" comes from, what a Rectified Generalized Gaussian looks like, how random-slice + axis-aligned 1D 2-Wasserstein RDMReg prevents both rank collapse and bimodal coordinate collapse, and why **E** must be visual-only. See [../method_overview.md](../method_overview.md#variant-2-learned-target-lp-grounding-kwm_lp) for the summary and ablations.

Both `kwm_patch` and `kwm_lp` are latent-space JEPAs (neither predicts raw pixels) sharing the exact same predict-correct filter (**P**, **C**, **R**) and proprioception readout (**D**\_prop on **K** in `kwm_core`). The difference is **whether visual grounding targets are fixed frozen patches or jointly learned**:

- **`kwm_patch` (frozen-target visual JEPA)** predicts the frozen 14 × 14 spatial patch tokens of DINOv2 via a visual patch decoder **D**\_vis (`Decoder`). Because DINOv2 is frozen, the targets cannot collapse—but **K** must carry enough spatial detail to predict every patch, even unpredictable background clutter.
- **`kwm_lp` (learned-target visual JEPA)** drops the visual patch decoder **D**\_vis and replaces it with a **learned, stateless visual-only target encoder E** (`eₜ₊₁ = E(Oₜ₊₁^vis)`) and a lightweight **content-query prediction head H** (`êₜ₊₁ = H(K̂ₜ₊₁)`). Because **E** is trained jointly with the world model, **E** can discard unpredictable visual details—provided an anti-collapse regularizer stops **E** from mapping every frame to a constant or collapsing onto a subset of coordinates.

That anti-collapse regularizer is **RDMReg** (Rectified Distribution-Matching Regularizer), from **LpWM** (*LpWM: A Case for Sparse Representations in World Models*, arXiv:2608.22764), **Rectified LpJEPA** (arXiv:2602.01456), and the closely related **LeWorldModel / LeWM** (arXiv:2603.19312), extended here with a coordinate-wise exact-quantile 1D $W_2^2$ term.

---

## 1. Where the "$L_p$" comes from

Suppose we want a learned embedding $e \in \mathbb{R}^d$ to pack as much information as possible (maximize differential entropy) without blowing up in magnitude—formally, subject to an average $\ell_p$-norm budget:

$$
\max_{q} \; H(q) \qquad \text{subject to} \qquad \mathbb{E}_{e \sim q}\big[\|e\|_p^p\big] \le C.
$$

Solving that maximum-entropy problem yields a unique closed-form family: a product of independent **Generalized Gaussian** marginals $\mathcal{GN}_p(\mu, \sigma)$, whose density along each coordinate $x$ is:

$$
p(x) \propto \exp\!\left(-\left|\frac{x - \mu}{\sigma}\right|^p\right).
$$

Two special cases of $p$ matter most:

| Exponent $p$ | Distribution | Geometry | Used in |
| --- | --- | --- | --- |
| $p = 2$ | **Gaussian** ($\exp(-x^2 / 2\sigma^2)$) | Isotropic ($\ell_2$ spheres), rotationally symmetric, dense (every coordinate almost always non-zero) | LeWM / SIGReg (`rdmreg.prior="gaussian"`) |
| $p = 1$ | **Laplace** ($\exp(-|x| / \sigma)$) | Axis-aligned ($\ell_1$ diamonds with sharp corners on the axes), heavier exponential tails, naturally concentrated near zero | LpWM (`rdmreg.prior="laplace"`, default) |

Why target a Generalized Gaussian instead of a simpler box distribution like $\operatorname{Uniform}[-1, 1]$?

- **No hard boundary cliff.** A uniform distribution puts hard walls at $-1$ and $+1$, so unusually salient events get clipped and saturated. Gaussian and Laplace have smooth, unbounded tails that accommodate large signals without clipping.
- **Coordinate independence.** Factorizing the target as a product of independent 1D marginals forces coordinates to be *statistically independent*, not just linearly uncorrelated (covariance-only penalties allow nonlinear redundancy).

---

## 2. What "Rectified" means (Rectified Generalized Gaussian)

A raw Laplace or Gaussian draw still takes negative values and is non-zero almost everywhere. To get **true, exact sparsity**, LpWM uses a **Rectified Generalized Gaussian (RGG)**—defined by applying $\operatorname{ReLU}(X) = \max(0, X)$ to the **random samples**, *not* to the PDF curve itself:

$$
X \sim \mathcal{GN}_p(\mu, \sigma), \qquad Y = \operatorname{ReLU}(X) = \max(0, X).
$$

### Sand-pile intuition for the PDF

Picture the original symmetric density $p_X(x)$ (centered at $\mu = 0$) as a pile of sand whose total mass is $1.0$: half the sand lies to the left of $0$, and half lies to the right. Applying $\max(0, X)$ takes every grain of sand at $x \le 0$ and sweeps it straight onto $x = 0$, leaving every grain at $x > 0$ untouched:

```text
Before ReLU: Laplace(mu=0)             After ReLU: Rectified Laplace
                                                 *  <-- point mass of 0.5 at exact x = 0
         /\                                      |      (Dirac delta: 0.5 * delta_0)
        /  \                                     |
       /    \                                    |\
     _/      \_                                  | \__
----'----+-----'-----> x               ----------+--`------> y
  area   0   area                       area = 0   0   area = 0.5
  0.5        0.5                                       (un-rescaled positive tail)
```

Written as a probability measure, the rectified density is a mixture of a **Dirac delta point mass** at $0$ and the un-rescaled positive tail:

$$
p_Y(y) = F_X(0)\,\delta_0(y) + p_X(y)\,\mathbf{1}_{y > 0},
$$

where $F_X(0) = \mathbb{P}(X \le 0)$ is the left-half probability mass ($0.5$ when $\mu = 0$). Notice the total mass is still $0.5 + 0.5 = 1.0$:

- **Rectified vs. Truncated:** A *truncated* distribution throws away $X < 0$ and rescales the positive half by $2\times$, producing **0% exact zeros**. A *rectified* distribution piles $X \le 0$ onto $x = 0$, producing **~50% exact zeros** at $\mu = 0$ (and higher sparsity if $\mu < 0$).

### Why $\mu$ and $\sigma$ must be fixed, never learned

The target distribution's parameters $(\mu, \sigma)$ are **fixed constants**, never learnable parameters. If gradient descent were allowed to optimize $\sigma$ (or $\mu$), it would drive $\sigma \to 0$ (or $\mu \to -\infty$), shrinking the target distribution to a point mass at $0$. The encoder **E** could then output all zeros for every image and trivially achieve zero prediction error and zero distribution-matching loss.

### Why Rectified Laplace ($p = 1$) beats Rectified Gaussian ($p = 2$)

Once rectified, *both* Gaussian and Laplace produce exact zeros at the same rate (50% for $\mu = 0$). The difference is the shape of the **positive tail**:

- **Rectified Gaussian ($p = 2$)** decays as $\exp(-y^2 / 2\sigma^2)$, which drops off super-exponentially and strongly penalizes any coordinate that fires far above $\sigma$. Active features get squashed into a narrow band.
- **Rectified Laplace ($p = 1$)** decays as $\exp(-y / \sigma)$—heavier tails that allow a few active coordinates to spike strongly when something salient occurs (such as a pusher-to-T contact) while other coordinates stay cleanly off at $0$.

This creates a useful split inside the representation: the **binary support** (which coordinates are non-zero) separates discrete regimes or entities, while the **continuous magnitudes** of active coordinates encode continuous within-regime state (such as exact pose or contact geometry).

---

## 3. How RDMReg works: Random Slices + Axis-Aligned Exact Quantiles

We want the empirical distribution of a batch of encoded vectors $E \in \mathbb{R}^{B \times d}$ to match the fixed $d$-dimensional RGG target distribution. Matching distributions directly in high dimensions suffers from the curse of dimensionality, and Rectified Generalized Gaussians are not closed under linear combinations, so RDMReg combines two complementary **exact 1D 2-Wasserstein** terms:

$$
\mathcal{L}_{\mathrm{rdmreg}} = \mathcal{L}_{\mathrm{rdmreg\_slice}} + w_{\mathrm{axis}}\,\mathcal{L}_{\mathrm{rdmreg\_axis}}.
$$

1. **Random Cramér-Wold slices (`L_rdmreg_slice`):** Sample a fresh detached target batch $Y \in \mathbb{R}^{B \times d}$ (`sample_rdmreg_target`) and $M$ random unit directions $C \in \mathbb{R}^{d \times M}$ ($c_m \sim \operatorname{Unif}(\mathbb{S}^{d-1})$). Project $U = EC$ and $V = YC$, sort each column along the batch axis, and take MSE. By the **Cramér-Wold theorem**, matching all 1D projections enforces joint independence across coordinates and penalizes rank collapse or copied dimensions.
2. **Axis-aligned exact quantiles (`L_rdmreg_axis`, weighted by `rdmreg.axis_weight`):** Sort each coordinate column $E[:, j]$ along the batch axis and take MSE directly against the **deterministic midpoint quantiles** (`rdmreg_quantiles`) of the resolved 1D prior:
   $$
   p_k = \frac{k + 0.5}{B}, \qquad q_k = \operatorname{ReLU}\!\big(F^{-1}(p_k;\, \mu_{\mathrm{eff}}, \sigma_{\mathrm{eff}})\big) \qquad (k = 0, \dots, B - 1),
   $$
   where closed-form $F^{-1}(p)$ exists for both Laplace ($\mu_{\mathrm{eff}} - \sigma_{\mathrm{eff}}\operatorname{sign}(2p - 1)\ln(1 - |2p - 1|)$) and Gaussian ($\mu_{\mathrm{eff}} + \sigma_{\mathrm{eff}}\sqrt{2}\,\operatorname{erfinv}(2p - 1)$).

### Why both terms are necessary

Pure random unit slices suffer from concentration of measure: for $c \sim \operatorname{Unif}(\mathbb{S}^{d-1})$, $\operatorname{Var}(e^\top c) \approx \frac{1}{d}\sum_j \sigma_j^2$, and the CLT blurs coordinate-wise sparsity into a near-Gaussian. An encoder can cheat pure random-slice RDMReg by parking most coordinates in a tight, always-on bump around the target mean ($\mu_Y \approx 0.58$, $\sigma \approx 0.2$, slashing `L_obs`) while inflating a handful of easy coordinates to $\sigma \approx 1.55$ to preserve the average variance. Axis-aligned matching closes that loophole completely (giving a ~9–11× stronger penalty against bimodal coordinate collapse with half the finite-sample floor of sampled targets and zero Monte Carlo target noise), while random slices continue to enforce cross-coordinate independence (catching copied/correlated dimensions that per-axis marginals cannot see). Setting `rdmreg.axis_weight = 0.0` cleanly recovers pure random-slice RDMReg for ablations.

### Why `sort` + MSE is the exact 1D 2-Wasserstein distance

Picture $B$ pebbles at 1D positions $u_1 \le u_2 \le \dots \le u_B$ (the projected or coordinate embeddings) and $B$ holes at $v_1 \le v_2 \le \dots \le v_B$ (the target quantiles or projected samples). Moving one pebble into each hole to minimize $\frac{1}{B}\sum_{i=1}^B (u_i - v_{\pi(i)})^2$ never crosses paths, because:

$$
\big((u_1 - v_2)^2 + (u_2 - v_1)^2\big) - \big((u_1 - v_1)^2 + (u_2 - v_2)^2\big) = 2(u_2 - u_1)(v_2 - v_1) > 0.
$$

Pairing the $i$-th smallest value with the $i$-th smallest target is therefore the exact squared 1D 2-Wasserstein distance $W_2^2$. It gives smooth linear gradients even under total collapse (all zeros) and handles the mixed discrete-continuous rectified distribution (point mass at $0$ + continuous positive tail) without any density estimation.

### Unit post-rectification variance scaling

Rectifying a unit-variance distribution cuts its variance sharply (for example, $\operatorname{ReLU}(\operatorname{Laplace}(0, 1/\sqrt{2}))$ has $\operatorname{Var}(Y) = 3/8$, and negative $\mu$ shrinks $\operatorname{Var}(Y)$ further). Without rescaling, switching between `rectify=True` and `rectify=False`, changing `prior`, or sweeping `mu` would shift both `L_obs` and `L_rdmreg` by a large factor relative to `L_dyn` / `L_rep`.

When `rdmreg.scale` is `None` (the default in `RDMRegConfig`), `resolve_rdmreg_params` ([`kwm/models/kwm_lp/rdmreg.py`](../../kwm/models/kwm_lp/rdmreg.py)) interprets `rdmreg.mu` in unit pre-rectification std units ($X_0 \sim \mathcal{GN}_p(\mu, \sigma_0)$ with $\operatorname{Var}(X_0) = 1$), computes the exact closed-form post-rectification variance $\operatorname{Var}(Y_0)$ (`rectified_moments`), and scales both $\mu$ and $\sigma_0$ by $1 / \sqrt{\operatorname{Var}(Y_0)}$:

- Rescaling $X_0$ by a positive constant preserves the zero-crossing ratio $\mu / \sigma$, so sparsity $\mathbb{P}(X \le 0)$ depends only on `(prior, mu)`.
- The resulting target $Y$ always has marginal variance $\operatorname{Var}(Y) = 1.0$ across every `(prior, rectify, mu)` ablation—matching `kwm_patch`'s LayerNorm'd `L_pred_viz` baseline (`1.0`) so loss weights (`l_obs`, `l_roll_obs`, `l_rdmreg`) stay on one consistent scale.
- Setting `rdmreg.scale` to an explicit positive float bypasses auto-rescaling and uses `(mu, scale)` literally.

### Implementation in `kwm/models/kwm_lp/rdmreg.py` and `RepReLU`

[`kwm/models/kwm_lp/rdmreg.py`](../../kwm/models/kwm_lp/rdmreg.py) implements `rdmreg_quantiles`, `rdmreg_loss_parts`, `rdmreg_loss`, and `rep_relu` (all defaults live in `RDMRegConfig` in [`kwm/models/kwm_lp/config.py`](../../kwm/models/kwm_lp/config.py)):

- **`rdmreg_loss_parts` / `rdmreg_loss`** operate per timestep on `(B, T - 1, d_target)` (transposed to `(T - 1, B, d_target)`), compute in `float32` with `torch.autocast(..., enabled=False)` (sorting and `bmm` stay numerically crisp under bf16 autocast), draw fresh on-device targets `Y` and independent random unit directions `(T - 1, d_target, n_slices)` per timestep, add `axis_weight * axis_loss` against deterministic `rdmreg_quantiles(B, ...)`, and return `0.0` when `B < 2`. `KWMLp.loss` logs `L_rdmreg`, `L_rdmreg_slice`, and `L_rdmreg_axis`.
- **`rep_relu(x, surrogate)`** applies exact `ReLU` on the forward pass (true non-negative zeros) with a smooth straight-through surrogate on the backward pass:

```python
s = F.softplus(x) if surrogate == "softplus" else F.gelu(x)
return x.relu().detach() + (s - s.detach())
```

Plain `ReLU` has exact zero gradient whenever $x < 0$, so a unit pushed negative early in training can die permanently even when RDMReg wants it active on part of the batch. `RepReLU` preserves exact non-negative sparsity on the forward pass while letting smooth gradients revive dead coordinates during backpropagation. `RDMRegConfig.rep_relu_surrogate` defaults to `"softplus"` (strictly monotone derivative everywhere—no sign-flip bump on $x < 0$ where GeLU's derivative dips negative) and also supports `"gelu"` for direct Rectified LpJEPA / LpWM parity ablations. Setting `rdmreg.rectify=False` disables `RepReLU` on both **E** and **H** (recovering dense Gaussian targets when paired with `rdmreg.prior="gaussian"`).

---

## 4. How $L_p$ grounding plugs into K-WM (`kwm_lp`)

Adapting LpWM's regularizer to a stateful predict-correct filter requires three structural boundaries:

### Why the target encoder E must be stateless

You cannot simply drop **D**\_vis and apply RDMReg directly to the knowledge state **K**ₜ₊₁. Because **K**ₜ₊₁ = **C**(**P**(**K**ₜ, aₜ), **O**ₜ₊₁) has a path from **K**ₜ and aₜ, the filter could cheat: **C** sets $\Delta = 0$ (ignoring **O**ₜ₊₁ completely) while **P** evolves an action- or noise-driven trajectory whose batch marginal matches Rectified Laplace. Both `L_dyn`/`L_rep` and `L_rdmreg` would hit zero while the model is totally blind to observations.

Computing the target **e**ₜ₊₁ = **E**(**O**ₜ₊₁^vis) from frame $t+1$'s visual patches alone—with zero access to **K** or $a$—closes that loophole.

### Why E must be visual-only (with proprioception grounded separately on K via D\_prop)

Handing raw low-dimensional proprioception `(x_p, y_p, vx, vy)` directly to a jointly trained target encoder **E** creates an irresistible shortcut on Push-T: pusher kinematics are exact, linear in actions, include velocity, and involve zero contact physics, whereas the grey T-block only moves on contact. A multimodal **E** can completely ignore all 196 DINOv2 patches and expand the 4 proprio floats into high-variance sparse features that are >99% predictable over 15 open-loop steps—leaving the model blind to the T-block.

Making **E** strictly visual-only (`TargetEncoder.forward(visual)`) and grounding proprioception directly on **K** via `kwm_core`'s shared `ProprioReadout` (**D**\_prop, matching `kwm_patch`) removes the direct route: **E** no longer receives exact pusher state or velocity and must build **e** from visual patches, while **D**\_prop grounds proprioception cleanly in both training (`L_prop`, `L_roll_prop`) and planning (`goal_cost(..., alpha)`).

This narrows the shortcut but does not close it. The pusher is visible in every frame, so **E** can still encode only the pusher's position and ignore the T-block. RDMReg cannot detect this, because it checks the shape of **e**'s distribution, not what **e** is about: in a toy check with batch size 32 and 64 target dimensions, a small MLP given only a uniform 2D position reached an `L_rdmreg` of about 0.31, against about 0.33 for true samples from the prior. `L_obs` does not rule it out either, since the pusher is easier to predict than the T-block. Watch the T-block pose probes in `suite=diagnostics` (see [diagnostics.md](diagnostics.md)) rather than reading a low `L_rdmreg` as proof that **E** sees the block.

### Why C still reads perception tokens Z from R(K̂, O), not e

In LpWM, the encoder output feeds directly into the dynamics model. In `kwm_lp`, **C** continues to read multimodal observation tokens **O** (visual patches + proprioception) through `kwm_core`'s perception readout **R**(**K̂**, **O**), while **E** is strictly the visual grounding target (and visual goal encoder):

1. **Clean, unconfounded comparison against `kwm_patch`.** Keeping the shared filter (**P**, **C**, **R**), shared proprioception readout (**D**\_prop), shared core losses (`l_prop`, `l_dyn`, `l_rep`, `l_var`, `l_roll_match`, `l_roll_prop`), observation inputs (cached DINOv2 patches + proprioception), and optimizer identical ensures any difference between `kwm_patch` and `kwm_lp` comes solely from visual grounding: frozen patch decoding (**D**\_vis) vs. learned-target RDMReg embeddings (**E** + **H**).
2. **Spatial detail for belief updates.** **R** lets each knowledge token cross-attend directly over the 14 × 14 DINOv2 patch grid and proprioception tokens rather than bottlenecking perception through a single global vector **e**—and prevents **C** from being starved of observation signal early in training while **E** is still random.
3. **Zero encoder overhead in the real-loop filter.** During acting and MPC replanning, **E** never runs inside the real-loop filter; it runs only once at the start of an episode to compute the visual goal vector **e**_g = **E**(**O**_g^vis), paired with normalized goal proprio in `LpGoal(target, proprio)`. CEM scores `KWMLp.target_dist(H(K_final), e_g) + alpha * MSE(D_prop(K_final), goal.proprio)` (skipping `D_prop` when `alpha == 0.0`, matching `kwm_patch`).

### Controlled comparison vs. follow-up experiments

For the primary `kwm_patch` vs. `kwm_lp` benchmark on Push-T, **E** consumes the exact same frozen 14 × 14 DINOv2 patch tokens as `kwm_patch`'s **D**\_vis and shares the entire `kwm_core` filter, **D**\_prop, and core loss weights (`l_prop`, `l_dyn`, `l_rep`, `l_var`, `l_roll_match`, `l_roll_prop`). Deeper $L_p$-specific extensions—replacing frozen DINOv2 with an end-to-end pixel ViT, making **K** itself sparse, adding within-episode temporal centering to RDMReg (to prevent static background features from satisfying batch-level RDMReg in cluttered scenes), or adding temporal-Jaccard / inverse-dynamics losses—belong in separate follow-up experiments.

## Open questions

Ablation sweeps on the implemented `kwm_lp` settings (target width `d_target`, RDMReg weights `loss.l_rdmreg` and `rdmreg.axis_weight`, `rdmreg.prior` / `rdmreg.rectify` / `rdmreg.mu`, `rdmreg.rep_relu_surrogate` `"softplus"` vs. `"gelu"`, and whether matching **H**(**K̂**ₜ₊₁) alone vs. also supervising **H**(**K**ₜ₊₁) works better) are tracked in [../method_overview.md](../method_overview.md#open-questions-and-variants-to-ablate).
