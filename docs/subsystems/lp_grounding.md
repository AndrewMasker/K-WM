# Lp Observation Grounding and RDMReg (`kwm_lp`)

> **Implemented in [`kwm/models/kwm_lp/`](../../kwm/models/kwm_lp/README.md)** (`TargetEncoder` for **E**, `ObsHead` for **H**, `rdmreg.py` for `RepReLU` and RDMReg, and `KWMLp` / `LpGoal` in `model.py`; settings and defaults live once in [`kwm/models/kwm_lp/config.py`](../../kwm/models/kwm_lp/config.py)). This document explains the math and intuition behind `kwm_lp`'s learned-target grounding—where "$L_p$" comes from, what a Rectified Generalized Gaussian looks like, how RDMReg prevents collapse via exact 1D 2-Wasserstein matching, and how it plugs cleanly into K-WM's shared predict-correct filter (`kwm_core`). See [../method_overview.md](../method_overview.md#variant-2-learned-target-lp-grounding-kwm_lp) for the summary and ablations.

Both `kwm_patch` and `kwm_lp` are latent-space JEPAs (neither predicts raw pixels). The difference is **whether the grounding targets across all modalities of O (frozen visual patches + proprioception) are fixed or jointly learned**:

- **`kwm_patch` (frozen-target JEPA)** predicts fixed targets for every modality of **O** via a multimodal observation decoder **D**—a visual patch head **D**\_vis predicts the frozen 14 × 14 spatial patch tokens of DINOv2, and a proprioception head **D**\_prop (`ProprioReadout`) predicts robot proprioception. Because DINOv2 is frozen and proprioception comes from sensors, the targets cannot collapse—but **K** must carry enough spatial detail to predict every patch, even unpredictable background clutter.
- **`kwm_lp` (learned-target JEPA)** drops the multimodal observation decoder **D** (both **D**\_vis and **D**\_prop, neither of which lives in `kwm_core`) and replaces it with a **learned, stateless target encoder E** over all modalities of **O** (`eₜ₊₁ = E(Oₜ₊₁)`) and a lightweight **content-query prediction head H** (`êₜ₊₁ = H(K̂ₜ₊₁)`). Because **E** is trained jointly with the world model, **E** can discard unpredictable visual details—provided an anti-collapse regularizer stops **E** from mapping every frame to a constant.

That anti-collapse regularizer is **RDMReg** (Rectified Distribution-Matching Regularizer), from **LpWM** (*LpWM: A Case for Sparse Representations in World Models*, arXiv:2608.22764), **Rectified LpJEPA** (arXiv:2602.01456), and the closely related **LeWorldModel / LeWM** (arXiv:2603.19312).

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

This creates a useful split inside the representation: the **binary support** (which coordinates are non-zero) separates discrete regimes or entities, while the **continuous magnitudes** of active coordinates encode continuous within-regime state (such as exact pose or velocity).

---

## 3. How RDMReg works: Cramér-Wold + Exact 1D 2-Wasserstein

We want the empirical distribution of a batch of encoded vectors $E \in \mathbb{R}^{B \times d}$ to match the fixed $d$-dimensional RGG target distribution. Matching distributions directly in high dimensions ($d \ge 64$) suffers from the curse of dimensionality.

SIGReg (used in LeWM for dense Gaussians) sidesteps this analytically because linear projections of a Gaussian are still Gaussian, with a closed-form characteristic function. **Rectified Generalized Gaussians are not closed under linear combinations**, so RDMReg instead compares fresh target samples using the **sliced 2-Wasserstein distance** in three steps:

1. **Sample a fresh detached target batch $Y \in \mathbb{R}^{B \times d}$.** Draw i.i.d. samples on-device from the fixed $\mathcal{GN}_p(\mu_{\mathrm{eff}}, \sigma_{\mathrm{eff}})$ and apply `.relu()` when `rdmreg.rectify=True` (`sample_rdmreg_target` in [`kwm/models/kwm_lp/rdmreg.py`](../../kwm/models/kwm_lp/rdmreg.py)).
2. **Project onto $M$ random unit directions (Cramér-Wold theorem).** Sample $C \in \mathbb{R}^{d \times M}$ with unit-norm columns $c_m \sim \operatorname{Unif}(\mathbb{S}^{d-1})$ and compute 1D projections $U = E C$ and $V = Y C$ (both shape `(B, M)`). By the **Cramér-Wold theorem**, two distributions in $\mathbb{R}^d$ are identical if and only if all of their 1D projections $c^\top e$ and $c^\top y$ match for every direction $c \in \mathbb{S}^{d-1}$.
3. **Sort along the batch axis and take MSE (exact 1D 2-Wasserstein).** Sort each column of $U$ and $V$ in ascending order across the $B$ batch items and compute the mean squared difference between the sorted values.

### Why `sort` + MSE is the exact 1D 2-Wasserstein distance

Picture $B$ pebbles at 1D positions $u_1 \le u_2 \le \dots \le u_B$ (the projected embeddings) and $B$ holes at $v_1 \le v_2 \le \dots \le v_B$ (the projected target samples). We want to move one pebble into each hole to minimize total squared travel distance $\frac{1}{B}\sum_{i=1}^B (u_i - v_{\pi(i)})^2$.

Any assignment where two paths cross ($u_1 < u_2$ sent to $v_2 > v_1$) is strictly more expensive than uncrossing them:

$$
\big((u_1 - v_2)^2 + (u_2 - v_1)^2\big) - \big((u_1 - v_1)^2 + (u_2 - v_2)^2\big) = 2(u_2 - u_1)(v_2 - v_1) > 0.
$$

Therefore, the optimal transport matching in 1D is **always** pairing the $i$-th smallest pebble with the $i$-th smallest hole. Sorting both columns and computing MSE is not an approximation—it is the exact squared 2-Wasserstein distance $W_2^2$ on each 1D slice.

Two practical properties make 1D $W_2^2$ ideal here:

- **Smooth gradients even under total collapse.** Unlike KL divergence (which blows up or goes flat when supports do not overlap), Wasserstein measures literal geometric distance between points. Even if every embedding collapses to $0$, each point receives a clean linear gradient pulling it toward its matched target quantile.
- **Handles mixed discrete-continuous distributions effortlessly.** No density estimation or special-case delta handling is needed: ~50% of the target samples are exact zeros, so sorting naturally lines up the zero mass and the continuous positive tail together.

### How RDMReg responds to each mode of collapse

- **Complete collapse** (all frames map to one vector $e_0$): every 1D projection $U[:, m]$ is constant, while $V[:, m]$ is spread out, producing a large $W_2^2$ penalty.
- **Dimensional / rank collapse** (embeddings live in a low-dimensional subspace): directions orthogonal to that subspace see $U[:, m] \approx 0$ while $V[:, m]$ has full variance. A random direction is only partly orthogonal to it, so this penalty weakens as the subspace grows (see below).
- **Correlated / redundant coordinates** (e.g. $e_1 = e_2$): along directions such as $c = (1, -1, 0, \dots)/\sqrt{2}$, $c^\top e = 0$ identically, whereas independent target coordinates keep full spread along $c$.

**Partial redundancy is only weakly penalized at small batch sizes.** Total collapse is expensive, but an embedding whose marginals are right and whose coordinates repeat each other looks almost correct along most random directions. The loss also has a finite-sample floor, because two batches drawn from the same distribution never sort to identical values. Measured with the default prior at $B = 32$, $d = 128$:

| Embedding | `rdmreg_loss` | RankMe |
| --- | --- | --- |
| Independent draws from the target (the floor) | 0.16 | 121 |
| 16 independent coordinates, each copied 8 times | 0.21 | 15 |
| All zeros | 1.34 | n/a |

`L_obs` can therefore pull **E** toward a low-rank code at little cost in `L_rdmreg`. Check `e_rankme` in `suite=diagnostics` early in a run rather than reading a low `L_rdmreg` as proof of a full-rank embedding. A larger batch lowers the floor (0.013 at $B = 512$, against 0.059 for the 16-coordinate case), which makes redundancy stand out more.

### Unit post-rectification variance scaling

Rectifying a unit-variance distribution cuts its variance sharply (for example, $\operatorname{ReLU}(\operatorname{Laplace}(0, 1/\sqrt{2}))$ has $\operatorname{Var}(Y) = 3/8$, and negative $\mu$ shrinks $\operatorname{Var}(Y)$ further). Without rescaling, switching between `rectify=True` and `rectify=False`, changing `prior`, or sweeping `mu` would shift both `L_obs` and `L_rdmreg` by a large factor relative to `L_dyn` / `L_rep`.

When `rdmreg.scale` is `None` (the default in `RDMRegConfig`), `resolve_rdmreg_params` ([`kwm/models/kwm_lp/rdmreg.py`](../../kwm/models/kwm_lp/rdmreg.py)) interprets `rdmreg.mu` in unit pre-rectification std units ($X_0 \sim \mathcal{GN}_p(\mu, \sigma_0)$ with $\operatorname{Var}(X_0) = 1$), computes the exact closed-form post-rectification variance $\operatorname{Var}(Y_0)$ (`rectified_moments`), and scales both $\mu$ and $\sigma_0$ by $1 / \sqrt{\operatorname{Var}(Y_0)}$:

- Rescaling $X_0$ by a positive constant preserves the zero-crossing ratio $\mu / \sigma$, so sparsity $\mathbb{P}(X \le 0)$ depends only on `(prior, mu)`.
- The resulting target $Y$ always has marginal variance $\operatorname{Var}(Y) = 1.0$ across every `(prior, rectify, mu)` ablation—matching `kwm_patch`'s LayerNorm'd `L_rec_viz` baseline (`1.0`) so loss weights (`l_obs`, `l_roll_obs`, `l_rdmreg`) stay on one consistent scale.
- Setting `rdmreg.scale` to an explicit positive float bypasses auto-rescaling and uses `(mu, scale)` literally.

### Implementation in `kwm/models/kwm_lp/rdmreg.py` and `RepReLU`

[`kwm/models/kwm_lp/rdmreg.py`](../../kwm/models/kwm_lp/rdmreg.py) implements `rdmreg_loss` and `rep_relu` (all defaults live in `RDMRegConfig` in [`kwm/models/kwm_lp/config.py`](../../kwm/models/kwm_lp/config.py)):

- **`rdmreg_loss`** operates per timestep on `(B, T - 1, d_target)` (transposed to `(T - 1, B, d_target)`), computes in `float32` (sorting and variance matching stay numerically crisp under bf16 autocast), draws fresh on-device targets `Y` (inverse CDF for Laplace, `randn` for Gaussian—zero CPU-GPU syncs) and independent random unit directions `(T - 1, d_target, n_slices)` per timestep, and returns `0.0` when `B < 2`.
- **`rep_relu(x, surrogate)`** applies exact `ReLU` on the forward pass (true non-negative zeros) with a smooth straight-through surrogate on the backward pass:

```python
s = F.softplus(x) if surrogate == "softplus" else F.gelu(x)
return x.relu().detach() + (s - s.detach())
```

Plain `ReLU` has exact zero gradient whenever $x < 0$, so a unit pushed negative early in training can die permanently even when RDMReg wants it active on part of the batch. `RepReLU` preserves exact non-negative sparsity on the forward pass while letting smooth gradients revive dead coordinates during backpropagation. `RDMRegConfig.rep_relu_surrogate` defaults to `"softplus"` (strictly monotone derivative everywhere—no sign-flip bump on $x < 0$ where GeLU's derivative dips negative) and also supports `"gelu"` for direct Rectified LpJEPA / LpWM parity ablations. Setting `rdmreg.rectify=False` disables `RepReLU` on both **E** and **H** (recovering dense Gaussian targets when paired with `rdmreg.prior="gaussian"`).

---

## 4. How $L_p$ grounding plugs into K-WM (`kwm_lp`)

Adapting LpWM's regularizer to a stateful predict-correct filter requires two structural boundaries:

### Why the target encoder E must be stateless

You cannot simply drop the decoder **D** and apply RDMReg directly to the knowledge state **K**ₜ₊₁. Because **K**ₜ₊₁ = **C**(**P**(**K**ₜ, aₜ), **O**ₜ₊₁) has a path from **K**ₜ and aₜ, the filter could cheat: **C** sets $\Delta = 0$ (ignoring **O**ₜ₊₁ completely) while **P** evolves an action- or noise-driven trajectory whose batch marginal matches Rectified Laplace. Both `L_dyn`/`L_rep` and `L_rdmreg` would hit zero while the model is totally blind to observations.

Computing the target **e**ₜ₊₁ = **E**(**O**ₜ₊₁) from frame $t+1$ alone—with zero access to **K** or $a$—closes that loophole. The only way **H**(**K̂**ₜ₊₁) can predict **E**(**O**ₜ₊₁) is if **K** actually tracks what is happening in the observations.

### Why C still reads perception tokens Z from R(K̂, O), not e

In LpWM, the encoder output feeds directly into the dynamics model. In `kwm_lp`, **C** continues to read multimodal observation tokens **O** (visual patches + proprioception) through `kwm_core`'s perception readout **R**(**K̂**, **O**), while **E** is strictly the grounding target (and goal encoder):

1. **Clean, unconfounded comparison against `kwm_patch`.** Keeping the shared filter (**P**, **C**, **R**), filter dynamics losses (`l_dyn`, `l_rep`, `l_var`, `l_roll_match`), observation inputs (cached DINOv2 patches + proprioception), and optimizer identical ensures any difference between `kwm_patch` and `kwm_lp` comes solely from observation grounding: multimodal observation decoding (**D** = **D**\_vis + **D**\_prop) vs. learned-target RDMReg embeddings (**E** + **H**, with no **D**).
2. **Spatial detail for belief updates.** **R** lets each knowledge token cross-attend directly over the 14 × 14 DINOv2 patch grid and proprioception tokens rather than bottlenecking perception through a single global vector **e**—and prevents **C** from being starved of observation signal early in training while **E** is still random.
3. **Zero filter overhead at inference.** During acting and MPC replanning, **E** never runs inside the real-loop filter; it runs only once at the start of an episode to compute the goal vector **e**_g = **E**(**O**_g) over all modalities of the goal observation (image + proprioception), and CEM scores `KWMLp.target_dist(H(K_final), e_g)` (elementwise MSE, matching RDMReg's $1 / d_{\mathrm{target}}$ unit-sphere scale, with no decoder **D** in the planning loop). Because `kwm_lp` has no separate proprio head, `goal_cost` raises `ValueError` if called with `alpha != 1.0`.

### Controlled comparison vs. follow-up experiments

For the primary `kwm_patch` vs. `kwm_lp` benchmark on Push-T, **E** consumes the exact same multimodal observations **O** (cached frozen 14 × 14 DINOv2 patch tokens + normalized proprioception) as `kwm_patch` and shares the entire `kwm_core` filter and belief-dynamics weights (`l_dyn`, `l_rep`, `l_var`, `l_roll_match`) with no observation decoder **D**. Deeper $L_p$-specific extensions—replacing frozen DINOv2 with an end-to-end pixel ViT, making **K** itself sparse, adding within-episode temporal centering to RDMReg (to prevent static background features from satisfying batch-level RDMReg in cluttered scenes), or adding temporal-Jaccard / inverse-dynamics losses—belong in separate follow-up experiments.

## Open questions

Ablation sweeps on the implemented `kwm_lp` settings (target width `d_target`, RDMReg weight `loss.l_rdmreg`, `rdmreg.prior` / `rdmreg.rectify` / `rdmreg.mu`, `rdmreg.rep_relu_surrogate` `"softplus"` vs. `"gelu"`, whether matching **H**(**K̂**ₜ₊₁) alone vs. also supervising **H**(**K**ₜ₊₁) works better, and whether adding an auxiliary **D**\_prop head helps over multimodal **E**(**O**) alone) are tracked in [../method_overview.md](../method_overview.md#open-questions-and-variants-to-ablate).
