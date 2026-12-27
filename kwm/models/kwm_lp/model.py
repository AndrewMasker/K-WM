"""Learned-target Lp K-WM model, K-WM-Lp (see docs/method_overview.md, docs/subsystems/lp_grounding.md).

``KWMLp`` inherits the shared predict/correct filter and proprioception readout
D_prop from ``KWMBase`` (``kwm/models/kwm_core/base.py``), drops the visual
patch decoder D_vis, and replaces it with a jointly learned, stateless visual
target encoder E (``TargetEncoder`` in ``target_encoder.py``) regularized by
RDMReg (``rdmreg.py``) and a thin content-query prediction head H (``ObsHead``
in ``obs_head.py``). Every size and loss weight lives in ``KWMLpConfig``
(``config.py``).

The training loss
-----------------
``loss(batch)`` delegates the two-stage filter and proprioception pass to
``KWMBase._run_filter_losses`` (which computes ``L_prop``, ``L_dyn``, ``L_rep``,
``L_var``, ``L_roll_match``, and ``L_roll_prop``) and adds the visual Lp
grounding terms on top of the returned ``FilterRollout``:

1. ``e = E(O_vis[1:T])``: stateless visual-only target encoder runs once over
   frames ``1..T-1``, with zero access to K, actions, or proprioception.
2. ``L_obs``: elementwise MSE (``target_dist``) between ``H(K_hat_closed)`` and
   ``e``, training E, H, P, and earlier C steps via BPTT without letting C copy
   ``e_{t+1}`` directly into ``K_{t+1}``.
3. ``L_roll_obs``: ``target_dist`` between ``H(K_open)`` and live
   ``e[:, target_index - 1]`` (backpropagating into E so E prefers
   multi-step-predictable visual features; skipped when
   ``loss.rollout_steps == 0``).
4. ``L_rdmreg``: per-timestep sliced + axis-aligned exact-quantile 1D
   2-Wasserstein matching of ``e`` across the batch to the fixed target prior
   (default: unit-variance Rectified Laplace).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn

from kwm.models.kwm_core import KWMBase, KWMBelief

from .config import KWMLpConfig
from .obs_head import ObsHead
from .rdmreg import rdmreg_loss_parts
from .target_encoder import TargetEncoder


@dataclass
class LpGoal:
    """Encoded planning goal for K-WM-Lp: visual target embedding ``e_g = E(O_g^{vis})`` and normalized proprio.

    target: ``(b, d_target)`` visual target embedding produced by ``TargetEncoder``.
    proprio: ``(b, proprio_dim)`` normalized agent state in z-scored model units.
    """

    target: torch.Tensor
    proprio: torch.Tensor

    def expand_one(self, index: int, n: int) -> "LpGoal":
        """Take goal ``index`` and repeat it ``n`` times as a zero-copy view (for CEM candidates)."""
        return LpGoal(
            target=self.target[index : index + 1].expand(n, -1),
            proprio=self.proprio[index : index + 1].expand(n, -1),
        )

    def select(self, indices: torch.Tensor) -> "LpGoal":
        """Gather goals by 1D integer tensor ``indices`` (for multi-goal CEM batching)."""
        return LpGoal(
            target=self.target[indices],
            proprio=self.proprio[indices],
        )


class KWMLp(KWMBase):
    """K-WM-Lp: shared K-WM filter + D_prop (``KWMBase``) + visual target encoder E (``TargetEncoder``) + head H (``ObsHead``).

    Step-by-step interface (the method overview's predict/correct loop):
        init_belief(obs)              K_0 from the first frame: random draws refined by C (inherited)
        predict(belief, action)       P: imagine one model step (frameskip env steps) (inherited)
        correct(belief, obs)          C: correct the prediction with the observation that followed (inherited)
        read_proprio(K)               D_prop: agent state from K (inherited)
        encode_target(visual)         E: stateless visual patch tokens -> (..., d_target)
        predict_target(K)             H: knowledge state(s) -> predicted visual target (..., d_target)
        target_dist(pred, target)     elementwise MSE in float32: (..., d_target) twice -> (...)
        encode_goal(obs)              map a goal frame once into LpGoal (E(O_g^{vis}) + proprio)
        goal_cost(belief, goal, ...)  terminal target_dist(H(K_final), e_g) + alpha * D_prop(K_final) MSE

    Training contract (called by kwm/train.py and kwm/runs.py):
        loss(batch)               core filter + proprio losses + L_obs + L_roll_obs + L_rdmreg
        configure_optimizers()    one AdamW over every trainable parameter (inherited)
        train_window()            (window_len, frameskip) for the data windows (inherited)
        trainable_state_dict()    the state dict without the frozen encoder (inherited)

    Args:
        cfg: architecture, RDMReg, and loss settings; Push-T defaults in
            ``KWMLpConfig`` if omitted.
        encoder: a ready-made frozen visual encoder (tests pass a tiny stand-in).
        load_encoder: if False and no encoder is given, build without one.
            The model then accepts cached tokens only, and nothing is downloaded.

    Submodules:
        encoder          frozen DINOv2 ViT-S/14 (or None) (inherited)
        predictor        P (inherited)
        corrector        C, which holds the perception readout R (inherited)
        proprio_readout  shared proprioception readout head D_prop on K (inherited)
        target_encoder   stateless visual-only target encoder E (target_encoder.py)
        obs_head         content-query prediction head H on K (obs_head.py)
    """

    CONFIG_CLS = KWMLpConfig

    def __init__(
        self,
        cfg: KWMLpConfig | None = None,
        encoder: nn.Module | None = None,
        load_encoder: bool | None = None,
    ):
        """Build the shared filter + D_prop submodules and visual Lp grounding heads (E, H) from ``cfg``."""
        super().__init__(cfg=cfg, encoder=encoder, load_encoder=load_encoder)
        cfg = self.cfg                                                        # resolved KWMLpConfig
        # Stateless visual-only target encoder E: maps O_{t+1}^{vis} -> sparse non-negative e_{t+1}.
        self.target_encoder = TargetEncoder(
            d_obs              = cfg.target_encoder.d_obs,
            n_patches          = cfg.n_patches,
            d_pos              = cfg.target_encoder.d_pos,
            d_viz              = cfg.visual_dim,
            n_queries          = cfg.target_encoder.n_queries,
            d_enc              = cfg.target_encoder.d_enc,
            depth              = cfg.target_encoder.depth,
            n_heads            = cfg.target_encoder.n_heads,
            d_proj             = cfg.target_encoder.d_proj,
            d_target           = cfg.d_target,
            hidden_ratio       = cfg.target_encoder.hidden_ratio,
            dropout            = cfg.target_encoder.dropout,
            qk_norm            = cfg.qk_norm,
            rectify            = cfg.rdmreg.rectify,
            rep_relu_surrogate = cfg.rdmreg.rep_relu_surrogate,
        )
        # Observation-embedding prediction head H: reads e_hat out of unordered knowledge tokens K.
        self.obs_head = ObsHead(
            n_queries          = cfg.obs_head.n_queries,
            d_head             = cfg.obs_head.d_head,
            depth              = cfg.obs_head.depth,
            n_heads            = cfg.obs_head.n_heads,
            d_K                = cfg.d_K,
            d_target           = cfg.d_target,
            hidden_ratio       = cfg.obs_head.hidden_ratio,
            dropout            = cfg.obs_head.dropout,
            qk_norm            = cfg.qk_norm,
            rectify            = cfg.rdmreg.rectify,
            rep_relu_surrogate = cfg.rdmreg.rep_relu_surrogate,
        )

    def configure_perf(self, perf: Any) -> None:
        """Apply shared perf settings and compile E and H transformers when ``perf.compile`` is on."""
        super().configure_perf(perf)
        if perf.compile:
            self.target_encoder.transformer.compile(mode=perf.compile_mode)
            self.obs_head.transformer.compile(mode=perf.compile_mode)

    # ---------------------------------------------------- target space helpers
    def encode_target(self, visual: torch.Tensor) -> torch.Tensor:
        """Encode visual patch tokens ``(..., n_patches, visual_dim)`` -> ``(..., d_target)``."""
        if visual.ndim < 3:                                                   # fail loudly on missing batch or patch axis
            raise ValueError(f"expected at least 3D visual (..., n_patches, visual_dim), got shape {tuple(visual.shape)}")
        lead = visual.shape[:-2]                                              # leading axes, e.g. (B,) or (B, T - 1)
        return self.target_encoder(visual.flatten(0, -3)).unflatten(0, lead)  # (..., d_target)

    def predict_target(self, K: torch.Tensor) -> torch.Tensor:
        """Predict visual target embedding(s) from knowledge states ``K (..., n_K, d_K)`` -> ``(..., d_target)``."""
        if K.ndim < 3:                                                        # fail loudly on missing batch or token axis
            raise ValueError(f"expected at least 3D K (..., n_K, d_K), got shape {tuple(K.shape)}")
        lead = K.shape[:-2]                                                   # leading axes, e.g. (B,) or (B, T - 1)
        return self.obs_head(K.flatten(0, -3)).unflatten(0, lead)             # (..., d_target)

    @staticmethod
    def target_dist(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Elementwise MSE in float32 along the target axis: ``(..., d_target)`` twice -> ``(...)``.

        Shared across ``L_obs``, ``L_roll_obs``, ``goal_cost``, and
        diagnostics so training, planning, and evaluation measure target error
        identically. Averaging over ``d_target`` matches ``KWMBase.token_dist``
        and keeps ``L_obs`` on the exact same ``1 / d_target`` scale as
        unit-sphere ``rdmreg_loss``.
        """
        return (pred.float() - target.float()).pow(2).mean(dim=-1)

    # ------------------------------------------------------------- planning
    def encode_goal(
        self,
        obs: Mapping[str, torch.Tensor],
        generator: torch.Generator | None = None,
    ) -> LpGoal:
        """Goal frame ``(b, 1, ...)`` -> ``LpGoal`` via visual ``TargetEncoder`` E and normalized proprio.

        ``generator`` is accepted for ``BeliefModel`` protocol compatibility
        and unused because E is deterministic in ``eval()`` mode.
        """
        del generator                                                         # E is deterministic; no patch subsampling
        obs_t = self._encode_single_obs(obs)                                  # visual (b, P, D_v), proprio (b, D_p)
        return LpGoal(target=self.target_encoder(obs_t["visual"]), proprio=obs_t["proprio"])

    def goal_cost(self, belief: KWMBelief, goal: LpGoal, alpha: float = 1.0) -> torch.Tensor:
        """Terminal planning cost per candidate, shape ``(b,)``: visual target MSE + ``alpha`` * proprio MSE.

        Visual cost is ``target_dist(H(K_final), e_g)``; proprio cost comes
        from shared ``D_prop(K_final)`` (skipped when ``alpha == 0`` for
        vision-only planning), matching ``KWMPatch.goal_cost``. Computed in
        float32 so bf16 autocast never rounds away close elite differences.
        """
        if alpha < 0.0:                                                       # fail loudly on negative proprio weight
            raise ValueError(f"alpha must be >= 0; got {alpha}")
        loss_visual = self.target_dist(self.obs_head(belief.K), goal.target)  # (b,) float32
        if alpha == 0.0:                                                      # vision-only ablation: skip ProprioReadout
            return loss_visual
        pred_proprio = self.proprio_readout(K=belief.K)                       # (b, proprio_dim)
        loss_proprio = ((pred_proprio.float() - goal.proprio.float()) ** 2).mean(dim=1)  # (b,) float32
        return loss_visual + alpha * loss_proprio

    # ---------------------------------------------------------------- losses
    def loss(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The K-WM-Lp training loss on one batch of windows (see the module docstring).

        batch: ``{"obs": {"visual": (B, T, ...), "proprio": (B, T, proprio_dim)},
                 "action": (B, T, model_action_dim)}``
        In training, T is ``loss.window_len`` (``train_window()``). The window's
        last action is never used: nothing after the last frame is predicted.

        Returns ``(total_loss, components)``. ``total_loss`` sums the core
        filter + proprio losses and ``L_obs``, ``L_roll_obs``, and
        ``L_rdmreg``, each times its ``loss.l_<term>`` weight. ``components``
        holds every loss term plus ``d_dyn``, ``d_rep``, ``delta_K_norm``,
        ``L_rdmreg_slice``, ``L_rdmreg_axis``, ``e_l0``, and ``e_hat_l0``
        diagnostics.
        """
        core_loss, core_parts, r = self._run_filter_losses(batch)

        # Visual-only target encoder E runs once on target frames O_vis[1:T] (zero access to K, actions, or proprio).
        e = self.encode_target(r.obs["visual"][:, 1:])                        # (B, T - 1, d_target)

        # Stage 1 visual grounding: H predicts e from one-step predictions K_hat_closed (1..T-1).
        e_hat = self.predict_target(r.K_hat_closed)                           # (B, T - 1, d_target)
        L_obs = self.target_dist(e_hat, e).mean()

        # Anti-collapse regularizer: per-timestep sliced + axis-aligned 1D 2-Wasserstein matching on stateless e.
        rc = self.cfg.rdmreg
        L_rdmreg, L_rdmreg_slice, L_rdmreg_axis = rdmreg_loss_parts(
            e, prior=rc.prior, rectify=rc.rectify, mu=rc.mu, scale=rc.scale,
            n_slices=rc.n_slices, axis_weight=rc.axis_weight,
        )

        # Stage 2 visual grounding: H predicts live targets e_open from open-loop rollouts K_open.
        if r.K_open is not None:
            # target_index holds frame indices in 1..T-1; subtracting 1 indexes e (which stores O_vis[1:T]).
            e_open = e[:, r.target_index - 1]                                 # (B, n_chunks, rollout_steps, d_target): live graph into E
            e_hat_open = self.predict_target(r.K_open)                        # (B, n_chunks, rollout_steps, d_target)
            L_roll_obs = self.target_dist(e_hat_open, e_open).mean()
        else:                                                                 # rollout_steps == 0: Stage 2 disabled
            L_roll_obs = r.K_closed.new_zeros((), dtype=torch.float32)

        w = self.cfg.loss
        total_loss = (
            core_loss                 +
            w.l_obs      * L_obs      +
            w.l_roll_obs * L_roll_obs +
            w.l_rdmreg   * L_rdmreg
        )

        components = {
            "L_obs"          : L_obs,
            "L_prop"         : core_parts["L_prop"],
            "L_rdmreg"       : L_rdmreg,
            "L_dyn"          : core_parts["L_dyn"],
            "L_rep"          : core_parts["L_rep"],
            "L_var"          : core_parts["L_var"],
            "L_roll_match"   : core_parts["L_roll_match"],
            "L_roll_obs"     : L_roll_obs,
            "L_roll_prop"    : core_parts["L_roll_prop"],
            # Diagnostics, logged only:
            "L_rdmreg_slice" : L_rdmreg_slice.detach(),                       # random Cramér-Wold sliced 1D W_2^2 part of L_rdmreg
            "L_rdmreg_axis"  : L_rdmreg_axis.detach(),                        # axis-aligned exact-quantile 1D W_2^2 part of L_rdmreg
            "d_dyn"          : core_parts["d_dyn"],
            "d_rep"          : core_parts["d_rep"],
            "delta_K_norm"   : core_parts["delta_K_norm"],
            "e_l0"           : (e.detach() > 0).float().mean(),               # fraction of strictly positive coordinates in E(O_vis)
            "e_hat_l0"       : (e_hat.detach() > 0).float().mean(),           # fraction of strictly positive coordinates in H(K_hat)
        }

        return total_loss, components


def build(cfg: dict) -> KWMLp:
    """``model=kwm_lp`` -> KWMLp: what kwm/registry.py calls for this package (exported in ``__init__.py``)."""
    return KWMLp.from_config(cfg)
