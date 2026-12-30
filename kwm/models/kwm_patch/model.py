"""Patch-decoding K-WM model, K-WM-Patch (see docs/method_overview.md).

``KWMPatch`` inherits the shared predict/correct filter and proprioception
readout D_prop from ``KWMBase`` (``kwm/models/kwm_core/base.py``) and adds the
visual patch decoder head D_vis (``Decoder`` in ``decoder.py``). Every size and
loss weight lives in ``KWMPatchConfig`` (``config.py``).

The training loss
-----------------
``loss(batch)`` delegates the two-stage filter and proprioception pass to
``KWMBase._run_filter_losses`` (which computes ``L_prop``, ``L_dyn``, ``L_rep``,
``L_var``, ``L_roll_match``, and ``L_roll_prop``) and adds the visual patch
decoding terms on top of the returned ``FilterRollout``:

1. ``L_rec_viz``: D_vis decodes a random subset of visual patches from every
   closed-loop state ``K_closed`` (K_0 .. K_{T-1}) against ``O_vis[0:T]``
   (skipped when ``loss.l_rec_viz == 0``).
2. ``L_pred_viz``: optional one-step predictive visual grounding of every
   closed-loop prediction ``K_hat_closed`` (K_hat_1 .. K_hat_{T-1}) against
   ``O_vis[1:T]`` (skipped when ``loss.l_pred_viz == 0``).
3. ``L_init_rec_viz``: optional ``t = 0``-only reconstruction of ``K_0`` against
   ``O_vis[0]`` to anchor ``init_belief`` without adding a posterior shortcut on
   ``t >= 1`` (skipped when ``loss.l_init_rec_viz == 0``).
4. ``L_roll_rec_viz``: D_vis decodes every open-loop imagined state ``K_open``
   against the real future frames (skipped when ``loss.rollout_steps == 0``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from kwm.models.kwm_core import KWMBase, KWMBelief

from .config import KWMPatchConfig
from .decoder import Decoder


@dataclass
class PatchGoal:
    """Encoded planning goal for K-WM-Patch: target visual patches and normalized proprio.

    visual: (b, n_vis, visual_dim) in ``visual_target`` space.
    proprio: (b, proprio_dim) in z-scored model units.
    patch_idx: optional 1D ``(n_vis,)`` shared patch indices when
        ``decoder.n_plan_patches`` subsamples the grid, else ``None`` (all
        ``n_patches``).
    """

    visual: torch.Tensor
    proprio: torch.Tensor
    patch_idx: torch.Tensor | None = None

    def expand_one(self , index: int , n: int) -> "PatchGoal":
        """Take goal ``index`` and repeat it ``n`` times as a zero-copy view (for CEM candidates)."""
        return PatchGoal(
            visual=self.visual[index : index + 1].expand(n , -1 , -1) ,
            proprio=self.proprio[index : index + 1].expand(n , -1) ,
            patch_idx=self.patch_idx ,
        )

    def select(self , indices: torch.Tensor) -> "PatchGoal":
        """Gather goals by 1D integer tensor ``indices`` (for multi-goal CEM batching)."""
        return PatchGoal(
            visual=self.visual[indices] ,
            proprio=self.proprio[indices] ,
            patch_idx=self.patch_idx ,
        )


class KWMPatch(KWMBase):
    """K-WM-Patch: shared K-WM filter + D_prop (``KWMBase``) + visual patch decoder D_vis (``Decoder``).

    Step-by-step interface (the method overview's predict/correct loop):
        init_belief(obs)              K_0 from the first frame: random draws refined by C (inherited)
        predict(belief, action)       P: imagine one model step (frameskip env steps) (inherited)
        correct(belief, obs)          C: correct the prediction with the observation that followed (inherited)
        decode(belief)                D_vis + D_prop: visual tokens and proprio from K
        encode_goal(obs)              map a goal frame into PatchGoal (visual_target + proprio)
        goal_cost(belief, goal, ...)  terminal MSE on D_vis(K) + alpha * D_prop(K)

    Training contract (called by kwm/train.py and kwm/runs.py):
        loss(batch)               core filter + proprio losses + visual patch-decoding losses
        configure_optimizers()    one AdamW over every trainable parameter (inherited)
        train_window()            (window_len, frameskip) for the data windows (inherited)
        trainable_state_dict()    the state dict without the frozen encoder (inherited)

    Args:
        cfg: architecture and loss settings; Push-T defaults in ``KWMPatchConfig``
            if omitted.
        encoder: a ready-made frozen encoder (tests pass a tiny stand-in).
        load_encoder: if False and no encoder is given, build without one.
            The model then accepts cached tokens only, and nothing is downloaded.

    Submodules:
        encoder          frozen DINOv2 ViT-S/14 (or None) (inherited)
        predictor        P (inherited)
        corrector        C, which holds the perception readout R (inherited)
        proprio_readout  shared proprioception readout head D_prop on K (inherited)
        decoder          visual patch decoder head D_vis on K (decoder.py)
    """

    CONFIG_CLS = KWMPatchConfig

    def __init__(self, cfg: KWMPatchConfig | None = None, encoder: nn.Module | None = None,
                 load_encoder: bool | None = None):
        """Build the shared filter + D_prop submodules and visual patch decoder D_vis from ``cfg``."""
        super().__init__(cfg=cfg, encoder=encoder, load_encoder=load_encoder)
        cfg = self.cfg                                                        # resolved KWMPatchConfig
        # Visual patch head D_vis: predicts frozen visual patch tokens from K (proprio lives in shared proprio_readout).
        self.decoder = Decoder(
            d_dec        = cfg.decoder.d_dec ,
            depth        = cfg.decoder.depth ,
            n_heads      = cfg.decoder.n_heads ,
            d_K          = cfg.d_K ,
            n_patches    = cfg.n_patches ,
            d_pos        = cfg.decoder.d_pos ,
            d_viz        = cfg.visual_dim ,
            hidden_ratio = cfg.decoder.hidden_ratio ,
            dropout      = cfg.decoder.dropout ,
            qk_norm      = cfg.qk_norm ,
        )

    def configure_perf(self, perf: Any) -> None:
        """Apply shared perf settings and compile D_vis's transformer when ``perf.compile`` is on."""
        super().configure_perf(perf)
        if perf.compile:
            self.decoder.transformer.compile(mode=perf.compile_mode)

    # ------------------------------------------------------- observation decoding
    def visual_target(self , visual: torch.Tensor) -> torch.Tensor:
        """Frozen encoder tokens (..., visual_dim) -> the space D_vis's visual outputs live in.

        With ``decoder.viz_target_layernorm``, each token is normalized over
        its own features (mean 0, variance 1, no learned scale or shift).
        Everything that compares D_vis's visual output with real tokens (the
        visual patch losses, the planning cost) must pass the real tokens
        through here first.
        """
        if self.cfg.decoder.viz_target_layernorm:
            visual = F.layer_norm(visual , visual.shape[-1:])  # per token, over its visual_dim features
        return visual

    def decode(self , belief: KWMBelief , patch_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """D_vis + shared D_prop: K -> {"visual": (b, n_vis, visual_dim), "proprio": (b, proprio_dim)}.

        ``patch_idx`` selects a 1D ``(M,)`` shared subset or 2D ``(b, M)``
        per-example subset of patches (``None`` decodes all ``n_patches``).
        "visual" is in ``visual_target`` space, so compare it with real tokens
        only after passing them through ``visual_target``.
        """
        return {
            "visual"  : self.decoder(K=belief.K , patch_idx=patch_idx) ,
            "proprio" : self.proprio_readout(K=belief.K) ,
        }

    # ------------------------------------------------------------- planning
    def encode_goal(self , obs: Mapping[str, torch.Tensor] ,
                    generator: torch.Generator | None = None) -> PatchGoal:
        """Goal frame (b, 1, ...) -> ``PatchGoal`` in ``visual_target`` and normalized proprio space.

        When ``decoder.n_plan_patches`` is set, samples one shared 1D subset of
        distinct patches so ``goal_cost`` decodes only those patches across all
        candidates and replans. Otherwise keeps all ``n_patches`` (DINO-WM parity).
        """
        obs_t = self._encode_single_obs(obs)                                          # visual (b, P, D_v), proprio (b, D_p)
        n_plan = self.cfg.decoder.n_plan_patches
        if n_plan is None:                                                            # full grid: DINO-WM parity
            patch_idx = None
            visual = self.visual_target(obs_t["visual"])                              # (b, n_patches, visual_dim)
        else:                                                                         # shared 1D subset of patches
            gen_dev = generator.device if generator is not None else obs_t["visual"].device
            patch_idx = torch.randperm(self.cfg.n_patches , generator=generator , device=gen_dev)[:n_plan]
            patch_idx = patch_idx.to(obs_t["visual"].device)                          # (n_plan,)
            visual = self.visual_target(obs_t["visual"][: , patch_idx])               # (b, n_plan, visual_dim)
        return PatchGoal(visual=visual , proprio=obs_t["proprio"] , patch_idx=patch_idx)

    def goal_cost(self , belief: KWMBelief , goal: PatchGoal , alpha: float = 1.0) -> torch.Tensor:
        """Terminal planning cost per candidate, shape (b,): visual patch MSE + ``alpha`` * proprio MSE.

        Visual predictions come from ``D_vis(K, goal.patch_idx)`` in ``visual_target``
        space; proprio predictions come from shared ``D_prop(K)`` (skipped when
        ``alpha == 0`` for vision-only planning). Computed in float32 so bf16
        autocast never rounds away close elite differences.
        """
        if alpha < 0.0:                                                               # fail loudly on negative proprio weight
            raise ValueError(f"alpha must be >= 0; got {alpha}")
        pred_visual = self.decoder(K=belief.K , patch_idx=goal.patch_idx)             # (b, n_vis, visual_dim)
        loss_visual = ((pred_visual.float() - goal.visual.float()) ** 2).mean(dim=(1 , 2))  # (b,)
        if alpha == 0.0:                                                              # vision-only ablation: skip ProprioReadout
            return loss_visual
        pred_proprio = self.proprio_readout(K=belief.K)                               # (b, proprio_dim)
        loss_proprio = ((pred_proprio.float() - goal.proprio.float()) ** 2).mean(dim=1)  # (b,)
        return loss_visual + alpha * loss_proprio

    def decode_random_patches(self , K: torch.Tensor , visual: torch.Tensor ,
                              generator: torch.Generator | None = None) -> tuple[torch.Tensor , torch.Tensor]:
        """Decode a random subset of visual patches from every state, and gather the matching real tokens.

        K: (..., n_K, d_K), any leading axes, e.g. (B, T) or (B, n_chunks, rollout_steps).
        visual: matching frozen visual patch tokens (..., n_patches, visual_dim)
            with the same leading axes as K.
        generator: optional ``torch.Generator`` for repeatable patch sampling.

        Each state gets its own ``loss.n_rec_patches`` (M) distinct random
        patches. D_vis decodes only those, and its output row m is patch
        ``patch_idx[m]``, so the real tokens are gathered with the same
        indices. D_vis's queries never attend to each other, so decoding a
        subset gives the same values as decoding all patches and picking these
        out.

        Returns:
            pred_visual: (..., M, visual_dim)
            visual_targets: (..., M, visual_dim), the real tokens at the same
                patches, passed through ``visual_target``.
        """
        lead = K.shape[:-2]                                                          # leading axes, e.g. (B, T)
        K_flat = K.flatten(0 , -3)                                                   # (N, n_K, d_K) with N = B * T, one state per row
        n_states = K_flat.shape[0]

        # M distinct random patches per state: sorting random keys gives a random
        # permutation of 0 .. n_patches - 1 per row, and the first M are kept.
        patch_idx = torch.rand(n_states , self.cfg.n_patches , device=K.device ,
                               generator=generator).argsort(dim=1)[: , :self.cfg.loss.n_rec_patches]  # (N, M)

        pred_visual = self.decoder(K=K_flat , patch_idx=patch_idx).unflatten(0 , lead)  # (..., M, visual_dim)

        # gather along the patch axis: visual_targets[n , m] = visual[n , patch_idx[n , m]].
        # The index needs the feature axis too, so it is expanded across visual_dim.
        visual_flat = visual.flatten(0 , len(lead) - 1)                              # (N, n_patches, visual_dim)
        visual_targets = torch.gather(visual_flat , 1 , patch_idx[... , None].expand(-1 , -1 , visual_flat.shape[-1]))  # (N, M, visual_dim)
        visual_targets = self.visual_target(visual_targets).unflatten(0 , lead)      # (..., M, visual_dim)

        return pred_visual , visual_targets

    # ---------------------------------------------------------------- losses
    def loss(self , batch: Mapping[str, Any]) -> tuple[torch.Tensor , dict[str, torch.Tensor]]:
        """The K-WM-Patch training loss on one batch of windows (see the module docstring).

        batch: {"obs": {"visual": (B, T, ...), "proprio": (B, T, proprio_dim)},
                "action": (B, T, model_action_dim)}
        In training, T is ``loss.window_len`` (``train_window()``). The window's last
        action is never used: nothing after the last frame is predicted.

        Returns (total_loss, components). ``total_loss`` is the sum of the
        core filter + proprio losses and the visual patch-decoding losses, each
        times its ``loss.l_<term>`` weight. ``components`` holds every loss term
        plus ``d_dyn``, ``d_rep`` and ``delta_K_norm`` diagnostics.
        """
        core_loss , core_parts , r = self._run_filter_losses(batch)
        w = self.cfg.loss

        # Stage 1 posterior visual reconstruction: D_vis decodes corrected states K_closed (0..T-1)
        # against O_vis[0:T]; setting loss.l_rec_viz to 0 skips this decoder pass.
        if w.l_rec_viz > 0.0:
            rec_viz , rec_tgt_viz = self.decode_random_patches(K=r.K_closed , visual=r.obs["visual"])
            L_rec_viz = F.mse_loss(rec_viz.float() , rec_tgt_viz.float())
        else:                                                        # l_rec_viz == 0: posterior reconstruction disabled
            L_rec_viz = r.K_closed.new_zeros(() , dtype=torch.float32)

        # Optional Stage 1 one-step predictive visual grounding: D_vis decodes K_hat_closed (1..T-1)
        # against O_vis[1:T]; setting loss.l_pred_viz to 0 skips this decoder pass.
        if w.l_pred_viz > 0.0:
            pred_viz , tgt_viz = self.decode_random_patches(K=r.K_hat_closed , visual=r.obs["visual"][: , 1:])
            L_pred_viz = F.mse_loss(pred_viz.float() , tgt_viz.float())
        else:                                                        # l_pred_viz == 0: predictive visual term disabled
            L_pred_viz = r.K_closed.new_zeros(() , dtype=torch.float32)

        # Optional t=0-only visual anchor: D_vis decodes K_0 against O_vis[0] to supervise init_belief
        # without adding a posterior reconstruction shortcut on t >= 1.
        if w.l_init_rec_viz > 0.0:
            init_viz , init_tgt_viz = self.decode_random_patches(K=r.K_closed[: , :1] , visual=r.obs["visual"][: , :1])
            L_init_rec_viz = F.mse_loss(init_viz.float() , init_tgt_viz.float())
        else:                                                        # l_init_rec_viz == 0: t=0 visual anchor disabled
            L_init_rec_viz = r.K_closed.new_zeros(() , dtype=torch.float32)

        # Stage 2 open-loop visual grounding: D_vis decodes imagined states K_open against real future frames.
        if r.K_open is not None:
            pred_roll_viz , tgt_roll_viz = self.decode_random_patches(K=r.K_open , visual=r.obs_open["visual"])
            L_roll_rec_viz = F.mse_loss(pred_roll_viz.float() , tgt_roll_viz.float())
        else:                                                        # rollout_steps == 0: Stage 2 disabled
            L_roll_rec_viz = r.K_closed.new_zeros(() , dtype=torch.float32)

        total_loss = (
            core_loss                         +
            w.l_rec_viz      * L_rec_viz      +
            w.l_pred_viz     * L_pred_viz     +
            w.l_init_rec_viz * L_init_rec_viz +
            w.l_roll_rec_viz * L_roll_rec_viz
        )

        components = {
            "L_rec_viz"      : L_rec_viz ,
            "L_pred_viz"     : L_pred_viz ,
            "L_init_rec_viz" : L_init_rec_viz ,
            "L_prop"         : core_parts["L_prop"] ,
            "L_dyn"          : core_parts["L_dyn"] ,
            "L_rep"          : core_parts["L_rep"] ,
            "L_var"          : core_parts["L_var"] ,
            "L_roll_match"   : core_parts["L_roll_match"] ,
            "L_roll_rec_viz" : L_roll_rec_viz ,
            "L_roll_prop"    : core_parts["L_roll_prop"] ,
            "d_dyn"          : core_parts["d_dyn"] ,
            "d_rep"          : core_parts["d_rep"] ,
            "delta_K_norm"   : core_parts["delta_K_norm"] ,
        }

        return total_loss , components


def build(cfg: dict) -> KWMPatch:
    """``model=kwm_patch`` -> KWMPatch: what kwm/registry.py calls for this package (exported in ``__init__.py``)."""
    return KWMPatch.from_config(cfg)
