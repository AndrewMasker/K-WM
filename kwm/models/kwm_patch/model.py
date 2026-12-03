"""Patch-decoding K-WM model, K-WM-Patch (see docs/method_overview.md).

``KWMPatch`` inherits the shared predict/correct filter and standalone proprio
readout from ``KWMBase`` (``kwm/models/kwm_core/base.py``) and adds the
vision-only patch decoder D (``decoder.py``). Every size and loss weight lives
in ``KWMPatchConfig`` (``config.py``).

The training loss
-----------------
``loss(batch)`` delegates the two-stage filter pass to
``KWMBase._run_filter_losses`` (which computes ``L_prop``, ``L_dyn``, ``L_rep``,
``L_var``, ``L_roll_match``, and ``L_roll_prop``) and adds the two visual
patch-decoding terms on top of the returned ``FilterRollout``:

1. ``L_rec_viz``: D decodes a random subset of visual patches from every
   closed-loop state ``K_closed`` (K_0 .. K_{T-1}) against the normalized
   frozen encoder tokens. This fixed target is the main guard against collapse.
2. ``L_roll_rec_viz``: D decodes a random subset of visual patches from every
   open-loop imagined state ``K_open`` against the real future observations
   (skipped when ``loss.rollout_steps == 0``).
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from kwm.models.kwm_core import KWMBase, KWMBelief

from .config import KWMPatchConfig
from .decoder import Decoder


class KWMPatch(KWMBase):
    """K-WM-Patch: shared K-WM filter (``KWMBase``) + vision-only patch decoder D.

    Step-by-step interface (the method overview's predict/correct loop):
        init_belief(obs)          K_0 from the first frame: random draws refined by C (inherited)
        predict(belief, action)   P: imagine one model step (frameskip env steps) (inherited)
        correct(belief, obs)      C: correct the prediction with the observation that followed (inherited)
        decode(belief)            D + proprio_readout: visual tokens and proprio from K

    Training contract (called by kwm/train.py and kwm/runs.py):
        loss(batch)               core filter losses + visual patch-decoding losses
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
        proprio_readout  standalone agent-state readout on K (inherited)
        decoder          vision-only D (decoder.py)
    """

    CONFIG_CLS = KWMPatchConfig

    def __init__(self, cfg: KWMPatchConfig | None = None, encoder: nn.Module | None = None,
                 load_encoder: bool | None = None):
        """Build the shared filter submodules and the vision-only decoder D from ``cfg``."""
        super().__init__(cfg=cfg, encoder=encoder, load_encoder=load_encoder)
        cfg = self.cfg                                                        # resolved KWMPatchConfig
        # Decoder D: predicts frozen visual patch tokens from K (proprio lives in shared proprio_readout).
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
        )

    def configure_perf(self, perf: Any) -> None:
        """Apply shared perf settings and compile D's cross-attention transformer when ``perf.compile`` is on."""
        super().configure_perf(perf)
        if perf.compile:
            self.decoder.transformer.compile(mode=perf.compile_mode)

    # ------------------------------------------------------- visual targets
    def visual_target(self , visual: torch.Tensor) -> torch.Tensor:
        """Frozen encoder tokens (..., visual_dim) -> the space D's visual outputs live in.

        With ``decoder.viz_target_layernorm``, each token is normalized over
        its own features (mean 0, variance 1, no learned scale or shift).
        Everything that compares D's visual output with real tokens (the
        visual patch losses, the planning cost) must pass the real tokens
        through here first.
        """
        if self.cfg.decoder.viz_target_layernorm:
            visual = F.layer_norm(visual , visual.shape[-1:])  # per token, over its visual_dim features
        return visual

    def decode(self , belief: KWMBelief , patch_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """D + proprio_readout: K -> {"visual": (b, n_vis, visual_dim), "proprio": (b, proprio_dim)}.

        ``patch_idx`` selects a 1D ``(M,)`` shared subset or 2D ``(b, M)``
        per-example subset of patches (``None`` decodes all ``n_patches``).
        "visual" is in ``visual_target`` space, so compare it with real tokens
        only after passing them through ``visual_target``.
        """
        return {
            "visual"  : self.decoder(K=belief.K , patch_idx=patch_idx) ,
            "proprio" : self.proprio_readout(K=belief.K) ,
        }

    def decode_random_patches(self , K: torch.Tensor , visual: torch.Tensor) -> tuple[torch.Tensor , torch.Tensor]:
        """Decode a random subset of visual patches from every state, and gather the matching real tokens.

        K: (..., n_K, d_K), any leading axes, e.g. (B, T) or (B, n_chunks, rollout_steps).
        visual: matching frozen visual patch tokens (..., n_patches, visual_dim)
            with the same leading axes as K.

        Each state gets its own ``loss.n_rec_patches`` (M) distinct random
        patches. D decodes only those, and its output row m is patch
        ``patch_idx[m]``, so the real tokens are gathered with the same
        indices. D's queries never attend to each other, so decoding a subset
        gives the same values as decoding all patches and picking these out.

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
        patch_idx = torch.rand(n_states , self.cfg.n_patches , device=K.device).argsort(dim=1)[: , :self.cfg.loss.n_rec_patches]  # (N, M)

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
        core filter losses and the visual patch-decoding losses, each times its
        ``loss.l_<term>`` weight. ``components`` holds every loss term plus
        ``d_dyn``, ``d_rep`` and ``delta_K_norm`` diagnostics.
        """
        core_loss , core_parts , r = self._run_filter_losses(batch)

        # Stage 1 visual grounding: D decodes every corrected state, K_0 included.
        pred_viz , tgt_viz = self.decode_random_patches(K=r.K_closed , visual=r.obs["visual"])
        L_rec_viz = F.mse_loss(pred_viz , tgt_viz)

        # Stage 2 visual grounding: D decodes open-loop imagined states against real frames.
        if r.K_open is not None:
            pred_roll_viz , tgt_roll_viz = self.decode_random_patches(K=r.K_open , visual=r.obs_open["visual"])
            L_roll_rec_viz = F.mse_loss(pred_roll_viz , tgt_roll_viz)
        else:                                                        # rollout_steps == 0: Stage 2 disabled
            L_roll_rec_viz = r.K_closed.new_zeros(())

        w = self.cfg.loss
        total_loss = (
            core_loss                 +
            w.l_rec_viz      * L_rec_viz      +
            w.l_roll_rec_viz * L_roll_rec_viz
        )

        components = {
            "L_rec_viz"      : L_rec_viz ,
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
