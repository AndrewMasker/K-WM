from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from .config import KWMDetConfig
from .encoder import DinoV2Encoder
from .predictor import Predictor
from .corrector import Corrector
from .decoder import Decoder

@dataclass
class KWMDetBelief:
    """K-WM-Det's "Belief": the latest frames of 404-dim patch tokens.

    K: (b, n_tokens, token_dim).

    ``extras`` is unused by DINO-WM; it is a place for a caller to hang extra
    per-belief data without changing the class.
    """

    K: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)

class KWMDet(nn.Module):
    """KWM-Det: frozen DINOv2 + k-state predictor/corrector + perception encoder + observation readout.

    Step-by-step interface (the method overview's predict/correct loop; used by the tests):
        init_belief(obs)          encode the first observation(s)
        predict(belief, action)   imagine one model step (5 env steps)
        correct(belief, obs)      overwrite the prediction with a real observation
        decode(belief)            features of the last frame, for the planning cost
        loss(batch)               teacher-forced latent MSE

    Observations are dicts::

        {"visual": images (b, 3, 224, 224) in [-1, 1]      # see kwm.data.pusht.preprocess_frames
                   or cached tokens (b, t, n_patches, visual_dim),
         "proprio": (b, proprio_dim), normalized}

    Actions are (b, t, frameskip * action_dim), normalized per env step and
    then concatenated.

    Args:
        cfg: architecture settings; DINO-WM's Push-T values if omitted.
        encoder: a ready-made frozen encoder (tests pass a tiny stand-in).
        load_encoder: if False and no encoder is given, build without one.
            The model then accepts cached tokens only, and nothing is downloaded.
        attention: predictor attention backend (``"explicit" | "sdpa" | "flex"``);
            ``kwm/perf.py:apply_perf`` can switch this after construction.

    Submodules (their names match the released checkpoint's keys):
        encoder          frozen DINOv2 (or None)
        action_encoder   10 -> 10 per step
        proprio_encoder  4 -> 10 per step
        predictor        the ViT in predictor.py
    """

    def __init__(self, cfg: KWMDetConfig | None = None, encoder: nn.Module | None = None,
                 load_encoder: bool | None = None, attention: str = "sdpa", kv_cache: bool = True):
        """Build the four submodules from ``cfg`` (see the class docstring for the arguments)."""
        super().__init__()
        # `cfg or KWMDetConfig()`: use the defaults when no config is given. Stored
        # on self so every method can read the sizes.
        self.cfg = cfg = cfg or KWMDetConfig()
        self._fused_optimizer = False                                         # toggled by configure_perf()
        self._kv_cache = kv_cache                                             # prefix KV cache + last-layer trim in rollout()
        # The encoder is optional: with cached tokens it is never needed, and
        # loading it pulls DINOv2 from torch.hub.
        if load_encoder is None:                                              # not given: the config decides
            load_encoder = cfg.load_encoder
        if encoder is None and load_encoder:
            encoder = DinoV2Encoder(name=cfg.encoder, img_size=cfg.img_size)  # downloads DINOv2 on first use
        self.encoder = encoder                                                # may be None: then only cached tokens are accepted
        # Predictor P: rolls K forward one step from a chunked action vector.
        self.predictor = Predictor(
            d_K          = cfg.d_K ,
            n_A          = cfg.predictor.n_A ,
            d_a          = cfg.model_action_dim ,  # action_dim * frameskip: one model-step action chunk
            depth        = cfg.predictor.depth ,
            n_heads      = cfg.predictor.n_heads ,
            norm         = cfg.K_norm ,
            hidden_ratio = cfg.predictor.hidden_ratio ,
            dropout      = cfg.predictor.dropout ,
        )
        # Corrector C: reads the observation and adds a residual correction to P's prediction K_hat.
        self.corrector = Corrector(
            d_obs              = cfg.perception.d_obs ,
            n_glob             = cfg.perception.n_glob ,
            d_K                = cfg.d_K ,
            n_heads_perception = cfg.perception.n_heads ,
            n_patches          = cfg.n_patches ,
            d_pos              = cfg.perception.d_pos ,
            d_viz              = cfg.visual_dim ,
            n_proprio          = cfg.perception.n_proprio ,
            d_proprio          = cfg.proprio_dim ,
            depth              = cfg.corrector.depth ,
            n_heads_corrector  = cfg.corrector.n_heads ,
            norm               = cfg.K_norm ,
            hidden_ratio       = cfg.corrector.hidden_ratio ,
            dropout            = cfg.corrector.dropout ,
        )
        # Decoder D: reconstructs visual patch tokens and agent state from K.
        self.decoder = Decoder(
            d_dec        = cfg.decoder.d_dec ,
            depth        = cfg.decoder.depth ,
            n_heads      = cfg.decoder.n_heads ,
            d_K          = cfg.d_K ,
            n_patches    = cfg.n_patches ,
            d_pos        = cfg.decoder.d_pos ,
            d_viz        = cfg.visual_dim ,
            d_proprio    = cfg.proprio_dim ,
            hidden_ratio = cfg.decoder.hidden_ratio ,
            dropout      = cfg.decoder.dropout ,
        )

    def configure_perf(self, perf: Any) -> None:
        """Apply resolved runtime perf settings (fused AdamW and transformer compile)."""
        self._fused_optimizer = bool(perf.fused_optimizer)
        self._kv_cache = bool(getattr(perf, "kv_cache", True))
        if perf.compile:
            # Compile only the hot transformer stacks in-place so state_dict keys stay clean
            # (and perception_readout stays uncompiled so toggling return_attn avoids recompiles).
            self.predictor.transformer.compile(mode=perf.compile_mode)
            self.corrector.transformer.compile(mode=perf.compile_mode)
            self.decoder.transformer.compile(mode=perf.compile_mode)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **kwargs) -> "KWMDet":
        """Build from the resolved ``model`` config (KWMDetConfig's fields).

        This is what ``build`` (below) calls for the registry. ``cfg`` is a
        plain dict. It is checked against ``KWMDetConfig``, so a key the model
        does not have or a value of the wrong type is an error here, not
        silently ignored. ``kwargs`` go to ``__init__`` (e.g. a ready-made ``encoder``).
        """
        # Merge onto the dataclass schema: unknown keys raise ConfigKeyError, bad types ValidationError.
        config = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(KWMDetConfig), dict(cfg)))
        return cls(config, **kwargs)                     # cls is KWMDet (or a subclass)

    # ------------------------------------------------------------------ slices
    # Index ranges of the three parts of a 404-dim token.
    # Push-T: visual 0:384, proprio 384:394, action 394:404.
    @property
    def _visual(self) -> slice:
        """Feature indices of the DINOv2 part of a token: 0:384."""
        return slice(0, self.cfg.visual_dim)

    @property
    def _proprio(self) -> slice:
        """Feature indices of the proprio embedding: 384:394."""
        return slice(self.cfg.visual_dim, self.cfg.visual_dim + self.cfg.proprio_emb_dim)

    @property
    def _action(self) -> slice:
        """Feature indices of the action embedding: the last 10, 394:404."""
        return slice(self.cfg.token_dim - self.cfg.action_emb_dim, self.cfg.token_dim)

    # --------------------------------------------------------------- encoding
    def encode_obs(self, obs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """obs -> {"visual": (b, t, P, 384), "proprio": (b, t, 10)} (visual_world_model.py:124-138).

        ``obs["visual"]`` may be images (5 dims: b, t, 3, H, W), which go
        through the frozen encoder, or already-encoded tokens (4 dims:
        b, t, P, 384), which are used as they are. Either way the result has
        exactly ``n_patches`` tokens per frame, or this raises.
        """
        visual = obs["visual"]        # images or tokens; the number of dims tells them apart
        if visual.dim() == 5:         # raw images: run the frozen encoder
            if self.encoder is None:  # built with load_encoder=False
                raise ValueError("got images but the model has no encoder (load_encoder=false); "
                                 "pass cached tokens or re-run with model.load_encoder=true")
            b, t = visual.shape[:2]   # batch size and number of frames
            # The encoder takes a flat batch of images: (b, t, 3, H, W) -> (b * t, 3, H, W),
            # returns (b * t, P, 384), and we fold time back out: -> (b, t, P, 384).
            visual = self.encoder(visual.flatten(0, 1)).reshape(b, t, -1, self.cfg.visual_dim)
        # e.g. 256-patch tokens made at 224 px would not fit the positional table
        if visual.shape[2] != self.cfg.n_patches:
            raise ValueError(f"expected {self.cfg.n_patches} patches per frame, got {visual.shape[2]}")
        # Proprio (b, t, 4) -> (b, t, 10). This embedding is *trained*, unlike the visual part.
        return {"visual": visual, "proprio": self.proprio_encoder(obs["proprio"])}

    def encode_act(self, act: torch.Tensor) -> torch.Tensor:
        """Actions (b, t, 10) -> action embeddings (b, t, 10)."""
        return self.action_encoder(act)  # a per-step linear map, see embeddings.py

    def _tile(self, emb: torch.Tensor) -> torch.Tensor:
        """(b, t, e) -> (b, t, P, e): copy a per-frame vector onto every patch."""
        # unsqueeze adds a patch axis of size 1; expand repeats it P times
        # without copying memory (it is a view). torch.cat below makes the copy.
        return emb.unsqueeze(2).expand(-1, -1, self.cfg.n_patches, -1)

    def encode(self, obs: Mapping[str, torch.Tensor], act: torch.Tensor) -> torch.Tensor:
        """obs and actions -> z (b, t, P, 404) (visual_world_model.py:94-115, concat_dim 1).

        Every patch token of frame t becomes ``[visual_t,p | proprio_emb_t | action_emb_t]``.
        """
        z_obs = self.encode_obs(obs)  # {"visual": (b, t, P, 384), "proprio": (b, t, 10)}
        # Concatenate along the feature axis (the last one): 384 + 10 + 10 = 404.
        return torch.cat([z_obs["visual"], self._tile(z_obs["proprio"]), self._tile(self.encode_act(act))], dim=-1)

    def separate_emb(self, z: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """z -> ({"visual": (b, t, P, 384), "proprio": (b, t, 10)}, action emb (b, t, 10)).

        Proprio and action embeddings are read off patch 0; every patch holds
        a copy on the input side. On the *output* side the predictor's copies
        can differ between patches, and DINO-WM still reads patch 0 only
        (visual_world_model.py:174-183), so we do too.
        """
        # z[..., slice] keeps all patches for the visual part;
        # z[:, :, 0, slice] picks patch 0 and so drops the patch axis.
        z_obs = {"visual": z[..., self._visual], "proprio": z[:, :, 0, self._proprio]}
        return z_obs, z[:, :, 0, self._action]

    def replace_actions_from_z(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Write action embeddings into the action slot of every frame of z (out of place).

        z: (b, t, P, 404); act: (b, t, 10). Returns a new tensor; ``z`` is unchanged.
        """
        z = z.clone()  # out of place, so the caller's tensor (and autograd) is untouched
        # Embed (b, t, 10) -> (b, t, 10), copy onto every patch (b, t, P, 10), write into dims 394:404.
        z[..., self._action] = self._tile(self.encode_act(act))
        return z

    # -------------------------------------------------------------- dynamics
    def predict_z(self, z: torch.Tensor) -> torch.Tensor:
        """Run the predictor on (b, t, P, D) frames; output frame i predicts input frame i + 1."""
        b, t, p, d = z.shape  # batch, frames, patches per frame, token width
        # The ViT works on one flat token sequence per batch element:
        # (b, t, P, D) -> (b, t * P, D), frame 0's patches first. Then back.
        return self.predictor(z.reshape(b, t * p, d)).reshape(b, t, p, d)

    def _predict_next(self, z: torch.Tensor) -> torch.Tensor:
        """Predict the single next frame ``(b, 1, P, D)`` from ``z`` ``(b, t, P, D)``, trimming the final layer when enabled."""
        b, t, p, d = z.shape
        if self._kv_cache:
            return self.predictor.forward_last(z.reshape(b, t * p, d)).reshape(b, 1, p, d)
        return self.predict_z(z)[:, -1:]

    def rollout(self, obs_0: Mapping[str, torch.Tensor], act: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Open-loop imagination, exactly as visual_world_model.py:289-314.

        obs_0: n starting frames; act: (b, n + h, A) where the first n actions
        belong to the starting frames. Returns features of n + h + 1 frames
        (the starting ones, then one per remaining action, then one final
        prediction after the last action) and the full z.

        With DINO-WM's planner, n = 1 and h + n = 5, giving 6 frames; the cost
        looks only at the last one, the state after all 5 actions.

        Walk-through for n = 1, 5 actions a0..a4 (planning)::

            z = [f0 + a0]                                  encode the start frame with a0
            t=1: predict from [f0+a0]          -> f1;  z = [f0+a0, f1+a1]   (KV cache: f0)
            t=2: predict from [f0+a0, f1+a1]   -> f2;  z = [..., f2+a2]     (KV cache: f0..f1)
            t=3: predict from last 3 frames    -> f3;  z = [..., f3+a3]     (KV cache: f0..f2, then freed)
            t=4: predict from last 3 frames    -> f4;  z = [..., f4+a4]     (last-layer query trim)
            final: predict from last 3 frames  -> f5;  z = [..., f5]        (last-layer query trim)
            returns features of f0..f5 (6 frames); the planner's cost uses f5

        Returns:
            z_obs: {"visual": (b, n + h + 1, P, 384), "proprio": (b, n + h + 1, 10)}
            z:     (b, n + h + 1, P, 404), the raw tokens including action slots
        """
        n = obs_0["visual"].shape[1]          # how many real frames the rollout starts from (1 when planning)
        z = self.encode(obs_0, act[:, :n])    # (b, n, P, 404): the real frames with their actions
        b, _, p, d = z.shape
        h = self.cfg.history
        total_steps = act.shape[1] - n + 1    # number of next-frame predictions to make
        # Prefix KV caching only pays off when starting below `history` frames (and at least 2 steps run),
        # since earlier frames stay in the exact same pos_embedding slots until the sliding window shifts.
        use_kv = self._kv_cache and n < h and total_steps > 1
        kv_cache = None                       # per-layer (k, v) cache while cur_len <= history
        cached_len = 0                        # how many prefix frames are currently in kv_cache

        for step in range(total_steps):       # step 0..total_steps-2 also attach the next action
            cur_len = z.shape[1]
            if use_kv and cur_len <= h:
                # Feed only the new frame(s) beyond cached_len; drop the cache once cur_len reaches h
                # (the next step slides the window, shifting pos_embedding slots).
                x_new = z[:, cached_len:].reshape(b, (cur_len - cached_len) * p, d)
                keep_kv = cur_len < h and step < total_steps - 1
                out = self.predictor.forward_cached(x_new, frame_offset=cached_len, kv_cache=kv_cache,
                                                    return_kv=keep_kv)
                if keep_kv:
                    out, kv_cache = out
                else:
                    kv_cache = None           # free KV cache VRAM before sliding-window steps
                cached_len = cur_len
                z_new = out.reshape(b, 1, p, d)
            else:
                # Window has reached full history and shifted: predict from the last `history` frames.
                z_new = self._predict_next(z[:, -h:])
            if step < total_steps - 1:        # attach the action that will be taken from this imagined frame
                t = n + step
                z_new = self.replace_actions_from_z(z_new, act[:, t : t + 1])
            z = torch.cat([z, z_new], dim=1)  # grow along time; z keeps every frame, not just 3
        z_obs, _ = self.separate_emb(z)       # drop the action dims, keep visual and proprio
        return z_obs, z

    # ------------------------------------------------- WorldModel interface
    def init_belief(self, obs: Mapping[str, torch.Tensor]) -> KWMDetBelief:
        """Encode 1..history observed frames. Their action slots start at zero.

        obs: {"visual": (b, t, ...), "proprio": (b, t, 4)}; frames beyond the
        last ``history`` are dropped. Returns a belief with z (b, t', P, 404).
        """
        z_obs = self.encode_obs(obs)                                      # {"visual": (b, t, P, 384), "proprio": (b, t, 10)}
        z_obs = {k: v[:, -self.cfg.history :] for k, v in z_obs.items()}  # keep at most 3 frames
        b, t = z_obs["visual"].shape[:2]                                  # t is now between 1 and history
        # No action has been chosen yet, so the action slot is zeros; predict() fills it.
        empty_act = z_obs["visual"].new_zeros(b, t, self.cfg.n_patches, self.cfg.action_emb_dim)
        # Same [visual | proprio | action] layout as encode(), with a blank action slot: (b, t, P, 404).
        z = torch.cat([z_obs["visual"], self._tile(z_obs["proprio"]), empty_act], dim=-1)
        return KWMDetBelief(z=z)

    def predict(self, belief: KWMDetBelief, action: torch.Tensor) -> KWMDetBelief:
        """One imagined step. action: (b, frameskip * action_dim), normalized.

        Writes the action into the last frame's action slot, runs the
        predictor over the last ``history`` frames, appends the predicted
        frame and keeps the last ``history`` frames. Matches one iteration of
        ``rollout``; DINO-WM's predictor is deterministic (dropout is off in
        eval mode), so there is no noise argument.
        """
        z = belief.z.clone()                                        # never modify the caller's belief in place
        # action[:, None]: (b, 10) -> (b, 1, 10), a one-frame sequence for the
        # embedding; _tile -> (b, 1, P, 10); [:, 0] drops the frame axis -> (b, P, 10).
        z[:, -1, :, self._action] = self._tile(self.encode_act(action[:, None]))[:, 0]
        z_next = self.predict_z(z[:, -self.cfg.history :])[:, -1:]  # (b, 1, P, 404)
        # Append and keep a sliding window of the last `history` frames.
        z = torch.cat([z, z_next], dim=1)[:, -self.cfg.history :]
        return KWMDetBelief(z=z)

    def correct(self, belief: KWMDetBelief, obs: Mapping[str, torch.Tensor]) -> KWMDetBelief:
        """Replace the predicted last frame with the encoded real observation.

        obs holds one frame: {"visual": (b, 1, ...), "proprio": (b, 1, proprio_dim)}.
        Earlier frames, and their actions, are kept. DINO-WM itself never
        does this: its MPC restarts from ``init_belief`` on the latest frame
        each replan (see plan_mpc in planning.py). It is here so DINO-WM can
        run in a predict/correct filtering loop, e.g. for rollout diagnostics.
        """
        z_obs = self.encode_obs(obs)     # the one real frame: (b, 1, P, 384) and (b, 1, 10)
        z = belief.z.clone()             # keep the caller's belief unchanged
        # Overwrite the visual and proprio parts of the last frame with the real thing.
        z[:, -1, :, self._visual] = z_obs["visual"][:, -1]
        # proprio emb (b, 1, 10) -> (b, 1, P, 10) -> last frame (b, P, 10)
        z[:, -1, :, self._proprio] = self._tile(z_obs["proprio"])[:, -1]
        z[:, -1, :, self._action] = 0.0  # the next action is not chosen yet
        return KWMDetBelief(z=z)

    def decode(self, belief: KWMDetBelief) -> dict[str, torch.Tensor]:
        """Expected observation features of the last frame: {"visual": (b, P, 384), "proprio": (b, 10)}.

        For DINO-WM the state *is* in feature space, so decoding is just
        reading the right slices.
        """
        # belief.z[:, -1:] keeps a time axis of size 1 so separate_emb works; [:, 0] drops it.
        z_obs, _ = self.separate_emb(belief.z[:, -1:])
        return {k: v[:, 0] for k, v in z_obs.items()}  # {"visual": (b, P, 384), "proprio": (b, 10)}

    def loss(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Teacher-forced latent prediction loss (visual_world_model.py:207-247).

        batch: {"obs": {"visual", "proprio"} with history + 1 frames,
                "action": (b, history + 1, frameskip * action_dim)}.
        Only the first ``history`` actions matter: the last frame is a target
        and its action slot is excluded from the loss.

        Returns (loss, components) with DINO-WM's names: z_loss (the one that
        is optimized, visual + proprio dims), z_visual_loss and z_proprio_loss.

        "Teacher forcing" means the predictor always reads *real* encoded
        frames as input, never its own earlier predictions; all three
        next-frame predictions come out of a single forward pass thanks to
        the frame-causal mask.
        """
        h = self.cfg.history                            # 3
        # Encode all four frames with their actions. With images this runs DINOv2
        # (no gradient); with cached tokens it is just the concatenation.
        z = self.encode(batch["obs"], batch["action"])  # (b, 4, P, 404)
        if z.shape[1] != h + 1:                         # the dataset window must match train_window()
            raise ValueError(f"loss needs history + 1 = {h + 1} frames, got {z.shape[1]}")
        # Inputs: frames 0..2. Targets: frames 1..3, detached so no gradient
        # flows into the target side (the proprio encoder would otherwise be
        # trained to make its own targets easy).
        z_src, z_tgt = z[:, :h], z[:, 1:].detach()
        z_pred = self.predict_z(z_src)                  # (b, 3, P, 404); output i predicts frame i + 1

        # Everything except the action dims: 0:394 on Push-T. The predictor's
        # action outputs have no target (actions are chosen, not predicted).
        no_act = slice(0, self.cfg.token_dim - self.cfg.action_emb_dim)
        z_loss = F.mse_loss(z_pred[..., no_act], z_tgt[..., no_act])  # mean over all elements
        # The same MSE restricted to each part, so the log shows which part is hard to predict.
        components = {
            "z_loss": z_loss,
            # Logged only, not optimized separately:
            "z_visual_loss": F.mse_loss(z_pred[..., self._visual], z_tgt[..., self._visual]),
            "z_proprio_loss": F.mse_loss(z_pred[..., self._proprio], z_tgt[..., self._proprio]),
        }
        return z_loss, components                       # train.py backpropagates z_loss and logs every entry of components

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        """DINO-WM's two AdamW optimizers (train.py:308-332); the encoder is frozen.

        kwm/train.py steps every optimizer in this list after each backward
        pass, so a model can use one optimizer or several.
        """
        return [
            # Optimizer 1: the ViT (about 19.9M parameters).
            torch.optim.AdamW(self.predictor.parameters(), lr=self.cfg.predictor_lr, fused=self._fused_optimizer),
            # Optimizer 2: both small embeddings together (110 + 50 = 160 parameters on Push-T).
            torch.optim.AdamW(
                list(self.action_encoder.parameters()) + list(self.proprio_encoder.parameters()),
                lr=self.cfg.action_encoder_lr,
                fused=self._fused_optimizer,
            ),
        ]

    def train_window(self) -> tuple[int, int]:
        """(frames per training window, env steps between frames): (history + 1, frameskip) = (4, 5).

        kwm/train.py passes these to kwm/data/datasets.py to cut the
        trajectories into windows.
        """
        return self.cfg.history + 1, self.cfg.frameskip  # 3 input frames + 1 target frame, 5 env steps apart

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict without the frozen encoder, which is reloaded from torch.hub.

        kwm/runs.py saves this instead of the full state dict, so run
        checkpoints do not carry a copy of DINOv2's roughly 21M frozen parameters.
        """
        # state_dict() keys look like "predictor.transformer.blocks.0.attention.to_q.weight";
        # everything under "encoder." is DINOv2.
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}


def build(cfg: dict) -> "KWMDet":
    """``model=kwm_det`` -> KWMDet: what kwm/registry.py calls for this package (exported in ``__init__.py``)."""
    return KWMDet.from_config(cfg)
