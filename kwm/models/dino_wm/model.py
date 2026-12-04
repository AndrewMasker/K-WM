"""The DINO-WM baseline model (see docs/subsystems/dino_wm_baseline.md and docs/experiments/dino_wm_comparison.md).

A PyTorch port of gaoyuezhou/dino_wm@0a9492f, models/visual_world_model.py
(MIT licence, see LICENSE_DINO_WM), checked line by line against that file and
conf/train.yaml. Paper: Zhou et al., arXiv:2411.04983 v2.

How DINO-WM works
=================
State. DINO-WM has no learned belief. Its state is the last ``history = 3``
frames, each frame being 196 frozen DINOv2 patch tokens. Onto every patch
token it concatenates a 10-dim proprio embedding and a 10-dim action
embedding (``concat_dim: 1`` in conf/train.yaml), giving tokens of width
384 + 10 + 10 = 404. One frame is therefore a (196, 404) tensor laid out as::

    [ visual (384) | proprio emb (10) | action emb (10) ]

The action slot of frame t holds a_t, the action taken *after* seeing frame t.

Predict. The ViT predictor reads frames t-2..t and outputs three frames; the
output in position t is the prediction of frame t + 1 (visual and proprio
dims). The action dims of that output are meaningless and get overwritten by
the next action before the next step.

Correct. There is no correction model. When a real observation arrives it is
simply encoded and replaces the prediction. In DINO-WM's own MPC loop
(planning/mpc.py:120-124) every replan restarts from the single latest
observation, so the history is only one frame long at plan time even though
training used three.

Decode. Planning compares features, not pixels: the "decoded" observation is
the predicted visual tokens and proprio embedding of the last frame. DINO-WM
also trains a VQ-VAE pixel decoder, but only on detached features and only
for visualization, so it does not affect the predictor or planning and is
left out here.

Training loss. Teacher forcing over a window of ``history + 1 = 4`` frames
spaced ``frameskip = 5`` env steps apart: encode all four, feed frames 0..2,
and regress the outputs onto frames 1..3 with MSE over the visual and proprio
dims (``z_loss``, visual_world_model.py:236-247). Targets are detached. The
visual part of the target is frozen DINOv2 features, but the proprio part is
the output of the *trained* proprio encoder, so 10 of the 394 target dims are
a learned (if detached) quantity.

Frameskip. One model step covers 5 env steps. The 5 two-dim actions of a step
are concatenated into one 10-dim action (datasets/traj_dset.py:107), and
proprio/visual are taken only at every 5th frame.

Normalization. Actions and proprio are z-scored with fixed Push-T statistics
(datasets/pusht_dset.py:13-18, copied into PUSHT_STATS in kwm/data/pusht.py).
Actions are also divided by 100 *before* that (``action_scale``), so in env
units an action is 100x the stored value.

How the code in this file is split
==================================
Everything below falls into one of three roles:

1. **DINO-WM paper & checkpoint parity** (ported from ``visual_world_model.py``,
   specific to DINO-WM): submodule attribute names (``encoder``,
   ``action_encoder``, ``proprio_encoder``, ``predictor``), token-slice
   properties (``_visual``, ``_proprio``, ``_action``), encoding/slicing
   helpers (``encode_obs``, ``encode_act``, ``_tile``, ``encode``,
   ``separate_emb``, ``replace_actions_from_z``), dynamics/imagination wrappers
   (``predict_z``, ``_predict_next``, ``rollout``), the teacher-forced MSE
   inside ``loss``, and the upstream pickled-module loader
   (``load_released_checkpoint`` + ``_StandIn`` / ``_RemapUnpickler``).
   ``planning.py`` (``planner=dino_wm_cem``) calls ``encode_obs`` and
   ``rollout`` directly to reproduce paper numbers.
2. **Framework contract** (what ``kwm/registry.py``, ``kwm/train.py``,
   ``kwm/runs.py`` and ``kwm/perf.py`` call on any model): ``build``,
   ``from_config``, ``loss``, ``configure_optimizers``, ``train_window``, and
   the optional hooks ``trainable_state_dict`` and ``configure_perf``.
3. **Belief-planning adapter** (invented for K-WM, *not* in upstream DINO-WM):
   ``DinoWMBelief``, ``init_belief``, ``predict``, ``correct`` and ``decode``.
   Upstream DINO-WM has no latent belief or correction step; these methods wrap
   DINO-WM's sliding frame window as a predict/correct filter (``correct``
   overwrites the last frame; ``decode`` slices off the last frame) so DINO-WM
   can plug into K-WM's step-by-step belief-planning and rollout-diagnostic
   interface. Currently only the tests call them.
"""

from __future__ import annotations

import pickle
import types as _pytypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from .config import DinoWMConfig
from .embeddings import ProprioceptiveEmbedding
from .encoder import DinoV2Encoder
from .predictor import ViTPredictor

@dataclass
class DinoWMBelief:
    """Belief-planning adapter (not in upstream DINO-WM): latest frames of 404-dim patch tokens.

    Wraps DINO-WM's sliding history window so it can pass through K-WM's
    step-by-step ``init_belief`` / ``predict`` / ``correct`` / ``decode``
    interface. ``z`` has shape (b, t, n_patches, token_dim) with
    1 <= t <= history. The action slot of the last frame is filled in by
    ``predict`` once an action is chosen.

    ``extras`` is unused by DINO-WM; it is a place for a caller to hang extra
    per-belief data without changing the class.
    """

    z: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        """How many frames of history the belief holds (1 to ``history``)."""
        return self.z.shape[1]

    def __len__(self) -> int:
        """Batch size B of this belief."""
        return self.z.shape[0]

    def expand_one(self, index: int, n: int) -> "DinoWMBelief":
        """Take batch element ``index`` and repeat it ``n`` times as a zero-copy view (for CEM candidates)."""
        return DinoWMBelief(z=self.z[index : index + 1].expand(n, -1, -1, -1))

    def select(self, indices: torch.Tensor) -> "DinoWMBelief":
        """Gather batch elements by 1D integer tensor ``indices`` (for multi-goal CEM batching)."""
        return DinoWMBelief(z=self.z[indices])


@dataclass
class DinoWMGoal:
    """Belief-planning adapter: encoded goal frame for ``planner=belief_cem``.

    visual: (b, n_patches, visual_dim) frozen visual tokens of the goal frame.
    proprio: (b, proprio_emb_dim) learned proprio embedding of the goal frame.
    """

    visual: torch.Tensor
    proprio: torch.Tensor

    def expand_one(self, index: int, n: int) -> "DinoWMGoal":
        """Take goal ``index`` and repeat it ``n`` times as a zero-copy view (for CEM candidates)."""
        return DinoWMGoal(
            visual=self.visual[index : index + 1].expand(n, -1, -1),
            proprio=self.proprio[index : index + 1].expand(n, -1),
        )

    def select(self, indices: torch.Tensor) -> "DinoWMGoal":
        """Gather goals by 1D integer tensor ``indices`` (for multi-goal CEM batching)."""
        return DinoWMGoal(visual=self.visual[indices], proprio=self.proprio[indices])


class DinoWM(nn.Module):
    """DINO-WM: frozen DINOv2 + action/proprio embeddings + frame-causal ViT predictor.

    Framework contract (called by kwm/registry.py, kwm/train.py, kwm/runs.py, kwm/perf.py)::
        from_config(cfg)          validate cfg against DinoWMConfig and build
        loss(batch)               teacher-forced latent MSE (DINO-WM's z_loss)
        configure_optimizers()    two AdamW optimizers (DINO-WM's setup)
        train_window()            (history + 1, frameskip) = (4, 5)
        trainable_state_dict()    optional: drops frozen encoder.* weights
        configure_perf(perf)      optional: attention backend, fused AdamW, KV cache, compile

    Belief-planning adapter (for K-WM's predict/correct loop; not in upstream DINO-WM)::
        init_belief(obs)              encode the first observation(s) into a DinoWMBelief
        predict(belief, action)       imagine one model step (5 env steps)
        rollout_belief(belief, acts)  optional KV-cached multi-step rollout for belief_cem
        correct(belief, obs)          overwrite the last frame with a real observation
        decode(belief)                slice off the last frame's features for a planning cost
        encode_goal(obs)              encode a goal frame into a DinoWMGoal
        goal_cost(belief, goal, ...)  terminal MSE on visual tokens + alpha * proprio embedding

    DINO-WM parity & ``dino_wm_cem`` planning (ported from visual_world_model.py)::
        encode_obs, encode_act, encode, separate_emb, replace_actions_from_z,
        predict_z, rollout

    Observations are dicts::

        {"visual": images (b, t, 3, 224, 224) in [-1, 1]      # see kwm.data.pusht.preprocess_frames
                   or cached tokens (b, t, n_patches, visual_dim),
         "proprio": (b, t, proprio_dim), normalized}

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

    def __init__(self, cfg: DinoWMConfig | None = None, encoder: nn.Module | None = None,
                 load_encoder: bool | None = None, attention: str = "sdpa", kv_cache: bool = True):
        """Build the four submodules from ``cfg`` (see the class docstring for the arguments)."""
        super().__init__()
        # `cfg or DinoWMConfig()`: use the defaults when no config is given. Stored
        # on self so every method can read the sizes.
        self.cfg = cfg = cfg or DinoWMConfig()
        self._fused_optimizer = False                                    # toggled by configure_perf()
        self._kv_cache = kv_cache                                        # prefix KV cache + last-layer trim in rollout()
        # The encoder is optional: with cached tokens it is never needed, and
        # loading it pulls DINOv2 from torch.hub.
        if load_encoder is None:                                         # not given: the config decides
            load_encoder = cfg.load_encoder
        if encoder is None and load_encoder:
            encoder = DinoV2Encoder(cfg.encoder, img_size=cfg.img_size)  # downloads DINOv2 on first use
        self.encoder = encoder                                           # may be None: then only cached tokens are accepted
        # Action chunk (5 env actions x 2 = 10 numbers) -> 10-dim embedding.
        self.action_encoder = ProprioceptiveEmbedding(cfg.model_action_dim, cfg.action_emb_dim)
        # Proprio (agent x, y, vx, vy) -> 10-dim embedding.
        self.proprio_encoder = ProprioceptiveEmbedding(cfg.proprio_dim, cfg.proprio_emb_dim)
        # The ViT reads up to `history` frames of `n_patches` tokens, each `token_dim` wide.
        self.predictor = ViTPredictor(
            num_patches=cfg.n_patches,
            num_frames=cfg.history,
            dim=cfg.token_dim,
            depth=cfg.depth,
            heads=cfg.heads,
            mlp_dim=cfg.mlp_dim,
            dim_head=cfg.dim_head,
            dropout=cfg.dropout,
            emb_dropout=cfg.emb_dropout,
            attention=attention,
        )

    def configure_perf(self, perf: Any) -> None:
        """Apply resolved runtime perf settings (attention backend, fused AdamW, KV cache, predictor compile)."""
        self.predictor.set_attention(perf.attention)
        self._fused_optimizer = bool(perf.fused_optimizer)
        self._kv_cache = bool(getattr(perf, "kv_cache", True))
        if perf.compile:
            # Compile only the hot transformer stack in-place (leaves state_dict keys clean and
            # avoids compiling the frozen DINOv2 encoder or rollout's Python loop).
            self.predictor.compile_transformer(mode=perf.compile_mode)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **kwargs) -> "DinoWM":
        """Build from the resolved ``model`` config (DinoWMConfig's fields) and load ``checkpoint`` if set.

        This is what ``build`` (below) calls for the registry. ``cfg`` is a
        plain dict. It is checked against ``DinoWMConfig``, so a key the model
        does not have or a value of the wrong type is an error here, not
        silently ignored. ``kwargs`` go to ``__init__`` (e.g. a ready-made ``encoder``).
        """
        # Merge onto the dataclass schema: unknown keys raise ConfigKeyError, bad types ValidationError.
        config = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DinoWMConfig), dict(cfg)))
        model = cls(config, **kwargs)                    # cls is DinoWM (or a subclass)
        if config.checkpoint:                            # None or "" mean random weights
            load_released_checkpoint(model, config.checkpoint)  # overwrite the random weights with DINO-WM's
        return model

    # ------------------------------------------- DINO-WM parity: token slices
    # Index ranges of the three parts of DINO-WM's 404-dim concatenated token.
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

    # ----------------------------------------------- DINO-WM parity: encoding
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

    # ----------------------------------------------- DINO-WM parity: dynamics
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

    def _rollout_z(self, z: torch.Tensor, next_actions: torch.Tensor) -> torch.Tensor:
        """Roll encoded frames ``z`` (b, n, P, D) forward ``next_actions.shape[1] + 1`` steps with optional KV cache.

        ``z[:, -1]`` must already hold the action for step 0; ``next_actions``
        has shape ``(b, total_steps - 1, A)`` and supplies the actions attached
        to each newly predicted frame. Returns ``(b, n + total_steps, P, D)``.
        """
        b, n, p, d = z.shape
        h = self.cfg.history
        total_steps = next_actions.shape[1] + 1  # step 0 uses z[:, -1]'s action; remaining steps attach next_actions
        # Prefix KV caching only pays off when starting below `history` frames (and at least 2 steps run),
        # since earlier frames stay in the exact same pos_embedding slots until the sliding window shifts.
        use_kv = self._kv_cache and n < h and total_steps > 1
        kv_cache = None                          # per-layer (k, v) cache while cur_len <= history
        cached_len = 0                           # how many prefix frames are currently in kv_cache

        for step in range(total_steps):          # step 0..total_steps-2 also attach the next action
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
                    kv_cache = None              # free KV cache VRAM before sliding-window steps
                cached_len = cur_len
                z_new = out.reshape(b, 1, p, d)
            else:
                # Window has reached full history and shifted: predict from the last `history` frames.
                z_new = self._predict_next(z[:, -h:])
            if step < total_steps - 1:           # attach the action that will be taken from this imagined frame
                z_new = self.replace_actions_from_z(z_new, next_actions[:, step : step + 1])
            z = torch.cat([z, z_new], dim=1)     # grow along time; z keeps every frame, not just 3
        return z

    def rollout(self, obs_0: Mapping[str, torch.Tensor], act: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Open-loop imagination, exactly as visual_world_model.py:289-314 (used by ``planning.py``).

        DINO-WM paper parity: called by ``planner=dino_wm_cem`` (not by
        kwm/train.py or K-WM's belief-planning interface). Prefix KV caching
        and final-layer query trimming accelerate this loop without changing
        its outputs.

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
        z = self._rollout_z(z, act[:, n:])    # (b, n + h + 1, P, 404)
        z_obs, _ = self.separate_emb(z)       # drop the action dims, keep visual and proprio
        return z_obs, z

    # ---------------------------------------------- belief-planning adapter
    # Invented for K-WM, not in upstream DINO-WM and not called by planning.py.
    # These methods adapt DINO-WM's sliding frame window into a step-by-step
    # predict/correct filter so DINO-WM can run inside K-WM's belief planner and
    # rollout diagnostics.
    def init_belief(self, obs: Mapping[str, torch.Tensor],
                    generator: torch.Generator | Any | None = None) -> DinoWMBelief:
        """Belief-planning adapter: encode 1..history observed frames; action slots start at zero.

        obs: {"visual": (b, t, ...), "proprio": (b, t, 4)}; frames beyond the
        last ``history`` are dropped. ``generator`` is accepted for interface
        parity with ``KWMBase.init_belief`` and ignored (DINO-WM is deterministic).
        Returns a belief with z (b, t', P, 404).
        """
        _ = generator                                                     # deterministic encoder: no random draw
        z_obs = self.encode_obs(obs)                                      # {"visual": (b, t, P, 384), "proprio": (b, t, 10)}
        z_obs = {k: v[:, -self.cfg.history :] for k, v in z_obs.items()}  # keep at most 3 frames
        b, t = z_obs["visual"].shape[:2]                                  # t is now between 1 and history
        # No action has been chosen yet, so the action slot is zeros; predict() fills it.
        empty_act = z_obs["visual"].new_zeros(b, t, self.cfg.n_patches, self.cfg.action_emb_dim)
        # Same [visual | proprio | action] layout as encode(), with a blank action slot: (b, t, P, 404).
        z = torch.cat([z_obs["visual"], self._tile(z_obs["proprio"]), empty_act], dim=-1)
        return DinoWMBelief(z=z)

    def predict(self, belief: DinoWMBelief, action: torch.Tensor) -> DinoWMBelief:
        """Belief-planning adapter: one imagined step. action: (b, frameskip * action_dim), normalized.

        Writes the action into the last frame's action slot, runs the
        predictor over the last ``history`` frames, appends the predicted
        frame and keeps the last ``history`` frames. Matches one iteration of
        ``rollout`` mathematically (without ``rollout``'s KV cache); DINO-WM's
        predictor is deterministic (dropout is off in eval mode), so there is
        no noise argument.
        """
        z = belief.z.clone()                                        # never modify the caller's belief in place
        # action[:, None]: (b, 10) -> (b, 1, 10), a one-frame sequence for the
        # embedding; _tile -> (b, 1, P, 10); [:, 0] drops the frame axis -> (b, P, 10).
        z[:, -1, :, self._action] = self._tile(self.encode_act(action[:, None]))[:, 0]
        z_next = self.predict_z(z[:, -self.cfg.history :])[:, -1:]  # (b, 1, P, 404)
        # Append and keep a sliding window of the last `history` frames.
        z = torch.cat([z, z_next], dim=1)[:, -self.cfg.history :]
        return DinoWMBelief(z=z)

    def rollout_belief(self, belief: DinoWMBelief, actions: torch.Tensor) -> DinoWMBelief:
        """Fast multi-step open-loop rollout for ``planner=belief_cem``, sharing ``rollout``'s KV-cache path.

        actions: (b, horizon, frameskip * action_dim), normalized. Runs the exact
        same prefix KV cache (``forward_cached``) and final-layer query trim
        (``forward_last``) as ``rollout``, giving ``planner=belief_cem`` full
        speed and kernel parity with ``planner=dino_wm_cem``.
        """
        if actions.shape[1] == 0:                                   # zero-step rollout returns a copy of belief
            return DinoWMBelief(z=belief.z.clone())
        z = belief.z[:, -self.cfg.history :].clone()                # never mutate caller's belief in place
        z[:, -1, :, self._action] = self._tile(self.encode_act(actions[:, :1]))[:, 0]
        z = self._rollout_z(z, actions[:, 1:])                      # exact same KV-cached loop as rollout()
        return DinoWMBelief(z=z[:, -self.cfg.history :])            # keep sliding window of the last `history` frames

    def correct(self, belief: DinoWMBelief, obs: Mapping[str, torch.Tensor]) -> DinoWMBelief:
        """Belief-planning adapter: overwrite the predicted last frame with the real observation.

        obs holds one frame: {"visual": (b, 1, ...), "proprio": (b, 1, proprio_dim)}.
        Earlier frames, and their actions, are kept. DINO-WM has no learned
        correction model and never does this in its own MPC, which restarts
        from the single latest frame each replan (see plan_mpc in planning.py).
        It is here so DINO-WM can run in K-WM's predict/correct filtering loop
        (carrying up to ``history`` real frames across steps).
        """
        z_obs = self.encode_obs(obs)     # the one real frame: (b, 1, P, 384) and (b, 1, 10)
        z = belief.z.clone()             # keep the caller's belief unchanged
        # Overwrite the visual and proprio parts of the last frame with the real thing.
        z[:, -1, :, self._visual] = z_obs["visual"][:, -1]
        # proprio emb (b, 1, 10) -> (b, 1, P, 10) -> last frame (b, P, 10)
        z[:, -1, :, self._proprio] = self._tile(z_obs["proprio"])[:, -1]
        z[:, -1, :, self._action] = 0.0  # the next action is not chosen yet
        return DinoWMBelief(z=z)

    def decode(self, belief: DinoWMBelief, patch_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Belief-planning adapter: features of the last frame {"visual": (b, n_vis, 384), "proprio": (b, 10)}.

        For DINO-WM the state *is* already in feature space, so decoding is
        just reading the right slices (not upstream DINO-WM's pixel VQ-VAE).
        ``patch_idx`` optionally selects a 1D ``(M,)`` shared subset or 2D
        ``(b, M)`` per-example subset of patches, matching ``KWMPatch.decode``.
        """
        # belief.z[:, -1:] keeps a time axis of size 1 so separate_emb works; [:, 0] drops it.
        z_obs, _ = self.separate_emb(belief.z[:, -1:])
        visual = z_obs["visual"][:, 0]                  # (b, P, 384)
        proprio = z_obs["proprio"][:, 0]                # (b, 10)
        if patch_idx is not None:                       # subsample patches to match KWMPatch.decode(..., patch_idx=...)
            if patch_idx.ndim == 1:                     # shared subset (M,) across the batch
                visual = visual[:, patch_idx]           # (b, M, 384)
            elif patch_idx.ndim == 2:                   # per-example subset (b, M)
                if patch_idx.shape[0] != visual.shape[0]:
                    raise ValueError(f"expected patch_idx batch size {visual.shape[0]}, got {patch_idx.shape[0]}")
                visual = torch.gather(visual, 1, patch_idx[..., None].expand(-1, -1, visual.shape[-1]))
            else:
                raise ValueError(f"expected 1D (M,) or 2D (B, M) patch_idx, got shape {tuple(patch_idx.shape)}")
        return {"visual": visual, "proprio": proprio}

    def encode_goal(self, obs: Mapping[str, torch.Tensor],
                    generator: torch.Generator | None = None) -> DinoWMGoal:
        """Belief-planning adapter: one goal frame (b, 1, ...) -> ``DinoWMGoal`` (visual tokens + proprio emb)."""
        _ = generator                                   # deterministic encoder: no random draw
        if obs["visual"].shape[1] != 1 or obs["proprio"].shape[1] != 1:
            raise ValueError(f"expected one goal frame with a time axis of length 1; got visual "
                             f"{tuple(obs['visual'].shape)} and proprio {tuple(obs['proprio'].shape)}")
        z_obs = self.encode_obs(obs)                    # {"visual": (b, 1, P, 384), "proprio": (b, 1, 10)}
        return DinoWMGoal(visual=z_obs["visual"][:, 0], proprio=z_obs["proprio"][:, 0])

    def goal_cost(self, belief: DinoWMBelief, goal: DinoWMGoal, alpha: float = 1.0) -> torch.Tensor:
        """Belief-planning adapter: terminal cost per candidate, shape (b,), matching ``objective_last``."""
        pred = self.decode(belief)                      # {"visual": (b, P, 384), "proprio": (b, 10)}
        loss_visual = ((pred["visual"].float() - goal.visual.float()) ** 2).mean(dim=(1, 2))  # (b,)
        if alpha == 0.0:                                # vision-only ablation
            return loss_visual
        loss_proprio = ((pred["proprio"].float() - goal.proprio.float()) ** 2).mean(dim=1)    # (b,)
        return loss_visual + alpha * loss_proprio

    # ---------------------------------------------------- framework contract
    # Duck-typed training and checkpointing hooks called by kwm/train.py and
    # kwm/runs.py (alongside from_config, configure_perf, and module-level build).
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
        # state_dict() keys look like "predictor.transformer.layers.0.0.to_qkv.weight";
        # everything under "encoder." is DINOv2.
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}


def build(cfg: dict) -> "DinoWM":
    """``model=dino_wm`` -> DinoWM: what kwm/registry.py calls for this package (exported in ``__init__.py``)."""
    # cfg is checked against DinoWMConfig inside from_config. With cached
    # tokens set model.load_encoder=false and DINOv2 is never downloaded.
    return DinoWM.from_config(cfg)


# ---------------------------------------------------------------------------
# Loading DINO-WM's released checkpoint (DINO-WM parity only)
# ---------------------------------------------------------------------------
# Everything below exists solely to load upstream DINO-WM's OSF checkpoint;
# models trained by kwm/train.py save and load plain state dicts via kwm/runs.py.
# The released checkpoints (checkpoints/outputs/pusht/checkpoints/model_latest.pth
# on OSF, https://osf.io/bmw48) are not state dicts. train.py:176-188 saves
# whole pickled modules: {"epoch", "predictor", "decoder", "action_encoder",
# "proprio_encoder", and optimizers}, whose classes live in DINO-WM's own
# `models.*` package. Unpickling them normally would need that repo on the
# path. Instead we unpickle every class we cannot or should not import as a
# bare nn.Module stand-in, which still holds the original parameters, then
# copy its state dict into our modules. Our modules use the same parameter
# names, so strict loading checks the architecture matches exactly.
#
# A short primer on why this works. A pickle file is a little program. For
# each object it says "find class <module>.<name>" (pickle.Unpickler.find_class),
# "make an instance of it" and "set its state" (__setstate__, usually a dict
# that becomes the instance's __dict__). An nn.Module's __dict__ holds
# ``_parameters``, ``_buffers`` and ``_modules``, which is everything
# ``state_dict()`` needs. So if find_class hands back *any* nn.Module subclass,
# the loaded object still has the right tensors under the right names, and
# its state_dict() matches the original's. That is all the stand-ins do.
#
# The flow:
#   torch.load(..., pickle_module=_remap_pickle)
#     -> _RemapUnpickler.find_class("models.vit", "ViT") returns a stand-in class
#     -> pickle builds a _StandIn and calls its __setstate__ with the saved dict
#   load_released_checkpoint then copies payload["predictor"].state_dict() etc.
#   into our real modules with strict=True.


class _StandIn(nn.Module):
    """Takes the place of any DINO-WM class while unpickling; holds its state only.

    The real checkpoints also hold objects that are not modules, such as
    enums and other small objects, which unpickle by calling their class with
    arguments. So a stand-in accepts any arguments (kept in ``_standin_args``)
    and any pickled state, and only the modules' parameters are ever used.
    """

    _origin = "?"  # "module.ClassName" of the class this stands in for; set per subclass

    def __new__(cls, *args, **kwargs):
        """Create a bare instance, ignoring any constructor arguments the pickle passes."""
        # Some pickled objects are rebuilt with cls.__new__(cls, *args); accept
        # and ignore whatever arguments they carry.
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        """Used when the pickle rebuilds an object by calling its class: set up nn.Module, keep the arguments."""
        super().__init__()  # gives the stand-in the empty _parameters/_modules dicts nn.Module needs
        # Written through __dict__ to bypass nn.Module.__setattr__, which
        # treats tensors and modules specially.
        self.__dict__["_standin_args"] = (args, kwargs)

    def __setstate__(self, state):
        """Take the pickled state (usually the original module's ``__dict__``) as this object's own.

        After this, ``self._parameters`` and ``self._modules`` are the
        original's, so ``self.state_dict()`` returns the checkpoint's tensors
        under the checkpoint's names.
        """
        # Pickle can hand state over in a few shapes; normalize to one dict.
        if isinstance(state, tuple) and len(state) == 2 and (state[0] is None or isinstance(state[0], dict)):
            state = {**(state[0] or {}), **(state[1] or {})}  # (dict, slots) from __reduce_ex__
        if not isinstance(state, dict):                       # e.g. an enum or a plain value
            # Not a dict at all (e.g. an enum value): keep it aside, carry no module state.
            self.__dict__["_standin_state"] = state
            state = {}
        if "_parameters" not in state:                        # a dict, but not a module's __dict__
            # Not a pickled nn.Module, so give it the bookkeeping attributes
            # (_parameters, _modules, ...) that nn.Module methods expect.
            nn.Module.__init__(self)
        self.__dict__.update(state)                           # adopt the pickled attributes, including _parameters and _modules
        # Let nn.Module fill in any attributes that newer PyTorch versions
        # expect but an old pickle lacks.
        nn.Module.__setstate__(self, self.__dict__.copy())

    def forward(self, *args, **kwargs):  # pragma: no cover - never called
        """Stand-ins only carry weights; running one is always a bug."""
        raise RuntimeError(f"stand-in for {self._origin} from a DINO-WM checkpoint; copy its state_dict instead")

    def __repr__(self):
        """Printed form, e.g. ``<stand-in for models.vit.ViTPredictor>``."""
        return f"<stand-in for {self._origin}>"


# Cache of generated stand-in classes, keyed by (module, class name).
_STAND_INS: dict[tuple[str, str], type] = {}


def _stand_in_for(module: str, name: str) -> type:
    """One stand-in class per original class, so errors name the class they replace."""
    key = (module, name)
    if key not in _STAND_INS:  # first time this class name is seen: make its stand-in
        # type(name, bases, namespace) creates a new class at runtime: a
        # subclass of _StandIn with the original's name, for readable errors.
        _STAND_INS[key] = type(name, (_StandIn,), {"__module__": "kwm.standin." + module, "_origin": f"{module}.{name}"})
    return _STAND_INS[key]     # the same class every time, so isinstance checks stay consistent


class _RemapUnpickler(pickle.Unpickler):
    """An Unpickler that swaps DINO-WM's own classes (and anything unimportable) for stand-ins."""

    def find_class(self, module: str, name: str):
        """Called by pickle for every class reference in the file; returns the class to instantiate.

        Args:
            module: the dotted module path saved in the pickle, e.g. "models.vit".
            name: the class name, e.g. "ViTPredictor".
        """
        # DINO-WM's top-level packages, plus `accelerate` (its training
        # library, which pickles a few of its own objects). Never import these.
        if module.split(".")[0] in {"models", "datasets", "planning", "env", "accelerate"}:
            return _stand_in_for(module, name)
        try:
            # Everything else (torch, collections, ...) loads normally, so
            # tensors and torch.nn layers come back as the real thing.
            return super().find_class(module, name)
        except (ImportError, AttributeError):  # a module or class that does not exist here
            return _stand_in_for(module, name)


# torch.load(pickle_module=...) wants something that looks like the `pickle`
# module: it uses `.Unpickler` and `.load`. A namespace with our Unpickler does.
_remap_pickle = _pytypes.SimpleNamespace(Unpickler=_RemapUnpickler, load=pickle.load, __name__="kwm_remap_pickle")

# The parts of the checkpoint we copy; their names are both the checkpoint
# keys and the attribute names on DinoWM. The VQ-VAE decoder and the
# optimizers are in the file too but are not needed.
CHECKPOINT_MODULES = ("predictor", "action_encoder", "proprio_encoder")


def load_released_checkpoint(model: DinoWM, path: str | Path, map_location: str | torch.device = "cpu") -> int | None:
    """Load DINO-WM's released (or any DINO-WM-trained) checkpoint into ``model``. Returns its epoch.

    Security: this unpickles arbitrary objects (weights_only=False), so only
    load checkpoint files from a source you trust.

    ``strict=True`` makes the copy fail loudly if any parameter name or shape
    differs, which is how a config that does not match the checkpoint (wrong
    n_patches, depth, widths) is caught.
    """
    # map_location="cpu": tensors saved on a GPU load onto the CPU, so this works on any machine.
    # weights_only=False is required because the file holds whole modules, not just tensors.
    payload = torch.load(Path(path), map_location=map_location, weights_only=False, pickle_module=_remap_pickle)
    # payload is a dict like {"epoch": ..., "predictor": <stand-in>, "action_encoder": <stand-in>, ...}.
    missing = [k for k in CHECKPOINT_MODULES if k not in payload]
    if missing:                                                  # not a DINO-WM checkpoint, or a different format
        raise KeyError(f"checkpoint {path} has no {missing}; keys are {sorted(payload)}")
    for key in CHECKPOINT_MODULES:                               # "predictor", "action_encoder", "proprio_encoder"
        state = payload[key].state_dict()                        # the stand-in's tensors, under the original names
        getattr(model, key).load_state_dict(state, strict=True)  # e.g. model.predictor.load_state_dict(...)
    return payload.get("epoch")                                  # None if the checkpoint has no epoch
