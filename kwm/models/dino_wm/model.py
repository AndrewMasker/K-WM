"""DINO-WM baseline wrapped behind the WorldModel interface (see docs/experiments/dino_wm_comparison.md).

A PyTorch port of gaoyuezhou/dino_wm@0a9492f, models/visual_world_model.py
(MIT licence, see LICENSE_DINO_WM), checked line by line against that file and
conf/train.yaml. Paper: Zhou et al., arXiv:2411.04983 v2.

How DINO-WM works, in K-WM's terms
==================================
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
dims (``z_loss``, visual_world_model.py:236-247). Targets are detached. Note
for K-WM: the visual part of the target is frozen DINOv2 features, but the
proprio part is the output of the *trained* proprio encoder, so 10 of the 394
target dims are a learned (if detached) quantity.

Frameskip. One model step covers 5 env steps. The 5 two-dim actions of a step
are concatenated into one 10-dim action (datasets/traj_dset.py:107), and
proprio/visual are taken only at every 5th frame.

Normalization. Actions and proprio are z-scored with fixed Push-T statistics
(datasets/pusht_dset.py:13-18, copied into PUSHT_STATS below). Actions are
also divided by 100 *before* that (``action_scale``), so in env units an
action is 100x the stored value.

The same five methods, side by side
===================================
K-WM will implement the same interface (kwm/models/base.py, still to be
written; see docs/subsystems/README.md). This table is the quickest way to
see what each K-WM piece replaces:

==============  =====================================  ==============================================
Method          DINO-WM (this file)                    K-WM (kwm/models/kwm/, Andrew's to write)
==============  =====================================  ==============================================
init_belief     encode 1-3 frames, no actions yet      K from a learned Gaussian, then one correction
                                                       on O_0 (C draws S, F folds it in)
predict         write action, run ViT, append frame    P: (K, a, eps) -> K_hat, Q, pi_hat; in
                                                       imagination also S ~ pi_hat and F folds it
correct         overwrite last frame with the real     R reads O, C gives pi, S ~ pi, F folds S
                observation (no learning involved)     into K_hat (the only door for new info)
decode          read the last frame's features         D(K) predicts the frozen tokens O
loss            teacher-forced MSE on next frame       L_rec + KL terms + L_prop + L_var (+ L_roll)
==============  =====================================  ==============================================

Train, eval and the plan suite only talk to a model through these methods
plus ``configure_optimizers``, ``train_window`` and ``trainable_state_dict``
(see kwm/train.py), so once K-WM has them it runs through the same pipeline.
"""

from __future__ import annotations

import pickle
import types as _pytypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from .embeddings import ProprioceptiveEmbedding
from .encoder import DinoV2Encoder
from .predictor import ViTPredictor

# datasets/pusht_dset.py:13-18. State is [agent x, agent y, T x, T y, T angle,
# agent vx, agent vy]; proprio is [agent x, agent y, agent vx, agent vy].
# Actions here are in dataset units (env units / 100).
#
# How they are used (kwm/data/datasets.py and kwm/suites/suites.py):
#   normalized action  = (rel_action_pixels / action_scale - action_mean) / action_std
#   normalized proprio = (proprio - proprio_mean) / proprio_std
# "state_*" is listed for completeness; the raw state is never normalized
# because it only feeds the success test.
PUSHT_STATS = {
    "action_mean": torch.tensor([-0.0087, 0.0068]),
    "action_std": torch.tensor([0.2019, 0.2002]),
    "state_mean": torch.tensor([236.6155, 264.5674, 255.1307, 266.3721, 1.9584, -2.93032027, 2.54307914]),
    "state_std": torch.tensor([101.1202, 87.0112, 52.7054, 57.4971, 1.7556, 74.84556075, 74.14009094]),
    "proprio_mean": torch.tensor([236.6155, 264.5674, -2.93032027, 2.54307914]),
    "proprio_std": torch.tensor([101.1202, 87.0112, 74.84556075, 74.14009094]),
    "action_scale": 100.0,
}


@dataclass
class DinoWMConfig:
    """Every architecture setting, with DINO-WM's Push-T values as defaults.

    Sources: conf/train.yaml (history, frameskip, embedding sizes, LRs),
    conf/predictor/vit.yaml (depth, heads, mlp_dim, dropout), train.py:243-265
    (n_patches, predictor width) and datasets/pusht_dset.py (proprio_dim).

    The same keys appear in configs/model/dino_wm.yaml; ``DinoWM.from_config``
    copies the YAML values into this dataclass.
    """

    n_patches: int = 196   # 14 x 14: see encoder.py for why not 256
    visual_dim: int = 384  # DINOv2 ViT-S/14 width
    action_dim: int = 2    # one env action (pusher delta)
    frameskip: int = 5     # env actions per model step
    proprio_dim: int = 4   # agent position and velocity
    action_emb_dim: int = 10
    proprio_emb_dim: int = 10
    history: int = 3       # num_hist
    depth: int = 6
    heads: int = 16
    dim_head: int = 64     # vit.py default, not dim // heads
    mlp_dim: int = 2048
    dropout: float = 0.1
    emb_dropout: float = 0.0
    # Use F.scaled_dot_product_attention in the predictor. Same weights and,
    # up to float rounding, the same outputs; less GPU memory. Off by default
    # so the default path is the one checked against the original code.
    fused_attention: bool = False
    img_size: int = 224
    encoder: str = "dinov2_vits14"
    # Optimizers (conf/train.yaml training.*). DINO-WM uses AdamW for the
    # predictor and for the action+proprio encoders together, batch size 32,
    # 100 epochs.
    predictor_lr: float = 5e-4
    action_encoder_lr: float = 5e-4

    @property
    def model_action_dim(self) -> int:
        """Width of one model-step action: frameskip actions concatenated (10)."""
        return self.action_dim * self.frameskip

    @property
    def token_dim(self) -> int:
        """Width of one predictor token: visual + proprio emb + action emb = 384 + 10 + 10 = 404."""
        return self.visual_dim + self.proprio_emb_dim + self.action_emb_dim


@dataclass
class DinoWMBelief:
    """DINO-WM's "belief": the latest frames of 404-dim patch tokens.

    z: (b, t, n_patches, token_dim) with 1 <= t <= history. The action slot of
    the last frame is filled in by ``predict`` once an action is chosen.

    ``extras`` is unused by DINO-WM; it is a place for a caller to hang extra
    per-belief data without changing the class.

    For K-WM: the matching container is ``Belief`` in kwm/types.py
    (docs/subsystems/knowledge_state.md): the prediction K_hat (B, N_k, d), the
    slots Q (B, N_s, d) and C's probabilities pi (B, N_s, n_g, n_c), with the
    folded world K (B, N_k, d) carried alongside. Note that DINO-WM's belief
    grows with history and is ordered in time, while K-WM's has a fixed size.
    """

    z: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        """How many frames of history the belief holds (1 to ``history``)."""
        return self.z.shape[1]


class DinoWM(nn.Module):
    """DINO-WM: frozen DINOv2 + action/proprio embeddings + frame-causal ViT predictor.

    Interface (the same five methods K-WM implements):
        init_belief(obs)          encode the first observation(s)
        predict(belief, action)   imagine one model step (5 env steps)
        correct(belief, obs)      overwrite the prediction with a real observation
        decode(belief)            features of the last frame, for the planning cost
        loss(batch)               teacher-forced latent MSE

    Observations are dicts::

        {"visual": images (b, t, 3, 224, 224) in [-1, 1]      # see encoder.preprocess_frames
                   or cached tokens (b, t, n_patches, visual_dim),
         "proprio": (b, t, proprio_dim), normalized}

    Actions are (b, t, frameskip * action_dim), normalized per env step and
    then concatenated.

    Args:
        cfg: architecture settings; DINO-WM's Push-T values if omitted.
        encoder: a ready-made frozen encoder (tests pass a tiny stand-in).
        load_encoder: if False and no encoder is given, build without one.
            The model then accepts cached tokens only, and nothing is downloaded.

    Submodules (their names match the released checkpoint's keys):
        encoder          frozen DINOv2 (or None)
        action_encoder   10 -> 10 per step
        proprio_encoder  4 -> 10 per step
        predictor        the ViT in predictor.py
    """

    def __init__(self, cfg: DinoWMConfig | None = None, encoder: nn.Module | None = None, load_encoder: bool = True):
        """Build the four submodules from ``cfg`` (see the class docstring for the arguments)."""
        super().__init__()
        # `cfg or DinoWMConfig()`: use the defaults when no config is given. Stored
        # on self so every method can read the sizes.
        self.cfg = cfg = cfg or DinoWMConfig()
        # The encoder is optional: with cached tokens it is never needed, and
        # loading it pulls DINOv2 from torch.hub.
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
            fused_attention=cfg.fused_attention,
        )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **kwargs) -> "DinoWM":
        """Build from configs/model/dino_wm.yaml (unknown keys such as name are ignored).

        This is what the registry calls (kwm/components.py). ``cfg`` is the
        resolved ``model`` config group as a plain dict. If it has a
        ``checkpoint`` path, DINO-WM's released weights are loaded into the
        new model. ``kwargs`` go to ``__init__`` (e.g. ``load_encoder=False``).
        """
        # Keep only the keys DinoWMConfig knows; the YAML also has keys for
        # other code (name, checkpoint, modalities, load_encoder, ...).
        known = DinoWMConfig.__dataclass_fields__.keys()
        # e.g. {"n_patches": 196, "depth": 6, ...}
        values = {k: v for k, v in dict(cfg).items() if k in known}
        # `action_chunk` is the K-WM configs' name for frameskip.
        if "frameskip" not in values and "action_chunk" in cfg:
            # the data config sets action_chunk; DINO-WM calls it frameskip
            values["frameskip"] = cfg["action_chunk"]
        model = cls(DinoWMConfig(**values), **kwargs)           # cls is DinoWM (or a subclass)
        if cfg.get("checkpoint"):                               # null / missing / "" all mean "random init"
            load_released_checkpoint(model, cfg["checkpoint"])  # overwrite the random weights with DINO-WM's
        return model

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
                raise ValueError("got images but the model has no encoder; pass cached tokens instead")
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
            t=1: predict from [f0+a0]          -> f1;  z = [f0+a0, f1+a1]
            t=2: predict from [f0+a0, f1+a1]   -> f2;  z = [..., f2+a2]
            t=3: predict from last 3 frames    -> f3;  z = [..., f3+a3]
            t=4: predict from last 3 frames    -> f4;  z = [..., f4+a4]
            final: predict from last 3 frames  -> f5;  z = [..., f5]       f5 has no action yet
            returns features of f0..f5 (6 frames); the planner's cost uses f5

        Returns:
            z_obs: {"visual": (b, n + h + 1, P, 384), "proprio": (b, n + h + 1, 10)}
            z:     (b, n + h + 1, P, 404), the raw tokens including action slots
        """
        n = obs_0["visual"].shape[1]          # how many real frames the rollout starts from (1 when planning)
        z = self.encode(obs_0, act[:, :n])    # (b, n, P, 404): the real frames with their actions
        for t in range(n, act.shape[1]):      # one imagined frame per remaining action
            # Predict from at most the last `history` frames, keep only the
            # newest output frame ([:, -1:] keeps the time axis, size 1).
            z_new = self.predict_z(z[:, -self.cfg.history :])[:, -1:]
            # The predicted action slot is junk; overwrite it with the action
            # that will be taken from this imagined frame.
            z_new = self.replace_actions_from_z(z_new, act[:, t : t + 1])
            z = torch.cat([z, z_new], dim=1)  # grow along time; z keeps every frame, not just 3
        # One more prediction: the frame that follows the last action.
        z_new = self.predict_z(z[:, -self.cfg.history :])[:, -1:]
        z = torch.cat([z, z_new], dim=1)      # (b, n + h + 1, P, 404)
        z_obs, _ = self.separate_emb(z)       # drop the action dims, keep visual and proprio
        return z_obs, z

    # ------------------------------------------------- WorldModel interface
    def init_belief(self, obs: Mapping[str, torch.Tensor]) -> DinoWMBelief:
        """Encode 1..history observed frames. Their action slots start at zero.

        obs: {"visual": (b, t, ...), "proprio": (b, t, 4)}; frames beyond the
        last ``history`` are dropped. Returns a belief with z (b, t', P, 404).

        For K-WM this is where K starts as draws from a learned Gaussian and
        the first observation O_0 is folded in by one correction step
        (method overview, "Starting an episode").
        """
        z_obs = self.encode_obs(obs)                                      # {"visual": (b, t, P, 384), "proprio": (b, t, 10)}
        z_obs = {k: v[:, -self.cfg.history :] for k, v in z_obs.items()}  # keep at most 3 frames
        b, t = z_obs["visual"].shape[:2]                                  # t is now between 1 and history
        # No action has been chosen yet, so the action slot is zeros; predict() fills it.
        empty_act = z_obs["visual"].new_zeros(b, t, self.cfg.n_patches, self.cfg.action_emb_dim)
        # Same [visual | proprio | action] layout as encode(), with a blank action slot: (b, t, P, 404).
        z = torch.cat([z_obs["visual"], self._tile(z_obs["proprio"]), empty_act], dim=-1)
        return DinoWMBelief(z=z)

    def predict(self, belief: DinoWMBelief, action: torch.Tensor) -> DinoWMBelief:
        """One imagined step. action: (b, frameskip * action_dim), normalized.

        Writes the action into the last frame's action slot, runs the
        predictor over the last ``history`` frames, appends the predicted
        frame and keeps the last ``history`` frames. Matches one iteration of
        ``rollout``; DINO-WM's predictor is deterministic (dropout is off in
        eval mode), so there is no noise argument.

        For K-WM this is P (kwm/models/kwm/predictor.py): it returns K_hat,
        the slots Q and pi_hat, and takes slot noise eps as well as the
        action. In imagination the K-WM model then draws S ~ pi_hat and folds
        it with F, so one ``predict`` call gives one branch of the future.
        """
        z = belief.z.clone()                                        # never modify the caller's belief in place
        # action[:, None]: (b, 10) -> (b, 1, 10), a one-frame sequence for the
        # embedding; _tile -> (b, 1, P, 10); [:, 0] drops the frame axis -> (b, P, 10).
        z[:, -1, :, self._action] = self._tile(self.encode_act(action[:, None]))[:, 0]
        z_next = self.predict_z(z[:, -self.cfg.history :])[:, -1:]  # (b, 1, P, 404)
        # Append and keep a sliding window of the last `history` frames.
        z = torch.cat([z, z_next], dim=1)[:, -self.cfg.history :]
        return DinoWMBelief(z=z)

    def correct(self, belief: DinoWMBelief, obs: Mapping[str, torch.Tensor]) -> DinoWMBelief:
        """Replace the predicted last frame with the encoded real observation.

        obs holds one frame: {"visual": (b, 1, ...), "proprio": (b, 1, proprio_dim)}.
        Earlier frames, and their actions, are kept. DINO-WM itself never
        does this: its MPC restarts from ``init_belief`` on the latest frame
        each replan (see plan_mpc in planning.py). It is here so DINO-WM can
        run in a K-WM-style filtering loop, e.g. for rollout diagnostics.

        For K-WM this is the heart of the method: R reads O with queries from
        K_hat, C outputs probabilities pi, S is drawn from pi, and F folds S
        into K_hat (correction_model.md, fold_model.md). Where DINO-WM throws
        its prediction away, K-WM keeps it and only lets the observation in
        through the priced samples.
        """
        z_obs = self.encode_obs(obs)     # the one real frame: (b, 1, P, 384) and (b, 1, 10)
        z = belief.z.clone()             # keep the caller's belief unchanged
        # Overwrite the visual and proprio parts of the last frame with the real thing.
        z[:, -1, :, self._visual] = z_obs["visual"][:, -1]
        # proprio emb (b, 1, 10) -> (b, 1, P, 10) -> last frame (b, P, 10)
        z[:, -1, :, self._proprio] = self._tile(z_obs["proprio"])[:, -1]
        z[:, -1, :, self._action] = 0.0  # the next action is not chosen yet
        return DinoWMBelief(z=z)

    def decode(self, belief: DinoWMBelief) -> dict[str, torch.Tensor]:
        """Expected observation features of the last frame: {"visual": (b, P, 384), "proprio": (b, 10)}.

        For DINO-WM the state *is* in feature space, so decoding is just
        reading the right slices. For K-WM this is D (kwm/models/kwm/decoder.py),
        a learned cross-attention decoder that must reconstruct O from K; that
        reconstruction is both K-WM's main collapse guard and its planning cost.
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

        For K-WM the loss is a weighted set of terms (kwm/losses/, configs/loss/
        kwm_default.yaml, docs/subsystems/training.md), and training unrolls
        the filter over a window of steps rather than one teacher-forced pass.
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
            torch.optim.AdamW(self.predictor.parameters(), lr=self.cfg.predictor_lr),
            # Optimizer 2: both small embeddings together (110 + 50 = 160 parameters on Push-T).
            torch.optim.AdamW(
                list(self.action_encoder.parameters()) + list(self.proprio_encoder.parameters()),
                lr=self.cfg.action_encoder_lr,
            ),
        ]

    def train_window(self) -> tuple[int, int]:
        """(frames per training window, env steps between frames): (history + 1, frameskip) = (4, 5).

        kwm/train.py passes these to kwm/data/datasets.py to cut the
        trajectories into windows. K-WM will return its own window length
        here (a few dozen steps, ``train.window`` in the schema).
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


# ---------------------------------------------------------------------------
# Loading DINO-WM's released checkpoint
# ---------------------------------------------------------------------------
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
