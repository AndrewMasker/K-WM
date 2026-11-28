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
    """

    n_patches: int = 196          # 14 x 14: see encoder.py for why not 256
    visual_dim: int = 384         # DINOv2 ViT-S/14 width
    action_dim: int = 2           # one env action (pusher delta)
    frameskip: int = 5            # env actions per model step
    proprio_dim: int = 4          # agent position and velocity
    action_emb_dim: int = 10
    proprio_emb_dim: int = 10
    history: int = 3              # num_hist
    depth: int = 6
    heads: int = 16
    dim_head: int = 64            # vit.py default, not dim // heads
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
        return self.visual_dim + self.proprio_emb_dim + self.action_emb_dim


@dataclass
class DinoWMBelief:
    """DINO-WM's "belief": the latest frames of 404-dim patch tokens.

    z: (b, t, n_patches, token_dim) with 1 <= t <= history. The action slot of
    the last frame is filled in by ``predict`` once an action is chosen.
    """

    z: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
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
    """

    def __init__(self, cfg: DinoWMConfig | None = None, encoder: nn.Module | None = None, load_encoder: bool = True):
        super().__init__()
        self.cfg = cfg = cfg or DinoWMConfig()
        # The encoder is optional: with cached tokens it is never needed, and
        # loading it pulls DINOv2 from torch.hub.
        if encoder is None and load_encoder:
            encoder = DinoV2Encoder(cfg.encoder, img_size=cfg.img_size)
        self.encoder = encoder
        self.action_encoder = ProprioceptiveEmbedding(cfg.model_action_dim, cfg.action_emb_dim)
        self.proprio_encoder = ProprioceptiveEmbedding(cfg.proprio_dim, cfg.proprio_emb_dim)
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
        """Build from configs/model/dino_wm.yaml (unknown keys such as name are ignored)."""
        known = DinoWMConfig.__dataclass_fields__.keys()
        values = {k: v for k, v in dict(cfg).items() if k in known}
        # `action_chunk` is the K-WM configs' name for frameskip.
        if "frameskip" not in values and "action_chunk" in cfg:
            values["frameskip"] = cfg["action_chunk"]
        model = cls(DinoWMConfig(**values), **kwargs)
        if cfg.get("checkpoint"):
            load_released_checkpoint(model, cfg["checkpoint"])
        return model

    # ------------------------------------------------------------------ slices
    # Index ranges of the three parts of a 404-dim token.
    @property
    def _visual(self) -> slice:
        return slice(0, self.cfg.visual_dim)

    @property
    def _proprio(self) -> slice:
        return slice(self.cfg.visual_dim, self.cfg.visual_dim + self.cfg.proprio_emb_dim)

    @property
    def _action(self) -> slice:
        return slice(self.cfg.token_dim - self.cfg.action_emb_dim, self.cfg.token_dim)

    # --------------------------------------------------------------- encoding
    def encode_obs(self, obs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """obs -> {"visual": (b, t, P, 384), "proprio": (b, t, 10)} (visual_world_model.py:124-138)."""
        visual = obs["visual"]
        if visual.dim() == 5:  # raw images: run the frozen encoder
            if self.encoder is None:
                raise ValueError("got images but the model has no encoder; pass cached tokens instead")
            b, t = visual.shape[:2]
            visual = self.encoder(visual.flatten(0, 1)).reshape(b, t, -1, self.cfg.visual_dim)
        if visual.shape[2] != self.cfg.n_patches:
            raise ValueError(f"expected {self.cfg.n_patches} patches per frame, got {visual.shape[2]}")
        return {"visual": visual, "proprio": self.proprio_encoder(obs["proprio"])}

    def encode_act(self, act: torch.Tensor) -> torch.Tensor:
        return self.action_encoder(act)

    def _tile(self, emb: torch.Tensor) -> torch.Tensor:
        """(b, t, e) -> (b, t, P, e): copy a per-frame vector onto every patch."""
        return emb.unsqueeze(2).expand(-1, -1, self.cfg.n_patches, -1)

    def encode(self, obs: Mapping[str, torch.Tensor], act: torch.Tensor) -> torch.Tensor:
        """obs and actions -> z (b, t, P, 404) (visual_world_model.py:94-115, concat_dim 1)."""
        z_obs = self.encode_obs(obs)
        return torch.cat([z_obs["visual"], self._tile(z_obs["proprio"]), self._tile(self.encode_act(act))], dim=-1)

    def separate_emb(self, z: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """z -> ({"visual": (b, t, P, 384), "proprio": (b, t, 10)}, action emb (b, t, 10)).

        Proprio and action embeddings are read off patch 0; every patch holds
        a copy on the input side. On the *output* side the predictor's copies
        can differ between patches, and DINO-WM still reads patch 0 only
        (visual_world_model.py:174-183), so we do too.
        """
        z_obs = {"visual": z[..., self._visual], "proprio": z[:, :, 0, self._proprio]}
        return z_obs, z[:, :, 0, self._action]

    def replace_actions_from_z(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Write action embeddings into the action slot of every frame of z (out of place)."""
        z = z.clone()
        z[..., self._action] = self._tile(self.encode_act(act))
        return z

    # -------------------------------------------------------------- dynamics
    def predict_z(self, z: torch.Tensor) -> torch.Tensor:
        """Run the predictor on (b, t, P, D) frames; output frame i predicts input frame i + 1."""
        b, t, p, d = z.shape
        return self.predictor(z.reshape(b, t * p, d)).reshape(b, t, p, d)

    def rollout(self, obs_0: Mapping[str, torch.Tensor], act: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Open-loop imagination, exactly as visual_world_model.py:289-314.

        obs_0: n starting frames; act: (b, n + h, A) where the first n actions
        belong to the starting frames. Returns features of n + h + 1 frames
        (the starting ones, then one per remaining action, then one final
        prediction after the last action) and the full z.

        With DINO-WM's planner, n = 1 and h + n = 5, giving 6 frames; the cost
        looks only at the last one, the state after all 5 actions.
        """
        n = obs_0["visual"].shape[1]
        z = self.encode(obs_0, act[:, :n])
        for t in range(n, act.shape[1]):
            z_new = self.predict_z(z[:, -self.cfg.history :])[:, -1:]
            z_new = self.replace_actions_from_z(z_new, act[:, t : t + 1])
            z = torch.cat([z, z_new], dim=1)
        z_new = self.predict_z(z[:, -self.cfg.history :])[:, -1:]
        z = torch.cat([z, z_new], dim=1)
        z_obs, _ = self.separate_emb(z)
        return z_obs, z

    # ------------------------------------------------- WorldModel interface
    def init_belief(self, obs: Mapping[str, torch.Tensor]) -> DinoWMBelief:
        """Encode 1..history observed frames. Their action slots start at zero."""
        z_obs = self.encode_obs(obs)
        z_obs = {k: v[:, -self.cfg.history :] for k, v in z_obs.items()}
        b, t = z_obs["visual"].shape[:2]
        empty_act = z_obs["visual"].new_zeros(b, t, self.cfg.n_patches, self.cfg.action_emb_dim)
        z = torch.cat([z_obs["visual"], self._tile(z_obs["proprio"]), empty_act], dim=-1)
        return DinoWMBelief(z=z)

    def predict(self, belief: DinoWMBelief, action: torch.Tensor) -> DinoWMBelief:
        """One imagined step. action: (b, frameskip * action_dim), normalized.

        Writes the action into the last frame's action slot, runs the
        predictor over the last ``history`` frames, appends the predicted
        frame and keeps the last ``history`` frames. Matches one iteration of
        ``rollout``; DINO-WM's predictor is deterministic (dropout is off in
        eval mode), so there is no noise argument.
        """
        z = belief.z.clone()
        z[:, -1, :, self._action] = self._tile(self.encode_act(action[:, None]))[:, 0]
        z_next = self.predict_z(z[:, -self.cfg.history :])[:, -1:]
        z = torch.cat([z, z_next], dim=1)[:, -self.cfg.history :]
        return DinoWMBelief(z=z)

    def correct(self, belief: DinoWMBelief, obs: Mapping[str, torch.Tensor]) -> DinoWMBelief:
        """Replace the predicted last frame with the encoded real observation.

        obs holds one frame: {"visual": (b, 1, ...), "proprio": (b, 1, proprio_dim)}.
        Earlier frames, and their actions, are kept. DINO-WM itself never
        does this: its MPC restarts from ``init_belief`` on the latest frame
        each replan (see plan_mpc in planning.py). It is here so DINO-WM can
        run in a K-WM-style filtering loop, e.g. for rollout diagnostics.
        """
        z_obs = self.encode_obs(obs)
        z = belief.z.clone()
        z[:, -1, :, self._visual] = z_obs["visual"][:, -1]
        z[:, -1, :, self._proprio] = self._tile(z_obs["proprio"])[:, -1]
        z[:, -1, :, self._action] = 0.0
        return DinoWMBelief(z=z)

    def decode(self, belief: DinoWMBelief) -> dict[str, torch.Tensor]:
        """Expected observation features of the last frame: {"visual": (b, P, 384), "proprio": (b, 10)}."""
        z_obs, _ = self.separate_emb(belief.z[:, -1:])
        return {k: v[:, 0] for k, v in z_obs.items()}

    def loss(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Teacher-forced latent prediction loss (visual_world_model.py:207-247).

        batch: {"obs": {"visual", "proprio"} with history + 1 frames,
                "action": (b, history + 1, frameskip * action_dim)}.
        Only the first ``history`` actions matter: the last frame is a target
        and its action slot is excluded from the loss.

        Returns (loss, components) with DINO-WM's names: z_loss (the one that
        is optimized, visual + proprio dims), z_visual_loss and z_proprio_loss.
        """
        h = self.cfg.history
        z = self.encode(batch["obs"], batch["action"])
        if z.shape[1] != h + 1:
            raise ValueError(f"loss needs history + 1 = {h + 1} frames, got {z.shape[1]}")
        z_src, z_tgt = z[:, :h], z[:, 1:].detach()
        z_pred = self.predict_z(z_src)

        no_act = slice(0, self.cfg.token_dim - self.cfg.action_emb_dim)
        z_loss = F.mse_loss(z_pred[..., no_act], z_tgt[..., no_act])
        components = {
            "z_loss": z_loss,
            "z_visual_loss": F.mse_loss(z_pred[..., self._visual], z_tgt[..., self._visual]),
            "z_proprio_loss": F.mse_loss(z_pred[..., self._proprio], z_tgt[..., self._proprio]),
        }
        return z_loss, components

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        """DINO-WM's two AdamW optimizers (train.py:308-332); the encoder is frozen."""
        return [
            torch.optim.AdamW(self.predictor.parameters(), lr=self.cfg.predictor_lr),
            torch.optim.AdamW(
                list(self.action_encoder.parameters()) + list(self.proprio_encoder.parameters()),
                lr=self.cfg.action_encoder_lr,
            ),
        ]

    def train_window(self) -> tuple[int, int]:
        """(frames per training window, env steps between frames): (history + 1, frameskip) = (4, 5)."""
        return self.cfg.history + 1, self.cfg.frameskip

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict without the frozen encoder, which is reloaded from torch.hub."""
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


class _StandIn(nn.Module):
    """Takes the place of any DINO-WM class while unpickling; holds its state only.

    The real checkpoints also hold objects that are not modules, such as
    enums and other small objects, which unpickle by calling their class with
    arguments. So a stand-in accepts any arguments (kept in ``_standin_args``)
    and any pickled state, and only the modules' parameters are ever used.
    """

    _origin = "?"

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.__dict__["_standin_args"] = (args, kwargs)

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2 and (state[0] is None or isinstance(state[0], dict)):
            state = {**(state[0] or {}), **(state[1] or {})}  # (dict, slots) from __reduce_ex__
        if not isinstance(state, dict):
            self.__dict__["_standin_state"] = state
            state = {}
        if "_parameters" not in state:
            nn.Module.__init__(self)
        self.__dict__.update(state)
        nn.Module.__setstate__(self, self.__dict__.copy())

    def forward(self, *args, **kwargs):  # pragma: no cover - never called
        raise RuntimeError(f"stand-in for {self._origin} from a DINO-WM checkpoint; copy its state_dict instead")

    def __repr__(self):
        return f"<stand-in for {self._origin}>"


_STAND_INS: dict[tuple[str, str], type] = {}


def _stand_in_for(module: str, name: str) -> type:
    """One stand-in class per original class, so errors name the class they replace."""
    key = (module, name)
    if key not in _STAND_INS:
        _STAND_INS[key] = type(name, (_StandIn,), {"__module__": "kwm.standin." + module, "_origin": f"{module}.{name}"})
    return _STAND_INS[key]


class _RemapUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.split(".")[0] in {"models", "datasets", "planning", "env", "accelerate"}:
            return _stand_in_for(module, name)
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return _stand_in_for(module, name)


_remap_pickle = _pytypes.SimpleNamespace(Unpickler=_RemapUnpickler, load=pickle.load, __name__="kwm_remap_pickle")

CHECKPOINT_MODULES = ("predictor", "action_encoder", "proprio_encoder")


def load_released_checkpoint(model: DinoWM, path: str | Path, map_location: str | torch.device = "cpu") -> int | None:
    """Load DINO-WM's released (or any DINO-WM-trained) checkpoint into ``model``. Returns its epoch.

    Security: this unpickles arbitrary objects (weights_only=False), so only
    load checkpoint files from a source you trust.
    """
    payload = torch.load(Path(path), map_location=map_location, weights_only=False, pickle_module=_remap_pickle)
    missing = [k for k in CHECKPOINT_MODULES if k not in payload]
    if missing:
        raise KeyError(f"checkpoint {path} has no {missing}; keys are {sorted(payload)}")
    for key in CHECKPOINT_MODULES:
        state = payload[key].state_dict()
        getattr(model, key).load_state_dict(state, strict=True)
    return payload.get("epoch")
