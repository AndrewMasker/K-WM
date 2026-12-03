"""The deterministic K-WM model, K-WM-Det (see docs/det_method_overview.md).

``KWMDet`` puts the four parts together: the frozen DINOv2 encoder, the
prediction model P (``predictor.py``), the correction model C with its
perception readout R (``corrector.py``, ``perception.py``) and the
observation decoder D (``decoder.py``). It also holds the training loss and
the hooks ``kwm/train.py`` calls. Every size and loss weight is a field of
``KWMDetConfig`` (``config.py``).

The predict/correct loop
------------------------
The agent's whole belief is one set of knowledge tokens K (b, n_K, d_K). Each
step runs O_t -> K_t -> a_t (see, know, act), and one filter step crosses from
one step to the next::

    K_t ──P(·, a_t)──▶ K_hat_{t+1} ──C(·, O_{t+1})──▶ K_{t+1} = norm(K_hat_{t+1} + delta_K)

K_0 has no action leading into it: it starts as random draws and is refined
by ``init_belief_steps`` corrections on O_0.

The training loss
-----------------
``loss(batch)`` runs on a window of T frames in two stages:

1. Closed loop (the filter, as it runs on a real robot). From K_0, P predicts
   and C corrects for every step of the window, giving K_0 .. K_{T-1} and
   K_hat_1 .. K_hat_{T-1}. The losses on it:

   - ``L_rec_viz`` / ``L_rec_proprio``: D decodes every corrected K and must
     match the frozen encoder's tokens (a random subset of patches) and the
     measured proprio. The fixed target that keeps K from collapsing.
   - ``L_dyn`` / ``L_rep``: the distance between K_hat and K, with the
     stop-gradient on opposite sides. L_dyn trains P to land where C lands;
     L_rep keeps C's corrections small. Both are floored at ``tau``.
   - ``L_var``: a floor on the across-batch spread of K and z_obs.

2. Open loop (P on its own, as when planning). P rolls forward
   ``rollout_steps`` steps from detached closed-loop states, with no
   corrections. The losses on it:

   - ``L_roll_match``: each imagined state against the closed-loop state at
     the same time step (latent overshooting; trains P only).
   - ``L_roll_rec_viz`` / ``L_roll_rec_proprio``: D decodes the imagined
     states, which must match the real observations at those steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from .config import KWMDetConfig
from .corrector import Corrector
from .decoder import Decoder
from .encoder import DinoV2Encoder
from .predictor import Predictor


@dataclass
class KWMDetBelief:
    """K-WM-Det's belief: one set of knowledge tokens.

    K: (b, n_K, d_K), normalized by ``K_norm`` (``norms.py``).

    ``extras`` holds optional per-step diagnostics when ``correct`` is called
    with ``record_diagnostics=True`` or ``return_attn=True`` (``delta_K``,
    ``z_obs``, ``z_glob``, ``attn``), and is otherwise empty for callers to
    use as needed.
    """

    K: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Batch size B of this belief."""
        return self.K.shape[0]

    def expand_one(self , index: int , n: int) -> "KWMDetBelief":
        """Take batch element ``index`` and repeat it ``n`` times as a zero-copy view (for CEM candidates)."""
        return KWMDetBelief(K=self.K[index : index + 1].expand(n , -1 , -1))

    def select(self , indices: torch.Tensor) -> "KWMDetBelief":
        """Gather batch elements by 1D integer tensor ``indices`` (for multi-goal CEM batching)."""
        return KWMDetBelief(K=self.K[indices])


class KWMDet(nn.Module):
    """K-WM-Det: frozen DINOv2 + prediction model P + correction model C (with readout R) + decoder D.

    Step-by-step interface (the method overview's predict/correct loop):
        init_belief(obs)          K_0 from the first frame: random draws refined by C
        predict(belief, action)   P: imagine one model step (frameskip env steps)
        correct(belief, obs)      C: correct the prediction with the observation that followed
        decode(belief)            D: visual tokens and proprio from K, for the planning cost

    Training contract (called by kwm/train.py and kwm/runs.py):
        loss(batch)               closed-loop and open-loop losses (see the module docstring)
        configure_optimizers()    one AdamW over every trainable parameter
        train_window()            (window_len, frameskip) for the data windows
        trainable_state_dict()    the state dict without the frozen encoder

    Observations are dicts::

        {"visual": images (b, t, 3, 224, 224) in [-1, 1]      # see kwm.data.pusht.preprocess_frames
                   or cached tokens (b, t, n_patches, visual_dim),
         "proprio": (b, t, proprio_dim), z-scored per dimension}

    Actions are (b, t, frameskip * action_dim), normalized per env step and
    then concatenated (``model_action_dim``, 10 on Push-T).

    Args:
        cfg: architecture and loss settings; the Push-T defaults in
            ``KWMDetConfig`` if omitted.
        encoder: a ready-made frozen encoder (tests pass a tiny stand-in).
        load_encoder: if False and no encoder is given, build without one.
            The model then accepts cached tokens only, and nothing is downloaded.

    Submodules:
        encoder          frozen DINOv2 ViT-S/14 (or None)
        predictor        P (predictor.py)
        corrector        C, which holds the perception readout R (corrector.py, perception.py)
        decoder          D (decoder.py)
    """

    def __init__(self, cfg: KWMDetConfig | None = None, encoder: nn.Module | None = None,
                 load_encoder: bool | None = None):
        """Build the four submodules from ``cfg`` (see the class docstring for the arguments)."""
        super().__init__()
        # `cfg or KWMDetConfig()`: use the defaults when no config is given. Stored
        # on self so every method can read the sizes.
        self.cfg = cfg = cfg or KWMDetConfig()
        self._fused_optimizer = False                                         # toggled by configure_perf()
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
        """Apply resolved runtime perf settings (fused AdamW and transformer compile).

        ``perf.attention`` and ``perf.kv_cache`` are DINO-WM settings and are
        ignored here: kwm_det's attention always uses fused SDPA (blocks.py),
        and its rollouts keep no KV cache.
        """
        self._fused_optimizer = bool(perf.fused_optimizer)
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

    # --------------------------------------------------------- observations
    def encode_obs(self, obs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """obs -> {"visual": (b, t, n_patches, visual_dim), "proprio": (b, t, proprio_dim)}.

        ``obs["visual"]`` may be images (5 dims: b, t, 3, H, W), which go
        through the frozen encoder, or already-encoded tokens (4 dims:
        b, t, P, 384), which are used as they are. Either way the result has
        exactly ``n_patches`` tokens per frame, or this raises. Proprio is
        passed through unchanged: R embeds it, and D predicts it as it is.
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
        return {"visual": visual, "proprio": obs["proprio"]}

    def _encode_single_obs(self , obs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """One frame with its time axis -> {"visual": (b, n_patches, visual_dim), "proprio": (b, proprio_dim)}.

        ``obs`` holds exactly one frame, keeping the time axis: images
        (b, 1, 3, H, W) or tokens (b, 1, P, 384), and proprio (b, 1, proprio_dim).
        The result drops the time axis, which is the layout C takes.
        """
        if (obs["visual"].shape[1] != 1) or (obs["proprio"].shape[1] != 1):  # a time axis of 1 is required, so a missing one fails here
            raise ValueError(f"expected one frame with a time axis of length 1; got visual "
                             f"{tuple(obs['visual'].shape)} and proprio {tuple(obs['proprio'].shape)}")
        obs = self.encode_obs(obs)                                            # (b, 1, n_patches, visual_dim), (b, 1, proprio_dim)
        return {k: torch.squeeze(v , dim=1) for k , v in obs.items()}        # drop the time axis

    @staticmethod
    def extract_obs(obs: Mapping[str, torch.Tensor] , at: int | slice | torch.Tensor) -> dict[str, torch.Tensor]:
        """Pick time step(s) ``at`` out of every entry of an observation dict.

        An int drops the time axis: (b, t, ...) -> (b, ...). A slice keeps it:
        ``at=slice(0 , 1)`` gives (b, 1, ...), which is what ``init_belief``
        and ``correct`` take. An integer tensor replaces the time axis with its
        own axes: ``at`` of shape (n_chunks, h) gives (b, n_chunks, h, ...).
        """
        return {k: v[: , at] for k , v in obs.items()}

    def visual_target(self , visual: torch.Tensor) -> torch.Tensor:
        """Frozen encoder tokens (..., visual_dim) -> the space D's visual outputs live in.

        With ``decoder.viz_target_layernorm``, each token is normalized over
        its own features (mean 0, variance 1, no learned scale or shift).
        Everything that compares D's visual output with real tokens (the
        reconstruction losses, the planning cost) must pass the real tokens
        through here first.
        """
        if self.cfg.decoder.viz_target_layernorm:
            visual = F.layer_norm(visual , visual.shape[-1:])  # per token, over its visual_dim features
        return visual

    # ---------------------------------------------- belief-planning adapter
    # The step-by-step predict/correct filter, for K-WM's belief planner and
    # rollout diagnostics. Each method returns a new belief and leaves the
    # caller's belief untouched.
    def _init_K(self , obs_t: Mapping[str, torch.Tensor] ,
                generator: torch.Generator | None = None) -> torch.Tensor:
        """One encoded frame {"visual": (b, n_patches, visual_dim), "proprio": (b, proprio_dim)} -> K_0 (b, n_K, d_K).

        K starts as unlearned standard-normal draws projected onto ``K_norm``'s
        manifold so the tokens start distinct and on-scale (including under
        ``sphericalnorm``), and C corrects it ``init_belief_steps`` times on the
        same frame. There is no P step: nothing leads into the first frame.
        """
        b = obs_t["visual"].shape[0]                                                    # batch size
        K = torch.randn(b , self.cfg.n_K , self.cfg.d_K , device=obs_t["visual"].device ,
                        dtype=obs_t["visual"].dtype , generator=generator)              # random start, one draw per token
        K = self.corrector.norm(K)                                                      # start on K's manifold before pass 0
        for _ in range(self.cfg.init_belief_steps):                                     # each pass brings in more of the scene
            K , _ , _ = self.corrector(K=K , obs=obs_t)
        return K

    def init_belief(self , obs: Mapping[str, torch.Tensor] ,
                    generator: torch.Generator | None = None) -> KWMDetBelief:
        """First frame (b, 1, ...) -> the belief K_0 (see ``_init_K``).

        Pass a ``generator`` to make K_0 reproducible per goal regardless of
        batch size (e.g. matching a 1-goal viz run against a 50-goal plan run).
        """
        return KWMDetBelief(K=self._init_K(self._encode_single_obs(obs) , generator=generator))

    def predict(self , belief: KWMDetBelief , action: torch.Tensor) -> KWMDetBelief:
        """P: K_t and one action chunk (b, model_action_dim) -> the predicted belief K_hat_{t+1}."""
        return KWMDetBelief(K=self.predictor(K=belief.K , a=action))

    def correct(self , belief: KWMDetBelief , obs: Mapping[str, torch.Tensor] , * ,
                record_diagnostics: bool = False , return_attn: bool = False) -> KWMDetBelief:
        """C: the prediction K_hat_{t+1} and the frame that followed (b, 1, ...) -> the corrected belief K_{t+1}.

        When ``record_diagnostics`` or ``return_attn`` is True, the returned
        belief's ``extras`` stores ``delta_K``, ``z_obs``, ``z_glob`` and
        ``attn`` (softmax weights if ``return_attn=True``, else None) for
        visualization and diagnostic suites. Both default to False for speed.
        """
        K , delta_K , z = self.corrector(K=belief.K , obs=self._encode_single_obs(obs) , return_attn=return_attn)
        if record_diagnostics or return_attn:                                           # expose innovation and readout for viz/diagnostics
            extras = {"delta_K": delta_K , "z_obs": z["z_obs"] , "z_glob": z["z_glob"] , "attn": z["attn"]}
            return KWMDetBelief(K=K , extras=extras)
        return KWMDetBelief(K=K)

    def decode(self , belief: KWMDetBelief , patch_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """D: K -> {"visual": (b, n_vis, visual_dim), "proprio": (b, proprio_dim)}.

        ``patch_idx`` selects a 1D ``(M,)`` shared subset or 2D ``(b, M)``
        per-example subset of patches (``None`` decodes all ``n_patches``).
        "visual" is in ``visual_target`` space, so compare it with real tokens
        only after passing them through ``visual_target``.
        """
        return self.decoder(K=belief.K , patch_idx=patch_idx)

    def open_loop_rollout(self , K: torch.Tensor , action: torch.Tensor) -> torch.Tensor:
        """P alone, no corrections: K (b, n_K, d_K) and actions (b, h, model_action_dim) -> K_hat (b, h, n_K, d_K).

        Output step j is P applied j + 1 times, so K_hat[: , j] is the
        imagined state after action[: , j].
        """
        K_hats = []                                         # h predicted states, each (b, n_K, d_K)
        for j in range(action.shape[1]):
            K = self.predictor(K=K , a=action[: , j])       # P on its own previous output
            K_hats.append(K)
        return torch.stack(K_hats , dim=1)                  # (b, h, n_K, d_K)

    # ---------------------------------------------------------------- losses
    def loss(self , batch: Mapping[str, Any]) -> tuple[torch.Tensor , dict[str, torch.Tensor]]:
        """The K-WM-Det training loss on one batch of windows (see the module docstring).

        batch: {"obs": {"visual": (B, T, ...), "proprio": (B, T, proprio_dim)},
                "action": (B, T, model_action_dim)}
        In training, T is ``loss.window_len`` (``train_window()``). The window's last
        action is never used: nothing after the last frame is predicted.

        Returns (total_loss, components). ``total_loss`` is the sum of the
        loss terms, each times its ``loss.l_<term>`` weight. ``components``
        holds every term plus three diagnostics, each a 0-dim tensor:
        ``d_dyn`` and ``d_rep`` (the K_hat-to-K distance before the ``tau``
        floor) and ``delta_K_norm`` (the mean size of C's correction).
        """
        obs = batch["obs"]
        action = batch["action"]                                     # (B, T, model_action_dim)
        B , T = action.shape[:2]                                     # batch size and frames per window
        rollout_steps = self.cfg.loss.rollout_steps                  # steps per open-loop chunk (0 skips Stage 2)
        if T < 2:                                                    # closed loop needs at least one transition
            raise ValueError(f"loss needs at least 2 frames per window, got T={T}")
        if rollout_steps > 0 and T <= rollout_steps:                 # Stage 2 needs at least one rollout chunk
            raise ValueError(f"loss window length T={T} must be > loss.rollout_steps ({rollout_steps})")

        # ------------------------------------------ stage 1: closed loop
        # The filter, as it runs on a real robot: P predicts, C corrects.
        obs = self.encode_obs(obs)                                   # (B, T, n_patches, visual_dim) and (B, T, proprio_dim)
        K = self._init_K(self.extract_obs(obs=obs , at=0))           # K_0 (B, n_K, d_K)

        Ks = [K]                                                     # T corrected states K_0 .. K_{T-1}
        K_hats = []                                                  # T - 1 predictions K_hat_1 .. K_hat_{T-1}
        z_obs = []                                                   # T - 1 perception tokens, for L_var
        delta_Ks = []                                                # T - 1 pre-norm corrections, for L_rep and logging

        for t in range(T - 1):
            K_hat = self.predictor(K=K , a=action[: , t])                                       # a_t: K_t -> K_hat_{t+1}
            K , delta_K , z = self.corrector(K=K_hat , obs=self.extract_obs(obs=obs , at=t + 1))  # O_{t+1}: K_hat_{t+1} -> K_{t+1}
            Ks.append(K)
            K_hats.append(K_hat)
            z_obs.append(z["z_obs"])
            delta_Ks.append(delta_K)

        Ks = torch.stack(Ks , dim=1)                                 # (B, T, n_K, d_K)
        K_hats = torch.stack(K_hats , dim=1)                         # (B, T - 1, n_K, d_K), paired with Ks[: , 1:]
        z_obs = torch.stack(z_obs , dim=1)                           # (B, T - 1, n_K, d_K)
        delta_Ks = torch.stack(delta_Ks , dim=1)                     # (B, T - 1, n_K, d_K)

        # L_rec: D decodes every corrected state, K_0 included, against the real frames.
        pred , visual_targets = self.decode_random_patches(K=Ks , obs=obs)  # (B, T, M, visual_dim) twice, and proprio (B, T, proprio_dim)
        L_rec_viz = F.mse_loss(pred["visual"] , visual_targets)
        L_rec_proprio = F.mse_loss(pred["proprio"] , obs["proprio"])

        # L_dyn and L_rep: one distance, with the stop-gradient on opposite sides.
        # For d_rep, detach K_hats inside the residual skip norm(K_hat + delta_K) too:
        # otherwise the identity skip sends a gradient into P opposing L_dyn.
        d_dyn = self.token_dist(K_hats , Ks[: , 1:].detach())        # (B, T - 1): trains P toward C's state
        K_rep = self.corrector.norm(K_hats.detach() + delta_Ks)      # same value as Ks[: , 1:], skip detached from P
        d_rep = self.token_dist(K_hats.detach() , K_rep)             # (B, T - 1): prices C's correction
        L_dyn = d_dyn.clamp(min=self.cfg.loss.tau).mean()            # floor per step, then average, so quiet steps
        L_rep = d_rep.clamp(min=self.cfg.loss.tau).mean()            # do not switch off the gradient of busy ones

        # L_var: a floor on the across-batch spread of K and of the perception tokens.
        L_var = self.var_floor(Ks) + self.var_floor(z_obs)

        # ------------------------------------------- stage 2: open loop
        # P alone, as when planning: from each start state, roll rollout_steps
        # steps with the actions actually taken and no corrections. All chunks
        # are independent, so they are folded into the batch and rolled together.
        if rollout_steps > 0:
            start_index = torch.arange(start=0 , end=T - rollout_steps ,                    # (n_chunks,): last start + rollout_steps = T - 1
                                       step=self.cfg.loss.rollout_stride , device=Ks.device)
            steps = torch.arange(start=1 , end=rollout_steps + 1 , device=Ks.device)        # (rollout_steps,): 1 .. rollout_steps
            target_index = start_index[: , None] + steps[None , :]                          # (n_chunks, rollout_steps): frame of each imagined state
            n_chunks = start_index.shape[0]

            K_start = Ks[: , start_index].detach()                                          # (B, n_chunks, n_K, d_K): detached, so only P trains
            action_roll = action[: , target_index - 1]                                      # (B, n_chunks, rollout_steps, model_action_dim): a_s .. a_{s+h-1}
            K_roll = self.open_loop_rollout(K=K_start.flatten(0 , 1) ,                      # (B * n_chunks, n_K, d_K)
                                            action=action_roll.flatten(0 , 1))              # (B * n_chunks, rollout_steps, model_action_dim)
            K_roll = K_roll.unflatten(0 , (B , n_chunks))                                   # (B, n_chunks, rollout_steps, n_K, d_K)

            # L_roll_match: imagined states against the closed-loop states at the same steps.
            K_roll_target = Ks[: , target_index].detach()                                   # (B, n_chunks, rollout_steps, n_K, d_K): detached, so C is not pulled toward P
            d_roll = self.token_dist(K_roll , K_roll_target)                                # (B, n_chunks, rollout_steps)
            L_roll_match = d_roll.clamp(min=self.cfg.loss.tau).mean()

            # L_roll_rec: D decodes the imagined states against the real frames at the same steps.
            obs_roll = self.extract_obs(obs=obs , at=target_index)                          # (B, n_chunks, rollout_steps, ...) for both entries
            pred_roll , visual_targets_roll = self.decode_random_patches(K=K_roll , obs=obs_roll)
            L_roll_rec_viz = F.mse_loss(pred_roll["visual"] , visual_targets_roll)
            L_roll_rec_proprio = F.mse_loss(pred_roll["proprio"] , obs_roll["proprio"])
        else:                                                                               # rollout_steps == 0: Stage 2 disabled
            L_roll_match = Ks.new_zeros(())
            L_roll_rec_viz = Ks.new_zeros(())
            L_roll_rec_proprio = Ks.new_zeros(())

        # ------------------------------------------------------- total
        w = self.cfg.loss                                            # the loss weights
        total_loss = (
            w.l_rec_viz          * L_rec_viz          +
            w.l_rec_proprio      * L_rec_proprio      +
            w.l_dyn              * L_dyn              +
            w.l_rep              * L_rep              +
            w.l_var              * L_var              +
            w.l_roll_match       * L_roll_match       +
            w.l_roll_rec_viz     * L_roll_rec_viz     +
            w.l_roll_rec_proprio * L_roll_rec_proprio
        )

        components = {
            "L_rec_viz"          : L_rec_viz ,
            "L_rec_proprio"      : L_rec_proprio ,
            "L_dyn"              : L_dyn ,
            "L_rep"              : L_rep ,
            "L_var"              : L_var ,
            "L_roll_match"       : L_roll_match ,
            "L_roll_rec_viz"     : L_roll_rec_viz ,
            "L_roll_rec_proprio" : L_roll_rec_proprio ,
            # Diagnostics, logged only:
            "d_dyn"              : d_dyn.detach().mean() ,                  # K_hat-to-K distance before the tau floor
            "d_rep"              : d_rep.detach().mean() ,                  # the same distance (equal in value to d_dyn)
            "delta_K_norm"       : delta_Ks.detach().norm(dim=-1).mean() ,  # mean size of C's correction per token
        }

        return total_loss , components

    def decode_random_patches(self , K: torch.Tensor , obs: Mapping[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor] , torch.Tensor]:
        """Decode a random subset of patches from every state, and pick out the matching real tokens.

        K: (..., n_K, d_K), any leading axes, e.g. (B, T) or (B, n_chunks, rollout_steps).
        obs: the matching encoded frames, {"visual": (..., n_patches, visual_dim), ...}
            with the same leading axes as K.

        Each state gets its own ``loss.n_rec_patches`` (M) distinct random
        patches. D decodes only those, and its output row m is patch
        ``patch_idx[m]``, so the real tokens are gathered with the same
        indices. D's queries never attend to each other, so decoding a subset
        gives the same values as decoding all patches and picking these out.

        Returns:
            pred: {"visual": (..., M, visual_dim), "proprio": (..., proprio_dim)}
            visual_targets: (..., M, visual_dim), the real tokens at the same
                patches, passed through ``visual_target``.
        """
        lead = K.shape[:-2]                                                          # leading axes, e.g. (B, T)
        K_flat = K.flatten(0 , -3)                                                   # (N, n_K, d_K) with N = B * T, one state per row
        n_states = K_flat.shape[0]

        # M distinct random patches per state: sorting random keys gives a random
        # permutation of 0 .. n_patches - 1 per row, and the first M are kept.
        patch_idx = torch.rand(n_states , self.cfg.n_patches , device=K.device).argsort(dim=1)[: , :self.cfg.loss.n_rec_patches]  # (N, M)

        pred = self.decoder(K=K_flat , patch_idx=patch_idx)                          # visual (N, M, visual_dim), proprio (N, proprio_dim)
        pred = {k: v.unflatten(0 , lead) for k , v in pred.items()}                  # leading axes back: (..., M, visual_dim), (..., proprio_dim)

        # gather along the patch axis: visual_targets[n , m] = visual[n , patch_idx[n , m]].
        # The index needs the feature axis too, so it is expanded across visual_dim.
        visual = obs["visual"].flatten(0 , len(lead) - 1)                            # (N, n_patches, visual_dim)
        visual_targets = torch.gather(visual , 1 , patch_idx[... , None].expand(-1 , -1 , visual.shape[-1]))  # (N, M, visual_dim)
        visual_targets = self.visual_target(visual_targets).unflatten(0 , lead)      # (..., M, visual_dim)

        return pred , visual_targets

    @staticmethod
    def token_dist(a: torch.Tensor , b: torch.Tensor) -> torch.Tensor:
        """Mean squared distance between paired knowledge tokens: (..., n_K, d_K) twice -> (...).

        Averaged over the feature axis too (not summed), so the scale does not
        grow with d_K: about O(1) under rmsnorm and layernorm. Token i of one
        state is paired with token i of the other, which holds because P and C
        update tokens in place.
        """
        return (a - b).pow(2).mean(dim=(-2 , -1))

    def var_floor(self , x: torch.Tensor) -> torch.Tensor:
        """Hinge on the across-batch standard deviation: x (B, ...) -> a scalar.

        For every position after the batch axis (time step, token, feature),
        the std over the batch is compared with ``loss.gamma_var``; only the
        shortfall below it counts. A constant token, the start of collapse,
        costs the most. Returns 0 when ``B < 2`` (e.g. a trailing size-1
        validation batch) instead of NaN. The 1e-4 keeps the sqrt's gradient
        finite at zero variance.
        """
        if x.shape[0] < 2:                                           # variance across the batch is undefined for B < 2
            return x.new_zeros(())
        std = (x.var(dim=0) + 1e-4).sqrt()                           # (...) std over the batch, per position
        return F.relu(self.cfg.loss.gamma_var - std).mean()

    # ---------------------------------------------------- framework contract
    # Duck-typed training and checkpointing hooks called by kwm/train.py and
    # kwm/runs.py (alongside loss, from_config, configure_perf, and module-level build).
    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict without the frozen encoder, which is reloaded from torch.hub.

        kwm/runs.py saves this instead of the full state dict, so run
        checkpoints do not carry a copy of DINOv2's roughly 21M frozen parameters.
        """
        # state_dict() keys look like "predictor.transformer.blocks.0.attention.to_q.weight";
        # everything under "encoder." is DINOv2.
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}

    def train_window(self) -> tuple[int , int]:
        """(frames per training window, env steps between frames): (loss.window_len, frameskip)."""
        return self.cfg.loss.window_len , self.cfg.frameskip

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        """One AdamW over every trainable parameter: P, C (with R) and D; the encoder is frozen.

        kwm/train.py steps every optimizer in this list after each backward pass.
        """
        trainable = [p for p in self.parameters() if p.requires_grad]  # DINOv2's parameters have requires_grad=False (encoder.py)
        return [torch.optim.AdamW(trainable , lr=self.cfg.lr , fused=self._fused_optimizer)]


def build(cfg: dict) -> "KWMDet":
    """``model=kwm_det`` -> KWMDet: what kwm/registry.py calls for this package (exported in ``__init__.py``)."""
    return KWMDet.from_config(cfg)
