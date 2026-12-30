"""Shared K-WM filter base class: encoder, P, C (with R), D_prop, and filter losses (see docs/method_overview.md).

``KWMBase`` owns everything that is identical across K-WM grounding variants:

- The frozen visual encoder (``DinoV2Encoder``, or ``None`` for cached tokens).
- The prediction model P (``predictor.py``), correction model C with perception
  readout R (``corrector.py``, ``perception.py``), and shared proprioception
  readout D_prop (``proprio.py``).
- The step-by-step predict/correct belief interface (``KWMBelief``,
  ``init_belief``, ``predict``, ``correct``, ``open_loop_rollout``) plus
  ``read_proprio``.
- The shared two-stage filter pass ``_run_filter_losses``, which computes the
  filter dynamics, correction, variance, latent-overshooting, and proprioception
  losses and returns a ``FilterRollout`` carrying the autograd-connected states
  for the concrete model's visual grounding loss.
- The duck-typed training and checkpointing hooks (``from_config``,
  ``configure_perf``, ``trainable_state_dict``, ``train_window``,
  ``configure_optimizers``, ``optimization_settings``).

Concrete runnable models (``KWMPatch`` in ``kwm/models/kwm_patch/``, ``KWMLp``
in ``kwm/models/kwm_lp/``) subclass ``KWMBase``, set ``CONFIG_CLS``, attach
their visual grounding heads (e.g. ``Decoder`` in ``kwm_patch``, or visual
``TargetEncoder`` + ``ObsHead`` in ``kwm_lp``), and implement ``loss`` (and
planning / decoding helpers) on top of ``_run_filter_losses``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from .config import KWMCoreConfig
from .corrector import Corrector
from .encoder import DinoV2Encoder
from .norms import K_coord_scale , K_dist_tau , K_var_gamma
from .predictor import Predictor
from .proprio import ProprioReadout


@dataclass
class KWMBelief:
    """K-WM's belief: one set of knowledge tokens.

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

    def expand_one(self , index: int , n: int) -> "KWMBelief":
        """Take batch element ``index`` and repeat it ``n`` times as a zero-copy view (for CEM candidates)."""
        return KWMBelief(K=self.K[index : index + 1].expand(n , -1 , -1))

    def select(self , indices: torch.Tensor) -> "KWMBelief":
        """Gather batch elements by 1D integer tensor ``indices`` (for multi-goal CEM batching)."""
        return KWMBelief(K=self.K[indices])


@dataclass
class FilterRollout:
    """Autograd-connected filter states returned by ``KWMBase._run_filter_losses``.

    Concrete subclasses compute their visual grounding losses on these tensors:

    - ``obs``: encoded window observations ``{"visual": (B, T, P, D_v), "proprio": (B, T, D_p)}``.
    - ``K_closed``: ``(B, T, n_K, d_K)`` corrected states K_0 .. K_{T-1} (graph preserved).
    - ``K_hat_closed``: ``(B, T - 1, n_K, d_K)`` one-step predictions K_hat_1 .. K_hat_{T-1}
      (graph preserved, so grounding losses on K_hat train P and earlier steps via BPTT).
    - ``K_open``: ``(B, n_chunks, rollout_steps, n_K, d_K)`` open-loop rollouts of P from
      detached closed-loop starts (graph preserved through P), or ``None`` when
      ``rollout_steps == 0``.
    - ``target_index``: ``(n_chunks, rollout_steps)`` frame index of each imagined state in
      ``K_open``, or ``None`` when ``rollout_steps == 0``.
    - ``obs_open``: ``obs`` gathered at ``target_index``, or ``None`` when ``rollout_steps == 0``.
    """

    obs: dict[str, torch.Tensor]
    K_closed: torch.Tensor
    K_hat_closed: torch.Tensor
    K_open: torch.Tensor | None
    target_index: torch.Tensor | None
    obs_open: dict[str, torch.Tensor] | None


class KWMBase(nn.Module):
    """Shared K-WM filter: frozen DINOv2 + predictor P + corrector C (with readout R) + proprio readout D_prop.

    Subclasses set ``CONFIG_CLS`` to their concrete config dataclass (a subclass
    of ``KWMCoreConfig`` with ``name`` and ``loss``), add their visual grounding
    head(s) in ``__init__``, and implement ``loss(batch)`` on top of
    ``_run_filter_losses(batch)``.

    Args:
        cfg: concrete K-WM config dataclass; defaults to ``self.CONFIG_CLS()`` if omitted.
        encoder: a ready-made frozen encoder (tests pass a tiny stand-in).
        load_encoder: if False and no encoder is given, build without one.
            The model then accepts cached tokens only, and nothing is downloaded.

    Submodules:
        encoder          frozen DINOv2 ViT-S/14 (or None)
        predictor        P (predictor.py)
        corrector        C, which holds the perception readout R (corrector.py, perception.py)
        proprio_readout  shared agent-state readout head D_prop on K (proprio.py)
    """

    CONFIG_CLS: type[KWMCoreConfig] = KWMCoreConfig

    def __init__(self, cfg: KWMCoreConfig | None = None, encoder: nn.Module | None = None,
                 load_encoder: bool | None = None):
        """Build the shared filter submodules from ``cfg`` (see the class docstring for the arguments)."""
        super().__init__()
        self.cfg = cfg = cfg or self.CONFIG_CLS()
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
            noise_scale  = cfg.predictor.noise_scale ,
            qk_norm      = cfg.qk_norm ,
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
            noise_scale        = cfg.corrector.noise_scale ,
            qk_norm            = cfg.qk_norm ,
        )
        # Shared proprioception readout D_prop: grounds agent state directly on K across all variants.
        self.proprio_readout = ProprioReadout(
            d_prop       = cfg.proprio_readout.d_prop ,
            depth        = cfg.proprio_readout.depth ,
            n_heads      = cfg.proprio_readout.n_heads ,
            d_K          = cfg.d_K ,
            d_proprio    = cfg.proprio_dim ,
            hidden_ratio = cfg.proprio_readout.hidden_ratio ,
            dropout      = cfg.proprio_readout.dropout ,
            qk_norm      = cfg.qk_norm ,
        )

    def configure_perf(self, perf: Any) -> None:
        """Apply resolved runtime perf settings (fused AdamW and shared transformer compile).

        ``perf.attention`` and ``perf.kv_cache`` are DINO-WM settings and are
        ignored here: K-WM's attention always uses fused SDPA (blocks.py), and
        its rollouts keep no KV cache. Subclasses with extra transformer stacks
        override this, call ``super().configure_perf(perf)``, and compile them.
        """
        self._fused_optimizer = bool(perf.fused_optimizer)
        if perf.compile:
            # Compile only the hot transformer stacks in-place so state_dict keys stay clean
            # (and perception_readout stays uncompiled so toggling return_attn avoids recompiles).
            self.predictor.transformer.compile(mode=perf.compile_mode)
            self.corrector.transformer.compile(mode=perf.compile_mode)
            self.proprio_readout.transformer.compile(mode=perf.compile_mode)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **kwargs) -> "KWMBase":
        """Build from the resolved ``model`` config (checked against ``cls.CONFIG_CLS``).

        Unknown keys raise ``ConfigKeyError`` and wrong types raise
        ``ValidationError`` rather than being silently ignored. ``kwargs`` go
        to ``__init__`` (e.g. a ready-made ``encoder``).
        """
        config = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(cls.CONFIG_CLS), dict(cfg)))
        return cls(config, **kwargs)

    # --------------------------------------------------------- observations
    def encode_obs(self, obs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """obs -> {"visual": (b, t, n_patches, visual_dim), "proprio": (b, t, proprio_dim)}.

        ``obs["visual"]`` may be images (5 dims: b, t, 3, H, W), which go
        through the frozen encoder, or already-encoded tokens (4 dims:
        b, t, P, 384), which are used as they are. Either way the result has
        exactly ``n_patches`` tokens per frame, or this raises. Proprio is
        passed through unchanged: R embeds it, and ``proprio_readout`` predicts it.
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

    def read_proprio(self , K: torch.Tensor) -> torch.Tensor:
        """Predict agent proprioception from knowledge states K (..., n_K, d_K) -> (..., proprio_dim)."""
        lead = K.shape[:-2]                                                   # leading axes, e.g. (B, T) or (B, n_chunks, h)
        pred = self.proprio_readout(K=K.flatten(0 , -3))                      # (N, proprio_dim)
        return pred.unflatten(0 , lead)                                       # (..., proprio_dim)

    # ---------------------------------------------- belief-planning adapter
    # The step-by-step predict/correct filter, for K-WM's belief planner and
    # rollout diagnostics. Each method returns a new belief and leaves the
    # caller's belief untouched.
    def _init_K(self , obs_t: Mapping[str, torch.Tensor] ,
                generator: torch.Generator | Sequence[torch.Generator] | None = None) -> torch.Tensor:
        """One encoded frame {"visual": (b, n_patches, visual_dim), "proprio": (b, proprio_dim)} -> K_0 (b, n_K, d_K).

        K starts as unlearned standard-normal draws projected onto ``K_norm``'s
        manifold so the tokens start distinct and on-scale (including under
        ``sphericalnorm``), and C corrects it ``init_belief_steps`` times on the
        same frame. There is no P step: nothing leads into the first frame.

        ``generator`` may be a single ``torch.Generator``, a sequence of ``b``
        per-example generators (giving identical K_0 per goal regardless of
        batch size, e.g. matching 1-goal ``viz`` against 50-goal ``plan``), or
        ``None`` to draw from the global RNG.
        """
        b = obs_t["visual"].shape[0]                                                    # batch size
        device , dtype = obs_t["visual"].device , obs_t["visual"].dtype
        if generator is None or isinstance(generator , torch.Generator):
            K = torch.randn(b , self.cfg.n_K , self.cfg.d_K , device=device ,
                            dtype=dtype , generator=generator)                          # random start, one draw per token
        else:                                                                           # one generator per batch element
            if len(generator) != b:
                raise ValueError(f"expected {b} generators for batch size {b}, got {len(generator)}")
            K = torch.cat([
                torch.randn(1 , self.cfg.n_K , self.cfg.d_K , device=device , dtype=dtype , generator=g)
                for g in generator
            ] , dim=0)
        K = self.corrector.norm(K)                                                      # start on K's manifold before pass 0
        for _ in range(self.cfg.init_belief_steps):                                     # each pass brings in more of the scene
            K , _ , _ = self.corrector(K=K , obs=obs_t)
        return K

    def init_belief(self , obs: Mapping[str, torch.Tensor] ,
                    generator: torch.Generator | Sequence[torch.Generator] | None = None) -> KWMBelief:
        """First frame (b, 1, ...) -> the belief K_0 (see ``_init_K``).

        Pass a single ``generator`` or a per-goal sequence of ``b`` generators
        to make K_0 reproducible per goal regardless of batch size (e.g.
        matching a 1-goal viz run against a 50-goal plan run).
        """
        return KWMBelief(K=self._init_K(self._encode_single_obs(obs) , generator=generator))

    def predict(self , belief: KWMBelief , action: torch.Tensor) -> KWMBelief:
        """P: K_t and one action chunk (b, model_action_dim) -> the predicted belief K_hat_{t+1}."""
        return KWMBelief(K=self.predictor(K=belief.K , a=action))

    def correct(self , belief: KWMBelief , obs: Mapping[str, torch.Tensor] , * ,
                record_diagnostics: bool = False , return_attn: bool = False) -> KWMBelief:
        """C: the prediction K_hat_{t+1} and the frame that followed (b, 1, ...) -> the corrected belief K_{t+1}.

        When ``record_diagnostics`` or ``return_attn`` is True, the returned
        belief's ``extras`` stores ``delta_K``, ``z_obs``, ``z_glob`` and
        ``attn`` (softmax weights if ``return_attn=True``, else None) for
        visualization and diagnostic suites. Both default to False for speed.
        """
        K , delta_K , z = self.corrector(K=belief.K , obs=self._encode_single_obs(obs) , return_attn=return_attn)
        if record_diagnostics or return_attn:                                           # expose innovation and readout for viz/diagnostics
            extras = {"delta_K": delta_K , "z_obs": z["z_obs"] , "z_glob": z["z_glob"] , "attn": z["attn"]}
            return KWMBelief(K=K , extras=extras)
        return KWMBelief(K=K)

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

    # ----------------------------------------------------------- filter loss
    def _run_filter_losses(
        self , batch: Mapping[str, Any]
    ) -> tuple[torch.Tensor , dict[str, torch.Tensor] , FilterRollout]:
        """Run the two-stage filter pass and compute all visual-grounding-agnostic losses.

        Stage 1 (closed loop): runs ``_init_K`` on frame 0, then ``P`` + ``C``
        across the window, computing ``L_prop``, ``L_dyn``, ``L_rep``, and
        ``L_var``.
        Stage 2 (open loop): picks chunk start states from ``K_closed``
        (detached when ``loss.detach_rollout_start`` is True; live into C and
        K_0 when False) and rolls ``P`` alone for ``loss.rollout_steps`` steps,
        computing ``L_roll_match`` and ``L_roll_prop``.

        The returned ``FilterRollout`` keeps the autograd graph intact on
        ``K_closed``, ``K_hat_closed``, and ``K_open`` (with ``K_open``'s start
        states detached only when ``loss.detach_rollout_start`` is True), so
        subclasses can attach their visual grounding losses directly to them.
        """
        obs = batch["obs"]
        action = batch["action"]                                     # (B, T, model_action_dim)
        B , T = action.shape[:2]                                     # batch size and frames per window
        w = self.cfg.loss                                            # concrete subclass loss config (inherits CoreLossConfig)
        rollout_steps = w.rollout_steps                              # steps per open-loop chunk (0 skips Stage 2)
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

        # L_prop: shared proprioception readout on every corrected state, K_0 included (in float32).
        L_prop = F.mse_loss(self.read_proprio(Ks).float() , obs["proprio"].float())

        # L_dyn and L_rep: one distance between P's prediction and C's noiseless
        # corrected mean norm(K_hat + delta_K), with the stop-gradient on opposite
        # sides (matching the analytic Gaussian KL: the KL compares means while the
        # noisy samples Ks flow forward through P, ProprioReadout, and visual heads).
        # Detach K_hats inside C's residual skip so L_rep never sends an opposing
        # skip-connection gradient back into P.
        tau = K_dist_tau(w.tau , self.cfg.K_norm , self.cfg.d_K)     # scaled by K_coord_scale^2 (1 / d_K under sphericalnorm)
        K_rep = self.corrector.norm(K_hats.detach() + delta_Ks)      # (B, T - 1, n_K, d_K): C's noiseless mean, skip detached from P
        d_dyn = self.token_dist(K_hats , K_rep.detach())             # (B, T - 1): trains P toward C's noiseless corrected mean
        d_rep = self.token_dist(K_hats.detach() , K_rep)             # (B, T - 1): prices C's correction (equal in value to d_dyn)
        L_dyn = d_dyn.clamp(min=tau).mean()                          # floor per step, then average, so quiet steps
        L_rep = d_rep.clamp(min=tau).mean()                          # do not switch off the gradient of busy ones

        # L_var: a floor on the across-batch spread of K and of the perception tokens.
        L_var = self.var_floor(Ks) + self.var_floor(z_obs)

        # ------------------------------------------- stage 2: open loop
        # P alone, as when planning: from each start state, roll rollout_steps
        # steps with the actions actually taken and no corrections. All chunks
        # are independent, so they are folded into the batch and rolled together.
        if rollout_steps > 0:
            start_index = torch.arange(start=0 , end=T - rollout_steps ,                    # (n_chunks,): last start + rollout_steps = T - 1
                                       step=w.rollout_stride , device=Ks.device)
            steps = torch.arange(start=1 , end=rollout_steps + 1 , device=Ks.device)        # (rollout_steps,): 1 .. rollout_steps
            target_index = start_index[: , None] + steps[None , :]                          # (n_chunks, rollout_steps): frame of each imagined state
            n_chunks = start_index.shape[0]

            K_start = Ks[: , start_index]                                                   # (B, n_chunks, n_K, d_K): closed-loop start states
            if w.detach_rollout_start:                                                      # detach starts so Stage 2 trains P only (else grads flow to C / K_0)
                K_start = K_start.detach()
            action_roll = action[: , target_index - 1]                                      # (B, n_chunks, rollout_steps, model_action_dim): a_s .. a_{s+h-1}
            K_roll = self.open_loop_rollout(K=K_start.flatten(0 , 1) ,                      # (B * n_chunks, n_K, d_K)
                                            action=action_roll.flatten(0 , 1))              # (B * n_chunks, rollout_steps, model_action_dim)
            K_roll = K_roll.unflatten(0 , (B , n_chunks))                                   # (B, n_chunks, rollout_steps, n_K, d_K)

            # L_roll_match: imagined states against C's noiseless corrected means at the same steps (frames 1..T-1).
            K_roll_target = K_rep[: , target_index - 1].detach()                            # (B, n_chunks, rollout_steps, n_K, d_K): detached, so C is not pulled toward P
            d_roll = self.token_dist(K_roll , K_roll_target)                                # (B, n_chunks, rollout_steps)
            L_roll_match = d_roll.clamp(min=tau).mean()

            # Gathered target observations at each open-loop step + shared L_roll_prop (in float32).
            obs_roll = self.extract_obs(obs=obs , at=target_index)                          # (B, n_chunks, rollout_steps, ...) for every modality
            L_roll_prop = F.mse_loss(self.read_proprio(K_roll).float() , obs_roll["proprio"].float())
        else:                                                                               # rollout_steps == 0: Stage 2 disabled
            K_roll = None
            target_index = None
            obs_roll = None
            L_roll_match = Ks.new_zeros(() , dtype=torch.float32)
            L_roll_prop = Ks.new_zeros(() , dtype=torch.float32)

        core_loss = (
            w.l_prop       * L_prop       +
            w.l_dyn        * L_dyn        +
            w.l_rep        * L_rep        +
            w.l_var        * L_var        +
            w.l_roll_match * L_roll_match +
            w.l_roll_prop  * L_roll_prop
        )

        components = {
            "L_prop"       : L_prop ,
            "L_dyn"        : L_dyn ,
            "L_rep"        : L_rep ,
            "L_var"        : L_var ,
            "L_roll_match" : L_roll_match ,
            "L_roll_prop"  : L_roll_prop ,
            # Diagnostics, logged only:
            "d_dyn"        : d_dyn.detach().mean() ,                          # K_hat-to-K distance before the tau floor
            "d_rep"        : d_rep.detach().mean() ,                          # the same distance (equal in value to d_dyn)
            "delta_K_norm" : delta_Ks.detach().float().norm(dim=-1).mean() ,  # mean size of C's correction per token
        }

        rollout = FilterRollout(
            obs=obs ,
            K_closed=Ks ,
            K_hat_closed=K_hats ,
            K_open=K_roll ,
            target_index=target_index ,
            obs_open=obs_roll ,
        )

        return core_loss , components , rollout

    @staticmethod
    def token_dist(a: torch.Tensor , b: torch.Tensor) -> torch.Tensor:
        """Mean squared distance between paired knowledge tokens: (..., n_K, d_K) twice -> (...).

        Averaged over the feature axis too (not summed), so the scale does not
        grow with d_K: about O(1) under rmsnorm and layernorm. Token i of one
        state is paired with token i of the other, which holds because P and C
        update tokens in place. Computed in float32 even for bf16 inputs.
        """
        return (a.float() - b.float()).pow(2).mean(dim=(-2 , -1))

    def var_floor(self , x: torch.Tensor) -> torch.Tensor:
        """Hinge on the across-batch standard deviation: x (B, ...) -> a scalar.

        For every position after the batch axis (time step, token, feature),
        the std over the batch is compared with ``loss.gamma_var`` scaled to
        ``K_norm``'s coordinate scale via ``K_var_gamma``; only the shortfall
        below it counts. A constant token, the start of collapse, costs the
        most. Returns 0 when ``B < 2`` (e.g. a trailing size-1 validation
        batch) instead of NaN. The scaled ``1e-4`` variance floor keeps the
        sqrt's gradient finite at zero variance without distorting small norms.
        Computed in float32: under bf16 autocast ``z_obs`` arrives in bf16, whose
        rounding is large next to a small shortfall ``gamma - std``.
        """
        if x.shape[0] < 2:                                           # variance across the batch is undefined for B < 2
            return x.new_zeros(() , dtype=torch.float32)
        x = x.float()                                                # z_obs is bf16 under autocast
        scale = K_coord_scale(self.cfg.K_norm , self.cfg.d_K)        # 1 for rmsnorm/layernorm, 1 / sqrt(d_K) for sphericalnorm
        gamma = K_var_gamma(self.cfg.loss.gamma_var , self.cfg.K_norm , self.cfg.d_K)
        std = (x.var(dim=0) + 1e-4 * (scale * scale)).sqrt()         # (...) std over the batch, per position
        return F.relu(gamma - std).mean()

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
        """One AdamW over every trainable parameter, with weight decay on linear/conv weights only.

        Biases, LayerNorm gains/biases, and learned query/modality parameters
        (``mod_emb``, ``glob_emb``, ``x_q_glob``, and subclass readout queries)
        receive ``weight_decay=0.0`` so norms and query vectors are not shrunk.
        The frozen encoder is excluded. kwm/train.py steps every optimizer in
        this list after each backward pass.
        """
        # Only projection/convolution weight matrices are decayed; biases, norms, and learned tokens stay at 0.
        decay_ids = {
            id(mod.weight)
            for mod in self.modules()
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d))
        }
        decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad:                                   # DINOv2's parameters have requires_grad=False (encoder.py)
                continue
            (decay if id(p) in decay_ids else no_decay).append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": self.cfg.weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return [torch.optim.AdamW(groups, lr=self.cfg.lr, fused=self._fused_optimizer)]

    def optimization_settings(self) -> dict[str, Any]:
        """Optional training-loop controls read by kwm/train.py: grad_clip, warmup_steps and lr_schedule."""
        return {
            "grad_clip"    : self.cfg.grad_clip ,
            "warmup_steps" : self.cfg.warmup_steps ,
            "lr_schedule"  : self.cfg.lr_schedule ,
        }
