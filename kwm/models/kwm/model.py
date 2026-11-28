"""K-WM: P predicts, C corrects, F folds (docs/method_overview.md)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from torch import Tensor, nn

from kwm.data.spec import ModalitySpec
from kwm.data.targets import TargetConfig, TargetTransform
from kwm.models.base import WorldModel, _gather_tokens
from kwm.models.kwm.corrector import Corrector
from kwm.models.kwm.decoder import ObsDecoder
from kwm.models.kwm.folder import Folder
from kwm.models.kwm.predictor import Predictor
import kwm.modules.norms  # noqa: F401  (registers the norms KWMConfig checks)
from kwm.modules.heads import ReadoutHead
from kwm.modules.sampling import sample_onehot
from kwm.registry import MODELS, NORMS, build
from kwm.types import Batch, Belief, LossOutput, Obs, StepNoise


@dataclass
class KWMConfig:
    name: str = "kwm"
    # Sizes (overview defaults; all tunable)
    d: int = 256
    n_k: int = 64
    n_s: int = 16
    n_groups: int = 8
    n_options: int = 16
    n_heads: int = 4
    p_layers: int = 1
    slot_iters: int = 3
    first_step_slots: Optional[int] = None   # draw more slots on O_0; None = n_s
    # Sampling
    uniform_mix: float = 0.01
    # Stability
    input_noise: float = 0.0                 # std of noise added to K before P, training only
    norm: Any = field(default_factory=lambda: {"name": "simnorm"})
    # Open design questions exposed as switches
    correct_uses_action: bool = False
    # Inputs (interpolated from the data config)
    modalities: dict[str, ModalitySpec] = field(default_factory=lambda: {"image": ModalitySpec()})
    action_dim: int = 2
    action_chunk: int = 5
    proprio_dim: int = 2
    # Grounding target and which patches L_rec sees each step
    target: TargetConfig = field(default_factory=TargetConfig)
    decode_patches: Optional[int] = None     # M per step; None decodes every token
    change_fraction: float = 0.5             # share of M chosen by change since the last frame

    def __post_init__(self):
        self.norm = NORMS.parse(self.norm)   # fail fast on a bad norm config


@MODELS.register("kwm", KWMConfig)
class KWM(WorldModel):
    def __init__(self, cfg: KWMConfig):
        super().__init__()
        self.cfg = cfg
        self.primary_modality = next(iter(cfg.modalities))
        d = cfg.d
        self.k_mu = nn.Parameter(torch.zeros(1, 1, d))        # learned Gaussian for K_0
        self.k_log_sigma = nn.Parameter(torch.zeros(1, 1, d))
        self.P = Predictor(cfg, build(NORMS, cfg.norm, dim=d))
        self.C = Corrector(cfg)
        self.F = Folder(cfg, build(NORMS, cfg.norm, dim=d))
        self.targets = nn.ModuleDict({m: TargetTransform(cfg.target, s.dim) for m, s in cfg.modalities.items()})
        self.D = ObsDecoder(cfg, {m: t.out_dim for m, t in self.targets.items()})
        self.proprio_head = ReadoutHead(d, cfg.n_heads, cfg.proprio_dim)

    # ---- noise -------------------------------------------------------------
    def draw_noise(self, batch_size: int, generator: Optional[torch.Generator] = None,
                   n_s: Optional[int] = None) -> StepNoise:
        c, dev = self.cfg, self.device
        n_s = n_s or c.n_s
        gdev = generator.device if generator is not None else dev   # draw where the generator lives
        return StepNoise(
            eps=torch.randn(batch_size, n_s, c.d, generator=generator, device=gdev).to(dev),
            uniform=torch.rand(batch_size, n_s, c.n_groups, c.n_options, generator=generator, device=gdev).to(dev),
        )

    def initial_tokens(self, batch_size: int, generator: Optional[torch.Generator] = None) -> Tensor:
        z = torch.randn(batch_size, self.cfg.n_k, self.cfg.d, generator=generator, device=self.device)
        return self.k_mu + self.k_log_sigma.exp() * z

    # ---- filter steps ------------------------------------------------------
    def _prior(self, k: Tensor, action: Optional[Tensor], noise: StepNoise) -> tuple[Tensor, Tensor, Tensor]:
        if self.training and self.cfg.input_noise > 0:
            k = k + self.cfg.input_noise * torch.randn_like(k)
        return self.P(k, action, noise.eps)

    def init_belief(self, obs: Obs, noise: Optional[StepNoise] = None) -> Belief:
        b = next(iter(obs.values())).shape[0]
        noise = noise or self.draw_noise(b, n_s=self.cfg.first_step_slots)
        k_hat, slots, pi_hat = self._prior(self.initial_tokens(b), None, noise)
        prior = Belief(k=k_hat, k_hat=k_hat, slots=slots, pi=pi_hat, pi_hat=pi_hat)
        return self.correct(prior, obs, noise)

    def predict(self, belief: Belief, action: Tensor, noise: Optional[StepNoise] = None) -> Belief:
        noise = noise or self.draw_noise(belief.batch_size)
        k_hat, slots, pi_hat = self._prior(belief.k, action, noise)
        k = self.F(k_hat, slots, sample_onehot(pi_hat, noise.uniform))
        return Belief(k=k, k_hat=k_hat, slots=slots, pi=pi_hat, pi_hat=pi_hat)

    def correct(self, belief: Belief, obs: Obs, noise: Optional[StepNoise] = None,
                action: Optional[Tensor] = None) -> Belief:
        if belief.k_hat is None or belief.slots is None:
            raise ValueError("correct() needs the K_hat and slots of a predict() result")
        n_s = belief.slots.shape[1]
        uniform = noise.uniform if noise is not None else None
        if uniform is None or uniform.shape[1] != n_s:
            uniform = torch.rand(belief.batch_size, n_s, self.cfg.n_groups, self.cfg.n_options, device=self.device)
        pi, aux = self.C(belief.k_hat, belief.slots, obs, action)
        k = self.F(belief.k_hat, belief.slots, sample_onehot(pi, uniform))
        return Belief(k=k, k_hat=belief.k_hat, slots=belief.slots, pi=pi, pi_hat=belief.pi_hat, extras=aux)

    def resample(self, belief: Belief, noise: Optional[StepNoise] = None) -> Belief:
        """Another world from (K_hat, Q, pi): fold a fresh sample from pi into the same K_hat."""
        uniform = noise.uniform if noise is not None else torch.rand_like(belief.pi)
        k = self.F(belief.k_hat, belief.slots, sample_onehot(belief.pi, uniform))
        return dataclasses.replace(belief, k=k)

    # ---- readouts ----------------------------------------------------------
    def decode(self, belief: Belief, patch_idx: Optional[Tensor] = None,
               modality: Optional[str] = None) -> Tensor:
        return self.D(belief.k, modality or self.primary_modality, patch_idx)

    def target(self, obs: Obs, patch_idx: Optional[Tensor] = None,
               modality: Optional[str] = None) -> Tensor:
        m = modality or self.primary_modality
        x = self.targets[m](obs[m])
        return x if patch_idx is None else _gather_tokens(x, patch_idx)

    def proprio(self, belief: Belief) -> Tensor:
        return self.proprio_head(belief.k)

    # ---- training ----------------------------------------------------------
    def select_patches(self, prev: Optional[Tensor], nxt: Tensor) -> Optional[Tensor]:
        """M patch indices per element: change_fraction by change since the last frame, the rest at random."""
        m = self.cfg.decode_patches
        b, n = nxt.shape[:2]
        if m is None or m >= n:
            return None
        scores = torch.rand(b, n, device=nxt.device)
        n_change = 0 if prev is None else int(round(m * self.cfg.change_fraction))
        if n_change:
            change = (nxt - prev).norm(dim=-1)
            top = change.topk(n_change, dim=1).indices
            scores.scatter_(1, top, 2.0)          # always kept
        return scores.topk(m, dim=1).indices

    def loss(self, batch: Batch, losses) -> LossOutput:
        """One training window: correct on O_0, then predict, correct and fold for each action."""
        m = self.primary_modality
        recs: dict[str, list[Tensor]] = {k: [] for k in
            ("decoded", "target", "pi", "pi_hat", "z", "k", "proprio_pred", "proprio_target", "readout_attn")}

        def record(belief: Belief, t: int) -> None:
            obs = batch.obs_at(t)
            prev = batch.obs[m][:, t - 1] if t > 0 else None
            idx = self.select_patches(prev, obs[m])
            recs["decoded"].append(self.decode(belief, idx))
            recs["target"].append(self.target(obs, idx))
            recs["pi"].append(belief.pi)
            recs["pi_hat"].append(belief.pi_hat)
            recs["z"].append(belief.extras["z"])
            recs["readout_attn"].append(belief.extras["readout_attn"])
            recs["k"].append(belief.k)
            recs["proprio_pred"].append(self.proprio(belief))
            if batch.proprio is not None:
                recs["proprio_target"].append(batch.proprio[:, t])

        belief = self.init_belief(batch.obs_at(0))
        record(belief, 0)
        for t in range(batch.window):
            noise = self.draw_noise(batch.batch_size)
            k_hat, slots, pi_hat = self._prior(belief.k, batch.actions[:, t], noise)
            prior = Belief(k=k_hat, k_hat=k_hat, slots=slots, pi=pi_hat, pi_hat=pi_hat)
            belief = self.correct(prior, batch.obs_at(t + 1), noise)
            record(belief, t + 1)

        # The first step may draw more slots than later ones, so slot-shaped
        # records are kept as per-step lists when their sizes differ.
        stacked: dict[str, Any] = {}
        for key, vals in recs.items():
            if not vals:
                continue
            same = all(v.shape == vals[0].shape for v in vals)
            stacked[key] = torch.stack(vals, dim=1) if same else vals
        return losses(stacked, model=self, batch=batch)
