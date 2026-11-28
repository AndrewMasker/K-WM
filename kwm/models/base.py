"""The one interface every world model implements.

Training, planning and diagnostics only call these methods, so K-WM, the DINO-WM
baseline and any ablation are interchangeable from a config. The calls follow a
Bayes filter:

    belief = model.init_belief(obs_0)                 # first correction
    belief = model.predict(belief, action)            # predict step, no observation
    belief = model.correct(belief, obs_next)          # update step with the observation
    tokens = model.decode(belief, patch_idx)          # D(K) in the grounding-target space

``predict`` alone is an imagined step: K-WM folds a sample drawn from P's own
probabilities. ``correct`` replaces that with a sample from C's probabilities.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch
from torch import Tensor, nn

from kwm.types import Batch, Belief, LossOutput, Obs, StepNoise


class WorldModel(nn.Module, ABC):
    #: Modality the planner's cost and the decoder target use by default.
    primary_modality: str = "image"

    # ---- filter steps ------------------------------------------------------
    @abstractmethod
    def init_belief(self, obs: Obs, noise: Optional[StepNoise] = None) -> Belief:
        """Belief after the first observation O_0."""

    @abstractmethod
    def predict(self, belief: Belief, action: Tensor, noise: Optional[StepNoise] = None) -> Belief:
        """Imagined step from a candidate action chunk (B, chunk, d_a); never sees an observation."""

    @abstractmethod
    def correct(self, belief: Belief, obs: Obs, noise: Optional[StepNoise] = None) -> Belief:
        """Correct a ``predict`` result with the observation that followed the executed action."""

    @abstractmethod
    def decode(self, belief: Belief, patch_idx: Optional[Tensor] = None,
               modality: Optional[str] = None) -> Tensor:
        """Predicted observation tokens (B, M, p) in target space; all tokens when patch_idx is None."""

    @abstractmethod
    def loss(self, batch: Batch, losses) -> LossOutput:
        """Run the model over a training window and return the weighted loss and its terms."""

    # ---- optional, with defaults ------------------------------------------
    def target(self, obs: Obs, patch_idx: Optional[Tensor] = None,
               modality: Optional[str] = None) -> Tensor:
        """Observation tokens mapped into the space ``decode`` predicts in (B, M, p)."""
        x = obs[modality or self.primary_modality]
        return x if patch_idx is None else _gather_tokens(x, patch_idx)

    def proprio(self, belief: Belief) -> Optional[Tensor]:
        """Predicted agent state (B, p), if the model has a proprioception head."""
        return None

    def draw_noise(self, batch_size: int, generator: Optional[torch.Generator] = None) -> Optional[StepNoise]:
        """Random numbers for one step. Deterministic models return None."""
        return None

    def resample(self, belief: Belief, noise: Optional[StepNoise] = None) -> Belief:
        """Draw another world from the same belief. Deterministic models return it unchanged."""
        return belief

    def imagine(self, belief: Belief, actions: Tensor,
                noises: Optional[list[Optional[StepNoise]]] = None) -> list[Belief]:
        """Open-loop rollout over actions (B, H, chunk, d_a). Returns H beliefs."""
        out = []
        for h in range(actions.shape[1]):
            belief = self.predict(belief, actions[:, h], None if noises is None else noises[h])
            out.append(belief)
        return out

    @property
    def action_chunk(self) -> int:
        return self.cfg.action_chunk

    @property
    def action_dim(self) -> int:
        return self.cfg.action_dim

    @property
    def device(self) -> torch.device:
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")


def _gather_tokens(x: Tensor, idx: Tensor) -> Tensor:
    """x (B, N, p), idx (B, M) -> (B, M, p)."""
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
