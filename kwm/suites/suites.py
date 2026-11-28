"""Eval suites, chosen with ``suite=<name>``. Each returns a JSON-able dict of results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from kwm.data.datasets import build_loader
from kwm.diagnostics import metrics as M
from kwm.planning.costs import Goal
from kwm.registry import ENVS, SUITES, build


@dataclass
class DiagnosticsConfig:
    name: str = "diagnostics"
    split: str = "val"
    n_batches: int = 8
    batch_size: int = 16
    horizon: int = 10
    n_samples: int = 4


@SUITES.register("diagnostics", DiagnosticsConfig)
class DiagnosticsSuite:
    """Rollout error against horizon, collapse checks, sample and slot health, fold sensitivity."""

    def __init__(self, cfg: DiagnosticsConfig):
        self.cfg = cfg

    @torch.no_grad()
    def run(self, model, data_cfg, planner=None, losses=None, device="cpu") -> dict[str, Any]:
        c = self.cfg
        loader = build_loader(data_cfg, c.split, window=c.horizon, batch_size=c.batch_size, shuffle=False)
        sums: dict[str, list] = {}
        n = 0
        for i, batch in enumerate(loader):
            if i >= c.n_batches:
                break
            batch = batch.to(device)
            roll = M.rollout_error(model, batch, c.horizon, c.n_samples)
            for key, curve in roll.items():
                acc = sums.setdefault(f"rollout/{key}", [0.0] * len(curve))
                sums[f"rollout/{key}"] = [a + v for a, v in zip(acc, curve)]
            belief = model.init_belief(batch.obs_at(0))
            fs = M.fold_sensitivity(model, belief)
            if fs is not None:
                sums["fold_sensitivity"] = [sums.get("fold_sensitivity", [0.0])[0] + fs]
            sums["k/effective_rank"] = [sums.get("k/effective_rank", [0.0])[0] + M.effective_rank(belief.k)]
            if losses is not None:
                out = model.loss(batch, losses)
                for key, v in out.terms.items():
                    sums[f"loss/{key}"] = [sums.get(f"loss/{key}", [0.0])[0] + v.item()]
            n += 1
        if n == 0:
            raise RuntimeError("diagnostics suite saw no batches")
        avg = {k: [v / n for v in vals] for k, vals in sums.items()}
        return {k: (v[0] if len(v) == 1 and not k.startswith("rollout/") else v) for k, v in avg.items()} | {"n_batches": n}


@dataclass
class PlanSuiteConfig:
    name: str = "plan"
    env: Any = field(default_factory=lambda: {"name": "pusht"})
    n_goals: int = 50                # DINO-WM's n_evals
    seed: int = 99                   # DINO-WM's goal seed
    max_replans: int = 4             # proposed cap (100 env steps); still to be decided
    chunks_per_replan: int = 5       # DINO-WM executes the whole 5-chunk plan before replanning

    def __post_init__(self):
        self.env = ENVS.parse(self.env)


@SUITES.register("plan", PlanSuiteConfig)
class PlanSuite:
    """Receding-horizon MPC to each goal; success counted at any replan, as in DINO-WM's code."""

    def __init__(self, cfg: PlanSuiteConfig):
        self.cfg = cfg

    @torch.no_grad()
    def run(self, model, data_cfg=None, planner=None, losses=None, device="cpu") -> dict[str, Any]:
        if planner is None:
            raise ValueError("plan suite needs a planner")
        c = self.cfg
        env = build(ENVS, c.env)
        gen = torch.Generator().manual_seed(c.seed)
        episodes = []
        for gi in range(c.n_goals):
            ep = env.reset(gi)
            to_dev = lambda o: {m: x.to(device) for m, x in o.items()}
            goal = Goal(tokens=model.target(to_dev(ep.goal_obs)), proprio=ep.goal_proprio[None].to(device))
            belief = model.init_belief(to_dev(ep.obs))
            plan: Optional[torch.Tensor] = None
            success, state = 0.0, ep.state
            for _ in range(c.max_replans):
                plan = planner.plan(model, belief, goal, prev_plan=plan, generator=gen)
                for h in range(min(c.chunks_per_replan, plan.shape[0])):
                    action = plan[h]
                    obs, state = env.step(action)
                    belief = model.correct(model.predict(belief, action[None]), to_dev(obs))
                result = env.evaluate(state, ep.goal_state)
                success = max(success, result["success"])
                if success:
                    break
                plan = plan[c.chunks_per_replan:] if plan.shape[0] > c.chunks_per_replan else None
            result = env.evaluate(state, ep.goal_state)
            episodes.append({"goal": gi, "success": success, "state_dist": result["state_dist"]})
        n = len(episodes)
        return {
            "success_rate": sum(e["success"] for e in episodes) / n,
            "state_dist": sum(e["state_dist"] for e in episodes) / n,
            "n_goals": n,
            "episodes": episodes,
        }
