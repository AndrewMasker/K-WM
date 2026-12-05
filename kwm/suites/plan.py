"""The plan suite (``suite=plan``): DINO-WM's Push-T planning protocol (see docs/subsystems/dino_wm_baseline.md).

    python -m kwm.eval suite=plan model.checkpoint=checkpoints/pusht/model_latest.pth

kwm/registry.py calls ``run`` for ``suite=plan``. The helpers it uses, which
the viz suite shares, are in kwm/suites/common.py.

It reproduces DINO-WM's protocol step by step
(gaoyuezhou/dino_wm@0a9492f, plan.py: PlanWorkspace, planning/evaluator.py):

1. **Goals.** Seed everything with 99. For each of 50 goals, pick a random
   validation episode and a random offset with Python's ``random`` in the same
   order DINO-WM does, so the goal set is the same one the paper used. Take the
   state at that offset and the next 5 x 5 = 25 dataset actions.
2. **Start and goal frames.** Replay those 25 actions in the simulator from
   that state. The first rendered frame is the start, the last is the goal
   image and the last state is the goal state. The goal is therefore
   reachable in 25 env steps.
3. **Plan and score.**
   - ``open_loop``: one CEM plan of 5 model steps, executed in full; success is
     judged on the final state. Paper: 0.86 (Table 8).
   - ``mpc``: replan from the latest frame after every 5 model steps, judging
     success after each replan, sticky. DINO-WM has no replan cap
     (paper: 0.90); ``max_replans`` sets one.

Every execution replays all actions so far from the episode's start state, as
DINO-WM's evaluator does, so the simulator sees exactly the same sequence.

For every goal and mode the suite saves the episode as an ``.npz``
(kwm/suites/episodes.py) and, unless ``suite.visualize`` is false, the viz
suite's ``.mp4`` and ``.png`` of it (kwm/suites/viz.py), all in the folder
beside the results JSON.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from kwm.progress import fmt_time, log, stage
from kwm.suites.common import GoalSet, ReplayFromStart, cem_config, out_stem, run_mode, save_episodes, setup_goals
from kwm.suites.viz import write_goal_media


def run(cfg, model, device: torch.device) -> dict[str, Any]:
    """Run DINO-WM's Push-T planning eval. ``cfg`` is the whole eval config.

    Returns {"n_goals", "seed", "planner", and per mode ("open_loop", "mpc")
    a summary with success_rate, mean_state_dist, per-goal lists and seconds}.
    kwm/eval.py writes it to a JSON file.
    """
    s, p = cfg.suite, cfg.planner                           # configs/suite/plan.yaml and configs/planner/{dino_wm_cem,belief_cem}.yaml
    valid = ("open_loop", "mpc")
    bad = [m for m in s.modes if m not in valid]
    if bad:                                                 # fail loudly on typos like suite.modes=[openloop]
        raise ValueError(f"unknown planning mode(s) {bad}; expected a subset of {list(valid)}")
    if int(s.n_goals) < 1:                                  # must evaluate at least one goal
        raise ValueError(f"suite.n_goals must be >= 1, got {s.n_goals}")
    if s.max_replans is not None and int(s.max_replans) < 1:  # 0 replans would skip execution and leave runner.states None
        raise ValueError(f"suite.max_replans must be >= 1 or null, got {s.max_replans}")
    if int(s.chunks_per_replan) < 1:                        # each replan must execute at least one chunk
        raise ValueError(f"suite.chunks_per_replan must be >= 1, got {s.chunks_per_replan}")
    cem = cem_config(p, model)                              # checks the planner and model contract before the slow setup
    if "mpc" in s.modes and int(s.chunks_per_replan) > cem.horizon:
        raise ValueError(f"suite.chunks_per_replan ({s.chunks_per_replan}) must be <= planner.horizon ({cem.horizon})")
    if getattr(model, "encoder", None) is None:             # simulator always produces raw RGB frames
        raise ValueError("suite=plan requires an image encoder (model.encoder is None); "
                         "re-run with model.load_encoder=true")
    g = setup_goals(cfg, model, device, s.n_goals)          # steps 1 and 2: 50 goals, replayed
    model.eval()                                            # no dropout while planning
    folder = out_stem(cfg)                                  # one .npz per goal and mode goes in here
    results: dict[str, Any] = {"n_goals": s.n_goals, "seed": s.seed,
                               "planner": OmegaConf.to_container(p, resolve=True),
                               "episodes_dir": str(folder)}  # filled in per mode below

    # Step 3, once per mode, in a fixed order.
    for mode in valid:
        if mode not in s.modes:
            continue
        t0 = time.time()                                    # wall-clock timing for this mode
        runner, m = run_mode(mode, cfg, model, g, cem, device)
        res = _summary(m, time.time() - t0)                 # success rate, mean distance, per-goal lists, time
        with stage(f"[plan] saving {s.n_goals} {mode} episodes to {folder}"):
            save_episodes(folder, cfg, g, runner, m, mode, range(s.n_goals), model.cfg.frameskip)
        if s.visualize:
            _write_media(folder, g, runner, m, mode, s, model.cfg.frameskip)
        if mode == "mpc":
            res["replans"] = m["replans"]                   # how many replans ran in total
            # JSON has no inf: None = never succeeded
            res["replans_to_success"] = [None if np.isinf(r) else int(r) for r in m["replans_to_success"]]
        results[mode] = res
        extra = f" after {m['replans']} replans" if mode == "mpc" else ""
        log(f"[plan] {mode} success {res['success_rate']:.3f}{extra}, in {fmt_time(res['seconds'])}")
    return results


run.requires_encoder = True                                 # simulator produces raw RGB images (read by kwm/eval.py)


def _write_media(folder: Path, g: GoalSet, runner: ReplayFromStart, m: dict[str, Any], mode: str, s,
                 frameskip: int) -> None:
    """Write the viz suite's mp4 and PNG for every goal of this mode, beside its .npz episode."""
    frames = runner.last_obs["visual"]                       # (B, T + 1, 224, 224, 3): start, then every env step
    goals = g.obs["visual"][:, -1]                           # (B, 224, 224, 3) uint8: the goal images
    with stage(f"[plan] writing {len(frames)} {mode} videos and summary images ({frames.shape[1]} frames each)"):
        for j in range(len(frames)):                         # batch element j is goal j of the plan suite
            write_goal_media(folder, j, mode, frames[j], goals[j], bool(m["success"][j]),
                             float(m["state_dist"][j]), s, frameskip)


def _summary(metrics: dict[str, np.ndarray], seconds: float) -> dict[str, Any]:
    """Per-goal metrics -> JSON-friendly summary (plain floats and lists, no NumPy types)."""
    return {
        "success_rate": float(np.mean(metrics["success"])),        # the primary metric
        "mean_state_dist": float(np.mean(metrics["state_dist"])),  # the secondary metric
        "success": [bool(x) for x in metrics["success"]],          # per goal
        "state_dist": [float(x) for x in metrics["state_dist"]],   # per goal
        "seconds": seconds,                                        # wall-clock time of the mode
    }
