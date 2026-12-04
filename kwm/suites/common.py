"""Helpers the plan and viz suites share: goal sampling, unit conversions, replay, CEM runs and saving.

The protocol these helpers implement, steps 1 to 3, is described in
kwm/suites/plan.py; the viz suite (kwm/suites/viz.py) runs the same steps for
one goal. This module defines no suite of its own.

Units at each boundary (the most common source of bugs here)::

    dataset actions     normalized, (n, 25, 2)        from PushTTrajectories
      denormalize_actions -> env units (pixels / 100)  what PushTEnv.step takes
    env observations    {"visual": (n, 224, 224, 3) uint8, "proprio": (n, 4) raw}
      model_obs          -> {"visual": (n, 1, 3, 224, 224) in [-1, 1], "proprio": (n, 1, 4) z-scored}
    CEM plans           normalized, (n, 5, 10)
      denormalize_actions -> (n, 25, 2) env units
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from omegaconf import OmegaConf

from kwm.data.datasets import PushTTrajectories
from kwm.envs.base import BatchEnv, make_env
from kwm.data.pusht import PUSHT_STATS, preprocess_frames
from kwm.models.dino_wm.planning import CEMConfig, plan_cem, plan_mpc
from kwm.planning import BeliefCEMConfig, plan_belief_cem, plan_belief_mpc
from kwm.progress import Progress, log, stage
from kwm.suites.episodes import env_settings, save_episode


# ----------------------------------------------------------------- goals


def sample_goal_segments(trajs: PushTTrajectories, n_goals: int, traj_len: int, frameskip: int, goal_h: int):
    """plan.py: sample_traj_segment_from_dset. Uses Python's global ``random``; seed it first.

    Returns start states (n, 7) in board units and the normalized dataset
    actions (n, goal_h * frameskip, 2) between start and goal.
    """
    if max(trajs.seq_lengths) < traj_len:                     # otherwise the loop below would never end
        raise ValueError("no validation episode is long enough for the goal horizon")
    states, actions = [], []                                  # one entry per goal
    # The order of random calls (episode, then offset, per goal) must match
    # DINO-WM's exactly, or a different goal set comes out of seed 99.
    for _ in range(n_goals):
        max_offset = -1                                       # forces at least one draw
        while max_offset < 0:                                 # resample episodes that are too short
            traj_id = random.randint(0, len(trajs) - 1)       # a random validation episode (inclusive bounds)
            # Latest start that still fits 26 steps; negative if too short
            max_offset = trajs.seq_lengths[traj_id] - traj_len
        offset = random.randint(0, max_offset)                # inclusive at both ends
        states.append(trajs.states[traj_id, offset].numpy())  # (7,) raw board units
        actions.append(trajs.actions[traj_id, offset : offset + frameskip * goal_h])  # (25, 2) normalized
    return np.stack(states), torch.stack(actions)


# --------------------------------------------------------- units helpers


def denormalize_actions(actions: torch.Tensor, frameskip: int) -> np.ndarray:
    """Model actions (B, T, frameskip * 2) -> env actions (B, T * frameskip, 2), dataset units."""
    b, t, _ = actions.shape  # batch, model steps, 10
    # Unchunk: each 10-dim model action is 5 consecutive 2-dim env actions.
    a = actions.detach().cpu().reshape(b, t * frameskip, -1)
    # Undo the z-score; the /100 is undone later by the env itself (action_scale).
    return (a * PUSHT_STATS["action_std"] + PUSHT_STATS["action_mean"]).numpy()


def model_obs(env_obs: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """Env obs {"visual": (B, H, W, 3) uint8, "proprio": (B, D)} -> one-frame model obs."""
    proprio = torch.as_tensor(env_obs["proprio"], dtype=torch.float32)              # (B, 4) or (B, 2) raw board units
    d = proprio.shape[-1]                                                           # 4 with velocity, 2 without
    proprio = (proprio - PUSHT_STATS["proprio_mean"][:d]) / PUSHT_STATS["proprio_std"][:d]  # same z-score as the dataset
    visual = preprocess_frames(torch.as_tensor(env_obs["visual"]))                  # (B, 3, 224, 224) in [-1, 1]
    # [:, None] adds the time axis the model expects: one frame, t = 1.
    return {"visual": visual[:, None].to(device), "proprio": proprio[:, None].to(device)}


def model_obs_seq(env_obs: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """Env obs sequence {"visual": (B, T, H, W, 3) uint8, "proprio": (B, T, D)} -> T-frame model obs."""
    proprio = torch.as_tensor(env_obs["proprio"], dtype=torch.float32)              # (B, T, 4) or (B, T, 2) raw board units
    d = proprio.shape[-1]                                                           # 4 with velocity, 2 without
    proprio = (proprio - PUSHT_STATS["proprio_mean"][:d]) / PUSHT_STATS["proprio_std"][:d]  # same z-score as the dataset
    visual = preprocess_frames(torch.as_tensor(env_obs["visual"]))                  # (B, T, 3, 224, 224) in [-1, 1]
    return {"visual": visual.to(device), "proprio": proprio.to(device)}


class ReplayFromStart:
    """The MPC loop's view of the env: execute appends actions and replays all of them from the start.

    Implements both DINO-WM's ``PlanningEnv`` (kwm/models/dino_wm/planning.py)
    via ``execute`` and K-WM's ``BeliefPlanningEnv`` (kwm/planning/belief_cem.py)
    via ``execute_steps``. ``actions`` holds every env action executed so far,
    (B, T_so_far, 2) in env units; ``cur_states`` is each episode's latest state.
    """

    def __init__(self, env: BatchEnv, seeds, init_states, goal_states, frameskip, device):
        """Args: the batch env, per-episode seeds, start states (B, 7), goal states (B, 7), frameskip and the model's device."""
        # Fixed for the whole episode
        self.env, self.seeds, self.init_states, self.goal_states = env, seeds, init_states, goal_states
        self.frameskip, self.device = frameskip, device           # for unit conversion and model inputs
        self.actions = np.zeros((env.n, 0, 2), dtype=np.float32)  # nothing executed yet
        self.cur_states = init_states                             # (B, 7): where each episode is now
        # The last replay's raw env obs {key: (B, T_so_far + 1, ...)} and states
        # (B, T_so_far + 1, 7). Every execute replays from the start, so these
        # always cover the whole episode so far; the viz suite reads the frames
        # and the saved episodes the states. None until the first execute.
        self.last_obs: dict[str, np.ndarray] | None = None
        self.states: np.ndarray | None = None
        self.chunk_starts: list[int] = []  # env step at which each execute's actions begin (one per replan)

    def _append_and_replay(self, actions: torch.Tensor) -> tuple[int, dict[str, np.ndarray]]:
        """Append (B, t, 10) normalized model actions, replay from start, and return (chunk_start, obs)."""
        t0 = self.actions.shape[1]                                # where this chunk starts, in env steps
        self.chunk_starts.append(t0)
        # Append along time: (B, T_so_far + frameskip * t, 2)
        self.actions = np.concatenate([self.actions, denormalize_actions(actions, self.frameskip)], axis=1)
        # Replay everything from the start, as DINO-WM does
        obs, states = self.env.rollout(self.seeds, self.init_states, self.actions)
        self.cur_states = states[:, -1]                           # the state after the last action
        self.last_obs, self.states = obs, states                  # the whole episode so far, for viz and saved episodes
        return t0, obs

    def execute(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Append (B, t, 10) normalized model actions and replay everything from the start states.

        Returns the latest frame as a one-frame model observation (for DINO-WM's ``PlanningEnv``).
        """
        _, obs = self._append_and_replay(actions)
        # Only the last frame matters to DINO-WM's planner: {k: (B, ...)} -> model obs.
        return model_obs({k: v[:, -1] for k, v in obs.items()}, self.device)

    def execute_steps(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Append (B, t, 10) normalized model actions, replay from start, and return all t model-step frames.

        Returns {"visual": (B, t, 3, 224, 224), "proprio": (B, t, D)} where
        frame j is the board after executing chunk j (env step ``t0 + (j + 1) * frameskip``),
        so ``plan_belief_mpc`` can predict and correct at every executed chunk.
        """
        t0, obs = self._append_and_replay(actions)
        step_idx = [t0 + (j + 1) * self.frameskip for j in range(actions.shape[1])]
        return model_obs_seq({k: v[:, step_idx] for k, v in obs.items()}, self.device)

    def success(self) -> np.ndarray:
        """(B,) bool: does each episode's current state pass the success test?"""
        return self.env.eval_state(self.goal_states, self.cur_states)["success"]

    def early_stop(self, mu: torch.Tensor) -> bool:
        """DINO-WM's simulator check: would the current CEM mean solve every episode from here?

        Uses ground truth during planning, which is why it is off by default
        (``suite.sim_early_stop``). Runs the plan from ``cur_states`` without
        changing them.
        """
        # Try the plan in the simulator
        _, states = self.env.rollout(self.seeds, self.cur_states, denormalize_actions(mu, self.frameskip))
        return bool(self.env.eval_state(self.goal_states, states[:, -1])["success"].all())


# ----------------------------------------------------------- shared setup


@dataclass
class GoalSet:
    """Steps 1 and 2 of the protocol (kwm/suites/plan.py), done: the episodes to plan in and their goals.

    B is the number of goals kept. ``obs`` is the raw env obs of the replayed
    dataset segment, {"visual": (B, 26, 224, 224, 3) uint8, "proprio": (B, 26, 4)};
    frame 0 is the start and frame -1 the goal image.
    """

    env: BatchEnv            # one board per goal
    seeds: list[int]         # per-episode env seeds, (B,)
    goal_indices: list[int]  # canonical plan-suite indices kept, (B,) (for per-goal RNG seeding)
    init_states: np.ndarray  # (B, 7) start states, board units
    goal_states: np.ndarray  # (B, 7) what the success test compares against
    goal_actions: np.ndarray # (B, 25, 2) env units: the dataset actions from start to goal
    obs: dict[str, np.ndarray]       # raw env obs of the replayed segment, see above
    obs_0: dict[str, torch.Tensor]   # start frame as a one-frame model obs
    obs_g: dict[str, torch.Tensor]   # goal frame as a one-frame model obs


def setup_goals(cfg, model, device: torch.device, n: int, keep: Sequence[int] | None = None) -> GoalSet:
    """Seed, sample ``n`` goals as DINO-WM does, replay them, and keep the goals at indices ``keep``.

    Sampling always draws goals 0..n-1 in order, so goal i is the same goal
    whatever n is (as long as n > i): ``keep=[i]`` with ``n=i + 1`` gives
    exactly goal i of the plan suite's 50. ``keep=None`` keeps all n.
    """
    s = cfg.suite                                           # configs/suite/plan.yaml (or viz.yaml)
    frameskip = model.cfg.frameskip                         # 5 env steps per model step
    goal_h = s.env.goal_horizon                             # 5 model steps between start and goal

    # DINO-WM's utils.seed(99): python, numpy and torch.
    random.seed(s.seed)
    np.random.seed(s.seed)                                  # NumPy
    torch.manual_seed(s.seed)                               # torch: CEM's noise

    tag = f"[{s.name}]"                                     # prefix of every console line
    # Step 1: pick n (start state, 25 actions) segments from the validation split.
    with stage(f"{tag} loading the validation split from {Path(cfg.data.root) / 'val'}"):
        val = PushTTrajectories(Path(cfg.data.root) / "val", with_velocity=s.env.with_velocity)
    # traj_len = 26: a start frame plus 25 env steps after it must fit in the episode.
    init_states, data_actions = sample_goal_segments(val, n, frameskip * goal_h + 1, frameskip, goal_h)
    seeds = [s.seed * i + 1 for i in range(n)]              # plan.py:132
    keep = list(range(n)) if keep is None else list(keep)   # which goals to plan
    init_states, data_actions = init_states[keep], data_actions[keep]
    seeds = [seeds[i] for i in keep]
    b = len(keep)                                           # B, goals kept
    log(f"{tag} sampled {n} goal(s) with seed {s.seed} from {len(val)} validation episodes; planning "
        + (f"goal {keep[0]}" if b == 1 else f"{b} goals"))

    # Step 2: replay them in the simulator.
    env = make_env(s.env, b)                                # one Push-T board per goal
    # (B, 25, 2) -> (B, 5, 10) so denormalize_actions can unchunk it -> (B, 25, 2) env units.
    goal_actions = denormalize_actions(data_actions.reshape(b, goal_h, -1), frameskip)
    with stage(f"{tag} replaying {b} goal segment(s) of {goal_actions.shape[1]} env steps in the simulator"):
        obs, states = env.rollout(seeds, init_states, goal_actions)
    return GoalSet(env=env, seeds=seeds, goal_indices=keep, init_states=init_states, goal_states=states[:, -1],
                   goal_actions=goal_actions, obs=obs,
                   obs_0=model_obs({k: v[:, 0] for k, v in obs.items()}, device),    # first frame: where planning starts
                   obs_g=model_obs({k: v[:, -1] for k, v in obs.items()}, device))   # last frame: the goal image


_BELIEF_MODEL_METHODS = ("init_belief", "predict", "correct", "encode_goal", "goal_cost")


def cem_config(p, model=None) -> CEMConfig | BeliefCEMConfig:
    """Resolve the ``planner`` config group into ``CEMConfig`` or ``BeliefCEMConfig`` and check model compatibility."""
    resolved = OmegaConf.to_container(p, resolve=True)
    if p.name == "dino_wm_cem":
        cfg: CEMConfig | BeliefCEMConfig = CEMConfig(**resolved)
        if model is not None and not (hasattr(model, "rollout") and hasattr(model, "encode_obs")):
            raise ValueError(f"planner='dino_wm_cem' requires DINO-WM's rollout() and encode_obs() "
                             f"(got {type(model).__name__}); pass planner=belief_cem")
        return cfg
    if p.name == "belief_cem":
        cfg = BeliefCEMConfig(**resolved)
        if model is not None:
            missing = [m for m in _BELIEF_MODEL_METHODS if not hasattr(model, m)]
            if missing:
                raise ValueError(f"planner='belief_cem' requires {type(model).__name__} to implement {missing}")
        return cfg
    raise ValueError(f"unknown planner {p.name!r}; expected 'dino_wm_cem' or 'belief_cem'")


def _belief_generators(seed: int, goal_indices: Sequence[int],
                       device: torch.device) -> tuple[list[torch.Generator], torch.Generator, list[torch.Generator]]:
    """Build deterministic, domain-separated generators for ``init_belief``, ``encode_goal``, and per-goal CEM.

    Keying on ``(suite.seed, goal_index)`` guarantees that goal ``i`` gets the
    exact same ``K_0``, ``patch_idx`` (if subsampled), and CEM noise draws
    whether run alone in ``suite=viz`` or inside a 50-goal ``suite=plan``, and
    whether ``open_loop`` and ``mpc`` are run together or separately. Goal 0's
    CEM seed equals ``seed`` directly so ``belief_cem`` and ``dino_wm_cem``
    match on single-goal ``viz`` runs with default ``goal_index=0``.
    """
    from kwm.train import derive_seed                       # local import avoids a module-level cycle with train.py

    init_gens = [torch.Generator(device=device).manual_seed(derive_seed(seed, "init_belief", gi)) for gi in goal_indices]
    goal_gen = torch.Generator(device=device).manual_seed(derive_seed(seed, "encode_goal"))
    cem_gens = [
        torch.Generator(device=device).manual_seed(seed if gi == 0 else derive_seed(seed, "cem", gi))
        for gi in goal_indices
    ]
    return init_gens, goal_gen, cem_gens


def run_mode(mode: str, cfg, model, g: GoalSet, cem: CEMConfig | BeliefCEMConfig,
             device: torch.device) -> tuple[ReplayFromStart, dict[str, Any]]:
    """Step 3 for one mode ("open_loop" or "mpc"): plan, execute, score.

    Dispatches to ``kwm.planning.belief_cem`` for ``planner=belief_cem`` or
    ``kwm.models.dino_wm.planning`` for ``planner=dino_wm_cem``. Each call gets
    a fresh ReplayFromStart and fresh seeded RNG generators, so every mode
    starts from identical states and reproducible noise regardless of whether
    another mode ran before it. Returns the runner (its ``last_obs`` holds every
    frame executed) and the per-goal metrics {"success", "state_dist"}, plus
    "replans" and "replans_to_success" for MPC.
    """
    s = cfg.suite
    if mode not in ("open_loop", "mpc"):
        raise ValueError(f"unknown planning mode {mode!r}; expected open_loop or mpc")
    b, tag = len(g.seeds), f"[{s.name}]"
    runner = ReplayFromStart(g.env, g.seeds, g.init_states, g.goal_states, model.cfg.frameskip, device)
    # Off by default: it uses the simulator's ground truth
    early = runner.early_stop if s.sim_early_stop else None
    report = PlanReporter(f"{tag} {mode}", s.max_replans if mode == "mpc" else None)
    rollouts = cem.opt_steps * cem.num_samples * b
    log(f"{tag} {mode}: CEM {cem.opt_steps} iters x {cem.num_samples} samples x {b} goal(s) = {rollouts:,} "
        f"imagined rollouts of {cem.horizon} steps" + (" per replan" if mode == "mpc" else "")
        + (f", up to {s.max_replans} replans" if mode == "mpc" and s.max_replans else "")
        + (", stopping early when the simulator says all goals are solved" if early else ""))
    use_belief = isinstance(cem, BeliefCEMConfig)
    # Match the model's device so torch.Generator lives on the same device as torch.randn(..., device=device).
    model_device = next(model.parameters()).device
    if mode == "open_loop":
        if use_belief:
            init_gens, goal_gen, cem_gens = _belief_generators(s.seed, g.goal_indices, model_device)
            belief_0 = model.init_belief(g.obs_0, generator=init_gens)
            goal = model.encode_goal(g.obs_g, generator=goal_gen)
            mu, _ = plan_belief_cem(model, belief_0, goal, cem, generator=cem_gens, early_stop=early, progress=report,
                                    rollout_batch_size=cfg.perf.rollout_batch_size, batch_goals=cfg.perf.batch_goals)
        else:
            dino_gen = torch.Generator(device=model_device).manual_seed(s.seed)
            mu, _ = plan_cem(model, g.obs_0, g.obs_g, cem, generator=dino_gen, early_stop=early, progress=report,
                             rollout_batch_size=cfg.perf.rollout_batch_size, batch_goals=cfg.perf.batch_goals)
        report.close()
        runner.execute(mu)                                  # run all 25 env steps of it
        # Success and state distance per goal, judged on the final state
        m = g.env.eval_state(g.goal_states, runner.cur_states)
        m["plans"] = mu.detach().float().cpu().numpy()[None]  # (1, B, 5, 10): the one plan, for the saved episodes
    else:                                                   # mpc: replan after executing chunks_per_replan chunks
        if use_belief:
            init_gens, goal_gen, cem_gens = _belief_generators(s.seed, g.goal_indices, model_device)
            out = plan_belief_mpc(model, runner, g.obs_0, g.obs_g, cem, n_taken_actions=s.chunks_per_replan,
                                  max_replans=s.max_replans, generator=cem_gens, init_generator=init_gens,
                                  goal_generator=goal_gen, early_stop=early, progress=report,
                                  rollout_batch_size=cfg.perf.rollout_batch_size, batch_goals=cfg.perf.batch_goals)
        else:
            dino_gen = torch.Generator(device=model_device).manual_seed(s.seed)
            out = plan_mpc(model, runner, g.obs_0, g.obs_g, cem, n_taken_actions=s.chunks_per_replan,
                           max_replans=s.max_replans, generator=dino_gen, early_stop=early, progress=report,
                           rollout_batch_size=cfg.perf.rollout_batch_size, batch_goals=cfg.perf.batch_goals)
        report.close()
        m = g.env.eval_state(g.goal_states, runner.cur_states)  # distances at the final state
        m["success"] = out["success"]                       # sticky: success at any replan counts
        m["replans"], m["replans_to_success"] = out["replans"], out["replans_to_success"]
        m["plans"] = out["plans"]                           # (replans, B, 5, 10)
    log(f"{tag} {mode}: executed {runner.actions.shape[1]} env steps; {_outcome_line(m)}")
    return runner, m


def _outcome_line(m: dict[str, Any]) -> str:
    """One-line result: "SUCCESS (state dist 4.1)" for one goal, counts and a per-goal strip for several."""
    succ, dist = np.asarray(m["success"]), np.asarray(m["state_dist"])
    if len(succ) == 1:
        return f"{'SUCCESS' if succ[0] else 'FAIL'} (state dist {dist[0]:.1f})"
    strip = "".join("✓" if x else "·" for x in succ)        # goal 0 first
    return f"{int(succ.sum())}/{len(succ)} solved ({succ.mean():.1%}), mean state dist {dist.mean():.1f}  [{strip}]"


class PlanReporter:
    """Turns the planner's ``progress`` updates into console lines (kwm/progress.py).

    One status line per CEM plan: iteration, goal, the cost falling from the
    first iteration's mean to the last finished one, elapsed time and ETA.
    MPC gets a fresh line per replan and a summary line after each.
    """

    def __init__(self, prefix: str, max_replans: int | None = None):
        """prefix: e.g. "[plan] mpc"; max_replans: shown as "replan r/max" (None: no cap, or open loop)."""
        self.prefix, self.max_replans = prefix, max_replans
        self.bar: Progress | None = None
        self.replan: int | None = None   # which replan the current bar belongs to
        self.first_cost: float | None = None
        self._warmed = False             # first CEM plan may include torch.compile warmup on unit 1

    def _open_bar(self, d: dict, warmup: int) -> None:
        """Close any open bar and start a fresh ``Progress`` for this CEM plan."""
        self.close()
        r = d.get("replan")
        where = "" if r is None else f" replan {r}" + (f"/{self.max_replans}" if self.max_replans else "")
        unit = "goal" if d["goals"] > 1 else "it"
        self.bar = Progress(f"{self.prefix}{where} | CEM", d["iters"] * d["goals"], warmup=warmup, unit=unit)
        self.replan, self.first_cost = r, None

    def __call__(self, d: dict) -> None:
        """Handle one update from plan_cem / plan_mpc."""
        if "start" in d:
            # First plan skips unit 1 in ETA (torch.compile warmup); later MPC replans are already compiled.
            self._open_bar(d, warmup=0 if self._warmed else 1)
            self._warmed = True
        elif "early_stop" in d:
            self.close(f"simulator early stop after iteration {d['early_stop']}")
        elif "replan_done" in d:
            self.close()
            log(f"{self.prefix} replan {d['replan_done']}: {d['solved']}/{d['goals']} solved"
                + (f" (+{d['newly']} this replan)" if d["newly"] else ""))
        else:
            r = d.get("replan")
            if self.bar is None or r != self.replan:  # fallback if caller skipped the "start" event
                self._open_bar(d, warmup=1)           # warmup=1 also avoids off-by-one ETA when opened after unit 1
                self._warmed = True
            prev = d["prev_cost"]
            if prev is not None and self.first_cost is None:
                self.first_cost = prev                 # mean best cost after iteration 1
            text = f"iter {d['iter']}/{d['iters']}" + (f" goal {d['goal']}/{d['goals']}" if d["goals"] > 1 else "")
            text += f" | best {d['best']:.4f}"
            if prev is not None:                       # how the goals' mean best cost has moved so far
                text += f" | mean cost {prev:.4f}" if prev == self.first_cost else f" | mean cost {self.first_cost:.4f} -> {prev:.4f}"
            self.bar.update((d["iter"] - 1) * d["goals"] + d["goal"], text)

    def close(self, text: str = "") -> None:
        """End the current status line, if one is open."""
        if self.bar is not None:
            self.bar.finish(text)
            self.bar = None


def out_stem(cfg) -> Path:
    """results/<name>_<suite>_<time>: the results JSON is this plus .json, and suites put their other files in this folder.

    kwm/eval.py sets ``cfg.out_stem`` before running the suite so both agree;
    a suite called some other way gets a fresh stem here.
    """
    if cfg.get("out_stem"):
        return Path(cfg.out_stem)
    return Path(cfg.results_dir) / f"{cfg.name}_{cfg.suite.name}_{time.strftime('%Y%m%d_%H%M%S')}"


def save_episodes(folder: Path, cfg, g: GoalSet, runner: ReplayFromStart, m: dict[str, Any], mode: str,
                  goal_indices: Sequence[int], frameskip: int) -> list[str]:
    """Write one .npz per goal for this mode (kwm/suites/episodes.py has the format). Returns the paths.

    ``goal_indices[b]`` is the plan-suite index of batch element b, used in the file name.
    """
    plans = m["plans"]                                       # (R, B, 5, 10) normalized
    r, b, h, a = plans.shape
    # (R, B, 5, 10) -> (R * B, 5, 10) -> (R * B, 25, 2) env units -> (R, B, 25, 2)
    plans_env = denormalize_actions(torch.as_tensor(plans).reshape(r * b, h, a), frameskip).reshape(r, b, h * frameskip, -1)
    paths = []
    for j, gi in enumerate(goal_indices):
        path = save_episode(
            folder / f"goal{gi:02d}_{mode}.npz",
            goal_index=gi, mode=mode, seed=g.seeds[j], init_state=g.init_states[j], goal_state=g.goal_states[j],
            goal_actions=g.goal_actions[j], actions=runner.actions[j], states=runner.states[j],
            replan_starts=np.array(runner.chunk_starts), plans=plans[:, j], plans_env=plans_env[:, j],
            success=bool(m["success"][j]), state_dist=float(m["state_dist"][j]), env=env_settings(cfg.suite.env))
        paths.append(str(path))
    return paths
