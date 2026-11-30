"""The plan suite: DINO-WM's Push-T planning protocol, plus the helpers the viz suite shares (see docs/subsystems/dino_wm_baseline.md).

The plan suite reproduces DINO-WM's Push-T planning protocol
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
from kwm.progress import Progress, fmt_time, log, stage
from kwm.registry import register_suite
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


class ReplayFromStart:
    """The MPC loop's view of the env: execute appends actions and replays all of them from the start.

    Implements ``PlanningEnv`` (kwm/models/dino_wm/planning.py) on top of a
    ``BatchEnv``. ``actions`` holds every env action executed so far,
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

    def execute(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Append (B, t, 10) normalized model actions and replay everything from the start states.

        Returns the latest frame as a one-frame model observation.
        """
        self.chunk_starts.append(self.actions.shape[1])  # where this chunk starts, in env steps
        # Append along time: (B, T_so_far + 5t, 2)
        self.actions = np.concatenate([self.actions, denormalize_actions(actions, self.frameskip)], axis=1)
        # Replay everything from the start, as DINO-WM does
        obs, states = self.env.rollout(self.seeds, self.init_states, self.actions)
        self.cur_states = states[:, -1]  # the state after the last action
        self.last_obs, self.states = obs, states  # the whole episode so far, for viz and the saved episodes
        # Only the last frame matters to the planner: {k: (B, ...)} -> model obs.
        return model_obs({k: v[:, -1] for k, v in obs.items()}, self.device)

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
    """Steps 1 and 2 of the protocol, done: the episodes to plan in and their goals.

    B is the number of goals kept. ``obs`` is the raw env obs of the replayed
    dataset segment, {"visual": (B, 26, 224, 224, 3) uint8, "proprio": (B, 26, 4)};
    frame 0 is the start and frame -1 the goal image.
    """

    env: BatchEnv            # one board per goal
    seeds: list[int]         # per-episode env seeds, (B,)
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
    return GoalSet(env=env, seeds=seeds, init_states=init_states, goal_states=states[:, -1],
                   goal_actions=goal_actions, obs=obs,
                   obs_0=model_obs({k: v[:, 0] for k, v in obs.items()}, device),    # first frame: where planning starts
                   obs_g=model_obs({k: v[:, -1] for k, v in obs.items()}, device))   # last frame: the goal image


def cem_config(p) -> CEMConfig:
    """The ``planner`` group (already checked against CEMConfig by Hydra) -> CEMConfig. Rejects any other planner."""
    if p.name != "dino_wm_cem":                             # the shared planner is not wired into these suites yet
        raise ValueError("the plan and viz suites currently run DINO-WM's own planner (planner=dino_wm_cem)")
    return CEMConfig(**OmegaConf.to_container(p, resolve=True))


def run_mode(mode: str, cfg, model, g: GoalSet, cem: CEMConfig, device: torch.device) -> tuple[ReplayFromStart, dict[str, Any]]:
    """Step 3 for one mode ("open_loop" or "mpc"): plan, execute, score.

    Each call gets a fresh ReplayFromStart, so every mode starts from the
    same states. Returns the runner (its ``last_obs`` holds every frame
    executed) and the per-goal metrics {"success", "state_dist"}, plus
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
    if mode == "open_loop":
        mu, _ = plan_cem(model, g.obs_0, g.obs_g, cem, early_stop=early, progress=report,
                         rollout_batch_size=cfg.perf.rollout_batch_size, batch_goals=cfg.perf.batch_goals)  # one plan, (B, 5, 10)
        report.close()
        runner.execute(mu)                                  # run all 25 env steps of it
        # Success and state distance per goal, judged on the final state
        m = g.env.eval_state(g.goal_states, runner.cur_states)
        m["plans"] = mu.detach().float().cpu().numpy()[None]  # (1, B, 5, 10): the one plan, for the saved episodes
    else:                                                   # mpc: replan from each new observation
        out = plan_mpc(model, runner, g.obs_0, g.obs_g, cem, n_taken_actions=s.chunks_per_replan,
                       max_replans=s.max_replans, early_stop=early, progress=report,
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


# ------------------------------------------------------------------ suites


@register_suite("plan")
def plan_suite(cfg, model, device: torch.device) -> dict[str, Any]:
    """Run DINO-WM's Push-T planning eval. ``cfg`` is the whole eval config.

    Returns {"n_goals", "seed", "planner", and per mode ("open_loop", "mpc")
    a summary with success_rate, mean_state_dist, per-goal lists and seconds}.
    kwm/eval.py writes it to a JSON file.
    """
    s, p = cfg.suite, cfg.planner                           # configs/suite/plan.yaml and configs/planner/dino_wm_cem.yaml
    valid = ("open_loop", "mpc")
    bad = [m for m in s.modes if m not in valid]
    if bad:                                                 # fail loudly on typos like suite.modes=[openloop]
        raise ValueError(f"unknown planning mode(s) {bad}; expected a subset of {list(valid)}")
    cem = cem_config(p)                                     # checks the planner first, before the slow setup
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


def _write_media(folder: Path, g: GoalSet, runner: ReplayFromStart, m: dict[str, Any], mode: str, s,
                 frameskip: int) -> None:
    """Write the viz suite's mp4 and PNG for every goal of this mode, beside its .npz episode."""
    from kwm.suites.viz import write_goal_media              # here, not at the top: viz.py imports this module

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
