"""The diagnostics suite: closed-loop stability, open-loop horizon error, collapse signals, and pose probes.

    python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=diagnostics
    python -m kwm.eval run=runs/kwm_lp_pusht/<time> suite=diagnostics
    python -m kwm.eval experiment=kwm_patch_pusht suite=diagnostics suite.n_episodes=4

kwm/registry.py calls ``run`` for ``suite=diagnostics`` (see
docs/subsystems/diagnostics.md). Unlike ``suite=plan`` and ``suite=viz`` (which
roll out CEM inside the simulator), this suite evaluates any K-WM belief model
(``kwm_patch`` or ``kwm_lp``, detected via duck-typed capabilities) on recorded
trajectories from ``cfg.data`` (either cached DINOv2 tokens or raw videos,
matching how the model was configured):

1. **Long-horizon closed-loop stability** over full validation episodes (well
   past the training window): ``delta_K_norm(t)``, grounding error
   (``L_rec_viz(t)`` & ``L_prop(t)`` for ``kwm_patch``; ``L_obs(t)``,
   ``L_obs_post(t)`` & ``L_prop(t)`` for ``kwm_lp``), ``d_dyn(t)``, token norms
   ``||K_t||`` / ``||K_hat_t||``, and perception readout attention entropy.
2. **Open-loop rollout error vs. horizon** ``h = 1..H``: observation grounding
   error (visual & proprio MSE for ``kwm_patch``; visual target embedding MSE &
   proprio MSE for ``kwm_lp``), token norm drift, and latent divergence
   ``d(K_open, K_closed)`` compared against two baselines: predicting the
   dataset mean target and predicting "nothing changes" (the last real
   observation).
3. **Collapse & readout health:** per-dimension std of ``K``, ``z_obs``, and
   ``z_glob``, effective rank (RankMe) and intra-state token cosine similarity
   of ``K``, perception readout attention entropy against
   ``log(n_patches + n_proprio)``, plus spatial per-patch error maps
   (``kwm_patch``) or target-space sparsity ``l0``, per-dim std, and RankMe of
   ``e = E(O_vis)`` (``kwm_lp``).
4. **Stop-gradient pose probes (pooled ridge + cross-attention):** both a
   closed-form pooled ridge probe (``[mean, max, min, std]`` over ``K``) and a
   1-layer multi-head cross-attention probe (tracking the grounding head's head
   count by default) are fit on frozen training-split ``K`` states and
   evaluated on validation closed-loop and open-loop states for pusher
   position, T-block position, and T-block orientation (in board pixels and
   degrees). Comparing the two separates globally linear readability from
   content-addressable slot specialization.

When ``suite.visualize=true``, four PNG figures are written into
``results/<name>_diagnostics_<time>/`` alongside ``results.json`` and
``config.yaml``: ``closed_loop.png``, ``open_loop.png``,
``collapse_and_probes.png``, and either ``patch_error_map.png`` (``kwm_patch``)
or ``lp_target_health.png`` (``kwm_lp``).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from kwm.config.schema import DiagnosticsSuiteConfig
from kwm.data.datasets import PushTTrajectories, read_video
from kwm.progress import log, stage
from kwm.suites.probes import (
    RidgeModel as _RidgeModel,
    fit_ridge as _fit_ridge,
    load_pusht_trajs as _load_trajs,
    pack_pose_targets as _pack_pose_targets,
    sample_rollout_starts as _sample_rollout_starts,
    score_angle_predictions as _score_angle_predictions,
    score_pos_predictions as _score_pos_predictions,
)
from kwm.train import derive_seed

REQUIRED_CORE_ATTRS = (
    "init_belief",
    "predict",
    "correct",
    "open_loop_rollout",
    "encode_obs",
    "train_window",
    "token_dist",
)  # duck-typed K-WM filter interface shared by every KWMBase variant


@dataclass
class _EpisodeData:
    """One episode's closed-loop states, targets, and per-step diagnostics (CPU float32 tensors/arrays)."""

    ep_idx: int
    env_frames: np.ndarray            # (T,) int64 env step indices for each model step
    K_closed: torch.Tensor            # (T, n_K, d_K) float32 on CPU
    tgt_viz: torch.Tensor | None      # (T, P, D_v) float32 on CPU (patch-decoding models only)
    tgt_prop: torch.Tensor | None     # (T, D_p) float32 on CPU (shared proprioception target)
    tgt_e: torch.Tensor | None        # (T, d_target) float32 on CPU (learned-target Lp models only)
    pred_e_hat: np.ndarray | None     # (T - 1, d_target) float32 H(K_hat_closed) (Lp models, val only)
    actions: torch.Tensor             # (T, model_action_dim) float32 on CPU
    states: np.ndarray                # (T, 7) float32 raw board state [ax, ay, bx, by, angle, vx, vy]
    patch_mse: np.ndarray | None      # (T, P) float32 per-patch visual MSE (patch models, val only)
    L_rec_viz: np.ndarray | None      # (T,) float32 (patch models only)
    L_prop: np.ndarray | None         # (T,) float32 (shared proprioception MSE from D_prop(K_closed))
    L_obs: np.ndarray | None          # (T - 1,) float32 target_dist(H(K_hat_closed), E(O_vis[1:])) (Lp models only)
    L_obs_post: np.ndarray | None     # (T,) float32 target_dist(H(K_closed), E(O_vis)) (Lp models only)
    K_norm: np.ndarray | None         # (T,) float32
    K_hat_norm: np.ndarray | None     # (T - 1,) float32 for steps 1..T-1
    delta_K_norm: np.ndarray | None   # (T - 1,) float32 for steps 1..T-1
    d_dyn: np.ndarray | None          # (T - 1,) float32 for steps 1..T-1
    attn_ent: np.ndarray | None       # (T - 1,) float32 mean Shannon entropy across heads & queries
    attn_ent_k: np.ndarray | None     # (T - 1,) float32 knowledge queries only
    attn_ent_glob: np.ndarray | None  # (T - 1,) float32 global queries only (or None when n_glob == 0)
    z_obs: np.ndarray | None          # (T - 1, n_K, d_K) float32
    z_glob: np.ndarray | None         # (T - 1, n_glob, d_K) float32 (or None when n_glob == 0)
    n_kv: int                         # n_patches + n_proprio (keys in perception readout)


# ----------------------------------------------------------- data loading


def _grounding_mode(model) -> str:
    """Detect whether ``model`` uses multimodal patch decoding (``'patch'``) or learned Lp targets (``'lp'``)."""
    if hasattr(model, "decode") and hasattr(model, "visual_target"):
        return "patch"
    if hasattr(model, "encode_target") and hasattr(model, "predict_target") and hasattr(model, "target_dist"):
        return "lp"
    raise ValueError(
        "suite=diagnostics requires a K-WM belief model with either multimodal decoding "
        "(decode + visual_target) or learned Lp grounding (encode_target + predict_target + target_dist)"
    )


def _validate_inputs(cfg, model) -> tuple[DiagnosticsSuiteConfig, str]:
    """Check the model interface and suite settings; fail loudly on bad arguments."""
    missing = [a for a in REQUIRED_CORE_ATTRS if not hasattr(model, a)]
    if missing:
        raise ValueError(f"suite=diagnostics requires a K-WM belief model (missing {missing!r}); "
                         "run with a K-WM run or experiment=kwm_patch_pusht / experiment=kwm_lp_pusht")
    grounding_mode = _grounding_mode(model)
    # Validate every suite.* setting against DiagnosticsSuiteConfig.__post_init__.
    suite_cfg: DiagnosticsSuiteConfig = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(DiagnosticsSuiteConfig), OmegaConf.to_container(cfg.suite, resolve=True))
    )
    if cfg.data.name != "pusht":
        raise ValueError(f"suite=diagnostics supports data.name='pusht'; got {cfg.data.name!r}")
    return suite_cfg, grounding_mode


# ----------------------------------------------------------- closed loop


def _run_closed_loop_episode(model, trajs: PushTTrajectories, ep_idx: int, frameskip: int,
                             max_steps: int | None, device: torch.device, seed: int,
                             split: str, collect_details: bool, grounding_mode: str) -> _EpisodeData | None:
    """Run the predict/correct filter over one full episode (returns None if shorter than 2 model steps)."""
    raw_len = trajs.seq_lengths[ep_idx]
    n_steps = raw_len // frameskip                                # full model steps with complete action chunks
    if max_steps is not None:
        n_steps = min(n_steps, int(max_steps))
    if n_steps < 2:                                               # need at least one transition
        return None

    env_frames = np.arange(n_steps, dtype=np.int64) * frameskip   # [0, 5, 10, ...]
    visual = trajs.visual(ep_idx, env_frames).unsqueeze(0).to(device)  # (1, T, 3, H, W) or (1, T, P, D_v)
    proprio = trajs.proprio[ep_idx, env_frames].unsqueeze(0).to(device)  # (1, T, D_p)
    actions = (trajs.actions[ep_idx, : n_steps * frameskip]
               .reshape(n_steps, frameskip * trajs.action_dim).unsqueeze(0).to(device))  # (1, T, A_chunk)
    states = trajs.states[ep_idx, env_frames].cpu().numpy().astype(np.float32)  # (T, 7) raw pixels

    # Encode all T frames in one batch so video mode runs DINOv2 once per episode instead of per step.
    obs_enc = model.encode_obs({"visual": visual, "proprio": proprio})
    tgt_viz = model.visual_target(obs_enc["visual"])[0] if (collect_details and grounding_mode == "patch") else None
    tgt_prop = obs_enc["proprio"][0] if collect_details else None
    tgt_e = (
        model.encode_target(obs_enc["visual"][0])
        if (collect_details and grounding_mode == "lp") else None
    )                                                             # (T, d_target) stateless visual E(O_vis[0..T-1])

    gen = torch.Generator(device=device).manual_seed(derive_seed(seed, split, ep_idx))
    frame_0 = {"visual": obs_enc["visual"][:, 0:1], "proprio": obs_enc["proprio"][:, 0:1]}
    belief = model.init_belief(frame_0, generator=gen)
    belief_cls = type(belief)

    K_list = [belief.K[0]]
    K_hat_list: list[torch.Tensor] = []
    delta_K_list: list[torch.Tensor] = []
    z_obs_list: list[torch.Tensor] = []
    z_glob_list: list[torch.Tensor] = []
    ent_all_list: list[float] = []
    ent_k_list: list[float] = []
    ent_glob_list: list[float] = []
    n_kv = 0
    n_K = belief.K.shape[1]

    for t in range(1, n_steps):
        pred = model.predict(belief, actions[:, t - 1])
        frame_t = {"visual": obs_enc["visual"][:, t : t + 1], "proprio": obs_enc["proprio"][:, t : t + 1]}
        belief = model.correct(pred, frame_t, record_diagnostics=collect_details, return_attn=collect_details)
        K_list.append(belief.K[0])
        if collect_details:
            K_hat_list.append(pred.K[0])
            delta_K_list.append(belief.extras["delta_K"][0])
            z_obs_list.append(belief.extras["z_obs"][0])
            z_g = belief.extras["z_glob"][0]
            if z_g.shape[0] > 0:
                z_glob_list.append(z_g)
            attn = belief.extras["attn"][0].float()               # (n_heads, n_K + n_glob, n_kv)
            n_kv = attn.shape[-1]
            # Shannon entropy over observation tokens: near log(n_kv) means uniform (unfocused) keys.
            ent = -(attn * attn.clamp_min(1e-12).log()).sum(dim=-1)  # (n_heads, n_K + n_glob)
            ent_all_list.append(ent.mean().item())
            ent_k_list.append(ent[:, :n_K].mean().item())
            if ent.shape[1] > n_K:
                ent_glob_list.append(ent[:, n_K:].mean().item())

    K_closed = torch.stack(K_list, dim=0)                         # (T, n_K, d_K)
    if not collect_details:
        return _EpisodeData(
            ep_idx=ep_idx, env_frames=env_frames, K_closed=K_closed.float().cpu(),
            tgt_viz=None, tgt_prop=None, tgt_e=None, pred_e_hat=None,
            actions=actions[0].float().cpu(), states=states,
            patch_mse=None, L_rec_viz=None, L_prop=None, L_obs=None, L_obs_post=None,
            K_norm=None, K_hat_norm=None, delta_K_norm=None, d_dyn=None,
            attn_ent=None, attn_ent_k=None, attn_ent_glob=None, z_obs=None, z_glob=None, n_kv=0,
        )

    K_norm = K_closed.float().norm(dim=-1).mean(dim=-1)           # (T,)
    K_hat_dev = torch.stack(K_hat_list, dim=0)                    # (T - 1, n_K, d_K)
    K_hat = K_hat_dev.float()
    delta_Ks = torch.stack(delta_K_list, dim=0).float()           # (T - 1, n_K, d_K)
    K_hat_norm = K_hat.norm(dim=-1).mean(dim=-1)                  # (T - 1,)
    delta_K_norm = delta_Ks.norm(dim=-1).mean(dim=-1)             # (T - 1,)
    d_dyn = model.token_dist(K_hat, K_closed[1:].float())         # (T - 1,)

    patch_mse_arr = L_rec_viz_arr = L_prop_arr = None
    L_obs_arr = L_obs_post_arr = pred_e_hat_arr = None
    if grounding_mode == "patch":
        # Decode every closed-loop state in one batched forward pass (all patches, patch_idx=None).
        dec = model.decode(belief_cls(K=K_closed))
        patch_mse = ((dec["visual"].float() - tgt_viz.float()) ** 2).mean(dim=-1)  # (T, P)
        L_rec_viz_arr = patch_mse.mean(dim=-1).cpu().numpy()      # (T,)
        L_prop_arr = ((dec["proprio"].float() - tgt_prop.float()) ** 2).mean(dim=-1).cpu().numpy()  # (T,)
        patch_mse_arr = patch_mse.cpu().numpy()
    else:
        # Evaluate H(K_hat_closed) against stateless visual E(O_vis[1:]) (matching training),
        # H(K_closed) vs. E(O_vis), and shared D_prop(K_closed) vs. measured proprio.
        pred_e_hat = model.predict_target(K_hat_dev)              # (T - 1, d_target)
        pred_e_post = model.predict_target(K_closed)              # (T, d_target)
        L_obs_arr = model.target_dist(pred_e_hat, tgt_e[1:]).cpu().numpy()  # (T - 1,)
        L_obs_post_arr = model.target_dist(pred_e_post, tgt_e).cpu().numpy()  # (T,)
        pred_e_hat_arr = pred_e_hat.float().cpu().numpy()
        if hasattr(model, "read_proprio"):
            pred_prop = model.read_proprio(K_closed)              # (T, D_p)
            L_prop_arr = ((pred_prop.float() - tgt_prop.float()) ** 2).mean(dim=-1).cpu().numpy()  # (T,)

    z_obs_arr = torch.stack(z_obs_list, dim=0).float().cpu().numpy()
    z_glob_arr = torch.stack(z_glob_list, dim=0).float().cpu().numpy() if z_glob_list else None
    ent_glob_arr = np.array(ent_glob_list, dtype=np.float32) if ent_glob_list else None

    return _EpisodeData(
        ep_idx=ep_idx, env_frames=env_frames, K_closed=K_closed.float().cpu(),
        tgt_viz=(None if tgt_viz is None else tgt_viz.float().cpu()),
        tgt_prop=(None if tgt_prop is None else tgt_prop.float().cpu()),
        tgt_e=(None if tgt_e is None else tgt_e.float().cpu()),
        pred_e_hat=pred_e_hat_arr,
        actions=actions[0].float().cpu(), states=states,
        patch_mse=patch_mse_arr, L_rec_viz=L_rec_viz_arr, L_prop=L_prop_arr,
        L_obs=L_obs_arr, L_obs_post=L_obs_post_arr,
        K_norm=K_norm.cpu().numpy(), K_hat_norm=K_hat_norm.cpu().numpy(),
        delta_K_norm=delta_K_norm.cpu().numpy(), d_dyn=d_dyn.cpu().numpy(),
        attn_ent=np.array(ent_all_list, dtype=np.float32),
        attn_ent_k=np.array(ent_k_list, dtype=np.float32), attn_ent_glob=ent_glob_arr,
        z_obs=z_obs_arr, z_glob=z_glob_arr, n_kv=n_kv,
    )


def _aggregate_step_curves(episodes: list[_EpisodeData], train_window_len: int, grounding_mode: str) -> dict[str, Any]:
    """Aggregate per-step closed-loop metrics across variable-length episodes."""
    max_T = max(ep.K_closed.shape[0] for ep in episodes)
    max_ent = math.log(max(episodes[0].n_kv, 1))

    def _agg(arrays: list[np.ndarray], offset: int = 0) -> tuple[list[int], list[float], list[float]]:
        """Mean and std at each step t >= offset across episodes that reached t."""
        counts: list[int] = []
        means: list[float] = []
        stds: list[float] = []
        for t in range(offset, max_T):
            idx = t - offset
            vals = [float(a[idx]) for a in arrays if idx < len(a)]
            if not vals:
                break
            counts.append(len(vals))
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)))
        return counts, means, stds

    c0, kn_m, kn_s = _agg([ep.K_norm for ep in episodes], offset=0)
    c1, dk_m, dk_s = _agg([ep.delta_K_norm for ep in episodes], offset=1)
    _, khn_m, khn_s = _agg([ep.K_hat_norm for ep in episodes], offset=1)
    _, ddyn_m, ddyn_s = _agg([ep.d_dyn for ep in episodes], offset=1)
    _, ent_m, ent_s = _agg([ep.attn_ent / max_ent for ep in episodes], offset=1)

    def _split_window(vals: list[float], offset: int) -> tuple[float | None, float | None]:
        """Average inside the training window (t < train_window_len) vs. extrapolating past it."""
        in_w = [v for i, v in enumerate(vals) if i + offset < train_window_len]
        ex_w = [v for i, v in enumerate(vals) if i + offset >= train_window_len]
        return (float(np.mean(in_w)) if in_w else None), (float(np.mean(ex_w)) if ex_w else None)

    dk_in, dk_ex = _split_window(dk_m, 1)

    out: dict[str, Any] = {
        "steps": list(range(len(c0))),
        "count": c0,
        "K_norm_mean": kn_m,
        "K_norm_std": kn_s,
        "transition_steps": list(range(1, 1 + len(c1))),
        "transition_count": c1,
        "delta_K_norm_mean": dk_m,
        "delta_K_norm_std": dk_s,
        "K_hat_norm_mean": khn_m,
        "K_hat_norm_std": khn_s,
        "d_dyn_mean": ddyn_m,
        "d_dyn_std": ddyn_s,
        "attn_entropy_norm_mean": ent_m,
        "attn_entropy_norm_std": ent_s,
    }
    if grounding_mode == "patch":
        _, rec_m, rec_s = _agg([ep.L_rec_viz for ep in episodes], offset=0)
        _, prop_m, prop_s = _agg([ep.L_prop for ep in episodes], offset=0)
        rec_in, rec_ex = _split_window(rec_m, 0)
        prop_in, prop_ex = _split_window(prop_m, 0)
        out.update({
            "L_rec_viz_mean": rec_m,
            "L_rec_viz_std": rec_s,
            "L_prop_mean": prop_m,
            "L_prop_std": prop_s,
            "summary": {
                "L_rec_viz_in_window": rec_in,
                "L_rec_viz_extrap": rec_ex,
                "L_prop_in_window": prop_in,
                "L_prop_extrap": prop_ex,
                "delta_K_norm_in_window": dk_in,
                "delta_K_norm_extrap": dk_ex,
            },
        })
    else:
        _, obs_m, obs_s = _agg([ep.L_obs for ep in episodes], offset=1)
        _, post_m, post_s = _agg([ep.L_obs_post for ep in episodes], offset=0)
        obs_in, obs_ex = _split_window(obs_m, 1)
        post_in, post_ex = _split_window(post_m, 0)
        summary: dict[str, Any] = {
            "L_obs_in_window": obs_in,
            "L_obs_extrap": obs_ex,
            "L_obs_post_in_window": post_in,
            "L_obs_post_extrap": post_ex,
            "delta_K_norm_in_window": dk_in,
            "delta_K_norm_extrap": dk_ex,
        }
        out.update({
            "L_obs_mean": obs_m,
            "L_obs_std": obs_s,
            "L_obs_post_mean": post_m,
            "L_obs_post_std": post_s,
        })
        if all(ep.L_prop is not None for ep in episodes):
            _, prop_m, prop_s = _agg([ep.L_prop for ep in episodes], offset=0)
            prop_in, prop_ex = _split_window(prop_m, 0)
            out.update({"L_prop_mean": prop_m, "L_prop_std": prop_s})
            summary["L_prop_in_window"] = prop_in
            summary["L_prop_extrap"] = prop_ex
        out["summary"] = summary
    return out


# ----------------------------------------------------------- open loop


def _evaluate_open_loop(model, episodes: list[_EpisodeData], horizon: int, n_starts: int,
                        device: torch.device, grounding_mode: str) -> tuple[dict[str, Any], dict[int, list[tuple[np.ndarray, np.ndarray]]], float]:
    """Roll P open-loop from real closed-loop beliefs and compare against persistence and mean-obs baselines."""
    has_prop = grounding_mode == "patch" or (hasattr(model, "read_proprio") and all(ep.tgt_prop is not None for ep in episodes))
    if has_prop:
        all_prop = torch.cat([ep.tgt_prop for ep in episodes], dim=0) # (N_frames, D_p)
        mean_prop_dev = all_prop.mean(dim=0).to(device)               # (D_p,) dataset mean proprio target

    if grounding_mode == "patch":
        all_viz = torch.cat([ep.tgt_viz for ep in episodes], dim=0)   # (N_frames, P, D_v)
        mean_viz_dev = all_viz.mean(dim=0).to(device)                 # (P, D_v) dataset mean visual target
        mean_baseline = float(((all_viz - all_viz.mean(dim=0)) ** 2).mean().item())
        bucket_keys = (
            "visual_mse", "proprio_mse", "persist_visual_mse", "persist_proprio_mse",
            "mean_visual_mse", "mean_proprio_mse", "K_norm", "K_drift",
        )
        primary_key = "visual_mse"
    else:
        all_e = torch.cat([ep.tgt_e for ep in episodes], dim=0)       # (N_frames, d_target)
        mean_e = all_e.mean(dim=0)                                    # (d_target,) dataset mean target embedding
        mean_e_dev = mean_e.to(device)
        mean_baseline = float(model.target_dist(mean_e.unsqueeze(0), all_e).mean().item())
        prop_keys = ("proprio_mse", "persist_proprio_mse", "mean_proprio_mse") if has_prop else ()
        bucket_keys = ("obs_mse", "persist_obs_mse", "mean_obs_mse", *prop_keys, "K_norm", "K_drift")
        primary_key = "obs_mse"

    # KWMBelief is duck-typed with `.K`, so a tiny wrapper works for any KWMBase subclass.
    @dataclass
    class _KView:
        K: torch.Tensor

    buckets: dict[str, dict[int, list[float]]] = {
        k: {h: [] for h in range(1, horizon + 1)} for k in bucket_keys
    }
    probe_pairs: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {h: [] for h in range(1, horizon + 1)}

    for ep in episodes:
        T = ep.K_closed.shape[0]
        starts = _sample_rollout_starts(T, horizon, n_starts)
        if not starts:
            continue
        K_closed_dev = ep.K_closed.to(device)
        actions_dev = ep.actions.to(device)
        if has_prop:
            tgt_prop_dev = ep.tgt_prop.to(device)
        if grounding_mode == "patch":
            tgt_viz_dev = ep.tgt_viz.to(device)
        else:
            tgt_e_dev = ep.tgt_e.to(device)

        for s in starts:
            h_eff = min(horizon, T - 1 - s)
            K_open = model.open_loop_rollout(
                K_closed_dev[s : s + 1], actions_dev[s : s + h_eff].unsqueeze(0)
            )[0]                                                  # (h_eff, n_K, d_K)
            k_norm = K_open.float().norm(dim=-1).mean(dim=-1).tolist()
            k_drift = model.token_dist(K_open.float(), K_closed_dev[s + 1 : s + 1 + h_eff].float()).tolist()
            K_open_cpu = K_open.float().cpu().numpy()

            if grounding_mode == "patch":
                dec = model.decode(_KView(K=K_open))
                tv = tgt_viz_dev[s + 1 : s + 1 + h_eff].float()   # (h_eff, P, D_v)
                tp = tgt_prop_dev[s + 1 : s + 1 + h_eff].float()  # (h_eff, D_p)
                pv = dec["visual"].float()
                pp = dec["proprio"].float()

                viz_err = ((pv - tv) ** 2).mean(dim=(1, 2)).tolist()
                prop_err = ((pp - tp) ** 2).mean(dim=1).tolist()
                # Baseline 1: persistence ("nothing changes" from last real frame s).
                per_viz = ((tgt_viz_dev[s : s + 1].float() - tv) ** 2).mean(dim=(1, 2)).tolist()
                per_prop = ((tgt_prop_dev[s : s + 1].float() - tp) ** 2).mean(dim=1).tolist()
                # Baseline 2: constant dataset mean observation.
                mn_viz = ((mean_viz_dev.unsqueeze(0).float() - tv) ** 2).mean(dim=(1, 2)).tolist()
                mn_prop = ((mean_prop_dev.unsqueeze(0).float() - tp) ** 2).mean(dim=1).tolist()

                for j in range(h_eff):
                    h = j + 1
                    buckets["visual_mse"][h].append(viz_err[j])
                    buckets["proprio_mse"][h].append(prop_err[j])
                    buckets["persist_visual_mse"][h].append(per_viz[j])
                    buckets["persist_proprio_mse"][h].append(per_prop[j])
                    buckets["mean_visual_mse"][h].append(mn_viz[j])
                    buckets["mean_proprio_mse"][h].append(mn_prop[j])
                    buckets["K_norm"][h].append(k_norm[j])
                    buckets["K_drift"][h].append(k_drift[j])
                    probe_pairs[h].append((K_open_cpu[j], ep.states[s + h]))
            else:
                te = tgt_e_dev[s + 1 : s + 1 + h_eff]             # (h_eff, d_target)
                pe = model.predict_target(K_open)                 # (h_eff, d_target)
                obs_err = model.target_dist(pe, te).tolist()
                per_obs = model.target_dist(tgt_e_dev[s : s + 1].expand_as(te), te).tolist()
                mn_obs = model.target_dist(mean_e_dev.unsqueeze(0).expand_as(te), te).tolist()
                if has_prop:
                    tp = tgt_prop_dev[s + 1 : s + 1 + h_eff].float()  # (h_eff, D_p)
                    pp = model.read_proprio(K_open).float()
                    prop_err = ((pp - tp) ** 2).mean(dim=1).tolist()
                    per_prop = ((tgt_prop_dev[s : s + 1].float() - tp) ** 2).mean(dim=1).tolist()
                    mn_prop = ((mean_prop_dev.unsqueeze(0).float() - tp) ** 2).mean(dim=1).tolist()

                for j in range(h_eff):
                    h = j + 1
                    buckets["obs_mse"][h].append(obs_err[j])
                    buckets["persist_obs_mse"][h].append(per_obs[j])
                    buckets["mean_obs_mse"][h].append(mn_obs[j])
                    if has_prop:
                        buckets["proprio_mse"][h].append(prop_err[j])
                        buckets["persist_proprio_mse"][h].append(per_prop[j])
                        buckets["mean_proprio_mse"][h].append(mn_prop[j])
                    buckets["K_norm"][h].append(k_norm[j])
                    buckets["K_drift"][h].append(k_drift[j])
                    probe_pairs[h].append((K_open_cpu[j], ep.states[s + h]))

    horizons = [h for h in range(1, horizon + 1) if buckets[primary_key][h]]
    out: dict[str, Any] = {
        "horizons": horizons,
        "count": [len(buckets[primary_key][h]) for h in horizons],
    }
    for k, per_h in buckets.items():
        out[k] = [float(np.mean(per_h[h])) for h in horizons]
        out[f"{k}_std"] = [float(np.std(per_h[h])) for h in horizons]
    return out, probe_pairs, mean_baseline


# ------------------------------------------------------------ collapse


def _per_dim_std_stats(x: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """Per-feature std summary across samples: ``(..., D) -> (summary_dict, std_per_dim)``."""
    flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
    std = flat.std(axis=0)
    summary = {
        "mean": float(std.mean()),
        "min": float(std.min()),
        "p10": float(np.percentile(std, 10)),
        "dead_frac": float(np.mean(std < 1e-3)),
    }
    return summary, std


def _rankme(x: np.ndarray, max_rows: int = 4096) -> tuple[float, float, np.ndarray]:
    """Effective rank (RankMe, Garrido et al. 2023): ``exp(-sum p_i log p_i)`` of singular values."""
    mat = x.reshape(-1, x.shape[-1]).astype(np.float64)
    if mat.shape[0] > max_rows:                                   # uniform stride keeps SVD fast on large splits
        idx = np.linspace(0, mat.shape[0] - 1, max_rows, dtype=int)
        mat = mat[idx]
    sv = np.linalg.svd(mat, compute_uv=False)
    p = sv / (sv.sum() + 1e-12)
    rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    return rank, rank / max(mat.shape[1], 1), sv


def _mean_token_cosine_sim(K_all: np.ndarray) -> float:
    """Mean off-diagonal cosine similarity between tokens inside the same state ``(N, n_K, d_K)``."""
    n_K = K_all.shape[1]
    if n_K < 2:
        return 0.0
    x = K_all.astype(np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    x = x / np.maximum(norms, 1e-12)
    gram = np.einsum("nid,njd->nij", x, x)                        # (N, n_K, n_K)
    mask = ~np.eye(n_K, dtype=bool)
    return float(gram[:, mask].mean())


def _compute_collapse_metrics(
    episodes: list[_EpisodeData], mean_baseline: float, grounding_mode: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute collapse and readout-health signals from collected closed-loop states."""
    K_all = np.concatenate([ep.K_closed.numpy() for ep in episodes], axis=0)   # (N_frames, n_K, d_K)
    z_obs_all = np.concatenate([ep.z_obs for ep in episodes], axis=0)          # (N_trans, n_K, d_K)
    z_glob_parts = [ep.z_glob for ep in episodes if ep.z_glob is not None]
    z_glob_all = np.concatenate(z_glob_parts, axis=0) if z_glob_parts else None

    K_std_sum, K_std_vec = _per_dim_std_stats(K_all)
    z_obs_sum, z_obs_vec = _per_dim_std_stats(z_obs_all)
    if z_glob_all is not None:
        z_glob_sum, z_glob_vec = _per_dim_std_stats(z_glob_all)
    else:
        z_glob_sum, z_glob_vec = None, None

    rankme, rankme_ratio, sv = _rankme(K_all)
    token_cos = _mean_token_cosine_sim(K_all)

    n_kv = episodes[0].n_kv
    max_ent = math.log(max(n_kv, 1))
    ent_all = np.concatenate([ep.attn_ent for ep in episodes], axis=0)
    ent_k = np.concatenate([ep.attn_ent_k for ep in episodes], axis=0)
    ent_glob_parts = [ep.attn_ent_glob for ep in episodes if ep.attn_ent_glob is not None]
    ent_glob = np.concatenate(ent_glob_parts, axis=0) if ent_glob_parts else None

    summary: dict[str, Any] = {
        "K_std": K_std_sum,
        "z_obs_std": z_obs_sum,
        "z_glob_std": z_glob_sum,
        "K_rankme": rankme,
        "K_rankme_ratio": rankme_ratio,
        "K_dim": int(K_all.shape[-1]),
        "K_singular_values": [float(x) for x in sv],
        "K_token_cosine_sim": token_cos,
        "attn_n_kv": n_kv,
        "attn_entropy": float(ent_all.mean()),
        "attn_max_entropy": max_ent,
        "attn_entropy_normalized": float(ent_all.mean() / max_ent),
        "attn_k_entropy_normalized": float(ent_k.mean() / max_ent),
        "attn_glob_entropy_normalized": float(ent_glob.mean() / max_ent) if ent_glob is not None else None,
    }
    arrays: dict[str, np.ndarray] = {"K_std": K_std_vec, "z_obs_std": z_obs_vec, "singular_values": sv}
    if z_glob_vec is not None:
        arrays["z_glob_std"] = z_glob_vec

    if grounding_mode == "patch":
        rec_all = np.concatenate([ep.L_rec_viz for ep in episodes], axis=0)
        rec_mean = float(rec_all.mean())
        summary.update({
            "L_rec_viz_mean": rec_mean,
            "mean_patch_baseline_mse": mean_baseline,
            "L_rec_viz_over_baseline": float(rec_mean / max(mean_baseline, 1e-12)),
        })
    else:
        e_all = np.concatenate([ep.tgt_e.numpy() for ep in episodes], axis=0)      # (N_frames, d_target)
        e_hat_all = np.concatenate([ep.pred_e_hat for ep in episodes], axis=0)     # (N_trans, d_target)
        e_std_sum, e_std_vec = _per_dim_std_stats(e_all)
        e_rankme, e_rankme_ratio, e_sv = _rankme(e_all)
        e_l0_per_dim = (e_all > 0).mean(axis=0).astype(np.float64)                 # (d_target,)
        obs_mean = float(np.concatenate([ep.L_obs for ep in episodes], axis=0).mean())
        summary.update({
            "e_std": e_std_sum,
            "e_rankme": e_rankme,
            "e_rankme_ratio": e_rankme_ratio,
            "e_dim": int(e_all.shape[1]),
            "e_l0": float((e_all > 0).mean()),
            "e_hat_l0": float((e_hat_all > 0).mean()),
            "e_dead_l0_frac": float((e_l0_per_dim < 1e-3).mean()),
            "e_always_on_frac": float((e_l0_per_dim > 0.999).mean()),
            "L_obs_mean": obs_mean,
            "mean_target_baseline_mse": mean_baseline,
            "L_obs_over_baseline": float(obs_mean / max(mean_baseline, 1e-12)),
        })
        arrays.update({
            "e_all": e_all,
            "e_std": e_std_vec,
            "e_singular_values": e_sv,
            "e_l0_per_dim": e_l0_per_dim,
        })
    return summary, arrays


# --------------------------------------------------------- pose probes


def _eval_pos_probe(probe: _RidgeModel, X: np.ndarray, y_true: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate a 2D ridge position probe in board pixels (Euclidean RMSE, MAE, and R^2)."""
    y_pred = probe.predict(X)
    return _score_pos_predictions(y_pred, y_true), y_pred


def _eval_angle_probe(probe: _RidgeModel, X: np.ndarray, angles: np.ndarray) -> dict[str, float]:
    """Evaluate a (cos, sin) ridge orientation probe with wrapped angular error in degrees."""
    return _score_angle_predictions(probe.predict(X), angles)


def _pool_K_features(K: np.ndarray) -> np.ndarray:
    """Permutation-invariant token-set summary for linear probes: ``(N, n_K, d_K) -> (N, 4 * d_K)``.

    ``K`` is an unordered set of tokens initialized from fresh i.i.d. noise per
    episode and updated by permutation-equivariant P and C, so slot index ``i``
    carries no fixed meaning across episodes. Pooling ``[mean, max, min, std]``
    over the token axis keeps the probe strictly permutation-invariant while
    capturing both distributed (``mean``) and slot-localized (``max`` / ``min``
    / ``std``) pose encodings without overfitting random slot bindings.
    """
    K64 = K.astype(np.float64)                                    # (N, n_K, d_K)
    return np.concatenate(
        [K64.mean(axis=1), K64.max(axis=1), K64.min(axis=1), K64.std(axis=1)],
        axis=-1,
    )                                                             # (N, 4 * d_K)


def _evaluate_pose_probes(
    train_episodes: list[_EpisodeData], val_episodes: list[_EpisodeData],
    open_loop_pairs: dict[int, list[tuple[np.ndarray, np.ndarray]]], ridge: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[float]]]:
    """Fit permutation-invariant ridge pose probes on train K and evaluate on val closed-loop and open-loop K."""
    X_tr = _pool_K_features(np.concatenate([ep.K_closed.numpy() for ep in train_episodes], axis=0))
    S_tr = np.concatenate([ep.states for ep in train_episodes], axis=0)  # (N_tr, 7)
    X_va = _pool_K_features(np.concatenate([ep.K_closed.numpy() for ep in val_episodes], axis=0))
    S_va = np.concatenate([ep.states for ep in val_episodes], axis=0)    # (N_va, 7)

    pusher_probe = _fit_ridge(X_tr, S_tr[:, 0:2], ridge)          # agent x, y in board pixels
    block_probe = _fit_ridge(X_tr, S_tr[:, 2:4], ridge)           # T-block x, y in board pixels
    ang_tr = np.stack([np.cos(S_tr[:, 4]), np.sin(S_tr[:, 4])], axis=-1)
    angle_probe = _fit_ridge(X_tr, ang_tr, ridge)                 # T-block orientation (cos, sin)

    pusher_metrics, pusher_pred = _eval_pos_probe(pusher_probe, X_va, S_va[:, 0:2])
    block_metrics, block_pred = _eval_pos_probe(block_probe, X_va, S_va[:, 2:4])
    angle_metrics = _eval_angle_probe(angle_probe, X_va, S_va[:, 4])

    # Evaluate the same frozen probes along open-loop rollouts to track pose error in pixels vs. horizon.
    horizons = sorted(h for h, pairs in open_loop_pairs.items() if pairs)
    ol_probes: dict[str, list[float]] = {"probe_pusher_rmse_px": [], "probe_block_rmse_px": [], "probe_angle_mae_deg": []}
    for h in horizons:
        pairs = open_loop_pairs[h]
        X_h = _pool_K_features(np.stack([k for k, _ in pairs], axis=0))  # (N_h, 4 * d_K)
        S_h = np.stack([st for _, st in pairs], axis=0)
        ol_probes["probe_pusher_rmse_px"].append(_eval_pos_probe(pusher_probe, X_h, S_h[:, 0:2])[0]["rmse_px"])
        ol_probes["probe_block_rmse_px"].append(_eval_pos_probe(block_probe, X_h, S_h[:, 2:4])[0]["rmse_px"])
        ol_probes["probe_angle_mae_deg"].append(_eval_angle_probe(angle_probe, X_h, S_h[:, 4])["mae_deg"])

    summary = {
        "n_train_episodes": len(train_episodes),
        "n_train_states": int(X_tr.shape[0]),
        "n_val_states": int(X_va.shape[0]),
        "pusher_pos": pusher_metrics,
        "block_pos": block_metrics,
        "block_angle": angle_metrics,
    }
    scatter = {
        "pusher_true": S_va[:, 0:2], "pusher_pred": pusher_pred,
        "block_true": S_va[:, 2:4], "block_pred": block_pred,
    }
    return summary, scatter, ol_probes


def _resolve_probe_attn_heads(model: Any, override: int | None) -> int:
    """Choose the cross-attention probe head count: explicit override, else model's grounding/readout ``n_heads``.

    Tracks ``model.cfg.decoder.n_heads`` on ``kwm_patch`` and
    ``model.cfg.obs_head.n_heads`` on ``kwm_lp`` so the probe matches the
    grounding head's content-addressing capacity, falling back to
    ``proprio_readout.n_heads``, ``corrector.n_heads``, or ``4``. ``0``
    disables the probe.
    """
    if override is not None:
        return int(override)
    cfg = getattr(model, "cfg", None)
    for attr in ("decoder", "obs_head", "proprio_readout", "corrector"):
        n_heads = getattr(getattr(cfg, attr, None), "n_heads", None)
        if isinstance(n_heads, int) and n_heads >= 1:
            return n_heads
    return 4


class _CrossAttnPoseProbe(nn.Module):
    """Single-layer, no-MLP multi-head cross-attention probe over ``K`` for pusher, T-block, and angle.

    Runs three completely independent probes in one vectorized pass
    (``0 = pusher (x, y)``, ``1 = block (x, y)``, ``2 = block (cos, sin)``).
    For a static learned query ``q_h`` per head, arbitrary ``W_k`` and ``W_v``
    collapse algebraically into ``queries`` ``(3, H, d_K)`` and linear readout
    ``W_out`` ``(3, H * d_K, 2)``, keeping parameter count tiny while remaining
    strictly permutation-invariant and fully content-addressable over ``K``'s
    unordered token set.
    """

    def __init__(
        self, d_K: int, n_heads: int, k_scale: float,
        y_mu: np.ndarray, y_std: np.ndarray, generator: torch.Generator,
    ) -> None:
        super().__init__()
        self.d_K = d_K
        self.n_heads = n_heads
        self.inv_sqrt_d = 1.0 / math.sqrt(d_K)
        self.register_buffer("k_scale", torch.tensor(float(k_scale), dtype=torch.float32))
        self.register_buffer("y_mu", torch.as_tensor(y_mu, dtype=torch.float32))    # (3, 2)
        self.register_buffer("y_std", torch.as_tensor(y_std, dtype=torch.float32))  # (3, 2)
        # Small random queries break head symmetry; zero-init linear head starts at target mean.
        self.queries = nn.Parameter(torch.randn(3, n_heads, d_K, generator=generator) * 0.02)
        self.W_out = nn.Parameter(torch.zeros(3, n_heads * d_K, 2))
        self.b_out = nn.Parameter(torch.zeros(3, 2))

    def forward(self, K: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``K (B, n_K, d_K)`` -> ``(standardized_pred (B, 3, 2), attn (B, 3, H, n_K))``."""
        K_norm = K / self.k_scale                                 # unit global RMS regardless of K_norm
        logits = torch.einsum("bnd,thd->bthn", K_norm, self.queries) * self.inv_sqrt_d
        attn = torch.softmax(logits, dim=-1)                      # (B, 3, H, n_K)
        ctx = torch.einsum("bthn,bnd->bthd", attn, K_norm)        # (B, 3, H, d_K)
        pred = torch.einsum("btf,tfo->bto", ctx.reshape(K.shape[0], 3, -1), self.W_out) + self.b_out
        return pred, attn

    @torch.inference_mode()
    def predict(self, K: np.ndarray, device: torch.device, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Predict unnormalized targets ``(N, 3, 2)`` and attention weights ``(N, 3, H, n_K)`` as float64/float32 numpy."""
        preds, attns = [], []
        K_t = torch.from_numpy(np.ascontiguousarray(K, dtype=np.float32))
        # Disable any outer bf16 autocast (kwm/eval.py) so probe outputs stay fp32 and numpy-convertible on all devices.
        with torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, K_t.shape[0], batch_size):
                xb = K_t[start : start + batch_size].to(device)
                pb, ab = self.forward(xb)
                pb = pb * self.y_std + self.y_mu                  # invert target standardization
                preds.append(pb.float().cpu().numpy())
                attns.append(ab.float().cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.float64), np.concatenate(attns, axis=0)


def _fit_cross_attn_probes(
    K_train: np.ndarray, states_train: np.ndarray, n_heads: int, steps: int,
    seed: int, device: torch.device,
) -> _CrossAttnPoseProbe:
    """Fit the three 1-layer cross-attention pose probes in fp32 with AdamW + cosine decay."""
    K_tr = np.ascontiguousarray(K_train, dtype=np.float32)        # (N, n_K, d_K)
    Y_tr = _pack_pose_targets(states_train)                       # (N, 3, 2)
    k_scale = max(float(np.sqrt(np.mean(K_tr.astype(np.float64) ** 2))), 1e-6)
    y_mu = Y_tr.mean(axis=0)                                      # (3, 2)
    y_std = np.maximum(Y_tr.std(axis=0), 1e-6)                    # (3, 2): never divide by zero on constant targets
    Y_norm = (Y_tr - y_mu) / y_std                                # standardized targets (N, 3, 2)

    # Exit inference_mode and disable any outer bf16 autocast (kwm/eval.py) before creating parameters or running
    # backward(): running probe autograd and AdamW inside CUDA bf16 autocast can destabilize the linear readout.
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
        gen = torch.Generator().manual_seed(derive_seed(seed, "probe_attn"))
        probe = _CrossAttnPoseProbe(K_tr.shape[-1], n_heads, k_scale, y_mu, y_std, gen).to(device)
        K_dev = torch.from_numpy(K_tr).to(device)
        Y_dev = torch.from_numpy(Y_norm).to(device)

        n = K_dev.shape[0]
        batch_size = min(256, n)
        base_lr = 1e-2
        opt = torch.optim.AdamW(
            [
                {"params": [probe.queries, probe.W_out], "weight_decay": 1e-2},
                {"params": [probe.b_out], "weight_decay": 0.0},
            ],
            lr=base_lr,
        )
        for step in range(steps):
            # Cosine decay down to 5% of base_lr so queries sharpen early and settle cleanly.
            frac = step / max(steps - 1, 1)
            lr = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            if batch_size < n:
                idx = torch.randint(0, n, (batch_size,), generator=gen).to(device)
                xb, yb = K_dev[idx], Y_dev[idx]
            else:
                xb, yb = K_dev, Y_dev
            opt.zero_grad(set_to_none=True)
            pred, _ = probe(xb)
            # Sum across the 3 independent targets (mean over batch and 2 coords) so each target gets full gradient scale.
            loss = ((pred - yb) ** 2).mean(dim=(0, 2)).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()
    probe.eval()
    return probe


def _evaluate_cross_attn_probes(
    train_episodes: list[_EpisodeData], val_episodes: list[_EpisodeData],
    open_loop_pairs: dict[int, list[tuple[np.ndarray, np.ndarray]]],
    n_heads: int, steps: int, seed: int, device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[float]]]:
    """Fit 1-layer cross-attention pose probes on train K and evaluate on val closed-loop and open-loop K."""
    K_tr = np.concatenate([ep.K_closed.numpy() for ep in train_episodes], axis=0)
    S_tr = np.concatenate([ep.states for ep in train_episodes], axis=0)
    K_va = np.concatenate([ep.K_closed.numpy() for ep in val_episodes], axis=0)
    S_va = np.concatenate([ep.states for ep in val_episodes], axis=0)

    probe = _fit_cross_attn_probes(K_tr, S_tr, n_heads=n_heads, steps=steps, seed=seed, device=device)
    pred_va, attn_va = probe.predict(K_va, device)                # (N_va, 3, 2), (N_va, 3, H, n_K)

    # Weight each head's attention by its readout norm ||W_out[t, h]||_F so unused heads don't dilute slot focus or overlap.
    w_blocks = probe.W_out.detach().float().cpu().numpy().reshape(3, n_heads, probe.d_K, 2)
    head_norms = np.linalg.norm(w_blocks, axis=(2, 3))            # (3, H)
    norm_sums = head_norms.sum(axis=-1, keepdims=True)
    head_weights = np.where(norm_sums > 1e-12, head_norms / np.maximum(norm_sums, 1e-12), 1.0 / n_heads)  # (3, H)

    n_K = K_va.shape[1]
    max_ent = math.log(n_K) if n_K > 1 else 1.0
    ent = -(attn_va * np.log(np.clip(attn_va, 1e-12, 1.0))).sum(axis=-1)  # (N_va, 3, H)
    norm_ent = ((ent / max_ent) * head_weights[None, :, :]).sum(axis=-1).mean(axis=0)  # (3,)

    # Readout-weighted slot distributions for pusher vs. T-block: histogram intersection in [0, 1] (0 = disjoint slots).
    p_slots = np.einsum("h,nhk->nk", head_weights[0], attn_va[:, 0])      # (N_va, n_K)
    b_slots = np.einsum("h,nhk->nk", head_weights[1], attn_va[:, 1])      # (N_va, n_K)
    slot_overlap = float(np.minimum(p_slots, b_slots).sum(axis=-1).mean())

    pusher_metrics = {**_score_pos_predictions(pred_va[:, 0], S_va[:, 0:2]), "attn_entropy_normalized": float(norm_ent[0])}
    block_metrics = {**_score_pos_predictions(pred_va[:, 1], S_va[:, 2:4]), "attn_entropy_normalized": float(norm_ent[1])}
    angle_metrics = {**_score_angle_predictions(pred_va[:, 2], S_va[:, 4]), "attn_entropy_normalized": float(norm_ent[2])}

    horizons = sorted(h for h, pairs in open_loop_pairs.items() if pairs)
    ol_probes: dict[str, list[float]] = {
        "attn_probe_pusher_rmse_px": [], "attn_probe_block_rmse_px": [], "attn_probe_angle_mae_deg": [],
    }
    for h in horizons:
        pairs = open_loop_pairs[h]
        K_h = np.stack([k for k, _ in pairs], axis=0)             # (N_h, n_K, d_K)
        S_h = np.stack([st for _, st in pairs], axis=0)
        pred_h, _ = probe.predict(K_h, device)
        ol_probes["attn_probe_pusher_rmse_px"].append(_score_pos_predictions(pred_h[:, 0], S_h[:, 0:2])["rmse_px"])
        ol_probes["attn_probe_block_rmse_px"].append(_score_pos_predictions(pred_h[:, 1], S_h[:, 2:4])["rmse_px"])
        ol_probes["attn_probe_angle_mae_deg"].append(_score_angle_predictions(pred_h[:, 2], S_h[:, 4])["mae_deg"])

    summary = {
        "n_heads": n_heads,
        "steps": steps,
        "pusher_pos": pusher_metrics,
        "block_pos": block_metrics,
        "block_angle": angle_metrics,
        "pusher_block_attn_overlap": slot_overlap,
    }
    scatter = {
        "pusher_true": S_va[:, 0:2], "pusher_pred": pred_va[:, 0],
        "block_true": S_va[:, 2:4], "block_pred": pred_va[:, 1],
    }
    return summary, scatter, ol_probes


# ------------------------------------------------------------ plotting


def _active_density(e_all: np.ndarray, hi: float, bins: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Histogram density of the active coordinates ``0 < e <= hi`` -> ``(edges (bins + 1,), density (bins,))``.

    Normalized by *all* coordinates, zeros included, so the bars' total area is
    the active fraction ``l0`` rather than 1. That is the scale of the
    un-rescaled positive tail ``_lp_target_pdf_and_l0`` returns, so the two can
    share one axis.
    """
    counts, edges = np.histogram(e_all[e_all > 0], bins=bins, range=(0.0, hi))
    return edges, counts / (max(e_all.size, 1) * np.diff(edges))  # count -> fraction of all coordinates -> per unit value


def _lp_target_pdf_and_l0(rdmreg_cfg: Any, xs: np.ndarray) -> tuple[np.ndarray, float, str] | None:
    """Analytical positive-tail (or full) target PDF on ``xs`` and expected active fraction ``l0`` for plotting."""
    if rdmreg_cfg is None:
        return None
    from kwm.models.kwm_lp.rdmreg import resolve_rdmreg_params  # lazy: keeps diagnostics free of kwm_lp for kwm_patch

    prior = str(rdmreg_cfg.prior)
    rectify = bool(rdmreg_cfg.rectify)
    mu = float(rdmreg_cfg.mu)
    scale = None if rdmreg_cfg.scale is None else float(rdmreg_cfg.scale)
    eff_mu, eff_scale = resolve_rdmreg_params(prior, rectify, mu, scale)

    if prior == "laplace":
        pdf = (0.5 / eff_scale) * np.exp(-np.abs(xs - eff_mu) / eff_scale)
        target_l0 = (0.5 * math.exp(eff_mu / eff_scale) if eff_mu <= 0.0 else 1.0 - 0.5 * math.exp(-eff_mu / eff_scale))
        label = f"{'Rectified ' if rectify else ''}Laplace(mu={eff_mu:.2f}, b={eff_scale:.2f})"
    else:
        pdf = np.exp(-0.5 * ((xs - eff_mu) / eff_scale) ** 2) / (eff_scale * math.sqrt(2.0 * math.pi))
        target_l0 = 0.5 * (1.0 + math.erf(eff_mu / (eff_scale * math.sqrt(2.0))))
        label = f"{'Rectified ' if rectify else ''}Gaussian(mu={eff_mu:.2f}, s={eff_scale:.2f})"
    if not rectify:
        target_l0 = 1.0
    return pdf, float(target_l0), label


def _lp_target_pos_frac_and_std(rdmreg_cfg: Any) -> tuple[float, float] | None:
    """Exact ``(P(X > 0), std(Y))`` of the resolved RDMReg target prior for diagnostic reference lines."""
    if rdmreg_cfg is None:
        return None
    from kwm.models.kwm_lp.rdmreg import rectified_moments, resolve_rdmreg_params  # lazy: keeps diagnostics free of kwm_lp

    prior = str(rdmreg_cfg.prior)
    rectify = bool(rdmreg_cfg.rectify)
    mu = float(rdmreg_cfg.mu)
    scale = None if rdmreg_cfg.scale is None else float(rdmreg_cfg.scale)
    eff_mu, eff_scale = resolve_rdmreg_params(prior, rectify, mu, scale)
    if prior == "laplace":
        pos_frac = 0.5 * math.exp(eff_mu / eff_scale) if eff_mu <= 0.0 else 1.0 - 0.5 * math.exp(-eff_mu / eff_scale)
    else:
        pos_frac = 0.5 * (1.0 + math.erf(eff_mu / (eff_scale * math.sqrt(2.0))))
    _, var = rectified_moments(prior, rectify, eff_mu, eff_scale)
    return float(pos_frac), float(math.sqrt(max(var, 0.0)))


def _write_plots(out_dir: Path, closed_loop: dict[str, Any], open_loop: dict[str, Any],
                 collapse: dict[str, Any], collapse_arrays: dict[str, np.ndarray],
                 probes: dict[str, Any] | None, probe_scatter: dict[str, Any] | None,
                 episodes: list[_EpisodeData], val_trajs: PushTTrajectories,
                 train_window_len: int, rollout_steps: int, n_error_maps: int,
                 grounding_mode: str, rdmreg_cfg: Any = None) -> dict[str, str]:
    """Write the four diagnostic PNG figures into ``out_dir`` and return their paths."""
    import matplotlib                                           # imported lazily so non-plotting code stays light
    matplotlib.use("Agg")                                       # headless backend for servers and CI
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    # 1. Closed-loop stability vs. episode step t.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    s0 = np.array(closed_loop["steps"])
    s1 = np.array(closed_loop["transition_steps"])

    def _band(ax, x, mean, std, label, color):
        m, sd = np.array(mean), np.array(std)
        ax.plot(x, m, label=label, color=color, linewidth=1.6)
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.18, linewidth=0)

    ax = axes[0, 0]
    _band(ax, s1, closed_loop["delta_K_norm_mean"], closed_loop["delta_K_norm_std"], "delta_K_norm", "C0")
    ax.axvline(train_window_len - 1, color="grey", linestyle="--", label=f"train window ({train_window_len})")
    ax.set_title("Correction Size ||delta_K|| vs. Episode Step")
    ax.set_xlabel("Model Step t")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[0, 1]
    if grounding_mode == "patch":
        _band(ax, s0, closed_loop["L_rec_viz_mean"], closed_loop["L_rec_viz_std"], "L_rec_viz", "C1")
        _band(ax, s0, closed_loop["L_prop_mean"], closed_loop["L_prop_std"], "L_prop", "C2")
        ax.set_title("Closed-Loop Reconstruction Error vs. Step")
    else:
        _band(ax, s1, closed_loop["L_obs_mean"], closed_loop["L_obs_std"], "L_obs (H(K_hat) vs E(O_vis))", "C1")
        _band(ax, s0, closed_loop["L_obs_post_mean"], closed_loop["L_obs_post_std"], "L_obs_post (H(K) vs E(O_vis))", "C2")
        if "L_prop_mean" in closed_loop:
            _band(ax, s0, closed_loop["L_prop_mean"], closed_loop["L_prop_std"], "L_prop (D_prop(K))", "C0")
        ax.set_title("Closed-Loop Grounding Error vs. Step")
    ax.axvline(train_window_len - 1, color="grey", linestyle="--")
    ax.set_xlabel("Model Step t")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 0]
    _band(ax, s0, closed_loop["K_norm_mean"], closed_loop["K_norm_std"], "||K_t|| (after C)", "C3")
    _band(ax, s1, closed_loop["K_hat_norm_mean"], closed_loop["K_hat_norm_std"], "||K_hat_t|| (after P)", "C4")
    ax.axvline(train_window_len - 1, color="grey", linestyle="--")
    ax.set_title("Token Norm Stability (Scale Drift)")
    ax.set_xlabel("Model Step t")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 1]
    _band(ax, s1, closed_loop["d_dyn_mean"], closed_loop["d_dyn_std"], "d_dyn (K_hat vs K)", "C5")
    ax.plot(s1, closed_loop["attn_entropy_norm_mean"], label="attn entropy / log(n_kv)", color="C6", linewidth=1.6)
    ax.axvline(train_window_len - 1, color="grey", linestyle="--")
    ax.set_title("Dynamics Gap & Readout Entropy")
    ax.set_xlabel("Model Step t")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    fig.suptitle("Closed-Loop Filter Stability Over Full Episodes", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p_closed = out_dir / "closed_loop.png"
    fig.savefig(p_closed, dpi=150); plt.close(fig)
    written["closed_loop"] = str(p_closed)

    # 2. Open-loop rollout error vs. horizon h = 1..H.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    hs = np.array(open_loop["horizons"])

    if grounding_mode == "patch":
        ax = axes[0, 0]
        _band(ax, hs, open_loop["visual_mse"], open_loop["visual_mse_std"], "K-WM open-loop", "C0")
        ax.plot(hs, open_loop["persist_visual_mse"], "--", color="C1", label="persistence (last obs)")
        ax.plot(hs, open_loop["mean_visual_mse"], ":", color="grey", label="mean obs baseline")
        if rollout_steps > 0:
            ax.axvline(rollout_steps, color="grey", linestyle="--", alpha=0.7, label=f"train rollout ({rollout_steps})")
        ax.set_title("Open-Loop Visual Error vs. Horizon")
        ax.set_xlabel("Horizon h (model steps)"); ax.set_ylabel("Visual MSE")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    else:
        ax = axes[0, 0]
        _band(ax, hs, open_loop["obs_mse"], open_loop["obs_mse_std"], "K-WM-Lp open-loop", "C0")
        ax.plot(hs, open_loop["persist_obs_mse"], "--", color="C1", label="persistence (last E(O_vis))")
        ax.plot(hs, open_loop["mean_obs_mse"], ":", color="grey", label="mean target baseline")
        if rollout_steps > 0:
            ax.axvline(rollout_steps, color="grey", linestyle="--", alpha=0.7, label=f"train rollout ({rollout_steps})")
        ax.set_title("Open-Loop Visual Target Error (H(K_open) vs. E(O_vis))")
        ax.set_xlabel("Horizon h (model steps)"); ax.set_ylabel("Target MSE")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[0, 1]
    if "proprio_mse" in open_loop:
        _band(ax, hs, open_loop["proprio_mse"], open_loop["proprio_mse_std"], "K-WM open-loop", "C0")
        ax.plot(hs, open_loop["persist_proprio_mse"], "--", color="C1", label="persistence (last obs)")
        ax.plot(hs, open_loop["mean_proprio_mse"], ":", color="grey", label="mean obs baseline")
        if rollout_steps > 0:
            ax.axvline(rollout_steps, color="grey", linestyle="--", alpha=0.7)
        ax.set_title("Open-Loop Proprioception Error vs. Horizon")
        ax.set_xlabel("Horizon h (model steps)"); ax.set_ylabel("Proprio MSE")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    else:
        obs_arr = np.array(open_loop["obs_mse"], dtype=np.float64)
        mean_arr = np.maximum(np.array(open_loop["mean_obs_mse"], dtype=np.float64), 1e-12)
        per_arr = np.maximum(np.array(open_loop["persist_obs_mse"], dtype=np.float64), 1e-12)
        ax.plot(hs, obs_arr / mean_arr, "-o", markersize=3.2, color="C0", label="obs_mse / mean baseline")
        ax.plot(hs, obs_arr / per_arr, "--s", markersize=3.2, color="C1", label="obs_mse / persistence")
        ax.axhline(1.0, color="grey", linestyle=":", linewidth=1.0)
        if rollout_steps > 0:
            ax.axvline(rollout_steps, color="grey", linestyle="--", alpha=0.7)
        ax.set_title("Normalized Open-Loop Target Error Ratio (< 1 Beats Baseline)")
        ax.set_xlabel("Horizon h (model steps)"); ax.set_ylabel("Error Ratio")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 0]
    _band(ax, hs, open_loop["K_drift"], open_loop["K_drift_std"], "d(K_open, K_closed)", "C3")
    ax2 = ax.twinx()
    ax2.plot(hs, open_loop["K_norm"], "--", color="C4", label="||K_open||")
    ax2.set_ylabel("||K_open||", color="C4")
    if rollout_steps > 0:
        ax.axvline(rollout_steps, color="grey", linestyle="--", alpha=0.7)
    ax.set_title("Open-Loop Latent Drift & Token Norm")
    ax.set_xlabel("Horizon h (model steps)"); ax.set_ylabel("d(K_open, K_closed)", color="C3")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    if "probe_pusher_rmse_px" in open_loop:
        has_attn = "attn_probe_pusher_rmse_px" in open_loop
        ridge_style = "--o" if has_attn else "-o"
        ridge_block = "--s" if has_attn else "-s"
        ax.plot(hs, open_loop["probe_pusher_rmse_px"], ridge_style, markersize=3.2, alpha=0.8,
                label="pusher ridge (px)", color="C0")
        ax.plot(hs, open_loop["probe_block_rmse_px"], ridge_block, markersize=3.2, alpha=0.8,
                label="T-block ridge (px)", color="C2")
        if has_attn:
            ax.plot(hs, open_loop["attn_probe_pusher_rmse_px"], "-o", markersize=3.5,
                    label="pusher x-attn (px)", color="C0")
            ax.plot(hs, open_loop["attn_probe_block_rmse_px"], "-s", markersize=3.5,
                    label="T-block x-attn (px)", color="C2")
        if rollout_steps > 0:
            ax.axvline(rollout_steps, color="grey", linestyle="--", alpha=0.7)
        ax.set_title("Frozen Pose Probe Error Along Open-Loop Rollout")
        ax.set_xlabel("Horizon h (model steps)"); ax.set_ylabel("Position RMSE (px)")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "Pose probes disabled\n(suite.probe_episodes=0)", ha="center", va="center")
        ax.set_axis_off()

    fig.suptitle("Open-Loop Prediction Error vs. Horizon", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p_open = out_dir / "open_loop.png"
    fig.savefig(p_open, dpi=150); plt.close(fig)
    written["open_loop"] = str(p_open)

    # 3. Collapse signals & pose probes (pooled ridge + 1-layer cross-attention).
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    ax = axes[0, 0]
    for name, color in (("K_std", "C0"), ("z_obs_std", "C1"), ("z_glob_std", "C2"), ("e_std", "C4")):
        if name in collapse_arrays:
            vals = np.sort(collapse_arrays[name])
            ax.plot(np.linspace(0, 100, len(vals)), vals, label=name.removesuffix("_std"), color=color, linewidth=1.6)
    ax.set_title("Sorted Per-Dimension Std")
    ax.set_xlabel("Feature Percentile (%)"); ax.set_ylabel("Std Across States")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[0, 1]
    sv = collapse_arrays["singular_values"]
    ax.plot(np.arange(1, len(sv) + 1), sv / max(sv[0], 1e-12), color="C3", linewidth=1.6)
    ax.set_yscale("log")
    ax.set_title(f"K Singular Values (RankMe={collapse['K_rankme']:.1f}/{collapse['K_dim']}, cos={collapse['K_token_cosine_sim']:.2f})")
    ax.set_xlabel("Singular Value Index"); ax.set_ylabel("Normalized Singular Value")
    ax.grid(True, alpha=0.3)

    def _scatter_pose(ax, metrics: dict[str, Any], scat: dict[str, Any], title: str) -> None:
        pt, pp = scat["pusher_true"], scat["pusher_pred"]
        bt, bp = scat["block_true"], scat["block_pred"]
        ax.scatter(pt[:, 0], pp[:, 0], s=8, alpha=0.45, color="C0",
                   label=f"pusher x (RMSE {metrics['pusher_pos']['rmse_px']:.1f}px)")
        ax.scatter(bt[:, 0], bp[:, 0], s=8, alpha=0.45, color="C2",
                   label=f"T-block x (RMSE {metrics['block_pos']['rmse_px']:.1f}px)")
        lo = float(min(pt[:, 0].min(), bt[:, 0].min()))
        hi = float(max(pt[:, 0].max(), bt[:, 0].max()))
        ax.plot([lo, hi], [lo, hi], "--", color="grey", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("True x (px)"); ax.set_ylabel("Probe Predicted x (px)")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 0]
    if probes is not None and probe_scatter is not None:
        _scatter_pose(ax, probes, probe_scatter,
                      f"Val Pose Probes: Pooled Ridge (angle MAE {probes['block_angle']['mae_deg']:.1f} deg)")
    else:
        ax.text(0.5, 0.5, "Pose probes disabled", ha="center", va="center")
        ax.set_axis_off()

    ax = axes[1, 1]
    attn_metrics = probes.get("cross_attn") if probes is not None else None
    attn_scat = probe_scatter.get("cross_attn") if probe_scatter is not None else None
    if attn_metrics is not None and attn_scat is not None:
        _scatter_pose(
            ax, attn_metrics, attn_scat,
            f"Val Pose Probes: Cross-Attn H={attn_metrics['n_heads']} "
            f"(angle {attn_metrics['block_angle']['mae_deg']:.1f} deg, overlap {attn_metrics['pusher_block_attn_overlap']:.2f})",
        )
    else:
        msg = "Cross-attention probes disabled" if probes is not None else "Pose probes disabled"
        ax.text(0.5, 0.5, msg, ha="center", va="center")
        ax.set_axis_off()

    fig.suptitle("Representation Health, RankMe & Pose Probes", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p_col = out_dir / "collapse_and_probes.png"
    fig.savefig(p_col, dpi=150); plt.close(fig)
    written["collapse_and_probes"] = str(p_col)

    # 4. Variant-specific grounding health figure: patch error maps (kwm_patch) or Lp target health (kwm_lp).
    if grounding_mode == "patch":
        all_pmse = np.concatenate([ep.patch_mse for ep in episodes], axis=0)  # (N_frames, P)
        n_patches = all_pmse.shape[1]
        side = int(round(math.sqrt(n_patches)))
        if side * side == n_patches:
            samples: list[tuple[str, np.ndarray, np.ndarray | None]] = [
                ("Mean Val Patch MSE", all_pmse.mean(axis=0).reshape(side, side), None)
            ]
            # Pick up to n_error_maps evenly spaced frames across the evaluated validation episodes.
            if n_error_maps > 0:
                flat_refs = [(ep, t) for ep in episodes for t in range(ep.patch_mse.shape[0])]
                picks = np.linspace(0, len(flat_refs) - 1, min(n_error_maps, len(flat_refs)), dtype=int)
                for idx in picks:
                    ep, t = flat_refs[int(idx)]
                    grid = ep.patch_mse[t].reshape(side, side)
                    rgb = None
                    vp = val_trajs.video_path(ep.ep_idx)
                    if vp.exists():
                        rgb = read_video(vp, frames=[int(ep.env_frames[t])])[0]
                    samples.append((f"ep {ep.ep_idx} step {t}", grid, rgb))

            n_rows = len(samples)
            has_rgb = any(rgb is not None for _, _, rgb in samples)
            n_cols = 3 if has_rgb else 1
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.6 * n_rows), squeeze=False)
            for r, (title, grid, rgb) in enumerate(samples):
                if n_cols == 1:
                    im = axes[r, 0].imshow(grid, cmap="inferno")
                    axes[r, 0].set_title(title); axes[r, 0].axis("off")
                    fig.colorbar(im, ax=axes[r, 0], fraction=0.046, pad=0.04)
                else:
                    if rgb is not None:
                        axes[r, 0].imshow(rgb); axes[r, 0].set_title(f"{title} (RGB)")
                        axes[r, 0].axis("off")
                        im = axes[r, 1].imshow(grid, cmap="inferno")
                        axes[r, 1].set_title("Patch MSE"); axes[r, 1].axis("off")
                        fig.colorbar(im, ax=axes[r, 1], fraction=0.046, pad=0.04)
                        # Upsample patch grid to RGB resolution and overlay to show where error sits on the board.
                        up = cv2.resize(grid.astype(np.float32), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                        axes[r, 2].imshow(rgb)
                        axes[r, 2].imshow(up, cmap="inferno", alpha=0.55)
                        axes[r, 2].set_title("Overlay"); axes[r, 2].axis("off")
                    else:
                        axes[r, 0].axis("off")
                        im = axes[r, 1].imshow(grid, cmap="inferno")
                        axes[r, 1].set_title(title); axes[r, 1].axis("off")
                        fig.colorbar(im, ax=axes[r, 1], fraction=0.046, pad=0.04)
                        axes[r, 2].axis("off")
            fig.suptitle("Spatial Patch Reconstruction Error Maps", fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            p_map = out_dir / "patch_error_map.png"
            fig.savefig(p_map, dpi=150); plt.close(fig)
            written["patch_error_map"] = str(p_map)
    else:
        e_all = collapse_arrays["e_all"].reshape(-1)
        e_l0_dim = np.sort(collapse_arrays["e_l0_per_dim"])
        e_sv = collapse_arrays["e_singular_values"]
        e_std_vec = np.sort(collapse_arrays["e_std"])

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        # [0, 0] Empirical marginal of e overlaid with the analytical target prior.
        ax = axes[0, 0]
        is_rect = bool(getattr(rdmreg_cfg, "rectify", True))
        if is_rect:
            pos = e_all[e_all > 0]
            hi = float(np.percentile(pos, 99.5)) if pos.size > 0 else 4.0
            hi = max(hi, 1.0)
            xs = np.linspace(0.0, hi, 200)
            if pos.size > 0:
                edges, density = _active_density(e_all, hi)
                ax.bar(edges[:-1], density, width=np.diff(edges), align="edge", alpha=0.55, color="C0",
                       label=f"empirical e > 0 (l0={collapse['e_l0']:.2f})")
            prior_info = _lp_target_pdf_and_l0(rdmreg_cfg, xs)
            if prior_info is not None:
                pdf, target_l0, label = prior_info
                ax.plot(xs, pdf, color="C3", linewidth=1.8, label=label)
                ax.set_title(f"Target Marginal e > 0 (zero mass={1.0 - collapse['e_l0']:.2f}, target={1.0 - target_l0:.2f})")
            else:
                ax.set_title(f"Target Marginal e > 0 (zero mass={1.0 - collapse['e_l0']:.2f})")
        else:
            lo = float(np.percentile(e_all, 0.5))
            hi = float(np.percentile(e_all, 99.5))
            if hi <= lo:
                lo, hi = lo - 1.0, hi + 1.0
            xs = np.linspace(lo, hi, 200)
            ax.hist(e_all, bins=50, range=(lo, hi), density=True, alpha=0.55, color="C0", label="empirical e")
            prior_info = _lp_target_pdf_and_l0(rdmreg_cfg, xs)
            if prior_info is not None:
                pdf, _, label = prior_info
                ax.plot(xs, pdf, color="C3", linewidth=1.8, label=label)
            ax.set_title("Target Marginal Distribution e")
        ax.set_xlabel("Coordinate Value"); ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        # [0, 1] Per-dimension active (or positive, for dense priors) fraction sorted across d_target coordinates.
        ax = axes[0, 1]
        pos_std_ref = _lp_target_pos_frac_and_std(rdmreg_cfg)
        if is_rect:
            ax.plot(np.arange(1, len(e_l0_dim) + 1), e_l0_dim, color="C1", linewidth=1.6,
                    label=f"e l0 (mean={collapse['e_l0']:.2f}, e_hat={collapse['e_hat_l0']:.2f})")
            if pos_std_ref is not None:
                ax.axhline(pos_std_ref[0], color="grey", linestyle="--", label=f"target l0 ({pos_std_ref[0]:.2f})")
            ax.set_title(f"Per-Dimension Active Fraction (dead={collapse['e_dead_l0_frac']:.1%}, on={collapse['e_always_on_frac']:.1%})")
            ax.set_ylabel("Fraction Active (e > 0)")
        else:
            ax.plot(np.arange(1, len(e_l0_dim) + 1), e_l0_dim, color="C1", linewidth=1.6,
                    label=f"e > 0 (mean={collapse['e_l0']:.2f}, e_hat={collapse['e_hat_l0']:.2f})")
            if pos_std_ref is not None:
                ax.axhline(pos_std_ref[0], color="grey", linestyle="--", label=f"target P(e > 0) ({pos_std_ref[0]:.2f})")
            ax.set_title(f"Per-Dimension Positive Fraction (<=0: {collapse['e_dead_l0_frac']:.1%}, >0: {collapse['e_always_on_frac']:.1%})")
            ax.set_ylabel("Fraction Positive (e > 0)")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("Sorted Target Dimension")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        # [1, 0] Normalized singular values of e (RankMe).
        ax = axes[1, 0]
        ax.plot(np.arange(1, len(e_sv) + 1), e_sv / max(e_sv[0], 1e-12), color="C3", linewidth=1.6)
        ax.set_yscale("log")
        ax.set_title(f"Target e Singular Values (RankMe={collapse['e_rankme']:.1f}/{collapse['e_dim']})")
        ax.set_xlabel("Singular Value Index"); ax.set_ylabel("Normalized Singular Value")
        ax.grid(True, alpha=0.3)

        # [1, 1] Sorted per-dimension std of e against the exact resolved prior std (1.0 when scale=None).
        ax = axes[1, 1]
        ax.plot(np.linspace(0, 100, len(e_std_vec)), e_std_vec, color="C4", linewidth=1.6,
                label=f"e std (mean={collapse['e_std']['mean']:.2f}, min={collapse['e_std']['min']:.2f})")
        target_std = 1.0 if pos_std_ref is None else pos_std_ref[1]
        ax.axhline(target_std, color="grey", linestyle="--", label=f"target std ({target_std:.2f})")
        ax.set_title("Target e Sorted Per-Dimension Std")
        ax.set_xlabel("Feature Percentile (%)"); ax.set_ylabel("Std Across States")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        fig.suptitle("Lp Target Space Health (E(O_vis) vs. RDMReg Prior)", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        p_lp = out_dir / "lp_target_health.png"
        fig.savefig(p_lp, dpi=150); plt.close(fig)
        written["lp_target_health"] = str(p_lp)

    return written


# --------------------------------------------------------------- entry


def run(cfg, model, device: torch.device) -> dict[str, Any]:
    """Run all K-WM diagnostics on held-out episodes, write PNGs when enabled, and return the results dict."""
    t_total = time.perf_counter()
    s, grounding_mode = _validate_inputs(cfg, model)
    model.eval()                                                  # dropout and train-time noise off

    train_window_len, frameskip = model.train_window()
    rollout_steps = int(getattr(getattr(model, "cfg", None), "loss", None).rollout_steps) if hasattr(getattr(model, "cfg", None), "loss") else 0
    rdmreg_cfg = getattr(getattr(model, "cfg", None), "rdmreg", None)

    t_load = time.perf_counter()
    with stage("[diagnostics] loading validation trajectories"):
        val_trajs = _load_trajs(cfg.data, "val", s.n_episodes)
    val_load_seconds = time.perf_counter() - t_load

    t_cl = time.perf_counter()
    with stage(f"[diagnostics] closed-loop filter on {len(val_trajs)} validation episodes"):
        val_episodes: list[_EpisodeData] = []
        for i in range(len(val_trajs)):
            ep = _run_closed_loop_episode(
                model, val_trajs, i, frameskip, s.max_steps, device, s.seed, "val",
                collect_details=True, grounding_mode=grounding_mode,
            )
            if ep is not None:
                val_episodes.append(ep)
    closed_loop_seconds = time.perf_counter() - t_cl
    if not val_episodes:
        raise ValueError(f"no validation episodes had at least 2 model steps (frameskip={frameskip})")

    closed_loop = _aggregate_step_curves(val_episodes, train_window_len, grounding_mode)

    t_ol = time.perf_counter()
    with stage(f"[diagnostics] open-loop rollouts (horizon={s.open_loop_horizon})"):
        open_loop, open_loop_pairs, mean_baseline = _evaluate_open_loop(
            model, val_episodes, s.open_loop_horizon, s.n_rollout_starts, device, grounding_mode,
        )
    open_loop_seconds = time.perf_counter() - t_ol

    t_col = time.perf_counter()
    collapse, collapse_arrays = _compute_collapse_metrics(val_episodes, mean_baseline, grounding_mode)
    collapse_seconds = time.perf_counter() - t_col

    probes = None
    probe_scatter = None
    n_train_probe_episodes = 0
    probes_seconds = 0.0
    if s.probe_episodes > 0:
        t_probes = time.perf_counter()
        with stage(f"[diagnostics] fitting pose probes on up to {s.probe_episodes} train episodes"):
            train_trajs = _load_trajs(cfg.data, "train", s.probe_episodes)
            train_episodes: list[_EpisodeData] = []
            for i in range(len(train_trajs)):
                ep = _run_closed_loop_episode(
                    model, train_trajs, i, frameskip, s.max_steps, device, s.seed, "train",
                    collect_details=False, grounding_mode=grounding_mode,
                )
                if ep is not None:
                    train_episodes.append(ep)
            n_train_probe_episodes = len(train_episodes)
            if train_episodes:
                probes, probe_scatter, ol_probes = _evaluate_pose_probes(
                    train_episodes, val_episodes, open_loop_pairs, s.probe_ridge,
                )
                open_loop.update(ol_probes)
                attn_heads = _resolve_probe_attn_heads(model, s.probe_attn_heads)
                if attn_heads > 0:
                    attn_summary, attn_scatter, ol_attn = _evaluate_cross_attn_probes(
                        train_episodes, val_episodes, open_loop_pairs,
                        n_heads=attn_heads, steps=s.probe_attn_steps, seed=s.seed, device=device,
                    )
                    probes["cross_attn"] = attn_summary
                    probe_scatter["cross_attn"] = attn_scatter
                    open_loop.update(ol_attn)
                else:
                    probes["cross_attn"] = None
        probes_seconds = time.perf_counter() - t_probes

    plots: dict[str, str] = {}
    artifacts_dir: str | None = None
    plot_seconds = 0.0
    if s.visualize and cfg.out_stem is not None:
        out_dir = Path(cfg.out_stem)
        artifacts_dir = str(out_dir)
        t_plot = time.perf_counter()
        with stage(f"[diagnostics] writing plots to {out_dir}"):
            plots = _write_plots(
                out_dir, closed_loop, open_loop, collapse, collapse_arrays, probes, probe_scatter,
                val_episodes, val_trajs, train_window_len, rollout_steps, s.n_error_maps,
                grounding_mode=grounding_mode, rdmreg_cfg=rdmreg_cfg,
            )
        plot_seconds = time.perf_counter() - t_plot

    total_seconds = time.perf_counter() - t_total
    n_val_frames = int(sum(ep.K_closed.shape[0] for ep in val_episodes))
    n_cl_transitions = int(sum(ep.K_closed.shape[0] - 1 for ep in val_episodes))
    ol_counts = open_loop.get("count", [])
    n_ol_rollouts = int(ol_counts[0]) if ol_counts else 0
    n_ol_steps = int(sum(ol_counts))
    counts = {
        "n_val_episodes": len(val_episodes),
        "n_val_frames": n_val_frames,
        "n_closed_loop_transitions": n_cl_transitions,
        "n_open_loop_rollouts": n_ol_rollouts,
        "n_open_loop_steps": n_ol_steps,
        "n_train_probe_episodes": n_train_probe_episodes,
    }
    timing = {
        "total_seconds": float(total_seconds),
        "val_load_seconds": float(val_load_seconds),
        "closed_loop_seconds": float(closed_loop_seconds),
        "open_loop_seconds": float(open_loop_seconds),
        "collapse_seconds": float(collapse_seconds),
        "probes_seconds": float(probes_seconds),
        "plot_seconds": float(plot_seconds),
        "ms_per_closed_loop_step": float(1000.0 * closed_loop_seconds / n_cl_transitions) if n_cl_transitions > 0 else None,
        "sec_per_closed_loop_step": float(closed_loop_seconds / n_cl_transitions) if n_cl_transitions > 0 else None,
        "ms_per_open_loop_rollout": float(1000.0 * open_loop_seconds / n_ol_rollouts) if n_ol_rollouts > 0 else None,
        "ms_per_open_loop_step": float(1000.0 * open_loop_seconds / n_ol_steps) if n_ol_steps > 0 else None,
        "sec_per_open_loop_step": float(open_loop_seconds / n_ol_steps) if n_ol_steps > 0 else None,
    }

    if grounding_mode == "patch":
        log(f"[diagnostics] closed-loop L_rec_viz={collapse['L_rec_viz_mean']:.4f} "
            f"(baseline={collapse['mean_patch_baseline_mse']:.4f}, ratio={collapse['L_rec_viz_over_baseline']:.3f}), "
            f"RankMe={collapse['K_rankme']:.1f}/{collapse['K_dim']}, "
            f"attn_ent_norm={collapse['attn_entropy_normalized']:.3f}")
    else:
        log(f"[diagnostics] closed-loop L_obs={collapse['L_obs_mean']:.4f} "
            f"(baseline={collapse['mean_target_baseline_mse']:.4f}, ratio={collapse['L_obs_over_baseline']:.3f}), "
            f"e_l0={collapse['e_l0']:.2f} (e_hat_l0={collapse['e_hat_l0']:.2f}), "
            f"RankMe(K)={collapse['K_rankme']:.1f}/{collapse['K_dim']}, "
            f"RankMe(e)={collapse['e_rankme']:.1f}/{collapse['e_dim']}, "
            f"attn_ent_norm={collapse['attn_entropy_normalized']:.3f}")
    if probes is not None:
        log(f"[diagnostics] val pose probes (ridge): pusher RMSE={probes['pusher_pos']['rmse_px']:.1f}px "
            f"(R2={probes['pusher_pos']['r2']:.3f}), block RMSE={probes['block_pos']['rmse_px']:.1f}px "
            f"(R2={probes['block_pos']['r2']:.3f}), angle MAE={probes['block_angle']['mae_deg']:.1f}deg")
        ca = probes.get("cross_attn")
        if ca is not None:
            log(f"[diagnostics] val pose probes (cross-attn, H={ca['n_heads']}): "
                f"pusher RMSE={ca['pusher_pos']['rmse_px']:.1f}px (R2={ca['pusher_pos']['r2']:.3f}), "
                f"block RMSE={ca['block_pos']['rmse_px']:.1f}px (R2={ca['block_pos']['r2']:.3f}), "
                f"angle MAE={ca['block_angle']['mae_deg']:.1f}deg, slot_overlap={ca['pusher_block_attn_overlap']:.2f}")

    return {
        "grounding_mode": grounding_mode,
        "n_val_episodes": len(val_episodes),
        "val_episode_indices": [int(ep.ep_idx) for ep in val_episodes],
        "max_closed_loop_steps": len(closed_loop["steps"]),
        "train_window_len": train_window_len,
        "rollout_steps": rollout_steps,
        "frameskip": frameskip,
        "closed_loop": closed_loop,
        "open_loop": open_loop,
        "collapse": collapse,
        "probes": probes,
        "counts": counts,
        "timing": timing,
        "artifacts_dir": artifacts_dir,
        "plots": plots,
    }
