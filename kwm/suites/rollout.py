"""The rollout suite (``suite=rollout``): model-agnostic open-loop visual-patch rollout comparison.

    # DINO-WM released checkpoint (raw videos or cached DINOv2 tokens)
    python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth suite=rollout name=dino_wm
    # K-WM-Patch run
    python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=rollout name=kwm_patch
    # Overlay saved runs on one 4-panel comparison figure
    python -m kwm.plot_rollout results/dino_wm_rollout_<time> results/kwm_patch_rollout_<time>

kwm/registry.py calls ``run`` for ``suite=rollout`` (configured by
``RolloutSuiteConfig`` in kwm/config/schema.py). Unlike ``suite=diagnostics``
(which measures K-WM-specific filter internals like ``delta_K``, RankMe, and
``K``-token probes), this suite compares *any* patch-predicting world model
(``DinoWM``, ``KWMPatch``, or future patch-decoding variants) on identical
open-loop visual-patch rollouts:

1. **One shared visual patch space.** All metrics operate on predicted
   ``(P, D_v)`` DINOv2 visual patch tokens in either LayerNorm space
   (``suite.viz_target_layernorm=true``, matching ``kwm_patch``'s default) or
   raw DINOv2 space (``suite.viz_target_layernorm=false``). Models that
   natively output raw DINOv2 patches (e.g. ``DinoWM``) receive parameter-free
   ``F.layer_norm`` when ``suite.viz_target_layernorm=true``; models trained to
   decode LayerNorm'd patches fail loudly if ``suite.viz_target_layernorm=false``
   because LayerNorm cannot be inverted.
2. **One shared frozen visual-patch pose probe.** A compact cross-attention
   ``PatchPoseTransformer`` (kwm/suites/probes.py) is fit purely on *real*
   training-split DINOv2 patches and then frozen to score pusher position (px),
   T-block position (px), and T-block orientation (deg) from each model's
   predicted visual patches at every horizon ``h = 0..H``.
3. **Transparent ``h = 0`` + baselines.** Horizon ``h = 0`` decodes the
   model's belief at the start frame before any open-loop step (``0`` MSE and
   oracle probe floor for ``DinoWM``; closed-loop reconstruction cost for
   ``KWMPatch``), plotted alongside persistence (frame ``s`` held fixed), the
   real-DINOv2 probe floor, and the mean-observation visual MSE baseline.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from kwm.config.schema import RolloutSuiteConfig
from kwm.data.datasets import PushTTrajectories
from kwm.plot_rollout import RolloutRun, render_rollout_figure
from kwm.progress import log, stage
from kwm.suites.probes import (
    PatchPoseTransformer,
    apply_visual_target,
    fit_patch_pose_transformer,
    load_pusht_trajs,
    resolve_model_visual_space,
    sample_rollout_starts,
    score_angle_predictions,
    score_pos_predictions,
)
from kwm.train import derive_seed

REQUIRED_MODEL_ATTRS = (
    "encode_obs",
    "init_belief",
    "predict",
    "correct",
    "decode",
)  # duck-typed belief interface shared by DinoWM, KWMPatch, and future patch-predicting models


@dataclass
class _ValEpisode:
    """One validation episode's encoded real visual patches, raw z-scored proprio, actions, and board states."""

    ep_idx: int
    raw_viz: torch.Tensor   # (T, P, D_v) float32 on CPU: raw frozen DINOv2 patches (for model inputs)
    tgt_viz: torch.Tensor   # (T, P, D_v) float32 on CPU: visual patches in the shared target space
    proprio: torch.Tensor   # (T, D_p) float32 on CPU: raw z-scored proprio (for init_belief / correct)
    actions: torch.Tensor   # (T, A_chunk) float32 on CPU: normalized chunked model actions
    states: np.ndarray      # (T, 7) float32 raw board states [ax, ay, bx, by, angle, vx, vy]


# ------------------------------------------------------------ validation


def _validate_inputs(cfg, model) -> tuple[RolloutSuiteConfig, str, bool, int, int, int]:
    """Check the model contract, visual-target compatibility, and suite settings; fail loudly on mismatches."""
    missing = [a for a in REQUIRED_MODEL_ATTRS if not hasattr(model, a)]
    if missing:
        hint = (
            "; suite=rollout currently evaluates visual-patch-decoding models (such as dino_wm and kwm_patch) — "
            "use suite=diagnostics or suite=plan for models without a patch decoder"
            if "decode" in missing else ""
        )
        raise ValueError(
            f"suite=rollout requires a belief model implementing {list(REQUIRED_MODEL_ATTRS)} (missing {missing!r}){hint}"
        )
    suite_cfg: RolloutSuiteConfig = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(RolloutSuiteConfig), OmegaConf.to_container(cfg.suite, resolve=True))
    )
    if cfg.data.name != "pusht":
        raise ValueError(f"suite=rollout supports data.name='pusht'; got {cfg.data.name!r}")

    m_cfg = getattr(model, "cfg", None)
    for attr in ("frameskip", "n_patches", "visual_dim"):
        if not hasattr(m_cfg, attr):
            raise ValueError(f"suite=rollout requires model.cfg.{attr}")
    frameskip = int(m_cfg.frameskip)
    n_patches = int(m_cfg.n_patches)
    visual_dim = int(m_cfg.visual_dim)
    side = math.isqrt(n_patches)
    if n_patches < 1 or side * side != n_patches:
        raise ValueError(f"suite=rollout requires a square visual patch grid (G * G); got model.cfg.n_patches={n_patches}")

    # Fail loudly if the model decodes LayerNorm'd patches while suite.viz_target_layernorm=false.
    model_space, apply_post_ln = resolve_model_visual_space(model, suite_cfg.viz_target_layernorm)
    return suite_cfg, model_space, apply_post_ln, frameskip, n_patches, visual_dim


# --------------------------------------------------------- visual encoding


def _episode_frame_indices(trajs: PushTTrajectories, ep_idx: int, frameskip: int,
                           max_steps: int | None) -> np.ndarray | None:
    """Return model-step env frame indices ``[0, frameskip, ...]`` for episode ``ep_idx``, or None if < 2 steps."""
    n_steps = trajs.seq_lengths[ep_idx] // frameskip              # full model steps with complete action chunks
    if max_steps is not None:
        n_steps = min(n_steps, int(max_steps))
    if n_steps < 2:                                               # need at least one transition
        return None
    return np.arange(n_steps, dtype=np.int64) * frameskip         # (T,)


def _encode_episode_raw_visual(
    model,
    trajs: PushTTrajectories,
    ep_idx: int,
    env_frames: np.ndarray,
    n_patches: int,
    visual_dim: int,
    device: torch.device,
    encode_batch_size: int = 64,
) -> torch.Tensor:
    """Load or encode one episode's real frozen DINOv2 patch tokens -> ``(T, P, D_v)`` float32 on CPU."""
    visual = trajs.visual(ep_idx, env_frames)                          # (T, 3, H, W) or (T, P, D_v)
    if visual.ndim == 4:                                               # raw video frames: run frozen encoder in chunks
        proprio = trajs.proprio[ep_idx, env_frames]                    # (T, D_p)
        chunks: list[torch.Tensor] = []
        for start in range(0, visual.shape[0], encode_batch_size):
            end = min(start + encode_batch_size, visual.shape[0])
            obs_chunk = {
                "visual": visual[start:end].unsqueeze(0).to(device),   # (1, t_chunk, 3, H, W)
                "proprio": proprio[start:end].unsqueeze(0).to(device), # (1, t_chunk, D_p)
            }
            chunks.append(model.encode_obs(obs_chunk)["visual"][0].detach().float().cpu())
        raw_viz = torch.cat(chunks, dim=0)                             # (T, P, D_v)
    elif visual.ndim == 3:                                             # already cached frozen DINOv2 tokens (T, P, D_v)
        raw_viz = visual.detach().float().cpu()
    else:
        raise ValueError(f"expected 3D cached visual tokens (T, P, D_v) or 4D video frames (T, 3, H, W), got shape {tuple(visual.shape)}")
    if raw_viz.shape[1:] != (n_patches, visual_dim):
        raise ValueError(
            f"expected visual patches of shape (T, {n_patches}, {visual_dim}), got {tuple(raw_viz.shape)}"
        )
    return raw_viz


def _decode_visual_patches(
    model,
    belief: Any,
    n_patches: int,
    visual_dim: int,
    apply_post_ln: bool,
) -> torch.Tensor:
    """Decode ``belief`` -> ``(P, D_v)`` float32 visual patches in the shared target space."""
    dec = model.decode(belief)
    if not isinstance(dec, Mapping) or "visual" not in dec:
        raise ValueError(
            f"suite=rollout requires model.decode(belief) to return a mapping with 'visual'; "
            f"got {type(dec).__name__}"
        )
    viz = dec["visual"]
    if viz.ndim != 3 or viz.shape[1:] != (n_patches, visual_dim):
        raise ValueError(
            f"expected model.decode(belief)['visual'] of shape (B, {n_patches}, {visual_dim}); "
            f"got {tuple(viz.shape)}"
        )
    viz = viz[0].float()                                          # (P, D_v)
    if apply_post_ln:                                             # raw-space model (e.g. DinoWM) -> LayerNorm space
        viz = apply_visual_target(viz, layernorm=True)
    return viz


# ------------------------------------------------------------ evaluation


def _collect_belief_snapshots(
    model,
    ep: _ValEpisode,
    starts: list[int],
    context_mode: str,
    seed: int,
    device: torch.device,
) -> dict[int, Any]:
    """Build each start frame's belief snapshot under ``closed_loop`` or ``single_frame`` context."""
    raw_viz_dev = ep.raw_viz.unsqueeze(0).to(device)              # (1, T, P, D_v)
    proprio_dev = ep.proprio.unsqueeze(0).to(device)              # (1, T, D_p)
    actions_dev = ep.actions.unsqueeze(0).to(device)              # (1, T, A_chunk)

    def _frame(t: int) -> dict[str, torch.Tensor]:
        return {"visual": raw_viz_dev[:, t : t + 1], "proprio": proprio_dev[:, t : t + 1]}

    snapshots: dict[int, Any] = {}
    if context_mode == "single_frame":
        for s in starts:
            gen = torch.Generator(device=device).manual_seed(derive_seed(seed, "val_single", ep.ep_idx, s))
            snapshots[s] = model.init_belief(_frame(s), generator=gen)
        return snapshots

    # closed_loop: run init_belief + predict/correct from t=0 up to max(starts), matching suite=diagnostics.
    start_set = set(starts)
    last_start = max(starts)
    gen = torch.Generator(device=device).manual_seed(derive_seed(seed, "val", ep.ep_idx))
    belief = model.init_belief(_frame(0), generator=gen)
    if 0 in start_set:
        snapshots[0] = belief
    for t in range(1, last_start + 1):
        pred = model.predict(belief, actions_dev[:, t - 1])
        belief = model.correct(pred, _frame(t))
        if t in start_set:
            snapshots[t] = belief
    return snapshots


def _evaluate_open_loop_visual(
    model,
    episodes: list[_ValEpisode],
    probe: PatchPoseTransformer,
    horizon: int,
    n_starts: int,
    context_mode: str,
    seed: int,
    n_patches: int,
    visual_dim: int,
    apply_post_ln: bool,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run open-loop rollouts across ``h = 0..horizon`` and score visual patch MSE/cosine + shared frozen pose probe."""
    all_val_viz = torch.cat([ep.tgt_viz for ep in episodes], dim=0)     # (N_val, P, D_v)
    all_val_states = np.concatenate([ep.states for ep in episodes], axis=0)  # (N_val, 7)
    mean_viz_dev = all_val_viz.mean(dim=0).to(device)                   # (P, D_v): constant val-mean baseline

    # Score the frozen probe on every real validation frame once -> oracle floor + per-episode persistence lookup.
    t_oracle = time.perf_counter()
    oracle_all = probe.predict(all_val_viz, device)                     # (N_val, 3, 2)
    probe_score_seconds = time.perf_counter() - t_oracle
    val_oracle = {
        "pusher_pos": score_pos_predictions(oracle_all[:, 0], all_val_states[:, 0:2]),
        "block_pos": score_pos_predictions(oracle_all[:, 1], all_val_states[:, 2:4]),
        "block_angle": score_angle_predictions(oracle_all[:, 2], all_val_states[:, 4]),
    }

    ep_oracle_preds: list[np.ndarray] = []
    cursor = 0
    for ep in episodes:
        t_len = ep.tgt_viz.shape[0]
        ep_oracle_preds.append(oracle_all[cursor : cursor + t_len])     # (T, 3, 2)
        cursor += t_len

    mse_buckets: dict[str, dict[int, list[float]]] = {
        k: {h: [] for h in range(horizon + 1)}
        for k in (
            "visual_mse", "persist_visual_mse", "mean_visual_mse",
            "visual_cosine_sim", "persist_visual_cosine_sim",
        )
    }
    pred_pose_buckets: dict[int, list[np.ndarray]] = {h: [] for h in range(horizon + 1)}
    oracle_pose_buckets: dict[int, list[np.ndarray]] = {h: [] for h in range(horizon + 1)}
    persist_pose_buckets: dict[int, list[np.ndarray]] = {h: [] for h in range(horizon + 1)}
    state_buckets: dict[int, list[np.ndarray]] = {h: [] for h in range(horizon + 1)}

    context_seconds = 0.0
    rollout_model_seconds = 0.0
    n_rollouts = 0
    n_predict_steps = 0
    n_decode_calls = 0

    for ep, ep_oracle in zip(episodes, ep_oracle_preds, strict=True):
        t_len = ep.tgt_viz.shape[0]
        starts = sample_rollout_starts(t_len, horizon, n_starts)
        if not starts:
            continue
        if device.type == "cuda":
            torch.cuda.synchronize(device)                              # flush prior work before timing context pass
        t_ctx = time.perf_counter()
        snapshots = _collect_belief_snapshots(model, ep, starts, context_mode, seed, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)                              # keep context GPU work out of rollout_model_seconds
        context_seconds += time.perf_counter() - t_ctx
        tgt_viz_dev = ep.tgt_viz.to(device)                             # (T, P, D_v)
        actions_dev = ep.actions.unsqueeze(0).to(device)                # (1, T, A_chunk)

        for s in starts:
            h_eff = min(horizon, t_len - 1 - s)
            belief = snapshots[s]
            targets = tgt_viz_dev[s : s + h_eff + 1]                    # (h_eff + 1, P, D_v)
            t_roll = time.perf_counter()
            pred_list = [_decode_visual_patches(model, belief, n_patches, visual_dim, apply_post_ln)]
            for h in range(1, h_eff + 1):
                belief = model.predict(belief, actions_dev[:, s + h - 1])
                pred_list.append(_decode_visual_patches(model, belief, n_patches, visual_dim, apply_post_ln))
            preds = torch.stack(pred_list, dim=0)                       # (h_eff + 1, P, D_v)
            viz_err = ((preds - targets) ** 2).mean(dim=(1, 2)).tolist()  # implicit GPU sync when on CUDA
            rollout_model_seconds += time.perf_counter() - t_roll
            n_rollouts += 1
            n_predict_steps += h_eff
            n_decode_calls += h_eff + 1

            per_err = ((tgt_viz_dev[s : s + 1] - targets) ** 2).mean(dim=(1, 2)).tolist()
            mn_err = ((mean_viz_dev.unsqueeze(0) - targets) ** 2).mean(dim=(1, 2)).tolist()
            viz_cos = F.cosine_similarity(preds, targets, dim=-1).mean(dim=1).tolist()
            per_cos = F.cosine_similarity(tgt_viz_dev[s : s + 1].expand_as(targets), targets, dim=-1).mean(dim=1).tolist()

            # Score all h_eff + 1 predicted visual frames through the frozen shared pose probe in one batch.
            t_probe = time.perf_counter()
            pose_preds = probe.predict(preds, device)                   # (h_eff + 1, 3, 2)
            probe_score_seconds += time.perf_counter() - t_probe
            for h in range(h_eff + 1):
                mse_buckets["visual_mse"][h].append(viz_err[h])
                mse_buckets["persist_visual_mse"][h].append(per_err[h])
                mse_buckets["mean_visual_mse"][h].append(mn_err[h])
                mse_buckets["visual_cosine_sim"][h].append(viz_cos[h])
                mse_buckets["persist_visual_cosine_sim"][h].append(per_cos[h])
                pred_pose_buckets[h].append(pose_preds[h])
                oracle_pose_buckets[h].append(ep_oracle[s + h])
                persist_pose_buckets[h].append(ep_oracle[s])            # frame s held fixed, scored by same probe
                state_buckets[h].append(ep.states[s + h])

    horizons = [h for h in range(horizon + 1) if mse_buckets["visual_mse"][h]]
    out: dict[str, Any] = {
        "horizons": horizons,
        "count": [len(mse_buckets["visual_mse"][h]) for h in horizons],
    }
    for k, per_h in mse_buckets.items():
        out[k] = [float(np.mean(per_h[h])) for h in horizons]
        out[f"{k}_std"] = [float(np.std(per_h[h])) for h in horizons]
    out["visual_mse_over_mean"] = [
        float(v / max(m, 1e-12)) for v, m in zip(out["visual_mse"], out["mean_visual_mse"], strict=True)
    ]
    out["visual_mse_over_persist"] = [
        None if p <= 1e-12 else float(v / p)
        for v, p in zip(out["visual_mse"], out["persist_visual_mse"], strict=True)
    ]

    pose_keys = (
        "pusher_rmse_px", "pusher_mae_px", "pusher_std_px", "pusher_r2",
        "block_rmse_px", "block_mae_px", "block_std_px", "block_r2",
        "angle_mae_deg", "angle_rmse_deg", "angle_std_deg", "angle_r2_cos_sin",
        "oracle_pusher_rmse_px", "oracle_block_rmse_px", "oracle_angle_mae_deg",
        "persist_pusher_rmse_px", "persist_block_rmse_px", "persist_angle_mae_deg",
    )
    for k in pose_keys:
        out[k] = []

    for h in horizons:
        pred_h = np.stack(pred_pose_buckets[h], axis=0)                 # (N_h, 3, 2)
        oracle_h = np.stack(oracle_pose_buckets[h], axis=0)             # (N_h, 3, 2)
        persist_h = np.stack(persist_pose_buckets[h], axis=0)           # (N_h, 3, 2)
        states_h = np.stack(state_buckets[h], axis=0)                   # (N_h, 7)

        p_m = score_pos_predictions(pred_h[:, 0], states_h[:, 0:2])
        b_m = score_pos_predictions(pred_h[:, 1], states_h[:, 2:4])
        a_m = score_angle_predictions(pred_h[:, 2], states_h[:, 4])
        out["pusher_rmse_px"].append(p_m["rmse_px"])
        out["pusher_mae_px"].append(p_m["mae_px"])
        out["pusher_std_px"].append(p_m["std_px"])
        out["pusher_r2"].append(p_m["r2"])
        out["block_rmse_px"].append(b_m["rmse_px"])
        out["block_mae_px"].append(b_m["mae_px"])
        out["block_std_px"].append(b_m["std_px"])
        out["block_r2"].append(b_m["r2"])
        out["angle_mae_deg"].append(a_m["mae_deg"])
        out["angle_rmse_deg"].append(a_m["rmse_deg"])
        out["angle_std_deg"].append(a_m["std_deg"])
        out["angle_r2_cos_sin"].append(a_m["r2_cos_sin"])

        out["oracle_pusher_rmse_px"].append(score_pos_predictions(oracle_h[:, 0], states_h[:, 0:2])["rmse_px"])
        out["oracle_block_rmse_px"].append(score_pos_predictions(oracle_h[:, 1], states_h[:, 2:4])["rmse_px"])
        out["oracle_angle_mae_deg"].append(score_angle_predictions(oracle_h[:, 2], states_h[:, 4])["mae_deg"])
        out["persist_pusher_rmse_px"].append(score_pos_predictions(persist_h[:, 0], states_h[:, 0:2])["rmse_px"])
        out["persist_block_rmse_px"].append(score_pos_predictions(persist_h[:, 1], states_h[:, 2:4])["rmse_px"])
        out["persist_angle_mae_deg"].append(score_angle_predictions(persist_h[:, 2], states_h[:, 4])["mae_deg"])

    def _at(idx: int) -> dict[str, Any]:
        return {
            "horizon": int(horizons[idx]),
            "visual_mse": out["visual_mse"][idx],
            "visual_cosine_sim": out["visual_cosine_sim"][idx],
            "visual_mse_over_mean": out["visual_mse_over_mean"][idx],
            "pusher_rmse_px": out["pusher_rmse_px"][idx],
            "block_rmse_px": out["block_rmse_px"][idx],
            "angle_mae_deg": out["angle_mae_deg"][idx],
        }

    open_idxs = [idx for idx, h in enumerate(horizons) if h >= 1]
    summary: dict[str, Any] = {
        "h0": _at(0) if horizons else None,
        "h1": _at(1) if len(horizons) > 1 and horizons[1] == 1 else None,
        "h_last": _at(-1) if horizons else None,
        "mean_h1_to_H": {
            k: float(np.mean([out[k][i] for i in open_idxs]))
            for k in (
                "visual_mse", "visual_cosine_sim", "visual_mse_over_mean",
                "pusher_rmse_px", "block_rmse_px", "angle_mae_deg",
            )
        } if open_idxs else None,
    }
    eval_perf = {
        "context_seconds": float(context_seconds),
        "rollout_model_seconds": float(rollout_model_seconds),
        "probe_score_seconds": float(probe_score_seconds),
        "n_rollouts": int(n_rollouts),
        "n_predict_steps": int(n_predict_steps),
        "n_decode_calls": int(n_decode_calls),
        "ms_per_rollout": float(1000.0 * rollout_model_seconds / n_rollouts) if n_rollouts > 0 else None,
        "ms_per_predict_step": float(1000.0 * rollout_model_seconds / n_predict_steps) if n_predict_steps > 0 else None,
        "sec_per_predict_step": float(rollout_model_seconds / n_predict_steps) if n_predict_steps > 0 else None,
    }
    return out, val_oracle, summary, eval_perf


# --------------------------------------------------------------- suite entry


def run(cfg, model, device: torch.device) -> dict[str, Any]:
    """Run the model-agnostic open-loop visual-patch rollout suite; return JSON-serializable results."""
    t_total = time.perf_counter()
    s, model_space, apply_post_ln, frameskip, n_patches, visual_dim = _validate_inputs(cfg, model)
    model.eval()

    space_name = "layernorm" if s.viz_target_layernorm else "raw"
    if apply_post_ln:
        log(f"[rollout] model outputs raw visual patches; applying parameter-free LayerNorm to match "
            f"suite.viz_target_layernorm=true ({n_patches} x {visual_dim})")
    else:
        log(f"[rollout] visual patch space: {space_name} (native {model_space}, {n_patches} x {visual_dim})")

    # 1. Load and encode real validation episodes.
    t_val_enc = time.perf_counter()
    val_trajs = load_pusht_trajs(cfg.data, "val", s.n_episodes)
    val_episodes: list[_ValEpisode] = []
    with stage(f"[rollout] encoding up to {len(val_trajs)} val episodes (frameskip={frameskip})"):
        for i in range(len(val_trajs)):
            env_frames = _episode_frame_indices(val_trajs, i, frameskip, s.max_steps)
            if env_frames is None:
                continue
            n_steps = len(env_frames)
            raw_viz = _encode_episode_raw_visual(model, val_trajs, i, env_frames, n_patches, visual_dim, device)
            tgt_viz = apply_visual_target(raw_viz, s.viz_target_layernorm)
            proprio = val_trajs.proprio[i, env_frames].float().cpu()
            actions = (val_trajs.actions[i, : n_steps * frameskip]
                       .reshape(n_steps, frameskip * val_trajs.action_dim).float().cpu())
            states = val_trajs.states[i, env_frames].cpu().numpy().astype(np.float32)
            val_episodes.append(_ValEpisode(
                ep_idx=i, raw_viz=raw_viz, tgt_viz=tgt_viz, proprio=proprio, actions=actions, states=states,
            ))
    val_encode_seconds = time.perf_counter() - t_val_enc
    if not val_episodes:
        raise ValueError(f"no validation episodes had at least 2 model steps (frameskip={frameskip})")

    # 2. Fit the shared frozen visual-patch pose probe purely on real train DINOv2 patches.
    t_tr_enc = time.perf_counter()
    train_trajs = load_pusht_trajs(cfg.data, "train", s.probe_episodes)
    train_patches: list[torch.Tensor] = []
    train_states: list[np.ndarray] = []
    train_ep_indices: list[int] = []
    with stage(f"[rollout] encoding up to {len(train_trajs)} train episodes for shared visual-patch pose probe"):
        for i in range(len(train_trajs)):
            env_frames = _episode_frame_indices(train_trajs, i, frameskip, s.max_steps)
            if env_frames is None:
                continue
            raw_viz = _encode_episode_raw_visual(model, train_trajs, i, env_frames, n_patches, visual_dim, device)
            train_patches.append(apply_visual_target(raw_viz, s.viz_target_layernorm))
            train_states.append(train_trajs.states[i, env_frames].cpu().numpy().astype(np.float32))
            train_ep_indices.append(i)
    train_encode_seconds = time.perf_counter() - t_tr_enc
    if not train_patches:
        raise ValueError(f"no training episodes had at least 2 model steps (frameskip={frameskip})")

    patches_tr = torch.cat(train_patches, dim=0)                        # (N_train, P, D_v)
    states_tr = np.concatenate(train_states, axis=0)                    # (N_train, 7)
    t_probe_fit = time.perf_counter()
    with stage(f"[rollout] fitting shared PatchPoseTransformer on {len(states_tr):,} real train frames "
               f"(dim={s.probe_dim}, depth={s.probe_depth}, heads={s.probe_heads}, steps={s.probe_steps})"):
        probe = fit_patch_pose_transformer(
            patches_tr, states_tr,
            d_model=s.probe_dim, depth=s.probe_depth, n_heads=s.probe_heads,
            steps=s.probe_steps, seed=s.seed, device=device,
        )
    probe_fit_seconds = time.perf_counter() - t_probe_fit

    # 3. Roll out open-loop across horizons h = 0..H and evaluate visual MSE + frozen probe error.
    t_eval = time.perf_counter()
    with stage(f"[rollout] open-loop rollouts (horizon={s.open_loop_horizon}, context={s.context_mode})"):
        rollout_metrics, val_oracle, rollout_summary, eval_perf = _evaluate_open_loop_visual(
            model, val_episodes, probe,
            horizon=s.open_loop_horizon, n_starts=s.n_rollout_starts,
            context_mode=s.context_mode, seed=s.seed,
            n_patches=n_patches, visual_dim=visual_dim,
            apply_post_ln=apply_post_ln, device=device,
        )
    rollout_eval_seconds = time.perf_counter() - t_eval

    protocol = {
        "data_name": str(cfg.data.name),
        "frameskip": frameskip,
        "n_patches": n_patches,
        "visual_dim": visual_dim,
        "viz_target_layernorm": bool(s.viz_target_layernorm),
        "context_mode": str(s.context_mode),
        "seed": int(s.seed),
        "n_episodes": int(len(val_episodes)),
        "max_steps": None if s.max_steps is None else int(s.max_steps),
        "open_loop_horizon": int(s.open_loop_horizon),
        "n_rollout_starts": int(s.n_rollout_starts),
        "probe_episodes": int(len(train_patches)),
        "probe_dim": int(s.probe_dim),
        "probe_depth": int(s.probe_depth),
        "probe_heads": int(s.probe_heads),
        "probe_steps": int(s.probe_steps),
    }
    probe_summary = {
        "n_train_episodes": len(train_patches),
        "n_train_frames": int(len(states_tr)),
        "n_val_frames": int(sum(ep.tgt_viz.shape[0] for ep in val_episodes)),
        "val_oracle": val_oracle,
    }

    plots: dict[str, str] = {}
    artifacts_dir: str | None = None
    plot_seconds = 0.0
    if s.visualize and cfg.out_stem is not None:
        out_dir = Path(cfg.out_stem)
        artifacts_dir = str(out_dir)
        run_obj = RolloutRun(
            label=str(cfg.name),
            path=None,
            protocol=protocol,
            rollout=rollout_metrics,
            probe=probe_summary,
            model_visual_space=model_space,
            post_layernorm_applied=apply_post_ln,
        )
        t_plot = time.perf_counter()
        with stage(f"[rollout] writing 4-panel figure to {out_dir / 'rollout.png'}"):
            p_fig = render_rollout_figure([run_obj], out_path=out_dir / "rollout.png")
            plots["rollout"] = str(p_fig)
        plot_seconds = time.perf_counter() - t_plot

    total_seconds = time.perf_counter() - t_total
    counts = {
        "n_val_episodes": len(val_episodes),
        "n_val_frames": int(sum(ep.tgt_viz.shape[0] for ep in val_episodes)),
        "n_train_episodes": len(train_patches),
        "n_train_frames": int(len(states_tr)),
        "n_rollouts": eval_perf["n_rollouts"],
        "n_predict_steps": eval_perf["n_predict_steps"],
        "n_decode_calls": eval_perf["n_decode_calls"],
    }
    timing = {
        "total_seconds": float(total_seconds),
        "val_encode_seconds": float(val_encode_seconds),
        "train_encode_seconds": float(train_encode_seconds),
        "probe_fit_seconds": float(probe_fit_seconds),
        "rollout_eval_seconds": float(rollout_eval_seconds),
        "context_seconds": eval_perf["context_seconds"],
        "rollout_model_seconds": eval_perf["rollout_model_seconds"],
        "probe_score_seconds": eval_perf["probe_score_seconds"],
        "plot_seconds": float(plot_seconds),
        "ms_per_rollout": eval_perf["ms_per_rollout"],
        "ms_per_predict_step": eval_perf["ms_per_predict_step"],
        "sec_per_predict_step": eval_perf["sec_per_predict_step"],
    }

    log(f"[rollout] real-DINOv2 val probe floor: pusher RMSE={val_oracle['pusher_pos']['rmse_px']:.1f}px "
        f"(R2={val_oracle['pusher_pos']['r2']:.3f}), block RMSE={val_oracle['block_pos']['rmse_px']:.1f}px "
        f"(R2={val_oracle['block_pos']['r2']:.3f}), angle MAE={val_oracle['block_angle']['mae_deg']:.1f}deg")
    h_last = rollout_metrics["horizons"][-1]
    log(f"[rollout] h=0 -> h={h_last}: visual_mse {rollout_metrics['visual_mse'][0]:.4f} -> "
        f"{rollout_metrics['visual_mse'][-1]:.4f}, pusher {rollout_metrics['pusher_rmse_px'][0]:.1f} -> "
        f"{rollout_metrics['pusher_rmse_px'][-1]:.1f}px, block {rollout_metrics['block_rmse_px'][0]:.1f} -> "
        f"{rollout_metrics['block_rmse_px'][-1]:.1f}px, angle {rollout_metrics['angle_mae_deg'][0]:.1f} -> "
        f"{rollout_metrics['angle_mae_deg'][-1]:.1f}deg")

    return {
        "protocol": protocol,
        "model_visual_space": model_space,
        "post_layernorm_applied": apply_post_ln,
        "n_val_episodes": len(val_episodes),
        "val_episode_indices": [int(ep.ep_idx) for ep in val_episodes],
        "train_episode_indices": train_ep_indices,
        "probe": probe_summary,
        "rollout": rollout_metrics,
        "rollout_summary": rollout_summary,
        "counts": counts,
        "timing": timing,
        "artifacts_dir": artifacts_dir,
        "plots": plots,
    }
