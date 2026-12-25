"""Tests for kwm/suites/probes.py, suite=rollout (kwm/suites/rollout.py), and kwm/plot_rollout.py.

Run on CPU with zero network downloads::

    uv run pytest tests/test_rollout_comparison.py
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from tests.test_pipeline import TINY_KWM_PATCH, TINY_MODEL, compose_cfg


# ------------------------------------------- spatial visual-patch probe


def _make_spatial_grid_dataset(rng: np.random.Generator, n: int, grid: int = 14, d_v: int = 24):
    """Build synthetic ``(n, grid*grid, d_v)`` patch grids with a moving pusher and oriented 2-part T-block."""
    # Patch center coordinates in board pixels (512 x 512 board, matching Push-T).
    centers = ((np.arange(grid, dtype=np.float64) + 0.5) / grid) * 512.0
    gy, gx = np.meshgrid(centers, centers, indexing="ij")
    pts = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)       # (P, 2) board px [x, y]

    # Distinct visual appearance signatures for pusher, T-block stem, and T-block crossbar.
    q, _ = np.linalg.qr(rng.standard_normal((d_v, 3)))
    sig_pusher, sig_stem, sig_bar = q[:, 0], q[:, 1], q[:, 2]

    pusher_xy = rng.uniform(60.0, 452.0, size=(n, 2))               # random pusher positions across the board
    block_xy = rng.uniform(90.0, 422.0, size=(n, 2))                # random T-block centroids
    angles = rng.uniform(-np.pi, np.pi, size=(n,))                  # random T-block orientations
    states = np.zeros((n, 7), dtype=np.float32)
    states[:, 0:2] = pusher_xy
    states[:, 2:4] = block_xy
    states[:, 4] = angles

    sigma2 = 28.0 ** 2                                              # Gaussian splat width (~0.8 patch)
    offset = 32.0                                                   # stem/crossbar separation from centroid
    patches = rng.normal(0.0, 0.03, size=(n, grid * grid, d_v)).astype(np.float32)
    for i in range(n):
        dx = offset * np.cos(angles[i])
        dy = offset * np.sin(angles[i])
        stem_xy = block_xy[i] + np.array([dx, dy])
        bar_xy = block_xy[i] - np.array([dx, dy])
        w_p = np.exp(-np.sum((pts - pusher_xy[i]) ** 2, axis=-1) / (2.0 * sigma2))
        w_s = np.exp(-np.sum((pts - stem_xy) ** 2, axis=-1) / (2.0 * sigma2))
        w_b = np.exp(-np.sum((pts - bar_xy) ** 2, axis=-1) / (2.0 * sigma2))
        patches[i] += (
            w_p[:, None] * sig_pusher[None, :]
            + w_s[:, None] * sig_stem[None, :]
            + w_b[:, None] * sig_bar[None, :]
        ).astype(np.float32)
    return patches, states


def test_patch_pose_transformer_recovers_moving_pusher_and_oriented_block():
    """PatchPoseTransformer reads pusher xy, T-block xy, and T-block angle from 14x14 patches across the board."""
    from kwm.suites.probes import (
        apply_visual_target,
        fit_patch_pose_transformer,
        score_angle_predictions,
        score_pos_predictions,
    )

    rng = np.random.default_rng(7)
    x_raw, s_all = _make_spatial_grid_dataset(rng, n=320, grid=14, d_v=24)
    x_all = apply_visual_target(torch.from_numpy(x_raw), layernorm=True)  # matches default viz_target_layernorm=true
    x_tr, s_tr = x_all[:240], s_all[:240]
    x_va, s_va = x_all[240:], s_all[240:]

    probe = fit_patch_pose_transformer(
        x_tr, s_tr, d_model=64, depth=2, n_heads=4, steps=250, seed=0, device=torch.device("cpu"),
    )
    pred = probe.predict(x_va, device=torch.device("cpu"))          # (80, 3, 2)
    pusher_m = score_pos_predictions(pred[:, 0], s_va[:, 0:2])
    block_m = score_pos_predictions(pred[:, 1], s_va[:, 2:4])
    angle_m = score_angle_predictions(pred[:, 2], s_va[:, 4])

    assert pusher_m["r2"] > 0.96 and pusher_m["rmse_px"] < 25.0
    assert block_m["r2"] > 0.97 and block_m["rmse_px"] < 20.0
    assert angle_m["mae_deg"] < 20.0

    # Outer inference_mode + bf16 autocast (as in kwm/eval.py) must be disabled cleanly inside fit and predict.
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        probe_amp = fit_patch_pose_transformer(
            x_tr, s_tr, d_model=64, depth=2, n_heads=4, steps=250, seed=0, device=torch.device("cpu"),
        )
        pred_amp = probe_amp.predict(x_va, device=torch.device("cpu"))
    assert np.allclose(pred_amp, pred, atol=1e-4)

    # Non-square patch grids must fail loudly.
    with pytest.raises(ValueError, match="square grid"):
        fit_patch_pose_transformer(
            np.zeros((4, 10, 8), dtype=np.float32), s_tr[:4],
            d_model=16, depth=1, n_heads=2, steps=5, seed=0, device=torch.device("cpu"),
        )


# -------------------------------------------- visual target layernorm


def test_resolve_model_visual_space_handles_layernorm_and_fails_loudly():
    """resolve_model_visual_space handles raw vs. LayerNorm models and rejects non-invertible LN -> raw."""
    from kwm.suites.probes import resolve_model_visual_space

    dino_like = SimpleNamespace(cfg=SimpleNamespace(n_patches=196, visual_dim=384))
    kwm_ln = SimpleNamespace(cfg=SimpleNamespace(decoder=SimpleNamespace(viz_target_layernorm=True)))
    kwm_raw = SimpleNamespace(cfg=SimpleNamespace(decoder=SimpleNamespace(viz_target_layernorm=False)))

    assert resolve_model_visual_space(dino_like, target_layernorm=True) == ("raw", True)
    assert resolve_model_visual_space(dino_like, target_layernorm=False) == ("raw", False)
    assert resolve_model_visual_space(kwm_ln, target_layernorm=True) == ("layernorm", False)
    assert resolve_model_visual_space(kwm_raw, target_layernorm=True) == ("raw", True)
    assert resolve_model_visual_space(kwm_raw, target_layernorm=False) == ("raw", False)

    # LayerNorm cannot be inverted back to raw DINOv2 space: must fail loudly.
    with pytest.raises(ValueError, match="viz_target_layernorm"):
        resolve_model_visual_space(kwm_ln, target_layernorm=False)


# ------------------------------------------- end-to-end rollout + plot


def test_rollout_suite_end_to_end_dino_wm_and_kwm_patch_and_comparison_plot(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """suite=rollout runs on both DINO-WM and K-WM-Patch, matches diagnostics MSE, and plots a 4-panel comparison."""
    from kwm.eval import evaluate
    from kwm.plot_rollout import main as plot_rollout_main, plot_rollout_runs
    from kwm.train import train

    # 1. Train tiny DINO-WM and tiny K-WM-Patch (default viz_target_layernorm=true) runs on fake_pusht.
    dino_run = tmp_path / "dino_run"
    dino_run.mkdir()
    monkeypatch.chdir(dino_run)
    train(compose_cfg("train", [
        "experiment=dino_wm_pusht", f"data.root={fake_pusht}", "train.steps=2", "train.batch_size=2",
        "train.num_workers=0", "train.val_batches=1", "train.log_every=1", "train.tensorboard=false",
        "train.device=cpu", *TINY_MODEL,
    ]))

    kwm_run = tmp_path / "kwm_run"
    kwm_run.mkdir()
    monkeypatch.chdir(kwm_run)
    train(compose_cfg("train", [
        "experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "train.steps=2", "train.batch_size=2",
        "train.num_workers=0", "train.val_batches=1", "train.log_every=1", "train.tensorboard=false",
        "train.device=cpu", *TINY_KWM_PATCH,
    ]))

    # 2. Evaluate both runs with identical suite=rollout settings (shared LayerNorm DINOv2 space).
    shared_suite = [
        "suite=rollout", "suite.n_episodes=2", "suite.open_loop_horizon=4", "suite.n_rollout_starts=2",
        "suite.probe_episodes=3", "suite.probe_dim=16", "suite.probe_depth=2", "suite.probe_heads=2",
        "suite.probe_steps=20", "suite.viz_target_layernorm=true", "suite.context_mode=closed_loop",
        "suite.visualize=true", "device=cpu",
    ]
    dino_res = evaluate(compose_cfg("eval", [
        f"run={dino_run}", "name=dino_wm", f"results_dir={tmp_path / 'results'}", *shared_suite,
    ]))
    kwm_res = evaluate(compose_cfg("eval", [
        f"run={kwm_run}", "name=kwm_patch", f"results_dir={tmp_path / 'results'}", *shared_suite,
    ]))

    # DINO-WM outputs raw patches -> post-LayerNorm applied; at h=0 its state IS the real frame (0 MSE & oracle pose).
    assert dino_res["model_visual_space"] == "raw" and dino_res["post_layernorm_applied"] is True
    assert dino_res["rollout"]["horizons"] == [0, 1, 2, 3, 4]
    assert dino_res["rollout"]["visual_mse"][0] == pytest.approx(0.0, abs=1e-6)
    assert dino_res["rollout"]["pusher_rmse_px"][0] == pytest.approx(dino_res["rollout"]["oracle_pusher_rmse_px"][0], abs=1e-5)
    assert dino_res["rollout"]["block_rmse_px"][0] == pytest.approx(dino_res["rollout"]["oracle_block_rmse_px"][0], abs=1e-5)
    assert dino_res["rollout"]["angle_mae_deg"][0] == pytest.approx(dino_res["rollout"]["oracle_angle_mae_deg"][0], abs=1e-5)

    # K-WM-Patch natively decodes LayerNorm space -> no double LayerNorm; all horizons h=0..4 are finite.
    assert kwm_res["model_visual_space"] == "layernorm" and kwm_res["post_layernorm_applied"] is False
    assert kwm_res["rollout"]["horizons"] == [0, 1, 2, 3, 4]
    for key in ("visual_mse", "visual_mse_std", "persist_visual_mse", "mean_visual_mse",
                "visual_cosine_sim", "visual_cosine_sim_std", "persist_visual_cosine_sim",
                "visual_mse_over_mean",
                "pusher_rmse_px", "block_rmse_px", "angle_mae_deg",
                "oracle_pusher_rmse_px", "oracle_block_rmse_px", "oracle_angle_mae_deg",
                "persist_pusher_rmse_px", "persist_block_rmse_px", "persist_angle_mae_deg"):
        assert len(kwm_res["rollout"][key]) == 5 and all(np.isfinite(kwm_res["rollout"][key]))
    assert dino_res["rollout"]["visual_cosine_sim"][0] == pytest.approx(1.0, abs=1e-5)
    assert kwm_res["rollout"]["visual_mse_over_persist"][0] is None
    assert all(np.isfinite(x) for x in kwm_res["rollout"]["visual_mse_over_persist"][1:])
    for res in (dino_res, kwm_res):
        assert res["rollout_summary"]["h0"]["horizon"] == 0 and res["rollout_summary"]["h_last"]["horizon"] == 4
        assert np.isfinite(res["rollout_summary"]["mean_h1_to_H"]["visual_mse"])
        assert res["counts"]["n_rollouts"] > 0 and res["counts"]["n_predict_steps"] > 0
        assert res["timing"]["total_seconds"] >= 0.0 and res["timing"]["ms_per_predict_step"] >= 0.0
        assert res["val_episode_indices"] == [0, 1] and len(res["train_episode_indices"]) == 3

    # Both runs evaluated the exact same frozen visual-patch probe and baselines on identical val frames.
    assert dino_res["rollout"]["oracle_pusher_rmse_px"] == pytest.approx(kwm_res["rollout"]["oracle_pusher_rmse_px"], abs=1e-4)
    assert dino_res["rollout"]["persist_visual_mse"] == pytest.approx(kwm_res["rollout"]["persist_visual_mse"], abs=1e-6)

    # Consistency check: K-WM-Patch visual_mse at h=1..4 must match suite=diagnostics open_loop.visual_mse.
    diag_res = evaluate(compose_cfg("eval", [
        f"run={kwm_run}", "suite=diagnostics", "suite.n_episodes=2", "suite.open_loop_horizon=4",
        "suite.n_rollout_starts=2", "suite.probe_episodes=0", "suite.visualize=false",
        f"results_dir={tmp_path / 'diag_results'}", "device=cpu",
    ]))
    assert kwm_res["rollout"]["visual_mse"][1:] == pytest.approx(diag_res["open_loop"]["visual_mse"], abs=1e-5)

    # Single-run PNGs exist and decode cleanly.
    for res in (dino_res, kwm_res):
        p = Path(res["plots"]["rollout"])
        assert p.is_file()
        img = cv2.imread(str(p))
        assert img is not None and img.shape[0] > 100 and img.shape[1] > 100

    # Side-by-side comparison PNG via Python API and CLI entry point.
    cmp_png = plot_rollout_runs(
        [dino_res["artifacts_dir"], kwm_res["artifacts_dir"]],
        out=tmp_path / "comparison.png",
        labels=["DINO-WM", "K-WM-Patch"],
    )
    img_cmp = cv2.imread(str(cmp_png))
    assert img_cmp is not None and img_cmp.shape[0] > 100 and img_cmp.shape[1] > 100

    cli_png = tmp_path / "cli_comparison.png"
    plot_rollout_main([
        str(dino_res["artifacts_dir"]), str(kwm_res["artifacts_dir"]),
        "--labels", "DINO-WM", "K-WM-Patch", "--no-std", "-o", str(cli_png),
    ])
    assert cli_png.is_file() and cv2.imread(str(cli_png)) is not None


def test_rollout_suite_single_frame_context_and_raw_space(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """suite=rollout supports context_mode=single_frame and raw DINOv2 space for raw-trained K-WM-Patch + DINO-WM."""
    from kwm.eval import evaluate
    from kwm.plot_rollout import plot_rollout_runs
    from kwm.train import train

    kwm_raw_run = tmp_path / "kwm_raw_run"
    kwm_raw_run.mkdir()
    monkeypatch.chdir(kwm_raw_run)
    train(compose_cfg("train", [
        "experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "model.decoder.viz_target_layernorm=false",
        "train.steps=2", "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
        "train.log_every=1", "train.tensorboard=false", "train.device=cpu", *TINY_KWM_PATCH,
    ]))

    raw_suite = [
        "suite=rollout", "suite.n_episodes=2", "suite.open_loop_horizon=3", "suite.n_rollout_starts=2",
        "suite.probe_episodes=2", "suite.probe_dim=16", "suite.probe_depth=1", "suite.probe_heads=2",
        "suite.probe_steps=15", "suite.viz_target_layernorm=false", "suite.context_mode=single_frame",
        "suite.visualize=false", "device=cpu",
    ]
    dino_raw = evaluate(compose_cfg("eval", [
        "experiment=dino_wm_pusht", f"data.root={fake_pusht}", "name=dino_raw",
        f"results_dir={tmp_path / 'raw_results'}", *TINY_MODEL, *raw_suite,
    ]))
    kwm_raw = evaluate(compose_cfg("eval", [
        f"run={kwm_raw_run}", "name=kwm_raw", f"results_dir={tmp_path / 'raw_results'}", *raw_suite,
    ]))

    assert dino_raw["model_visual_space"] == "raw" and dino_raw["post_layernorm_applied"] is False
    assert kwm_raw["model_visual_space"] == "raw" and kwm_raw["post_layernorm_applied"] is False
    assert dino_raw["protocol"]["context_mode"] == "single_frame"
    assert dino_raw["rollout"]["visual_mse"][0] == pytest.approx(0.0, abs=1e-6)
    assert dino_raw["plots"] == {} and dino_raw["artifacts_dir"] is None

    # Compare the two raw-space results.json files directly.
    raw_dirs = sorted((tmp_path / "raw_results").iterdir())
    out = plot_rollout_runs(raw_dirs, out=tmp_path / "raw_cmp.png")
    assert out.is_file() and cv2.imread(str(out)) is not None


def test_rollout_suite_and_plotter_fail_loudly_on_mismatches(fake_pusht, fake_dino, tmp_path):
    """suite=rollout and kwm.plot_rollout fail loudly on layernorm, config, model, and protocol mismatches."""
    from kwm.eval import evaluate
    from kwm.plot_rollout import load_rollout_result, plot_rollout_runs
    from kwm.suites.rollout import run as rollout_run

    # 1. K-WM-Patch with decoder.viz_target_layernorm=true must fail loudly when suite.viz_target_layernorm=false.
    bad_ln_cfg = compose_cfg("eval", [
        "experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "suite=rollout",
        "suite.viz_target_layernorm=false", f"results_dir={tmp_path / 'r_ln'}",
        "device=cpu", *TINY_KWM_PATCH,
    ])
    with pytest.raises(ValueError, match="viz_target_layernorm"):
        evaluate(bad_ln_cfg)

    # 2. Invalid suite.* settings must fail loudly.
    for bad_ovr, match in (
        ("suite.context_mode=bogus", "context_mode"),
        ("suite.probe_episodes=0", "probe_episodes"),
        ("suite.probe_dim=2", "probe_dim"),
        ("suite.probe_depth=0", "probe_depth"),
        ("suite.probe_heads=0", "probe_heads"),
        ("suite.probe_dim=15", "divisible"),
        ("suite.probe_steps=0", "probe_steps"),
        ("suite.max_steps=1", "max_steps"),
    ):
        bad_cfg = compose_cfg("eval", [
            "experiment=dino_wm_pusht", f"data.root={fake_pusht}", "suite=rollout",
            bad_ovr, f"results_dir={tmp_path / 'r_bad'}", "device=cpu", *TINY_MODEL,
        ])
        with pytest.raises(ValueError, match=match):
            evaluate(bad_cfg)

    # 3. A model missing required belief methods fails loudly.
    cfg_ok = compose_cfg("eval", [
        "experiment=dino_wm_pusht", f"data.root={fake_pusht}", "suite=rollout",
        "suite.n_episodes=1", "suite.probe_episodes=1", "suite.probe_dim=16", "suite.probe_steps=5",
        "device=cpu", *TINY_MODEL,
    ])
    with pytest.raises(ValueError, match="missing"):
        rollout_run(cfg_ok, SimpleNamespace(), torch.device("cpu"))

    # 4. plot_rollout_runs fails loudly on mismatched protocols (viz_target_layernorm, horizon, probe_dim).
    base_suite = [
        "experiment=dino_wm_pusht", f"data.root={fake_pusht}", "suite=rollout",
        "suite.n_episodes=1", "suite.open_loop_horizon=3", "suite.n_rollout_starts=1",
        "suite.probe_episodes=1", "suite.probe_dim=16", "suite.probe_depth=1", "suite.probe_heads=2",
        "suite.probe_steps=5", "suite.visualize=false", "device=cpu", *TINY_MODEL,
    ]
    res_ln_dir = tmp_path / "m_ln"
    res_raw_dir = tmp_path / "m_raw"
    res_h4_dir = tmp_path / "m_h4"
    res_dim_dir = tmp_path / "m_dim"
    evaluate(compose_cfg("eval", [*base_suite, "suite.viz_target_layernorm=true", f"results_dir={res_ln_dir}"]))
    evaluate(compose_cfg("eval", [*base_suite, "suite.viz_target_layernorm=false", f"results_dir={res_raw_dir}"]))
    evaluate(compose_cfg("eval", [*base_suite, "suite.open_loop_horizon=4", f"results_dir={res_h4_dir}"]))
    evaluate(compose_cfg("eval", [*base_suite, "suite.probe_dim=32", f"results_dir={res_dim_dir}"]))

    d_ln = next(res_ln_dir.iterdir())
    d_raw = next(res_raw_dir.iterdir())
    d_h4 = next(res_h4_dir.iterdir())
    d_dim = next(res_dim_dir.iterdir())

    with pytest.raises(ValueError, match="viz_target_layernorm"):
        plot_rollout_runs([d_ln, d_raw], out=tmp_path / "bad1.png")
    with pytest.raises(ValueError, match="open_loop_horizon"):
        plot_rollout_runs([d_ln, d_h4], out=tmp_path / "bad2.png")
    with pytest.raises(ValueError, match="probe_dim"):
        plot_rollout_runs([d_ln, d_dim], out=tmp_path / "bad_dim.png")
    with pytest.raises(ValueError, match="labels"):
        plot_rollout_runs([d_ln, d_ln], labels=["only_one"], out=tmp_path / "bad3.png")

    # 5. Non-rollout results.json fails loudly.
    not_rollout = tmp_path / "other_results.json"
    not_rollout.write_text(json.dumps({"suite": "plan"}))
    with pytest.raises(ValueError, match="suite='rollout'"):
        load_rollout_result(not_rollout)

    # 6. Missing protocol keys (including max_steps=None) or mismatched horizons on secondary runs fail loudly.
    from kwm.plot_rollout import RolloutRun, check_compatible_protocols

    r1 = load_rollout_result(d_ln)
    bad_missing = RolloutRun(
        label="missing_max_steps", path=r1.path,
        protocol={k: v for k, v in r1.protocol.items() if k != "max_steps"},
        rollout=dict(r1.rollout), probe=dict(r1.probe),
        model_visual_space=r1.model_visual_space, post_layernorm_applied=r1.post_layernorm_applied,
    )
    with pytest.raises(ValueError, match="missing protocol field 'max_steps'"):
        check_compatible_protocols([r1, bad_missing])

    bad_horizons = RolloutRun(
        label="short_horizons", path=r1.path,
        protocol=dict(r1.protocol),
        rollout={**r1.rollout, "horizons": [0, 1]}, probe=dict(r1.probe),
        model_visual_space=r1.model_visual_space, post_layernorm_applied=r1.post_layernorm_applied,
    )
    with pytest.raises(ValueError, match="horizons"):
        check_compatible_protocols([r1, bad_horizons])
