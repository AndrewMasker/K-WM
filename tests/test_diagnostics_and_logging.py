"""Tests for window-averaged training logs, TensorBoard mirroring, kwm/plot.py, and suite=diagnostics.

Run on CPU with zero network downloads::

    uv run pytest tests/test_diagnostics_and_logging.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from tests.test_pipeline import TINY_KWM_PATCH, TINY_MODEL, compose_cfg


# ------------------------------------------------------ training logging


def test_metric_window_computes_exact_mean_and_population_std():
    """_MetricWindow matches hand-computed mean and population std, with 0 std for a 1-step window."""
    from kwm.train import _MetricWindow

    win = _MetricWindow()
    win.update({"a": torch.tensor(3.0), "b": torch.tensor(10.0)})
    means, stds = win.flush()
    assert means == {"a": pytest.approx(3.0), "b": pytest.approx(10.0)}
    assert stds == {"a": 0.0, "b": 0.0}                              # 1 sample -> 0 std

    # Multi-step window: [1, 3, 5] has mean 3 and population std sqrt(8 / 3); [2, 2, 2] has std 0.
    for a, b in ((1.0, 2.0), (3.0, 2.0), (5.0, 2.0)):
        win.update({"a": torch.tensor(a), "b": torch.tensor(b)})
    means, stds = win.flush()
    assert means["a"] == pytest.approx(3.0)
    assert stds["a"] == pytest.approx(np.sqrt(8.0 / 3.0), rel=1e-5)
    assert means["b"] == pytest.approx(2.0)
    assert stds["b"] == pytest.approx(0.0)
    assert win.flush() == ({}, {})                                   # cleared after flush


def test_train_logs_window_mean_std_lr_grad_norm_and_tensorboard(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """train() logs window mean/std, total_loss, grad_norm, lr, val_total_loss, and TensorBoard event files."""
    from kwm.train import train

    monkeypatch.chdir(tmp_path)
    cfg = compose_cfg("train", ["experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "train.steps=5",
                                "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
                                "train.log_every=2", "train.tensorboard=true", "train.device=cpu", *TINY_KWM_PATCH])
    out = train(cfg)
    assert np.isfinite(out["total_loss"]) and np.isfinite(out["val_total_loss"])
    assert np.isfinite(out["grad_norm"]) and out["grad_norm"] >= 0.0
    assert np.isfinite(out["lr"]) and out["lr"] > 0.0

    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    train_recs = [r for r in records if "total_loss" in r]
    val_recs = [r for r in records if "val_total_loss" in r]
    assert [r["step"] for r in train_recs] == [1, 2, 4, 5]           # step 1, every log_every=2, and tail flush at step 5
    assert len(val_recs) >= 1
    assert train_recs[0]["total_loss_std"] == 0.0                    # step 1 window has 1 sample
    assert train_recs[1]["total_loss_std"] == 0.0                    # step 2 window has only step 2
    assert train_recs[2]["total_loss_std"] >= 0.0                    # step 4 averages steps 3 and 4
    assert train_recs[3]["total_loss_std"] == 0.0                    # tail step 5 window has 1 sample
    assert "delta_K_norm" in train_recs[2] and "delta_K_norm_std" in train_recs[2]
    assert "grad_norm_std" in train_recs[2] and "lr" in train_recs[2]
    assert "val_delta_K_norm" in val_recs[-1]

    tb_files = list((tmp_path / "tb").glob("events.out.tfevents.*"))
    assert len(tb_files) == 1 and tb_files[0].stat().st_size > 0     # TensorBoard events written and flushed


def test_train_tensorboard_disable_and_invalid_log_every(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """train.tensorboard=false skips tb/, and train.log_every < 1 fails loudly."""
    from kwm.train import train

    run_dir = tmp_path / "no_tb"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    cfg = compose_cfg("train", ["experiment=dino_wm_pusht", f"data.root={fake_pusht}", "train.steps=2",
                                "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
                                "train.log_every=1", "train.tensorboard=false", "train.device=cpu", *TINY_MODEL])
    out = train(cfg)
    assert np.isfinite(out["grad_norm"]) and np.isfinite(out["val_total_loss"])
    assert not (run_dir / "tb").exists()

    bad = compose_cfg("train", ["experiment=dino_wm_pusht", f"data.root={fake_pusht}", "train.log_every=0",
                                "train.device=cpu", *TINY_MODEL])
    with pytest.raises(ValueError, match="log_every"):
        train(bad)


# ----------------------------------------------------------- kwm/plot.py


def _write_synthetic_metrics(path: Path, with_std: bool = True) -> None:
    """Write a small valid metrics.jsonl file for plotting tests."""
    lines = []
    for step in (1, 2, 4, 6):
        rec = {
            "time": float(step), "epoch": 1 if step <= 4 else 2, "step": step,
            "total_loss": 2.0 / step, "L_rec_viz": 1.0 / step, "L_prop": 0.5 / step,
            "L_dyn": 0.3 / step, "L_rep": 0.2 / step, "delta_K_norm": 0.4 / step,
            "grad_norm": 1.5 / step, "lr": 1e-4 * (step / 6),
        }
        if with_std:
            for k in ("total_loss", "L_rec_viz", "L_prop", "L_dyn", "L_rep", "delta_K_norm", "grad_norm"):
                rec[f"{k}_std"] = 0.05 if step > 1 else 0.0
        lines.append(json.dumps(rec))
    for ep, step in ((1, 4), (2, 6)):
        lines.append(json.dumps({
            "time": float(step + 0.5), "epoch": ep, "step": step,
            "val_total_loss": 2.1 / step, "val_L_rec_viz": 1.1 / step, "val_delta_K_norm": 0.35 / step,
        }))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def test_plot_single_and_multi_run_and_cli(tmp_path):
    """kwm.plot renders single-run, legacy no-std, and multi-run comparison PNGs and rejects bad arguments."""
    from kwm.plot import load_metrics, main, plot_runs

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    _write_synthetic_metrics(run_a / "metrics.jsonl", with_std=True)
    _write_synthetic_metrics(run_b / "metrics.jsonl", with_std=False)  # legacy format without *_std

    parsed = load_metrics(run_a)
    assert parsed.train["total_loss"].std is not None
    assert load_metrics(run_b).train["total_loss"].std is None

    # Single run -> default output inside the run folder.
    p1 = plot_runs([run_a], logy=True)
    assert p1 == run_a / "training_curves.png" and p1.exists()
    img1 = cv2.imread(str(p1))
    assert img1 is not None and img1.shape[0] > 100 and img1.shape[1] > 100

    # Multi-run comparison via CLI entry point.
    out_cmp = tmp_path / "cmp.png"
    main([str(run_a), str(run_b), "--labels", "with-std", "legacy", "--x-axis", "epoch", "-o", str(out_cmp)])
    img2 = cv2.imread(str(out_cmp))
    assert img2 is not None and img2.shape[0] > 100 and img2.shape[1] > 100

    with pytest.raises(FileNotFoundError):
        load_metrics(tmp_path / "missing")
    with pytest.raises(ValueError, match="labels"):
        plot_runs([run_a, run_b], labels=["only-one"])
    with pytest.raises(ValueError, match="x_axis"):
        load_metrics(run_a, x_axis="wallclock")


# ------------------------------------------------------- diagnostics suite


def test_rankme_and_ridge_math_sanity():
    """RankMe hits d for full-rank identity and 1 for rank-1; ridge recovers linear weights in primal and dual forms."""
    from kwm.suites.diagnostics import _fit_ridge, _rankme

    eye_rank, eye_ratio, _ = _rankme(np.eye(8))
    assert eye_rank == pytest.approx(8.0, rel=1e-4) and eye_ratio == pytest.approx(1.0, rel=1e-4)

    rank1 = np.ones((20, 8))
    r1, _, _ = _rankme(rank1)
    assert r1 == pytest.approx(1.0, rel=1e-4)

    rng = np.random.default_rng(0)
    # Primal (F < N) and dual (N < F) solves must both recover an exact linear map with small ridge.
    for n, f in ((60, 6), (12, 30)):
        X = rng.normal(size=(n, f))
        W_true = rng.normal(size=(f, 2))
        b_true = np.array([10.0, -5.0])
        Y = X @ W_true + b_true
        model = _fit_ridge(X, Y, ridge=1e-6)
        pred = model.predict(X)
        assert np.allclose(pred, Y, atol=1e-3)

    # A near-constant train feature shifting slightly on val must not blow up predictions.
    X_dead = np.column_stack([rng.normal(size=(40, 4)), np.full((40, 1), 1e-7)])
    Y_dead = X_dead[:, :2] * 3.0
    m_dead = _fit_ridge(X_dead, Y_dead, ridge=1.0)
    X_val_shift = np.column_stack([rng.normal(size=(10, 4)), np.full((10, 1), 0.5)])
    assert np.all(np.abs(m_dead.predict(X_val_shift)) < 50.0)


def test_pose_probes_are_permutation_invariant_over_K_tokens():
    """Pooled K probe features and fitted pose probes are strictly invariant to per-sample K slot permutations."""
    from types import SimpleNamespace

    from kwm.suites.diagnostics import _evaluate_pose_probes, _pool_K_features

    rng = np.random.default_rng(7)
    n_train, n_val, n_K, d_K = 40, 16, 6, 8
    K_train = rng.normal(size=(n_train, n_K, d_K)).astype(np.float32)
    K_val = rng.normal(size=(n_val, n_K, d_K)).astype(np.float32)
    # Build targets from pooled K statistics so ridge has real signal to fit.
    feat_tr = _pool_K_features(K_train)
    feat_va = _pool_K_features(K_val)
    assert feat_tr.shape == (n_train, 4 * d_K)
    W = rng.normal(size=(4 * d_K, 7)).astype(np.float32)
    state_train = feat_tr @ W
    state_val = feat_va @ W

    # Randomly permute the n_K token slots independently for every single sample.
    K_train_perm = np.stack([k[rng.permutation(n_K)] for k in K_train])
    K_val_perm = np.stack([k[rng.permutation(n_K)] for k in K_val])
    assert np.allclose(_pool_K_features(K_train_perm), feat_tr, atol=1e-6)

    tr_a = [SimpleNamespace(K_closed=torch.from_numpy(K_train), states=state_train)]
    va_a = [SimpleNamespace(K_closed=torch.from_numpy(K_val), states=state_val)]
    ol_a = {1: [(K_val[i], state_val[i]) for i in range(4)]}

    tr_b = [SimpleNamespace(K_closed=torch.from_numpy(K_train_perm), states=state_train)]
    va_b = [SimpleNamespace(K_closed=torch.from_numpy(K_val_perm), states=state_val)]
    ol_b = {1: [(K_val_perm[i], state_val[i]) for i in range(4)]}

    res_a, scat_a, olp_a = _evaluate_pose_probes(tr_a, va_a, ol_a, ridge=1.0)
    res_b, scat_b, olp_b = _evaluate_pose_probes(tr_b, va_b, ol_b, ridge=1.0)
    for key in ("pusher_pos", "block_pos"):
        assert res_a[key]["rmse_px"] == pytest.approx(res_b[key]["rmse_px"], abs=1e-6)
        assert res_a[key]["r2"] == pytest.approx(res_b[key]["r2"], abs=1e-6)
    assert res_a["block_angle"]["mae_deg"] == pytest.approx(res_b["block_angle"]["mae_deg"], abs=1e-6)
    assert np.allclose(scat_a["pusher_pred"], scat_b["pusher_pred"], atol=1e-5)
    assert olp_a["probe_pusher_rmse_px"] == pytest.approx(olp_b["probe_pusher_rmse_px"], abs=1e-6)


def test_diagnostics_suite_end_to_end_on_kwm_patch(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """suite=diagnostics runs end to end on a trained K-WM-Patch run, producing metrics and all 4 diagnostic PNGs."""
    from kwm.eval import evaluate
    from kwm.train import train

    run_dir = tmp_path / "kwm_run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    tcfg = compose_cfg("train", ["experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "train.steps=2",
                                 "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
                                 "train.log_every=1", "train.tensorboard=false", "train.device=cpu", *TINY_KWM_PATCH])
    train(tcfg)

    ecfg = compose_cfg("eval", [
        f"run={run_dir}", "suite=diagnostics", "name=kwm_diag",
        "suite.n_episodes=2", "suite.open_loop_horizon=4", "suite.n_rollout_starts=2",
        "suite.probe_episodes=3", "suite.n_error_maps=2", "suite.visualize=true",
        f"results_dir={tmp_path / 'results'}", "device=cpu",
    ])
    res = evaluate(ecfg)

    assert res["n_val_episodes"] == 2
    assert res["max_closed_loop_steps"] == 8                         # fake_pusht length 40 // frameskip 5
    cl = res["closed_loop"]
    assert len(cl["steps"]) == 8 and len(cl["delta_K_norm_mean"]) == 7
    assert all(np.isfinite(cl["L_rec_viz_mean"])) and all(np.isfinite(cl["delta_K_norm_mean"]))
    assert cl["summary"]["L_rec_viz_in_window"] is not None

    ol = res["open_loop"]
    assert ol["horizons"] == [1, 2, 3, 4]
    for k in ("visual_mse", "proprio_mse", "persist_visual_mse", "mean_visual_mse",
              "K_norm", "K_drift", "probe_pusher_rmse_px", "probe_block_rmse_px"):
        assert len(ol[k]) == 4 and all(np.isfinite(ol[k]))

    col = res["collapse"]
    assert 0.0 <= col["attn_entropy_normalized"] <= 1.0 + 1e-6
    assert 1.0 <= col["K_rankme"] <= 16.0 + 1e-4                     # TINY_KWM_PATCH d_K=16
    assert col["mean_patch_baseline_mse"] > 0.0 and np.isfinite(col["L_rec_viz_over_baseline"])

    probes = res["probes"]
    assert probes["n_train_episodes"] == 3
    assert np.isfinite(probes["pusher_pos"]["rmse_px"]) and np.isfinite(probes["block_pos"]["rmse_px"])
    assert 0.0 <= probes["block_angle"]["mae_deg"] <= 180.0

    # All four diagnostic PNGs must exist and decode as valid images.
    for key in ("closed_loop", "open_loop", "collapse_and_probes", "patch_error_map"):
        p = Path(res["plots"][key])
        assert p.exists()
        img = cv2.imread(str(p))
        assert img is not None and img.shape[0] > 100 and img.shape[1] > 100

    # Probes and visualization can both be turned off cleanly.
    ecfg_fast = compose_cfg("eval", [
        f"run={run_dir}", "suite=diagnostics", "suite.n_episodes=1", "suite.max_steps=4",
        "suite.open_loop_horizon=2", "suite.probe_episodes=0", "suite.visualize=false",
        f"results_dir={tmp_path / 'results_fast'}", "device=cpu",
    ])
    res_fast = evaluate(ecfg_fast)
    assert res_fast["max_closed_loop_steps"] == 4
    assert res_fast["probes"] is None
    assert res_fast["plots"] == {} and res_fast["artifacts_dir"] is None


def test_diagnostics_suite_rejects_dino_wm_and_bad_settings(fake_pusht, fake_dino, tmp_path):
    """suite=diagnostics fails loudly on DINO-WM (missing K-WM belief hooks) and invalid suite settings."""
    from kwm.eval import evaluate

    dino_cfg = compose_cfg("eval", [
        "experiment=dino_wm_pusht", f"data.root={fake_pusht}", "suite=diagnostics",
        f"results_dir={tmp_path / 'r1'}", "device=cpu", *TINY_MODEL,
    ])
    with pytest.raises(ValueError, match="K-WM belief model"):
        evaluate(dino_cfg)

    bad_cfg = compose_cfg("eval", [
        "experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "suite=diagnostics",
        "suite.max_steps=1", f"results_dir={tmp_path / 'r2'}", "device=cpu", *TINY_KWM_PATCH,
    ])
    with pytest.raises(ValueError, match="max_steps"):
        evaluate(bad_cfg)
