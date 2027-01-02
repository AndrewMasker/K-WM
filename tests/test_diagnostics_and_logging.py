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


def test_train_console_output_groups_metrics_onto_readable_lines(fake_pusht, fake_dino, tmp_path, monkeypatch, capsys):
    """_format_metric_lines and train() print grouped multi-line [train], [val], and [ckpt] console blocks."""
    from kwm.train import _format_metric_lines, train

    # Multi-group K-WM metrics split into aligned closed / rollout / diag rows; val_ prefix is stripped.
    kwm_lines = _format_metric_lines({
        "val_total_loss": 1.5, "val_L_rec_viz": 0.9, "val_L_prop": 0.2, "val_L_dyn": 0.1,
        "val_L_roll_match": 0.3, "val_L_roll_rec_viz": 0.8, "val_d_dyn": 0.1, "val_delta_K_norm": 0.4,
    }, strip_prefix="val_")
    assert len(kwm_lines) == 3
    assert kwm_lines[0].startswith("  closed:") and "L_rec_viz 0.9000" in kwm_lines[0]
    assert kwm_lines[1].startswith("  rollout:") and "L_roll_match 0.3000" in kwm_lines[1]
    assert kwm_lines[2].startswith("  diag:") and "delta_K_norm 0.4000" in kwm_lines[2]
    assert all("val_" not in line and "total_loss" not in line for line in kwm_lines)

    # Single-group models (e.g. DINO-WM) use one "losses:" label and wrap when exceeding max_per_line.
    dino_lines = _format_metric_lines(
        {"total_loss": 0.4, "z_loss": 0.4, "z_visual_loss": 0.3, "z_proprio_loss": 0.1, "grad_norm": 1.2},
        max_per_line=2,
    )
    assert len(dino_lines) == 2
    assert dino_lines[0].startswith("  losses:") and "z_visual_loss 0.3000" in dino_lines[0]
    assert dino_lines[1].startswith("           ") and "z_proprio_loss 0.1000" in dino_lines[1]

    # End-to-end train() emits structured startup lines, multi-line train/val blocks, and checkpoint confirmation.
    run_dir = tmp_path / "console_run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    capsys.readouterr()                                              # clear any prior captured output
    cfg = compose_cfg("train", ["experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "train.steps=3",
                                "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
                                "train.log_every=2", "train.tensorboard=false", "train.device=cpu", *TINY_KWM_PATCH])
    train(cfg)
    out = capsys.readouterr().out
    for marker in ("[train] run:", "[train] data:", "[train] plan:", "[train] device:",
                   "[train] epoch 1 | step 1/3", "  total:", "  closed:", "  rollout:", "  diag:",
                   "[val]   epoch 1 | step 3/3", "[ckpt]  saved checkpoints/last.pt"):
        assert marker in out, f"missing {marker!r} in console output:\n{out}"


def test_train_multi_worker_spawn_survives_mid_epoch_val_and_resume(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """Multi-worker spawn loaders pickle cleanly and complete mid-epoch validation + resume with TensorBoard active."""
    import pickle

    from kwm.train import _make_worker_init_fn, train

    # worker_init_fn must be picklable so multiprocessing_context="spawn" works on Linux and Windows.
    restored = pickle.loads(pickle.dumps(_make_worker_init_fn(0)))
    assert callable(restored)

    run_dir = tmp_path / "spawn_run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    common = ["experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "train.batch_size=2", "train.num_workers=2",
              "train.val_batches=1", "train.log_every=2", "train.val_every_steps=2", "train.save_every_steps=2",
              "train.tensorboard=true", "train.device=cpu", *TINY_KWM_PATCH]
    train(compose_cfg("train", [*common, "train.steps=4"]))
    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    val_steps = [r["step"] for r in records if "val_total_loss" in r]
    assert val_steps == [2, 4]                                       # mid-epoch val at step 2 did not deadlock, then exit val at 4

    # Resuming mid-epoch with num_workers=2 skips completed batches and runs another mid-epoch validation cleanly.
    resume_dir = tmp_path / "spawn_resume"
    resume_dir.mkdir()
    monkeypatch.chdir(resume_dir)
    train(compose_cfg("train", [*common, "train.steps=6", f"train.resume={run_dir / 'checkpoints' / 'last.pt'}"]))
    res_records = [json.loads(line) for line in (resume_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in res_records if "val_total_loss" in r] == [6]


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


@pytest.mark.parametrize(("prior", "rectify", "mu"), [
    ("laplace", True, 0.0), ("laplace", True, -0.7), ("laplace", True, 0.5),
    ("gaussian", True, 0.0), ("gaussian", True, -0.5),
    ("laplace", False, 0.0), ("gaussian", False, 0.0),
])
def test_lp_target_density_and_histogram_share_one_scale(prior, rectify, mu):
    """The prior curve integrates to its l0, and the histogram of draws from that prior lands on the curve."""
    from kwm.models.kwm_lp import RDMRegConfig, sample_rdmreg_target
    from kwm.suites.diagnostics import _active_density, _lp_target_pdf_and_l0

    cfg = RDMRegConfig(prior=prior, rectify=rectify, mu=mu)
    xs = np.linspace(0.0 if rectify else -30.0, 30.0, 60_001)
    pdf, l0, _ = _lp_target_pdf_and_l0(cfg, xs)
    area = np.sum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(xs))          # trapezoid rule
    assert area == pytest.approx(l0, abs=1e-3)                       # area = active fraction (1 for a dense prior)
    if not rectify:                                                  # the dense figure uses matplotlib's own density=True
        return

    e = sample_rdmreg_target((400_000,), prior=prior, rectify=True, mu=mu,
                             generator=torch.Generator().manual_seed(0)).numpy()
    assert (e > 0).mean() == pytest.approx(l0, abs=5e-3)
    edges, density = _active_density(e, hi=float(e.max()))
    assert (density * np.diff(edges)).sum() == pytest.approx((e > 0).mean(), abs=1e-6)  # bars' area = active fraction
    edges, density = _active_density(e, hi=3.0)                      # narrow bins, so a bin's mean density is near its center's
    centers = 0.5 * (edges[:-1] + edges[1:])
    assert np.allclose(density, _lp_target_pdf_and_l0(cfg, centers)[0], atol=0.02)


def test_active_density_handles_all_zero_embeddings():
    """A fully collapsed embedding has no active coordinates: zero density everywhere, no division by zero."""
    from kwm.suites.diagnostics import _active_density

    edges, density = _active_density(np.zeros(100), hi=1.0)
    assert len(edges) == 41 and np.array_equal(density, np.zeros(40))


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


def test_cross_attn_pose_probe_slot_specialization_permutation_invariance_and_head_resolution():
    """Cross-attention probes recover content-addressed slots where pooled ridge fails, stay permutation-invariant, and track decoder.n_heads."""
    from types import SimpleNamespace

    from kwm.suites.diagnostics import (
        _evaluate_cross_attn_probes,
        _evaluate_pose_probes,
        _resolve_probe_attn_heads,
    )

    # Head resolution tracks model.cfg.decoder.n_heads, falls back when decoder is absent, and respects overrides.
    assert _resolve_probe_attn_heads(SimpleNamespace(cfg=SimpleNamespace(decoder=SimpleNamespace(n_heads=8))), None) == 8
    assert _resolve_probe_attn_heads(SimpleNamespace(cfg=SimpleNamespace(proprio_readout=SimpleNamespace(n_heads=6))), None) == 6
    assert _resolve_probe_attn_heads(SimpleNamespace(cfg=SimpleNamespace(corrector=SimpleNamespace(n_heads=5))), None) == 5
    assert _resolve_probe_attn_heads(SimpleNamespace(), None) == 4
    assert _resolve_probe_attn_heads(SimpleNamespace(cfg=SimpleNamespace(decoder=SimpleNamespace(n_heads=8))), 2) == 2
    assert _resolve_probe_attn_heads(SimpleNamespace(cfg=SimpleNamespace(decoder=SimpleNamespace(n_heads=8))), 0) == 0

    # Construct slot-specialized K where pusher, T-block, and distractors share coordinate dims [8:12]
    # and are distinguished only by content tags in dims [0:8], in random slot order per sample.
    rng = np.random.default_rng(11)
    n_train, n_val, n_K, d_K = 240, 64, 6, 16
    tag_pusher = np.array([1, 1, -1, -1, 1, -1, 1, -1], dtype=np.float32) * 2.0
    tag_block = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float32) * 2.0

    def _make_split(n: int) -> tuple[np.ndarray, np.ndarray]:
        K = np.zeros((n, n_K, d_K), dtype=np.float32)
        S = np.zeros((n, 7), dtype=np.float32)
        S[:, 0:2] = rng.uniform(50.0, 450.0, size=(n, 2))            # pusher x, y (px)
        S[:, 2:4] = rng.uniform(50.0, 450.0, size=(n, 2))            # block x, y (px)
        S[:, 4] = rng.uniform(-np.pi, np.pi, size=(n,))              # block angle (rad)
        for i in range(n):
            perm = rng.permutation(n_K)
            # Pusher slot: tag_pusher + scaled (ax, ay) in shared dims [8:10]
            K[i, perm[0], :8] = tag_pusher
            K[i, perm[0], 8:10] = (S[i, 0:2] - 250.0) / 100.0
            # T-block slot: tag_block + scaled (bx, by, cos, sin) in shared dims [8:12]
            K[i, perm[1], :8] = tag_block
            K[i, perm[1], 8:10] = (S[i, 2:4] - 250.0) / 100.0
            K[i, perm[1], 10:12] = [np.cos(S[i, 4]), np.sin(S[i, 4])]
            # Distractor slots have random tags and overwrite the exact same value dims [8:12].
            for slot in perm[2:]:
                K[i, slot, :8] = rng.normal(scale=0.6, size=8)
                K[i, slot, 8:12] = rng.uniform(-2.5, 2.5, size=4)
        return K, S

    K_tr, S_tr = _make_split(n_train)
    K_va, S_va = _make_split(n_val)
    tr_ep = [SimpleNamespace(K_closed=torch.from_numpy(K_tr), states=S_tr)]
    va_ep = [SimpleNamespace(K_closed=torch.from_numpy(K_va), states=S_va)]
    ol_pairs = {1: [(K_va[i], S_va[i]) for i in range(12)]}

    ridge_res, _, _ = _evaluate_pose_probes(tr_ep, va_ep, ol_pairs, ridge=1.0)
    attn_res, attn_scat, ol_attn = _evaluate_cross_attn_probes(
        tr_ep, va_ep, ol_pairs, n_heads=4, steps=200, seed=0, device=torch.device("cpu"),
    )

    # Cross-attention routes to the tagged slots and dramatically beats pooled ridge.
    assert attn_res["pusher_pos"]["r2"] > 0.95
    assert attn_res["block_pos"]["r2"] > 0.95
    assert attn_res["block_angle"]["mae_deg"] < 15.0
    assert attn_res["pusher_pos"]["rmse_px"] < ridge_res["pusher_pos"]["rmse_px"] * 0.25
    assert attn_res["block_pos"]["rmse_px"] < ridge_res["block_pos"]["rmse_px"] * 0.25
    assert attn_res["pusher_pos"]["attn_entropy_normalized"] < 0.75   # well below uniform (1.0)
    assert attn_res["pusher_block_attn_overlap"] < 0.50               # pusher & block focus on different slots
    assert ol_attn["attn_probe_pusher_rmse_px"][0] < 35.0

    # Single-head probe concentrates almost exclusively on each object's tagged slot.
    attn_h1, _, _ = _evaluate_cross_attn_probes(
        tr_ep, va_ep, ol_pairs, n_heads=1, steps=200, seed=0, device=torch.device("cpu"),
    )
    assert attn_h1["pusher_pos"]["attn_entropy_normalized"] < 0.45
    assert attn_h1["pusher_block_attn_overlap"] < 0.25

    # Strictly permutation-invariant when every sample's K slots are re-permuted independently.
    K_tr_perm = np.stack([k[rng.permutation(n_K)] for k in K_tr])
    K_va_perm = np.stack([k[rng.permutation(n_K)] for k in K_va])
    attn_perm, scat_perm, ol_perm = _evaluate_cross_attn_probes(
        [SimpleNamespace(K_closed=torch.from_numpy(K_tr_perm), states=S_tr)],
        [SimpleNamespace(K_closed=torch.from_numpy(K_va_perm), states=S_va)],
        {1: [(K_va_perm[i], S_va[i]) for i in range(12)]},
        n_heads=4, steps=200, seed=0, device=torch.device("cpu"),
    )
    # Permuting changes the order of float32 sums, and 200 optimizer steps amplify that differently on each CPU, so allow
    # 0.01 px (a real slot dependence would cost many pixels).
    assert attn_perm["pusher_pos"]["rmse_px"] == pytest.approx(attn_res["pusher_pos"]["rmse_px"], abs=1e-2)
    assert attn_perm["block_pos"]["rmse_px"] == pytest.approx(attn_res["block_pos"]["rmse_px"], abs=1e-2)
    assert attn_perm["pusher_block_attn_overlap"] == pytest.approx(attn_res["pusher_block_attn_overlap"], abs=1e-3)
    assert np.allclose(scat_perm["pusher_pred"], attn_scat["pusher_pred"], atol=5e-2)
    assert ol_perm["attn_probe_pusher_rmse_px"] == pytest.approx(ol_attn["attn_probe_pusher_rmse_px"], abs=1e-2)

    # Outer inference_mode + bf16 autocast (as in kwm/eval.py) must be disabled inside probe fitting and predict().
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        attn_amp, scat_amp, ol_amp = _evaluate_cross_attn_probes(
            tr_ep, va_ep, ol_pairs, n_heads=4, steps=200, seed=0, device=torch.device("cpu"),
        )
    assert attn_amp["pusher_pos"]["rmse_px"] == pytest.approx(attn_res["pusher_pos"]["rmse_px"], abs=1e-5)
    assert attn_amp["block_pos"]["rmse_px"] == pytest.approx(attn_res["block_pos"]["rmse_px"], abs=1e-5)
    assert np.allclose(scat_amp["pusher_pred"], attn_scat["pusher_pred"], atol=1e-5)
    assert ol_amp["attn_probe_pusher_rmse_px"] == pytest.approx(ol_attn["attn_probe_pusher_rmse_px"], abs=1e-5)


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
        "suite.probe_episodes=3", "suite.probe_attn_steps=20", "suite.n_error_maps=2", "suite.visualize=true",
        f"results_dir={tmp_path / 'results'}", "device=cpu",
    ])
    res = evaluate(ecfg)

    assert res["n_val_episodes"] == 2
    assert res["max_closed_loop_steps"] == 8                         # fake_pusht length 40 // frameskip 5
    cl = res["closed_loop"]
    assert len(cl["steps"]) == 8 and len(cl["delta_K_norm_mean"]) == 7
    assert len(cl["L_pred_viz_mean"]) == 7 and all(np.isfinite(cl["L_pred_viz_mean"]))
    assert all(np.isfinite(cl["L_rec_viz_mean"])) and all(np.isfinite(cl["delta_K_norm_mean"]))
    assert cl["summary"]["L_pred_viz_in_window"] is not None
    assert cl["summary"]["L_rec_viz_in_window"] is not None

    ol = res["open_loop"]
    assert ol["horizons"] == [1, 2, 3, 4]
    for k in ("visual_mse", "proprio_mse", "persist_visual_mse", "mean_visual_mse",
              "K_norm", "K_drift", "probe_pusher_rmse_px", "probe_block_rmse_px",
              "attn_probe_pusher_rmse_px", "attn_probe_block_rmse_px", "attn_probe_angle_mae_deg"):
        assert len(ol[k]) == 4 and all(np.isfinite(ol[k]))

    col = res["collapse"]
    assert 0.0 <= col["attn_entropy_normalized"] <= 1.0 + 1e-6
    assert 1.0 <= col["K_rankme"] <= 16.0 + 1e-4                     # TINY_KWM_PATCH d_K=16
    assert col["K_dim"] == 16 and len(col["K_singular_values"]) == 16
    assert col["mean_patch_baseline_mse"] > 0.0
    assert np.isfinite(col["L_pred_viz_mean"]) and np.isfinite(col["L_pred_viz_over_baseline"])
    assert np.isfinite(col["L_rec_viz_over_baseline"])
    assert res["val_episode_indices"] == [0, 1]
    assert res["counts"]["n_val_episodes"] == 2 and res["counts"]["n_closed_loop_transitions"] > 0
    assert res["counts"]["n_open_loop_steps"] == sum(ol["count"])
    assert res["timing"]["total_seconds"] >= 0.0 and res["timing"]["ms_per_closed_loop_step"] >= 0.0
    assert res["timing"]["ms_per_open_loop_step"] >= 0.0 and res["eval_timing"]["suite_seconds"] >= 0.0

    probes = res["probes"]
    assert probes["n_train_episodes"] == 3
    assert np.isfinite(probes["pusher_pos"]["rmse_px"]) and np.isfinite(probes["block_pos"]["rmse_px"])
    assert 0.0 <= probes["block_angle"]["mae_deg"] <= 180.0
    ca = probes["cross_attn"]
    assert ca is not None and ca["n_heads"] == 2                     # tracks TINY_KWM_PATCH decoder.n_heads=2
    assert np.isfinite(ca["pusher_pos"]["rmse_px"]) and np.isfinite(ca["block_pos"]["rmse_px"])
    assert 0.0 <= ca["block_angle"]["mae_deg"] <= 180.0
    assert 0.0 <= ca["pusher_pos"]["attn_entropy_normalized"] <= 1.0 + 1e-6
    assert 0.0 <= ca["pusher_block_attn_overlap"] <= 1.0 + 1e-6

    # All four diagnostic PNGs must exist and decode as valid images, alongside results.json and config.yaml.
    out_dir = Path(res["artifacts_dir"])
    assert (out_dir / "results.json").is_file() and (out_dir / "config.yaml").is_file()
    for key in ("closed_loop", "open_loop", "collapse_and_probes", "patch_error_map"):
        p = Path(res["plots"][key])
        assert p.exists()
        img = cv2.imread(str(p))
        assert img is not None and img.shape[0] > 100 and img.shape[1] > 100

    # Cross-attention probe can be disabled independently (probe_attn_heads=0) while keeping ridge.
    ecfg_no_attn = compose_cfg("eval", [
        f"run={run_dir}", "suite=diagnostics", "suite.n_episodes=1", "suite.max_steps=4",
        "suite.open_loop_horizon=2", "suite.probe_episodes=2", "suite.probe_attn_heads=0",
        "suite.visualize=false", f"results_dir={tmp_path / 'results_no_attn'}", "device=cpu",
    ])
    res_no_attn = evaluate(ecfg_no_attn)
    assert res_no_attn["probes"] is not None and res_no_attn["probes"]["cross_attn"] is None
    assert "attn_probe_pusher_rmse_px" not in res_no_attn["open_loop"]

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

    for bad_ovr, match in (
        ("suite.max_steps=1", "max_steps"),
        ("suite.probe_attn_heads=-1", "probe_attn_heads"),
        ("suite.probe_attn_steps=0", "probe_attn_steps"),
    ):
        bad_cfg = compose_cfg("eval", [
            "experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "suite=diagnostics",
            bad_ovr, f"results_dir={tmp_path / 'r_bad'}", "device=cpu", *TINY_KWM_PATCH,
        ])
        with pytest.raises(ValueError, match=match):
            evaluate(bad_cfg)


def test_lp_target_pos_frac_and_std_and_dim_reporting():
    """Dense priors report exact P(X > 0) (0.50 at mu=0), explicit scale reports its true std, and K_dim/e_dim use feature width."""
    from types import SimpleNamespace

    from kwm.models.kwm_lp import RDMRegConfig
    from kwm.suites.diagnostics import _compute_collapse_metrics, _lp_target_pos_frac_and_std

    pos_dense, std_dense = _lp_target_pos_frac_and_std(RDMRegConfig(prior="gaussian", rectify=False, mu=0.0))
    assert pos_dense == pytest.approx(0.5, abs=1e-6) and std_dense == pytest.approx(1.0, abs=1e-6)

    pos_exp, std_exp = _lp_target_pos_frac_and_std(RDMRegConfig(prior="gaussian", rectify=False, mu=0.0, scale=2.5))
    assert pos_exp == pytest.approx(0.5, abs=1e-6) and std_exp == pytest.approx(2.5, abs=1e-6)

    # Fewer frames than d_target / fewer rows than d_K: K_dim and e_dim still report actual widths, not min(N, d).
    ep = SimpleNamespace(
        K_closed=torch.randn(3, 2, 16),                                    # 6 rows < d_K=16
        z_obs=np.random.randn(2, 2, 16).astype(np.float32),
        z_glob=None,
        n_kv=5,
        attn_ent=np.ones((2, 2), dtype=np.float64),
        attn_ent_k=np.ones((2, 2), dtype=np.float64),
        attn_ent_glob=None,
        tgt_e=torch.randn(3, 32),                                          # 3 rows < d_target=32
        pred_e_hat=np.random.randn(2, 32).astype(np.float32),
        L_obs=np.array([0.5, 0.4], dtype=np.float64),
    )
    summary, _ = _compute_collapse_metrics([ep], mean_baseline=1.0, grounding_mode="lp")
    assert summary["K_dim"] == 16 and summary["e_dim"] == 32
    assert summary["e_rankme_ratio"] == pytest.approx(summary["e_rankme"] / 32.0, abs=1e-9)


def test_plot_fractional_epochs_logy_bands_single_point_and_heterogeneous_legend(tmp_path, monkeypatch):
    """kwm.plot maps multi-flush epochs monotonically, avoids 1e-12 logy crush, marks 1-point runs, and legends all runs."""
    import matplotlib.pyplot as plt

    from kwm.plot import load_metrics, plot_runs

    # 1. Multi-flush epochs become strictly monotonic fractional epochs aligned with mid-epoch val.
    run_a = tmp_path / "run_a"
    run_a.mkdir()
    (run_a / "metrics.jsonl").write_text("\n".join([
        json.dumps({"epoch": 1, "step": 50, "total_loss": 0.05, "total_loss_std": 0.08, "e_l0": 0.4, "e_l0_std": 0.5}),
        json.dumps({"epoch": 1, "step": 50, "val_total_loss": 0.06}),
        json.dumps({"epoch": 1, "step": 100, "total_loss": 0.04, "total_loss_std": 0.01, "e_l0": 0.5, "e_l0_std": 0.05}),
        json.dumps({"epoch": 2, "step": 150, "total_loss": 0.03, "total_loss_std": 0.01, "e_l0": 0.5, "e_l0_std": 0.05}),
        json.dumps({"epoch": 2, "step": 200, "total_loss": 0.02, "total_loss_std": 0.005, "e_l0": 0.5, "e_l0_std": 0.02}),
    ]) + "\n")
    m_ep = load_metrics(run_a, x_axis="epoch")
    assert list(m_ep.train["total_loss"].x) == pytest.approx([0.5, 1.0, 1.5, 2.0])
    assert list(m_ep.val["total_loss"].x) == pytest.approx([0.5])

    # 2. --logy clamps log panels near min_pos * 0.5 (never 1e-12) and leaves NO_LOGY panels unclamped.
    captured_figs = []
    real_savefig = plt.Figure.savefig

    def _capture(self, *args, **kwargs):
        captured_figs.append((
            [(ax.get_title(), ax.get_yscale(), ax.get_ylim()) for ax in self.axes if ax.get_visible()],
            [t.get_text() for leg in self.legends for t in leg.get_texts()],
        ))
        return real_savefig(self, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", _capture)
    plot_runs([run_a], out=tmp_path / "single.png", logy=True)
    panels_info, _ = captured_figs[-1]
    by_title = {t: (sc, yl) for t, sc, yl in panels_info}
    assert by_title["Total Loss"][0] == "log" and by_title["Total Loss"][1][0] > 1e-3  # not crushed to ~1e-13
    assert by_title["Target Sparsity"][0] == "linear" and by_title["Target Sparsity"][1][0] < 0.0  # unclamped negative std band

    # 3. Single-point run + heterogeneous multi-run comparison (run_b has no total_loss) puts both runs in legend.
    run_b = tmp_path / "run_b"
    run_b.mkdir()
    (run_b / "metrics.jsonl").write_text(json.dumps({"epoch": 1, "step": 1, "L_obs": 0.5}) + "\n")
    plot_runs([run_a, run_b], labels=["A", "B"], out=tmp_path / "multi.png")
    _, fig_legend_texts = captured_figs[-1]
    assert fig_legend_texts == ["A", "B"]


def test_plot_logy_ignores_loss_terms_that_are_switched_off(tmp_path, monkeypatch):
    """A loss logged as a constant 0 (weight 0) is left off log axes and does not force its panel onto a linear axis."""
    import matplotlib.pyplot as plt

    from kwm.plot import plot_runs

    def _write_run(name: str, l_rec_viz: list[float]) -> Path:
        """Three-step kwm_patch-like log with the given L_rec_viz curve and L_roll_match switched off."""
        run = tmp_path / name
        run.mkdir()
        (run / "metrics.jsonl").write_text("".join(
            json.dumps({"epoch": 1, "step": 10 * (i + 1), "L_pred_viz": 1.0 / (i + 1), "L_pred_viz_std": 0.1,
                        "L_rec_viz": rec, "L_rec_viz_std": 0.0, "L_roll_match": 0.0}) + "\n"
            for i, rec in enumerate(l_rec_viz)
        ))
        return run

    captured = []                                                   # one {title: (yscale, y-limits, curve labels)} per figure
    real_savefig = plt.Figure.savefig

    def _capture(self, *args, **kwargs):
        captured.append({ax.get_title(): (ax.get_yscale(), ax.get_ylim(), [ln.get_label() for ln in ax.lines])
                         for ax in self.axes if ax.get_visible()})
        return real_savefig(self, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", _capture)
    off = _write_run("off", [0.0, 0.0, 0.0])                        # switched-off L_rec_viz (l_rec_viz = 0)
    on = _write_run("on", [0.9, 0.6, 0.3])                          # posterior reconstruction enabled
    dips = _write_run("dips", [0.9, 0.0, 0.3])                      # a live curve that touches 0 cannot be log-scaled

    # 1. Single run: the panel stays log-scaled, with sane limits and without the zero curve.
    plot_runs([off], out=tmp_path / "off.png", logy=True)
    scale, ylim, curves = captured[-1]["Observation Grounding"]
    assert scale == "log" and ylim[0] > 0.05 and curves == ["L_pred_viz"]
    assert captured[-1]["Open-Loop Rollout"][0] == "linear"         # nothing but zeros: linear, curve still drawn
    assert captured[-1]["Open-Loop Rollout"][2] == ["L_roll_match"]

    # 2. Without --logy the zero curve is drawn as before; a curve that only touches 0 still forces a linear axis.
    plot_runs([off], out=tmp_path / "linear.png")
    assert captured[-1]["Observation Grounding"][2] == ["L_pred_viz", "L_rec_viz"]
    plot_runs([dips], out=tmp_path / "dips.png", logy=True)
    assert captured[-1]["Observation Grounding"][0] == "linear"

    # 3. Comparing runs: the run with the term on keeps its log axis next to one with the term off.
    plot_runs([off, on], labels=["off", "on"], out=tmp_path / "compare.png", logy=True)
    assert captured[-1]["L_rec_viz"][0] == "log" and captured[-1]["L_rec_viz"][2] == ["on"]
