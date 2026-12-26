"""Plot and compare open-loop visual-patch rollout results from ``suite=rollout``.

Examples::

    # Single run -> regenerates <result_dir>/rollout.png
    python -m kwm.plot_rollout results/dino_wm_rollout_20261210_120000
    # Compare DINO-WM vs. K-WM-Patch side by side on the same 4 panels
    python -m kwm.plot_rollout results/dino_wm_rollout_20261210_120000 \
        results/kwm_patch_rollout_20261210_120500 \
        --labels "DINO-WM" "K-WM-Patch" --out rollout_comparison.png

Every panel is derived from predicted DINOv2 visual patch tokens at horizons
``h = 0..H`` (where ``h = 0`` is the decoded belief at the rollout start frame
before any open-loop step):

1. Pusher position RMSE (board pixels) from the shared frozen ``PatchPoseTransformer``.
2. T-block position RMSE (board pixels) from the shared frozen ``PatchPoseTransformer``.
3. T-block orientation MAE (wrapped degrees) from the shared frozen ``PatchPoseTransformer``.
4. Visual patch MSE in the shared target space (LayerNorm or raw DINOv2).

When comparing multiple runs, ``check_compatible_protocols`` verifies that every
run used the exact same evaluation protocol (``viz_target_layernorm``, patch
geometry, ``context_mode``, ``seed``, episode/start/horizon counts, and probe
settings) and fails loudly if any setting differs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

COMPATIBLE_PROTOCOL_KEYS: tuple[str, ...] = (
    "data_name",
    "frameskip",
    "n_patches",
    "visual_dim",
    "viz_target_layernorm",
    "context_mode",
    "seed",
    "n_episodes",
    "max_steps",
    "open_loop_horizon",
    "n_rollout_starts",
    "probe_episodes",
    "probe_dim",
    "probe_depth",
    "probe_heads",
    "probe_steps",
)  # every field that must match across runs plotted on the same comparison figure


@dataclass
class RolloutRun:
    """Parsed ``suite=rollout`` output from one evaluation run."""

    label: str
    path: Path | None
    protocol: dict[str, Any]
    rollout: dict[str, Any]
    probe: dict[str, Any]
    model_visual_space: str
    post_layernorm_applied: bool


# --------------------------------------------------------------- loading


def _resolve_results_path(path: str | Path) -> Path:
    """Accept either an eval results directory or a direct ``results.json`` path."""
    p = Path(path)
    if p.is_dir():
        p = p / "results.json"
    if not p.is_file():
        raise FileNotFoundError(f"results.json not found at {p}")
    return p


def load_rollout_result(path: str | Path, label: str | None = None) -> RolloutRun:
    """Load one ``suite=rollout`` ``results.json`` file and validate its structure."""
    res_path = _resolve_results_path(path)
    data = json.loads(res_path.read_text())
    suite = data.get("suite")
    if suite != "rollout":                                        # reject plan/viz/diagnostics results loudly
        raise ValueError(f"{res_path} is from suite={suite!r}, expected suite='rollout'")
    for required in ("protocol", "rollout", "probe"):
        if required not in data or not isinstance(data[required], Mapping):
            raise ValueError(f"{res_path} is missing required {required!r} section")
    run_label = label or str(data.get("name") or res_path.parent.name)
    return RolloutRun(
        label=run_label,
        path=res_path,
        protocol=dict(data["protocol"]),
        rollout=dict(data["rollout"]),
        probe=dict(data["probe"]),
        model_visual_space=str(data.get("model_visual_space", "unknown")),
        post_layernorm_applied=bool(data.get("post_layernorm_applied", False)),
    )


def check_compatible_protocols(runs: Sequence[RolloutRun]) -> dict[str, Any]:
    """Verify every run shares an identical evaluation protocol; fail loudly on any mismatch."""
    if not runs:
        raise ValueError("at least one rollout run is required")
    ref = runs[0]
    for key in COMPATIBLE_PROTOCOL_KEYS:
        if key not in ref.protocol:
            raise ValueError(f"run {ref.label!r} is missing protocol field {key!r}")
    ref_horizons = ref.rollout.get("horizons")
    for other in runs[1:]:
        diffs: list[str] = []
        for key in COMPATIBLE_PROTOCOL_KEYS:
            if key not in other.protocol:
                raise ValueError(f"run {other.label!r} is missing protocol field {key!r}")
            a, b = ref.protocol[key], other.protocol[key]
            if a != b:
                diffs.append(f"{key}: {a!r} vs {b!r}")
        if other.rollout.get("horizons") != ref_horizons:
            diffs.append(f"horizons: {ref_horizons!r} vs {other.rollout.get('horizons')!r}")
        if diffs:
            detail = "; ".join(diffs)
            raise ValueError(
                f"cannot compare rollout runs {ref.label!r} and {other.label!r} with mismatched protocols ({detail}); "
                "re-run both models with identical suite=rollout settings"
            )
    return dict(ref.protocol)


# -------------------------------------------------------------- plotting


def _format_space_label(layernorm: bool) -> str:
    """Human-readable visual patch space tag for axis labels and titles."""
    return "LayerNorm" if layernorm else "raw"


def render_rollout_figure(
    runs: Sequence[RolloutRun],
    out_path: str | Path,
    show_std: bool = True,
    title: str | None = None,
) -> Path:
    """Render the 4-panel open-loop visual-patch rollout figure for one or more compatible runs."""
    protocol = check_compatible_protocols(runs)

    import matplotlib                                           # imported lazily so non-plotting code stays light
    matplotlib.use("Agg")                                       # headless backend for servers and CI
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    cmap = plt.get_cmap("tab10")
    space_label = _format_space_label(bool(protocol["viz_target_layernorm"]))
    ctx_label = str(protocol["context_mode"]).replace("_", "-")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    ref_r = runs[0].rollout
    hs_ref = np.asarray(ref_r["horizons"], dtype=int)

    pose_panels = (
        (axes[0, 0], "pusher_rmse_px", "persist_pusher_rmse_px", "oracle_pusher_rmse_px",
         "Pusher Position Error vs. Horizon", "Pusher Position RMSE (px)"),
        (axes[0, 1], "block_rmse_px", "persist_block_rmse_px", "oracle_block_rmse_px",
         "T-Block Position Error vs. Horizon", "T-Block Position RMSE (px)"),
        (axes[1, 0], "angle_mae_deg", "persist_angle_mae_deg", "oracle_angle_mae_deg",
         "T-Block Orientation Error vs. Horizon", "T-Block Angle MAE (deg)"),
    )
    for ax, key, persist_key, oracle_key, panel_title, y_label in pose_panels:
        for idx, run in enumerate(runs):
            hs = np.asarray(run.rollout["horizons"], dtype=int)
            ys = np.asarray(run.rollout[key], dtype=np.float64)
            ax.plot(hs, ys, "-o", color=cmap(idx % 10), linewidth=1.8, markersize=3.8, label=run.label)
        ax.plot(hs_ref, ref_r[persist_key], "--", color="#555555", linewidth=1.4, label="persistence (frame s)")
        ax.plot(hs_ref, ref_r[oracle_key], ":", color="grey", linewidth=1.5, label="real DINOv2 probe floor")
        ax.set_title(panel_title)
        ax.set_xlabel("Horizon h (model steps)")
        ax.set_ylabel(y_label)
        ax.set_ylim(bottom=0.0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    ax = axes[1, 1]
    for idx, run in enumerate(runs):
        color = cmap(idx % 10)
        hs = np.asarray(run.rollout["horizons"], dtype=int)
        mean = np.asarray(run.rollout["visual_mse"], dtype=np.float64)
        ax.plot(hs, mean, "-o", color=color, linewidth=1.8, markersize=3.8, label=run.label)
        if show_std and "visual_mse_std" in run.rollout:
            std = np.asarray(run.rollout["visual_mse_std"], dtype=np.float64)
            ax.fill_between(hs, np.maximum(mean - std, 0.0), mean + std, color=color, alpha=0.14)
    ax.plot(hs_ref, ref_r["persist_visual_mse"], "--", color="#555555", linewidth=1.4, label="persistence (frame s)")
    ax.plot(hs_ref, ref_r["mean_visual_mse"], ":", color="grey", linewidth=1.5, label="mean obs baseline")
    ax.set_title("Visual Patch MSE vs. Horizon")
    ax.set_xlabel("Horizon h (model steps)")
    ax.set_ylabel(f"Visual Patch MSE ({space_label})")
    ax.set_ylim(bottom=0.0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    if title is None:
        if len(runs) == 1:
            title = f"Open-Loop Visual-Patch Rollout — {runs[0].label} ({space_label}, {ctx_label})"
        else:
            title = f"Open-Loop Visual-Patch Rollout Comparison ({space_label}, {ctx_label})"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_rollout_runs(
    runs: Sequence[str | Path],
    out: str | Path | None = None,
    labels: Sequence[str] | None = None,
    show_std: bool = True,
    title: str | None = None,
) -> Path:
    """Load one or more ``suite=rollout`` result folders/JSONs and write the 4-panel figure."""
    if not runs:
        raise ValueError("at least one rollout result folder or results.json path is required")
    if labels is not None and len(labels) != len(runs):
        raise ValueError(f"got {len(labels)} labels for {len(runs)} runs")
    parsed = [
        load_rollout_result(p, label=(labels[i] if labels is not None else None))
        for i, p in enumerate(runs)
    ]
    if out is not None:
        out_path = Path(out)
    elif len(parsed) == 1 and parsed[0].path is not None:
        out_path = parsed[0].path.parent / "rollout.png"
    else:
        out_path = Path("rollout_comparison.png")
    return render_rollout_figure(parsed, out_path=out_path, show_std=show_std, title=title)


def main(argv: Sequence[str] | None = None) -> None:
    """``python -m kwm.plot_rollout``: CLI entry point for plotting and comparing ``suite=rollout`` runs."""
    parser = argparse.ArgumentParser(
        description="Plot and compare open-loop visual-patch rollout error across suite=rollout runs."
    )
    parser.add_argument("runs", nargs="+", help="Eval result folder(s) or results.json path(s) from suite=rollout.")
    parser.add_argument("-o", "--out", default=None, help="Output figure path (default: <dir>/rollout.png or rollout_comparison.png).")
    parser.add_argument("--labels", nargs="+", default=None, help="Legend labels matching each run.")
    parser.add_argument("--no-std", action="store_true", help="Hide +/- 1 std shaded bands on Visual Patch MSE.")
    parser.add_argument("--title", default=None, help="Optional custom figure title.")
    args = parser.parse_args(argv)
    out_path = plot_rollout_runs(args.runs, out=args.out, labels=args.labels, show_std=not args.no_std, title=args.title)
    print(f"wrote {out_path}")


if __name__ == "__main__":  # run as `python -m kwm.plot_rollout`
    main()
