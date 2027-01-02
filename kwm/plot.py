"""Plot training curves from one or more ``metrics.jsonl`` run logs.

Examples::

    # Single run -> writes <run_dir>/training_curves.png
    python -m kwm.plot runs/kwm_patch_pusht/20261205_120000
    # Compare runs side by side on the same axes
    python -m kwm.plot runs/kwm_patch_pusht/run1 runs/kwm_patch_pusht/run2 \
        --labels "l_rep=0.5" "l_rep=1.0" --out comparison.png
    # Log-scale y-axis against epoch instead of optimizer step
    python -m kwm.plot runs/kwm_patch_pusht/20261205_120000 --x-axis epoch --logy

Each line in ``metrics.jsonl`` is written by ``kwm/train.py`` via
``kwm/runs.py:log_metrics``. Train records carry window means (``<k>``),
optional window stds (``<k>_std``), and ``lr``; epoch-end validation records
carry ``val_<k>``. Older logs without ``*_std``, ``total_loss``, ``grad_norm``,
or ``lr`` are handled transparently.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

X_AXES = ("step", "epoch")                                      # allowed horizontal axis fields in metrics.jsonl
META_KEYS = frozenset({"time", "epoch", "step"})                # non-metric metadata columns written by kwm/runs.py

# Grouped panels for single-run plots and metric ordering for multi-run grids.
# Panels with no present metrics are omitted; unknown keys fall through to "Other Metrics".
PANEL_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Total Loss", ("total_loss",)),
    ("Observation Grounding", ("L_pred_viz", "L_init_rec_viz", "L_rec_viz", "L_prop", "L_obs", "L_rdmreg", "L_rdmreg_slice", "L_rdmreg_axis", "z_loss", "z_visual_loss", "z_proprio_loss", "decoder_loss")),
    ("Dynamics & Representation", ("L_dyn", "L_rep", "d_dyn", "d_rep")),
    ("Open-Loop Rollout", ("L_roll_match", "L_roll_rec_viz", "L_roll_prop", "L_roll_obs")),
    ("Correction & Variance", ("delta_K_norm", "L_var")),
    ("Target Sparsity", ("e_l0", "e_hat_l0")),
    ("Gradient Norm", ("grad_norm",)),
    ("Learning Rate", ("lr",)),
)
NO_LOGY_PANELS = frozenset({"Learning Rate", "Target Sparsity"})  # panels whose scales are not suited to --logy
NO_LOGY_METRICS = frozenset({"lr", "e_l0", "e_hat_l0"})           # individual multi-run metrics excluded from --logy


@dataclass
class Series:
    """One scalar curve extracted from ``metrics.jsonl``: x coordinates, values, and optional window std."""

    x: np.ndarray                  # (N,) float64 step or epoch values
    mean: np.ndarray               # (N,) float64 metric values (window mean for train, epoch mean for val)
    std: np.ndarray | None = None  # (N,) float64 window std when present on every point, else None


@dataclass
class RunMetrics:
    """Parsed train and validation curves from one run's ``metrics.jsonl``."""

    label: str
    path: Path
    train: dict[str, Series]       # metric name -> train Series
    val: dict[str, Series]         # metric name (without "val_" prefix) -> validation Series


def _default_label(path: Path) -> str:
    """Derive a concise legend label such as ``kwm_patch_pusht/20261205_120000`` from a run path."""
    run_dir = path if path.is_dir() else path.parent
    if run_dir.parent.name and run_dir.parent.name != ".":
        return f"{run_dir.parent.name}/{run_dir.name}"
    return run_dir.name or str(path)


def load_metrics(path: str | Path, label: str | None = None, x_axis: str = "step") -> RunMetrics:
    """Read a run folder or ``metrics.jsonl`` file into structured train and validation ``Series``.

    Args:
        path: run directory containing ``metrics.jsonl``, or direct path to a ``.jsonl`` file.
        label: legend label for this run (derived from ``path`` if omitted).
        x_axis: horizontal axis field (``"step"`` or ``"epoch"``).
    """
    if x_axis not in X_AXES:                                    # fail loudly on bad axis choice
        raise ValueError(f"x_axis must be one of {X_AXES}; got {x_axis!r}")
    p = Path(path)
    metrics_file = p / "metrics.jsonl" if p.is_dir() else p
    if not metrics_file.exists():
        raise FileNotFoundError(f"metrics file not found at {metrics_file}")

    records: list[dict[str, Any]] = []
    with open(metrics_file) as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:                                         # skip blank lines
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{metrics_file}:{line_no}: invalid JSON ({exc})") from exc
            if x_axis not in rec:
                raise ValueError(f"{metrics_file}:{line_no}: missing x_axis field {x_axis!r}")
            records.append(rec)

    # For --x-axis epoch, multiple mid-epoch log flushes share one integer epoch. Turn them into
    # monotonic fractional epochs using step progress within each epoch so curves never zigzag,
    # while epoch-end and single-record-per-epoch logs still land on exact integers (1.0, 2.0, ...).
    epoch_bounds: dict[int, tuple[float, float]] = {}
    if x_axis == "epoch" and records and all(isinstance(r.get("step"), (int, float)) for r in records):
        max_step_by_epoch: dict[int, float] = {}
        for r in records:
            ep = int(r["epoch"])
            st = float(r["step"])
            if ep not in max_step_by_epoch or st > max_step_by_epoch[ep]:
                max_step_by_epoch[ep] = st
        prev_max = 0.0
        for ep in sorted(max_step_by_epoch):
            hi = max_step_by_epoch[ep]
            epoch_bounds[ep] = (prev_max, hi)
            prev_max = hi

    raw_train: dict[str, list[tuple[float, float, float | None]]] = {}
    raw_val: dict[str, list[tuple[float, float]]] = {}
    for rec in records:
        if x_axis == "epoch" and epoch_bounds:
            ep = int(rec["epoch"])
            lo, hi = epoch_bounds[ep]
            span = hi - lo
            x = float(ep) if span <= 0.0 else (ep - 1.0) + (float(rec["step"]) - lo) / span
        else:
            x = float(rec[x_axis])
        for k, v in rec.items():
            if k in META_KEYS or not isinstance(v, (int, float)):
                continue
            if k.startswith("val_"):                            # validation scalar
                raw_val.setdefault(k.removeprefix("val_"), []).append((x, float(v)))
            elif k.endswith("_std"):                            # paired with its base train metric below
                continue
            else:
                std_val = rec.get(f"{k}_std")
                std_f = float(std_val) if isinstance(std_val, (int, float)) else None
                raw_train.setdefault(k, []).append((x, float(v), std_f))

    if not raw_train and not raw_val:
        raise ValueError(f"{metrics_file}: no metric records found")

    train_series: dict[str, Series] = {}
    for k, rows in raw_train.items():
        xs = np.array([r[0] for r in rows], dtype=np.float64)
        ys = np.array([r[1] for r in rows], dtype=np.float64)
        stds = (np.array([r[2] for r in rows], dtype=np.float64)
                if all(r[2] is not None for r in rows) else None)
        train_series[k] = Series(x=xs, mean=ys, std=stds)

    val_series = {
        k: Series(
            x=np.array([r[0] for r in rows], dtype=np.float64),
            mean=np.array([r[1] for r in rows], dtype=np.float64),
        )
        for k, rows in raw_val.items()
    }
    return RunMetrics(label=label or _default_label(p), path=metrics_file, train=train_series, val=val_series)


def _ordered_panels(runs: Sequence[RunMetrics]) -> list[tuple[str, list[str]]]:
    """Build the list of ``(panel_title, metric_keys)`` containing every key present in ``runs``."""
    present: set[str] = set()
    for r in runs:
        present.update(r.train.keys())
        present.update(r.val.keys())
    known: set[str] = set()
    panels: list[tuple[str, list[str]]] = []
    for title, keys in PANEL_GROUPS:
        kept = [k for k in keys if k in present]
        known.update(keys)
        if kept:
            panels.append((title, kept))
    extras = sorted(present - known)                            # any additional model metrics never get dropped
    if extras:
        panels.append(("Other Metrics", extras))
    return panels


def _can_logy(values: Sequence[np.ndarray]) -> bool:
    """True when at least one series is not all zero, and every such series has strictly positive means.

    A loss term switched off by its weight (e.g. ``L_rec_viz`` with
    ``loss.l_rec_viz=0``) is logged as a constant 0. It is ignored here, and
    ``_plot_series`` leaves it off log axes, so it does not force the other
    curves in its panel onto a linear axis.
    """
    nonzero = [v for v in values if np.any(v != 0)]             # drops empty and all-zero series
    return bool(nonzero) and all(np.all(v > 0) for v in nonzero)


def _plot_series(ax, series: Series, *, color, label: str, linestyle: str = "-",
                 marker: str | None = None, show_std: bool = True, logy_floor: float | None = None) -> None:
    """Draw one curve plus an optional translucent ``mean +/- std`` band on ``ax`` (all-zero curves are left off log axes)."""
    if logy_floor is not None and not np.any(series.mean != 0):  # a constant 0 has no place on a log axis (see _can_logy)
        return
    eff_marker = "o" if (marker is None and series.x.size == 1) else marker  # keep 1-point runs visible
    ax.plot(series.x, series.mean, color=color, linestyle=linestyle, marker=eff_marker,
            markersize=3.5 if eff_marker else None, linewidth=1.6, label=label)
    if show_std and series.std is not None and np.any(series.std > 0):
        lo = series.mean - series.std
        hi = series.mean + series.std
        if logy_floor is not None:                              # clamp only on log-scaled panels without crushing y-axis
            lo = np.maximum(lo, logy_floor)
            hi = np.maximum(hi, logy_floor)
        ax.fill_between(series.x, lo, hi, color=color, alpha=0.18, linewidth=0)


def plot_runs(runs: Sequence[str | Path], out: str | Path | None = None, *,
              labels: Sequence[str] | None = None, x_axis: str = "step",
              logy: bool = False, show_std: bool = True) -> Path:
    """Plot training and validation curves for one or more runs and save them to a PNG.

    Single-run plots group related metrics into panels (solid = train window
    mean with ``+/- 1 std`` shaded band, dashed = validation). Multi-run plots
    give each metric its own subplot so runs can be compared cleanly by color.

    Returns:
        Path to the written PNG file.
    """
    if not runs:
        raise ValueError("at least one run path or metrics.jsonl file is required")
    if labels is not None and len(labels) != len(runs):
        raise ValueError(f"got {len(labels)} labels for {len(runs)} runs")

    parsed = [
        load_metrics(p, label=(labels[i] if labels is not None else None), x_axis=x_axis)
        for i, p in enumerate(runs)
    ]
    panels = _ordered_panels(parsed)

    import matplotlib                                           # imported lazily so non-plotting code stays light
    matplotlib.use("Agg")                                       # headless backend for servers and CI
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cmap = plt.get_cmap("tab10")
    x_label = "Optimizer Step" if x_axis == "step" else "Epoch"

    if len(parsed) == 1:
        # Single run: group related metrics into 2 columns so losses that interact sit on shared axes.
        run = parsed[0]
        n_panels = len(panels)
        n_cols = 2 if n_panels > 1 else 1
        n_rows = math.ceil(n_panels / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 3.6 * n_rows), squeeze=False)
        for idx, (title, keys) in enumerate(panels):
            ax = axes[idx // n_cols, idx % n_cols]
            plotted_y = [
                s.mean for k in keys for s in (run.train.get(k), run.val.get(k)) if s is not None
            ]
            use_logy = logy and title not in NO_LOGY_PANELS and _can_logy(plotted_y)
            logy_floor = (0.5 * min(float(v.min()) for v in plotted_y if np.any(v != 0))) if use_logy else None
            for ci, k in enumerate(keys):
                color = cmap(ci % 10)
                if k in run.train:
                    _plot_series(ax, run.train[k], color=color, label=k, show_std=show_std, logy_floor=logy_floor)
                if k in run.val:
                    _plot_series(ax, run.val[k], color=color, label=f"{k} (val)",
                                 linestyle="--", marker="o", show_std=False, logy_floor=logy_floor)
            if use_logy:
                ax.set_yscale("log")
            ax.set_title(title)
            ax.set_xlabel(x_label)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, loc="best")
        for idx in range(n_panels, n_rows * n_cols):            # hide unused grid cells
            axes[idx // n_cols, idx % n_cols].set_visible(False)
        fig.suptitle(f"Training Curves — {run.label}", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
    else:
        # Multiple runs: one subplot per metric so each color maps 1-to-1 to a run.
        metrics = [k for _, keys in panels for k in keys]
        n_metrics = len(metrics)
        n_cols = min(3, n_metrics)
        n_rows = math.ceil(n_metrics / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 3.3 * n_rows), squeeze=False)
        for idx, k in enumerate(metrics):
            ax = axes[idx // n_cols, idx % n_cols]
            plotted_y = [
                s.mean for run in parsed for s in (run.train.get(k), run.val.get(k)) if s is not None
            ]
            use_logy = logy and k not in NO_LOGY_METRICS and _can_logy(plotted_y)
            logy_floor = (0.5 * min(float(v.min()) for v in plotted_y if np.any(v != 0))) if use_logy else None
            for ri, run in enumerate(parsed):
                color = cmap(ri % 10)
                if k in run.train:
                    _plot_series(ax, run.train[k], color=color, label=run.label, show_std=show_std, logy_floor=logy_floor)
                if k in run.val:
                    _plot_series(ax, run.val[k], color=color, label=f"{run.label} (val)",
                                 linestyle="--", marker="o", show_std=False, logy_floor=logy_floor)
            if use_logy:
                ax.set_yscale("log")
            ax.set_title(k)
            ax.set_xlabel(x_label)
            ax.grid(True, alpha=0.3)
        for idx in range(n_metrics, n_rows * n_cols):
            axes[idx // n_cols, idx % n_cols].set_visible(False)
        # Figure-level legend lists every run regardless of whether it logged metrics[0].
        handles = [Line2D([0], [0], color=cmap(ri % 10), linewidth=2.0, label=run.label) for ri, run in enumerate(parsed)]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955),
                   ncol=min(len(handles), 5), fontsize=8.5, frameon=False)
        fig.suptitle("Training Comparison (solid = train, dashed = val)", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.92))

    if out is not None:
        out_path = Path(out)
    elif len(parsed) == 1:
        out_path = parsed[0].path.parent / "training_curves.png"
    else:
        out_path = Path("training_curves.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(argv: Sequence[str] | None = None) -> None:
    """``python -m kwm.plot``: CLI entry point for plotting one or more training runs."""
    parser = argparse.ArgumentParser(description="Plot K-WM training curves from metrics.jsonl logs.")
    parser.add_argument("runs", nargs="+", help="Run folder(s) or metrics.jsonl file path(s).")
    parser.add_argument("-o", "--out", default=None, help="Output PNG path (default: <run_dir>/training_curves.png).")
    parser.add_argument("--labels", nargs="+", default=None, help="Legend labels matching each run.")
    parser.add_argument("--x-axis", choices=X_AXES, default="step", help="Horizontal axis (default: step).")
    parser.add_argument("--logy", action="store_true", help="Use log y-scale for positive loss/norm axes.")
    parser.add_argument("--no-std", action="store_true", help="Hide +/- 1 std shaded bands.")
    args = parser.parse_args(argv)
    out_path = plot_runs(args.runs, out=args.out, labels=args.labels, x_axis=args.x_axis,
                         logy=args.logy, show_std=not args.no_std)
    print(f"wrote {out_path}")


if __name__ == "__main__":  # run as `python -m kwm.plot`
    main()
