"""Training entry point: python -m kwm.train [overrides] (see docs/subsystems/dino_wm_baseline.md).

Examples::

    # Retrain DINO-WM on Push-T from video, as DINO-WM does (the default experiment)
    python -m kwm.train
    # ... or from cached DINOv2 tokens (build them first with kwm.data.cache)
    python -m kwm.train data.use_cache=true model.load_encoder=false

The loop is model-agnostic. It needs four things from the model:
``loss(batch) -> (loss, parts)``, ``configure_optimizers() -> [optimizers]``,
``train_window() -> (frames, frameskip)`` for the data windows, and
optionally ``trainable_state_dict()`` for what to save.

What happens when you run it::

    configs/train.yaml + experiment + overrides        (Hydra composes one config)
      -> build_model(cfg.model)                         kwm/registry.py: name -> kwm/models/<name>/build()
      -> model.configure_optimizers()
      -> model.train_window() -> build_datasets(...)    windows of (frames, frameskip)
      -> for each epoch: for each batch:
             loss, parts = model.loss(batch); backward; step every optimizer
         then validation loss, then save checkpoints/last.pt and epoch_N.pt
"""

from __future__ import annotations

from functools import partial
import hashlib
import math
import multiprocessing as mp
import random
import time
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset, Sampler, Subset

from kwm.config.schema import LR_SCHEDULES, TrainSettings, register_schemas
from kwm.data.datasets import build_datasets
from kwm.perf import apply_perf, format_perf, resolve_perf
from kwm.progress import fmt_rate, fmt_time, log
from kwm.registry import build_model
from kwm.runs import (CheckpointState, load_checkpoint, log_metrics, output_dir,
                      save_best_checkpoint, save_checkpoint, save_config)

register_schemas()          # must happen before @hydra.main composes the config


def lr_multiplier(step: int, total_steps: int, warmup_steps: int = 0, schedule: str = "constant") -> float:
    """Stateless LR multiplier for 1-indexed optimizer ``step`` (linear warmup, then constant or cosine decay).

    Keeping the schedule a pure function of ``step`` means checkpoint resume
    continues at the exact right LR without storing separate scheduler state.

    Args:
        step: 1-indexed optimizer step about to execute (>= 1).
        total_steps: planned total optimizer steps for the run (>= 1).
        warmup_steps: steps of linear ramp from ``1 / warmup_steps`` to ``1.0``
            (0 disables warmup).
        schedule: ``"constant"`` (stays at 1.0 after warmup) or ``"cosine"``
            (half-cosine decay from 1.0 toward 0.0 over the remaining steps).
    """
    if step < 1:                                                # optimizer steps are 1-indexed
        raise ValueError(f"step must be >= 1; got {step}")
    if total_steps < 1:                                         # a run must plan at least one step
        raise ValueError(f"total_steps must be >= 1; got {total_steps}")
    if warmup_steps < 0:                                        # negative warmup makes no sense
        raise ValueError(f"warmup_steps must be >= 0; got {warmup_steps}")
    if schedule not in LR_SCHEDULES:                            # fail loudly on unknown schedules
        raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}; got {schedule!r}")
    if warmup_steps > 0 and step <= warmup_steps:               # linear ramp: step 1..warmup_steps -> 1/W .. 1.0
        return step / warmup_steps
    if schedule == "constant":                                  # flat after warmup (DINO-WM parity)
        return 1.0
    # Half-cosine decay after warmup: first post-warmup step starts at 1.0 (matches PyTorch CosineAnnealingLR
    # and keeps 1-step smoke tests non-zero), then decays smoothly toward 0.0 by total_steps.
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = min(max(step - warmup_steps - 1, 0) / decay_steps, 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def derive_seed(base_seed: int, *parts: object) -> int:
    """Derive a deterministic 63-bit seed from ``base_seed`` and domain/index ``parts`` via BLAKE2b.

    Unlike Python's ``hash()`` (salted per process), this returns the exact
    same non-negative 63-bit integer across processes and machines, fitting
    cleanly in ``torch.Generator.manual_seed``.
    """
    payload = "|".join([str(base_seed), *(str(p) for p in parts)]).encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def seed_everything(seed: int) -> None:
    """Seed Python's, NumPy's and torch's global random number generators."""
    random.seed(seed)        # Python's random (used by the plan suite's goal sampling)
    np.random.seed(seed)     # NumPy's global RNG
    torch.manual_seed(seed)  # torch, on CPU and every GPU: weight init, dropout, shuffling


def _init_dataloader_worker(base_seed: int, worker_id: int) -> None:
    """Seed one DataLoader worker deterministically (top-level so ``spawn`` can pickle it)."""
    wseed = derive_seed(base_seed, "dataloader_worker", worker_id)
    random.seed(wseed)
    np.random.seed(wseed % (2**32))                         # NumPy legacy RNG takes a 32-bit unsigned seed
    torch.manual_seed(wseed)


def _make_worker_init_fn(base_seed: int):
    """Picklable deterministic worker seeder for multi-process DataLoaders (safe under ``spawn``)."""
    return partial(_init_dataloader_worker, base_seed)


class _EpochShuffleSampler(Sampler[int]):
    """Deterministic per-epoch shuffle that can skip straight to a mid-epoch batch on resume.

    Keying each epoch's permutation on ``(base_seed, "train_loader", epoch)``
    guarantees that resuming into epoch 2 does not replay epoch 1's order, and
    setting ``start_batch > 0`` skips already-completed batches without reading
    their videos from disk. Works cleanly with ``persistent_workers=True``.
    """

    def __init__(self, n: int, base_seed: int, batch_size: int) -> None:
        """Store dataset size, base seed and batch size; call ``set_epoch`` before each epoch."""
        self.n = n
        self.base_seed = base_seed
        self.batch_size = batch_size
        self.epoch = 1
        self.start_batch = 0

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        """Configure the epoch number and how many leading full batches to skip."""
        self.epoch = epoch
        self.start_batch = start_batch

    def __iter__(self):
        """Yield the epoch's shuffled indices starting from ``start_batch * batch_size``."""
        gen = torch.Generator().manual_seed(derive_seed(self.base_seed, "train_loader", self.epoch))
        perm = torch.randperm(self.n, generator=gen)
        offset = self.start_batch * self.batch_size
        return iter(perm[offset:].tolist())

    def __len__(self) -> int:
        """Remaining samples in the current epoch from ``start_batch`` onward."""
        return max(self.n - self.start_batch * self.batch_size, 0)


def fixed_val_subset(dataset: Dataset, seed: int, n_batches: int | None, batch_size: int) -> Subset:
    """A seeded random subset of validation windows, the same on every call with the same arguments.

    ``PushTWindows`` lists windows episode by episode, one env step apart, so
    reading the val split in order makes each batch ``batch_size`` almost
    identical windows of one episode, and ``train.val_batches`` would only
    ever see the first few episodes. Shuffling once with a generator seeded
    from ``seed`` spreads every batch across episodes, and keeping the same
    permutation means every epoch (and a resumed run) scores the same windows
    in the same order, so val curves are comparable. A different ``seed``
    draws a different subset.

    Args:
        dataset: the val windows.
        seed: the run's top-level ``cfg.seed``.
        n_batches: ``train.val_batches``; keeps the first ``n_batches * batch_size``
            shuffled windows, or all of them when None.
        batch_size: ``train.batch_size``.
    """
    if n_batches is not None and n_batches < 0:                            # a negative slice would drop windows from the end
        raise ValueError(f"train.val_batches must be >= 0 or null; got {n_batches}")
    gen = torch.Generator().manual_seed(derive_seed(seed, "val_subset"))  # own stream: leaves every other RNG alone
    order = torch.randperm(len(dataset), generator=gen)                    # (n_windows,) a fixed shuffle
    if n_batches is not None:                                              # train.val_batches caps validation time
        order = order[: n_batches * batch_size]                            # e.g. 50 * 32 = 1600 windows
    return Subset(dataset, order.tolist())


def pick_device(name: str) -> torch.device:
    """"auto" -> cuda if a GPU is visible, else cpu; anything else is passed to torch.device."""
    if name == "auto":  # the default in the schema
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_device(x: Any, device: torch.device) -> Any:
    """Move a tensor, or every tensor in a (nested) dict, to ``device``. Anything else is returned as is."""
    if torch.is_tensor(x):   # a leaf: move it
        # non_blocking lets the copy overlap with compute when the batch is in pinned memory.
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):  # batches are nested dicts: {"obs": {"visual", "proprio"}, "action", "state"}
        return {k: to_device(v, device) for k, v in x.items()}
    return x


class _MetricWindow:
    """Accumulate scalar tensors across a ``log_every`` window without intermediate GPU syncs.

    Each step appends a detached float32 0-d tensor per key (a few bytes on
    device). ``flush()`` stacks all keys into one ``(n_keys, n_steps)`` tensor,
    computes exact window mean and population std on device, and copies every
    number to CPU in a single ``.tolist()`` transfer.
    """

    def __init__(self) -> None:
        """Start an empty window."""
        self._buf: dict[str, list[torch.Tensor]] = {}          # key -> list of 0-d float32 tensors

    def __bool__(self) -> bool:
        """True when at least one step is waiting to be flushed."""
        return bool(self._buf)

    def update(self, values: dict[str, torch.Tensor]) -> None:
        """Append one step's detached scalar tensors."""
        for k, v in values.items():
            self._buf.setdefault(k, []).append(v.detach().float())

    def flush(self) -> tuple[dict[str, float], dict[str, float]]:
        """Return ``(means, stds)`` as Python floats and clear the window."""
        if not self._buf:
            return {}, {}
        keys = list(self._buf)
        # (n_keys, n_steps): stack every key's history together so one .tolist() syncs the whole window.
        mat = torch.stack([torch.stack(self._buf[k]) for k in keys], dim=0)
        means = mat.mean(dim=1)                                 # (n_keys,)
        stds = mat.std(dim=1, unbiased=False) if mat.shape[1] > 1 else torch.zeros_like(means)
        mean_vals, std_vals = torch.stack([means, stds], dim=0).tolist()
        self._buf.clear()
        return dict(zip(keys, mean_vals, strict=True)), dict(zip(keys, std_vals, strict=True))


def _total_grad_norm(params: list[torch.nn.Parameter], device: torch.device) -> torch.Tensor:
    """Read-only global L2 norm of every non-None gradient in ``params`` (used when ``grad_clip`` is None)."""
    norms = [p.grad.detach().float().norm(2) for p in params if p.grad is not None]
    if not norms:
        return torch.zeros((), device=device)
    return torch.linalg.vector_norm(torch.stack(norms), ord=2)


def _format_metric_lines(metrics: dict[str, float], *, strip_prefix: str = "",
                         exclude: tuple[str, ...] = ("total_loss", "grad_norm"),
                         max_per_line: int = 5, label_width: int = 8) -> list[str]:
    """Group scalar metrics into short, scannable console lines (model-agnostic).

    Separates keys into closed-loop losses (``L_*`` or ``*_loss`` without
    ``roll``), open-loop rollout terms (containing ``roll``), and diagnostics
    (everything else). Models with a single group get one ``losses:`` (or
    ``metrics:``) block; multi-group models get one aligned line per category,
    wrapping at ``max_per_line`` items so lines stay readable in a terminal.
    """
    items = [
        (k.removeprefix(strip_prefix), v)
        for k, v in metrics.items()
        if k.removeprefix(strip_prefix) not in exclude
    ]
    if not items:
        return []
    closed, rollout, diag = [], [], []
    for k, v in items:
        if "roll" in k:                                         # open-loop rollout terms (e.g. L_roll_match, L_roll_rec_viz)
            rollout.append((k, v))
        elif k.startswith("L_") or k.endswith("_loss"):         # closed-loop / primary loss components
            closed.append((k, v))
        else:                                                   # logged-only diagnostics (e.g. d_dyn, d_rep, delta_K_norm)
            diag.append((k, v))
    groups = [(label, grp) for label, grp in (("closed", closed), ("rollout", rollout), ("diag", diag)) if grp]
    # Single-group models (e.g. DINO-WM's z_* losses) use one generic label instead of "closed".
    if len(groups) == 1:
        only_label, only_grp = groups[0]
        groups = [("losses" if only_label == "closed" else "metrics", only_grp)]
    width = max(label_width, max(len(label) for label, _ in groups) + 1)  # room for "<label>:" aligned across blocks
    lines: list[str] = []
    for label, grp in groups:
        prefix = f"  {label + ':':<{width}} "
        cont = " " * len(prefix)                                # align wrapped continuation rows under the first metric
        for i in range(0, len(grp), max_per_line):
            chunk = " | ".join(f"{k} {v:.4f}" for k, v in grp[i : i + max_per_line])
            lines.append((prefix if i == 0 else cont) + chunk)
    return lines


@torch.inference_mode()
def evaluate(model, loader, device: torch.device, amp: dict[str, Any], max_batches: int | None,
             seed: int | None = None) -> dict[str, float]:
    """Average ``total_loss`` and each loss part over (up to ``max_batches``) validation batches. Keys get a ``val_`` prefix.

    When ``seed`` is given, runs inside ``torch.random.fork_rng`` seeded with
    ``seed`` so stochastic loss steps (K_0 initialization, random patch
    subsampling) are identical across epochs and never mutate the training RNG.
    """
    model.eval()                                            # dropout off
    totals: dict[str, float] = {}                           # running sum of total_loss and each loss part
    n = 0                                                   # batches seen
    # torch.manual_seed reseeds every visible CUDA device, so fork all of them to prevent RNG leaks.
    fork_devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices, enabled=seed is not None):
        if seed is not None:
            torch.manual_seed(seed)                         # repeatable K_0 and patch subsets every epoch
        for i, batch in enumerate(loader):                  # i counts batches from 0
            if max_batches is not None and i >= max_batches:  # train.val_batches caps validation time
                break                                       # enough batches
            with torch.autocast(**amp):                     # bf16 on CUDA when enabled, no-op otherwise
                loss, parts = model.loss(to_device(batch, device))  # the same loss as training, without backward
            totals["total_loss"] = totals.get("total_loss", 0.0) + loss.item()
            for k, v in parts.items():                      # e.g. z_loss, z_visual_loss, z_proprio_loss
                totals[k] = totals.get(k, 0.0) + v.item()   # .item(): 0-dim tensor -> Python float
            n += 1                                          # one more batch
    return {f"val_{k}": v / max(n, 1) for k, v in totals.items()}


def train(cfg: DictConfig) -> dict[str, float]:
    """Train the model named in ``cfg.model`` and return the last logged metrics (train and val).

    ``cfg`` is the composed train config (configs/train.yaml); tests call
    this directly with a config from ``hydra.compose``.
    """
    # Validate every train.* setting against TrainSettings.__post_init__ before writing any files.
    t: TrainSettings = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(TrainSettings), OmegaConf.to_container(cfg.train, resolve=True))
    )
    seed_everything(cfg.seed)                                   # same seed, same run (up to GPU nondeterminism)
    run_dir = output_dir()                                      # runs/<name>/<time>/, made by Hydra
    save_config(run_dir, cfg)                                   # first, so even a crashed run records what it was
    device = pick_device(t.device)                              # cuda or cpu
    perf = resolve_perf(cfg.perf, device)                       # TF32/bf16 flags, attention, compile, fused AdamW
    amp = perf.amp                                              # kwargs for torch.autocast(**amp)

    # to_container(resolve=True) turns the OmegaConf node into a plain dict and
    # fills in ${...} interpolations such as action_dim: ${data.action_dim}.
    model = build_model(OmegaConf.to_container(cfg.model, resolve=True)).to(device)
    apply_perf(model, perf)                                     # attention backend, fused optimizer flag, torch.compile
    optimizers = model.configure_optimizers()                   # the model decides its optimizers and learning rates
    # Record each param group's peak LR before resume loads mid-schedule optimizer state.
    base_lrs = [[g["lr"] for g in o.param_groups] for o in optimizers]
    # Optional duck-typed optimization settings (e.g. KWMBase): DINO-WM omits this hook to keep exact parity.
    opt_hook = getattr(model, "optimization_settings", None)
    opt_cfg = opt_hook() if opt_hook is not None else {}
    grad_clip = opt_cfg.get("grad_clip")                        # None disables clipping (DINO-WM)
    warmup_steps = int(opt_cfg.get("warmup_steps", 0))          # 0 disables warmup (DINO-WM)
    lr_schedule = str(opt_cfg.get("lr_schedule", "constant"))   # "constant" | "cosine"
    if grad_clip is not None and grad_clip <= 0:
        raise ValueError(f"grad_clip must be > 0 or None; got {grad_clip}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0; got {warmup_steps}")
    if lr_schedule not in LR_SCHEDULES:
        raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}; got {lr_schedule!r}")
    use_schedule = warmup_steps > 0 or lr_schedule != "constant"
    clip_params = [p for o in optimizers for g in o.param_groups for p in g["params"]]  # deduplicated by configure_optimizers
    ckpt = CheckpointState(epoch=0, step=0)                     # counted from 1 inside the loop
    if t.resume is not None:                                    # continue from an earlier run's last.pt
        ckpt = load_checkpoint(t.resume, model, optimizers, map_location=device)
    epoch, step = ckpt.epoch, ckpt.step
    resume_mid_epoch = not ckpt.epoch_done                      # True when resuming a mid-epoch or train.steps checkpoint
    resume_batch = ckpt.step_in_epoch if resume_mid_epoch else 0
    frames, frameskip = model.train_window()                    # (4, 5) for DINO-WM, (11, 5) for K-WM-Patch
    # {"train": ..., "val": ...}
    data = build_datasets(OmegaConf.to_container(cfg.data, resolve=True), frames, frameskip)
    steps_per_epoch = len(data["train"]) // t.batch_size        # drop_last=True: full training batches per epoch
    if steps_per_epoch == 0:                                    # drop_last=True yields nothing -> would loop forever with train.steps
        raise ValueError(f"train split has {len(data['train'])} windows, fewer than train.batch_size={t.batch_size}")
    # Validation reads a fixed, seeded shuffle of the val windows (see fixed_val_subset), so its loader
    # itself never shuffles: every check scores the same windows, mixed across episodes.
    val_windows = fixed_val_subset(data["val"], cfg.seed, t.val_batches, t.batch_size)
    train_sampler = _EpochShuffleSampler(len(data["train"]), cfg.seed, t.batch_size)
    worker_init = _make_worker_init_fn(cfg.seed) if t.num_workers > 0 else None
    # Spawn avoids Linux fork()-after-threads deadlocks when workers start after CUDA or
    # TensorBoard SummaryWriter threads are active; prefetch_factor=1 halves queued raw-video
    # batches in host/pinned RAM. Validation runs in the main process (num_workers=0) so periodic
    # checks never spawn extra PyTorch processes or create host-RAM humps mid-run.
    mp_ctx = mp.get_context("spawn") if t.num_workers > 0 else None
    loaders = {
        "train": DataLoader(data["train"], batch_size=t.batch_size, sampler=train_sampler,
                            num_workers=t.num_workers, drop_last=True, pin_memory=device.type == "cuda",
                            persistent_workers=(t.num_workers > 0), worker_init_fn=worker_init,
                            multiprocessing_context=mp_ctx, prefetch_factor=(1 if t.num_workers > 0 else None)),
        "val": DataLoader(val_windows, batch_size=t.batch_size, shuffle=False,
                          num_workers=0, drop_last=False, pin_memory=False),
    }
    total_steps = t.steps if t.steps is not None else max(t.epochs * steps_per_epoch, 1)
    writer = None
    if t.tensorboard:                                           # imported lazily so import kwm.train stays fast
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(run_dir / "tb"))     # live curves: `uv run tensorboard --logdir runs/`
    val_plan = f"{t.val_every_steps:,}" if t.val_every_steps > 0 else "epoch"
    save_plan = f"{t.save_every_steps:,}" if t.save_every_steps > 0 else "epoch"
    keep_plan = f", keep_every={t.keep_every_steps:,}" if t.keep_every_steps > 0 else ""
    budget = f"{total_steps:,} steps" if t.steps is not None else f"{t.epochs:,} epochs ({total_steps:,} steps)"
    log(f"[train] run:     {run_dir}")
    if t.resume is not None:                                    # show the exact checkpoint and step being resumed
        log(f"[train] resume:  {t.resume} (epoch {epoch}, step {step:,})")
    log(f"[train] data:    {len(data['train']):,} train windows ({steps_per_epoch:,} steps/epoch) | "
        f"{len(data['val']):,} val windows ({len(val_windows):,} scored/check)")
    log(f"[train] plan:    {budget} (batch_size={t.batch_size}, log_every={t.log_every:,}, "
        f"val_every={val_plan}, save_every={save_plan}{keep_plan})")
    log(f"[train] device:  {device} | {format_perf(perf, include_train=True)}")

    last: dict[str, float] = {}                                 # latest logged metrics
    window = _MetricWindow()                                    # accumulates per-step scalars between log_every flushes
    val_seed = derive_seed(cfg.seed, "val")                     # fixed across checks so val curves have no RNG jitter
    # train.steps (or a step-budgeted run) overrides the epoch count: run until that many steps.
    epochs = t.epochs if t.steps is None else math.inf
    start_step = step                                           # used to skip the first post-startup compile step in ETA
    best_val_loss: float | None = ckpt.best_val_loss            # preserved across resume so best.pt is never clobbered by worse val
    run_t0 = time.monotonic()                                   # wall-clock start of the training loop
    rate_t0: float | None = None                                # start of the current post-warmup rate window
    rate_step = start_step                                      # step count at rate_t0
    ema_sec_per_step: float | None = None                       # smoothed seconds per step (excluding compile/val/ckpt)
    n_val_batches = min(len(loaders["val"]), t.val_batches) if t.val_batches is not None else len(loaders["val"])

    def _flush_train_window() -> None:
        """Flush buffered training scalars to metrics.jsonl, TensorBoard, and readable console lines."""
        nonlocal last, rate_t0, rate_step, ema_sec_per_step
        if not window:
            return
        means, stds = window.flush()                            # single GPU->CPU transfer for the whole window
        lr = float(optimizers[0].param_groups[0]["lr"])
        last = {**means, **{f"{k}_std": v for k, v in stds.items()}, "lr": lr}
        log_metrics(run_dir, {"epoch": epoch, "step": step, **last})  # append a line to metrics.jsonl
        if writer is not None:
            for k, v in means.items():
                writer.add_scalar(f"train/{k}", v, step)
            for k, v in stds.items():
                writer.add_scalar(f"train_std/{k}", v, step)
            writer.add_scalar("train/lr", lr, step)

        now = time.monotonic()
        if rate_t0 is not None and step > rate_step:            # update EMA step rate from post-warmup training steps
            dt = now - rate_t0
            if dt > 0:
                inst = dt / (step - rate_step)
                ema_sec_per_step = inst if ema_sec_per_step is None else 0.3 * inst + 0.7 * ema_sec_per_step
            rate_t0, rate_step = now, step

        pct = 100.0 * step / max(total_steps, 1)
        header = [f"[train] epoch {epoch}", f"step {step:,}/{total_steps:,} ({pct:.1f}%)"]
        if ema_sec_per_step is not None:
            header.append(fmt_rate(ema_sec_per_step, unit="step"))
        header.append(f"elapsed {fmt_time(now - run_t0)}")
        if ema_sec_per_step is not None and step < total_steps:
            header.append(f"eta {fmt_time(ema_sec_per_step * (total_steps - step))}")
        log(" | ".join(header))

        summary = []
        if "total_loss" in means:
            summary.append(f"loss {means['total_loss']:.4f}")
        summary.append(f"lr {lr:.2e}")
        if "grad_norm" in means:
            summary.append(f"grad_norm {means['grad_norm']:.4f}")
        log(f"  {'total:':<8} " + " | ".join(summary))
        for line in _format_metric_lines(means):
            log(line)

    def _run_validation() -> dict[str, float]:
        """Score validation windows, log val_* scalars, save best.pt on improvement, and print a validation block."""
        nonlocal rate_t0, best_val_loss
        val_t0 = time.monotonic()
        val = evaluate(model, loaders["val"], device, amp, t.val_batches, seed=val_seed)
        val_dt = time.monotonic() - val_t0
        log_metrics(run_dir, {"epoch": epoch, "step": step, **val})
        if writer is not None:
            for k, v in val.items():
                writer.add_scalar(f"val/{k.removeprefix('val_')}", v, step)

        pct = 100.0 * step / max(total_steps, 1)
        header = [f"[val]   epoch {epoch}", f"step {step:,}/{total_steps:,} ({pct:.1f}%)"]
        if "val_total_loss" in val:
            header.append(f"loss {val['val_total_loss']:.4f}")
        unit = "batch" if n_val_batches == 1 else "batches"
        header.append(f"{n_val_batches} {unit} in {fmt_time(val_dt)}")
        log(" | ".join(header))
        for line in _format_metric_lines(val, strip_prefix="val_"):
            log(line)

        val_loss = val.get("val_total_loss")
        if val_loss is not None and math.isfinite(val_loss) and (best_val_loss is None or val_loss < best_val_loss):
            best_val_loss = float(val_loss)
            save_best_checkpoint(run_dir, model, epoch, step, best_val_loss)
            log(f"[ckpt]  saved checkpoints/best.pt (epoch {epoch}, step {step:,}, val_loss {best_val_loss:.4f})")

        if rate_t0 is not None:                                 # keep validation + best.pt I/O out of the training step rate
            rate_t0 += time.monotonic() - val_t0
        last.update(val)
        return val

    def _save_ckpt(*, keep_epoch: bool, keep_step: bool, step_in_epoch: int, epoch_done: bool) -> None:
        """Write last.pt (and optional epoch_N.pt / step_N.pt) and print a one-line confirmation."""
        nonlocal rate_t0
        save_t0 = time.monotonic()
        save_checkpoint(run_dir, model, optimizers, epoch, step, keep_epoch=keep_epoch,
                        step_in_epoch=step_in_epoch, epoch_done=epoch_done, keep_step=keep_step,
                        best_val_loss=best_val_loss)
        if rate_t0 is not None:                                 # keep disk I/O out of the training step rate
            rate_t0 += time.monotonic() - save_t0
        saved = ["checkpoints/last.pt"]
        if keep_epoch:
            saved.append(f"epoch_{epoch}.pt")
        if keep_step:
            saved.append(f"step_{step}.pt")
        log(f"[ckpt]  saved {' + '.join(saved)} (epoch {epoch}, step {step:,})")

    try:
        # One pass (or resumed remainder) over the training windows per iteration.
        while (resume_mid_epoch or epoch < epochs) and (t.steps is None or step < t.steps):
            if resume_mid_epoch and resume_batch < steps_per_epoch:
                start_batch = resume_batch                      # continue the interrupted epoch right where last.pt stopped
                resume_mid_epoch = False
                resume_batch = 0
            else:
                resume_mid_epoch = False
                resume_batch = 0
                if epoch >= epochs:                             # batch-size change left resume_batch past epoch end
                    break
                epoch += 1                                      # this epoch's number
                start_batch = 0
            train_sampler.set_epoch(epoch, start_batch=start_batch)
            batch_in_epoch = start_batch
            model.train()                                       # dropout on (the frozen encoder ignores this, see encoder.py)
            for batch in loaders["train"]:                      # batch: the dict layout of PushTWindows with a leading batch axis
                with torch.autocast(**amp):                     # bf16 on CUDA when enabled, no-op otherwise
                    loss, parts = model.loss(to_device(batch, device))  # forward pass: scalar loss plus named parts
                # The usual three steps, for every optimizer the model asked for:
                # clear old gradients, backpropagate, optionally clip/schedule, update the parameters.
                for o in optimizers:
                    o.zero_grad(set_to_none=True)               # None instead of zeros: a little faster
                loss.backward()                                 # gradients for every parameter that requires them
                if grad_clip is not None:                       # bound global L2 grad norm (returns pre-clip norm)
                    grad_norm = torch.nn.utils.clip_grad_norm_(clip_params, grad_clip)
                else:                                           # read-only norm so DINO-WM gradients stay untouched
                    grad_norm = _total_grad_norm(clip_params, device)
                if use_schedule:                                # stateless warmup/cosine LR from 1-indexed next step
                    mult = lr_multiplier(step + 1, total_steps, warmup_steps, lr_schedule)
                    for o, group_lrs in zip(optimizers, base_lrs, strict=True):
                        for g, base_lr in zip(o.param_groups, group_lrs, strict=True):
                            g["lr"] = base_lr * mult
                for o in optimizers:                            # then update
                    o.step()                                    # AdamW update of its parameter group
                step += 1                                       # one more optimizer step
                batch_in_epoch += 1                             # batches completed in this epoch
                if rate_t0 is None and step == start_step + 1:  # start timing after step 1 (skips torch.compile warmup)
                    rate_t0, rate_step = time.monotonic(), step
                window.update({"total_loss": loss, **parts, "grad_norm": grad_norm})  # on-device, no GPU sync
                if step % t.log_every == 0 or step == 1:        # flush window mean and std on step 1 and every log_every-th
                    _flush_train_window()
                hit_step_limit = t.steps is not None and step >= t.steps
                at_epoch_end = batch_in_epoch >= steps_per_epoch
                if not hit_step_limit and not at_epoch_end:     # mid-epoch hooks (end-of-loop handles the boundary step)
                    if t.val_every_steps > 0 and step % t.val_every_steps == 0:
                        _run_validation()
                        model.train()                           # restore train mode after evaluate()
                    save_last = t.save_every_steps > 0 and step % t.save_every_steps == 0
                    keep_step = t.keep_every_steps > 0 and step % t.keep_every_steps == 0
                    if save_last or keep_step:
                        _save_ckpt(keep_epoch=False, keep_step=keep_step, step_in_epoch=batch_in_epoch, epoch_done=False)
                if hit_step_limit:                              # step budget reached mid-epoch
                    break                                       # leave the epoch early; flush, val and checkpoint run below
            _flush_train_window()                               # flush any tail steps so metrics never drop or cross epochs
            _run_validation()                                   # average validation loss parts
            epoch_done = batch_in_epoch >= steps_per_epoch      # False when train.steps stopped mid-epoch
            keep_epoch = epoch_done and t.save_every > 0 and (epoch % t.save_every == 0 or epoch == epochs)
            keep_step = t.keep_every_steps > 0 and step % t.keep_every_steps == 0
            _save_ckpt(keep_epoch=keep_epoch, keep_step=keep_step,
                       step_in_epoch=(0 if epoch_done else batch_in_epoch), epoch_done=epoch_done)
    finally:
        if writer is not None:
            writer.close()                                      # flush pending TensorBoard events even on early exit
    return last


# Hydra parses the command line (experiment=..., key=value overrides),
# composes configs/train.yaml with them, creates the run folder and calls main.
@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """``python -m kwm.train``: Hydra builds ``cfg`` from configs/ and the command line."""
    train(cfg)  # everything happens in train(), which tests call directly


if __name__ == "__main__":  # run as `python -m kwm.train`
    main()
