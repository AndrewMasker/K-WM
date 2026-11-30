# Performance Guide

This guide explains every runtime speedup in the repository, how the `perf:` config abstraction works, and the trade-offs of each setting.

Every setting, its type, and its default value are defined once in [`kwm/config/schema.py`](../kwm/config/schema.py) (`PerfSettings`, `TrainPerfSettings`, `EvalPerfSettings`). Runtime validation, device detection, and model wiring live in [`kwm/perf.py`](../kwm/perf.py).

---

## 1. Design: One Dedicated `perf:` Surface

Runtime performance controls are kept in a dedicated `perf:` block on both `TrainSchema` and `EvalSchema` rather than scattered across `train:`, `model:`, and `planner:`:

- **`cfg.model`** holds **architecture** settings (depth, heads, widths) that define the weights and travel with a saved run's `config.yaml`.
- **`cfg.planner`** holds **algorithmic** search settings (horizon, samples, elites, iterations).
- **`cfg.perf`** holds **hardware and execution** settings that trade only speed, memory, or float rounding—never checkpoint layout or planning semantics.

Because `perf:` is separate from `cfg.model`, you can train a model on one GPU with full speedups and later evaluate that saved run (`python -m kwm.eval run=runs/...`) with different `perf.*` flags on another GPU or CPU without touching the saved model config.

### How `perf:` wires into models

1. `kwm/train.py` and `kwm/eval.py` call `resolve_perf(cfg.perf, device)` ([`kwm/perf.py`](../kwm/perf.py)), which validates every key, sets global PyTorch precision flags, and resolves every `"auto"` choice into a concrete `ResolvedPerf` object for the active device.
2. Both entry points log the resolved settings at startup (and `kwm/eval.py` writes them under `"perf"` in the results JSON) so there is never ambiguity about what `"auto"` picked.
3. `apply_perf(model, perf)` invokes the model's optional duck-typed `model.configure_perf(perf)` hook (implemented by `DinoWM` in [`kwm/models/dino_wm/model.py`](../kwm/models/dino_wm/model.py); future K-WM models plug into the same hook).

### All `perf.*` settings

See [`kwm/config/schema.py`](../kwm/config/schema.py) for the exact defaults (defaults pick the fastest option supported by the active device).

| Key | Where | Valid values | What it controls |
| --- | --- | --- | --- |
| `perf.precision` | train & eval | `auto \| bf16 \| tf32 \| fp32` | Matmul/conv precision and CUDA `bfloat16` autocast |
| `perf.attention` | train & eval | `auto \| flex \| sdpa \| explicit` | Attention kernel inside the predictor |
| `perf.compile` | train & eval | `auto \| on \| off` | Whether to compile the hot dynamics module with `torch.compile` |
| `perf.compile_mode` | train & eval | `default \| reduce-overhead \| max-autotune \| max-autotune-no-cudagraphs` | TorchInductor optimization level |
| `perf.fused_optimizer` | train only | `auto \| on \| off` | Single-kernel fused `AdamW` on CUDA |
| `perf.rollout_batch_size` | eval only | `int >= 1 \| null` | Max candidate rollouts per forward pass (`null` = all at once) |
| `perf.batch_goals` | eval only | `bool` | Pack candidates across multiple goals into shared rollout batches |
| `perf.kv_cache` | eval only | `bool` | Reuse prefix K/V on rollout steps 1..`history` and trim the final layer to the last frame |

Passing a train-only key (`perf.fused_optimizer`) to `kwm.eval` or an eval-only key (`perf.rollout_batch_size`, `perf.batch_goals`, `perf.kv_cache`) to `kwm.train` fails loudly at startup via Hydra's typed schemas.

---

## 2. Numerical Precision (`perf.precision`)

Handled by `configure_precision()` in [`kwm/perf.py`](../kwm/perf.py).

| Mode | Bit layout (sign / exp / mantissa) | What runs on CUDA | Speed & VRAM | Trade-offs |
| --- | --- | --- | --- | --- |
| **`fp32`** | 1 / 8 / 23 (32-bit) | Full single precision everywhere; TF32 explicitly disabled (`highest`). | Slowest; highest activation VRAM. | Exact reference parity with upstream DINO-WM; works identically on all hardware. |
| **`tf32`** | 1 / 8 / 10 inside matmul/conv (stored as 32-bit) | Tensors stay `fp32` in memory, but Ampere+ Tensor Cores round matmul/conv inputs to 10 mantissa bits and accumulate in `fp32`. | ~2–3× faster matmuls; same VRAM as `fp32`. | Negligible numeric difference from `fp32`; does not shrink memory bandwidth or unlock 16-bit attention kernels. |
| **`bf16`** | 1 / 8 / 7 (16-bit) via `torch.autocast` | `Linear`, `Conv1d`, matmuls, and attention run in `bfloat16`; weights (master copies), `LayerNorm`, `softmax`, losses, and CEM `mu`/`sigma`/costs stay `fp32`. TF32 is also enabled for remaining `fp32` matmuls. | **Fastest** (~4–8× over `fp32`), ~½ activation VRAM, unlocks 16-bit FlashAttention/FlexAttention. | Coarser rounding (~0.4–0.8% per op), which can break occasional ties differently in CEM (±1 goal out of 50). Requires Ampere (`sm_80`) or newer CUDA GPUs. |
| **`auto`** | Device-dependent | Picks `bf16` when `device.type == "cuda"` and `torch.cuda.is_bf16_supported()`, otherwise `fp32`. | Fastest safe mode on any machine. | Safe on CPU and pre-Ampere GPUs (T4, V100, RTX 20xx) with no manual flag changes. |

### Why `bf16` instead of `fp16`

`bfloat16` keeps the exact same 8-bit exponent range as `fp32` (`~1e-38` to `~3e38`), so gradients and squared MSE costs do not overflow or underflow—meaning no `GradScaler` is needed and training stability matches `fp32`.

### Global state hygiene

`configure_precision()` explicitly resets `torch.set_float32_matmul_precision` and `torch.backends.cudnn.allow_tf32` on every call (including `"fp32"`), so running a `tf32`/`bf16` job and an `fp32` job in the same process never leaks global CUDA state.

---

## 3. Attention Backends (`perf.attention`)

Implemented in [`kwm/models/dino_wm/predictor.py`](../kwm/models/dino_wm/predictor.py) (`Attention`, `Transformer`, `ViTPredictor`). All three backends share identical parameters and buffers (`mask` and `mask_bool` are registered with `persistent=False`), so the released checkpoint loads with `strict=True` under every backend and outputs match to float rounding (`atol=1e-5` in `fp32`).

### Why DINO-WM's mask is special

DINO-WM's predictor uses a **frame-causal** (block lower-triangular) mask over `t * n_patches` tokens: tokens within the same frame attend bidirectionally, and attend to all tokens of earlier frames, but never to future frames. Standard FlashAttention-2 only supports unmasked (`attn_mask=None`) or token-causal (`is_causal=True`) attention—it cannot natively accept an arbitrary 2D boolean mask.

### The three backends

1. **`explicit` (reference path)**
   - Exact line-by-line port of DINO-WM's `models/vit.py`: `matmul(q, k.T) * scale -> masked_fill(-inf) -> softmax -> dropout -> matmul(attn, v)`.
   - Materializes the full `(B, heads, N, N)` attention score matrix in GPU memory (~22 MB per candidate per layer at 3 frames = 588 tokens in `fp32`).
   - Best used only for exact numerical debugging or reproducing upstream DINO-WM step for step.

2. **`sdpa` (`F.scaled_dot_product_attention`)**
   - Uses PyTorch's fused SDPA dispatcher with two optimizations over a naive call:
     - **Cached boolean mask buffer:** `mask_bool` is computed once at init (`persistent=False`), avoiding a fresh `mask != 0` allocation on every layer of every forward pass.
     - **1-frame FlashAttention-2 fast path:** When `n <= num_patches` (step 1 of every planning rollout), there are no future frames to mask out—every token sees every token—so `Attention.forward` passes `attn_mask=None`, allowing PyTorch to dispatch directly to **FlashAttention-2** on CUDA.
   - For 2+ frames, passes `mask_bool[:n, :n]` to SDPA's memory-efficient attention kernel, avoiding materializing the `(B, heads, N, N)` matrix.

3. **`flex` (`torch.nn.attention.flex_attention`)**
   - Uses PyTorch's `create_block_mask` with the frame-causal rule `(q_idx // P) >= (kv_idx // P)` to build a sparse `BlockMask`.
   - When compiled with `torch.compile`, TorchInductor lowers `flex_attention` into a **block-sparse Triton FlashAttention kernel** that completely skips the masked-out upper-triangle blocks (cutting ~33% of attention FLOPs at 3 frames compared to dense masking).
   - `ViTPredictor._get_block_mask()` caches one `BlockMask` per `(device, n)` outside the compiled graph—for Push-T that is just **2 masks total** (2 frames and 3 frames), shared across all 6 layers. Single-frame inputs still take the unmasked FlashAttention-2 fast path.
   - **Automatic fallbacks & caveats:**
     - **Needs `torch.compile` on CUDA:** Uncompiled `flex_attention` runs an unfused fallback that materializes scores and emits a warning. That is why `perf.attention=auto` selects `flex` only when CUDA + `compile` + PyTorch `flex_attention` are all active, and selects `sdpa` otherwise.
     - **No attention dropout:** `flex_attention` does not accept `dropout_p`. During training when `dropout > 0`, `Attention.forward` automatically falls back to `sdpa` (which supports dropout natively), while eval/planning (`dropout=0`) and zero-dropout training use `flex`.
     - **CPU backward:** PyTorch's `flex_attention` supports backward only on CUDA; if gradients are enabled on CPU, `Attention.forward` automatically falls back to `sdpa`.
     - **Minimum head width:** Compiled `flex_attention` requires `dim_head >= 16`. Push-T uses `dim_head = 64`; tiny unit-test models (`dim_head < 16`) automatically fall back to `sdpa`.

---

## 4. Model Compilation (`perf.compile` and `perf.compile_mode`)

`torch.compile` captures PyTorch ops with TorchDynamo and generates fused Triton (GPU) or C++ (CPU) kernels via TorchInductor.

### Why it matters here

- **Kernel fusion:** Merges LayerNorm, GELU, dropout, residual adds, and QKV reshapes into fewer GPU kernels, reducing HBM round-trips.
- **FlexAttention lowering:** Required for `perf.attention=flex` to compile into a fused block-sparse Triton kernel.
- **Static sequence shapes:** DINO-WM's predictor only ever sees `1`, `2`, or `3` frames (`196`, `392`, or `588` tokens). After the first warmup rollout compiles those 3 static shapes, all remaining tens of thousands of CEM predictor calls hit cached kernels with zero recompilation.

### What gets compiled (and why checkpoints stay portable)

In [`kwm/models/dino_wm/model.py`](../kwm/models/dino_wm/model.py), `DinoWM.configure_perf()` compiles **`self.predictor.transformer`** in-place via `self.transformer.compile(mode=...)`:

- **Only the hot transformer stack is compiled:** Over 99% of training and planning time is inside those 6 layers. Keeping `ViTPredictor._get_block_mask()`, `DinoWM.rollout()`'s Python loop, and frozen `DinoV2Encoder` outside the compiled region avoids graph breaks and unnecessary compile time.
- **No `_orig_mod.` prefix in checkpoints:** Wrapping a submodule with `self.transformer = torch.compile(self.transformer)` inserts an `OptimizedModule` wrapper that renames every state-dict key to `predictor.transformer._orig_mod.*`, breaking checkpoint loading into uncompiled models. Using in-place `nn.Module.compile()` compiles `forward` without changing module structure, so `state_dict()` and `trainable_state_dict()` keys stay identical.
- **CUDA Graphs safety:** `ViTPredictor.forward()` calls `torch.compiler.cudagraph_mark_step_begin()` before entering the compiled transformer so `compile_mode="reduce-overhead"` works safely across `rollout()`'s multi-step loop.

### Compile modes & trade-offs

| `perf.compile_mode` | Compile time | Steady-state speed | Notes |
| --- | --- | --- | --- |
| **`default`** | Fast (~10–20 s once) | Fast | Good balance of Triton fusion, FlexAttention lowering, and quick startup. |
| **`reduce-overhead`** | Moderate | Faster for small batches | Wraps compiled graphs in CUDA Graphs to cut CPU launch overhead; uses extra GPU memory for static graph buffers. |
| **`max-autotune`** | Slow (1–3 min once) | Fastest | Benchmarks multiple Triton matmul/attention tile configs plus CUDA Graphs. Worth it for long 50-goal evals or full 100-epoch training runs. |
| **`max-autotune-no-cudagraphs`** | Slow | Very fast | Autotuned Triton kernels without CUDA Graph memory overhead. |

`perf.compile=auto` enables compilation on CUDA and disables it on CPU (where Inductor C++ compilation adds heavy startup latency for minimal gain). When compilation is enabled, [`kwm/perf.py`](../kwm/perf.py) also sets `TRITON_DEFAULT_FP_FUSION=1` via `os.environ.setdefault` so Triton 3.9 keeps FMA fusion enabled without emitting a deprecation warning (an explicit `TRITON_DEFAULT_FP_FUSION=0` in your shell still wins).

---

## 5. Fused Optimizer (`perf.fused_optimizer`, training only)

Standard PyTorch `AdamW` loops over every parameter tensor and launches separate CUDA kernels for each weight and bias. Passing `fused=True` ([`DinoWM.configure_optimizers`](../kwm/models/dino_wm/model.py)) executes the entire optimizer step in a single multi-tensor fused CUDA kernel, cutting CPU dispatch overhead and optimizer wall-clock time during training.

- `auto` enables `fused=True` on CUDA and `fused=False` on CPU.
- Numerically equivalent to standard `AdamW` up to float rounding.

---

## 6. Rollout KV Cache & Last-Layer Query Trim (`perf.kv_cache`, eval only)

Implemented in [`kwm/models/dino_wm/predictor.py`](../kwm/models/dino_wm/predictor.py) (`ViTPredictor.forward_cached`, `ViTPredictor.forward_last`) and [`kwm/models/dino_wm/model.py`](../kwm/models/dino_wm/model.py) (`DinoWM.rollout`).

### Why `rollout()` had redundant work

On Push-T (`history = 3`, `horizon = 5`, `196` tokens per frame, `6` Transformer layers), a naive 5-step rollout feeds:

- Step 1: `[f0]` (196 tokens) → `f1`
- Step 2: `[f0, f1]` (392 tokens) → `f2`
- Step 3: `[f0, f1, f2]` (588 tokens) → `f3`
- Step 4: `[f1, f2, f3]` (588 tokens) → `f4`
- Step 5: `[f2, f3, f4]` (588 tokens) → `f5`

Two exact algebraic shortcuts remove ~31% of total FLOPs with **zero** change to the math:

1. **Prefix KV cache (steps 1 → 2 → 3):** While the rollout grows from `1` to `history` frames, `f0` stays in `pos_embedding[0:196]` and `f1` stays in `pos_embedding[196:392]`. Because attention is frame-causal, earlier frames can never see newer frames—so their per-layer `(K, V)` tensors never change. Caching `(K, V)` across steps 1–3 means steps 2 and 3 only run the **196 new tokens** through QKV, attention (`attn_mask=None` → pure FlashAttention-2), output projection, and MLP. Once `cur_len == history` (step 3), the cache is immediately freed because step 4 slides the window and shifts every frame's `pos_embedding` slot.
2. **Last-layer query trim (steps 4 & 5):** Sliding-window steps must run all `history` frames through layers `0..depth - 2` (since later layers read earlier frames' K/V), **but** `rollout()` immediately discards all but the last frame (`[:, -1:]`). On the final layer (`depth - 1`), `Attention.forward(..., last_only=True)` still projects `K` and `V` for all 3 frames (`588` tokens) using slices of `to_qkv.weight` (no extra weights), while projecting `Q`, running unmasked attention (`attn_mask=None`), `to_out`, the MLP (`404 → 2048 → 404`), and final `LayerNorm` **only** on the last frame (`196` tokens)—skipping 2/3 of the final layer.

| Step | Uncached frame-layers | With `perf.kv_cache=true` |
| --- | --- | --- |
| Step 1 (`1` frame) | `1 × 6 = 6` | `1 × 6 = 6` (unmasked FlashAttn, caches `f0`) |
| Step 2 (`2` frames) | `2 × 6 = 12` | `1 × 6 = 6` (KV cache, unmasked FlashAttn) |
| Step 3 (`3` frames) | `3 × 6 = 18` | `1 × 6 = 6` (KV cache, unmasked FlashAttn, then freed) |
| Step 4 (`3` frames) | `3 × 6 = 18` | `3 × 5 + 1 = 16` (final layer trimmed) |
| Step 5 (`3` frames) | `3 × 6 = 18` | `3 × 5 + 1 = 16` (final layer trimmed) |
| **Total** | **72** | **50 (~31% fewer FLOPs, exact same outputs)** |

- **Trade-off:** Transient KV-cache VRAM during steps 1–3 scales linearly with `perf.rollout_batch_size` (freed before steps 4–5). Keeping `rollout_batch_size` sized to fit comfortably in VRAM avoids CUDA allocator thrashing and driver paging on 12–16 GB GPUs. All three forward paths (`full`, `cached`, `last_only`) route through `Transformer.forward`, so in-place `self.transformer.compile()` compiles every path automatically with identical `state_dict` keys.

---

## 7. CEM Planning & Rollout Batching (`perf.rollout_batch_size`, `perf.batch_goals`, eval only)

Implemented in [`kwm/models/dino_wm/planning.py`](../kwm/models/dino_wm/planning.py) (`plan_cem`, `_score_batched`).

### Why DINO-WM planning is compute-heavy

One open-loop Push-T plan runs `30` CEM iterations × `300` candidates × `5` predictor steps = **45,000 ViT forward passes** per goal, and 4-replan MPC runs up to 4× that. Three optimizations target this loop without altering DINO-WM's search algorithm:

1. **Pre-encoding `obs_0` once (`plan_cem`):** Visual observations are encoded through frozen DINOv2 once per `plan_cem` call instead of on every chunk of every CEM iteration.
2. **Rollout batch sizing (`perf.rollout_batch_size`):** Caps how many candidate rollouts run in one `model.rollout()` forward pass.
   - Larger batches saturate GPU SMs and launch fewer kernels; smaller batches bound peak VRAM on smaller GPUs.
   - Splitting into chunks never changes the math or plans (`tests/test_dino_wm.py` verifies `rollout_batch_size` of `1`, `7`, `64`, `100`, and `None` produce identical plans to `1e-6`).
3. **Cross-goal batching (`perf.batch_goals`):**
   - Upstream DINO-WM loops over goals one by one (`for i in range(n_evals):`), which caps every forward pass at `num_samples` candidates and performs `B` separate GPU-to-CPU syncs per iteration.
   - With `perf.batch_goals=true`, `plan_cem` draws per-goal noise in the **exact same RNG order** as the sequential loop, packs all `B * num_samples` candidates into chunks of `perf.rollout_batch_size`, and vectorizes `argsort`, elite gathering, `mean`, and `std` across all `B` goals at once.
   - When a chunk stays within one goal (e.g., `suite=viz` with `B = 1`, or `rollout_batch_size <= num_samples` dividing `num_samples`), it uses zero-copy `.expand()` views; when `rollout_batch_size > num_samples` on multi-goal evals (`suite=plan`), it automatically packs multiple goals into the same GPU forward pass.
   - Trade-off: none for accuracy (identical plans to `batch_goals=false` within `1e-6`); only slightly higher peak memory if you raise `rollout_batch_size` past `num_samples` to pack multiple goals together.

---

## 8. Inference Mode & Data Pipeline Optimizations (Always On)

These are unconditionally enabled because they have no accuracy trade-off:

- **`torch.inference_mode()`** ([`kwm/eval.py`](../kwm/eval.py), [`kwm/models/dino_wm/planning.py`](../kwm/models/dino_wm/planning.py), validation in [`kwm/train.py`](../kwm/train.py), [`kwm/data/cache.py`](../kwm/data/cache.py)): disables both autograd and tensor version-counter / view tracking at the C++ dispatcher level for lower CPU overhead than `torch.no_grad()`. Note that [`DinoV2Encoder.forward`](../kwm/models/dino_wm/encoder.py) intentionally keeps `@torch.no_grad()` because its frozen patch tokens are concatenated with trainable embeddings and saved for `loss.backward()` during training (PyTorch forbids saving inference tensors for backward).
- **Partial video decoding** ([`kwm/data/datasets.py`](../kwm/data/datasets.py), `read_video(path, frames=...)`): only converts the requested window frames from YUV to RGB24 and stops decoding the `.mp4` immediately after `max(frames)`.
- **Memory-mapped token caches** ([`kwm/data/cache.py`](../kwm/data/cache.py), `PushTTrajectories.visual`): precomputed float16 `.npy` token files are opened with `mmap_mode="r"` so each training window pages in only its 4 frames instead of loading the full episode (legacy `.pt` caches still load as a fallback).
- **Async host-to-GPU transfers & persistent workers** ([`kwm/train.py`](../kwm/train.py)): `pin_memory=True` on CUDA, `non_blocking=True` in `to_device()`, and `persistent_workers=True` whenever `train.num_workers > 0` so DataLoader workers are not torn down and respawned every epoch.

---

## 9. Practical CLI Recipes

```bash
# Default (fastest safe settings for your hardware: bf16 + flex + compile + KV cache + fused AdamW / batched goals on Ampere+ CUDA)
uv run python -m kwm.train
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth

# High-VRAM GPU (24-80 GB): pack 4 goals per rollout batch and autotune Triton kernels for 50-goal eval
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth \
  perf.rollout_batch_size=1200 perf.compile_mode=max-autotune

# Tight VRAM GPU (8-12 GB): shrink rollout batches while keeping bf16 + flex + compile + KV cache
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth \
  perf.rollout_batch_size=100

# Exact upstream DINO-WM numeric parity / debugging (no autocast, explicit softmax, no compile, no KV cache, per-goal CEM)
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth \
  perf.precision=fp32 perf.attention=explicit perf.compile=off perf.kv_cache=false perf.batch_goals=false

# Fast single-goal video check with minimal compile warmup
uv run python -m kwm.eval suite=viz suite.goal_index=7 model.checkpoint=checkpoints/pusht/model_latest.pth \
  perf.compile=off

# Evaluate a trained run with different runtime perf flags (cfg.model stays untouched)
uv run python -m kwm.eval run=runs/dino_wm_pusht/<time> perf.precision=fp32 perf.attention=explicit
```
