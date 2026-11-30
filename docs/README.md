# Docs

Design documents, architecture guides, and experiment proposals for K-WM.

## Contents

| Path | What it holds |
| --- | --- |
| [general_architecture.md](general_architecture.md) | End-to-end walkthrough of the codebase: training and eval flows, Hydra config schemas, registries, subsystems, units, checkpoints, and tests |
| [configs.md](configs.md) | Detailed guide to how Hydra, `ConfigStore` schemas, `_self_`, `experiment/` presets, and `--cfg` work in this repo |
| [style.md](style.md) | How code, comments and docs are written here: formatting, naming, module layout, docstrings, aligned teaching comments, types, shapes and units, errors, tests, Markdown and commit messages |
| [performance.md](performance.md) | Runtime performance controls (`perf.*`, `kwm/perf.py`): precision, SDPA/FlexAttention, `torch.compile`, fused optimizers, rollout batching, and trade-offs |
| [method_overview.md](method_overview.md) | Single source of truth for K-WM's method design (knowledge state **K**, predict/correct/fold **P**/**C**/**F**, losses, planning, diagnostics, and open questions) |
| [det_method_overview.md](det_method_overview.md) | Deterministic variant of K-WM (no samples, probabilities or fold model): C writes a residual into P's prediction, priced by a distance instead of a KL. The ablation baseline for the stochastic method |
| [subsystems/](subsystems/README.md) | Detailed per-subsystem specifications for K-WM and the DINO-WM baseline |
| [experiments/](experiments/README.md) | Experiment proposals and evaluation protocols |
