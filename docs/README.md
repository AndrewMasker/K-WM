# Docs

Design documents, architecture guides, and experiment proposals for K-WM.

## Contents

| Path | What it holds |
| --- | --- |
| [general_architecture.md](general_architecture.md) | End-to-end walkthrough of the codebase: training and eval flows, Hydra config schemas, registries, subsystems, units, checkpoints, and tests |
| [cli_guide.md](cli_guide.md) | Command-line recipes for switching models, planners, suites, modes (`open_loop`/`mpc`), seeds, trained runs, and `perf.*` flags |
| [configs.md](configs.md) | Detailed guide to how Hydra, `ConfigStore` schemas, `_self_`, `experiment/` presets, and `--cfg` work in this repo |
| [style.md](style.md) | How code, comments and docs are written here: formatting, naming, module layout, docstrings, aligned teaching comments, types, shapes and units, errors, tests, Markdown and commit messages |
| [performance.md](performance.md) | Runtime performance controls (`perf.*`, `kwm/perf.py`): precision, SDPA/FlexAttention, `torch.compile`, fused optimizers, rollout batching, and trade-offs |
| [method_overview.md](method_overview.md) | Main K-WM method design: shared predict-correct filter (**K**, **P**, **C** with **R**), frozen-target grounding via multimodal observation decoder **D** (**D**\_vis + **D**\_prop, `kwm_patch`, implemented), and learned-target multimodal $L_p$ grounding (`kwm_lp`, planned next) |
| [stochastic_extension.md](stochastic_extension.md) | Future stochastic extension to K-WM (sample slots **Q**, categorical samples **S**, fold model **F**, KL balancing, and multi-world planning) |
| [subsystems/](subsystems/README.md) | Detailed per-subsystem specifications for K-WM and the DINO-WM baseline |
| [experiments/](experiments/README.md) | Experiment proposals and evaluation protocols |
