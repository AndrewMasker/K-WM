# Experiment Configs

Hydra `experiment` config group (selected with `experiment=<name>`). Files here use `# @package _global_` so they can override top-level keys (such as `name`) or group choices across the composed config.

## Contents

| File | What it configures |
| --- | --- |
| [dino_wm_pusht.yaml](dino_wm_pusht.yaml) | Default experiment for both `train.yaml` and `eval.yaml`: runs DINO-WM on Push-T under `name: dino_wm_pusht` |
| [kwm_patch_pusht.yaml](kwm_patch_pusht.yaml) | Patch-decoding K-WM on Push-T: swaps the `model` group to `kwm_patch` and names the run `kwm_patch_pusht` (training only until the planner integration exists) |
