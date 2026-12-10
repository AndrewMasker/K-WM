# Suite Configs

Hydra `suite` config group (selected with `suite=<name>` during evaluation). Each YAML binds to a suite dataclass schema in [`kwm/config/schema.py`](../../kwm/config/schema.py) and controls how goals, simulator settings, planning modes, and outputs are run.

## Contents

| File | Schema | What it configures |
| --- | --- | --- |
| [plan.yaml](plan.yaml) | `PlanSuiteConfig` ([`kwm/config/schema.py`](../../kwm/config/schema.py)) | DINO-WM's multi-goal Push-T planning protocol (`kwm/suites/plan.py`); saves an `.npz` episode per goal and mode, plus the viz suite's `.mp4` and `.png` unless `suite.visualize=false` |
| [viz.yaml](viz.yaml) | `VizSuiteConfig` ([`kwm/config/schema.py`](../../kwm/config/schema.py)) | Single-goal planning run saved as a side-by-side `.mp4` video, `.png` summary, and `.npz` episode (`kwm/suites/viz.py`) |
| [diagnostics.yaml](diagnostics.yaml) | `DiagnosticsSuiteConfig` ([`kwm/config/schema.py`](../../kwm/config/schema.py)) | K-WM belief stability, open-loop horizon error, collapse/readout signals, spatial patch error maps, and ridge/cross-attention pose probes (`kwm/suites/diagnostics.py`) |
| [rollout.yaml](rollout.yaml) | `RolloutSuiteConfig` ([`kwm/config/schema.py`](../../kwm/config/schema.py)) | Model-agnostic open-loop visual-patch rollout evaluation across `DinoWM` and `KWMPatch` in one shared DINOv2 patch space with a frozen `PatchPoseTransformer` probe (`kwm/suites/rollout.py`) |
