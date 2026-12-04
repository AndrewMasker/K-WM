# Planner Configs

Hydra `planner` config group (selected with `planner=<name>` during evaluation). Each YAML binds to a planner's typed config dataclass.

## Contents

| File | Schema | What it configures |
| --- | --- | --- |
| [dino_wm_cem.yaml](dino_wm_cem.yaml) | `CEMConfig` ([`kwm/models/dino_wm/config.py`](../../kwm/models/dino_wm/config.py)) | DINO-WM's Cross-Entropy Method planner (`kwm/models/dino_wm/planning.py`) |
| [belief_cem.yaml](belief_cem.yaml) | `BeliefCEMConfig` ([`kwm/planning/config.py`](../../kwm/planning/config.py)) | Shared belief-based CEM and predict/correct MPC planner (`kwm/planning/belief_cem.py`) |
