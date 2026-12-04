# `kwm/planning`

Model-agnostic belief-based planning for K-WM variants (`kwm_patch`, future `kwm_lp`) and any other model implementing the `BeliefModel` protocol (including `DinoWM` via its belief adapter). See [`docs/subsystems/planning.md`](../../docs/subsystems/planning.md).

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `BeliefCEMConfig` dataclass registered as `planner/belief_cem_schema` for [`configs/planner/belief_cem.yaml`](../../configs/planner/belief_cem.yaml) |
| [belief_cem.py](belief_cem.py) | `Belief`, `Goal`, `BeliefModel`, and `BeliefPlanningEnv` protocols, `plan_belief_cem` (batched CEM over `model.predict` and `model.goal_cost`), and `plan_belief_mpc` (receding-horizon MPC with step-by-step `predict` + `correct` filtering) |
| [`__init__.py`](__init__.py) | Public exports for the `kwm.planning` package |
