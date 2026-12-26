# AGENTS.md
Project: This is a latent knowledge belief world model project.

## Always loaded context
- Method Overview: @docs/method_overview.md (read `docs/method_overview.md` directly if your agent does not expand `@` includes)

## Reference (read when relevant)
- Docs for each subsystem are in `docs/subsystems/` (index: `docs/subsystems/README.md`)
- Future stochastic extension: `docs/stochastic_extension.md`
- Experiment proposals are in `docs/experiments/`
- Code layout: `README.md`
- Code and docs style (naming, docstrings, comments, types, errors, tests, Markdown, commits): `docs/style.md`. Read it before writing or editing code or docs.

## General workflow notes
- **Submit changes as a PR** Generally if I ask you to make a change, I would like you to submit as a PR. If not, I'll make a more refined statement.

## Rules for every change
These exist because earlier sessions broke them; follow them even when a task seems to call for an exception, and say so if it truly does.

- **Each setting is defined once.** A component's settings, types and defaults live in one config dataclass (DINO-WM's in `kwm/models/dino_wm/config.py`, K-WM's shared filter in `kwm/models/kwm_core/config.py`, K-WM-Patch's in `kwm/models/kwm_patch/config.py`, K-WM-Lp's in `kwm/models/kwm_lp/config.py`, the top level plus data and suite groups in `kwm/config/schema.py`). The dataclass is registered as its group's Hydra schema, and the group's YAML only links values to other groups or sets ones that differ. Never copy a default into a YAML, a doc or a comment.
- **No config key without code that reads it.** Add a key in the same change as the code that uses it, and remove keys when their code goes. Unknown keys must fail loudly (schemas, `from_config`, `make_env`), never be filtered out silently.
- **No placeholder files.** Do not create empty modules, empty tests or configs for code that does not exist yet. Plans and designs go in `docs/`; a file is created when its code is written.
- **Design lives in the docs, the code describes itself.** `docs/method_overview.md` is the one place for K-WM's design numbers until code exists; then each number moves to that code's config and the overview points to it. Subsystem docs explain and point to the overview instead of repeating its numbers. Comments and docstrings describe the code as it is, not code that is planned.
- **Ask on open design questions.** When implementation hits an open question or `Decide` item in `docs/`, ask Andrew instead of silently picking an answer.
- **The defaults must run.** `uv run python -m kwm.train` and `uv run python -m kwm.eval` with no arguments run the default experiment end to end. Do not make anything the default until it runs.
- **Comments teach.** Andrew reads this code to learn it: keep the existing style of docstrings and trailing comments that explain shapes, units and why, not just what (`docs/style.md` describes it). Align trailing comments into one column per function/block, and do not run `ruff format` or rewrap comment lines (`pyproject.toml` ignores `E501`/`E702` for this reason).
- **Spelling** Try to keep spelling American for the most part, except for the word grey which should always be spelled with an e.
- **Check before handing back.** Run `uv run ruff check .` and `uv run pytest` (matching `.github/workflows/ci.yml`). Always run commands through `uv run`, and refresh `uv.lock` whenever `pyproject.toml` changes (CI runs `uv sync --frozen`). For changes to entry points or configs, also run the command line (`uv run python -m kwm.train` / `kwm.eval` with small overrides, redirecting `hydra.run.dir` / `results_dir` to a temp dir or cleaning up `runs/` and `results/` afterward), because the tests call `train()` and `evaluate()` directly and skip Hydra's command-line handling.

## How the pieces plug in
- **Schemas stay `torch`-free.** `kwm/config/schema.py` and `kwm/models/*/config.py` must not import `torch`, so Hydra schemas load without model code. Register every schema in `register_schemas()` (`kwm/config/schema.py`) and list it first in the group YAML's `defaults:` (above `_self_`).
- **A component's `name` is its module's name.** `kwm/registry.py` imports `kwm/models/<model.name>/` and calls its `build(cfg)`, and imports `kwm/suites/<suite.name>.py` and calls its `run(cfg, model, device)`. To add a model, add a package whose `__init__.py` exports `build`; to add a suite, add a module that defines `run`. There is no registration step and no central list. `train.py` and `eval.py` never branch on component `name`.
- **Model contract (duck-typed).** Training and checkpointing (`kwm/train.py`, `kwm/runs.py`) expect `from_config(cfg)`, `loss(batch) -> (loss, parts)`, `configure_optimizers() -> list[Optimizer]`, `train_window() -> (frames, frameskip)`, and optional `trainable_state_dict()` (which also defines which missing keys are allowed on load). Step-by-step world-model methods (`init_belief`, `predict`, `correct`, `decode`) follow `kwm/models/dino_wm/model.py`.
- **Package boundaries.** Keep `kwm/data/pusht.py` and `kwm/data/datasets.py` free of `kwm.models.*` imports; avoid adding `torchvision` (image transforms are pure PyTorch in `kwm/data/pusht.py`).

## Testing and invariants
- **Offline CPU tests.** All tests must run on CPU with zero network downloads. Reuse `fake_pusht` and `fake_dino` from `tests/conftest.py`, plus `compose_cfg`, `TINY_MODEL` and `TINY_CEM` from `tests/test_pipeline.py`.
- **DINO-WM baseline parity.** `kwm/models/dino_wm/` and `kwm/envs/pusht.py` port `gaoyuezhou/dino_wm@0a9492f` so the released `model_latest.pth` loads with `strict=True` and reproduces paper numbers. Do not rename DINO-WM submodule attributes, alter Push-T rendering/physics, change its `[-1, 1]` pixel normalization or pre-encoder resize (`kwm/models/dino_wm/encoder.py`), or change the `random` draw order in `sample_goal_segments` (`kwm/suites/common.py`).
- **Units at boundaries.** Check the unit tables in `kwm/suites/common.py` and `kwm/envs/pusht.py` when crossing env, dataset and model boundaries (board pixels vs. scaled env actions vs. z-scored chunked model actions).
- **Two checkpoint formats.** Run checkpoints (`runs/.../checkpoints/last.pt`, plain state dicts loaded with `weights_only=True` in `kwm/runs.py`) vs. DINO-WM's released pickled modules (`model_latest.pth`, loaded via `load_released_checkpoint` in `kwm/models/dino_wm/model.py`).
