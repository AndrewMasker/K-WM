# AGENTS.md
Project: This is a latent knowledge belief world model project.

## Always loaded context
- Method Overview: @docs/method_overview.md

## Reference (read when relevant)
- Docs for each subsystem are in `docs/subsystems/` (index: `docs/subsystems/README.md`)
- Experiment proposals are in `docs/experiments/`
- Code layout: `README.md`

## Rules for every change
These exist because earlier sessions broke them; follow them even when a task seems to call for an exception, and say so if it truly does.

- **Each setting is defined once.** A component's settings, types and defaults live in one config dataclass (DINO-WM's in `kwm/models/dino_wm/config.py`, the top level plus data and suite groups in `kwm/config/schema.py`). The dataclass is registered as its group's Hydra schema, and the group's YAML only links values to other groups or sets ones that differ. Never copy a default into a YAML, a doc or a comment.
- **No config key without code that reads it.** Add a key in the same change as the code that uses it, and remove keys when their code goes. Unknown keys must fail loudly (schemas, `from_config`, `make_env`), never be filtered out silently.
- **No placeholder files.** Do not create empty modules, empty tests or configs for code that does not exist yet. Plans and designs go in `docs/`; a file is created when its code is written.
- **Design lives in the docs, the code describes itself.** `docs/method_overview.md` is the one place for K-WM's design numbers until K-WM code exists; then each number moves to that code's config and the overview points to it. Subsystem docs explain and point to the overview instead of repeating its numbers. Comments and docstrings describe the code as it is, not code that is planned.
- **The defaults must run.** `python -m kwm.train` and `python -m kwm.eval` with no arguments run the default experiment end to end. Do not make anything the default until it runs.
- **Comments teach.** Andrew reads this code to learn it: keep the existing style of docstrings and trailing comments that explain shapes, units and why, not just what.
- **Check before handing back.** Run `uv run pytest`. For changes to entry points or configs, also run the command line (`python -m kwm.train` / `kwm.eval` with small overrides), because the tests call `train()` and `evaluate()` directly and skip Hydra's command-line handling.
