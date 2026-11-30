# Code and Docs Style

How code, comments and docs are written in this repository, taken from the code as it is. Match it in every change, so a new file reads like the files around it.

The rules in [`AGENTS.md`](../AGENTS.md) come first; this guide covers the look and feel they leave open. When this guide and the code around a change disagree, follow the surrounding code and mention the mismatch.

Andrew reads this code to learn it. Most of the conventions below come from that: code that explains itself, comments that teach, and docstrings that say what shapes and units go in and out.

## Contents

1. [Formatting and linting](#1-formatting-and-linting)
2. [Naming](#2-naming)
3. [Module layout](#3-module-layout)
4. [Docstrings](#4-docstrings)
5. [Comments](#5-comments)
6. [Types, dataclasses and interfaces](#6-types-dataclasses-and-interfaces)
7. [Tensors, shapes and units](#7-tensors-shapes-and-units)
8. [Errors and validation](#8-errors-and-validation)
9. [Console output](#9-console-output)
10. [Configs](#10-configs)
11. [Tests](#11-tests)
12. [Ported DINO-WM code](#12-ported-dino-wm-code)
13. [Markdown docs](#13-markdown-docs)
14. [Git and pull requests](#14-git-and-pull-requests)

---

## 1. Formatting and linting

- **Ruff lints, nothing formats.** `uv run ruff check .` runs rules `E`, `F`, `W` and `B` (`pyproject.toml`). Never run `ruff format`, Black or isort, and never rewrap existing comments: they would break the aligned comment columns.
- **Line length is not capped** (`E501` is ignored). Code lines run to about 120 characters and lines with a trailing comment to about 150. Wrap when a line stops being readable, not at a fixed column. Docstring prose is the exception: wrap it at about 78 characters (see [Docstrings](#4-docstrings)).
- **Indentation** is 4 spaces. **Strings** use double quotes; single quotes appear only inside f-strings that already use double quotes (`f"{cfg.name}_{time.strftime('%Y%m%d_%H%M%S')}"`).
- **Blank lines.** Two between top-level definitions, one between methods. A module-level section divider has two blank lines on each side.
- **Continuation lines** use either style, whichever reads better:
  - aligned with the opening bracket, for signatures and calls that fit on two or three lines:
    ```python
    def __init__(self, cfg: DinoWMConfig | None = None, encoder: nn.Module | None = None,
                 load_encoder: bool | None = None, attention: str = "sdpa", kv_cache: bool = True):
    ```
  - one item per line with a trailing comma, for long argument lists and nested structures (`ViTPredictor.__init__`, `Attention.forward`).
- **One statement per line**, with one exception: two short related statements may share a line in tests (`turned = g.copy(); turned[4] = 0.1 + 0.4`). `E702` is ignored for this.
- **Tuple assignment** of closely related attributes on one line is fine: `self.prefix, self.total = prefix, max(int(total), 1)`.

## 2. Naming

| What | Convention | Examples |
| --- | --- | --- |
| Packages and modules | short `snake_case` nouns | `kwm/runs.py`, `kwm/data/datasets.py`, `kwm/suites/episodes.py` |
| Classes | `PascalCase`; acronyms keep the casing of their usual spelling | `DinoWM`, `DinoV2Encoder`, `ViTPredictor`, `CEMConfig`, `PushTEnv`, `SerialBatchEnv` |
| Config dataclasses | `<Thing>Config` for a config group, `<Thing>Schema` for a top-level entry config, `<Thing>Settings` for a block inside one | `DinoWMConfig`, `PushTDataConfig`, `TrainSchema`, `TrainSettings`, `EvalPerfSettings` |
| Functions and methods | `snake_case`, usually a verb phrase | `build_model`, `load_run`, `sample_goal_segments`, `denormalize_actions` |
| Factory classmethods | `from_<source>` | `DinoWM.from_config` |
| Private helpers | a leading underscore; module-private ones too | `_atomic_save`, `_load`, `_tile`, `_StandIn`, `_STAND_INS` |
| Constants | `UPPER_SNAKE_CASE` at module level, tuples for allowed values | `PUSHT_STATS`, `ATTENTION_MODES`, `CHECKPOINT_MODULES`, `OSF_NODE`, `PRECISIONS` |
| Variables | descriptive `snake_case`; short names for tensors and their sizes (see [Tensors](#7-tensors-shapes-and-units)) | `run_dir`, `goal_states`, `z_obs`, `obs_0`, `obs_g`, `b, t, p, d` |
| Counts | `n_<things>` for new names; `num_<things>` only where a library or DINO-WM already uses it | `n_goals`, `n_patches`, `n_episodes`; `num_workers`, `num_samples`, `num_frames` |
| Booleans | a state or a choice, not `is_` by default | `use_cache`, `load_encoder`, `with_velocity`, `keep_epoch`, `batch_goals`, `sim_early_stop` |
| Config keys | `snake_case`, the same name as the dataclass field | `train.batch_size`, `model.load_encoder`, `suite.goal_index` |
| Component, group and file names | `snake_case` strings; a model or suite's `name` is its module's name (`kwm/registry.py`); a group's schema is `<name>_schema` | `"dino_wm"` (`kwm/models/dino_wm/`), `"plan"` (`kwm/suites/plan.py`), `configs/model/dino_wm.yaml`, `dino_wm_schema` |
| Tests | `test_<what must hold>`, phrased as the claim | `test_loss_does_not_depend_on_last_action`, `test_predictor_is_causal_over_frames` |
| Branches | `bot/<topic>` (bot account), `docs/<topic>` (docs only) | `bot/rollout-kv-cache`, `docs/time-convention` |

Names that come from DINO-WM, a checkpoint or a library keep their original spelling (`to_qkv`, `patch_embed`, `pos_embedding`, `num_hist` in comments), because the released checkpoint's state dict keys depend on them.

**Spelling.** Use `-ize` endings (`normalize`, `optimize`, `initialize`). Identifiers follow the libraries (`color`, `center_crop`); comments and docstrings have so far used `colour`, `centre` and `licence` in a few places and `behavior` in the docs. Either is fine in prose; do not change existing words just to make them consistent.

## 3. Module layout

A module reads top to bottom in this order:

1. **Module docstring** (see [Docstrings](#4-docstrings)).
2. `from __future__ import annotations` in every module with code. Package `__init__.py` files are the exception so far.
3. **Imports**, in three groups separated by a blank line: standard library, third party, then this package. Inside `kwm/models/dino_wm/`, sibling modules are imported relatively (`from .config import DinoWMConfig`); everything else uses absolute `kwm.` imports. Order within a group is roughly alphabetical, but no sorter is run.
4. **Module constants**, each with a trailing comment saying what it is:
   ```python
   OSF_NODE = "bmw48"                                  # DINO-WM's OSF project id
   OSF_API = "https://api.osf.io/v2"                   # OSF's public JSON:API
   ```
5. **Definitions**, ordered so a reader meets the building blocks before what uses them (in `predictor.py`: mask, `FeedForward`, `Attention`, `Transformer`, `ViTPredictor`).
6. `if __name__ == "__main__":` last, with a trailing comment: ``if __name__ == "__main__":  # run as `python -m kwm.train` ``.

**Section dividers** split long modules and test files into named parts. The label is lowercase and the dashes end near column 78. Inside a class, the divider is indented and has no blank line after it:

```python
# ------------------------------------------------------------- matching


def find_dataset_zip(...):

    # --------------------------------------------------------------- encoding
    def encode_obs(self, obs):
```

A larger break inside one module, such as the checkpoint loader at the end of `model.py`, uses a three-line banner with a title, followed by a comment block that explains the whole section:

```python
# ---------------------------------------------------------------------------
# Loading DINO-WM's released checkpoint
# ---------------------------------------------------------------------------
```

**Lazy imports** go inside the function that needs them, with a comment saying why: heavy or optional dependencies (`import av`, `from kwm.models.dino_wm import DinoWM`), FlexAttention, and imports that would otherwise be circular (`from kwm.suites.viz import write_goal_media  # here, not at the top: viz.py imports this module`).

**Package `__init__.py`** files hold a one-line docstring and nothing else, unless the package has a public API. Then, like `kwm/models/dino_wm/__init__.py`, the docstring lists each file with one line about it and a suggested reading order, and the module re-exports the public names and lists them in `__all__`.

Each code folder also has a `README.md` (see [Markdown docs](#13-markdown-docs)).

## 4. Docstrings

Every module, class, function and method gets a docstring, private helpers included (all but a handful of tiny nested functions have one). Triple double quotes, with the closing quotes on their own line when there is more than one line.

### Module docstrings

- **First line:** what the module is, ending with a period, often with a pointer to the doc that explains the design: `"""Run and result directories: saving configs, checkpoints, metrics and results (see docs/subsystems/training.md).`
- **Body:** the background a reader needs before the code. How the pieces work, the data layout on disk, the units that cross its boundaries, a usage example, and how the module is used by the rest of the repo. Long bodies are split into titled sections with reStructuredText underlines (`----` for sections, `====` in `model.py` for its two top-level parts):
  ```
  Things worth knowing about DINO-WM's CEM
  ----------------------------------------
  ```
- **Diagrams and examples** go in literal blocks: end the line before with `::`, leave a blank line and indent by 4. Used for command lines, call flows (`What happens when you run it::`), file layouts, pseudocode and tables of shapes and units.

### Class docstrings

A one-line summary, then what an instance holds or does, then any of these sections, in this order:

```python
class Progress:
    """A status line for ``total`` units of work: done/total, percent, elapsed, EMA ETA and rate.

    Args:
        prefix: printed at the start of every line, e.g. "[viz] open_loop CEM".
        total: units of work, e.g. CEM iterations x goals.
        warmup: ignore the first ``warmup`` completed units when computing the
            ETA rate (e.g. ...).
    """
```

- `Args:` documents the constructor's arguments in the class docstring, one `name: description.` per line, continuation lines indented 4 more. Write `Args (keyword only):` when they are keyword-only.
- `Shapes:` gives input and output shapes for modules.
- Other headed blocks are fine where they help: `Submodules (their names match the released checkpoint's keys):`, or an interface summary laid out as an aligned table (`init_belief(obs)          encode the first observation(s)`).

`__init__` gets a short docstring of its own that points back: `"""Build the four submodules from ``cfg`` (see the class docstring for the arguments)."""` A short `__init__` with no class-level `Args:` may list its arguments inline: `"""Args: dim, the token width (404); hidden_dim, the MLP's inner width (2048); dropout rate."""`

### Function and method docstrings

- **First line:** what it returns or does, in one line, as long as it needs to be. Mapping-style summaries are common and welcome: `"""obs -> {"visual": (b, t, P, 384), "proprio": (b, t, 10)} (visual_world_model.py:124-138)."""`, `"""Seconds -> "42s", "3:05" or "1:02:03"."""`
- **Body** (if needed): the shapes of every tensor argument and the return value, units, what is checked and what raises, and *why* it works this way. Write plain sentences, not just the headings.
- `Args:` and `Returns:` sections are used when there are several arguments or a structured return; simpler functions describe them in the prose (`obs: n starting frames; act: (b, n + h, A) where ...`).
- Mention side effects and safety plainly: `Security: this unpickles arbitrary objects (weights_only=False), so only load checkpoint files from a source you trust.`

### Markup

- Double backticks (reStructuredText) for code inside docstrings: ``` ``cfg`` ```, ``` ``weights_only=True`` ```, ``` ``"auto"`` ```.
- Paths and dotted names are written bare: `kwm/train.py`, `kwm/models/dino_wm/config.py`, `kwm.data.cache`.
- Emphasis with `*asterisks*`, used sparingly for the word that carries the point: "the proprio part is the output of the *trained* proprio encoder".
- Docstring prose wraps at about 78 characters; summary lines and literal blocks may run longer.

## 5. Comments

Comments teach. They explain shapes, units and the reason behind a line, not just restate it.

### Trailing comments, aligned

Most lines that do something worth explaining carry a trailing comment. **Within a function or block, trailing comments line up in one column**, set by the longest line in that block:

```python
seed_everything(cfg.seed)                                   # same seed, same run (up to GPU nondeterminism)
run_dir = output_dir()                                      # runs/<name>/<time>/, made by Hydra
save_config(run_dir, cfg)                                   # first, so even a crashed run records what it was
t = cfg.train                                               # the train: block (TrainSettings in kwm/config/schema.py)
```

- A new block or function may start a new column. A single very long line may overrun the column rather than pushing the whole block right.
- When editing, keep the column: pad new comments to it, and re-pad the block if a new line is longer. Never reflow by running a formatter.
- Trailing comments are short fragments, usually starting lowercase, without a final period: `# None = decode videos`, `# (b, 4, P, 404)`, `# atomic rename over any previous file`.
- The same aligned column is used for dataclass fields, constants, `nn.Sequential` layers and YAML keys.

### Full-line comments

Full sentences, capitalized, placed above the block they explain. Use them for the reasoning a trailing comment cannot hold:

```python
# Inputs: frames 0..2. Targets: frames 1..3, detached so no gradient
# flows into the target side (the proprio encoder would otherwise be
# trained to make its own targets easy).
z_src, z_tgt = z[:, :h], z[:, 1:].detach()
```

A comment block can also be a small primer on a mechanism the reader may not know, like the explanation of pickle and `find_class` above `_StandIn` in `model.py`.

### What comments say

- **Shapes** after every reshape, slice, concatenation or new tensor: `# (b, t, P, D) -> (b, t * P, D), frame 0's patches first. Then back.`
- **Units** where they change: `# Undo the z-score; the /100 is undone later by the env itself (action_scale).`
- **Why**, especially for anything that looks odd: `# out of place, so the caller's tensor (and autograd) is untouched`.
- **Where a number or line comes from** in DINO-WM: `# plan.py:132`, `(visual_world_model.py:236-247)`.
- **Concrete Push-T sizes** as worked examples next to the general expression: `# 3 input frames + 1 target frame, 5 env steps apart`. The setting itself is still defined only in its dataclass (see `AGENTS.md`).
- Describe the code as it is. No `TODO`, `FIXME` or comments about planned code; plans go in `docs/`.

### Lint suppressions

`# noqa: <code>` with the code named, plus the reason when it is not obvious: `from torch.nn.attention.flex_attention import create_block_mask, flex_attention  # noqa: F401` (kwm/perf.py, an import that only checks FlexAttention is available). Late imports after `os.environ.setdefault(...)` carry `# noqa: E402`; an assigned lambda carries `# noqa: E731`.

## 6. Types, dataclasses and interfaces

- **Annotate public signatures** (arguments and return type). Arguments that are a whole Hydra config, a model or an env are sometimes left bare (`def run(cfg, model, device: torch.device)` in `kwm/suites/plan.py`); local variables are annotated only when the type is not obvious (`totals: dict[str, float] = {}`).
- **Modern syntax:** `X | None`, `str | Path`, and built-in generics (`dict[str, Any]`, `tuple[int, int]`, `list[str]`). Use `Mapping` and `Sequence` from `typing` for read-only inputs.
- **`Optional[...]` only in Hydra schema dataclasses** (`kwm/config/schema.py`, `kwm/models/*/config.py`), where OmegaConf reads the annotations.
- **Dataclasses** for config schemas and plain records (`DinoWMBelief`, `GoalSet`, `RemoteFile`); `@dataclass(frozen=True)` for resolved settings that must not change (`ResolvedPerf`). Mutable defaults use `field(default_factory=...)`. Validation goes in `__post_init__` (`CEMConfig`). Derived values are `@property` methods with a docstring (`DinoWMConfig.token_dim`).
- **Duck typing over base classes.** Interfaces are `typing.Protocol`s (`BatchEnv`, `PlanningEnv`) or documented method contracts (the model contract in `AGENTS.md`); optional hooks are looked up with `getattr(model, "trainable_state_dict", None)`. Do not add abstract base classes.
- **Swappable components are found by name** (`kwm/registry.py`): a model package exports `build(cfg)` and a suite module defines `run(cfg, model, device)`. Never `if cfg.name == ...` in `train.py` or `eval.py`.
- `zip(..., strict=True)` whenever the inputs must have the same length (bugbear `B905`).

## 7. Tensors, shapes and units

- **Shape notation** is a tuple in parentheses with named or concrete sizes: `(b, t, P, 404)`, `(B, 25, 2)`, `(n, 3, 224, 224)`. Use `->` for a transformation: `(b, t, e) -> (b, t, P, e)`.
- **Size letters** used so far:

  | Letter | Meaning | Where |
  | --- | --- | --- |
  | `b`, `t` | batch, time (frames) | model code |
  | `P`, `D` | patches per frame, token width | model code |
  | `B`, `T` | episodes (one per goal), steps | env, suite and planning code |
  | `A` | action width | env and planning code |
  | `N`, `T_max` | episodes in a split, longest episode | dataset code |
  | `n`, `h` | starting frames, history (or plan horizon) | `rollout`, CEM |

  Unpack sizes into the same short names: `b, t, p, d = z.shape  # batch, frames, patches per frame, token width`.
- **Units at boundaries** (board pixels, dataset units `pixels / 100`, z-scored model units, chunked 10-dim model actions) are written out wherever a value crosses one, and a module that converts between them keeps a units table in its docstring (`kwm/suites/common.py`, `kwm/envs/pusht.py`).
- **Never modify a caller's tensor in place.** Clone first and say so: `z = belief.z.clone()  # never modify the caller's belief in place`.
- **Feature slices** that have meaning get a named property or variable (`self._visual`, `self._proprio`, `no_act`) rather than bare numbers.

## 8. Errors and validation

- **Fail loudly.** Check inputs and config values where they enter and raise with a clear message; never silently filter, clamp or ignore. Unknown config keys must raise (`AGENTS.md`).
- **Exception types:**

  | Raise | When |
  | --- | --- |
  | `ValueError` | a bad argument or config value (most cases) |
  | `KeyError` | a missing or duplicate name: registry lookups, checkpoint keys |
  | `RuntimeError` | state that does not match: checkpoint vs. model, hardware that lacks a requested feature |
  | `SystemExit` | command-line scripts (`kwm/download.py`), with a message telling the user what to do |
  | `IndexError`, `FileNotFoundError` | their usual meanings |

- **Messages** are f-strings that start lowercase, name the thing, and say what was expected and what was got. Quote names with `!r`. Where it helps, say how to fix it, in command-line terms:
  ```python
  raise ValueError(f"expected {self.cfg.n_patches} patches per frame, got {visual.shape[2]}")
  raise ValueError(f"attention must be one of {ATTENTION_MODES}; got {attention!r}")
  raise ValueError("got images but the model has no encoder (load_encoder=false); "
                   "pass cached tokens or re-run with model.load_encoder=true")
  ```
- `assert` is for tests. The library code has two internal sanity asserts; prefer an explicit `raise`.
- Comment the branch that raises with the reason it can happen: `if missing:  # not a DINO-WM checkpoint, or a different format`.

## 9. Console output

- Suites and evaluation print through `kwm/progress.py`: `log(msg)` for a line, `with stage(msg):` for a timed step, `Progress` for a status line with an ETA. Prefix lines with a bracketed tag: `[eval]`, `[plan]`, `[viz]`.
- `kwm/train.py` prints its per-step metrics with `print`, and `kwm/download.py` uses `print` because it depends on the standard library only.
- Printing must not add GPU syncs: pass values that are already Python floats.
- Number formats: `:.4f` for losses and costs, `:.1f` for distances, `:.1%` for rates, `:,` for large counts, and `fmt_time` for durations.

## 10. Configs

- Each setting lives once, in a dataclass field with its type, default and a trailing comment (units, allowed values, or where the default comes from). Allowed values for a string field are listed with ` | `:
  ```python
  precision: str = "auto"         # auto (bf16 on Ampere+ CUDA, else fp32) | bf16 | tf32 | fp32
  ```
- Group related fields under a comment header inside the dataclass (`# Optimizers (conf/train.yaml training.*): ...`).
- Schema modules stay `torch`-free (`AGENTS.md`).
- **YAML files** open with a comment block: what the file is, which dataclass holds its settings and defaults, and one or two example overrides. Then `defaults:` with the schema first and `_self_` after it. The body only links values to other groups (`frameskip: ${data.action_chunk}`), with aligned trailing comments.

## 11. Tests

- **Offline and on CPU**, with the shared fixtures and tiny configs (`fake_pusht`, `fake_dino`, `TINY`, `TINY_MODEL`, `TINY_CEM`, `compose_cfg`); see `AGENTS.md`.
- **One test per claim.** The name states the claim (`test_env_is_deterministic_and_renders_224`) and the docstring restates it in a sentence, often with the numbers that make it true: `"""eval_state: position norm < 20 and angle < pi / 9, with angles wrapping around 2 pi."""`
- Test files have a module docstring saying what they cover and how to run them, and are split by section dividers (`env`, `dataset`, `model`, `planning`, ...).
- Tests double as worked examples, so they get the same aligned trailing comments as library code, explaining the expected numbers: `assert len(windows) == 3 * (40 - 20 + 1)  # 3 episodes x (length - span + 1) start offsets`.
- Check against a hand computation or an independent path where possible (recompute the loss by hand, compare `rollout` with step-by-step `predict`, replay the `random` stream).
- Use plain `assert`, with a message when the failure would otherwise be unclear (`assert ..., "frames 0 and 1 must not see frame 2"`). Use `pytest.raises(..., match="...")` for errors and `pytest.mark.parametrize` for the same check over several settings.
- Shared helpers in a test module are small functions with docstrings (`tiny_model`, `random_obs`, `random_act`); fixtures shared across files live in `tests/conftest.py`.

## 12. Ported DINO-WM code

`kwm/models/dino_wm/`, `kwm/envs/pusht.py`, and parts of `kwm/data/` and `kwm/suites/` (`common.py`, `plan.py`) port `gaoyuezhou/dino_wm@0a9492f`.

- The module docstring names the source files and the licence: `Ported from gaoyuezhou/dino_wm@0a9492f, models/vit.py (MIT licence, see LICENSE_DINO_WM in this folder)`.
- It lists every change from the original and states that none of them changes the maths or the outputs.
- Comments and docstrings cite upstream lines (`train.py:308-332`) and paper sections (`paper A.9`).
- Keep upstream names, attribute layout and order of operations. Inherited style that differs from the rest of the repo (`Tuple` from `typing`, `num_*` names) stays as it is. The parity rules in `AGENTS.md` say what must not change.

## 13. Markdown docs

- **Folder READMEs.** Every folder under `kwm/`, `configs/`, `docs/` and `tests/` has a `README.md`: a `#` title, a short paragraph on what the folder is for, and a `## Contents` table (`| File | What it holds |` or `| File | What it does |`) with one row per file, linked. Add a row when adding a file.
- **Titles** are Title Case (`# General Architecture`); section headings below them are sentence case (`## Training objective`). Long guides number their `##` sections and separate them with `---`.
- **Links** are relative Markdown links (`[method_overview.md](method_overview.md)`). Paths, commands, config keys and code are in backticks.
- **Notation** in the method docs: bold for the model's parts on first use (**K**, **P**, **C**), Unicode subscripts in prose (Kₜ₊₁, π̂), `$$ ... $$` for displayed equations, sg(·) for stop-gradient. Pseudocode and data flow go in fenced code blocks.
- **Design numbers** live only in `docs/method_overview.md`; other docs point to it (`AGENTS.md`).
- **Open decisions** are marked **Decide** and collected under a closing `## Open questions` (or `## Decided` once settled). Ask Andrew before resolving one.
- Write plainly: short sentences, concrete numbers, the reason behind each choice.

## 14. Git and pull requests

- Work on a branch, never on `master`: `bot/<topic>` for work done with the bot account, `docs/<topic>` for doc-only changes.
- **Commit messages:** imperative, sentence case, no trailing period, no type prefix, saying what the change does: `Add rollout KV cache, last-layer query trim, inference_mode, and Triton FP fusion default`, `Spell out the time convention in the method overview`.
- Changes reach `master` through a pull request that Andrew merges. Run the checks in `AGENTS.md` (`uv run ruff check .`, `uv run pytest`) before opening it.
