"""Typed dataclass schemas for the top-level train/eval configs and every config group.

Hydra merges these schemas under the YAML (``- train_schema`` / ``- eval_schema``
at the top of configs/train.yaml and configs/eval.yaml, and each group's schema
at the top of its YAML), so a misspelled key or wrong type fails at startup
instead of being silently ignored.

How it fits together: the dataclass fields below (plus ``DinoWMConfig`` and
``CEMConfig`` in kwm/models/dino_wm/config.py, ``KWMCoreConfig`` in
kwm/models/kwm_core/config.py, ``KWMPatchConfig`` in
kwm/models/kwm_patch/config.py, and ``KWMLpConfig`` in
kwm/models/kwm_lp/config.py) are the single source of truth
for every setting, its type and its default. Hydra starts from each dataclass
and merges the YAML and command-line overrides on top, so ``seed=abc``,
``train.batch_size=lots``, ``data.use_cahce=true`` or ``suite.n_goal=5`` all
fail at startup. ``register_schemas()`` must run before Hydra composes, which
is why kwm/train.py and kwm/eval.py call it at import time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from hydra.core.config_store import ConfigStore

LR_SCHEDULES = ("constant", "cosine")               # allowed lr_schedule names for kwm/train.py
ROLLOUT_CONTEXT_MODES = ("closed_loop", "single_frame")  # allowed context_mode values for suite=rollout


@dataclass
class PerfSettings:
    """Hardware and kernel speedups shared by training and evaluation (see docs/performance.md).

    These knobs change only speed, memory, or float rounding—never the model
    architecture, checkpoint layout, or planning protocol. ``"auto"`` picks the
    fastest option supported by the active device (CUDA vs. CPU).
    """

    precision: str = "auto"         # auto (bf16 on Ampere+ CUDA, else fp32) | bf16 | tf32 | fp32
    attention: str = "auto"         # auto (flex on compiled CUDA, else sdpa) | flex | sdpa | explicit
    compile: str = "auto"           # auto (on on CUDA, off on CPU) | on | off
    compile_mode: str = "default"   # default | reduce-overhead | max-autotune | max-autotune-no-cudagraphs


@dataclass
class TrainPerfSettings(PerfSettings):
    """The ``perf:`` block for ``kwm.train``: shared speedups plus optimizer fusion."""

    fused_optimizer: str = "auto"   # auto (fused AdamW on CUDA, unfused on CPU) | on | off


@dataclass
class EvalPerfSettings(PerfSettings):
    """The ``perf:`` block for ``kwm.eval``: shared speedups plus planning batching and rollout caching."""

    rollout_batch_size: Optional[int] = 150  # max candidates per rollout forward pass (null = all at once)
    batch_goals: bool = True                 # pack candidates from multiple goals into one rollout batch
    kv_cache: bool = True                    # cache prefix K/V across rollout steps 1..history and trim final layer to last frame


@dataclass
class TrainSettings:
    """The ``train:`` block of the train config: loop settings shared by every model."""

    epochs: int = 100                  # DINO-WM: 100 epochs
    steps: Optional[int] = None        # stop after this many optimizer steps (smoke tests)
    batch_size: int = 32               # DINO-WM: 32
    num_workers: int = 4               # DataLoader worker processes; 0 = load in the main process
    device: str = "auto"               # auto = cuda if available
    log_every: int = 50                # log window mean/std metrics every N optimizer steps
    tensorboard: bool = True           # mirror logged scalars to <run_dir>/tb/ for TensorBoard
    val_batches: Optional[int] = 50    # validation batches per check, from a fixed seeded shuffle of the val windows; null = all
    val_every_steps: int = 1000        # run mid-epoch validation every N optimizer steps (0 = end of epoch only)
    save_every: int = 10               # write a weights-only epoch_N.pt every N epochs (0 = last.pt only)
    save_every_steps: int = 1000       # atomically refresh checkpoints/last.pt every N optimizer steps (0 = end of epoch only)
    keep_every_steps: int = 10000      # write a weights-only step_N.pt snapshot every N optimizer steps (0 = disabled)
    resume: Optional[str] = None       # path to a run checkpoint (e.g. runs/.../checkpoints/last.pt) to continue

    def __post_init__(self) -> None:
        """Reject invalid loop counts and intervals at construction."""
        if self.epochs < 1:                                            # at least one epoch
            raise ValueError(f"train.epochs must be >= 1; got {self.epochs}")
        if self.steps is not None and self.steps < 1:                  # step budget must be positive when set
            raise ValueError(f"train.steps must be >= 1 or null; got {self.steps}")
        if self.batch_size < 1:                                        # DataLoader batch size must be positive
            raise ValueError(f"train.batch_size must be >= 1; got {self.batch_size}")
        if self.num_workers < 0:                                       # worker count cannot be negative
            raise ValueError(f"train.num_workers must be >= 0; got {self.num_workers}")
        if self.log_every < 1:                                         # modulo by <= 0 would fail or never log
            raise ValueError(f"train.log_every must be >= 1; got {self.log_every}")
        if self.val_batches is not None and self.val_batches < 0:      # negative slice would drop windows from the end
            raise ValueError(f"train.val_batches must be >= 0 or null; got {self.val_batches}")
        if self.val_every_steps < 0:                                   # 0 disables mid-epoch validation
            raise ValueError(f"train.val_every_steps must be >= 0; got {self.val_every_steps}")
        if self.save_every < 0:                                        # 0 disables periodic epoch_N.pt snapshots
            raise ValueError(f"train.save_every must be >= 0; got {self.save_every}")
        if self.save_every_steps < 0:                                  # 0 disables mid-epoch last.pt saves
            raise ValueError(f"train.save_every_steps must be >= 0; got {self.save_every_steps}")
        if self.keep_every_steps < 0:                                  # 0 disables periodic step_N.pt snapshots
            raise ValueError(f"train.keep_every_steps must be >= 0; got {self.keep_every_steps}")


@dataclass
class TrainSchema:
    """Top level of configs/train.yaml after composition."""

    name: str = "default"                                                    # run name: runs/<name>/<time>/
    seed: int = 0                                                            # passed to seed_everything
    data: Any = None                                                         # the data group (configs/data/)
    model: Any = None                                                        # the model group (configs/model/)
    train: TrainSettings = field(default_factory=TrainSettings)              # a fresh TrainSettings per config
    perf: TrainPerfSettings = field(default_factory=TrainPerfSettings)       # hardware and kernel speedups


@dataclass
class EvalSchema:
    """Top level of configs/eval.yaml after composition."""

    name: str = "eval"                                                 # prefix of the results file
    seed: int = 0                                                      # passed to seed_everything
    run: Optional[str] = None                                          # a run folder from kwm.train; its saved model and data configs are used
    checkpoint: str = "last.pt"                                        # which file in <run>/checkpoints/ to load
    results_dir: str = "results"                                       # parent folder holding one subfolder per eval run
    out_stem: Optional[str] = None                                     # set by kwm.eval: results/<name>_<suite>_<time>/ (results.json, config.yaml, suite files)
    device: str = "auto"                                               # cuda if available
    perf: EvalPerfSettings = field(default_factory=EvalPerfSettings)   # hardware, kernel and planning batching speedups
    data: Any = None                                                   # replaced by the run's data config when run= is given
    model: Any = None                                                  # replaced by the run's model config when run= is given
    planner: Any = None                                                # the planner the suite uses
    suite: Any = None                                                  # the suite group (configs/suite/)


@dataclass
class ImageModalityConfig:
    """Shape of the image observation tokens: 14 x 14 DINOv2 ViT-S/14 patches for DINO-WM."""

    n_tokens: int = 196  # 14 x 14 patches: DINO-WM resizes frames to 196 px
    dim: int = 384       # DINOv2 ViT-S/14 feature width


@dataclass
class ModalitiesConfig:
    """Observation modalities available in the dataset (currently image only)."""

    image: ImageModalityConfig = field(default_factory=ImageModalityConfig)


@dataclass
class PushTDataConfig:
    """The ``data`` group for DINO-WM's pusht_noise dataset (configs/data/pusht_dinowm.yaml)."""

    name: str = "pusht"
    root: str = "data/pusht_noise"                                       # folder holding train/ and val/
    use_cache: bool = False                                              # false: decode videos and run DINOv2 on the fly
    cache: str = "data/cache/pusht_dinowm_196"                           # written by `python -m kwm.data.cache`
    n_episodes: Optional[int] = None                                     # only the first N episodes per split (smoke tests)
    modalities: ModalitiesConfig = field(default_factory=ModalitiesConfig)
    action_dim: int = 2                                                  # per env step (pusher delta x, y)
    action_chunk: int = 5                                                # frameskip: env actions per model step
    proprio_dim: int = 4                                                 # agent x, y, vx, vy

    def __post_init__(self) -> None:
        """Reject non-positive episode caps instead of slicing from the end."""
        if self.n_episodes is not None and self.n_episodes < 1:          # negative values would silently drop trailing episodes
            raise ValueError(f"data.n_episodes must be >= 1 or null; got {self.n_episodes}")


@dataclass
class PushTEnvConfig:
    """Push-T simulator settings inside ``suite.env`` (kwm/envs/pusht.py); ``goal_horizon`` is read by the suite."""

    name: str = "pusht"
    render_size: int = 224       # rendered frame side in pixels
    with_velocity: bool = True   # include agent vx, vy in state (7) and proprio (4)
    with_target: bool = True     # draw the fixed green goal T on the board
    goal_horizon: int = 5        # model steps from start to goal (read by the suite, not PushTEnv)


@dataclass
class _BasePlanSuiteConfig:
    """Shared planning-protocol and video settings inherited by both the plan and viz suites."""

    seed: int = 99                                                 # DINO-WM's planning seed
    max_replans: Optional[int] = 4                                 # proposed cap (100 env steps); null = uncapped
    chunks_per_replan: int = 5                                     # model steps executed per MPC replan
    sim_early_stop: bool = False                                   # true: stop CEM early using simulator ground truth
    env: PushTEnvConfig = field(default_factory=PushTEnvConfig)    # simulator + goal horizon settings
    fps: int = 10                                                  # video rate; Push-T control rate (10 Hz = real time)
    scale: int = 2                                                 # enlarge the 224 px frames this many times
    hold_seconds: float = 1.0                                      # hold the last frame so the outcome can be read

    def __post_init__(self) -> None:
        """Reject invalid MPC and media settings at construction."""
        if self.max_replans is not None and self.max_replans < 1:  # 0 replans would execute nothing and leave runner.states None
            raise ValueError(f"suite.max_replans must be >= 1 or null; got {self.max_replans}")
        if self.chunks_per_replan < 1:                             # each replan must execute at least one chunk
            raise ValueError(f"suite.chunks_per_replan must be >= 1; got {self.chunks_per_replan}")
        if self.fps < 1:                                           # video frame rate must be positive
            raise ValueError(f"suite.fps must be >= 1; got {self.fps}")
        if self.scale < 1:                                         # enlargement factor must be positive
            raise ValueError(f"suite.scale must be >= 1; got {self.scale}")
        if self.hold_seconds < 0:                                  # hold duration cannot be negative
            raise ValueError(f"suite.hold_seconds must be >= 0; got {self.hold_seconds}")


@dataclass
class PlanSuiteConfig(_BasePlanSuiteConfig):
    """The ``suite=plan`` group (configs/suite/plan.yaml): DINO-WM's 50-goal Push-T protocol."""

    name: str = "plan"
    n_goals: int = 50                                              # validation goals sampled with seed 99
    modes: list[str] = field(default_factory=lambda: ["open_loop", "mpc"])
    visualize: bool = True                                         # also write each goal's mp4 and PNG (kwm/suites/viz.py)

    def __post_init__(self) -> None:
        """Validate shared plan settings plus ``n_goals``."""
        super().__post_init__()
        if self.n_goals < 1:                                       # must evaluate at least one goal
            raise ValueError(f"suite.n_goals must be >= 1; got {self.n_goals}")


@dataclass
class VizSuiteConfig(_BasePlanSuiteConfig):
    """The ``suite=viz`` group (configs/suite/viz.yaml): plan one Push-T goal and save it as a video."""

    name: str = "viz"
    goal_index: int = 0                                            # which goal (0-49 matches the plan suite)
    modes: list[str] = field(default_factory=lambda: ["open_loop"])

    def __post_init__(self) -> None:
        """Validate shared plan settings plus ``goal_index``."""
        super().__post_init__()
        if self.goal_index < 0:                                    # negative index would sample wrong goal count
            raise ValueError(f"suite.goal_index must be >= 0; got {self.goal_index}")


@dataclass
class DiagnosticsSuiteConfig:
    """The ``suite=diagnostics`` group (configs/suite/diagnostics.yaml): K-WM belief, rollout, collapse and probe diagnostics."""

    name: str = "diagnostics"
    seed: int = 99                                                 # RNG seed for K_0 init, probe fitting, and episode sampling
    n_episodes: int = 16                                           # held-out validation episodes to evaluate (capped at split size)
    max_steps: Optional[int] = None                                # cap closed-loop model steps per episode; null = full episode
    open_loop_horizon: int = 15                                    # open-loop rollout horizon H in model steps
    n_rollout_starts: int = 3                                      # evenly spaced rollout start points per validation episode
    probe_episodes: int = 32                                       # train episodes used to fit pose probes (0 disables all probes)
    probe_ridge: float = 1.0                                       # L2 regularization strength for closed-form pooled ridge probes
    probe_attn_heads: Optional[int] = None                         # cross-attention probe heads (null = match model's decoder/readout n_heads; 0 disables)
    probe_attn_steps: int = 200                                    # AdamW steps to fit the 1-layer cross-attention pose probes
    n_error_maps: int = 4                                          # validation frames drawn in the spatial patch error map PNG
    visualize: bool = True                                         # write diagnostic PNG charts into the suite's output folder

    def __post_init__(self) -> None:
        """Reject invalid diagnostics suite settings at construction."""
        if self.n_episodes < 1:
            raise ValueError(f"suite.n_episodes must be >= 1; got {self.n_episodes}")
        if self.max_steps is not None and self.max_steps < 2:
            raise ValueError(f"suite.max_steps must be >= 2 or None; got {self.max_steps}")
        if self.open_loop_horizon < 1:
            raise ValueError(f"suite.open_loop_horizon must be >= 1; got {self.open_loop_horizon}")
        if self.n_rollout_starts < 1:
            raise ValueError(f"suite.n_rollout_starts must be >= 1; got {self.n_rollout_starts}")
        if self.probe_episodes < 0:
            raise ValueError(f"suite.probe_episodes must be >= 0; got {self.probe_episodes}")
        if self.probe_ridge <= 0.0:
            raise ValueError(f"suite.probe_ridge must be > 0; got {self.probe_ridge}")
        if self.probe_attn_heads is not None and self.probe_attn_heads < 0:
            raise ValueError(f"suite.probe_attn_heads must be >= 0 or None; got {self.probe_attn_heads}")
        if self.probe_attn_steps < 1:
            raise ValueError(f"suite.probe_attn_steps must be >= 1; got {self.probe_attn_steps}")
        if self.n_error_maps < 0:
            raise ValueError(f"suite.n_error_maps must be >= 0; got {self.n_error_maps}")


@dataclass
class RolloutSuiteConfig:
    """The ``suite=rollout`` group (configs/suite/rollout.yaml): model-agnostic open-loop visual-patch rollout eval."""

    name: str = "rollout"
    seed: int = 99                                                 # RNG seed for belief init and shared visual-patch probe fitting
    n_episodes: int = 16                                           # held-out validation episodes to evaluate (capped at split size)
    max_steps: Optional[int] = None                                # cap model steps per episode; null = full episode
    open_loop_horizon: int = 15                                    # open-loop rollout horizon H in model steps
    n_rollout_starts: int = 3                                      # evenly spaced rollout start points per validation episode
    context_mode: str = "closed_loop"                              # closed_loop (predict/correct from frame 0 to s) | single_frame (init at s)
    viz_target_layernorm: bool = True                              # shared visual patch space: True = LayerNorm (matches kwm_patch default), False = raw DINOv2
    probe_episodes: int = 64                                       # train episodes used to fit the shared frozen PatchPoseTransformer
    probe_dim: int = 128                                           # hidden width of PatchPoseTransformer (must be divisible by probe_heads)
    probe_depth: int = 2                                           # number of pre-norm cross-attention decoder layers in PatchPoseTransformer
    probe_heads: int = 4                                           # attention heads per layer in PatchPoseTransformer
    probe_steps: int = 400                                         # AdamW steps to fit PatchPoseTransformer on real train patches
    visualize: bool = True                                         # write the 4-panel rollout.png chart into the suite's output folder

    def __post_init__(self) -> None:
        """Reject invalid rollout suite settings at construction."""
        if self.n_episodes < 1:
            raise ValueError(f"suite.n_episodes must be >= 1; got {self.n_episodes}")
        if self.max_steps is not None and self.max_steps < 2:
            raise ValueError(f"suite.max_steps must be >= 2 or None; got {self.max_steps}")
        if self.open_loop_horizon < 1:
            raise ValueError(f"suite.open_loop_horizon must be >= 1; got {self.open_loop_horizon}")
        if self.n_rollout_starts < 1:
            raise ValueError(f"suite.n_rollout_starts must be >= 1; got {self.n_rollout_starts}")
        if self.context_mode not in ROLLOUT_CONTEXT_MODES:
            raise ValueError(f"suite.context_mode must be one of {ROLLOUT_CONTEXT_MODES}; got {self.context_mode!r}")
        if self.probe_episodes < 1:
            raise ValueError(f"suite.probe_episodes must be >= 1; got {self.probe_episodes}")
        if self.probe_dim < 4:
            raise ValueError(f"suite.probe_dim must be >= 4; got {self.probe_dim}")
        if self.probe_depth < 1:
            raise ValueError(f"suite.probe_depth must be >= 1; got {self.probe_depth}")
        if self.probe_heads < 1:
            raise ValueError(f"suite.probe_heads must be >= 1; got {self.probe_heads}")
        if self.probe_dim % self.probe_heads != 0:
            raise ValueError(f"suite.probe_dim ({self.probe_dim}) must be divisible by suite.probe_heads ({self.probe_heads})")
        if self.probe_steps < 1:
            raise ValueError(f"suite.probe_steps must be >= 1; got {self.probe_steps}")


def register_schemas() -> None:
    """Put the schemas in Hydra's ConfigStore under the names the YAML defaults lists use."""
    cs = ConfigStore.instance()                                                   # Hydra's global registry of in-code configs
    cs.store(name="train_schema", node=TrainSchema)                               # configs/train.yaml
    cs.store(name="eval_schema", node=EvalSchema)                                 # configs/eval.yaml
    # Group schemas: each YAML lists its schema first in `defaults`, so the
    # dataclass holds every key and default, and a typo fails at startup.
    cs.store(group="data", name="pusht_dinowm_schema", node=PushTDataConfig)      # configs/data/pusht_dinowm.yaml
    cs.store(group="suite", name="plan_schema", node=PlanSuiteConfig)             # configs/suite/plan.yaml
    cs.store(group="suite", name="viz_schema", node=VizSuiteConfig)               # configs/suite/viz.yaml
    cs.store(group="suite", name="diagnostics_schema", node=DiagnosticsSuiteConfig)  # configs/suite/diagnostics.yaml
    cs.store(group="suite", name="rollout_schema", node=RolloutSuiteConfig)       # configs/suite/rollout.yaml
    from kwm.models.dino_wm.config import CEMConfig, DinoWMConfig                 # torch-free
    cs.store(group="model", name="dino_wm_schema", node=DinoWMConfig)             # configs/model/dino_wm.yaml
    cs.store(group="planner", name="dino_wm_cem_schema", node=CEMConfig)          # configs/planner/dino_wm_cem.yaml
    from kwm.planning.config import BeliefCEMConfig                               # torch-free
    cs.store(group="planner", name="belief_cem_schema", node=BeliefCEMConfig)     # configs/planner/belief_cem.yaml
    from kwm.models.kwm_patch.config import KWMPatchConfig                        # torch-free
    cs.store(group="model", name="kwm_patch_schema", node=KWMPatchConfig)         # configs/model/kwm_patch.yaml
    from kwm.models.kwm_lp.config import KWMLpConfig                              # torch-free
    cs.store(group="model", name="kwm_lp_schema", node=KWMLpConfig)               # configs/model/kwm_lp.yaml
