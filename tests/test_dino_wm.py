"""Tests for the DINO-WM baseline (kwm/models/dino_wm).

Everything runs on CPU with a tiny model and a stand-in for DINOv2, so no
weights are downloaded.

These tests double as worked examples of the model's shapes and contracts.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from kwm.models.dino_wm import (
    CEMConfig,
    DinoWM,
    DinoWMConfig,
    load_released_checkpoint,
    objective_last,
    plan_cem,
    plan_mpc,
)
from kwm.models.dino_wm.embeddings import ProprioceptiveEmbedding
from kwm.data.pusht import preprocess_frames
from kwm.models.dino_wm.encoder import DinoV2Encoder
from kwm.models.dino_wm.predictor import ViTPredictor, frame_causal_mask

ROOT = Path(__file__).resolve().parents[1]  # repository root

# A DINO-WM small enough to run in milliseconds: 4 patches of 8 dims, 3-dim
# embeddings, so tokens are 8 + 3 + 3 = 14 wide. history and frameskip stay at
# their Push-T values so the shapes of time and actions are realistic.
TINY = dict(n_patches=4, visual_dim=8, action_dim=2, frameskip=5, proprio_dim=4, action_emb_dim=3,
            proprio_emb_dim=3, history=3, depth=2, heads=2, dim_head=4, mlp_dim=16, dropout=0.0)


def tiny_model(seed: int = 0, attention: str = "sdpa", kv_cache: bool = True, **overrides) -> DinoWM:
    """A TINY DinoWM in eval mode, with seeded random weights and no encoder."""
    torch.manual_seed(seed)
    return DinoWM(DinoWMConfig(**{**TINY, **overrides}), load_encoder=False, attention=attention, kv_cache=kv_cache).eval()


def random_obs(model: DinoWM, b: int, t: int) -> dict[str, torch.Tensor]:
    """Random *cached-token* observations: visual (b, t, P, visual_dim), proprio (b, t, proprio_dim)."""
    c = model.cfg
    return {"visual": torch.randn(b, t, c.n_patches, c.visual_dim), "proprio": torch.randn(b, t, c.proprio_dim)}


def random_act(model: DinoWM, b: int, t: int) -> torch.Tensor:
    """Random normalized model actions (b, t, frameskip * action_dim)."""
    return torch.randn(b, t, model.cfg.model_action_dim)


# --------------------------------------------------------------- predictor


def test_mask_is_block_lower_triangular():
    """Each frame sees itself and earlier frames, never later ones."""
    m = frame_causal_mask(n_patches=2, n_frames=3)  # 6 x 6: 2 patches in each of 3 frames
    expected = torch.tensor(
        [[1, 1, 0, 0, 0, 0],
         [1, 1, 0, 0, 0, 0],
         [1, 1, 1, 1, 0, 0],
         [1, 1, 1, 1, 0, 0],
         [1, 1, 1, 1, 1, 1],
         [1, 1, 1, 1, 1, 1]],
        dtype=torch.float,
    )
    assert torch.equal(m, expected)


def test_predictor_is_causal_over_frames():
    """Changing frame 2 must leave the outputs of frames 0 and 1 untouched."""
    torch.manual_seed(0)
    # Eval: no dropout, so outputs are deterministic
    pred = ViTPredictor(num_patches=4, num_frames=3, dim=12, depth=2, heads=2, mlp_dim=16, dim_head=4).eval()
    x = torch.randn(2, 12, 12)                      # (b, 3 frames x 4 patches, dim 12)
    y = pred(x)                                     # reference outputs
    x2 = x.clone()                                  # a copy to perturb
    x2[:, 8:] += torch.randn(2, 4, 12)              # change only frame 2 (a constant shift would vanish in LayerNorm)
    y2 = pred(x2)                                   # outputs after changing frame 2 only
    assert torch.allclose(y[:, :8], y2[:, :8], atol=1e-6), "frames 0 and 1 must not see frame 2"
    assert not torch.allclose(y[:, 8:], y2[:, 8:])  # ...but frame 2's own outputs must change


def test_full_size_predictor_matches_paper_parameter_count():
    """The Push-T-sized predictor has about 19.9M parameters (paper A.9: about 19M), and tokens are 404 wide."""
    # Paper A.9: about 19M parameters for the Push-T predictor (dim 404).
    cfg = DinoWMConfig()
    pred = ViTPredictor(num_patches=cfg.n_patches, num_frames=cfg.history, dim=cfg.token_dim,
                        depth=cfg.depth, heads=cfg.heads, mlp_dim=cfg.mlp_dim, dim_head=cfg.dim_head)
    n = sum(p.numel() for p in pred.parameters())  # total parameter count
    assert cfg.token_dim == 404
    assert 18e6 < n < 21e6, n


def test_embedding_is_per_step_linear():
    """With tubelet_size 1 the Conv1d embedding is x @ W.T + b at every step."""
    emb = ProprioceptiveEmbedding(in_chans=10, emb_dim=10)        # the action-encoder shape
    x = torch.randn(3, 4, 10)                                     # (b, t, in_chans)
    y = emb(x)
    w, b = emb.patch_embed.weight[:, :, 0], emb.patch_embed.bias  # conv weight (10, 10, 1) -> matrix (10, 10)
    assert torch.allclose(y, x @ w.T + b, atol=1e-6)              # the conv is exactly a linear layer per step


# ------------------------------------------------------------------ model


def test_encode_layout():
    """Tokens are [visual | proprio emb | action emb], with the embeddings copied onto every patch."""
    model = tiny_model()
    obs, act = random_obs(model, 2, 3), random_act(model, 2, 3)
    z = model.encode(obs, act)                     # (b, t, P, 14)
    assert z.shape == (2, 3, 4, 8 + 3 + 3)         # visual 8 + proprio emb 3 + action emb 3
    assert torch.equal(z[..., :8], obs["visual"])  # the visual part is the input tokens, untouched
    # proprio and action embeddings are copied onto every patch
    assert torch.allclose(z[:, :, 0, 8:], z[:, :, 3, 8:])
    z_obs, z_act = model.separate_emb(z)           # and splitting gives the parts back
    assert torch.allclose(z_act, model.encode_act(act))
    assert torch.allclose(z_obs["proprio"], model.proprio_encoder(obs["proprio"]))


def test_loss_ignores_action_dims_and_trains_the_right_parts():
    """z_loss equals a hand-computed MSE without the action dims, and reaches all three trained modules."""
    model = tiny_model().train()
    batch = {"obs": random_obs(model, 2, 4), "action": random_act(model, 2, 4)}
    loss, parts = model.loss(batch)  # z_loss and its two parts
    assert torch.isfinite(loss)
    assert torch.equal(loss, parts["z_loss"])

    # Recompute by hand: predict frames 1..3 from 0..2, compare without action dims.
    z = model.encode(batch["obs"], batch["action"])
    # Predict frames 1..3 from 0..2, drop the 3 action dims
    manual = ((model.predict_z(z[:, :3]) - z[:, 1:])[..., :-3] ** 2).mean()
    assert torch.allclose(loss, manual, atol=1e-6)

    loss.backward()                  # gradients should reach all three trained modules
    assert model.predictor.pos_embedding.grad is not None
    assert model.action_encoder.patch_embed.weight.grad is not None
    assert model.proprio_encoder.patch_embed.weight.grad is not None


def test_loss_does_not_depend_on_last_action():
    """The last frame is only a target, so its action cannot affect the loss."""
    model = tiny_model()
    batch = {"obs": random_obs(model, 2, 4), "action": random_act(model, 2, 4)}
    a2 = batch["action"].clone()
    a2[:, -1] += 5.0  # change only the last frame's action
    assert torch.allclose(model.loss(batch)[0], model.loss({**batch, "action": a2})[0])


def test_rollout_matches_interface_steps():
    """DINO-WM's own rollout and init_belief + 5 x predict + decode give the same final frame."""
    model = tiny_model()
    obs_0, act = random_obs(model, 2, 1), random_act(model, 2, 5)
    z_obs, z = model.rollout(obs_0, act)           # DINO-WM's own rollout
    assert z.shape[1] == 6                         # 1 start frame + 4 + 1 final prediction

    belief = model.init_belief(obs_0)              # the same thing through the interface
    for t in range(5):
        belief = model.predict(belief, act[:, t])  # one imagined step per action
    assert belief.n_frames == 3                    # history is capped
    out = model.decode(belief)                     # features of the last imagined frame
    assert torch.allclose(out["visual"], z_obs["visual"][:, -1], atol=1e-5)
    assert torch.allclose(out["proprio"], z_obs["proprio"][:, -1], atol=1e-5)


def test_correct_replaces_last_frame():
    """correct keeps earlier frames and swaps in the real observation for the last one."""
    model = tiny_model()
    # 2 real frames + 1 predicted
    belief = model.predict(model.init_belief(random_obs(model, 2, 2)), random_act(model, 2, 1)[:, 0])
    obs = random_obs(model, 2, 1)
    corrected = model.correct(belief, obs)  # replace the predicted frame with a real one
    assert torch.equal(corrected.z[:, :-1], belief.z[:, :-1])
    assert torch.equal(model.decode(corrected)["visual"], obs["visual"][:, 0])


def test_rejects_wrong_patch_count():
    """Tokens with the wrong number of patches (e.g. 256-patch tokens from 224 px frames) are refused."""
    model = tiny_model()
    obs = random_obs(model, 1, 1)
    obs["visual"] = torch.randn(1, 1, 5, 8)  # 5 patches instead of 4
    with pytest.raises(ValueError, match="patches"):
        model.init_belief(obs)


# ---------------------------------------------------------------- encoder


from .conftest import FakeDino  # noqa: E402


def test_encoder_uses_dino_wm_resize_and_stays_frozen():
    """224 px frames become 196 px (196 patches), pixels lie in [-1, 1], and train() cannot unfreeze it."""
    enc = DinoV2Encoder(backbone=FakeDino())
    assert enc.encoder_image_size == 196 and enc.n_patches == 196
    # Non-square frames, to exercise resize + crop
    frames = torch.randint(0, 256, (2, 240, 320, 3), dtype=torch.uint8)
    images = preprocess_frames(frames)
    assert images.shape == (2, 3, 224, 224)
    assert images.min() >= -1 and images.max() <= 1
    enc.train()                       # try to switch it to training mode...
    assert not enc.backbone.training  # ...it must stay in eval mode
    assert all(not p.requires_grad for p in enc.parameters())
    assert enc(images).shape == (2, 196, 8)


def test_model_encodes_images_with_encoder():
    """Raw images go through the encoder, and the encoder is left out of what gets saved."""
    torch.manual_seed(0)
    cfg = DinoWMConfig(**{**TINY, "n_patches": 196})
    model = DinoWM(cfg, encoder=DinoV2Encoder(backbone=FakeDino())).eval()
    # Images in [-1, 1]
    obs = {"visual": torch.rand(1, 2, 3, 224, 224) * 2 - 1, "proprio": torch.randn(1, 2, 4)}
    assert model.init_belief(obs).z.shape == (1, 2, 196, cfg.token_dim)
    assert not any(k.startswith("encoder.") for k in model.trainable_state_dict())


# --------------------------------------------------------------- planning


def test_objective_last_is_mse_plus_alpha_proprio():
    """Cost = visual MSE (here 1) + alpha * proprio MSE (here 4), on the last frame only."""
    pred = {"visual": torch.zeros(3, 6, 4, 8), "proprio": torch.zeros(3, 6, 3)}
    goal = {"visual": torch.ones(3, 1, 4, 8), "proprio": 2 * torch.ones(3, 1, 3)}
    assert torch.allclose(objective_last(pred, goal, alpha=1.0), torch.full((3,), 1.0 + 4.0))
    assert torch.allclose(objective_last(pred, goal, alpha=0.5), torch.full((3,), 1.0 + 2.0))


def test_cem_finds_actions_that_reach_an_imagined_goal():
    """Make a goal the model can reach, then check CEM lowers the cost and is reproducible with a seed."""
    model = tiny_model()
    obs_0 = random_obs(model, 2, 1)
    true_act = random_act(model, 2, 5)                                # some actions...
    goal_z, _ = model.rollout(obs_0, true_act)                        # ...and the frame they lead to, which becomes the goal
    # A goal "observation" whose encoding equals the imagined final frame.
    # Proprio goes through the (linear) proprio encoder, so invert it.
    w, b = model.proprio_encoder.patch_embed.weight[:, :, 0], model.proprio_encoder.patch_embed.bias
    # Solve W p + b = target for the raw proprio p
    goal_proprio = torch.linalg.lstsq(w, (goal_z["proprio"][:, -1] - b).T).solution.T
    # A one-frame goal observation
    obs_goal = {"visual": goal_z["visual"][:, -1:], "proprio": goal_proprio[:, None]}

    cfg = CEMConfig(num_samples=64, topk=8, opt_steps=6)
    g = torch.Generator().manual_seed(0)
    mu, history = plan_cem(model, obs_0, obs_goal, cfg, generator=g)  # seeded, so the plan is reproducible
    assert mu.shape == (2, 5, 10)
    assert history[-1] < history[0]                                   # the best cost went down

    zero_cost = objective_last(model.rollout(obs_0, torch.zeros_like(mu))[0], model.encode_obs(obs_goal))
    plan_cost = objective_last(model.rollout(obs_0, mu)[0], model.encode_obs(obs_goal))
    assert (plan_cost < zero_cost).all()                              # the plan beats doing nothing

    # Same seed, same plan.
    mu2, _ = plan_cem(model, obs_0, obs_goal, cfg, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(mu, mu2)


def test_cem_early_stop_and_warm_start():
    """A warm start shorter than the horizon is accepted, and early_stop returning True ends after one iteration."""
    model = tiny_model()
    obs = random_obs(model, 1, 1)
    calls = []                                    # records each call of early_stop
    cfg = CEMConfig(num_samples=8, topk=2, opt_steps=5)
    warm = torch.ones(1, 2, 10)                   # a 2-step warm start for a 5-step horizon
    mu, history = plan_cem(model, obs, obs, cfg, init_actions=warm, early_stop=lambda m: calls.append(m.clone()) or True)
    assert len(history) == 1 and len(calls) == 1  # stopped after the first iteration


class ToyEnv:
    """Succeeds for every episode after a fixed number of executions."""

    def __init__(self, model, n, succeed_after):
        """n episodes that all succeed once execute() has been called succeed_after times."""
        self.model, self.n, self.after, self.calls = model, n, succeed_after, 0

    def execute(self, actions):
        """Check the plan shape and count the call; return a random one-frame observation."""
        assert actions.shape[1:] == (5, 10)
        self.calls += 1  # one more execution
        return random_obs(self.model, self.n, 1)

    def success(self):
        """(n,) bool: all True once enough executions have happened."""
        import numpy as np

        return np.full(self.n, self.calls >= self.after)


def test_mpc_stops_on_success_and_respects_cap():
    """MPC stops as soon as everything succeeds, and stops at max_replans otherwise."""
    model = tiny_model()
    cfg = CEMConfig(num_samples=8, topk=2, opt_steps=1)
    obs = random_obs(model, 2, 1)

    env = ToyEnv(model, 2, succeed_after=2)
    out = plan_mpc(model, env, obs, obs, cfg)                 # no cap: runs until success
    assert out["success"].all() and env.calls == 2            # stopped right after the second execution
    assert (out["replans_to_success"] == 2).all()

    env = ToyEnv(model, 2, succeed_after=10)
    out = plan_mpc(model, env, obs, obs, cfg, max_replans=3)  # never succeeds: the cap must stop it
    assert not out["success"].any() and env.calls == 3


# ------------------------------------------------------- checkpoint & config


def test_loads_a_dino_wm_style_pickled_checkpoint(tmp_path):
    """DINO-WM saves whole modules whose classes live in its own `models` package.

    Fake that package, save a checkpoint the way train.py does, remove the
    package again, and check our loader still recovers the weights.
    """
    src = tiny_model(seed=1)
    fake = {name: types.ModuleType(name) for name in ("models", "models.vit", "models.proprio", "models.vqvae")}
    classes = {
        "models.vit": type("ViTPredictor", (ViTPredictor,), {"__module__": "models.vit"}),
        "models.proprio": type("ProprioceptiveEmbedding", (ProprioceptiveEmbedding,), {"__module__": "models.proprio"}),
        "models.vqvae": type("VQVAE", (nn.Module,), {"__module__": "models.vqvae"}),
    }
    for mod, cls in classes.items():                 # put each class into its fake module
        setattr(fake[mod], cls.__name__, cls)
    # Register the fake package so pickle can record "models.vit.ViTPredictor" etc.
    sys.modules.update(fake)
    try:
        # Swap each module's class for the fake-package class, the way a
        # module built inside DINO-WM's repo would look when pickled.
        def recast(module, cls):
            """Change a module's class in place, so pickle records it under the fake package."""
            module.__class__ = cls  # same object and weights, new class name
            return module

        pred = recast(src.predictor, classes["models.vit"])
        act = recast(src.action_encoder, classes["models.proprio"])
        prop = recast(src.proprio_encoder, classes["models.proprio"])
        decoder = classes["models.vqvae"]()
        decoder.conv = nn.Conv2d(3, 3, 1)            # some weights we do not load
        payload = {"epoch": 7, "predictor": pred, "action_encoder": act, "proprio_encoder": prop,
                   "decoder": decoder, "predictor_optimizer": torch.optim.AdamW(pred.parameters())}
        path = tmp_path / "model_latest.pth"
        torch.save(payload, path)                    # pickles whole modules, like DINO-WM's train.py
    finally:
        # Remove the package again: loading must now work without DINO-WM's code.
        for name in fake:
            sys.modules.pop(name, None)

    dst = tiny_model(seed=2)                         # different random weights, so a successful copy is visible
    # Different before loading
    assert not torch.equal(dst.predictor.pos_embedding, src.predictor.pos_embedding)
    assert load_released_checkpoint(dst, path) == 7  # returns the saved epoch
    for a, b in zip(src.state_dict().values(), dst.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_config_builds_the_push_t_model():
    """The composed configs produce DINO-WM's Push-T sizes (196 patches, 404-wide tokens, depth 6, ...)."""
    from hydra import compose, initialize_config_dir

    from kwm.config.schema import register_schemas

    register_schemas()                                           # the dataclass schemas must be registered first
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        composed = compose(config_name="train", overrides=["experiment=dino_wm_pusht", "model.load_encoder=false"])
    model = DinoWM.from_config(OmegaConf.to_container(composed.model, resolve=True))
    c = model.cfg
    assert model.encoder is None                                 # load_encoder=false now comes from the config itself
    assert (c.n_patches, c.history, c.frameskip, c.model_action_dim, c.proprio_dim, c.token_dim) == (196, 3, 5, 10, 4, 404)
    assert (c.depth, c.heads, c.mlp_dim, c.dropout) == (6, 16, 2048, 0.1)


def test_from_config_rejects_unknown_keys():
    """from_config checks keys against DinoWMConfig: a key the model does not have is an error."""
    with pytest.raises(Exception, match="dpeth"):                # a typo is an error, not silently dropped
        DinoWM.from_config({**TINY, "load_encoder": False, "dpeth": 4})


def test_checkpoint_with_objects_built_from_arguments(tmp_path):
    """The real checkpoint also pickles non-module objects (accelerate enums and the like)
    that unpickle by calling their class with arguments. Those must not break loading."""
    import enum

    src = tiny_model(seed=1)
    fake = {name: types.ModuleType(name) for name in ("accelerate", "accelerate.utils", "models", "models.misc")}

    class DistributedType(str, enum.Enum):
        """Like accelerate's enum: pickled as "call DistributedType('NO')"."""
        NO = "NO"

    class WithArgs:
        """An object pickled as "call WithArgs(a, b), then set state {'extra': 3}"."""
        def __init__(self, a, b):
            """Store two values."""
            self.a, self.b = a, b

        def __reduce__(self):
            """Tell pickle: rebuild as WithArgs(a, b) and then set this state dict."""
            return (type(self), (self.a, self.b), {"extra": 3})

    class WithNewArgsEx:
        """An object pickled as "call __new__(cls, size=...)" with keyword-only arguments."""
        def __new__(cls, *, size):
            """Build the object from a keyword-only size."""
            obj = super().__new__(cls)
            obj.size = size
            return obj

        def __getnewargs_ex__(self):
            """Tell pickle which (args, kwargs) to pass to __new__ when loading."""
            return (), {"size": self.size}

    for cls, mod in ((DistributedType, "accelerate.utils"), (WithArgs, "models.misc"), (WithNewArgsEx, "models.misc")):
        # Make pickle record e.g. accelerate.utils.DistributedType
        cls.__module__, cls.__qualname__ = mod, cls.__name__
        if "__new__" in vars(cls):               # pickle also looks up __new__ by name
            fn = getattr(vars(cls)["__new__"], "__func__", vars(cls)["__new__"])
            fn.__module__, fn.__qualname__ = mod, f"{cls.__name__}.__new__"
        setattr(fake[mod], cls.__name__, cls)
    sys.modules.update(fake)                     # so pickle can find the classes while saving
    try:
        src.predictor.dist = DistributedType.NO  # a plain attribute on a saved module
        payload = {"epoch": 3, "predictor": src.predictor, "action_encoder": src.action_encoder,
                   "proprio_encoder": src.proprio_encoder, "accelerator": DistributedType.NO,
                   "misc": [WithArgs(1, torch.zeros(2)), WithNewArgsEx(size=4)]}
        path = tmp_path / "model_latest.pth"
        torch.save(payload, path)                # pickled with the fake classes, like the real checkpoint
    finally:
        for name in fake:
            sys.modules.pop(name, None)
        del src.predictor.dist                   # leave src as it was

    dst = tiny_model(seed=2)
    assert load_released_checkpoint(dst, path) == 3
    for a, b in zip(src.state_dict().values(), dst.state_dict().values(), strict=True):
        assert torch.equal(a, b)


# ------------------------------------------------------------ performance


@pytest.mark.parametrize("batch_size", [1, 7, 64, 100, None])
@pytest.mark.parametrize("batch_goals", [False, True])
def test_chunked_and_batched_cem_gives_the_same_plan(batch_size, batch_goals):
    """Scoring candidates in chunks or across goals only changes memory/speed: same costs, same plan."""
    model = tiny_model()
    obs_0, obs_goal = random_obs(model, 2, 1), random_obs(model, 2, 1)
    cfg = CEMConfig(num_samples=64, topk=8, opt_steps=3)
    mu, hist = plan_cem(model, obs_0, obs_goal, cfg, generator=torch.Generator().manual_seed(0),
                        rollout_batch_size=None, batch_goals=False)
    mu_b, hist_b = plan_cem(model, obs_0, obs_goal, cfg, generator=torch.Generator().manual_seed(0),
                            rollout_batch_size=batch_size, batch_goals=batch_goals)
    assert torch.allclose(mu, mu_b, atol=1e-6) and np.allclose(hist, hist_b, atol=1e-6)


@pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")
@pytest.mark.parametrize("backend", ["sdpa", "flex"])
def test_attention_backends_match_explicit_and_load_the_same_weights(backend):
    """sdpa and flex give the same outputs from the same state dict across 1, 2 and 3 frames."""
    # dim_head=16 exercises the real FlexAttention kernel (dim_head < 16 falls back to SDPA).
    plain = tiny_model(seed=3, attention="explicit", dim_head=16)
    fast = tiny_model(seed=4, attention=backend, dim_head=16)
    fast.load_state_dict(plain.state_dict(), strict=True)  # no new parameters or buffers
    obs, act = random_obs(plain, 3, 1), random_act(plain, 3, 5)
    with torch.no_grad():                                  # FlexAttention on CPU supports inference only
        a, _ = plain.rollout(obs, act)
        b, _ = fast.rollout(obs, act)
        for k in a:
            assert torch.allclose(a[k], b[k], atol=1e-5, rtol=1e-4), k
        # Check 1-frame (unmasked FlashAttention fast path), 2-frame, and 3-frame histories.
        for n_frames in (1, 2, 3):
            z = torch.randn(2, n_frames * plain.cfg.n_patches, plain.cfg.token_dim)
            assert torch.allclose(plain.predictor(z), fast.predictor(z), atol=1e-5, rtol=1e-4)
    # With dropout > 0 or CPU gradients, flex cleanly falls back to SDPA instead of raising.
    train_flex = tiny_model(seed=5, attention="flex", dim_head=16, dropout=0.1).train()
    z = torch.randn(2, 3 * train_flex.cfg.n_patches, train_flex.cfg.token_dim)
    out = train_flex.predictor(z)
    assert torch.isfinite(out).all()
    out.sum().backward()


@pytest.mark.parametrize("backend", ["explicit", "sdpa", "flex"])
@pytest.mark.parametrize("n_start", [1, 2, 3])
def test_rollout_kv_cache_and_last_layer_trim_match_uncached(backend, n_start):
    """Prefix KV caching + last-layer query trimming produce identical rollouts across all backends and start lengths."""
    ref = tiny_model(seed=10, attention=backend, kv_cache=False, dim_head=16)
    fast = tiny_model(seed=11, attention=backend, kv_cache=True, dim_head=16)
    fast.load_state_dict(ref.state_dict(), strict=True)
    obs = random_obs(ref, 2, n_start)
    act = random_act(ref, 2, n_start + 5)                  # 6 steps -> covers both prefix KV steps and sliding steps
    with torch.inference_mode():
        z_obs_ref, z_ref = ref.rollout(obs, act)
        z_obs_fast, z_fast = fast.rollout(obs, act)
        for k in z_obs_ref:
            assert torch.allclose(z_obs_ref[k], z_obs_fast[k], atol=1e-5, rtol=1e-4), k
        assert torch.allclose(z_ref, z_fast, atol=1e-5, rtol=1e-4)
        # Also verify forward_last directly matches the last frame of full forward.
        z_in = torch.randn(2, 3 * ref.cfg.n_patches, ref.cfg.token_dim)
        full = ref.predictor(z_in)[:, -ref.cfg.n_patches :]
        trimmed = fast.predictor.forward_last(z_in)
        assert torch.allclose(full, trimmed, atol=1e-5, rtol=1e-4)


def test_inplace_compile_preserves_state_dict_and_matches_eager():
    """compile_transformer() keeps checkpoint keys free of _orig_mod and matches eager outputs with KV cache."""
    eager = tiny_model(seed=6, attention="sdpa", kv_cache=False, dim_head=16)
    compiled = tiny_model(seed=7, attention="sdpa", kv_cache=True, dim_head=16)
    compiled.load_state_dict(eager.state_dict(), strict=True)
    compiled.predictor.compile_transformer(mode="default")
    # State dict keys stay identical to the uncompiled model, so checkpoints remain portable.
    assert list(compiled.state_dict()) == list(eager.state_dict())
    assert list(compiled.trainable_state_dict()) == list(eager.trainable_state_dict())
    rebuilt = tiny_model(seed=8, attention="sdpa", dim_head=16)
    rebuilt.load_state_dict(compiled.state_dict(), strict=True)
    obs, act = random_obs(eager, 2, 1), random_act(eager, 2, 5)
    with torch.inference_mode():
        a, _ = eager.rollout(obs, act)
        b, _ = compiled.rollout(obs, act)
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5, rtol=1e-4), k


def test_xformers_warnings_are_silenced_only_around_the_hub_load(monkeypatch):
    """Only DINOv2's "xFormers is not available" warning is hidden; other warnings still show."""
    import warnings

    def fake_load(repo, name):
        """Stand-in for torch.hub.load that emits one xFormers warning and one other warning."""
        warnings.warn("xFormers is not available (SwiGLU)", UserWarning, stacklevel=2)
        warnings.warn("something else", UserWarning, stacklevel=2)
        return FakeDino()

    monkeypatch.setattr(torch.hub, "load", fake_load)  # no download
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")                # record every warning, even repeats
        DinoV2Encoder()                                # calls the fake torch.hub.load
    assert [str(w.message) for w in caught] == ["something else"]


@pytest.mark.parametrize("bad", [
    {"topk": 1},
    {"num_samples": 4, "topk": 8},
    {"horizon": 0},
    {"opt_steps": 0},
    {"var_scale": 0.0},
])
def test_cem_config_rejects_invalid_settings(bad):
    """Invalid CEM counts (e.g. topk=1 which makes unbiased std NaN) fail at construction."""
    with pytest.raises(ValueError):
        CEMConfig(**bad)


def test_cem_does_not_mutate_init_actions_and_rejects_overlong():
    """Full-horizon warm starts are copied rather than mutated in place; longer ones raise."""
    model = tiny_model()
    obs = random_obs(model, 2, 1)
    cfg = CEMConfig(num_samples=8, topk=2, opt_steps=2)
    warm = torch.ones(2, 5, 10)
    before = warm.clone()
    plan_cem(model, obs, obs, cfg, init_actions=warm, generator=torch.Generator().manual_seed(0))
    assert torch.equal(warm, before)
    with pytest.raises(ValueError, match="more than horizon"):
        plan_cem(model, obs, obs, cfg, init_actions=torch.ones(2, 6, 10))
    with pytest.raises(ValueError, match="rollout_batch_size"):
        plan_cem(model, obs, obs, cfg, rollout_batch_size=0)


def test_cem_encodes_start_image_once():
    """With raw images, plan_cem runs the frozen encoder once for obs_0 and once for obs_goal, not per chunk/iter."""
    torch.manual_seed(0)
    base_enc = DinoV2Encoder(backbone=FakeDino())
    calls = 0

    class CountingEncoder(nn.Module):
        def forward(self, images):
            nonlocal calls
            calls += 1
            return base_enc(images)

    cfg_m = DinoWMConfig(**{**TINY, "n_patches": 196})
    model = DinoWM(cfg_m, encoder=CountingEncoder()).eval()
    obs_0 = {"visual": torch.rand(2, 1, 3, 224, 224) * 2 - 1, "proprio": torch.randn(2, 1, 4)}
    obs_g = {"visual": torch.rand(2, 1, 3, 224, 224) * 2 - 1, "proprio": torch.randn(2, 1, 4)}
    cem = CEMConfig(num_samples=12, topk=3, opt_steps=3)  # 3 iters x 2 goals x 12 samples = 72 rollouts
    mu_img, hist_img = plan_cem(model, obs_0, obs_g, cem, generator=torch.Generator().manual_seed(0),
                                rollout_batch_size=4)
    assert calls == 2  # once for obs_0, once for obs_goal

    # Matches planning directly from pre-encoded tokens.
    tok_0 = {"visual": base_enc(obs_0["visual"][:, 0])[:, None], "proprio": obs_0["proprio"]}
    tok_g = {"visual": base_enc(obs_g["visual"][:, 0])[:, None], "proprio": obs_g["proprio"]}
    mu_tok, hist_tok = plan_cem(model, tok_0, tok_g, cem, generator=torch.Generator().manual_seed(0),
                                rollout_batch_size=4)
    assert torch.allclose(mu_img, mu_tok, atol=1e-6) and np.allclose(hist_img, hist_tok, atol=1e-6)


def test_dino_wm_belief_batch_helpers_and_decode_patch_idx():
    """DinoWMBelief supports len/expand_one/select and DinoWM.decode supports 1D and 2D patch_idx."""
    model = tiny_model()
    obs = random_obs(model, 3, 1)
    belief = model.init_belief(obs)
    assert len(belief) == 3

    # expand_one returns a zero-copy batch of n copies of one goal; select gathers arbitrary indices.
    exp = belief.expand_one(1, 4)
    assert len(exp) == 4 and torch.equal(exp.z[0], belief.z[1]) and torch.equal(exp.z[3], belief.z[1])
    sel = belief.select(torch.tensor([2, 0, 2]))
    assert len(sel) == 3 and torch.equal(sel.z[0], belief.z[2]) and torch.equal(sel.z[1], belief.z[0])

    full = model.decode(belief)
    idx_1d = torch.tensor([0, 3, 1])
    sub_1d = model.decode(belief, patch_idx=idx_1d)
    assert torch.equal(sub_1d["visual"], full["visual"][:, idx_1d])
    assert torch.equal(sub_1d["proprio"], full["proprio"])

    idx_2d = torch.tensor([[0, 2], [3, 1], [1, 1]])
    sub_2d = model.decode(belief, patch_idx=idx_2d)
    expected = torch.stack([full["visual"][b, idx_2d[b]] for b in range(3)], dim=0)
    assert torch.equal(sub_2d["visual"], expected)
    assert torch.equal(sub_2d["proprio"], full["proprio"])

    with pytest.raises(ValueError, match="batch size"):
        model.decode(belief, patch_idx=torch.zeros(2, 2, dtype=torch.long))
    with pytest.raises(ValueError, match="patch_idx"):
        model.decode(belief, patch_idx=torch.zeros(3, 2, 1, dtype=torch.long))
