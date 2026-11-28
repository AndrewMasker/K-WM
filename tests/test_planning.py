import torch

from kwm.planning.costs import Goal
from kwm.registry import PLANNERS, build


def _goal(model):
    m = model.cfg.modalities["image"]
    return Goal(tokens=model.target({"image": torch.randn(1, m.n_tokens, m.dim)}),
                proprio=torch.randn(1, model.cfg.proprio_dim))


def test_cem_plan_shape_and_bounds(model, typed):
    model.eval()
    planner = build(PLANNERS, typed["planner"])
    c = typed["planner"]
    m = model.cfg.modalities["image"]
    belief = model.init_belief({"image": torch.randn(1, m.n_tokens, m.dim)})
    plan = planner.plan(model, belief, _goal(model), generator=torch.Generator().manual_seed(0))
    assert plan.shape == (c.horizon, model.cfg.action_chunk, model.cfg.action_dim)
    assert plan.min() >= c.action_low and plan.max() <= c.action_high
    plan2 = planner.plan(model, belief, _goal(model), prev_plan=plan)
    assert plan2.shape == plan.shape


def test_cem_common_random_numbers(model, typed):
    """Same generator seed gives the same plan, so score differences come from actions alone."""
    model.eval()
    planner = build(PLANNERS, typed["planner"])
    m = model.cfg.modalities["image"]
    belief = model.init_belief({"image": torch.randn(1, m.n_tokens, m.dim)})
    goal = _goal(model)
    a = planner.plan(model, belief, goal, generator=torch.Generator().manual_seed(1))
    b = planner.plan(model, belief, goal, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(a, b)


def test_cost_per_candidate(model, typed):
    planner = build(PLANNERS, typed["planner"])
    m = model.cfg.modalities["image"]
    belief = model.init_belief({"image": torch.randn(3, m.n_tokens, m.dim)})
    goal = _goal(model)
    planner.cost.reset(goal)
    assert planner.cost(model, belief, goal).shape == (3,)
