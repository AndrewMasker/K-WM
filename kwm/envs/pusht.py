"""The Push-T simulator, exactly as DINO-WM uses it.

Ported from gaoyuezhou/dino_wm@0a9492f, env/pusht/pusht_env.py and
env/pusht/pusht_wrapper.py (MIT licence, see
kwm/models/dino_wm/LICENSE_DINO_WM). That file in turn adapts the Push-T
environment of Diffusion Policy / Implicit Behaviour Cloning.

Why a straight port and not a rewrite: the released DINO-WM checkpoint was
trained on frames rendered by this exact code, and success is judged on this
exact physics. Drawing colours, line widths, the 512 -> 224 resize and the PD
controller all have to match, or the checkpoint sees images it never saw in
training. So the drawing and physics code below is unchanged; only parts DINO-WM
never uses for Push-T are dropped:
- shapes other than the T (the dataset is all T),
- the coverage reward (it needs shapely and is not part of DINO-WM's success test),
- keypoint observations, teleoperation and the human-render window,
- the gym base class (nothing here needs gym).

The world
---------
A 512 x 512 board. State is 7 numbers::

    [agent x, agent y, T x, T y, T angle, agent vx, agent vy]

The agent is a kinematic disc driven by a PD controller towards a target
point. An action is a *relative* target: action * 100 is added to the agent's
position (``relative=True, action_scale=100``). One env step runs 10 physics
steps at 100 Hz, so the controller runs at 10 Hz. The green T is the fixed goal
region drawn on the board; DINO-WM's goals are *images* of a T somewhere else,
not this region.
"""

from __future__ import annotations

import os
from typing import Sequence, Tuple

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import cv2  # noqa: E402
import pygame  # noqa: E402
import pymunk  # noqa: E402
import pymunk.pygame_util  # noqa: E402
from pymunk.space_debug_draw_options import SpaceDebugColor  # noqa: E402
from pymunk.vec2d import Vec2d  # noqa: E402

positive_y_is_up: bool = False  # pygame's y axis points down, and so does the simulation


def to_pygame(p: Tuple[float, float], surface: pygame.Surface) -> Tuple[int, int]:
    if positive_y_is_up:
        return round(p[0]), surface.get_height() - round(p[1])
    return round(p[0]), round(p[1])


def light_color(color: SpaceDebugColor) -> SpaceDebugColor:
    color = np.minimum(1.2 * np.float32([color.r, color.g, color.b, color.a]), np.float32([255]))
    return SpaceDebugColor(r=color[0], g=color[1], b=color[2], a=color[3])


class DrawOptions(pymunk.SpaceDebugDrawOptions):
    """Draws a pymunk space on a pygame surface. Unchanged from DINO-WM."""

    def __init__(self, surface: pygame.Surface) -> None:
        self.surface = surface
        super().__init__()

    def draw_circle(self, pos: Vec2d, angle: float, radius: float, outline_color: SpaceDebugColor, fill_color: SpaceDebugColor) -> None:
        p = to_pygame(pos, self.surface)
        pygame.draw.circle(self.surface, fill_color.as_int(), p, round(radius), 0)
        pygame.draw.circle(self.surface, light_color(fill_color).as_int(), p, round(radius - 4), 0)

    def draw_segment(self, a: Vec2d, b: Vec2d, color: SpaceDebugColor) -> None:
        p1 = to_pygame(a, self.surface)
        p2 = to_pygame(b, self.surface)
        pygame.draw.aalines(self.surface, color.as_int(), False, [p1, p2])

    def draw_fat_segment(self, a, b, radius: float, outline_color: SpaceDebugColor, fill_color: SpaceDebugColor) -> None:
        p1 = to_pygame(a, self.surface)
        p2 = to_pygame(b, self.surface)
        r = round(max(1, radius * 2))
        pygame.draw.lines(self.surface, fill_color.as_int(), False, [p1, p2], r)
        if r > 2:
            orthog = [abs(p2[1] - p1[1]), abs(p2[0] - p1[0])]
            if orthog[0] == 0 and orthog[1] == 0:
                return
            scale = radius / (orthog[0] * orthog[0] + orthog[1] * orthog[1]) ** 0.5
            orthog[0] = round(orthog[0] * scale)
            orthog[1] = round(orthog[1] * scale)
            points = [
                (p1[0] - orthog[0], p1[1] - orthog[1]),
                (p1[0] + orthog[0], p1[1] + orthog[1]),
                (p2[0] + orthog[0], p2[1] + orthog[1]),
                (p2[0] - orthog[0], p2[1] - orthog[1]),
            ]
            pygame.draw.polygon(self.surface, fill_color.as_int(), points)
            pygame.draw.circle(self.surface, fill_color.as_int(), (round(p1[0]), round(p1[1])), round(radius))
            pygame.draw.circle(self.surface, fill_color.as_int(), (round(p2[0]), round(p2[1])), round(radius))

    def draw_polygon(self, verts: Sequence[Tuple[float, float]], radius: float, outline_color: SpaceDebugColor, fill_color: SpaceDebugColor) -> None:
        ps = [to_pygame(v, self.surface) for v in verts]
        ps += [ps[0]]
        radius = 2
        pygame.draw.polygon(self.surface, light_color(fill_color).as_int(), ps)
        if radius > 0:
            for i in range(len(verts)):
                a = verts[i]
                b = verts[(i + 1) % len(verts)]
                self.draw_fat_segment(a, b, radius, fill_color, fill_color)

    def draw_dot(self, size: float, pos: Tuple[float, float], color: SpaceDebugColor) -> None:
        p = to_pygame(pos, self.surface)
        pygame.draw.circle(self.surface, color.as_int(), p, round(size), 0)


class PushTEnv:
    """One Push-T board. Defaults are DINO-WM's: with_velocity and with_target on, 224 px frames."""

    sim_hz = 100
    control_hz = 10  # metadata["video.frames_per_second"] in the original
    window_size = 512

    def __init__(self, render_size: int = 224, relative: bool = True, action_scale: float = 100,
                 with_velocity: bool = True, with_target: bool = True, shape: str = "T"):
        if shape != "T":
            raise ValueError("only the T shape is ported; DINO-WM's Push-T data is all T")
        self.render_size = render_size
        self.k_p, self.k_v = 100, 20  # PD gains
        self.relative = relative
        self.action_scale = action_scale
        self.with_velocity = with_velocity
        self.with_target = with_target
        self.shape = shape
        self.reset_to_state = None
        self.latest_action = None
        self.seed()

    # ------------------------------------------------------------- episodes
    def seed(self, seed: int | None = None) -> None:
        if seed is None:
            seed = np.random.randint(0, 25536)
        self._seed = seed
        self.random_state = np.random.RandomState(seed)

    def reset(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Reset to ``reset_to_state`` (or a random state). Returns (obs, state)."""
        self._setup()
        state = self.reset_to_state
        if state is None:
            rs = self.random_state
            state = [rs.randint(50, 450), rs.randint(50, 450), rs.randint(100, 400), rs.randint(100, 400),
                     rs.randn() * 2 * np.pi - np.pi]
            if self.with_velocity:
                state += [0, 0]
            state = np.array(state)
        self._set_state(state)
        state = self._get_obs()
        return self._observation(state), state

    def prepare(self, seed: int, init_state: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Reset to a given state (pusht_wrapper.py: prepare)."""
        self.seed(seed)
        self.reset_to_state = init_state
        return self.reset()

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """One control step (10 physics steps). Returns (obs, state).

        ``action`` is in dataset units: the env multiplies it by 100, and with
        ``relative`` it is an offset from the agent's current position.
        """
        dt = 1.0 / self.sim_hz
        n_steps = self.sim_hz // self.control_hz
        if action is not None:
            action = np.array(action) * self.action_scale
            if self.relative:
                action = self.agent.position + action
            self.latest_action = action
            for _ in range(n_steps):
                acceleration = self.k_p * (action - self.agent.position) + self.k_v * (Vec2d(0, 0) - self.agent.velocity)
                self.agent.velocity += acceleration * dt
                self.space.step(dt)
        state = self._get_obs()
        return self._observation(state), state

    def rollout(self, seed: int, init_state: np.ndarray, actions: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Reset to init_state and run actions (T, 2). Returns obs with T + 1 frames and states (T + 1, 7)."""
        obs, state = self.prepare(seed, init_state)
        obses, states = [obs], [state]
        for a in actions:
            obs, state = self.step(a)
            obses.append(obs)
            states.append(state)
        return {k: np.stack([o[k] for o in obses]) for k in obses[0]}, np.stack(states)

    @staticmethod
    def eval_state(goal_state: np.ndarray, cur_state: np.ndarray) -> dict[str, float | bool]:
        """DINO-WM's success test (pusht_wrapper.py:57-71).

        Success: the norm over (agent x, agent y, T x, T y) is below 20, and the
        T's angle is within pi / 9. The agent's position counts, so a goal image
        also fixes where the pusher has to end up. ``state_dist`` is the norm
        over all 7 state numbers, velocities included.
        """
        pos_diff = np.linalg.norm(goal_state[:4] - cur_state[:4])
        angle_diff = np.abs(goal_state[4] - cur_state[4])
        angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)
        return {
            "success": bool(pos_diff < 20 and angle_diff < np.pi / 9),
            "state_dist": float(np.linalg.norm(goal_state - cur_state)),
        }

    # ------------------------------------------------------------ internals
    def _observation(self, state: np.ndarray) -> dict[str, np.ndarray]:
        proprio = state[:2]
        if self.with_velocity:
            proprio = np.concatenate((proprio, state[5:]))
        return {"visual": self._render_frame(), "proprio": proprio}

    def _get_obs(self) -> np.ndarray:
        obs = tuple(self.agent.position) + tuple(self.block.position) + (self.block.angle % (2 * np.pi),)
        if self.with_velocity:
            obs += tuple(self.agent.velocity)
        return np.array(obs).astype(np.float32)

    def _get_goal_pose_body(self, pose: np.ndarray) -> pymunk.Body:
        body = pymunk.Body(1, pymunk.moment_for_box(1, (50, 100)))
        body.position = pose[:2].tolist()
        body.angle = pose[2]
        return body

    def _render_frame(self) -> np.ndarray:
        """Draw the board at 512 px and resize to render_size (224). Returns (H, W, 3) uint8."""
        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        self.screen = canvas
        draw_options = DrawOptions(canvas)

        goal_body = self._get_goal_pose_body(self.goal_pose)
        for shape in self.block.shapes:
            goal_points = [pymunk.pygame_util.to_pygame(goal_body.local_to_world(v), draw_options.surface)
                           for v in shape.get_vertices()]
            goal_points += [goal_points[0]]
            pygame.draw.polygon(canvas, self.goal_color, goal_points)

        self.space.debug_draw(draw_options)
        img = np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))
        return cv2.resize(img, (self.render_size, self.render_size))

    def _set_state(self, state) -> None:
        if isinstance(state, np.ndarray):
            state = state.tolist()
        self.agent.velocity = tuple(state[5:]) if self.with_velocity else (0, 0)
        self.agent.position = state[:2]
        # Angle first, then position: setting the angle rotates about the centre
        # of gravity, which is not the body origin for the T (legacy=False path).
        self.block.angle = state[4]
        self.block.position = state[2:4]
        self.space.step(1.0 / self.sim_hz)  # let the new state take effect

    def _setup(self) -> None:
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0
        self.space.add(
            self._add_segment((5, 506), (5, 5), 2),
            self._add_segment((5, 5), (506, 5), 2),
            self._add_segment((506, 5), (506, 506), 2),
            self._add_segment((5, 506), (506, 506), 2),
        )
        self.agent = self._add_circle((256, 400), 15)
        self.block = self._add_tee((256, 300), 0)
        self.goal_color = pygame.Color("LightGreen") if self.with_target else pygame.Color("White")
        self.goal_pose = np.array([256, 256, np.pi / 4])

    def _add_segment(self, a, b, radius) -> pymunk.Segment:
        shape = pymunk.Segment(self.space.static_body, a, b, radius)
        shape.color = pygame.Color("LightGray")
        return shape

    def _add_circle(self, position, radius) -> pymunk.Body:
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = position
        body.friction = 1
        shape = pymunk.Circle(body, radius)
        shape.color = pygame.Color("RoyalBlue")
        self.space.add(body, shape)
        return body

    def _add_tee(self, position, angle, color: str = "LightSlateGray") -> pymunk.Body:
        # DINO-WM passes scale=40 but add_tee overrides it to 30, so the T is 120 px wide.
        # The second inertia term reuses vertices1, as in the original; kept for identical physics.
        scale, mass, length = 30, 1, 4
        vertices1 = [(-length * scale / 2, scale), (length * scale / 2, scale), (length * scale / 2, 0), (-length * scale / 2, 0)]
        vertices2 = [(-scale / 2, scale), (-scale / 2, length * scale), (scale / 2, length * scale), (scale / 2, scale)]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        for s in (shape1, shape2):
            s.color = pygame.Color(color)
            s.filter = pymunk.ShapeFilter(mask=pymunk.ShapeFilter.ALL_MASKS())
        body.center_of_gravity = (shape1.center_of_gravity + shape2.center_of_gravity) / 2
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2)
        return body
