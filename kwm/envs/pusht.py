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

Units, which trip people up
---------------------------
- Board coordinates are pixels on the 512 x 512 board (y points down).
- An action passed to ``step`` is in *dataset units*: pixels / 100. So an
  action of (0.05, 0.3) asks the pusher to move 5 px right and 30 px down
  from where it is. The dataset's ``rel_actions.pth`` stores pixels; the
  loader divides by 100 (kwm/data/datasets.py).
- The model never sees these units directly: it sees z-scored actions and
  proprio (PUSHT_STATS in kwm/models/dino_wm/model.py). The plan suite
  converts between the two (kwm/suites/suites.py: denormalize_actions,
  model_obs).
- Rendered frames are 224 x 224 x 3 uint8, drawn at 512 px and resized.

One step, end to end::

    action (2,) dataset units
      -> target = agent position + 100 * action        (relative control)
      -> 10 x [PD controller sets agent velocity, pymunk advances 0.01 s]
      -> state (7,) and obs {"visual": (224, 224, 3) uint8, "proprio": (4,)}

For K-WM: the env is shared by both methods, so nothing here changes for
K-WM. It matters for K-WM in two ways: the success test in ``eval_state``
is the metric of the DINO-WM comparison, and ``proprio`` is the measured
agent state that L_prop is trained against.
"""

from __future__ import annotations

import os
from typing import Sequence, Tuple

import numpy as np

# Silence pygame's banner; must be set before pygame is imported
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import cv2                                                   # noqa: E402
import pygame                                                # noqa: E402
import pymunk                                                # noqa: E402
import pymunk.pygame_util                                    # noqa: E402
from pymunk.space_debug_draw_options import SpaceDebugColor  # noqa: E402
from pymunk.vec2d import Vec2d                               # noqa: E402

positive_y_is_up: bool = False                               # pygame's y axis points down, and so does the simulation


def to_pygame(p: Tuple[float, float], surface: pygame.Surface) -> Tuple[int, int]:
    """Physics coordinates -> integer pixel coordinates on ``surface`` (no flip, since y already points down)."""
    if positive_y_is_up:  # never true here; kept from pymunk's helper
        return round(p[0]), surface.get_height() - round(p[1])
    return round(p[0]), round(p[1])


def light_color(color: SpaceDebugColor) -> SpaceDebugColor:
    """A 20% lighter version of ``color`` (capped at 255), used for fill highlights."""
    # Scale every channel by 1.2, clip at 255
    color = np.minimum(1.2 * np.float32([color.r, color.g, color.b, color.a]), np.float32([255]))
    return SpaceDebugColor(r=color[0], g=color[1], b=color[2], a=color[3])


class DrawOptions(pymunk.SpaceDebugDrawOptions):
    """Draws a pymunk space on a pygame surface. Unchanged from DINO-WM.

    pymunk calls these methods from ``space.debug_draw(options)``, once per
    shape. Every pixel of the rendered frame comes from here, which is why
    the drawing code (colours, line widths, the radius-4 highlight on the
    agent) is kept byte-for-byte: the checkpoint was trained on these images.
    """

    def __init__(self, surface: pygame.Surface) -> None:
        """Args: surface, the pygame canvas every draw_* call paints on."""
        self.surface = surface
        super().__init__()  # pymunk's own option setup (which flags to draw)

    def draw_circle(self, pos: Vec2d, angle: float, radius: float, outline_color: SpaceDebugColor, fill_color: SpaceDebugColor) -> None:
        """The agent: a filled disc with a lighter disc 4 px smaller on top."""
        p = to_pygame(pos, self.surface)
        # Outer disc, width 0 = filled
        pygame.draw.circle(self.surface, fill_color.as_int(), p, round(radius), 0)
        # Lighter inner disc
        pygame.draw.circle(self.surface, light_color(fill_color).as_int(), p, round(radius - 4), 0)

    def draw_segment(self, a: Vec2d, b: Vec2d, color: SpaceDebugColor) -> None:
        """A thin anti-aliased line from a to b (pymunk calls this for zero-radius segments)."""
        p1 = to_pygame(a, self.surface)
        p2 = to_pygame(b, self.surface)
        # False = do not close into a polygon
        pygame.draw.aalines(self.surface, color.as_int(), False, [p1, p2])

    def draw_fat_segment(self, a, b, radius: float, outline_color: SpaceDebugColor, fill_color: SpaceDebugColor) -> None:
        """A thick line with rounded ends: the walls, and the outline of each T polygon."""
        p1 = to_pygame(a, self.surface)
        p2 = to_pygame(b, self.surface)
        r = round(max(1, radius * 2))              # line width in pixels, at least 1
        # The line itself (square ends)
        pygame.draw.lines(self.surface, fill_color.as_int(), False, [p1, p2], r)
        if r > 2:
            # Thick lines: draw a rectangle around the segment plus a disc at
            # each end. orthog is a vector perpendicular-ish to the segment
            # (abs values, as in the original), scaled to length `radius`.
            orthog = [abs(p2[1] - p1[1]), abs(p2[0] - p1[0])]
            if orthog[0] == 0 and orthog[1] == 0:  # zero-length segment: nothing more to draw
                return
            # Radius / length of orthog
            scale = radius / (orthog[0] * orthog[0] + orthog[1] * orthog[1]) ** 0.5
            orthog[0] = round(orthog[0] * scale)   # rescale to `radius` pixels long...
            orthog[1] = round(orthog[1] * scale)   # ...and round to whole pixels
            points = [                             # the four corners of a rectangle of half-width `radius` around the segment
                (p1[0] - orthog[0], p1[1] - orthog[1]),
                (p1[0] + orthog[0], p1[1] + orthog[1]),
                (p2[0] + orthog[0], p2[1] + orthog[1]),
                (p2[0] - orthog[0], p2[1] - orthog[1]),
            ]
            pygame.draw.polygon(self.surface, fill_color.as_int(), points)  # fill the rectangle
            # Round cap at a
            pygame.draw.circle(self.surface, fill_color.as_int(), (round(p1[0]), round(p1[1])), round(radius))
            # Round cap at b
            pygame.draw.circle(self.surface, fill_color.as_int(), (round(p2[0]), round(p2[1])), round(radius))

    def draw_polygon(self, verts: Sequence[Tuple[float, float]], radius: float, outline_color: SpaceDebugColor, fill_color: SpaceDebugColor) -> None:
        """The T's two rectangles: a light fill, then a 2 px outline in the full colour."""
        ps = [to_pygame(v, self.surface) for v in verts]  # world-space vertices -> pixel coordinates
        ps += [ps[0]]                                     # close the polygon
        radius = 2                                        # the original ignores pymunk's radius and always outlines at 2 px
        # Filled interior, lighter shade
        pygame.draw.polygon(self.surface, light_color(fill_color).as_int(), ps)
        if radius > 0:                                    # always true (radius was set to 2 above)
            for i in range(len(verts)):                   # each edge of the polygon...
                a = verts[i]                              # edge start
                b = verts[(i + 1) % len(verts)]           # edge end; % wraps the last edge back to vertex 0
                # ...drawn as a 2 px outline in the full colour
                self.draw_fat_segment(a, b, radius, fill_color, fill_color)

    def draw_dot(self, size: float, pos: Tuple[float, float], color: SpaceDebugColor) -> None:
        """A filled dot of radius ``size`` (pymunk uses these for constraints and debug points)."""
        p = to_pygame(pos, self.surface)
        pygame.draw.circle(self.surface, color.as_int(), p, round(size), 0)  # filled dot


class PushTEnv:
    """One Push-T board. Defaults are DINO-WM's: with_velocity and with_target on, 224 px frames.

    Args:
        render_size: side of the returned frames in pixels (224).
        relative: actions are offsets from the agent's current position (True)
            rather than absolute targets.
        action_scale: multiply actions by this before use (100: dataset units -> pixels).
        with_velocity: include the agent's velocity in the state (7 numbers
            instead of 5) and in proprio (4 instead of 2).
        with_target: draw the fixed green goal T on the board.
        shape: only "T" is supported.

    Typical use::

        env = PushTEnv()
        obs, state = env.prepare(seed, init_state)   # obs["visual"]: (224, 224, 3), obs["proprio"]: (4,)
        obs, state = env.step(np.array([0.05, 0.3])) # dataset units
        env.eval_state(goal_state, state)["success"]
    """

    sim_hz = 100       # physics steps per second
    control_hz = 10    # metadata["video.frames_per_second"] in the original
    window_size = 512  # board size in pixels; frames are drawn at this size, then resized

    def __init__(self, render_size: int = 224, relative: bool = True, action_scale: float = 100,
                 with_velocity: bool = True, with_target: bool = True, shape: str = "T"):
        """Store the settings and seed the random start state; the physics world is built by ``reset``."""
        if shape != "T":
            raise ValueError("only the T shape is ported; DINO-WM's Push-T data is all T")
        self.render_size = render_size      # output frame size (224)
        self.k_p, self.k_v = 100, 20        # PD gains
        self.relative = relative            # True: actions are offsets
        self.action_scale = action_scale    # 100: dataset units -> pixels
        self.with_velocity = with_velocity  # state has 7 numbers and proprio 4
        self.with_target = with_target      # draw the fixed green T
        self.shape = shape                  # always "T"
        self.reset_to_state = None          # set by prepare(); reset() starts here instead of at random
        self.latest_action = None           # last absolute target, kept for parity with the original
        self.seed()                         # random seed until prepare() sets one

    # ------------------------------------------------------------- episodes
    def seed(self, seed: int | None = None) -> None:
        """Seed the random start state used by ``reset`` when no ``reset_to_state`` is given."""
        if seed is None:   # no seed given: pick one at random
            seed = np.random.randint(0, 25536)
        self._seed = seed  # remembered for reference
        # A private RNG, so the global NumPy RNG is not touched
        self.random_state = np.random.RandomState(seed)

    def reset(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Reset to ``reset_to_state`` (or a random state). Returns (obs, state)."""
        self._setup()                # rebuild the physics space from scratch every episode
        state = self.reset_to_state  # a given start state, or None
        if state is None:
            # Random agent position, T position and T angle. The plan suite
            # always passes a state from the dataset instead.
            rs = self.random_state
            state = [rs.randint(50, 450), rs.randint(50, 450), rs.randint(100, 400), rs.randint(100, 400),
                     rs.randn() * 2 * np.pi - np.pi]
            if self.with_velocity:   # the agent starts at rest
                state += [0, 0]
            state = np.array(state)  # list -> array
        self._set_state(state)       # place the agent and the T
        state = self._get_obs()      # read back, so the returned state is what the physics really holds
        return self._observation(state), state

    def prepare(self, seed: int, init_state: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Reset to a given state (pusht_wrapper.py: prepare)."""
        self.seed(seed)                   # only matters for reset() without a state; kept for parity with DINO-WM
        self.reset_to_state = init_state  # the next reset() starts here
        return self.reset()

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """One control step (10 physics steps). Returns (obs, state).

        ``action`` is in dataset units: the env multiplies it by 100, and with
        ``relative`` it is an offset from the agent's current position.
        """
        dt = 1.0 / self.sim_hz                             # 0.01 s per physics step
        n_steps = self.sim_hz // self.control_hz           # 10 physics steps per control step
        if action is not None:                             # None = advance nothing, just return the current observation
            action = np.array(action) * self.action_scale  # dataset units -> pixels
            if self.relative:
                action = self.agent.position + action      # offset -> absolute target point
            self.latest_action = action
            for _ in range(n_steps):
                # PD controller: accelerate towards the target (P term, gain k_p)
                # and against the current velocity (D term, gain k_v), then let
                # pymunk resolve contacts with the T and the walls.
                acceleration = self.k_p * (action - self.agent.position) + self.k_v * (Vec2d(0, 0) - self.agent.velocity)
                self.agent.velocity += acceleration * dt   # Euler step on the agent velocity
                self.space.step(dt)                        # pymunk moves every body by dt seconds and resolves collisions
        state = self._get_obs()                            # the 7-number state after the step
        return self._observation(state), state

    def rollout(self, seed: int, init_state: np.ndarray, actions: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Reset to init_state and run actions (T, 2). Returns obs with T + 1 frames and states (T + 1, 7)."""
        obs, state = self.prepare(seed, init_state)
        # Frame 0 is the start; frame t + 1 is after action t.
        obses, states = [obs], [state]
        for a in actions:         # one control step per action
            obs, state = self.step(a)
            obses.append(obs)     # frame and proprio after this step
            states.append(state)  # 7-number state after this step
        # A list of per-step dicts -> one dict of stacked arrays: {"visual": (T + 1, 224, 224, 3), "proprio": (T + 1, 4)}.
        return {k: np.stack([o[k] for o in obses]) for k in obses[0]}, np.stack(states)

    @staticmethod
    def eval_state(goal_state: np.ndarray, cur_state: np.ndarray) -> dict[str, float | bool]:
        """DINO-WM's success test (pusht_wrapper.py:57-71).

        Success: the norm over (agent x, agent y, T x, T y) is below 20, and the
        T's angle is within pi / 9. The agent's position counts, so a goal image
        also fixes where the pusher has to end up. ``state_dist`` is the norm
        over all 7 state numbers, velocities included.
        """
        # One Euclidean norm over agent x, y and T x, y together (not two separate tests).
        pos_diff = np.linalg.norm(goal_state[:4] - cur_state[:4])
        angle_diff = np.abs(goal_state[4] - cur_state[4])               # raw difference of the T angles
        # Angles wrap: 0.1 and 2*pi - 0.05 are only 0.15 rad apart.
        angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)
        return {
            "success": bool(pos_diff < 20 and angle_diff < np.pi / 9),  # within 20 px and 20 degrees
            # The secondary metric of the comparison
            "state_dist": float(np.linalg.norm(goal_state - cur_state)),
        }

    # ------------------------------------------------------------ internals
    def _observation(self, state: np.ndarray) -> dict[str, np.ndarray]:
        """state (7,) -> {"visual": rendered frame (224, 224, 3) uint8, "proprio": (4,) [x, y, vx, vy]}."""
        proprio = state[:2]                                 # agent x, y
        if self.with_velocity:                              # proprio is position + velocity
            proprio = np.concatenate((proprio, state[5:]))  # + agent vx, vy
        return {"visual": self._render_frame(), "proprio": proprio}

    def _get_obs(self) -> np.ndarray:
        """Read the 7-number state out of the physics: [agent x, y, T x, y, T angle mod 2 pi, agent vx, vy]."""
        # Angle wrapped into [0, 2 pi)
        obs = tuple(self.agent.position) + tuple(self.block.position) + (self.block.angle % (2 * np.pi),)
        if self.with_velocity:                 # velocity is part of the state
            obs += tuple(self.agent.velocity)  # + agent vx, vy
        return np.array(obs).astype(np.float32)

    def _get_goal_pose_body(self, pose: np.ndarray) -> pymunk.Body:
        """A throwaway body at the fixed goal pose (x, y, angle), only used to place the green T's vertices."""
        # Mass 1; the inertia is irrelevant, the body never simulates
        body = pymunk.Body(1, pymunk.moment_for_box(1, (50, 100)))
        body.position = pose[:2].tolist()  # goal x, y
        body.angle = pose[2]               # goal angle
        return body

    def _render_frame(self) -> np.ndarray:
        """Draw the board at 512 px and resize to render_size (224). Returns (H, W, 3) uint8."""
        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))         # white background
        self.screen = canvas                 # kept as an attribute, as in the original
        draw_options = DrawOptions(canvas)   # the painter pymunk will call back into

        # 1. The fixed green goal T, drawn first so everything else is on top of it.
        goal_body = self._get_goal_pose_body(self.goal_pose)
        for shape in self.block.shapes:      # the T's two boxes, with the block's vertex lists...
            goal_points = [pymunk.pygame_util.to_pygame(goal_body.local_to_world(v), draw_options.surface)
                           for v in shape.get_vertices()]
            goal_points += [goal_points[0]]  # close the outline
            # ...drawn at the goal pose in light green
            pygame.draw.polygon(canvas, self.goal_color, goal_points)

        # 2. Walls, the T block and the agent, through DrawOptions above.
        self.space.debug_draw(draw_options)
        # pygame stores pixels as (x, y, rgb); transpose to the usual (row = y, col = x, rgb).
        img = np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))
        # 512 -> 224 with OpenCV's default (bilinear) interpolation, as DINO-WM did.
        return cv2.resize(img, (self.render_size, self.render_size))

    def _set_state(self, state) -> None:
        """Teleport the agent and the T to a 7-number (or 5-number) state."""
        if isinstance(state, np.ndarray):                                         # pymunk wants plain Python numbers
            state = state.tolist()
        self.agent.velocity = tuple(state[5:]) if self.with_velocity else (0, 0)  # agent vx, vy
        self.agent.position = state[:2]                                           # agent x, y
        # Angle first, then position: setting the angle rotates about the centre
        # of gravity, which is not the body origin for the T (legacy=False path).
        self.block.angle = state[4]
        self.block.position = state[2:4]                                          # T x, y
        self.space.step(1.0 / self.sim_hz)                                        # let the new state take effect

    def _setup(self) -> None:
        """Build a fresh physics world: four walls, the agent disc, the T block and the goal pose."""
        self.space = pymunk.Space()                       # a new, empty 2-D physics world
        self.space.gravity = 0, 0                         # top-down view: no gravity
        self.space.damping = 0                            # no air drag; the T slows down only through friction and contacts
        self.space.add(                                   # the four walls around the board
            self._add_segment((5, 506), (5, 5), 2),
            self._add_segment((5, 5), (506, 5), 2),
            self._add_segment((506, 5), (506, 506), 2),
            self._add_segment((5, 506), (506, 506), 2),
        )
        self.agent = self._add_circle((256, 400), 15)     # radius 15 px; moved by _set_state right after
        self.block = self._add_tee((256, 300), 0)         # the T at a placeholder pose; _set_state moves it
        # White = invisible on the white board
        self.goal_color = pygame.Color("LightGreen") if self.with_target else pygame.Color("White")
        self.goal_pose = np.array([256, 256, np.pi / 4])  # the drawn green T; not DINO-WM's planning goal

    def _add_segment(self, a, b, radius) -> pymunk.Segment:
        """A static wall from a to b."""
        # Attached to the static body, so it never moves
        shape = pymunk.Segment(self.space.static_body, a, b, radius)
        shape.color = pygame.Color("LightGray")  # read by DrawOptions
        return shape

    def _add_circle(self, position, radius) -> pymunk.Body:
        """The agent: a kinematic disc. Kinematic means forces do not move it; only
        the velocity we set in ``step`` does, and it pushes dynamic bodies (the T)."""
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = position                 # start position
        # Pymunk reads friction from shapes, not bodies, so this has no effect (shape friction stays 0); kept as in the original
        body.friction = 1
        shape = pymunk.Circle(body, radius)      # the collision shape (and what gets drawn)
        shape.color = pygame.Color("RoyalBlue")  # the blue pusher
        self.space.add(body, shape)              # register with the physics world
        return body

    def _add_tee(self, position, angle, color: str = "LightSlateGray") -> pymunk.Body:
        """The T block: one dynamic body made of two boxes, the bar (120 x 30) and the stem (30 x 90)."""
        # DINO-WM passes scale=40 but add_tee overrides it to 30, so the T is 120 px wide.
        # The second inertia term reuses vertices1, as in the original; kept for identical physics.
        scale, mass, length = 30, 1, 4
        vertices1 = [(-length * scale / 2, scale), (length * scale / 2, scale), (length * scale / 2, 0), (-length * scale / 2, 0)]
        vertices2 = [(-scale / 2, scale), (-scale / 2, length * scale), (scale / 2, length * scale), (scale / 2, scale)]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)             # rotational inertia of the bar
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1 + inertia2)                           # a dynamic body: pushed around by contacts
        shape1 = pymunk.Poly(body, vertices1)                                   # the bar
        shape2 = pymunk.Poly(body, vertices2)                                   # the stem
        for s in (shape1, shape2):                                              # same colour and collision filter for both boxes
            s.color = pygame.Color(color)
            s.filter = pymunk.ShapeFilter(mask=pymunk.ShapeFilter.ALL_MASKS())  # collide with everything
        # Midpoint of the two box centres (equal weight, as in the original)
        body.center_of_gravity = (shape1.center_of_gravity + shape2.center_of_gravity) / 2
        body.position = position                                                # start position
        body.angle = angle                                                      # start angle
        # Pymunk reads friction from shapes, not bodies, so this has no effect (shape friction stays 0); kept as in the original
        body.friction = 1
        self.space.add(body, shape1, shape2)                                    # register with the physics world
        return body
