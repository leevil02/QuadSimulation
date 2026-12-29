"""Motion laws for moving obstacles. A motion law moves one obstacle by one time step: it updates the
obstacle's velocity and translates it. Works in any dimension and for any shape that has
`velocity`, `half_extent` and `translate` (Ball and Rectangle).

  Linear      constant velocity, bouncing off the walls of a box (a "patrol"), or flying on forever.
  RandomWalk  the velocity does a random walk (random acceleration) with a speed limit, also bouncing.

`bounds = (low, high)` is the region the WHOLE obstacle has to stay inside.
"""
import numpy as np


def move_and_bounce(shape, dt, bounds):
    """Translate by velocity * dt, then bounce off the box `bounds` (reverse the velocity component, push back inside)."""
    shape.translate(shape.velocity * dt)
    if bounds is None:
        return
    low, high = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    lo_edge, hi_edge = shape.center - shape.half_extent, shape.center + shape.half_extent
    too_low, too_high = lo_edge < low, hi_edge > high
    shape.velocity = np.where(too_low, np.abs(shape.velocity), np.where(too_high, -np.abs(shape.velocity), shape.velocity))
    shape.translate(np.where(too_low, low - lo_edge, 0.0) + np.where(too_high, high - hi_edge, 0.0))


class Linear:
    """Keeps its velocity; if `bounds` is given it bounces between the walls (a patrol)."""

    def __init__(self, bounds=None):
        self.bounds = bounds

    def step(self, shape, dt, rng):
        move_and_bounce(shape, dt, self.bounds)


class RandomWalk:
    """Random acceleration (std `accel_std` per sqrt-second) on top of the current velocity, speed capped
    at `max_speed`. Moves "somewhat randomly": smooth, not teleporting."""

    def __init__(self, accel_std=0.8, max_speed=1.2, bounds=None):
        self.accel_std, self.max_speed, self.bounds = accel_std, max_speed, bounds

    def step(self, shape, dt, rng):
        v = shape.velocity + self.accel_std * np.sqrt(dt) * rng.normal(size=len(shape.velocity))
        speed = np.linalg.norm(v)
        shape.velocity = v * min(1.0, self.max_speed / speed) if speed > 0 else v
        move_and_bounce(shape, dt, self.bounds)
