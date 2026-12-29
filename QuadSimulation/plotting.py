"""Matplotlib helpers shared by the scripts (2D)."""
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.patches import Rectangle as RectPatch
from sets import Ball


def obstacle_patch(obs, inflate=0.0, **kwargs):
    """A patch for any obstacle shape. inflate > 0 grows it by that distance (rounded corners for
    rectangles), e.g. to draw the boundary the CBF keeps the drone's centre outside of."""
    if isinstance(obs, Ball):
        return Circle(obs.center, obs.radius + inflate, **kwargs)
    (x0, y0), (x1, y1) = obs.low, obs.high
    if inflate == 0:
        return RectPatch((x0, y0), x1 - x0, y1 - y0, **kwargs)
    return FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                          boxstyle=f"round,pad={inflate},rounding_size={inflate}", **kwargs)


def draw_search(ax, info, path_kw=None):
    """Draw what a global planner explored (the RRT tree, or the cells A* expanded) and its path."""
    if not info:
        return
    if "tree" in info:
        pts, parent = info["tree"]
        if len(pts) > 1:
            segments = np.stack([pts[1:, :2], pts[parent[1:], :2]], axis=1)
            ax.add_collection(LineCollection(segments, colors="0.88", linewidths=0.5, zorder=0))
    if "expanded" in info:
        ax.plot(*info["expanded"][:, :2].T, ".", color="0.85", ms=2, zorder=0)
    style = {"color": "k", "ls": "--", "lw": 1, "label": "planned path"}
    ax.plot(*info["path"][:, :2].T, **(path_kw or style))


def draw_obstacle_3d(ax, obs, **kwargs):
    """Draw any obstacle shape on a 3D axes: a sphere for a Ball, a box for a Rectangle.
    kwargs go to matplotlib (color, alpha, ...). Returns the artist, so it can be removed again (moving obstacles)."""
    if isinstance(obs, Ball):
        u, v = np.linspace(0, 2 * np.pi, 32), np.linspace(0, np.pi, 16)
        x = obs.center[0] + obs.radius * np.outer(np.cos(u), np.sin(v))
        y = obs.center[1] + obs.radius * np.outer(np.sin(u), np.sin(v))
        z = obs.center[2] + obs.radius * np.outer(np.ones_like(u), np.cos(v))
        return ax.plot_surface(x, y, z, linewidth=0, antialiased=False, **kwargs)
    return ax.bar3d(*obs.low, *(obs.high - obs.low), **kwargs)


def obstacle_center_track(proto, track):
    """Center of an obstacle at every recorded step, from its signature track (steps, signature length)."""
    d = len(proto.center)
    return track[:, :d] if isinstance(proto, Ball) else 0.5 * (track[:, :d] + track[:, d:])


def draw_obstacle_trails(ax, prototypes, hist, color="tab:red"):
    """Moving obstacles: faint start position plus a dotted line along the path of each center (2D)."""
    for proto, track in zip(prototypes, hist.obstacle_tracks):
        if proto.motion is None:
            ax.add_patch(obstacle_patch(proto, color=color, alpha=0.4))
            continue
        ax.add_patch(obstacle_patch(proto, color=color, alpha=0.15))
        ax.plot(*obstacle_center_track(proto, track)[:, :2].T, ":", color=color, alpha=0.6, lw=1.2)
