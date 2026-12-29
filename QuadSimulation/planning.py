"""PLANNING: decides WHERE to go. Output = reference (position, velocity). No actuator commands.

Three planners with the same interface (they can be swapped in scenario.py):

  StraightLinePlanner   head straight for the goal. Local and reactive: it ignores obstacles and
                        relies on the CBF safety filter to push it around them.
  RRTPlanner            global, sampling-based: grows a random tree through the free space (RRT / RRT*).
  AStarPlanner          global, grid-based: A* on an occupancy grid (deterministic, optimal on the grid).

The two global planners share `PathPlanner`: they only differ in how they search. Both smooth the
path and then feed the controller a reference that moves along it.
"""
import heapq
import itertools
import time
import numpy as np


class Planner:
    """Interface."""
    def plan(self, p, goal, obstacles):
        """Return (ref_position, ref_velocity)."""
        raise NotImplementedError


class StraightLinePlanner(Planner):
    """Head directly to the goal; slow down on approach. Ignores obstacles."""

    def __init__(self, v_max=2.0, lookahead=1.0, slowdown_gain=1.0):
        self.v_max, self.lookahead, self.k = v_max, lookahead, slowdown_gain

    def plan(self, p, goal, obstacles):
        to_goal = goal - p
        dist = np.linalg.norm(to_goal)
        if dist < 1e-6:
            return goal, np.zeros_like(goal)
        direction = to_goal / dist
        speed = min(self.v_max, self.k * dist)
        ref_pos = goal if dist < self.lookahead else p + self.lookahead * direction
        return ref_pos, speed * direction


# ------------------------------------------------------------------------------------------
# Geometry helpers (work in any dimension)
# ------------------------------------------------------------------------------------------
def segments_free(starts, end, obstacles, inflation, spacing=0.05):
    """For every segment  starts[i] -> end,  True if it stays more than `inflation` away from every
    obstacle. starts (k, d), end (d,). Works for any obstacle shape (it only uses signed_distance).

    The segment is sampled every `spacing` metres. The distance function is 1-Lipschitz, so a sample
    check can miss a violation by at most spacing/2 (2.5 cm with the default)."""
    if not obstacles:
        return np.ones(len(starts), bool)
    ab = end - starts                                                      # (k, d)
    n_samples = max(2, int(np.ceil(np.linalg.norm(ab, axis=1).max() / spacing)) + 1)
    t = np.linspace(0.0, 1.0, n_samples)
    pts = starts[:, None, :] + t[None, :, None] * ab[:, None, :]           # (k, samples, d)
    flat = pts.reshape(-1, pts.shape[-1])
    gap = np.min([o.signed_distance(flat) for o in obstacles], axis=0)     # distance to the nearest obstacle
    return np.all(gap.reshape(len(starts), n_samples) > inflation, axis=1)


def shortcut(points, obstacles, inflation):
    """Smoothing: from each waypoint jump straight to the farthest later waypoint that is visible."""
    out, i = [points[0]], 0
    while i < len(points) - 1:
        visible = np.flatnonzero(segments_free(points[i + 1:], points[i], obstacles, inflation))
        j = i + 1 + (visible[-1] if len(visible) else 0)
        out.append(points[j])
        i = j
    return np.array(out)


class PolylinePath:
    """A piecewise-linear path that can be queried by arc length."""

    def __init__(self, points):
        pts = [np.asarray(points[0], float)]
        for q in points[1:]:                                   # drop duplicate points
            if np.linalg.norm(q - pts[-1]) > 1e-9:
                pts.append(np.asarray(q, float))
        self.pts = np.array(pts)
        self.seg_len = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])
        self._k = 0                                            # current segment (only moves forward)

    def project(self, p):
        """Arc length of the point on the path closest to p. Only the current and next segments
        are searched, so a path that comes back near itself cannot make the drone jump ahead."""
        best_d, best_s, best_k = np.inf, 0.0, self._k
        for k in range(self._k, min(self._k + 3, len(self.seg_len))):
            a, ab = self.pts[k], self.pts[k + 1] - self.pts[k]
            t = np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)
            d = np.linalg.norm(p - (a + t * ab))
            if d < best_d:
                best_d, best_s, best_k = d, self.cum[k] + t * self.seg_len[k], k
        self._k = best_k
        return float(best_s)

    def point_at(self, s):
        """Position and unit tangent at arc length s."""
        if len(self.seg_len) == 0:
            return self.pts[0], np.zeros_like(self.pts[0])
        k = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg_len) - 1))
        tangent = (self.pts[k + 1] - self.pts[k]) / self.seg_len[k]
        return self.pts[k] + tangent * (min(s, self.length) - self.cum[k]), tangent


# ------------------------------------------------------------------------------------------
# Global planners: compute a path first, then follow it
# ------------------------------------------------------------------------------------------
class PathPlanner(Planner):
    """Common machinery of the global planners (RRT*, A*). Subclasses only implement `_find_path`.

    Obstacles (any shape from sets.py) are inflated by `clearance` (drone radius + a safety margin) so
    the path itself keeps a distance from them; the CBF then only has to correct tracking errors.
    The raw path from the search is smoothed (shortcutting), then followed.

    Following the path: the controllers expect a (position, velocity) reference. The planner moves a
    reference point along the path at up to v_max (accelerating and braking smoothly, stopping at the
    goal) and never lets it get more than `lookahead` metres ahead of the drone, so if the drone is
    held back (e.g. by the CBF) the reference waits for it. Unlike the straight-line planner, speed
    is set by v_max.

    Replanning, always from the drone's current position:
      replan="on_change"    if the obstacle set or the goal changes (by more than `replan_tol`). For exact obstacles.
      replan="if_blocked"   if something now blocks the rest of the path, or the straight line to the goal has become
                            free. For a lidar map, which changes a little with every scan: replanning on every
                            change would never end. Checked every `check_period` seconds.
    """
    name = "path planner"

    def __init__(self, bounds, clearance, v_max=2.0, dt=0.02, lookahead=1.0, decel=1.5, ref_accel=2.0,
                 smooth=True, replan_tol=0.25, replan="on_change", check_period=0.1):
        self.low, self.high = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
        self.clearance, self.v_max, self.dt = clearance, v_max, dt
        self.lookahead, self.decel, self.ref_accel = lookahead, decel, ref_accel
        self.v_ref = 0.0                 # speed of the reference point (changes smoothly)
        self.smooth, self.replan_tol = smooth, replan_tol
        self.path = None                 # PolylinePath currently followed
        self.s_ref = 0.0                 # arc length of the reference point
        self.replan, self.check_steps, self.steps = replan, max(1, round(check_period / dt)), 0
        self.retry_steps, self.wait = round(0.5 / dt), 0      # after a failed search: how long to wait before the next
        self.info = {}                   # search data, raw path, timing... (for plots)
        self.plan_count = 0

    # ---- the Planner interface ----------------------------------------------------------
    def plan(self, p, goal, obstacles):
        if self._needs_new_path(np.asarray(p, float), goal, obstacles):
            self._build_path(np.asarray(p, float), np.asarray(goal, float), obstacles)

        s_drone = self.path.project(p)                                    # where the drone is on the path
        remaining = self.path.length - self.s_ref
        v_target = min(self.v_max, np.sqrt(2 * self.decel * max(remaining, 0.0)))   # brake to a stop at the end
        # the reference speed ramps (limited acceleration) instead of jumping, so the drone is not
        # asked to catch up with a reference that suddenly runs away from it
        self.v_ref += np.clip(v_target - self.v_ref, -self.ref_accel * self.dt, self.ref_accel * self.dt)
        self.s_ref = min(self.s_ref + self.v_ref * self.dt, s_drone + self.lookahead, self.path.length)
        ref_pos, tangent = self.path.point_at(self.s_ref)
        return ref_pos, self.v_ref * tangent

    # ---- replanning logic ---------------------------------------------------------------
    @staticmethod
    def _snapshot(obstacles):
        return [np.asarray(o.signature(), float) for o in obstacles]

    def _needs_new_path(self, p, goal, obstacles):
        if self.path is None or not np.allclose(goal, self._goal):
            return True
        if self.replan == "if_blocked":
            self.steps += 1
            self.wait = max(self.wait - 1, 0)
            return self.wait == 0 and self.steps % self.check_steps == 0 and bool(obstacles) and self._path_outdated(p, goal, obstacles)
        snap = self._snapshot(obstacles)
        if len(snap) != len(self._obs) or any(a.shape != b.shape for a, b in zip(snap, self._obs)):
            return True
        return any(np.max(np.abs(a - b)) > self.replan_tol for a, b in zip(snap, self._obs))

    def _path_outdated(self, p, goal, obstacles):
        # 0.1 m less clearance than when planning: a wobbling map point must not trigger a new plan every time
        gap = min(o.signed_distance(p) for o in obstacles)
        inflation = max(min(self.clearance - 0.1, gap - 0.05), 0.0)
        s = self.path.project(p)
        rest = np.vstack([p, self.path.point_at(s)[0], self.path.pts[self.path.cum > s + 1e-6]])
        if not all(segments_free(a[None], b, obstacles, inflation)[0] for a, b in zip(rest[:-1], rest[1:])):
            return True
        detour = self.path.length - s > 1.05 * np.linalg.norm(goal - p) + 0.1
        return bool(detour and segments_free(p[None], goal, obstacles, self.clearance)[0])

    # ---- building the path --------------------------------------------------------------
    def _build_path(self, start, goal, obstacles):
        t0 = time.perf_counter()
        inflation = self.clearance
        if obstacles:    # already closer than `clearance` (e.g. nudged there by the CBF)? use what the start allows
            inflation = float(np.clip(min(o.signed_distance(start) for o in obstacles) - 1e-3, 0.0, self.clearance))
        free = lambda starts, end: segments_free(np.atleast_2d(starts), end, obstacles, inflation)

        if free(start, goal)[0]:                       # nothing in the way: no search needed
            raw, search_info = np.array([start, goal]), {"n_nodes": 1}
        else:
            raw, search_info = self._find_path(start, goal, free, obstacles, inflation)
            if raw is None:
                print(f"{self.name}: no path found, falling back to the straight line")
                raw = np.array([start, goal])
                self.wait = self.retry_steps       # e.g. an obstacle sits on the goal: searching again at once is pointless
        path_pts = shortcut(raw, obstacles, inflation) if self.smooth else raw

        self.path, self.s_ref = PolylinePath(path_pts), 0.0
        self._goal, self._obs = goal.copy(), self._snapshot(obstacles)
        self.plan_count += 1
        self.info = {**search_info, "raw_path": raw, "path": self.path.pts, "plan_time": time.perf_counter() - t0}

    def _find_path(self, start, goal, free, obstacles, inflation):
        """Search for a collision-free path. `free(starts, end)` checks segments against the inflated
        obstacles. Return (waypoints or None, dict of search data for plots)."""
        raise NotImplementedError


# ------------------------------------------------------------------------------------------
# RRT / RRT*
# ------------------------------------------------------------------------------------------
class RRTPlanner(PathPlanner):
    """Rapidly-exploring Random Tree. Grows a tree of collision-free segments from the drone's
    position until it reaches the goal.

      rewire=False   plain RRT: stop at the first path found (fast, but jagged and longer than needed).
      rewire=True    RRT*: keep growing for `refine_iters` more iterations, re-parenting nearby nodes
                     whenever that makes their path cheaper. Converges towards the shortest path.

    Random, so the path differs from seed to seed. Works in any dimension and does not need a grid.
    """

    def __init__(self, bounds, clearance, v_max=2.0, dt=0.02, lookahead=1.0, decel=1.5, ref_accel=2.0,
                 step=0.8, goal_bias=0.1, max_iter=3000, rewire=True, refine_iters=1000,
                 smooth=True, replan_tol=0.25, seed=0, **replan_options):
        super().__init__(bounds, clearance, v_max, dt, lookahead, decel, ref_accel, smooth, replan_tol, **replan_options)
        self.step, self.neighbor_radius = step, 2.0 * step
        self.goal_bias, self.max_iter, self.rewire, self.refine_iters = goal_bias, max_iter, rewire, refine_iters
        self.rng = np.random.default_rng(seed)
        self.name = "RRT*" if rewire else "RRT"

    def _find_path(self, start, goal, free, obstacles, inflation):
        pts, parent, cost, _ = self._search(start, goal, free)
        raw = self._trace(pts, parent, cost, goal, free)
        return raw, {"tree": (pts.copy(), parent.copy()), "n_nodes": len(pts)}

    def _search(self, start, goal, free):
        """Grow the tree. Returns (points, parents, costs, children) with the node count trimmed."""
        d, N = len(start), self.max_iter + 1
        pts, parent, cost = np.zeros((N, d)), -np.ones(N, int), np.zeros(N)
        children = [[]]
        pts[0], n = start, 1
        first_solution = None

        for it in range(self.max_iter):
            q_rand = goal if self.rng.random() < self.goal_bias else self.rng.uniform(self.low, self.high)
            i_near = int(np.argmin(np.linalg.norm(pts[:n] - q_rand, axis=1)))
            v = q_rand - pts[i_near]
            dist = np.linalg.norm(v)
            if dist < 1e-9:
                continue
            q_new = pts[i_near] + v * min(1.0, self.step / dist)           # steer one step towards the sample

            # candidate parents: the nearest node (plain RRT) or all nodes within the radius (RRT*)
            d_all = np.linalg.norm(pts[:n] - q_new, axis=1)
            near = np.flatnonzero(d_all <= self.neighbor_radius) if self.rewire else np.array([i_near])
            if i_near not in near:
                near = np.append(near, i_near)
            ok = free(pts[near], q_new)                                    # which connections are collision-free
            if not ok[near == i_near][0]:
                continue
            via = cost[near] + d_all[near]
            j = int(np.argmin(np.where(ok, via, np.inf)))                  # cheapest free parent
            pts[n], parent[n], cost[n] = q_new, near[j], via[j]
            children[near[j]].append(n)
            children.append([])

            if self.rewire:                                                # RRT*: can the new node shorten neighbours?
                for jj, nb in enumerate(near):
                    if nb != near[j] and ok[jj] and cost[n] + d_all[nb] < cost[nb] - 1e-9:
                        self._reparent(nb, n, cost[n] + d_all[nb], parent, cost, children)
            n += 1

            if np.linalg.norm(q_new - goal) <= self.step and free(q_new, goal)[0]:
                if not self.rewire:
                    break                                                  # plain RRT: first path is enough
                first_solution = it if first_solution is None else first_solution
            if first_solution is not None and it - first_solution >= self.refine_iters:
                break
        return pts[:n], parent[:n], cost[:n], children

    @staticmethod
    def _reparent(node, new_parent, new_cost, parent, cost, children):
        """Give `node` a new parent and propagate the cost change to its whole subtree."""
        delta = new_cost - cost[node]
        children[parent[node]].remove(node)
        parent[node] = new_parent
        children[new_parent].append(node)
        cost[node] = new_cost
        stack = list(children[node])
        while stack:
            u = stack.pop()
            cost[u] += delta
            stack.extend(children[u])

    def _trace(self, pts, parent, cost, goal, free):
        """Best node that can connect to the goal, then walk back to the root."""
        cand = np.flatnonzero(np.linalg.norm(pts - goal, axis=1) <= self.step)
        if len(cand) == 0:
            return None
        ok = free(pts[cand], goal)
        if not ok.any():
            return None
        total = np.where(ok, cost[cand] + np.linalg.norm(pts[cand] - goal, axis=1), np.inf)
        node, path = int(cand[np.argmin(total)]), []
        while node != -1:
            path.append(pts[node])
            node = parent[node]
        return np.array(path[::-1] + [goal])


# ------------------------------------------------------------------------------------------
# A*
# ------------------------------------------------------------------------------------------
class AStarPlanner(PathPlanner):
    """A* search on an occupancy grid.

      1. Lay a grid of `resolution`-sized cells over the planning bounds and mark a cell blocked if it
         is not entirely clear of the inflated obstacles.
      2. Search from the start cell to the goal cell, moving to any of the 8 neighbours in 2D (26 in
         3D), with the straight-line distance to the goal as heuristic. That heuristic never
         overestimates, so the grid path is the shortest one on this grid.
      3. Smooth the grid path (shortcutting), so the final path is not restricted to grid directions.

    Deterministic (same answer every time) and fast in 2D, but the grid grows quickly with dimension
    and a coarse grid can miss narrow gaps. RRT* has no grid and scales better to 3D and above.

    A cell is free only if ALL of it is: its centre is tested against the clearance grown by half the
    cell diagonal. That guarantees every move between free neighbours, diagonal ones included, is
    collision-free, at the price of a slightly conservative grid path (the smoothing then tightens it).
    """

    name = "A*"

    def __init__(self, bounds, clearance, v_max=2.0, dt=0.02, lookahead=1.0, decel=1.5, ref_accel=2.0,
                 resolution=0.2, smooth=True, replan_tol=0.25, **replan_options):
        super().__init__(bounds, clearance, v_max, dt, lookahead, decel, ref_accel, smooth, replan_tol, **replan_options)
        self.resolution = resolution

    def _find_path(self, start, goal, free, obstacles, inflation):
        d, res = len(start), self.resolution

        # ---- the grid (it also has to contain start and goal, in case they lie outside the bounds)
        low = np.minimum(self.low, np.minimum(start, goal) - res)
        high = np.maximum(self.high, np.maximum(start, goal) + res)
        shape = np.ceil((high - low) / res).astype(int) + 1
        axes = [low[i] + res * np.arange(shape[i]) for i in range(d)]
        centers = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)      # (n_cells, d)
        gap = np.min([o.signed_distance(centers) for o in obstacles], axis=0)
        free_cell = gap > inflation + 0.5 * res * np.sqrt(d)               # the WHOLE cell must be free

        cell_of = lambda p: np.clip(np.round((p - low) / res).astype(int), 0, shape - 1)
        s_cell, g_cell = cell_of(start), cell_of(goal)
        s_idx, g_idx = int(np.ravel_multi_index(tuple(s_cell), shape)), int(np.ravel_multi_index(tuple(g_cell), shape))
        free_cell[[s_idx, g_idx]] = True                                   # the endpoints are always allowed

        # ---- A*
        moves = np.array([m for m in itertools.product((-1, 0, 1), repeat=d) if any(m)])    # neighbours
        move_cost = res * np.linalg.norm(moves, axis=1)
        n_cells = len(centers)
        g = np.full(n_cells, np.inf)                       # best known cost from the start to each cell
        g[s_idx] = 0.0
        parent = -np.ones(n_cells, int)
        closed = np.zeros(n_cells, bool)                   # cells whose best cost is final
        heap, found = [(0.0, 0.0, s_idx)], False           # entries: (f = g + heuristic, g, cell)

        while heap:
            _, g_here, idx = heapq.heappop(heap)
            if closed[idx]:
                continue                                   # stale entry: a cheaper one was already used
            closed[idx] = True
            if idx == g_idx:
                found = True
                break
            nb = np.array(np.unravel_index(idx, shape)) + moves            # all neighbours of this cell
            inside = np.all((nb >= 0) & (nb < shape), axis=1)
            nb, cost = nb[inside], move_cost[inside]
            nb_idx = np.ravel_multi_index(tuple(nb.T), shape)
            ok = free_cell[nb_idx] & ~closed[nb_idx]
            nb, nb_idx, cost = nb[ok], nb_idx[ok], cost[ok]
            new_g = g_here + cost
            better = new_g < g[nb_idx]                                      # found a cheaper way in?
            nb, nb_idx, new_g = nb[better], nb_idx[better], new_g[better]
            g[nb_idx], parent[nb_idx] = new_g, idx
            f = new_g + res * np.linalg.norm(nb - g_cell, axis=1)           # + straight-line distance to goal
            for fi, gi, ni in zip(f, new_g, nb_idx):
                heapq.heappush(heap, (float(fi), float(gi), int(ni)))

        info = {"expanded": centers[closed], "n_nodes": int(closed.sum()), "grid_cost": float(g[g_idx])}
        if not found:
            return None, info
        cells = [g_idx]
        while cells[-1] != s_idx:
            cells.append(int(parent[cells[-1]]))
        raw = centers[cells[::-1]].copy()
        raw[0], raw[-1] = start, goal                      # exact endpoints instead of cell centres
        return raw, info
