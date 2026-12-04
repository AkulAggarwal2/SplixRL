import numpy as np

from ..game import DIRS, N_ACTIONS, PAUSE, STRAIGHT, TURN_LEFT, TURN_RIGHT, heading_towards
from .base import Opponent, bfs_first_action, safe_actions


def _manhattan_core(n, heads):
    out = np.empty((n, n), dtype=np.int64)
    for r in range(n):
        for c in range(n):
            best = 1 << 30
            for k in range(heads.shape[0]):
                d = abs(r - heads[k, 0]) + abs(c - heads[k, 1])
                if d < best:
                    best = d
            out[r, c] = best
    return out


try:
    from numba import njit

    _manhattan_to_nearest = njit(cache=True)(_manhattan_core)
except ImportError:
    def _manhattan_to_nearest(n, heads):
        rr, cc = np.mgrid[0:n, 0:n]
        return np.min([np.abs(rr - r) + np.abs(cc - c) for r, c in heads], axis=0)


class RandomBot(Opponent):
    def __init__(self, safe=False):
        self.safe = safe
        self.name = "random_safe" if safe else "random"

    def act(self, game, pid):
        if self.safe:
            options = safe_actions(game, pid)
            if options:
                return int(self.rng.choice(options))
        return int(self.rng.integers(N_ACTIONS))


class LoopBot(Opponent):
    name = "loop"

    def __init__(
        self,
        min_out=2,
        max_out=5,
        min_side=2,
        max_side=6,
        danger_dist=4,
        max_trail=24,
        wander=0.2,
        keep_away=2,
        jitter=False,
    ):
        self.min_out, self.max_out = min_out, max_out
        self.min_side, self.max_side = min_side, max_side
        self.danger_dist = danger_dist
        self.max_trail = max_trail
        self.wander = wander
        self.keep_away = keep_away
        self.jitter = jitter
        self._base = (min_out, max_out, min_side, max_side, danger_dist, max_trail, keep_away)

    def reset(self, game, pid, rng):
        super().reset(game, pid, rng)
        self.phase = "home"
        if self.jitter:
            min_out, max_out, min_side, max_side, danger_dist, max_trail, keep_away = self._base
            scale = float(rng.uniform(0.6, 1.8))
            self.min_out = max(1, round(min_out * scale))
            self.max_out = max(2, round(max_out * scale))
            self.min_side = max(1, round(min_side * scale))
            self.max_side = max(2, round(max_side * scale))
            self.danger_dist = max(1, round(danger_dist / scale))
            self.max_trail = max(8, round(max_trail * scale))
            self.keep_away = int(rng.integers(max(0, keep_away - 1), keep_away + 2))

    def _order(self):
        rest = [TURN_LEFT, TURN_RIGHT]
        self.rng.shuffle(rest)
        return [STRAIGHT, *rest]

    def _enemy_dist(self, game, pid):
        cache = getattr(game, "_step_cache", None)
        if cache is None or cache.get("t") != game.t:
            cache = game._step_cache = {"t": game.t}
        key = ("enemy_dist", pid)
        if key not in cache:
            cache[key] = self._enemy_dist_uncached(game, pid)
        return cache[key]

    def _enemy_dist_uncached(self, game, pid):
        n = game.size
        heads = np.array([q.pos for q in game.players if q.alive and q.pid != pid], dtype=np.int64).reshape(-1, 2)
        if not len(heads):
            return np.full((n, n), 10 * n)
        return _manhattan_to_nearest(n, heads)

    def _route(self, game, pid, goal, blocked, near):
        own = game.owner == pid
        a = bfs_first_action(game, pid, goal & ~near, blocked | (near & ~own), self._order())
        if a is None:
            a = bfs_first_action(game, pid, goal, blocked, self._order())
        return a

    def _danger(self, game, pid):
        p = game.players[pid]
        heads = np.array([q.pos for q in game.players if q.alive and q.pid != pid]).reshape(-1, 2)
        if not len(heads):
            return False
        mine = np.array([p.pos, *p.trail])
        return int(np.abs(mine[:, None, :] - heads[None, :, :]).sum(2).min()) <= self.danger_dist

    def go_home(self, game, pid):
        own = game.owner == pid
        blocked = game.trail == pid
        near = self._enemy_dist(game, pid) <= self.keep_away
        a = self._route(game, pid, own, blocked, near)
        if a is None:
            options = safe_actions(game, pid)
            return int(self.rng.choice(options)) if options else STRAIGHT
        return a

    def _leave_home(self, game, pid):
        options = safe_actions(game, pid)
        if options and self.rng.random() < self.wander:
            return int(self.rng.choice(options))
        outside = (game.owner != pid) & (game.trail < 0)
        near = self._enemy_dist(game, pid) <= self.danger_dist + self.keep_away
        a = self._route(game, pid, outside, np.zeros_like(outside), near)
        if a is None or not game.is_safe(pid, a):
            return int(self.rng.choice(options)) if options else STRAIGHT
        return a

    def act(self, game, pid):
        p = game.players[pid]
        if game.owner[p.pos] == pid:
            self.phase = "home"
            return self._leave_home(game, pid)
        if self.phase == "home":
            self.phase = "out"
            self.leg = 0
            self.leg_left = int(self.rng.integers(self.min_out, self.max_out + 1)) - 1
            self.side = int(self.rng.integers(self.min_side, self.max_side + 1))
            self.turn_dir = TURN_LEFT if self.rng.random() < 0.5 else TURN_RIGHT
        if self.phase == "out" and (len(p.trail) >= self.max_trail or self._danger(game, pid)):
            self.phase = "return"
        if self.phase == "return":
            return self.go_home(game, pid)
        if self.leg_left > 0:
            a = STRAIGHT
            self.leg_left -= 1
        elif self.leg == 0:
            a = self.turn_dir
            self.leg = 1
            self.leg_left = self.side - 1
        else:
            self.phase = "return"
            return self.go_home(game, pid)
        (r, c), _ = game.next_cell(pid, a)
        if not game.is_safe(pid, a) or self._enemy_dist(game, pid)[r, c] <= self.keep_away:
            self.phase = "return"
            return self.go_home(game, pid)
        return a


class ChaserBot(LoopBot):
    name = "chaser"

    def __init__(self, chase_radius=10, chase_max_trail=30,
                 vision=None, reaction=0, **kw):
        super().__init__(**kw)
        self.chase_radius = chase_radius
        self.chase_max_trail = chase_max_trail
        self.vision = vision
        self.reaction = reaction
        self.seen_for = 0

    def reset(self, game, pid, rng):
        super().reset(game, pid, rng)
        self.seen_for = 0

    def act(self, game, pid):
        p = game.players[pid]
        enemy_trail = (game.trail >= 0) & (game.trail != pid)
        if self.vision is not None and enemy_trail.any():
            r = p.pos[0]
            c = p.pos[1]
            v = self.vision
            sight = np.zeros_like(enemy_trail)
            sight[max(0, r - v) : r + v + 1, max(0, c - v) : c + v + 1] = True
            enemy_trail &= sight
        if enemy_trail.any() and len(p.trail) < self.chase_max_trail:
            cells = np.argwhere(enemy_trail)
            in_range = int(np.abs(cells - np.array(p.pos)).sum(1).min()) <= self.chase_radius
            self.seen_for = self.seen_for + 1 if in_range else 0
            if in_range and self.seen_for > self.reaction:
                a = bfs_first_action(game, pid, enemy_trail, game.trail == pid, self._order())
                if a is not None and game.is_safe(pid, a):
                    if game.owner[p.pos] != pid:
                        self.phase = "return"
                    return a
        else:
            self.seen_for = 0
        return super().act(game, pid)


class InvaderBot(LoopBot):
    name = "invader"

    def __init__(self, reach=14, depth=4, max_trail=40, **kw):
        kw.setdefault("keep_away", 1)
        kw.setdefault("danger_dist", 3)
        super().__init__(max_trail=max_trail, **kw)
        self.reach = reach
        self.depth = depth

    def reset(self, game, pid, rng):
        super().reset(game, pid, rng)
        self.raid = 0

    def act(self, game, pid):
        p = game.players[pid]
        enemy_land = (game.owner >= 0) & (game.owner != pid)
        if game.owner[p.pos] == pid:
            self.raid = 0
        if enemy_land[p.pos]:
            self.raid += 1
        if p.trail and (self.raid >= self.depth or len(p.trail) >= self.max_trail or self._danger(game, pid)):
            self.phase = "return"
            return self.go_home(game, pid)
        near_enemy = int(self._enemy_dist(game, pid)[p.pos]) <= self.danger_dist + 3
        if enemy_land.any() and self.raid < self.depth and not near_enemy:
            cells = np.argwhere(enemy_land)
            if int(np.abs(cells - np.array(p.pos)).sum(1).min()) <= self.reach:
                a = bfs_first_action(game, pid, enemy_land, game.trail == pid, self._order())
                if a is not None and game.is_safe(pid, a):
                    if game.owner[p.pos] != pid:
                        self.phase = "out"
                        self.leg, self.leg_left = 1, 0
                    return a
        return super().act(game, pid)


def plan_cut(game, pid, reach=30, min_gain=4, ok=None):
    from scipy.ndimage import binary_fill_holes
    own = game.owner == pid
    if not own.any():
        return None
    closed = binary_fill_holes(own)
    me = np.array(game.players[pid].pos)
    best, best_score = None, min_gain - 1
    for q in game.players:
        if not q.alive or q.pid == pid:
            continue
        patch = closed & (game.owner == q.pid)
        if not patch.any():
            continue
        hr, hc = q.pos
        cells = np.argwhere(patch)
        for axis in (0, 1):
            for line in np.unique(cells[:, axis]):
                if abs(int(line) - (hr if axis == 0 else hc)) <= 1:
                    continue
                span = cells[cells[:, axis] == line][:, 1 - axis]
                a, b = int(span.min()), int(span.max())
                path = [(int(line), k) if axis == 0 else (k, int(line)) for k in range(a, b + 1)]
                if axis == 0:
                    ends = [(int(line), a - 1), (int(line), b + 1)]
                else:
                    ends = [(a - 1, int(line)), (b + 1, int(line))]
                n = game.size
                if not all(0 <= x < n and 0 <= y < n and own[x, y] for x, y in ends):
                    continue
                if any(own[x, y] or (x, y) == (hr, hc) for x, y in path):
                    continue
                side = cells[:, axis] - int(line)
                head_side = (hr if axis == 0 else hc) - int(line)
                score = int(np.count_nonzero(np.sign(side) == -np.sign(head_side)))
                start = min(ends, key=lambda e: abs(e[0] - me[0]) + abs(e[1] - me[1]))
                if abs(start[0] - me[0]) + abs(start[1] - me[1]) > reach:
                    continue
                other = ends[1] if start == ends[0] else ends[0]
                h = heading_towards(start, other)
                if score > best_score and (ok is None or ok(path, q)):
                    best, best_score = (start, h, score, path, q.pid), score
    return best


class CutterBot(LoopBot):
    name = "cutter"

    def __init__(self, reach=30, **kw):
        super().__init__(**kw)
        self.reach = reach

    def reset(self, game, pid, rng):
        super().reset(game, pid, rng)
        self.cut = None

    def _plan(self, game, pid):
        plan = plan_cut(game, pid, self.reach)
        return None if plan is None else plan[:2]

    def act(self, game, pid):
        p = game.players[pid]
        own = game.owner == pid
        if self.cut is not None and p.trail:
            if game.is_safe(pid, STRAIGHT):
                return STRAIGHT
            self.cut = None
            return self.go_home(game, pid)
        if own[p.pos] and not p.trail:
            if self.cut is None or self.rng.random() < 0.02:
                self.cut = self._plan(game, pid)
            if self.cut is not None:
                start, h = self.cut
                T = (start[0] + int(DIRS[h, 0]), start[1] + int(DIRS[h, 1]))
                goal = np.zeros_like(own)
                goal[T] = True
                blocked = ~own
                for side in ((h + 1) % 4, (h + 3) % 4):
                    x, y = T[0] + int(DIRS[side, 0]), T[1] + int(DIRS[side, 1])
                    if 0 <= x < game.size and 0 <= y < game.size:
                        blocked[x, y] = True
                blocked[T] = False
                a = bfs_first_action(game, pid, goal, blocked, self._order())
                if a is not None and game.is_safe(pid, a):
                    return a
                self.cut = None
        elif self.cut is not None and not p.trail:
            self.cut = None
        return super().act(game, pid)


class ProwlerBot(ChaserBot):
    name = "prowler"

    def __init__(self, prowl_prob=0.5, lurk_steps=40, max_trip=90, **kw):
        kw = {"chase_radius": 40, "chase_max_trail": 120, "vision": 25, "reaction": 3, **kw}
        super().__init__(**kw)
        self.prowl_prob = prowl_prob
        self.lurk_steps = lurk_steps
        self.max_trip = max_trip

    def reset(self, game, pid, rng):
        super().reset(game, pid, rng)
        self.target = None
        self.lurk_left = 0

    def _pick_target(self, game, pid):
        sizes = [(int(np.count_nonzero(game.owner == q.pid)), q.pid) for q in game.players
                 if q.alive and q.pid != pid]
        sizes = [x for x in sizes if x[0] > 0]
        if not sizes:
            return None
        _, victim = max(sizes)
        land = game.owner == victim
        from scipy.ndimage import binary_dilation
        ring = binary_dilation(land, iterations=3) & ~binary_dilation(land, iterations=2) & (game.owner != pid)
        return ring if ring.any() else None

    def act(self, game, pid):
        p = game.players[pid]
        own = game.owner == pid
        enemy_trail = (game.trail >= 0) & (game.trail != pid)
        r = p.pos[0]
        c = p.pos[1]
        v = self.vision
        sight = np.zeros_like(enemy_trail)
        sight[max(0, r - v) : r + v + 1, max(0, c - v) : c + v + 1] = True
        if (enemy_trail & sight).any() and len(p.trail) < self.chase_max_trail:
            a = super().act(game, pid)
            if self.seen_for > self.reaction:
                return a
        if own[p.pos] and not p.trail:
            if self.target is None and self.rng.random() < self.prowl_prob / 20:
                self.target, self.lurk_left = self._pick_target(game, pid), self.lurk_steps
            if self.target is None:
                return LoopBot.act(self, game, pid)
        if self.target is not None:
            if len(p.trail) > self.max_trip or self.lurk_left <= 0:
                self.target = None
                return self.go_home(game, pid)
            if self.target[p.pos] or int(np.abs(np.argwhere(self.target) - np.array(p.pos)).sum(1).min()) <= 1:
                self.lurk_left -= 1
                return PAUSE if game.is_safe(pid, PAUSE) else STRAIGHT
            a = bfs_first_action(game, pid, self.target, game.trail == pid, self._order())
            if a is not None and game.is_safe(pid, a):
                return a
            self.target = None
        return LoopBot.act(self, game, pid)
