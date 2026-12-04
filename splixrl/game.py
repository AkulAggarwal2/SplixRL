from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_fill_holes, label

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
DIRS = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=np.int64)

STRAIGHT, TURN_LEFT, TURN_RIGHT, PAUSE = 0, 1, 2, 3
N_ACTIONS = 3
N_ACTIONS_WITH_PAUSE = 4
EMPTY = -1


def heading_towards(a, b):
    step = (int(np.sign(b[0] - a[0])), int(np.sign(b[1] - a[1])))
    return [i for i in range(4) if (int(DIRS[i, 0]), int(DIRS[i, 1])) == step][0]


def turn(heading, action):
    if action == TURN_LEFT:
        return (heading + 3) % 4
    if action == TURN_RIGHT:
        return (heading + 1) % 4
    return heading


@dataclass
class Player:
    pid: int
    pos: tuple[int, int]
    heading: int
    alive: bool = True
    trail: list[tuple[int, int]] = field(default_factory=list)
    kills: int = 0
    death_cause: str | None = None
    killed_by: int | None = None
    steps_alive: int = 0
    paused: bool = False


@dataclass
class StepEvents:
    captured: dict[int, int] = field(default_factory=dict)
    lost: dict[int, int] = field(default_factory=dict)
    deaths: dict[int, str] = field(default_factory=dict)
    kills: dict[int, int] = field(default_factory=dict)


class SplixGame:
    def __init__(
        self,
        size=20,
        n_players=2,
        spawn_radius=2,
        min_spawn_gap=3,
        max_steps=None,
    ):
        self.size = size
        self.n_players = n_players
        self.spawn_radius = spawn_radius
        self.min_spawn_gap = min_spawn_gap
        self.max_steps = max_steps
        self.owner = np.full((size, size), EMPTY, dtype=np.int8)
        self.trail = np.full((size, size), EMPTY, dtype=np.int8)
        self.players = []
        self.t = 0

    def reset(self, rng):
        self.obs_memory = {}
        self.owner.fill(EMPTY)
        self.trail.fill(EMPTY)
        self.t = 0
        self.players = []
        s = self.spawn_radius
        for pid, (r, c) in enumerate(self._spawn_centers(rng)):
            self.owner[r - s : r + s + 1, c - s : c + s + 1] = pid
            self.players.append(Player(pid=pid, pos=(r, c), heading=int(rng.integers(4))))

    @staticmethod
    def capacity(size, spawn_radius=2, min_spawn_gap=3):
        lo, hi = spawn_radius + 1, size - spawn_radius - 2
        if hi < lo:
            return 0
        need = 2 * spawn_radius + 1 + min_spawn_gap
        per_side = (hi - lo) // need + 1
        return max(1, int(0.6 * per_side * per_side))

    def _spawn_centers(self, rng):
        s = self.spawn_radius
        lo, hi = s + 1, self.size - s - 2
        if hi < lo:
            raise ValueError(f"board size {self.size} too small for spawn radius {s}")
        need = 2 * s + 1 + self.min_spawn_gap
        for _ in range(300):
            centers = []
            for _ in range(self.n_players):
                for _ in range(60):
                    r, c = (int(x) for x in rng.integers(lo, hi + 1, size=2))
                    if all(max(abs(r - r2), abs(c - c2)) >= need for r2, c2 in centers):
                        centers.append((r, c))
                        break
            if len(centers) == self.n_players:
                return centers
        raise ValueError(
            f"could not place {self.n_players} players on a {self.size}x{self.size} board"
        )

    def respawn(self, pid, rng, tries=300):
        if self.players[pid].alive:
            return False
        s = self.spawn_radius
        lo, hi = s + 1, self.size - s - 2
        if hi < lo:
            return False
        need = 2 * s + 1 + self.min_spawn_gap
        free = (self.owner == EMPTY) & (self.trail == EMPTY)
        heads = [p.pos for p in self.players if p.alive]
        for _ in range(tries):
            r, c = (int(x) for x in rng.integers(lo, hi + 1, size=2))
            if not free[r - s : r + s + 1, c - s : c + s + 1].all():
                continue
            if any(max(abs(r - r2), abs(c - c2)) < need for r2, c2 in heads):
                continue
            self.owner[r - s : r + s + 1, c - s : c + s + 1] = pid
            self.players[pid] = Player(pid=pid, pos=(r, c), heading=int(rng.integers(4)))
            getattr(self, "obs_memory", {}).pop(pid, None)
            return True
        return False

    def in_bounds(self, r, c):
        return 0 <= r < self.size and 0 <= c < self.size

    def next_cell(self, pid, action):
        p = self.players[pid]
        if action == PAUSE:
            return p.pos, p.heading
        h = turn(p.heading, action)
        return (p.pos[0] + int(DIRS[h, 0]), p.pos[1] + int(DIRS[h, 1])), h

    def is_safe(self, pid, action):
        if action == PAUSE:
            return True
        (r, c), _ = self.next_cell(pid, action)
        return self.in_bounds(r, c) and int(self.trail[r, c]) != pid

    def territory(self, pid):
        return int(np.count_nonzero(self.owner == pid))

    def step(self, actions, rng=None):
        ev = StepEvents()
        alive = [p for p in self.players if p.alive]
        new_pos = {}
        new_head = {}
        for p in alive:
            a = int(actions[p.pid])
            if a == PAUSE:
                p.paused = True
                continue
            p.paused = False
            new_pos[p.pid], new_head[p.pid] = self.next_cell(p.pid, a)
        movers = [p for p in alive if p.pid in new_pos]
        deaths = {}
        def kill(victim, cause, killer=None):
            if victim not in deaths:
                deaths[victim] = (cause, killer)
        for pid, (r, c) in new_pos.items():
            if not self.in_bounds(r, c):
                kill(pid, "wall")
        by_cell = {}
        for pid, rc in new_pos.items():
            if pid not in deaths:
                by_cell.setdefault(rc, []).append(pid)
        for rc, pids in by_cell.items():
            if len(pids) > 1:
                safe = [q for q in pids if int(self.owner[rc]) == q]
                for q in pids:
                    if q not in safe:
                        kill(q, "head_on", safe[0] if safe else None)
        for i, p in enumerate(movers):
            for q in movers[i + 1 :]:
                if new_pos[p.pid] == q.pos and new_pos[q.pid] == p.pos:
                    p_safe = int(self.owner[q.pos]) == p.pid
                    q_safe = int(self.owner[p.pos]) == q.pid
                    if not p_safe:
                        kill(p.pid, "head_on", q.pid if q_safe else None)
                    if not q_safe:
                        kill(q.pid, "head_on", p.pid if p_safe else None)
        for pid, (r, c) in new_pos.items():
            if not self.in_bounds(r, c):
                continue
            j = int(self.trail[r, c])
            if j == EMPTY:
                continue
            if j == pid:
                kill(pid, "own_trail")
            else:
                kill(j, "trail_cut", pid)
        for victim, (cause, killer) in deaths.items():
            self._eliminate(victim, cause, killer, ev)
        survivors = [p for p in movers if p.alive]
        for p in alive:
            if p.alive and p.paused:
                p.steps_alive += 1
        if rng is not None and len(survivors) > 1:
            survivors = [survivors[i] for i in rng.permutation(len(survivors))]
        last_taker = {}
        for p in survivors:
            p.pos, p.heading = new_pos[p.pid], new_head[p.pid]
            p.steps_alive += 1
            if int(self.owner[p.pos]) == p.pid:
                if p.trail:
                    self._capture(p, ev, last_taker)
            else:
                self.trail[p.pos] = p.pid
                p.trail.append(p.pos)
        for p in self.players:
            if p.alive and self.territory(p.pid) == 0:
                self._eliminate(p.pid, "territory_lost", last_taker.get(p.pid), ev)
        self.t += 1
        return ev

    def _capture(self, p, ev, last_taker):
        mask = (self.owner == p.pid) | (self.trail == p.pid)
        enclosed = binary_fill_holes(mask) & ~mask
        if enclosed.any():
            n = self.size
            seeds = []
            for q in self.players:
                if not q.alive or q.pid == p.pid:
                    continue
                for r, c in [q.pos] + ([q.trail[0]] if q.trail else []):
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < n and 0 <= cc < n and enclosed[rr, cc]:
                            seeds.append((rr, cc))
            if seeds:
                labels, _ = label(enclosed)
                protected = np.unique([labels[cell] for cell in seeds])
                enclosed &= ~np.isin(labels, protected)
        gained = (enclosed | (self.trail == p.pid)) & (self.owner != p.pid)
        victims, counts = np.unique(self.owner[gained], return_counts=True)
        for v, n in zip(victims.tolist(), counts.tolist()):
            if v != EMPTY:
                ev.lost[v] = ev.lost.get(v, 0) + n
                last_taker[v] = p.pid
        self.owner[gained] = p.pid
        self.trail[self.trail == p.pid] = EMPTY
        p.trail.clear()
        ev.captured[p.pid] = ev.captured.get(p.pid, 0) + int(np.count_nonzero(gained))

    def _eliminate(self, pid, cause, killer, ev):
        p = self.players[pid]
        if not p.alive:
            return
        p.alive = False
        p.death_cause = cause
        p.killed_by = killer
        self.owner[self.owner == pid] = EMPTY
        self.trail[self.trail == pid] = EMPTY
        p.trail.clear()
        ev.deaths[pid] = cause
        if killer is not None and killer != pid:
            self.players[killer].kills += 1
            ev.kills[killer] = ev.kills.get(killer, 0) + 1

    def ansi(self):
        letters = "abcdefghijklmnopqrstuvwxyz"
        rows = []
        heads = {p.pos: p.pid for p in self.players if p.alive}
        for r in range(self.size):
            row = []
            for c in range(self.size):
                if (r, c) in heads:
                    row.append(str(heads[(r, c)] % 10))
                elif self.trail[r, c] != EMPTY:
                    row.append(letters[self.trail[r, c] % 26].upper())
                elif self.owner[r, c] != EMPTY:
                    row.append(letters[self.owner[r, c] % 26])
                else:
                    row.append(".")
            rows.append("".join(row))
        return "\n".join(rows)
