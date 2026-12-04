import numpy as np

from .game import DIRS, EMPTY, PAUSE, STRAIGHT, TURN_LEFT, TURN_RIGHT, SplixGame, heading_towards
from .opponents.base import bfs_first_action, safe_actions

LOOP_SIZES = ((3, 3), (5, 4), (7, 5), (10, 6), (14, 8))
OPTIONS = tuple(
    ("loop", out, side, turn) for out, side in LOOP_SIZES for turn in (TURN_LEFT, TURN_RIGHT)
) + (("home",), ("reclaim",), ("attack",), ("ambush",)) + (
    ("open_loop",),
    ("safe_loop",),
    ("steal_edge",),
)
N_OPTIONS = len(OPTIONS)


def _strip_rate(strip, pos):
    _, start, _, side_len, out_len = strip
    walk = abs(start[0] - pos[0]) + abs(start[1] - pos[1])
    return side_len * out_len / (side_len + 2 * out_len + walk)


def _option_name(o):
    if o[0] != "loop":
        return o[0]
    side = "L" if o[3] == TURN_LEFT else "R"
    return f"loop {o[1]}x{o[2]} {side}"


OPTION_NAMES = tuple(_option_name(o) for o in OPTIONS)


def _open_space(game, pid, h, reach=18):
    p = game.players[pid]
    n = game.size
    dr, dc = int(DIRS[h, 0]), int(DIRS[h, 1])
    half = reach // 2
    cr, cc = p.pos[0] + dr * (half + 2), p.pos[1] + dc * (half + 2)
    r0 = max(0, cr - half)
    r1 = min(n, cr + half + 1)
    c0 = max(0, cc - half)
    c1 = min(n, cc + half + 1)
    if r0 >= r1 or c0 >= c1:
        return -1e9
    free = (game.owner[r0:r1, c0:c1] == EMPTY) & (game.trail[r0:r1, c0:c1] == EMPTY)
    score = float(free.sum())
    for r, c in _enemy_heads(game, pid):
        if r0 <= r < r1 and c0 <= c < c1:
            score -= 60.0
    return score


def _recently_lost(game, pid):
    mem = (getattr(game, "obs_memory", None) or {}).get(pid)
    if not mem or not mem.get("maps"):
        return np.zeros_like(game.owner, dtype=bool)
    old_own = mem["maps"][0][2]
    if old_own.shape != game.owner.shape:
        return np.zeros_like(game.owner, dtype=bool)
    return old_own & (game.owner != pid) & (game.owner != EMPTY)


def _enemy_edge(game, pid, h, lost, reach=8):
    p = game.players[pid]
    n = game.size
    dr, dc = int(DIRS[h, 0]), int(DIRS[h, 1])
    cr, cc = p.pos[0] + dr * (reach // 2 + 2), p.pos[1] + dc * (reach // 2 + 2)
    half = reach // 2 + 2
    r0 = max(0, cr - half)
    r1 = min(n, cr + half + 1)
    c0 = max(0, cc - half)
    c1 = min(n, cc + half + 1)
    if r0 >= r1 or c0 >= c1:
        return -1e9
    window = game.owner[r0:r1, c0:c1]
    enemy = (window != EMPTY) & (window != pid)
    score = float(enemy.sum()) + 2.0 * float((lost[r0:r1, c0:c1] & enemy).sum())
    for r, c in _enemy_heads(game, pid):
        if abs(r - cr) + abs(c - cc) <= reach + 4:
            score -= 80.0
    return score


def _free_run(game, pid, h, limit=20):
    p = game.players[pid]
    r, c = p.pos
    dr, dc = int(DIRS[h, 0]), int(DIRS[h, 1])
    run, seen_free = 0, False
    for _ in range(limit + 30):
        r, c = r + dr, c + dc
        if not (0 <= r < game.size and 0 <= c < game.size):
            break
        if game.owner[r, c] == pid and not seen_free:
            continue
        if game.trail[r, c] != EMPTY or (game.owner[r, c] != EMPTY and game.owner[r, c] != pid):
            break
        seen_free = True
        run += 1
        if run >= limit:
            break
    return run

MAX_OPTION_STEPS = 90
DEFEND_RADIUS = 15
DEFEND_RACE_ONLY = True
DEFEND_SLACK = 1
VIEW = 25
ORDER = [STRAIGHT, TURN_LEFT, TURN_RIGHT]


def _enemy_heads(game, pid, exclude=None):
    p = game.players[pid]
    heads = [q.pos for q in game.players
             if q.alive and q.pid != pid and getattr(q, "key", q.pid) != exclude
             and max(abs(q.pos[0] - p.pos[0]), abs(q.pos[1] - p.pos[1])) <= VIEW]
    return np.array(heads, dtype=np.int64).reshape(-1, 2)


MEMORY_TRUST = 30
MEMORY_APPROACH = True
MEMORY_SPEED = 0.5
BUDGET_SHARE = 0.8
IDLE_BUDGET = 12
UNSEEN_REACH = None
BELIEF_STALE = False
STALE_STEPS = 60
STALE_NEAR_GROWTH = True
UNKNOWN_OWNER = 126
CLIENT_VIEW = True
LAG_CAP = 0.1
UNSEEN_MARGIN = 5
NO_DOOMED_LOOPS = True
MIN_LOOP = 4
HUG_EDGE = True
BREAK_OUT = False
LAG_GUARD = True
SAFE_ATTACK = True
RACE_SLACK = 2
KILL_REFLEX = False
KILL_REACH = 12
STRIPS = True
VIEW_DEFEND = True
LAND_ALARM = False
ALARM_TILES = 5
ALARM_WINDOW = 20
ALARM_COOLDOWN = 60
PATROL_STEPS = 80
GROWTH_AGE = 30
MAX_STRIP = 24
MAX_DEPTH = 8
STRIP_SKIP_HOLES = True
GLOBAL_FILL = True
SAFE_STRIPS_KNOWN = False
SAFE_STRIPS_ON_SCREEN = False
SAFE_STRIPS = False
STRIP_EXPOSURE_WEIGHT = 0.5
CORNER_GAP = 3
STRIP_USE_CORNERS = True
STRIP_WINDOW = 25
STRIP_MAX_WALK = 50
STRIP_WALK_WEIGHT = 1.0
CUT_REFLEX = True
CLOSE_DENTS = True
MAX_CLOSE = 30
CLOSE_WINDOW = 60
FAILED_LINE_MEMORY = True
FAILED_LINE_COOLDOWN = 300
LINE_REACH_CHECK = True
CLOSE_GUARD_ENEMY_LAND = True
CLOSE_BUDGET_FACTOR = 1.0
CUT_SLACK = 1
BREAK_OUT_THRESHOLD = 2.0


def _enemy_reach(game, pid, exposed, exclude=None):
    best = None
    heads = _enemy_heads(game, pid, exclude)
    if len(heads):
        best = int(np.abs(exposed[:, None, :] - heads[None, :, :]).sum(2).min())
    mem = (getattr(game, "obs_memory", None) or {}).get(pid)
    if mem:
        clock = int(getattr(game, "clock", game.t))
        head = np.array(game.players[pid].pos)
        unseen = np.maximum(0, VIEW + 1 - UNSEEN_MARGIN - np.abs(exposed - head).max(1))
        headings = mem.get("heading", {})
        me_pos = np.array(game.players[pid].pos)
        for key, (pos, t) in mem.get("seen", {}).items():
            if exclude is not None and key == exclude:
                continue
            age = clock - t
            if 0 < age <= MEMORY_TRUST:
                speed = MEMORY_SPEED
                h = headings.get(key)
                if MEMORY_APPROACH and h is not None and float(DIRS[h] @ (me_pos - np.array(pos))) > 0:
                    speed = 1.0
                guess = np.abs(exposed - np.array(pos)).sum(1) - speed * age
                d = max(0, int(np.maximum(guess, unseen).min()))
                best = d if best is None else min(best, d)
    return best


def enclosure(game, pid):
    from scipy.ndimage import binary_fill_holes
    own = game.owner == pid
    if not own.any():
        return None
    cells = np.argwhere(own)
    r, c = cells[0]
    for q in game.players:
        if not q.alive or q.pid == pid:
            continue
        theirs = (game.owner == q.pid) | (game.trail == q.pid)
        if not (theirs[:r, c].any() and theirs[r + 1:, c].any() and theirs[r, :c].any() and theirs[r, c + 1:].any()):
            continue
        closed = binary_fill_holes(theirs)
        if closed[own].all():
            return q.pid, ~closed
    return None


def escape_margin(game, pid, exclude=None):
    p = game.players[pid]
    exposed = np.array([*p.trail, p.pos], dtype=np.int64).reshape(-1, 2)
    reach = _enemy_reach(game, pid, exposed, exclude)
    if reach is None:
        return 99.0
    own = game.owner == pid
    if own[p.pos]:
        home = 0
    else:
        cells = np.argwhere(own)
        home = int(np.abs(cells - np.array(p.pos)).sum(1).min()) if len(cells) else 99
    return float(reach - home)


def enemy_near(game, pid, radius):
    heads = _enemy_heads(game, pid)
    p = game.players[pid]
    return bool(len(heads)) and int(np.abs(heads - np.array(p.pos)).sum(1).min()) <= radius


class OptionRunner:
    def __init__(self, option, rng, lag=0.0, can_pause=True,
                 safety=6.0, lag_slack=30.0, defend=True):
        self.kind, *self.params = OPTIONS[option]
        self.option = option
        self.rng = rng
        self.can_pause = can_pause
        self.threshold = safety + lag_slack * min(lag, LAG_CAP)
        self.steps = 0
        self.phase = None
        self.left_home = False
        self.done = False
        self.aborted = False
        self.face = None
        self.defend = defend
        self.idle_guard = True
        self.idled_off = False
        self.defended = 0
        self.broke_out = False
        self.base_threshold = self.threshold
        self.prey = None
        self.cutting = None
        self.alarmed = False
        self.notes = []
        self.target = None
        self.patrol_kind = None

    def _near(self, game, pid, radius=2):
        n = game.size
        m = np.zeros((n, n), bool)
        for r, c in _enemy_heads(game, pid):
            m[max(0, r - radius) : r + radius + 1, max(0, c - radius) : c + radius + 1] = True
        return m

    def _route(self, game, pid, goal, blocked):
        near = self._near(game, pid)
        own = game.owner == pid
        a = bfs_first_action(game, pid, goal & ~near, blocked | (near & ~own), ORDER)
        if a is None:
            a = bfs_first_action(game, pid, goal, blocked, ORDER)
        return a

    def _go_home(self, game, pid):
        self.phase = "home"
        a = self._route(game, pid, game.owner == pid, game.trail == pid)
        if a is None:
            opts = safe_actions(game, pid)
            return int(self.rng.choice(opts)) if opts else STRAIGHT
        return a

    def _checked(self, game, pid, a):
        if a is None or not game.is_safe(pid, a):
            return self._go_home(game, pid)
        return a

    def _late_turn_fatal(self, game, pid, heading=None, pos=None):
        p = game.players[pid]
        h = p.heading if heading is None else heading
        r, c = p.pos if pos is None else pos
        r2, c2 = r + 2 * int(DIRS[h, 0]), c + 2 * int(DIRS[h, 1])
        if not (0 <= r2 < game.size and 0 <= c2 < game.size):
            return True
        return bool(game.trail[r2, c2] == pid)

    def _after(self, game, pid, a):
        p = game.players[pid]
        if a == STRAIGHT:
            h = p.heading
        elif a == TURN_LEFT:
            h = (p.heading + 3) % 4
        else:
            h = (p.heading + 1) % 4
        return h, (p.pos[0] + int(DIRS[h, 0]), p.pos[1] + int(DIRS[h, 1]))

    def _lag_safe(self, game, pid, a):
        if not LAG_GUARD or a not in (STRAIGHT, TURN_LEFT, TURN_RIGHT):
            return a
        h, nxt = self._after(game, pid, a)
        if not self._late_turn_fatal(game, pid, h, nxt):
            return a
        own = np.argwhere(game.owner == pid)
        p = game.players[pid]
        on_land = bool(game.owner[p.pos] == pid)
        best, best_key = a, None
        for t in (STRAIGHT, TURN_LEFT, TURN_RIGHT):
            if t == a or not game.is_safe(pid, t):
                continue
            h, nxt = self._after(game, pid, t)
            if self._late_turn_fatal(game, pid, h, nxt):
                continue
            d = int(np.abs(own - np.array(nxt)).sum(1).min()) if len(own) else 0
            leaves = on_land and game.owner[nxt] != pid
            key = (leaves, d)
            if best_key is None or key < best_key:
                best, best_key = t, key
        if best != a and on_land and best_key is not None and best_key[0]:
            self.notes.append("early-turn backstop had to step off my land")
        return best

    def _step_inside(self, game, pid):
        self.done = True
        for a in ORDER:
            if game.is_safe(pid, a) and game.owner[game.next_cell(pid, a)[0]] == pid:
                return a
        opts = safe_actions(game, pid)
        self.notes.append("no safe move stays on my land: stepping out")
        return opts[0] if opts else STRAIGHT

    def act(self, game, pid):
        a = self._act(game, pid)
        return a if a is None else self._lag_safe(game, pid, a)

    def _act(self, game, pid):
        if self.done:
            return None
        p = game.players[pid]
        if not p.alive:
            self.done = True
            return None
        at_home = bool(game.owner[p.pos] == pid)
        if not at_home:
            self.left_home = True
        elif self.left_home:
            self.done = True
            return None
        if self.steps >= MAX_OPTION_STEPS and at_home:
            self.done = True
            return None
        self.steps += 1
        if SAFE_ATTACK and self.kind == "attack":
            self.prey = self._race(game, pid)
        prey_key = self.prey[0] if self.prey is not None else None
        if self.kind == "cut" and self.cutting is not None:
            prey_key = self.cutting[4] if self._cut_race_ok(game, pid) else None
        if not at_home and (self.steps > MAX_OPTION_STEPS or
                            (p.trail and escape_margin(game, pid, prey_key) <= self.threshold)):
            if self.phase != "home":
                self.aborted = True
                if self.steps > MAX_OPTION_STEPS:
                    why = "out too long"
                else:
                    margin = escape_margin(game, pid, prey_key)
                    why = f"an enemy could reach my trail first (margin {margin:.0f} <= cushion {self.threshold:.1f})"
                self.notes.append(f"turning back at trail {len(p.trail)}: {why}")
            return self._go_home(game, pid)
        if self.defend:
            invader = self._invasion(game, pid, at_home)
            if invader is not None:
                if self.defended == 0:
                    mine_d, home_d = getattr(self, "defend_race", (None, None))
                    self.notes.append(f"defend reflex: going for an enemy trail on my land "
                                      f"(it's {mine_d} tiles away, its owner is {home_d} from home)")
                self.defended += 1
                if not at_home:
                    return self._go_home(game, pid)
                a = bfs_first_action(game, pid, invader, (game.owner != pid) | (game.trail == pid), ORDER)
                if a is not None and game.is_safe(pid, a):
                    return a
        if self.phase == "home":
            return self._go_home(game, pid)
        if LAND_ALARM and at_home and self.kind not in ("attack", "break_out", "patrol") and self.phase is None \
                and self._land_alarm(game, pid):
            self.kind, self.alarmed = "patrol", True
        if KILL_REFLEX and SAFE_ATTACK and at_home and self.kind not in ("attack", "break_out"):
            prey = self._race(game, pid)
            if prey is not None and int(np.abs(np.argwhere(prey[1]) - np.array(p.pos)).sum(1).min()) <= KILL_REACH:
                self.kind = "attack"
                self.prey = prey
                self.phase = None
                self.steps = 1
                self.killer = True
        if CUT_REFLEX and at_home and self.phase is None and self.kind not in ("attack", "cut", "break_out"):
            plan = self._plan_cut(game, pid)
            if plan is not None:
                start, h, gain, line, key = plan
                walk = int(abs(start[0] - p.pos[0]) + abs(start[1] - p.pos[1]))
                strip = self._plan_strip(game, pid) if STRIPS else None
                strip_rate = 0.0
                if strip is not None:
                    strip_rate = _strip_rate(strip, p.pos)
                if gain / (len(line) + 1 + walk) >= strip_rate:
                    self.kind, self.cutting = "cut", plan
                else:
                    self.cutting = None
        if BREAK_OUT and at_home and self.phase is None and self.kind != "break_out":
            enc = enclosure(game, pid)
            if enc is not None:
                self.kind = "break_out"
                self.target = enc[1]
                self.broke_out = True
                self.threshold = min(self.base_threshold, BREAK_OUT_THRESHOLD)
        if STRIPS and at_home and self.phase is None and self.kind in ("loop", "open_loop", "safe_loop"):
            plan = self._plan_strip(game, pid)
            if plan is not None:
                self.kind, self.strip = "strip", plan
            if CLOSE_DENTS:
                close = self._plan_close(game, pid)
                if close is not None:
                    start, h, gain, line, _ = close
                    walk = int(abs(start[0] - p.pos[0]) + abs(start[1] - p.pos[1]))
                    rate = gain / (len(line) + 1 + walk)
                    strip_rate = 0.0
                    if plan is not None:
                        strip_rate = _strip_rate(plan, p.pos)
                    if rate > strip_rate:
                        self.kind, self.cutting = "cut", close
        if at_home and self.idle_guard and self.kind in ("home", "ambush", "attack") and self.phase is None \
                and self._nothing_to_wait_for(game, pid):
            self.notes.append(f"idle guard: {self.kind} -> open_loop (budget {self._budget(game, pid):.0f})")
            self.kind = "open_loop"
            self.idled_off = True
        return getattr(self, "_opt_" + self.kind)(game, pid, at_home)

    def _nothing_to_wait_for(self, game, pid):
        if IDLE_BUDGET is None:
            return not self._threat_near(game, pid)
        enemy_trail = (game.trail != EMPTY) & (game.trail != pid)
        if enemy_trail.any():
            p = game.players[pid]
            if int(np.abs(np.argwhere(enemy_trail) - np.array(p.pos)).sum(1).min()) <= VIEW:
                return False
        return self._budget(game, pid) >= IDLE_BUDGET

    def _threat_near(self, game, pid, radius=VIEW):
        p = game.players[pid]
        reach = _enemy_reach(game, pid, np.array([p.pos], dtype=np.int64))
        enemy_trail = (game.trail != EMPTY) & (game.trail != pid)
        if enemy_trail.any():
            d = int(np.abs(np.argwhere(enemy_trail) - np.array(p.pos)).sum(1).min())
            if d <= VIEW:
                return True
        return reach is not None and reach <= radius

    def _invasion(self, game, pid, at_home):
        own = game.owner == pid
        invader = (game.trail != EMPTY) & (game.trail != pid) & own
        p = game.players[pid]
        if VIEW_DEFEND and invader.any():
            r, c = p.pos
            sight = np.zeros_like(invader)
            sight[max(0, r - VIEW) : r + VIEW + 1, max(0, c - VIEW) : c + VIEW + 1] = True
            invader &= sight
        if not invader.any():
            return None
        me = np.array(p.pos)
        detour = 0
        if not at_home:
            cells = np.argwhere(own)
            detour = int(np.abs(cells - me).sum(1).min()) if len(cells) else 99
        worth = np.zeros_like(invader)
        for q in game.players:
            if not q.alive or q.pid == pid:
                continue
            theirs = invader & (game.trail == q.pid)
            if not theirs.any():
                continue
            mine_d = detour + int(np.abs(np.argwhere(theirs) - me).sum(1).min())
            their_land = np.argwhere(game.owner == q.pid)
            home_d = int(np.abs(their_land - np.array(q.pos)).sum(1).min()) if len(their_land) else 99
            if DEFEND_RACE_ONLY:
                ok = mine_d + DEFEND_SLACK <= home_d
            else:
                ok = mine_d <= DEFEND_RADIUS or mine_d <= home_d + 2
            if ok:
                worth |= theirs
                self.defend_race = (mine_d, home_d)
        return worth if worth.any() else None

    def _plan_adaptive(self, game, pid):
        p = game.players[pid]
        scores = [_open_space(game, pid, h) for h in range(4)]
        d = int(np.argmax(scores))
        left_h, right_h = (d + 3) % 4, (d + 1) % 4
        turn = TURN_LEFT if scores[left_h] >= scores[right_h] else TURN_RIGHT
        run = _free_run(game, pid, d)
        side_run = _free_run(game, pid, left_h if turn == TURN_LEFT else right_h)
        if self.kind == "open_loop":
            out = int(np.clip(0.6 * run, 3, 14))
        else:
            heads = _enemy_heads(game, pid)
            e = int(np.abs(heads - np.array(p.pos)).sum(1).min()) if len(heads) else 99
            out = int(np.clip((e - 4) // 2, 2, 10))
            out = min(out, max(2, int(0.6 * run)))
        side = int(np.clip(min(0.8 * out, max(3, 0.6 * side_run)), 2, 10))
        self.kind = "loop"
        self.params = [out, side, turn]
        self.face = d

    def _opt_open_loop(self, game, pid, at_home):
        self._plan_adaptive(game, pid)
        return self._opt_loop(game, pid, at_home)

    _opt_safe_loop = _opt_open_loop

    def _opt_steal_edge(self, game, pid, at_home):
        lost = _recently_lost(game, pid)
        scores = [_enemy_edge(game, pid, h, lost) for h in range(4)]
        d = int(np.argmax(scores))
        if scores[d] <= 3:
            self.kind = "safe_loop"
            return self._opt_open_loop(game, pid, at_home)
        left_h, right_h = (d + 3) % 4, (d + 1) % 4
        if _enemy_edge(game, pid, left_h, lost) >= _enemy_edge(game, pid, right_h, lost):
            turn = TURN_LEFT
        else:
            turn = TURN_RIGHT
        self.kind = "loop"
        self.params = [4, 7, turn]
        self.face = d
        return self._opt_loop(game, pid, at_home)

    def _opt_loop(self, game, pid, at_home):
        out, side, turn = self.params
        p = game.players[pid]
        if at_home:
            if NO_DOOMED_LOOPS and self._budget(game, pid) < MIN_LOOP:
                return self._step_inside(game, pid)
            outside = (game.owner != pid) & (game.trail < 0)
            if self.face is not None:
                dr, dc = int(DIRS[self.face, 0]), int(DIRS[self.face, 1])
                rr, cc = np.mgrid[0 : game.size, 0 : game.size]
                ahead = (rr - p.pos[0]) * dr + (cc - p.pos[1]) * dc >= 1
                a = self._route(game, pid, outside & ahead, np.zeros_like(outside))
                if a is not None:
                    return self._checked(game, pid, a)
            return self._checked(game, pid, self._route(game, pid, outside, np.zeros_like(outside)))
        if self.phase is None and self.face is not None and p.heading != self.face:
            diff = (self.face - p.heading) % 4
            if not p.trail or len(p.trail) <= 2:
                return self._checked(game, pid, TURN_RIGHT if diff in (1, 2) else TURN_LEFT)
        if self.phase is None:
            out, side = self._fit_budget(game, pid, out, side)
            self.params = [out, side, turn]
            self.phase, self.left = "out", out - 1
        if self.phase == "out":
            if self.left > 0 and not (LAG_GUARD and self._late_turn_fatal(game, pid)):
                self.left -= 1
                return self._checked(game, pid, STRAIGHT)
            self.phase, self.left = "side", side - 1
            if HUG_EDGE:
                turn = self._hugging_turn(game, pid, side, turn)
            return self._checked(game, pid, turn)
        if self.phase == "side":
            if self.left > 0 and not (LAG_GUARD and self._late_turn_fatal(game, pid)):
                self.left -= 1
                return self._checked(game, pid, STRAIGHT)
        return self._go_home(game, pid)

    def _budget(self, game, pid):
        p = game.players[pid]
        reach = _enemy_reach(game, pid, np.array([p.pos], dtype=np.int64))
        if reach is None:
            if UNSEEN_REACH is None:
                return 99.0
            reach = UNSEEN_REACH
        return BUDGET_SHARE * (reach - self.threshold)

    def _hugging_turn(self, game, pid, side, turn):
        p = game.players[pid]
        own = np.argwhere(game.owner == pid)
        if not len(own):
            return turn
        best, best_d = turn, None
        for t in (turn, TURN_LEFT if turn == TURN_RIGHT else TURN_RIGHT):
            h = (p.heading + (3 if t == TURN_LEFT else 1)) % 4
            end = np.array(p.pos) + side * DIRS[h]
            if not (0 <= end[0] < game.size and 0 <= end[1] < game.size) or not game.is_safe(pid, t):
                continue
            d = int(np.abs(own - end).sum(1).min())
            if best_d is None or d < best_d:
                best, best_d = t, d
        return best

    def _fit_budget(self, game, pid, out, side):
        p = game.players[pid]
        reach = _enemy_reach(game, pid, np.array([p.pos], dtype=np.int64))
        if reach is None:
            return out, side
        budget = BUDGET_SHARE * (reach - self.threshold)
        if out + side <= budget:
            return out, side
        b = int(max(0.0, budget))
        side2 = min(side, max(2, b // 2))
        return min(out, max(2, b - side2)), side2

    def _opt_break_out(self, game, pid, at_home):
        p = game.players[pid]
        if at_home and self.phase is None:
            if self._budget(game, pid) < 1:
                return self._step_inside(game, pid)
            self.phase = "go"
        if self.phase == "go":
            if self.target[p.pos]:
                return self._go_home(game, pid)
            return self._checked(game, pid, self._route(game, pid, self.target, game.trail == pid))
        return self._go_home(game, pid)

    def _plan_strip(self, game, pid):
        p = game.players[pid]
        n = game.size
        own = game.owner == pid
        budget = self._budget(game, pid)
        if budget < MIN_LOOP:
            return None
        d_cap = int(np.clip(budget // 2, 2, MAX_DEPTH))
        me = np.array(p.pos)
        enemy_on_screen = len(_enemy_heads(game, pid)) > 0
        enemy_known = _enemy_reach(game, pid, np.array([p.pos], dtype=np.int64)) is not None
        R = max(VIEW, STRIP_WINDOW)
        r0, r1 = max(0, me[0] - R), min(n, me[0] + R + 1)
        c0, c1 = max(0, me[1] - R), min(n, me[1] + R + 1)
        local = own[r0:r1, c0:c1]
        if not local.any():
            return None
        lc = np.argwhere(local) + np.array([r0, c0])
        if GLOBAL_FILL:
            lc = np.argwhere(own)
        area0 = len(lc)
        inside = None
        if STRIP_SKIP_HOLES:
            from scipy.ndimage import binary_fill_holes
            inside = binary_fill_holes(own) & ~own
        lo0, hi0 = lc.min(0), lc.max(0)
        rr, cc = np.mgrid[0:n, 0:n]
        window = np.zeros_like(own)
        window[r0:r1, c0:c1] = True
        busy = game.trail != EMPTY
        for q in game.players:
            if q.alive and q.pid != pid:
                busy[q.pos] = True
        best, best_score = None, 0.0
        for h in range(4):
            dr, dc = int(DIRS[h, 0]), int(DIRS[h, 1])
            nb_in = (rr + dr >= 0) & (rr + dr < n) & (cc + dc >= 0) & (cc + dc < n)
            nb_own = np.roll(own, (-dr, -dc), axis=(0, 1)) & nb_in
            frontier = own & nb_in & ~nb_own & window
            if not frontier.any():
                continue
            axis = 1 if dr != 0 else 0
            cells = np.argwhere(frontier)
            for fixed in np.unique(cells[:, 1 - axis]):
                along = np.sort(cells[cells[:, 1 - axis] == fixed][:, axis])
                runs, start = [], along[0]
                for a, b in zip(along[:-1], along[1:]):
                    if b != a + 1:
                        runs.append((start, a))
                        start = b
                runs.append((start, along[-1]))
                for lo, hi in runs:
                    L = int(hi - lo + 1)
                    if L < 3:
                        continue
                    near_lo = abs(int(lo) - int(me[axis])) <= abs(int(hi) - int(me[axis]))
                    cap = int(np.clip(budget - 2, 3, MAX_STRIP))
                    if L > cap:
                        lo, hi = (lo, lo + cap - 1) if near_lo else (hi - cap + 1, hi)
                        L = cap
                    S_lo = (int(fixed), int(lo)) if axis == 1 else (int(lo), int(fixed))
                    p_lo = (0, 1) if axis == 1 else (1, 0)
                    d = 0
                    for k in range(1, d_cap + 1):
                        band = [(S_lo[0] + k * dr + j * p_lo[0], S_lo[1] + k * dc + j * p_lo[1]) for j in range(L)]
                        if not all(1 <= x < n - 1 and 1 <= y < n - 1 for x, y in band):
                            break
                        if any(busy[x, y] for x, y in band):
                            break
                        d = k
                    if d < 2:
                        continue
                    if inside is not None and inside[S_lo[0] + dr, S_lo[1] + dc]:
                        continue
                    far_lo = (S_lo[0] + d * dr + (L - 1) * p_lo[0], S_lo[1] + d * dc + (L - 1) * p_lo[1])
                    lo1 = np.minimum(np.minimum(lo0, S_lo), far_lo)
                    hi1 = np.maximum(np.maximum(hi0, S_lo), far_lo)
                    corners = np.array([S_lo, far_lo])
                    band_lo, band_hi = corners.min(0), corners.max(0)
                    band_own = own[band_lo[0] : band_hi[0] + 1, band_lo[1] : band_hi[1] + 1]
                    gained = L * d - int(np.count_nonzero(band_own))
                    if gained < 4:
                        continue
                    fill = (area0 + gained) / float(np.prod(hi1 - lo1 + 1))
                    for s_along, step in ((int(lo), 1), (int(hi), -1)):
                        S = (int(fixed), s_along) if axis == 1 else (s_along, int(fixed))
                        pdir = (0, step) if axis == 1 else (step, 0)
                        ph = [i for i in range(4) if (int(DIRS[i, 0]), int(DIRS[i, 1])) == pdir][0]
                        beyond = [(S[0] + k * dr + L * pdir[0], S[1] + k * dc + L * pdir[1]) for k in range(1, d + 1)]
                        closes = STRIP_USE_CORNERS and all(0 <= x < n and 0 <= y < n and own[x, y] for x, y in beyond)
                        options = [(h, S, ph, L, d, d + L + (0 if closes else d))]
                        if STRIP_USE_CORNERS:
                            for g in range(0, CORNER_GAP + 1):
                                side = []
                                gap = []
                                for k in range(1, d + 1):
                                    side.append((S[0] + k * dr - (g + 1) * pdir[0], S[1] + k * dc - (g + 1) * pdir[1]))
                                    for j in range(1, g + 1):
                                        gap.append((S[0] + k * dr - j * pdir[0], S[1] + k * dc - j * pdir[1]))
                                if not all(0 <= x < n and 0 <= y < n for x, y in side + gap):
                                    break
                                if any(busy[x, y] for x, y in gap):
                                    break
                                if all(own[x, y] for x, y in side):
                                    options.append((ph, side[-1], (h + 2) % 4, d + 1, L + g, L + g + d))
                                    break
                        for h1, S1, turn_to, side_len, out_len, trail in options:
                            if (SAFE_STRIPS or (SAFE_STRIPS_ON_SCREEN and enemy_on_screen)
                                    or (SAFE_STRIPS_KNOWN and enemy_known)) and trail > budget:
                                continue
                            walk = int(np.abs(np.array(S1) - me).sum())
                            if walk > STRIP_MAX_WALK:
                                continue
                            cost = trail * (1 + STRIP_EXPOSURE_WEIGHT) + STRIP_WALK_WEIGHT * walk
                            score = gained / cost * fill * fill
                            if score > best_score:
                                turn = TURN_RIGHT if turn_to == (h1 + 1) % 4 else TURN_LEFT
                                best, best_score = (h1, S1, turn, side_len, out_len), score
        return best

    def _opt_strip(self, game, pid, at_home):
        h, start, turn, side_len, out_len = self.strip
        p = game.players[pid]
        if at_home:
            if self.phase not in (None, "to_start"):
                return self._go_home(game, pid)
            self.phase = "to_start"
            T = (start[0] + int(DIRS[h, 0]), start[1] + int(DIRS[h, 1]))
            goal = np.zeros_like(game.owner, dtype=bool)
            goal[T] = True
            blocked = game.owner != pid
            for side in ((h + 1) % 4, (h + 3) % 4):
                x, y = T[0] + int(DIRS[side, 0]), T[1] + int(DIRS[side, 1])
                if 0 <= x < game.size and 0 <= y < game.size:
                    blocked[x, y] = True
            blocked[T] = False
            blocked |= game.trail == pid
            if tuple(p.pos) == tuple(start) and self._budget(game, pid) < max(MIN_LOOP, out_len + 2):
                return self._step_inside(game, pid)
            a = bfs_first_action(game, pid, goal, blocked, ORDER)
            if a is None or self.steps > STRIP_MAX_WALK + 5:
                self.kind = "open_loop"
                return self._opt_open_loop(game, pid, at_home)
            return self._checked(game, pid, a)
        if self.phase == "to_start":
            self.phase, self.left = "out", out_len - 1
        if self.phase == "out":
            if self.left > 0 and not (LAG_GUARD and self._late_turn_fatal(game, pid)):
                self.left -= 1
                return self._checked(game, pid, STRAIGHT)
            self.phase, self.left = "side", side_len - 2
            return self._checked(game, pid, turn)
        if self.phase == "side":
            if self.left > 0 and not (LAG_GUARD and self._late_turn_fatal(game, pid)):
                self.left -= 1
                return self._checked(game, pid, STRAIGHT)
        return self._go_home(game, pid)

    def _land_alarm(self, game, pid):
        count = getattr(game, "land_count", None)
        if count is None:
            count = int(np.count_nonzero(game.owner == pid))
        store = getattr(game, "obs_memory", None)
        if store is None:
            store = game.obs_memory = {}
        mem = store.setdefault(pid, {"seen": {}, "maps": []})
        hist = mem.setdefault("land", [])
        clock = int(getattr(game, "clock", game.t))
        if not hist or hist[-1][0] != clock:
            hist.append((clock, count))
        del hist[: max(0, len(hist) - ALARM_WINDOW)]
        if clock % 10 == 0:
            self._other_land(game, pid)
        if len(hist) < 2 or max(c for _, c in hist) - count < ALARM_TILES:
            return False
        if self._invasion(game, pid, True) is not None or len(_enemy_heads(game, pid)):
            return False
        if clock - mem.get("patrol_t", -10**9) < ALARM_COOLDOWN:
            return False
        mem["patrol_t"] = clock
        return True

    def _other_land(self, game, pid):
        own = game.owner == pid
        land = game.owner != EMPTY
        hint = getattr(game, "land_hint", None)
        if hint is not None and hint.shape == land.shape:
            land = land | hint
        other = land & ~own
        mem = game.obs_memory.setdefault(pid, {"seen": {}, "maps": []})
        snaps = mem.setdefault("other", [])
        clock = int(getattr(game, "clock", game.t))
        if not snaps or clock - snaps[-1][0] >= 10:
            snaps.append((clock, other.copy()))
        while len(snaps) > 1 and clock - snaps[1][0] >= GROWTH_AGE:
            snaps.pop(0)
        old = snaps[0][1] if snaps[0][1].shape == other.shape else other
        return other, other & ~old

    def _opt_patrol(self, game, pid, at_home):
        from scipy.ndimage import binary_dilation
        p = game.players[pid]
        if not at_home or self.steps > PATROL_STEPS:
            return self._go_home(game, pid) if not at_home else self._step_inside(game, pid)
        own = game.owner == pid
        r, c = p.pos
        out_of_view = np.ones_like(own)
        out_of_view[max(0, r - VIEW + 3) : r + VIEW - 2, max(0, c - VIEW + 3) : c + VIEW - 2] = False
        if self.target is None:
            other, grown = self._other_land(game, pid)
            far = own & out_of_view
            approaching = far & binary_dilation(grown, iterations=3)
            touching = far & binary_dilation(other, iterations=1)
            self.target = next((m for m in (approaching, touching, far) if m.any()), None)
            if self.target is None:
                self.patrol_kind = None
            elif approaching.any():
                self.patrol_kind = "approaching"
            elif touching.any():
                self.patrol_kind = "touching"
            else:
                self.patrol_kind = "inside"
        if self.target is None or self.target[p.pos]:
            return self._step_inside(game, pid)
        a = bfs_first_action(game, pid, self.target, ~own | (game.trail == pid), ORDER)
        if a is None or not game.is_safe(pid, a):
            return self._step_inside(game, pid)
        return a

    def _plan_close(self, game, pid):
        from scipy.ndimage import binary_fill_holes, label
        p = game.players[pid]
        n = game.size
        budget = self._budget(game, pid)
        if budget < MIN_LOOP:
            return None
        me = np.array(p.pos)
        R = max(VIEW, CLOSE_WINDOW)
        r0, r1 = max(0, me[0] - R), min(n, me[0] + R + 1)
        c0, c1 = max(0, me[1] - R), min(n, me[1] + R + 1)
        own = (game.owner == pid)[r0:r1, c0:c1]
        if not own.any():
            return None
        busy = (game.trail != EMPTY)[r0:r1, c0:c1].copy()
        heads = []
        for q in game.players:
            if q.alive and q.pid != pid:
                if r0 <= q.pos[0] < r1 and c0 <= q.pos[1] < c1:
                    busy[q.pos[0] - r0, q.pos[1] - c0] = True
                for cell in [q.pos] + ([q.trail[0]] if q.trail else []):
                    heads.append((cell[0] - r0, cell[1] - c0))
        vr0, vr1 = max(0, me[0] - VIEW) - r0, min(n, me[0] + VIEW + 1) - r0
        vc0, vc1 = max(0, me[1] - VIEW) - c0, min(n, me[1] + VIEW + 1) - c0
        max_len = int(min(MAX_CLOSE, CLOSE_BUDGET_FACTOR * budget))
        H, W = own.shape
        best, best_rate = None, 0.0
        def on_screen(cell):
            return vr0 <= cell[0] < vr1 and vc0 <= cell[1] < vc1
        for axis in (0, 1):
            for k in range(vr0, vr1) if axis == 0 else range(vc0, vc1):
                row = own[k, :] if axis == 0 else own[:, k]
                idx = np.flatnonzero(row)
                for a, b in zip(idx[:-1], idx[1:]):
                    gap = int(b - a - 1)
                    if gap < 2 or gap > max_len:
                        continue
                    end_a, end_b = ((k, int(a)), (k, int(b))) if axis == 0 else ((int(a), k), (int(b), k))
                    if not (on_screen(end_a) or on_screen(end_b)):
                        continue
                    cells = [(k, j) if axis == 0 else (j, k) for j in range(a + 1, b)]
                    if any(busy[c] for c in cells):
                        continue
                    if CLOSE_GUARD_ENEMY_LAND and not self._may_cross(game, pid, [(x + r0, y + c0) for x, y in cells]):
                        continue
                    if LINE_REACH_CHECK and not self._line_safe(game, pid, [(x + r0, y + c0) for x, y in cells]):
                        continue
                    mask = own.copy()
                    for c in cells:
                        mask[c] = True
                    enclosed = binary_fill_holes(mask) & ~mask
                    if enclosed.any() and heads:
                        labels, _ = label(enclosed)
                        prot = set()
                        for x, y in heads:
                            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                if 0 <= x + dx < H and 0 <= y + dy < W:
                                    prot.add(labels[x + dx, y + dy])
                        prot.discard(0)
                        if prot:
                            enclosed &= ~np.isin(labels, list(prot))
                    gain = int(np.count_nonzero(enclosed)) + gap
                    if gain < 2 * gap + 4:
                        continue
                    ends = [e for e in (end_a, end_b) if on_screen(e)] or [end_a, end_b]
                    ends = [(x + r0, y + c0) for x, y in ends]
                    start = min(ends, key=lambda e: abs(e[0] - me[0]) + abs(e[1] - me[1]))
                    ends = [(x + r0, y + c0) for x, y in (end_a, end_b)]
                    other = ends[1] if start == ends[0] else ends[0]
                    walk = int(abs(start[0] - me[0]) + abs(start[1] - me[1]))
                    rate = gain / (gap + 1 + walk)
                    if rate > best_rate:
                        h = heading_towards(start, other)
                        if FAILED_LINE_MEMORY and _bad_line(game, pid, start, h):
                            continue
                        line = [(x + r0, y + c0) for x, y in cells]
                        if start != ends[0]:
                            line = line[::-1]
                        best, best_rate = (start, h, gain, line, None), rate
        return best

    def _line_safe(self, game, pid, cells):
        line = np.array(cells, dtype=np.int64).reshape(-1, 2)
        reach = _enemy_reach(game, pid, line)
        return reach is None or reach - self.threshold > len(cells) + 1

    def _line_safe_except(self, game, pid, cells, owner):
        line = np.array(cells, dtype=np.int64).reshape(-1, 2)
        reach = _enemy_reach(game, pid, line, exclude=getattr(owner, "key", owner.pid))
        return reach is None or reach - self.threshold > len(cells) + 1

    def _may_cross(self, game, pid, cells):
        owners = {int(game.owner[c]) for c in cells} - {EMPTY, pid}
        if not owners:
            return True
        line = np.array(cells, dtype=np.int64)
        me = game.players[pid].pos
        for o in owners:
            q = game.players[o] if 0 <= o < len(game.players) else None
            if q is None or not q.alive or max(abs(q.pos[0] - me[0]), abs(q.pos[1] - me[1])) > VIEW:
                if sum(1 for c in cells if game.owner[c] == o) > 2:
                    return False
                continue
            d = int(np.abs(line - np.array(q.pos)).sum(1).min())
            if d <= len(cells) + 1 + CUT_SLACK:
                return False
        return True

    def _plan_cut(self, game, pid):
        from .opponents.bots import plan_cut
        def winnable(line, q):
            d = int(np.abs(np.array(line) - np.array(q.pos)).sum(1).min())
            return d > len(line) + 1 + CUT_SLACK
        def winnable_and_safe(line, q):
            return winnable(line, q) and (not LINE_REACH_CHECK or self._line_safe_except(game, pid, line, q))
        plan = plan_cut(game, pid, reach=VIEW, ok=winnable_and_safe)
        if plan is None or (FAILED_LINE_MEMORY and _bad_line(game, pid, plan[0], plan[1])):
            return None
        start, h, gain, line, owner_pid = plan
        q = game.players[owner_pid]
        self.cutting = (start, h, gain, line, getattr(q, "key", q.pid))
        if not self._cut_race_ok(game, pid, at_start=True):
            self.cutting = None
            return None
        return self.cutting

    def _cut_race_ok(self, game, pid, at_start=False):
        start, h, gain, line, key = self.cutting
        q = next((q for q in game.players if q.alive and getattr(q, "key", q.pid) == key), None)
        if q is None:
            return True
        p = game.players[pid]
        cells = np.array(line if at_start else [*p.trail, p.pos, *line[len(p.trail):]], dtype=np.int64).reshape(-1, 2)
        left = len(line) + 1 - (0 if at_start else len(p.trail))
        d = int(np.abs(cells - np.array(q.pos)).sum(1).min())
        return d > left + CUT_SLACK

    def _opt_cut(self, game, pid, at_home):
        start, h, gain, line, key = self.cutting
        p = game.players[pid]
        if at_home:
            if self.phase not in (None, "to_start"):
                return self._go_home(game, pid)
            if not self._cut_race_ok(game, pid, at_start=True) or self.steps > 60:
                return self._step_inside(game, pid)
            if key is None and self._budget(game, pid) < (len(line) + 1) / 2:
                return self._step_inside(game, pid)
            if LINE_REACH_CHECK and key is None and not self._line_safe(game, pid, line):
                return self._step_inside(game, pid)
            self.phase = "to_start"
            T = (start[0] + int(DIRS[h, 0]), start[1] + int(DIRS[h, 1]))
            goal = np.zeros_like(game.owner, dtype=bool)
            goal[T] = True
            blocked = game.owner != pid
            for side in ((h + 1) % 4, (h + 3) % 4):
                x, y = T[0] + int(DIRS[side, 0]), T[1] + int(DIRS[side, 1])
                if 0 <= x < game.size and 0 <= y < game.size:
                    blocked[x, y] = True
            blocked[T] = False
            blocked |= game.trail == pid
            a = bfs_first_action(game, pid, goal, blocked, ORDER)
            if a is None:
                return self._step_inside(game, pid)
            return self._checked(game, pid, a)
        self.phase = "across"
        if p.heading == h and game.is_safe(pid, STRAIGHT) and len(p.trail) <= len(line):
            return STRAIGHT
        return self._go_home(game, pid)

    def _opt_home(self, game, pid, at_home):
        return self._step_inside(game, pid) if at_home else self._go_home(game, pid)

    def _opt_reclaim(self, game, pid, at_home):
        from .obs import cheap_land
        p = game.players[pid]
        if self.phase is None:
            from scipy.ndimage import binary_fill_holes
            own = game.owner == pid
            cheap = cheap_land(game, own, p.pos)
            pockets = binary_fill_holes(own) & ~own & (game.owner != EMPTY)
            r, c = p.pos
            near = np.zeros_like(own)
            near[max(0, r - VIEW) : r + VIEW + 1, max(0, c - VIEW) : c + VIEW + 1] = True
            cheap = cheap | (pockets & near)
            if not cheap.any():
                self.kind, self.params = "loop", [3, 3, TURN_LEFT]
                return self._opt_loop(game, pid, at_home)
            self.target, self.phase = cheap, "go"
        if self.phase == "go":
            if not at_home and self.target[p.pos]:
                return self._go_home(game, pid)
            return self._checked(game, pid, self._route(game, pid, self.target, game.trail == pid))
        return self._go_home(game, pid)

    def _race(self, game, pid):
        p = game.players[pid]
        me = np.array(p.pos)
        mine = np.array([*p.trail, p.pos], dtype=np.int64).reshape(-1, 2)
        best, best_d = None, None
        for q in game.players:
            if not q.alive or q.pid == pid or max(abs(q.pos[0] - p.pos[0]), abs(q.pos[1] - p.pos[1])) > VIEW:
                continue
            theirs = np.argwhere(game.trail == q.pid)
            if not len(theirs):
                continue
            my_d = int(np.abs(theirs - me).sum(1).min())
            land = np.argwhere(game.owner == q.pid)
            home = int(np.abs(land - np.array(q.pos)).sum(1).min()) if len(land) else 99
            hit = int(np.abs(mine - np.array(q.pos)).sum(1).min())
            if my_d > VIEW or my_d + RACE_SLACK > min(home, hit):
                continue
            if best_d is None or my_d < best_d:
                best, best_d = (getattr(q, "key", q.pid), game.trail == q.pid), my_d
        return best

    def _opt_attack(self, game, pid, at_home):
        p = game.players[pid]
        if SAFE_ATTACK:
            if self.prey is not None and self.steps <= 40:
                a = bfs_first_action(game, pid, self.prey[1], game.trail == pid, ORDER)
                if a is not None and game.is_safe(pid, a):
                    return a
            return self._step_inside(game, pid) if at_home else self._go_home(game, pid)
        enemy_trail = (game.trail != EMPTY) & (game.trail != pid)
        if enemy_trail.any() and self.steps <= 40:
            cells = np.argwhere(enemy_trail)
            if int(np.abs(cells - np.array(p.pos)).sum(1).min()) <= VIEW:
                a = bfs_first_action(game, pid, enemy_trail, game.trail == pid, ORDER)
                if a is not None and game.is_safe(pid, a):
                    return a
        return self._step_inside(game, pid) if at_home else self._go_home(game, pid)

    def _opt_ambush(self, game, pid, at_home):
        if not at_home:
            return self._go_home(game, pid)
        if self.can_pause and enemy_near(game, pid, 8):
            self.done = True
            return PAUSE
        return self._step_inside(game, pid)


import gymnasium as gym


class OptionsEnv(gym.Wrapper):
    def __init__(self, env, gamma=0.995, safety=6.0, lag_slack=30.0):
        super().__init__(env)
        self.gamma = gamma
        self.safety = safety
        self.lag_slack = lag_slack
        self.action_space = gym.spaces.Discrete(N_OPTIONS)
        self._rng = np.random.default_rng(0)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._rng = np.random.default_rng(int(self.env.np_random.integers(2**31)))
        return obs, info

    def step(self, option):
        base = self.env.unwrapped
        run = OptionRunner(int(option), self._rng, lag=getattr(base, "lag_prob", 0.0),
                           can_pause=getattr(base, "allow_pause", False), safety=self.safety, lag_slack=self.lag_slack)
        total = 0.0
        disc = 1.0
        k = 0
        obs = None
        term = False
        trunc = False
        info = {}
        base.lazy_obs = True
        while True:
            a = run.act(base.game, 0)
            if a is None:
                if k > 0:
                    break
                a = STRAIGHT if base.game.is_safe(0, STRAIGHT) else (safe_actions(base.game, 0) or [STRAIGHT])[0]
            obs, r, term, trunc, info = self.env.step(a)
            total += disc * r
            disc *= self.gamma
            k += 1
            if term or trunc:
                break
        base.lazy_obs = False
        obs = base._obs()
        info = dict(info)
        info.update(option_disc=disc, option_steps=k, option_aborted=run.aborted)
        return obs, total, term, trunc, info


def _map_land(game, pid):
    return int(np.count_nonzero(game.owner == pid))


def _bad_line(game, pid, start, h):
    mem = (getattr(game, "obs_memory", None) or {}).get(pid) or {}
    until = mem.get("bad_lines", {}).get((tuple(start), int(h)))
    return until is not None and int(getattr(game, "clock", game.t)) < until


def client_view(game, pid, store):
    from .game import Player
    n = game.size
    me = game.players[pid]
    belief = store.get("owner")
    if belief is None or belief.shape != game.owner.shape:
        belief = store["owner"] = np.full_like(game.owner, EMPTY)
    r, c = me.pos
    r0 = max(0, r - VIEW)
    r1 = min(n, r + VIEW + 1)
    c0 = max(0, c - VIEW)
    c1 = min(n, c + VIEW + 1)
    belief[r0:r1, c0:c1] = game.owner[r0:r1, c0:c1]
    seen_t = store.get("seen_t")
    if seen_t is None or seen_t.shape != game.owner.shape:
        seen_t = store["seen_t"] = np.full(game.owner.shape, -10**9, dtype=np.int64)
    clock = int(getattr(game, "clock", game.t))
    seen_t[r0:r1, c0:c1] = clock
    true_count = int(np.count_nonzero(game.owner == pid))
    if BELIEF_STALE:
        mine = belief == pid
        land_now = game.owner != EMPTY
        snaps = store.setdefault("minimap", [])
        if not snaps or clock - snaps[-1][0] >= 10:
            snaps.append((clock, land_now.copy()))
        while len(snaps) > 1 and clock - snaps[1][0] >= GROWTH_AGE:
            snaps.pop(0)
        if int(np.count_nonzero(mine)) - true_count >= ALARM_TILES:
            stale = mine & (clock - seen_t > STALE_STEPS)
            if STALE_NEAR_GROWTH and stale.any():
                from scipy.ndimage import binary_dilation
                grown = land_now & ~snaps[0][1]
                near = stale & binary_dilation(grown, iterations=10)
                if near.any():
                    stale = near
            belief[stale] = UNKNOWN_OWNER
    v = SplixGame.__new__(SplixGame)
    v.__dict__.update({k: val for k, val in game.__dict__.items() if k not in ("owner", "trail", "players")})
    v.owner = belief.copy()
    v.trail = np.full_like(game.trail, EMPTY)
    v.trail[game.trail == pid] = pid
    players = []
    for q in game.players:
        if q.pid == pid:
            players.append(q)
            continue
        seen = q.alive and max(abs(q.pos[0] - r), abs(q.pos[1] - c)) <= VIEW
        if seen:
            players.append(q)
            v.trail[game.trail == q.pid] = q.pid
        else:
            players.append(Player(pid=q.pid, pos=q.pos, heading=q.heading, alive=False))
    v.players = players
    v.land_hint = game.owner != EMPTY
    v.land_count = true_count
    v.obs_memory = store.setdefault("memory", {})
    return v


class OptionsActor:
    def __init__(self, agent, name="options", deterministic=True):
        self.agent = agent
        self.name = name
        self.deterministic = deterministic
        cfg = agent.options or {}
        self.safety = cfg.get("safety", 6.0)
        self.lag_slack = cfg.get("lag_slack", 30.0)
        self.run = None
        self.rng = np.random.default_rng(0)
        self.chosen = []
        self.explain = False
        self.client_view = CLIENT_VIEW
        self.view_store = {}

    def _explain(self, game, pid, option):
        r = self.run
        p = game.players[pid]
        reach = _enemy_reach(game, pid, np.array([p.pos], dtype=np.int64))
        size = ""
        if r.kind == "strip":
            size = f" {r.strip[3]} long x {r.strip[4]} deep"
        elif r.kind in ("loop", "open_loop", "safe_loop") and r.params:
            size = f" {r.params[0]} out x {r.params[1]} along"
        elif r.kind == "cut":
            size = f" across {len(r.cutting[3])}, takes {r.cutting[2]}"
        picked = OPTION_NAMES[option] if option < len(OPTION_NAMES) else option
        print(f"[plan] {r.kind}{size} (picked {picked}) | budget {r._budget(game, pid):.0f} tiles, "
              f"cushion {r.threshold:.1f} (lag {float(getattr(game, 'lag_estimate', 0.0)):.2f}), "
              f"nearest known enemy {'none' if reach is None else reach} tiles, "
              f"on screen {len(_enemy_heads(game, pid))}", flush=True)

    def _judge_last_line(self, game, pid):
        started = getattr(self, "line_started", None)
        self.line_started = None
        if started is None or not FAILED_LINE_MEMORY:
            return
        start, h, expected, count0 = started
        got = _map_land(game, pid) - count0
        if got < 0.3 * expected:
            mem = None
            if getattr(game, "obs_memory", None) is not None:
                mem = game.obs_memory.setdefault(pid, {"seen": {}, "maps": []})
            if mem is not None:
                clock = int(getattr(game, "clock", game.t))
                mem.setdefault("bad_lines", {})[(tuple(start), int(h))] = clock + FAILED_LINE_COOLDOWN
                if self.explain:
                    print(f"[plan] that line took {got} of the {expected} planned: "
                          f"not trying it again for {FAILED_LINE_COOLDOWN} steps", flush=True)

    def _explain_progress(self, game, pid, kind0, finished):
        r = self.run
        p = game.players[pid]
        self.trail_max = max(getattr(self, "trail_max", 0), len(p.trail))
        if r.kind != kind0:
            size = ""
            if r.kind == "strip":
                size = f" {r.strip[3]} long x {r.strip[4]} deep"
            elif r.kind == "cut" and r.cutting is not None:
                size = f" across {len(r.cutting[3])}, takes {r.cutting[2]}"
            print(f"[plan]   -> now {r.kind}{size}", flush=True)
        for note in r.notes[getattr(self, "notes_shown", 0):]:
            print(f"[plan]   {note}", flush=True)
        self.notes_shown = len(r.notes)
        if finished:
            gained = _map_land(game, pid) - getattr(self, "land_at_start", _map_land(game, pid))
            print(f"[plan]   done: longest trail {self.trail_max}, land {gained:+d}", flush=True)

    def reset(self, env, seed):
        self.run = None
        self.rng = np.random.default_rng(seed)
        self.view_store = {}
        self.line_started = None

    def act(self, env, obs=None, pid=0):
        from .obs import build_obs
        game = env.game
        if self.client_view:
            game = client_view(game, pid, self.view_store)
        if self.run is not None:
            kind0 = self.run.kind
            a = self.run.act(game, pid)
            if self.explain:
                self._explain_progress(game, pid, kind0, finished=a is None)
            if a is not None:
                from .obs import update_memory
                update_memory(game, pid, self.agent.obs_config)
                return a
        self._judge_last_line(game, pid)
        o = build_obs(game, pid, self.agent.obs_config)
        option = int(self.agent.act(o, deterministic=self.deterministic))
        self.chosen.append(option)
        lag = float(getattr(game, "lag_estimate", 0.0))
        self.run = OptionRunner(option, self.rng, lag=lag, can_pause=getattr(env, "allow_pause", True),
                                safety=self.safety, lag_slack=self.lag_slack)
        self.trail_max = 0
        self.notes_shown = 0
        self.land_at_start = _map_land(game, pid)
        a = self.run.act(game, pid)
        if self.run.kind == "cut" and self.run.cutting is not None:
            self.line_started = (self.run.cutting[0], self.run.cutting[1], self.run.cutting[2], _map_land(game, pid))
        if self.explain:
            self._explain(game, pid, option)
            for note in self.run.notes:
                print(f"[plan]   {note}", flush=True)
            self.notes_shown = len(self.run.notes)
        if a is None:
            a = STRAIGHT if game.is_safe(pid, STRAIGHT) else (safe_actions(game, pid) or [STRAIGHT])[0]
        return a


def make_options_env(gamma=0.995, safety=6.0, lag_slack=30.0, **env_kwargs):
    from .env import SplixEnv
    return OptionsEnv(SplixEnv(**env_kwargs), gamma=gamma, safety=safety, lag_slack=lag_slack)
