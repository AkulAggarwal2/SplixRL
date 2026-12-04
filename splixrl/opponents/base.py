import numpy as np

from ..game import N_ACTIONS


class Opponent:
    name = "base"

    def reset(self, game, pid, rng):
        self.rng = rng

    def act(self, game, pid):
        raise NotImplementedError


def safe_actions(game, pid):
    return [a for a in range(N_ACTIONS) if game.is_safe(pid, a)]


try:
    from numba import njit
except ImportError:
    njit = None

_DR = np.array([-1, 0, 1, 0], dtype=np.int64)
_DC = np.array([0, 1, 0, -1], dtype=np.int64)


def _bfs_core(r0, c0, heading, goal, blocked, order, dr, dc):
    n0, n1 = goal.shape
    visited = np.zeros((n0, n1), dtype=np.bool_)
    visited[r0, c0] = True
    cap = n0 * n1
    qr = np.empty(cap, dtype=np.int64)
    qc = np.empty(cap, dtype=np.int64)
    qa = np.empty(cap, dtype=np.int64)
    head = 0
    tail = 0
    for k in range(order.shape[0]):
        a = order[k]
        h = heading
        if a == 1:
            h = (heading + 3) % 4
        elif a == 2:
            h = (heading + 1) % 4
        r = r0 + dr[h]
        c = c0 + dc[h]
        if 0 <= r < n0 and 0 <= c < n1 and not blocked[r, c] and not visited[r, c]:
            if goal[r, c]:
                return a
            visited[r, c] = True
            qr[tail] = r
            qc[tail] = c
            qa[tail] = a
            tail += 1
    while head < tail:
        r = qr[head]
        c = qc[head]
        a = qa[head]
        head += 1
        for d in range(4):
            nr = r + dr[d]
            nc = c + dc[d]
            if 0 <= nr < n0 and 0 <= nc < n1 and not visited[nr, nc] and not blocked[nr, nc]:
                if goal[nr, nc]:
                    return a
                visited[nr, nc] = True
                qr[tail] = nr
                qc[tail] = nc
                qa[tail] = a
                tail += 1
    return -1


_bfs_fast = njit(cache=True)(_bfs_core) if njit is not None else _bfs_core


def bfs_first_action(
    game,
    pid,
    goal,
    blocked,
    order=None,
):
    p = game.players[pid]
    order_arr = np.asarray(order if order is not None else range(N_ACTIONS), dtype=np.int64)
    a = _bfs_fast(p.pos[0], p.pos[1], p.heading, np.ascontiguousarray(goal, dtype=np.bool_),
                  np.ascontiguousarray(blocked, dtype=np.bool_), order_arr, _DR, _DC)
    return None if a < 0 else int(a)
