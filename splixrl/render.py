import numpy as np


BASE_COLORS = np.array(
    [
        (124, 34, 230),
        (214, 40, 57),
        (230, 190, 40),
        (40, 160, 70),
        (30, 140, 220),
        (240, 120, 30),
        (230, 50, 140),
        (40, 190, 180),
    ],
    dtype=np.float32,
)
BACKGROUND = np.array((62, 56, 52), np.float32)
GRID_LINE = np.array((48, 43, 40), np.float32)
WALL = np.array((20, 18, 17), np.float32)


def player_color(pid):
    return BASE_COLORS[pid % len(BASE_COLORS)]


def render_rgb(
    game,
    cell=16,
    focus=None,
    radius=None,
):
    n = game.size
    if focus is None or radius is None:
        r0 = 0
        c0 = 0
        r1 = n
        c1 = n
        origin = (0, 0)
        h = w = n
    else:
        fr, fc = int(focus[0]), int(focus[1])
        rad = max(0, int(radius))
        h = w = 2 * rad + 1
        r0, c0 = max(0, fr - rad), max(0, fc - rad)
        r1, c1 = min(n, fr + rad + 1), min(n, fc + rad + 1)
        origin = (r0 - (fr - rad), c0 - (fc - rad))
    owner = game.owner[r0:r1, c0:c1]
    trail = game.trail[r0:r1, c0:c1]
    img = np.empty((h, w, 3), np.float32)
    img[:] = WALL if focus is not None else BACKGROUND
    view = img[origin[0] : origin[0] + (r1 - r0), origin[1] : origin[1] + (c1 - c0)]
    view[:] = BACKGROUND
    for pid in range(game.n_players):
        col = player_color(pid)
        view[owner == pid] = col * 0.85
        view[trail == pid] = col * 0.55 + 255 * 0.45
    big = np.repeat(np.repeat(img, cell, 0), cell, 1)
    if cell >= 6:
        big[::cell, :] = GRID_LINE
        big[:, ::cell] = GRID_LINE
    for p in game.players:
        if not p.alive:
            continue
        r, c = p.pos
        rr, cc = r - (r0 - origin[0]), c - (c0 - origin[1])
        if not (0 <= rr < h and 0 <= cc < w):
            continue
        y, x = rr * cell, cc * cell
        m = max(1, cell // 8)
        big[y + m : y + cell - m, x + m : x + cell - m] = player_color(p.pid) * 0.6
        k = max(1, cell // 3)
        big[y + k : y + cell - k, x + k : x + cell - k] = 255
    out = np.empty((big.shape[0] + 4, big.shape[1] + 4, 3), np.float32)
    out[:] = WALL
    out[2:-2, 2:-2] = big
    return out.clip(0, 255).astype(np.uint8)
