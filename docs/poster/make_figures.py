"""Figures for the printed poster (docs/poster/poster.html), at print size and resolution.

    python docs/poster/make_figures.py

Reads the same files as splixrl.compare (results/round0_final/) plus the runs'
training-time evaluations (runs/*/seed*/eval.csv, not in git), and plays one
real game between the DDQN and PPO agents for the board picture.
"""

from __future__ import annotations

import csv
import glob
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent

from splixrl.compare import ALGOS, BOTS, algo_of, head_to_head, load, vs_bots  # noqa: E402

# Splix-style: player colours on the dark board, white text
COL = {"dyna": "#3D8BF2", "ddqn": "#F5922F", "ppo": "#35B85A", "bot": "#8C8480"}
DARKER = {"dyna": "#2563B8", "ddqn": "#C46A14", "ppo": "#22833D", "bot": "#625B57"}
LIGHTER = {"dyna": "#9CC4FA", "ddqn": "#FAC892", "ppo": "#9BE3AE"}
INK = "#FFFFFF"
plt.rcParams.update({
    "font.family": ["Avenir Next", "Helvetica Neue", "Arial"],
    "font.weight": "medium",
    "font.size": 17, "axes.titlesize": 20, "axes.labelsize": 17,
    "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15,
    "axes.edgecolor": "#6E6662", "axes.linewidth": 1.2, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.facecolor": "none", "figure.facecolor": "none", "savefig.transparent": True,
    "grid.color": "#FFFFFF",
})
ROUNDED = "Arial Rounded MT Bold"


def bars():
    rows = vs_bots(load(str(ROOT / "results/round0_final/*.csv")))
    fig, ax = plt.subplots(figsize=(5.9, 3.4))
    w = 0.2
    x = np.arange(len(BOTS))
    for i, (key, label) in enumerate(ALGOS):
        vals = [[float(r["win_rate"]) for r in rows[key][b]] for b in BOTS]
        m = [st.mean(v) for v in vals]
        s = [st.pstdev(v) for v in vals]
        ax.bar(x + (i - 1.5) * w, m, w * 0.92, yerr=s, capsize=4, color=COL[key], label=label,
               edgecolor=DARKER[key], linewidth=2.5, error_kw={"elinewidth": 1.8, "ecolor": "#FFFFFFCC"})
        for xi, mi in zip(x + (i - 1.5) * w, m):
            ax.text(xi, 0.03, f"{mi:.2f}", ha="center", va="bottom", color="white", fontsize=12,
                    fontfamily=ROUNDED, rotation=90)
    loop = [st.mean(float(r["win_rate"]) for r in rows["loop"][b]) for b in BOTS]
    ax.bar(x + 1.5 * w, loop, w * 0.92, color=COL["bot"], edgecolor=DARKER["bot"], linewidth=2.5, label="Loop bot")
    for xi, mi in zip(x + 1.5 * w, loop):
        ax.text(xi, mi + 0.02, f"{mi:.2f}", ha="center", va="bottom", color="#D8D2CE", fontsize=12, fontfamily=ROUNDED)
    ax.set_xticks(x, [f"Against\n{b}" for b in BOTS], fontsize=14, fontfamily=ROUNDED)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Win rate", fontsize=15)
    ax.tick_params(axis="y", labelsize=13)
    ax.yaxis.grid(True, alpha=0.12)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17), frameon=False, handlelength=0.9,
              columnspacing=0.9, handletextpad=0.4, fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "fig_bars.png", dpi=300)
    plt.close(fig)


def curves():
    """Win rate during training against loop and chaser, stacked to fit one poster column.

    Against random_safe all three pass 0.9 within about 20,000 steps, so it is left out."""
    runs = {"dyna": "runs/round0_reward2/dyna/seed*", "ddqn": "runs/round0/ddqn/seed*", "ppo": "runs/round0/ppo/seed*"}
    fig, axes = plt.subplots(2, 1, figsize=(5.9, 3.35), sharex=True)
    for ax, bot in zip(axes, BOTS[1:]):
        for key, label in ALGOS:
            series = []
            for d in sorted(glob.glob(str(ROOT / runs[key]))):
                f = Path(d) / "eval.csv"
                if not f.exists():
                    continue
                pts = sorted((int(r["step"]), float(r["win_rate"])) for r in csv.DictReader(open(f)) if r["opponent"] == bot)
                series.append(pts)
            if not series:
                continue
            steps = sorted({s for pts in series for s, _ in pts})
            grid = np.array([[dict(pts).get(s, np.nan) for s in steps] for pts in series])
            m, sd = np.nanmean(grid, 0), np.nanstd(grid, 0)
            xs = np.array(steps) / 1000
            ax.plot(xs, m, color=COL[key], lw=3, label=label, solid_capstyle="round")
            ax.fill_between(xs, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=COL[key], alpha=0.18, lw=0)
        ax.set_title(f"Against {bot}", loc="left", pad=4, fontsize=15, fontfamily=ROUNDED)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=13)
        ax.yaxis.grid(True, alpha=0.12)
    for ax in axes:
        ax.set_ylabel("Win rate", fontsize=14)
    axes[-1].set_xlabel("Training steps (thousands)", fontsize=15)
    # no legend: the colours match every other figure and the caption names them
    fig.tight_layout(h_pad=0.6)
    fig.savefig(OUT / "fig_curves.png", dpi=300)
    plt.close(fig)


def heatmap():
    h2h, _ = head_to_head(load(str(ROOT / "results/round0_final/h2h/*_games.csv")))
    keys = [k for k, _ in ALGOS]
    labels = [l for _, l in ALGOS]
    mat = np.full((3, 3), np.nan)
    margin = np.full((3, 3), np.nan)  # 95% interval around 0.5 for that many games
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            if (a, b) in h2h:
                mat[i, j] = h2h[(a, b)][0]
                margin[i, j] = 1.96 * np.sqrt(0.25 / h2h[(a, b)][1])
    fig, ax = plt.subplots(figsize=(5.9, 3.25))
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    for i in range(3):
        for j in range(3):
            v = mat[i, j]
            if np.isnan(v):
                face, edge, txt = "#4B4441", "#2E2927", ""
            elif abs(v - 0.5) <= margin[i, j]:  # within noise: neither side wins
                face, edge, txt = "#7A716C", "#4F4845", f"{v:.0%}"
            elif v > 0.5:
                face, edge, txt = COL[keys[i]], DARKER[keys[i]], f"{v:.0%}"
            else:
                face, edge, txt = "#5A524E", "#3A3431", f"{v:.0%}"
            ax.add_patch(FancyBboxPatch((j - 0.44, i - 0.44), 0.88, 0.80, boxstyle="round,pad=0,rounding_size=0.06", color=face, lw=0))
            ax.add_patch(FancyBboxPatch((j - 0.44, i + 0.30), 0.88, 0.10, boxstyle="round,pad=0,rounding_size=0.04", color=edge, lw=0))
            ax.text(j, i - 0.04, txt, ha="center", va="center", fontsize=26, color="white", fontfamily=ROUNDED)
    ax.set_xticks(range(3), labels, fontsize=15, fontfamily=ROUNDED)
    ax.set_yticks(range(3), labels, fontsize=15, fontfamily=ROUNDED)
    ax.set_xlabel("Against", fontsize=15)
    ax.set_ylabel("Games won by", fontsize=15)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    for i, key in enumerate(keys):
        ax.get_yticklabels()[i].set_color(COL[key])
        ax.get_xticklabels()[i].set_color(COL[key])
        pass
    fig.tight_layout()
    fig.savefig(OUT / "fig_h2h.png", dpi=300)
    plt.close(fig)


def behavior():
    """Won against lost games, and each algorithm's trip size (results/behavior/games.csv)."""
    rows = list(csv.DictReader(open(ROOT / "results/behavior/games.csv")))
    mean = lambda rs, k: st.mean(float(r[k]) for r in rs)
    WON, LOST = "#EDE6E1", "#7A716C"
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 2.55), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, (k, title) in zip(axes[:2], (("close_calls", "Steps with the enemy\nwithin 2 tiles of the trail"),
                                         ("max_trail", "Longest trail\n(tiles)"))):
        x = np.arange(2)
        for j, (won, colour, label) in enumerate(((1, WON, "Won games"), (0, LOST, "Lost games"))):
            vals = [mean([r for r in rows if r["opponent"] == o and int(r["won"]) == won], k) for o in ("loop", "chaser")]
            ax.bar(x + (j - 0.5) * 0.36, vals, 0.34, color=colour, label=label)
            for xi, v in zip(x + (j - 0.5) * 0.36, vals):
                ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=13, fontfamily=ROUNDED, color="white")
        ax.set_xticks(x, ["Against\nloop", "Against\nchaser"], fontsize=14, fontfamily=ROUNDED)
        ax.set_title(title, fontsize=15, fontfamily=ROUNDED, pad=8)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.margins(y=0.18)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=13, ncol=2, loc="upper left",
               bbox_to_anchor=(0.02, 1.0), handlelength=0.9)
    ax = axes[2]
    keys = [k for k, _ in ALGOS]
    vals = [mean([r for r in rows if r["algo"] == k], "trip_gain") for k in keys]
    ax.bar(range(3), vals, 0.6, color=[COL[k] for k in keys], edgecolor=[DARKER[k] for k in keys], linewidth=2.5)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=13, fontfamily=ROUNDED, color="white")
    ax.set_xticks(range(3), [l for _, l in ALGOS], fontsize=14, fontfamily=ROUNDED)
    for i, k in enumerate(keys):
        ax.get_xticklabels()[i].set_color(COL[k])
    ax.set_title("Tiles taken per trip\naway from home", fontsize=15, fontfamily=ROUNDED, pad=8)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.margins(y=0.18)
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig_behavior.png", dpi=300)
    plt.close(fig)


def board(rows: int = 9):
    """One real moment from a Double DQN vs PPO game, drawn the way the Splix client draws it.

    Sizes follow the open-source client (jespertheend/splix, client/src/main.js), where a tile
    is 10 units: empty tiles are a 7-unit square over a darker one offset by 1, land a 9-unit
    square over a darker one offset by 1, a trail a 6-unit round-capped line through the tile
    centres in the player's bright colour over a darker copy 1 unit down-right, with faint
    diagonal stripes multiplied over it, and a head a 6-unit-radius shaded circle."""
    from PIL import Image, ImageDraw

    from splixrl import SplixEnv
    from splixrl.evaluation import make_actor
    from splixrl.game import EMPTY

    best = None
    for seed in range(40):
        env = SplixEnv(size=20, opponents=["frozen:runs/round0/ppo/seed2/best.pt"], n_opponents=1, max_steps=500)
        a = make_actor(str(ROOT / "runs/round0/ddqn/seed1/best.pt"))
        obs, _ = env.reset(seed=500 + seed)
        a.reset(env, seed)
        done, t = False, 0
        while not done:
            obs, _, te, tr, _ = env.step(a.act(env, obs))
            done, t = te or tr, t + 1
            g = env.game
            if all(p.alive for p in g.players) and t > 60 and any(p.trail for p in g.players):
                score = min((g.owner == p.pid).sum() for p in g.players) + 2 * sum(len(p.trail) for p in g.players)
                if best is None or score > best[0]:
                    best = (score, g.owner.copy(), [(p.pid, p.pos, list(p.trail)) for p in g.players])
    _, owner, players = best
    n = owner.shape[0]
    key = {0: "ddqn", 1: "ppo"}
    hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    bright = {pid: hexrgb(COL[k]) for pid, k in key.items()}
    dark = {pid: hexrgb(DARKER[k]) for pid, k in key.items()}
    shine = {pid: tuple(min(255, int(v * 1.1) + 8) for v in bright[pid]) for pid in key}

    # crop to `rows` rows centred on the action (trails and heads)
    action = [r for _, _, tr in players for r, _ in tr] + [pos[0] for _, pos, _ in players]
    rows = min(rows, n)
    r0 = int(np.clip(round(np.mean(action)) - rows // 2, 0, n - rows))

    U = 36  # pixels per client unit at 2x supersampling (a tile is 10 units)
    img = Image.new("RGB", (n * 10 * U, rows * 10 * U), hexrgb("#3a342f"))
    d = ImageDraw.Draw(img)
    box = lambda c, r, off, size: (((c * 10 + off) * U, ((r - r0) * 10 + off) * U),
                                   ((c * 10 + off + size) * U - 1, ((r - r0) * 10 + off + size) * U - 1))
    for shadow in (True, False):
        for r in range(r0, r0 + rows):
            for c in range(n):
                o = owner[r, c]
                if o == EMPTY:
                    d.rectangle(box(c, r, 2 if shadow else 1, 7), fill=hexrgb("#2d2926" if shadow else "#4e463f"))
                else:
                    d.rectangle(box(c, r, 1 if shadow else 0, 9), fill=dark[o] if shadow else bright[o])

    def path(pid, pos, trail):
        """Tile centres from the land tile the trail left from to the head."""
        cells = list(trail)
        if cells[-1] != pos:
            cells.append(pos)
        r, c = cells[0]
        nxt = cells[1] if len(cells) > 1 else None
        back = [(r + (r - nxt[0]), c + (c - nxt[1]))] if nxt else []
        for cand in back + [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]:
            if 0 <= cand[0] < n and 0 <= cand[1] < n and owner[cand] == pid:
                cells.insert(0, cand)
                break
        return cells

    def stroke(draw, cells, off, colour):
        pts = [((c * 10 + off) * U, ((r - r0) * 10 + off) * U) for r, c in cells]
        w = 6 * U
        for a, b in zip(pts, pts[1:]):  # round caps and joins, as the client's lineCap/lineJoin
            draw.line([a, b], fill=colour, width=w)
        for x, y in pts:
            draw.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=colour)

    # diagonal stripes: in the client, white lines 5 units wide every 10 units along x,
    # running down-right, are drawn over a grey copy of the trail and multiplied in
    H, W = img.size[1], img.size[0]
    yy, xx = np.mgrid[0:H, 0:W] / U
    stripe = ((xx - yy) % 10) >= 5 * np.sqrt(2)  # the part the white lines miss
    for pid, pos, trail in players:
        if not trail:
            continue
        cells = path(pid, pos, trail)
        stroke(d, cells, 5, dark[pid])
        mask = Image.new("L", img.size, 0)
        stroke(ImageDraw.Draw(mask), cells, 4, 255)
        layer = Image.new("RGB", img.size, bright[pid])
        img.paste(layer, (0, 0), mask)
        m = (np.asarray(mask) > 127) & stripe
        arr = np.asarray(img).copy()
        arr[m] = (arr[m] * (0xC7 / 255)).astype(np.uint8)
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img)

    # heads: a darker circle 0.3 units down-right, then a shaded one 0.3 units up-left
    for pid, (r, c), _ in players:
        cx, cy = (c * 10 + 4.5) * U, ((r - r0) * 10 + 4.5) * U
        R = 6 * U
        s = 0.3 * U
        d.ellipse((cx + s - R, cy + s - R, cx + s + R, cy + s + R), fill=dark[pid])
        x0, y0 = int(cx - s - R), int(cy - s - R)
        size = int(2 * R) + 2
        gy, gx = np.mgrid[0:size, 0:size]
        gx = gx + x0 - (cx - s - 3 * U)
        gy = gy + y0 - (cy - s - 3 * U)
        t = np.clip(np.hypot(gx, gy) / R, 0, 1)[..., None]
        grad = (np.array(shine[pid]) * (1 - t) + np.array(bright[pid]) * t).astype(np.uint8)
        circ = Image.new("L", (size, size), 0)
        ImageDraw.Draw(circ).ellipse((cx - s - R - x0, cy - s - R - y0, cx - s + R - x0, cy - s + R - y0), fill=255)
        img.paste(Image.fromarray(grad, "RGB"), (x0, y0), circ)
        d = ImageDraw.Draw(img)

    out = img.resize((img.size[0] * 1800 // img.size[0], img.size[1] * 1800 // img.size[0]), Image.LANCZOS)
    out.save(OUT / "fig_board.png", dpi=(300, 300))


if __name__ == "__main__":
    bars()
    curves()
    heatmap()
    behavior()
    board()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("fig_*.png"))))
