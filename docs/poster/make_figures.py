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
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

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
    ax.bar(x + 1.5 * w, loop, w * 0.92, color=COL["bot"], edgecolor=DARKER["bot"], linewidth=2.5, label="loop bot")
    for xi, mi in zip(x + 1.5 * w, loop):
        ax.text(xi, mi + 0.02, f"{mi:.2f}", ha="center", va="bottom", color="#D8D2CE", fontsize=12, fontfamily=ROUNDED)
    ax.set_xticks(x, [f"vs {b}" for b in BOTS], fontsize=15, fontfamily=ROUNDED)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("win rate", fontsize=15)
    ax.tick_params(axis="y", labelsize=13)
    ax.yaxis.grid(True, alpha=0.12)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17), frameon=False, handlelength=0.9,
              columnspacing=0.9, handletextpad=0.4, fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "fig_bars.png", dpi=300)
    plt.close(fig)


def curves():
    runs = {"dyna": "runs/round0_reward2/dyna/seed*", "ddqn": "runs/round0/ddqn/seed*", "ppo": "runs/round0/ppo/seed*"}
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.3), sharey=True)
    for ax, bot in zip(axes, BOTS):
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
            ax.plot(xs, m, color=COL[key], lw=3.5, label=label, solid_capstyle="round")
            ax.fill_between(xs, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=COL[key], alpha=0.18, lw=0)
        ax.set_title(f"vs {bot}", pad=8, fontfamily=ROUNDED)
        ax.set_xlabel("training steps (thousands)")
        ax.set_ylim(0, 1.02)
        ax.yaxis.grid(True, alpha=0.12)
    axes[0].set_ylabel("win rate")
    # no legend: the colours match every other figure and the caption names them
    fig.tight_layout()
    fig.savefig(OUT / "fig_curves.png", dpi=300)
    plt.close(fig)


def heatmap():
    h2h, _ = head_to_head(load(str(ROOT / "results/round0_final/h2h/*_games.csv")))
    keys = [k for k, _ in ALGOS]
    labels = [l for _, l in ALGOS]
    mat = np.full((3, 3), np.nan)
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            if (a, b) in h2h:
                mat[i, j] = h2h[(a, b)][0]
    fig, ax = plt.subplots(figsize=(5.9, 4.1))
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    for i in range(3):
        for j in range(3):
            v = mat[i, j]
            if np.isnan(v):
                face, edge, txt = "#4B4441", "#2E2927", ""
            elif v >= 0.5:
                face, edge, txt = COL[keys[i]], DARKER[keys[i]], f"{v:.0%}"
            else:
                face, edge, txt = "#5A524E", "#3A3431", f"{v:.0%}"
            ax.add_patch(FancyBboxPatch((j - 0.44, i - 0.44), 0.88, 0.80, boxstyle="round,pad=0,rounding_size=0.06", color=face, lw=0))
            ax.add_patch(FancyBboxPatch((j - 0.44, i + 0.30), 0.88, 0.10, boxstyle="round,pad=0,rounding_size=0.04", color=edge, lw=0))
            ax.text(j, i - 0.04, txt, ha="center", va="center", fontsize=26, color="white", fontfamily=ROUNDED)
    ax.set_xticks(range(3), labels, fontsize=15, fontfamily=ROUNDED)
    ax.set_yticks(range(3), labels, fontsize=15, fontfamily=ROUNDED)
    ax.set_xlabel("against", fontsize=15)
    ax.set_ylabel("games won by", fontsize=15)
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


def board():
    """One real moment from a Double DQN vs PPO game, drawn in Splix's look."""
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
                    best = (score, g.owner.copy(), g.trail.copy(), [(p.pid, p.pos, p.heading) for p in g.players])
    _, owner, trail, heads = best
    n = owner.shape[0]
    land = {0: COL["ddqn"], 1: COL["ppo"]}
    dark = {0: DARKER["ddqn"], 1: DARKER["ppo"]}
    light = {0: LIGHTER["ddqn"], 1: LIGHTER["ppo"]}
    # crop to 15 rows centred on the action (trails and heads)
    action = [r for r, c in np.argwhere(trail != EMPTY)] + [pos[0] for _, pos, _ in heads]
    rows = min(15, n)
    r0 = int(np.clip(round(np.mean(action)) - rows // 2, 0, n - rows))
    fig = plt.figure(figsize=(6, 6 * rows / n))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(r0 + rows - 0.5, r0 - 0.5)
    ax.axis("off")
    ax.add_patch(Rectangle((-0.5, -0.5), n, n, color="#3A3431"))
    for r in range(n):
        for c in range(n):
            o = owner[r, c]
            if o == EMPTY:
                ax.add_patch(FancyBboxPatch((c - 0.36, r - 0.36), 0.72, 0.72, boxstyle="round,pad=0,rounding_size=0.08",
                                            color="#4B4441", lw=0))
                ax.add_patch(Rectangle((c - 0.36, r + 0.28), 0.72, 0.08, color="#2E2927", lw=0))
            else:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color=dark[o], lw=0))
                ax.add_patch(FancyBboxPatch((c - 0.44, r - 0.46), 0.88, 0.84, boxstyle="round,pad=0,rounding_size=0.05",
                                            color=land[o], lw=0))
    for r in range(n):
        for c in range(n):
            t = trail[r, c]
            if t != EMPTY:  # striped trail, as in the game
                ax.add_patch(Rectangle((c - 0.34, r - 0.34), 0.68, 0.68, facecolor=land[t], edgecolor=dark[t],
                                       hatch="///", lw=0))
    for pid, (r, c), _ in heads:
        ax.add_patch(Circle((c, r + 0.06), 0.5, color="#00000040", lw=0))
        ax.add_patch(Circle((c, r), 0.48, color=dark[pid], lw=0))
        ax.add_patch(Circle((c - 0.1, r - 0.1), 0.2, color="#FFFFFF55", lw=0))
    fig.savefig(OUT / "fig_board.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    bars()
    curves()
    heatmap()
    board()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("fig_*.png"))))
