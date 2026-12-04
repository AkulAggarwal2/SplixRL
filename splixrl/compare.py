"""The final Round 0 comparison: table and figures from the evaluation files.

    python -m splixrl.compare

Reads ``results/round0_final/*.csv`` (each agent and bot against the bots, the
same 100 games per opponent, made with ``splixrl.evaluate``) and
``results/round0_final/h2h/*.csv`` (frozen agents against each other), and writes

    results/round0_final.md       the tables
    plots/round0_final_bars.png   win rate against each bot, mean +- std over seeds
    plots/round0_head_to_head.png who beats whom, frozen against each other

See README "Final comparison" for the commands that made the inputs.
"""

from __future__ import annotations

import collections
import csv
import glob
import statistics as st
from pathlib import Path

ALGOS = (("dyna", "Dyna"), ("ddqn", "Double DQN"), ("ppo", "PPO"))
BOTS = ("random_safe", "loop", "chaser")
COLORS = {"dyna": "#1f77b4", "ddqn": "#ff7f0e", "ppo": "#2ca02c"}


def algo_of(name: str) -> str:
    for key, _ in ALGOS:
        if key in name:
            return key
    return name


def load(pattern: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows += list(csv.DictReader(open(f)))
    return rows


def vs_bots(rows):
    """{algo or bot: {bot: [win rate per seed]}}, plus per-seed rows."""
    table = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        table[algo_of(r["actor"])][r["opponent"]].append(r)
    return table


def head_to_head(games):
    """Seat-balanced scores from per-game rows of both directions.

    The acting agent always sits in seat 0 (its spawn and turn order), which is
    an advantage, so X vs frozen Y and Y vs frozen X are combined: every game
    counts for both algorithms, a 1-v-1 loss for one is a win for the other, a
    draw is half each. Returns ({(x, y): (x's score, games)}, seat-0 win rate)."""
    score = collections.defaultdict(float)
    count = collections.Counter()
    seat0 = []
    for r in games:
        a, b = algo_of(r["actor"]), algo_of(r["opponent"])
        o = r["outcome"]
        s_a = 1.0 if o == "win" else 0.5 if o == "draw" else 0.0
        score[(a, b)] += s_a
        score[(b, a)] += 1.0 - s_a
        count[(a, b)] += 1
        count[(b, a)] += 1
        seat0.append(s_a)
    out = {k: (score[k] / count[k], count[k]) for k in count}
    return out, (st.mean(seat0) if seat0 else None)


def head_to_head_verdict(h2h) -> str:
    """Which pairs differ by more than chance: a score counts as a real win when it is outside the 95% interval
    around 0.5 for that many games."""
    import math

    clear, even = [], []
    labels = dict(ALGOS)
    keys = [k for k, _ in ALGOS]
    for i, x in enumerate(keys):
        for y in keys[i + 1:]:
            if (x, y) not in h2h:
                continue
            s, n = h2h[(x, y)]
            margin = 1.96 * math.sqrt(0.25 / n)
            if abs(s - 0.5) <= margin:
                even.append(f"{labels[x]} and {labels[y]} are within noise of each other ({s:.2f}, margin ±{margin:.2f})")
            else:
                win, lose, sc = (x, y, s) if s > 0.5 else (y, x, 1 - s)
                clear.append(f"{labels[win]} beats {labels[lose]} ({sc:.2f})")
    out = "; ".join(clear + even) + "."
    return out[0].upper() + out[1:] + " No algorithm beats both others, so head-to-head play gives no ranking."


def mean_std(vals):
    return (st.mean(vals), st.pstdev(vals)) if len(vals) > 1 else (vals[0], 0.0)


def main() -> None:
    bots = vs_bots(load("results/round0_final/*.csv"))
    h2h, seat0 = head_to_head(load("results/round0_final/h2h/*_games.csv"))
    lines = ["# Round 0: final comparison", "",
             "Same games for everyone: 100 per bot opponent, seeds 10000-10099, 20×20 board, 1 opponent, 500 steps, reward v2. "
             "Each algorithm: its best checkpoint (by training-time evaluation) for seeds 0, 1, 2. Mean ± std over the 3 seeds.", "",
             "| | win rate vs random_safe | vs loop | vs chaser | territory held (share of board) |", "|---|---|---|---|---|"]
    for key, label in (("random_safe", "random_safe bot"), ("loop", "loop bot")) + ALGOS:
        cells = []
        for b in BOTS:
            m, s = mean_std([float(r["win_rate"]) for r in bots[key][b]])
            cells.append(f"{m:.2f} ± {s:.2f}" if key in dict(ALGOS) else f"{m:.2f}")
        terr = st.mean(float(r["territory_frac"]) for b in BOTS for r in bots[key][b])
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {terr:.3f} |")
    lines += ["", "Per seed (win rate vs random_safe / loop / chaser):", ""]
    for key, label in ALGOS:
        per = collections.defaultdict(dict)
        for b in BOTS:
            for r in bots[key][b]:
                per[r["actor"]][b] = float(r["win_rate"])
        lines.append(f"* {label}: " + ", ".join(
            f"{a.split('/')[-2] if '/' in a else a} {'/'.join(f'{per[a][b]:.2f}' for b in BOTS)}" for a in sorted(per)))
    if h2h:
        lines += ["", "## Head to head (frozen agents against each other)", "",
                  "Every pair plays both ways round (each algorithm as the acting agent against the other frozen): all 3 × 3 seed "
                  "pairs, 20 games each way, seeds 30000+, so 360 games per pair. Score = share of those games the row algorithm wins "
                  "(a win: the opponent dies, or the row agent holds more land when time runs out). Both seats count equally "
                  f"(the acting seat won {seat0:.0%} of all games, so there is no seat advantage to speak of). "
                  + head_to_head_verdict(h2h), "",
                  "| row vs column | " + " | ".join(label for _, label in ALGOS) + " |", "|---|" + "---|" * len(ALGOS)]
        for x, xl in ALGOS:
            cells = []
            for y, _ in ALGOS:
                cells.append(f"{h2h[(x, y)][0]:.2f}" if (x, y) in h2h else "–")
            lines.append(f"| {xl} | " + " | ".join(cells) + " |")
    Path("results/round0_final.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    width = 0.2
    x = np.arange(len(BOTS))
    for i, (key, label) in enumerate(ALGOS):
        ms = [mean_std([float(r["win_rate"]) for r in bots[key][b]]) for b in BOTS]
        ax.bar(x + (i - 1) * width, [m for m, _ in ms], width, yerr=[s for _, s in ms], capsize=3,
               label=label, color=COLORS[key])
    loop = [st.mean(float(r["win_rate"]) for r in bots["loop"][b]) for b in BOTS]
    ax.bar(x + 2 * width, loop, width, label="loop bot", color="#999999")
    ax.set_xticks(x + width / 2, [f"vs {b}" for b in BOTS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("win rate")
    ax.set_title("Round 0: same 100 games per opponent, 3 seeds (mean ± std)")
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("plots/round0_final_bars.png", dpi=160)

    if h2h:
        keys = [k for k, _ in ALGOS]
        mat = np.full((3, 3), np.nan)
        for i, a in enumerate(keys):
            for j, b in enumerate(keys):
                if (a, b) in h2h:
                    mat[i, j] = h2h[(a, b)][0]
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="RdYlGn")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, "–" if np.isnan(mat[i, j]) else f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=11)
        labels = [l for _, l in ALGOS]
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("against")
        ax.set_ylabel("score of")
        ax.set_title("Head to head: share of games won by the row\n(360 games per pair, both seats)", fontsize=9)
        fig.colorbar(im, fraction=0.046)
        fig.tight_layout()
        fig.savefig("plots/round0_head_to_head.png", dpi=160)
    print("wrote results/round0_final.md, plots/round0_final_bars.png" + (", plots/round0_head_to_head.png" if h2h else ""))


if __name__ == "__main__":
    main()
