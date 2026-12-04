import argparse
import collections
import csv
import statistics as st
from pathlib import Path

import numpy as np

from .env import SplixEnv
from .evaluation import make_actor
from .rewards import RewardConfig

OUT = Path("results/behavior")
CHECKPOINTS = {
    "dyna": [f"runs/round0_reward2/dyna/seed{s}/best.pt" for s in range(3)],
    "ddqn": [f"runs/round0/ddqn/seed{s}/best.pt" for s in range(3)],
    "ppo": [f"runs/round0/ppo/seed{s}/best.pt" for s in range(3)],
}
ENV = dict(size=20, max_steps=500, n_opponents=1, reward=RewardConfig.preset("v2").to_dict())


def play_game(actor, env, seed, opponent):
    obs, info = env.reset(seed=seed, options={"opponents": [opponent]})
    actor.reset(env, seed)
    g = env.game
    me = g.players[0]
    trips = []
    steps_off = 0
    max_trail = 0
    gaps = []
    close = 0
    out_since, land_at_exit = None, None
    done, t = False, 0
    while not done:
        obs, _, term, trunc, info = env.step(actor.act(env, obs))
        done, t = term or trunc, t + 1
        if not me.alive:
            break
        land = int((g.owner == 0).sum())
        if me.trail:
            if out_since is None:
                out_since, land_at_exit = t, land
            steps_off += 1
            max_trail = max(max_trail, len(me.trail))
            enemy = [q for q in g.players[1:] if q.alive]
            if enemy:
                tr = np.array(me.trail)
                d = int(np.min(np.abs(tr - np.array(enemy[0].pos)).sum(1)))
                gaps.append(d)
                close += d <= 2
        elif out_since is not None:
            trips.append((t - out_since, land - land_at_exit))
            out_since = None
    return {
        "opponent": opponent,
        "seed": seed,
        "won": int(info.get("won", False)),
        "death_cause": info.get("death_cause") or "",
        "kills": info.get("kills", 0),
        "territory_frac": info.get("territory_frac", 0.0),
        "length": t,
        "trips": len(trips),
        "trip_steps": st.mean(s for s, _ in trips) if trips else 0.0,
        "trip_gain": st.mean(g_ for _, g_ in trips) if trips else 0.0,
        "off_land": steps_off / max(t, 1),
        "max_trail": max_trail,
        "enemy_gap": st.mean(gaps) if gaps else float("nan"),
        "close_calls": close,
    }


def part_play(games):
    rows = []
    for algo, paths in CHECKPOINTS.items():
        for path in paths:
            actor = make_actor(path)
            for opp in ("loop", "chaser"):
                env = SplixEnv(opponents=[opp], **ENV)
                for i in range(games):
                    r = play_game(actor, env, 10_000 + i, opp)
                    r["algo"], r["actor"] = algo, path
                    rows.append(r)
            print("played", path)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "games.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)


METRICS = (
    ("trips", "completed trips per game"),
    ("trip_steps", "steps per trip"),
    ("trip_gain", "tiles taken per trip"),
    ("off_land", "share of steps off its land"),
    ("max_trail", "longest trail"),
    ("enemy_gap", "enemy distance from its trail"),
    ("close_calls", "steps with the enemy within 2 tiles of its trail"),
    ("kills", "kills per game"),
)


def _mean(rows, k):
    vals = [float(r[k]) for r in rows if r[k] == r[k] and r[k] != ""]
    vals = [v for v in vals if not np.isnan(v)]
    return st.mean(vals) if vals else float("nan")


def summarize(rows):
    lines = ["# How the agents play", "",
             "Every best checkpoint (3 seeds per algorithm) against the loop and chaser bots, the same 50 games each "
             "as the final comparison (seeds 10000+). Made by `python -m splixrl.behavior --part play`.", ""]
    for opp in ("loop", "chaser"):
        sub = [r for r in rows if r["opponent"] == opp]
        won = [r for r in sub if int(r["won"])]
        lost = [r for r in sub if not int(r["won"])]
        lines.append(f"## Against {opp}: won games ({len(won)}) and lost games ({len(lost)})")
        lines.append("")
        lines.append("| | won | lost | " + " | ".join(CHECKPOINTS) + " |")
        lines.append("|---|---|---|" + "---|" * len(CHECKPOINTS))
        for k, label in METRICS:
            per = [_mean([r for r in sub if r["algo"] == a], k) for a in CHECKPOINTS]
            cells = " | ".join(f"{v:.2f}" for v in per)
            lines.append(f"| {label} | {_mean(won, k):.2f} | {_mean(lost, k):.2f} | {cells} |")
        causes = collections.Counter(r["death_cause"] for r in lost)
        endings = ", ".join(f"{c or 'alive at the end, less land'} {n}" for c, n in causes.most_common())
        lines += ["", "How lost games ended: " + endings, ""]
        lines += ["Win rate by algorithm: " + ", ".join(
            f"{a} {_mean([r for r in sub if r['algo'] == a], 'won'):.2f}" for a in CHECKPOINTS), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _key(env, radius):
    from .game import EMPTY
    g = env.game
    p = g.players[0]
    planes = np.stack([g.owner == 0, g.trail == 0, (g.owner != EMPTY) & (g.owner != 0),
                       (g.trail != EMPTY) & (g.trail != 0), np.zeros_like(g.owner, bool)])
    for q in g.players[1:]:
        if q.alive:
            planes[4][q.pos] = True
    pad = np.pad(planes, ((0, 0), (radius, radius), (radius, radius)), constant_values=False)
    wall = np.pad(np.zeros(g.owner.shape, bool), radius, constant_values=True)
    r, c = p.pos
    win = pad[:, r:r + 2 * radius + 1, c:c + 2 * radius + 1]
    w = wall[r:r + 2 * radius + 1, c:c + 2 * radius + 1]
    return np.packbits(np.concatenate([win, w[None]])).tobytes() + bytes([p.heading])


def part_states(train_steps):
    radii = (7, 4, 2)
    actor = make_actor(CHECKPOINTS["ddqn"][0])
    rng = np.random.default_rng(0)
    seen = {k: collections.Counter() for k in radii}
    opps = ("random_safe", "loop", "chaser")
    steps, ep = 0, 0
    while steps < train_steps:
        opp = opps[ep % 3]
        env = SplixEnv(opponents=[opp], **ENV)
        obs, _ = env.reset(seed=ep)
        actor.reset(env, ep)
        done = False
        while not done and steps < train_steps:
            for k in radii:
                seen[k][_key(env, k)] += 1
            a = int(rng.integers(3)) if rng.random() < 0.1 else actor.act(env, obs)
            obs, _, term, trunc, _ = env.step(a)
            done, steps = term or trunc, steps + 1
        ep += 1
    test = {k: [] for k in radii}
    for opp in opps:
        env = SplixEnv(opponents=[opp], **ENV)
        for i in range(100):
            obs, _ = env.reset(seed=10_000 + i)
            actor.reset(env, 10_000 + i)
            done = False
            while not done:
                for k in radii:
                    test[k].append(_key(env, k))
                obs, _, term, trunc, _ = env.step(actor.act(env, obs))
                done = term or trunc
    lines = ["# Would a lookup table work?", "",
             f"{train_steps:,} steps of play like training (Double DQN seed 0, 10% random moves, opponents random_safe, loop, "
             f"chaser in turn, {ep} games), then the 300 test games ({len(test[7]):,} steps). A state here is only the board "
             "planes of the agent's view and its heading, without the 11 extra numbers. Made by "
             "`python -m splixrl.behavior --part states`.", "",
             "| view | different states in training | states seen once in training | test steps whose state never appeared in training |",
             "|---|---|---|---|"]
    for k in radii:
        once = sum(1 for v in seen[k].values() if v == 1)
        new = sum(1 for s in test[k] if s not in seen[k]) / len(test[k])
        lines.append(f"| {2 * k + 1} × {2 * k + 1} | {len(seen[k]):,} | {once / len(seen[k]):.0%} | {new:.0%} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "states.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["play", "states", "all"], default="all")
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--train-steps", type=int, default=200_000)
    args = ap.parse_args(argv)
    if args.part in ("play", "all"):
        part_play(args.games)
    if args.part in ("states", "all"):
        part_states(args.train_steps)


if __name__ == "__main__":
    main()
