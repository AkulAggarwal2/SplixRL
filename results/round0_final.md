# Round 0: final comparison

Same games for everyone: 100 per bot opponent, seeds 10000-10099, 20×20 board, 1 opponent, 500 steps, reward v2. Each algorithm: its best checkpoint (by training-time evaluation) for seeds 0, 1, 2. Mean ± std over the 3 seeds.

| | win rate vs random_safe | vs loop | vs chaser | territory held (share of board) |
|---|---|---|---|---|
| random_safe bot | 0.40 | 0.09 | 0.02 | 0.018 |
| loop bot | 0.90 | 0.50 | 0.08 | 0.216 |
| Dyna | 0.97 ± 0.00 | 0.74 ± 0.23 | 0.53 ± 0.23 | 0.108 |
| Double DQN | 0.95 ± 0.01 | 0.89 ± 0.05 | 0.52 ± 0.02 | 0.174 |
| PPO | 0.90 ± 0.03 | 0.87 ± 0.04 | 0.53 ± 0.10 | 0.096 |

Per seed (win rate vs random_safe / loop / chaser):

* Dyna: seed0 0.97/0.84/0.65, seed1 0.97/0.95/0.73, seed2 0.97/0.42/0.21
* Double DQN: seed0 0.96/0.82/0.49, seed1 0.95/0.94/0.53, seed2 0.93/0.92/0.55
* PPO: seed0 0.91/0.83/0.67, seed1 0.86/0.92/0.43, seed2 0.94/0.87/0.49

## Head to head (frozen agents against each other)

Every pair plays both ways round (each algorithm as the acting agent against the other frozen): all 3 × 3 seed pairs, 20 games each way, seeds 30000+, so 360 games per pair. Score = share of those games the row algorithm wins (a win: the opponent dies, or the row agent holds more land when time runs out). Both seats count equally (the acting seat won 50% of all games, so there is no seat advantage to speak of). Double DQN beats Dyna (0.60); PPO beats Double DQN (0.58); Dyna and PPO are within noise of each other (0.53, margin ±0.05). No algorithm beats both others, so head-to-head play gives no ranking.

| row vs column | Dyna | Double DQN | PPO |
|---|---|---|---|
| Dyna | – | 0.40 | 0.53 |
| Double DQN | 0.60 | – | 0.42 |
| PPO | 0.47 | 0.58 | – |
