# How the agents play

Every best checkpoint (3 seeds per algorithm) against the loop and chaser bots, the same 50 games each as the final comparison (seeds 10000+). Made by `python -m splixrl.behavior --part play`.

## Against loop: won games (372) and lost games (78)

| | won | lost | dyna | ddqn | ppo |
|---|---|---|---|---|---|
| completed trips per game | 16.14 | 26.08 | 18.26 | 17.77 | 17.55 |
| steps per trip | 4.45 | 4.25 | 3.52 | 6.60 | 3.12 |
| tiles taken per trip | 4.75 | 4.29 | 3.57 | 7.25 | 3.18 |
| share of steps off its land | 0.42 | 0.35 | 0.29 | 0.68 | 0.26 |
| longest trail | 9.62 | 13.42 | 11.12 | 13.89 | 5.82 |
| enemy distance from its trail | 12.88 | 12.29 | 14.30 | 12.30 | 11.73 |
| steps with the enemy within 2 tiles of its trail | 0.65 | 2.85 | 1.03 | 1.17 | 0.90 |
| kills per game | 1.00 | 0.03 | 0.72 | 0.88 | 0.89 |

How lost games ended: alive at the end, less land 38, trail_cut 28, head_on 9, territory_lost 1, own_trail 1, wall 1

Win rate by algorithm: dyna 0.72, ddqn 0.88, ppo 0.88

## Against chaser: won games (247) and lost games (203)

| | won | lost | dyna | ddqn | ppo |
|---|---|---|---|---|---|
| completed trips per game | 9.79 | 6.87 | 10.91 | 4.64 | 9.87 |
| steps per trip | 4.14 | 4.09 | 3.43 | 6.00 | 2.92 |
| tiles taken per trip | 4.57 | 4.56 | 3.71 | 7.01 | 2.97 |
| share of steps off its land | 0.41 | 0.50 | 0.37 | 0.64 | 0.34 |
| longest trail | 7.17 | 8.25 | 8.29 | 9.61 | 5.09 |
| enemy distance from its trail | 12.24 | 10.63 | 13.85 | 10.22 | 10.46 |
| steps with the enemy within 2 tiles of its trail | 0.32 | 1.88 | 0.94 | 1.19 | 0.95 |
| kills per game | 1.00 | 0.03 | 0.54 | 0.57 | 0.58 |

How lost games ended: trail_cut 170, head_on 31, alive at the end, less land 2

Win rate by algorithm: dyna 0.53, ddqn 0.55, ppo 0.56

