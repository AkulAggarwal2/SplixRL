# SplixRL: Comparing Dyna, Double DQN and PPO on a Territory Game

*Ahaan Kallat (Dyna), Akul Aggarwal (Double DQN), Sai Dhanasiri (PPO). CS 4180/5180 final project. Draft: each author should check their own method section and the numbers they quote.*

## Abstract

We compare three reinforcement-learning algorithms, Dyna (model-based), Double DQN (value-based) and PPO (policy-gradient), on a simulated version of the multiplayer territory game Splix.io. All three train and are evaluated under identical conditions: the same board, opponents, reward, step budget, seeds and evaluation games. All three learn to beat hand-written bots by a wide margin (win rates of 0.87–0.97 against two of the three bots, and about 0.53 against the strongest, which no bot beats more than 0.08 of the time). Double DQN and PPO are consistent across seeds; Dyna has the best single run but also the worst, and an ablation over three seeds shows its imagined updates from an imperfect world model are the cause. Played against each other, PPO beats Double DQN and Double DQN beats Dyna, but PPO and Dyna are even, so head-to-head play gives no consistent ranking; this supports evaluating against fixed opponents. We also describe the problems we found in the environment and reward along the way, and how we fixed them.

## 1. Introduction

In Splix.io, each player owns land on a grid. Leaving your land draws a trail; returning home captures everything the trail encloses. Anyone who crosses your trail kills you. The game rewards long-term planning (big loops capture more) but punishes risk (a long trail is exposed for longer), and it has adversarial opponents, which makes it a good testbed for comparing learning algorithms.

We ask: under identical conditions, how do a model-based method (Dyna), a value-based method (Double DQN) and a policy-gradient method (PPO) compare in final performance, consistency across seeds, and learning speed? Following our instructor's feedback, every comparison uses exactly the same fixed opponents and evaluation games. Training agents against frozen copies of each other in turns (iterated best response) shows what exploits what, not which algorithm is better, so we report those matches separately.

## 2. Problem formulation

We model one player's view of the game as an MDP; the opponents are part of the environment.

**State.** An egocentric observation: a 15 × 15 grid centred on the agent's head and rotated with its heading, with six channels (own land, own trail, opponent land, opponent trail, opponent heads, walls), plus 11 numbers (whether it is on its own land, trail length, share of the board held, distance and direction to home and to the nearest opponent, the nearest opponent's distance to its trail, and the fraction of the episode elapsed).

**Actions.** Three relative actions: straight, turn left, turn right. Reversing is impossible.

**Transitions.** All players move simultaneously each step. Leaving the board kills a player; moving onto any trail kills that trail's owner; a player back on its land with a trail captures the trail and every enclosed region, except regions with another player's head in them (the open-source server's rule).

**Reward (v2).** +0.1 per tile captured, +3 per kill, −3 on death, and −0.1 per tile lost, whether stolen by an opponent or held at the moment of death. The last term makes the return track the land actually kept (Section 7.1).

**Episodes.** 500 steps, or until the agent or its opponent dies. A win is the opponent dying, or holding more land than the opponent when time runs out.

## 3. Environment and opponents

We wrote our own simulator in Python with a Gymnasium interface, so all three algorithms use exactly the same environment class. The rules were checked against the open-source Splix game server's code, including its capture rule. Opponents are hand-written bots that never learn, which makes them a fixed yardstick:

* **random_safe:** random moves that never kill itself.
* **loop:** draws small rectangles from its land and heads home when an enemy comes within a few tiles.
* **chaser:** hunts any opponent trail within 10 tiles, otherwise loops.

**Round 0 setting** (`splixrl/experiment.py`): 20 × 20 board, one opponent per episode drawn uniformly from the three bots, 500 steps, reward v2, discount γ = 0.99, 200,000 environment steps per run, seeds 0, 1 and 2.

## 4. Methods

### 4.1 Dyna (Ahaan)

Dyna combines learning from real experience with planning from a learned model. Our learner is Double DQN (Section 4.2's settings: Adam 2.5 × 10⁻⁴, batch 64, replay 50,000, target network synced every 1,000 updates, ε from 1.0 to 0.05 over 30% of training), with one real update every 4 environment steps. The world model is a small dilated CNN that predicts the next view, the change in the 11 numbers, the reward and termination. Before predicting, it shifts and rotates the current view by the action, which is pure geometry of the egocentric view, so the model only has to learn what actually changes. Every 250 steps the model rolls 512 real start states one step forward; those imagined transitions feed 3 extra Q-updates for every real one.

Because Dyna's learner uses the same settings as our Double DQN, the two differ mainly in planning. That makes their comparison, and the planning ablation in Section 7.2, informative about planning itself.

### 4.2 Double DQN (Akul)

Double DQN learns action values Q(s, a) from a replay buffer, decoupling action selection (online network) from evaluation (target network) to reduce overestimation. Network: three convolutional layers (32, 64, 64 channels) over the grid, concatenated with the 11 numbers, then a 256-unit hidden layer. Settings: Adam 2.5 × 10⁻⁴, batch 64, replay 50,000, learning starts after 2,000 steps, one update every 4 steps, target copied every 1,000 updates, ε from 1.0 to 0.05 over 30% of training, gradient clipping 10.

### 4.3 PPO (Sai)

PPO learns a stochastic policy directly, with a clipped surrogate objective that limits how far each update moves the policy. It uses the same convolutional front end with separate policy and value heads. Settings: 8 games in parallel, 128 steps each per batch (1,024 transitions), 4 epochs per batch, minibatch 256, clip 0.2, GAE with λ = 0.95, entropy bonus 0.01, value coefficient 0.5, learning rate 2.5 × 10⁻⁴ annealed linearly to 0, gradient-norm clipping 0.5, per-minibatch advantage normalisation.

## 5. Experimental protocol

* **Training:** each algorithm, seeds 0, 1, 2, 200,000 steps, against the three bots (Section 3). During training, each run is evaluated every 10,000 steps (20 games per bot), and its best checkpoint is kept.
* **Main comparison:** each run's best checkpoint plays the same 100 games against each bot (episode seeds 10,000–10,099). We report win rate, mean ± standard deviation over seeds.
* **Head to head:** frozen best checkpoints play each other 1-v-1: every pair of algorithms, all 3 × 3 seed pairs, 20 games each, with each algorithm in the acting seat half the time, so 360 games per pair.

## 6. Results

### 6.1 Against the bots

| | vs random_safe | vs loop | vs chaser |
|---|---|---|---|
| Dyna | **0.97** ± 0.00 | 0.74 ± 0.23 | 0.53 ± 0.23 |
| Double DQN | 0.95 ± 0.01 | **0.89** ± 0.05 | 0.52 ± 0.02 |
| PPO | 0.90 ± 0.03 | 0.87 ± 0.04 | 0.53 ± 0.10 |
| loop bot (baseline) | 0.90 | 0.50 | 0.08 |

*Figure: `plots/round0_final_bars.png`.*

All three algorithms beat the bots by a wide margin; against the chaser, which the loop bot beats only 8% of the time, all three win about half their games. Per seed (vs random_safe / loop / chaser): Dyna 0.97/0.84/0.65, 0.97/0.95/0.73, 0.97/0.42/0.21; Double DQN 0.96/0.82/0.49, 0.95/0.94/0.53, 0.93/0.92/0.55; PPO 0.91/0.83/0.67, 0.86/0.92/0.43, 0.94/0.87/0.49. Double DQN and PPO are consistent across seeds; Dyna has the best single run (seed 1) and the worst (seed 2).

### 6.2 Learning curves

*Figure: `plots/round0_all_win_rate.png`.* Dyna and Double DQN learn fastest, peaking around 40,000–80,000 steps, then slide back, Dyna most against the chaser (to about 0.05 by 200,000 steps). PPO starts slowest (its win rate against loop stays near 0.1 for the first 40,000 steps) but keeps improving and is the best of the three at 200,000 steps. Because the main comparison uses each run's best checkpoint, chosen on 20-game training evaluations, it slightly flatters the early peakers: choosing the maximum of noisy estimates is biased upward.

### 6.3 Head to head

| row vs column | Dyna | Double DQN | PPO |
|---|---|---|---|
| Dyna | – | 0.40 | 0.53 |
| Double DQN | 0.60 | – | 0.42 |
| PPO | 0.47 | 0.58 | – |

*Share of games won by the row algorithm, 360 games per pair. Figure: `plots/round0_head_to_head.png`.*

PPO beats Double DQN (0.58) and Double DQN beats Dyna (0.60), but Dyna and PPO are within noise of each other (0.53, while the 95% margin for 360 games is ±0.05). So the results are not transitive: PPO does not beat Dyna, and no algorithm beats both others. A ranking by head-to-head play would depend on which matches are counted. The acting seat won 50% of all games, so seat order doesn't explain it.

## 7. Analysis: problems we found and fixed

### 7.1 Reward design

Our first reward (v1: +0.1 per tile, +3 per kill, −3 on death) let Dyna peak early (win rate 0.85–1.0 against loop at 50,000 steps across seeds) and then collapse (0–0.05 against the chaser after 70,000 steps), while the training return kept rising. The return rewarded big, risky loops whose land is lost on death at no extra cost. Reward v2 adds −0.1 per tile lost, so the return tracks the land the agent keeps; it held up much longer.

### 7.2 Planning hurts Dyna here

Win rate over 3 seeds (mean ± std), Dyna with 3 imagined updates per real one vs the same learner with planning off:

| | 40k steps | 120k | 200k |
|---|---|---|---|
| Dyna vs loop | 0.65 ± 0.28 | 0.45 ± 0.39 | 0.48 ± 0.22 |
| planning off vs loop | 0.83 ± 0.05 | 0.87 ± 0.08 | 0.68 ± 0.10 |
| Dyna vs chaser | 0.58 ± 0.24 | 0.22 ± 0.31 | 0.05 ± 0.07 |
| planning off vs chaser | 0.45 ± 0.04 | 0.57 ± 0.19 | 0.22 ± 0.09 |

Without planning the learner is better and much more consistent (its spread is a third to a fifth of Dyna's). Planning-off also slips against the chaser late, so planning amplifies an instability that is already there rather than causing it alone. The likely mechanism is that transitions from an imperfect model, in exactly the rare dangerous states that matter most, pull the Q-values off course. On larger boards the model's error on cells that changed stayed around 0.85, high enough that a gate meant to plan only when the model is accurate never switched planning on.

### 7.3 Exploits in the environment

* **Turtling:** an agent circling inside its 5 × 5 start square beat the loop bot 48 times in 50 and the chaser 44 times in 50 while capturing almost nothing, because the bots ran into it. Fix: bots leave home away from enemies and keep their distance. The turtle now loses 48 of 50 and 47 of 50.
* **Kill farming:** on 40 × 40 boards with raiding bots, an agent learned to sit at home cutting raiders' trails (20–25 kills a game, 30–50 tiles of land). Fix: raiders abort when an enemy is near.
* **Simulator vs the real game:** run on the open-source Splix server (hosted locally), the 20 × 20 agent hit walls in 61 of 100 lives, because network lag makes some turns land a tile late; in simulation it never did. Fix: train with simulated lag, and turn one tile early near walls.
* **The capture rule:** our first simulator captured every enclosed region; the real server never captures a region with another player in it. Fixing it changed the strategy space (surrounding a player takes nothing while they stand inside; cutting a line through their land takes the pieces they aren't in).

## 8. Beyond Round 0: plans instead of moves

Per-move agents make wiggly, staircase trails, because a clean rectangle needs 20–40 consecutive moves that all agree. We also built an agent that chooses among whole plans (rectangular strips along its own edge, going home, cutting an enemy's trail, closing a dent in its land) carried out by hand-written controllers, learned with semi-MDP updates (discount γ^k for a k-step plan). On the same hard games (48 × 48, 6 opponents including hunting bots), it scored 3.4× the per-move agent's return. On a board closer to the real game's density (300 × 300, 12 opponents), it survived all 20 games against the normal bot mix and 80–90% against bots that wait near large territories and pounce on exposed trails. Most of this improvement came from the controllers and safety rules, measured one at a time on fixed games; retraining the plan chooser under new rules didn't measurably help. We also found that the simulator and real games disagree for small rule changes: in the real game, rule versions the simulator rated as better led to shorter lives.

## 9. Limitations

* Three seeds per algorithm; the Dyna and PPO spreads are large enough that small differences in means are not significant.
* Best-checkpoint selection on 20-game evaluations biases the main table toward runs that peaked early.
* One board size and one opponent per game in Round 0; the bots are simple compared to people.
* Hyperparameters were set once per algorithm (largely standard values) rather than tuned with an equal budget for each.

## 10. Conclusion

Under identical conditions, all three algorithms learn Splix well beyond hand-written bots. Double DQN and PPO are the most reliable; PPO learns slowest but is still improving at the end of training. Dyna's learned model makes it learn fastest at first, but planning from an imperfect model makes it less stable than the same learner without planning. Head-to-head matches give no consistent ranking, so fixed opponents, not mutual play, are the right basis for comparing these algorithms.

## Contributions

* **Ahaan Kallat:** simulator and Gymnasium environment, bots, evaluation and plotting tools, Dyna, the options agent and real-game client, the final comparison.
* **Akul Aggarwal:** Double DQN implementation, training and Round 0 runs.
* **Sai Dhanasiri:** PPO implementation, tests, training and Round 0 runs.

## Reproducibility

Code: github.com/AkulAggarwal2/SplixRL. Commands for training, evaluation, the head-to-head matches and every figure are in the README ("Final comparison (Round 0)" and "Training each algorithm"). Full results and every experiment's numbers: `results/round0_final.md` and `results/SUMMARY.md`.
