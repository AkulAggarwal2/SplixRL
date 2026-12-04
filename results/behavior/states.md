# Would a lookup table work?

200,000 steps of play like training (Double DQN seed 0, 10% random moves, opponents random_safe, loop, chaser in turn, 3053 games), then the 300 test games (26,820 steps). A state here is only the board planes of the agent's view and its heading, without the 11 extra numbers. Made by `python -m splixrl.behavior --part states`.

| view | different states in training | states seen once in training | test steps whose state never appeared in training |
|---|---|---|---|
| 15 × 15 | 183,007 | 97% | 87% |
| 9 × 9 | 160,995 | 94% | 74% |
| 5 × 5 | 72,361 | 79% | 30% |
