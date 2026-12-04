# What we say at the poster

Three people, one poster. Each card has a number, and we walk through them in order.
Everyone presents their own algorithm and one block of results, so nobody talks for more than about a minute at a time.

| Who | Cards | Roughly |
|---|---|---|
| Ahaan | 1 The game, 2 Why Splix, 3 The setup, 4 Why these algorithms, Dyna in 5 | 60 s |
| Akul | Double DQN in 5, 6 Problems we found, 7 Head to head, 10 How the winners play | 60 s |
| Sai | PPO in 5, 8 Results against the bots, 9 Learning curves, 11 Conclusions | 60 s |

Point at the card you are talking about. Say the number out loud the first time ("in card 7 you can see...") so people can follow.

## The 30-second version

For someone walking past who only has a moment. Whoever is closest says it.

> We trained three reinforcement learning algorithms, Dyna, Double DQN and PPO, to play Splix, a game where you claim land by drawing loops.
> They all trained and were tested against the same bots with the same settings and seeds, so the comparison is fair.
> All three learned the game well. Double DQN and PPO were the most consistent, and Dyna did better without its learned model.
> We also found that a lookup table could not work here, because 87% of the situations in our test games had never come up in training.

## The full walkthrough (about 3 minutes)

### Ahaan (cards 1 to 4, then Dyna)

**1 The game.**
"This is Splix. Each player owns some land. When you leave your land you leave a trail behind you, and when you get back you take the trail and everything inside it. If someone crosses your trail, you die. This picture is a real game between two of our agents. The orange line is the Double DQN agent's trail."

**2 Why Splix.**
"We picked Splix because every move is a trade between reward and risk. A bigger loop gets more land, but your trail is exposed for longer and you only get the reward when you make it home. The best move also depends on what the other player is doing. We wanted to know which kind of reinforcement learning handles that best when everything else is held the same."

**3 The setup.**
"The agent sees a 15 by 15 grid around its head, plus a few numbers like how long its trail is. It can go straight, turn left or turn right. It gets a small reward for each tile it captures, a bigger one for a kill, and a penalty for dying or losing land. All three algorithms trained in our own simulator, which follows the rules of the open-source Splix server, against the same three bots. Each one trained with 3 seeds for 200,000 steps."

**4 Why these algorithms.**
"We took one algorithm from each of the main groups. Double DQN learns how good each move is. PPO learns which move to make directly. Dyna also learns a model of the game and practises on games it simulates.
We did not use a plain lookup table, even though the board is finite. The number of possible boards is enormous, and a table only knows about states it has actually seen. We checked this. 87% of the states in our test games never appeared once in 200,000 steps of play. A neural network gives similar states similar values, so it can still choose a good move in a state it has never seen."

**5 Dyna.**
"My algorithm is Dyna. It is Double DQN plus a learned model of the game. For every update from real experience it makes 3 more from experience the model simulates. Akul will cover Double DQN."

### Akul (Double DQN, then cards 6, 7 and 10)

**5 Double DQN.**
"Double DQN learns the value of each move from stored past experience. One network picks the next move and a second, slower-changing network scores it, which stops it from overestimating how good moves are."
(Hand to Sai for PPO, then continue.)

**6 Problems we found.**
"Along the way the agents found some shortcuts we had to fix. One agent just circled inside its starting land and still beat the loop bot 48 times out of 50, because the bots kept running into it. Another learned to make huge, risky loops, so we added a penalty for losing land. And Dyna actually did better with its simulated updates turned off, 0.68 against the loop bot instead of 0.48."

**7 Head to head.**
"We also played the trained agents against each other, 360 games for each pair. PPO beats Double DQN 58% of the time and Double DQN beats Dyna 60% of the time. You would expect PPO to beat Dyna then, but those two are about even, 53% to 47%, which is within the error margin. So head-to-head play does not give a clean ranking, and we compare them by how they do against the fixed bots."

**10 How the winners play.**
"We also looked at what separates winning games from losing ones, across 900 games. Every win ended with our agent killing the bot. Most losses came from the agent's own trail being crossed. In lost games the enemy got within 2 tiles of the agent's trail 4 to 6 times as often. How much land each trip took was about the same in wins and losses. So keeping the trail safe matters more than being greedy. The three algorithms also play differently. Double DQN takes about 7 tiles per trip, while PPO and Dyna take 3 or 4 and stay home more, and they win about equally often."

### Sai (PPO, then cards 8, 9 and 11)

**5 PPO.**
"PPO learns the policy directly from batches of 8 games played in parallel. Each update is clipped, so the policy only changes a little at a time, which keeps training stable."
(Hand back to Akul.)

**8 Results against the bots.**
"This is the main comparison. Each agent played the same 100 games against each bot, and the bars are the average over 3 seeds. All three beat the two easy bots most of the time. Against the chaser bot all three win about half their games, while the scripted loop bot only wins 8%. Dyna has the biggest spread between seeds."

**9 Learning curves.**
"Here is how they learned. Dyna and Double DQN learn fastest. They do best at around 40,000 to 80,000 steps and then get worse. PPO starts slowest but keeps improving through the whole run. For the comparison we used each run's best version."

**11 Conclusions.**
"So, all three learned Splix well, and Double DQN and PPO were the most consistent. Dyna's learned model did not help here. This matters for three reasons. Almost every state is new, so even on a finite grid you need a method that generalizes. A learned model only helps if it is accurate, otherwise its mistakes go into training. And to compare algorithms fairly you need fixed opponents, because playing them against each other only shows which one exploits which."

## Numbers to know without looking

| | Dyna | Double DQN | PPO | Loop bot |
|---|---|---|---|---|
| Win rate vs random_safe | 0.97 | 0.95 | 0.90 | 0.90 |
| Win rate vs loop | 0.74 | 0.89 | 0.87 | 0.50 |
| Win rate vs chaser | 0.53 | 0.52 | 0.53 | 0.08 |
| Spread between seeds vs loop (std) | 0.23 | 0.05 | 0.04 | |

* Head to head, 360 games per pair. PPO beats Double DQN 0.58. Double DQN beats Dyna 0.60. Dyna vs PPO 0.53, which is within noise (about ±0.05), so PPO does not beat Dyna.
* With 100 games, a win rate is only accurate to about ±0.1. So 0.53, 0.52 and 0.53 against chaser are a tie, and 0.89 vs 0.87 against loop is a tie too.
* 87% of test states never appeared in 200,000 steps of play (15 × 15 view). Even a 5 × 5 view leaves 30%.
* The agent that sat at home beat the loop bot 48 of 50 before we fixed the bots. After the fix it loses 48 of 50.
* Dyna against loop, 0.68 without simulated updates and 0.48 with them.

## Questions we expect

**Why did Dyna do worse?**
"Its learned model is not accurate enough. Every simulated update trains on what the model predicts, so the model's mistakes become training data. When we turned the simulated updates off, Dyna did better. We think a more accurate model, or fewer simulated updates, would help, but we did not test that."

**Why do the curves go down after the peak?**
"We are not sure. It happens to the two value-based methods, Dyna and Double DQN, and not to PPO. We did not run the experiments that would pin down the cause, so we used each run's best checkpoint instead of its last one, and we applied the same rule to all three."

**How did you pick the best checkpoint? Isn't that cheating?**
"Every 10,000 steps each run played 20 games against each bot, and we kept the version with the best result. The same rule applies to all three algorithms. Those 20 games use the same seeds as the first 20 of the 100 test games, so the selection did see a fifth of the test games. That would help all three equally, so it does not change the comparison, but the absolute numbers may be slightly optimistic."

**Is 3 seeds enough?**
"It is enough to see that Dyna varies much more than the other two, with a spread of 0.23 against loop compared to about 0.05. It is not enough to separate Double DQN and PPO, which are within noise of each other."

**Why not just make the table smaller, like a 5 × 5 view?**
"Even with a 5 × 5 view, 30% of test states were new. And a 5 × 5 view is too small to see an enemy coming before it reaches your trail, and we found that is exactly what decides games."

**Why play against bots instead of each other?**
"Because head-to-head results depend on the opponent. PPO beats Double DQN and Double DQN beats Dyna, but PPO does not beat Dyna, so the results do not line up into a ranking. Fixed bots never change, so every algorithm faces exactly the same test."

**Is the acting seat an advantage in head to head?**
"We checked. Every pair played both ways round, and the agent in the first seat won 50% of all games, so there is no seat advantage."

**Does it work on the real game?**
"We connected agents to the real open-source Splix server running on our own machine. Network delay made turns arrive late, so the agent now turns one tile early. Those games are not part of the comparison, which is all in our simulator."

**What would you do next?**
"Test whether a more accurate model, or fewer simulated updates, fixes Dyna. Train against each other's frozen agents as well as the bots, and see whether the ranking against the bots still holds. And run more seeds to separate Double DQN and PPO."

## Things not to say

* "PPO is the best." It is the best at 200,000 steps on the learning curves, but against the bots it ties with Double DQN.
* "Dyna beats PPO." Their head-to-head result is within noise.
* "Model-based RL doesn't work." Our learned model did not help in this game with this setup. That is all we showed.
* Anything about the public splix.io servers. All our games ran in our simulator or on a local copy of the server.
