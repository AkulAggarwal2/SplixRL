"""Train the Double DQN agent with the Round 0 settings.

    python -m splixrl.train_ddqn --run-dir runs/round0/ddqn/seed0 --seed 0

Writes to the run dir:
  * eval.csv      every --eval-every steps (TrainingEvaluator; plots next to Dyna and PPO)
  * train.csv     one row per training episode
  * metrics.csv   loss, epsilon and speed every --log-every steps
  * best.pt       checkpoint with the best mean evaluation win rate (same rule as Dyna and PPO)
  * agent.pt      final checkpoint
  * checkpoints/  one checkpoint per evaluation
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .agents.ddqn import DDQNAgent, DDQNConfig, ReplayBuffer
from .env import SplixEnv
from .evaluation import CsvLogger, TrainingEvaluator
from .experiment import ROUND0, round0_env_kwargs
from .train_dyna import add_dataclass_args, dataclass_from_args

TRAIN_FIELDS = ("step", "episode", "return", "length", "territory_frac", "peak_territory", "total_captured",
                "kills", "outcome", "death_cause", "opponent")
METRIC_FIELDS = ("step", "q_updates", "epsilon", "loss", "steps_per_sec")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=ROUND0["steps"], help="real env steps")
    ap.add_argument("--device", default="cpu", help="cpu (default; the net is small), mps or cuda")
    ap.add_argument("--eval-every", type=int, default=ROUND0["eval_every"])
    ap.add_argument("--eval-episodes", type=int, default=ROUND0["eval_episodes"], help="per opponent")
    ap.add_argument("--log-every", type=int, default=5_000)
    add_dataclass_args(ap, DDQNConfig)  # --lr, --batch-size, --target-update, ... (see DDQNConfig)
    return ap


def epsilon_at(step: int, total: int, cfg: DDQNConfig) -> float:
    """Linear decay from eps_start to eps_end over the first eps_fraction of training."""
    frac = min(1.0, step / max(1, cfg.eps_fraction * total))
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


def train(args: argparse.Namespace) -> Path:
    run = Path(args.run_dir)
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg = dataclass_from_args(DDQNConfig, args)
    if cfg.gamma != ROUND0["gamma"]:
        print("warning: gamma is not the Round 0 setting", flush=True)
    env_kwargs = round0_env_kwargs()  # the same settings as every other algorithm

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    env = SplixEnv(**env_kwargs)
    grid_shape = env.observation_space["grid"].shape
    n_vec = env.observation_space["vec"].shape[0]
    cfg.n_actions = int(env.action_space.n)
    agent = DDQNAgent(env.obs_config, grid_shape, n_vec, cfg, device=args.device, seed=args.seed)
    buffer = ReplayBuffer(cfg.buffer_size, grid_shape, n_vec, seed=args.seed)

    (run / "config.json").write_text(json.dumps({
        "algo": "ddqn", "seed": args.seed, "steps": args.steps, "env": env_kwargs, "ddqn": cfg.to_dict(),
        "eval": {"opponents": ROUND0["eval_opponents"], "episodes": args.eval_episodes, "every": args.eval_every},
    }, indent=2))

    train_log = CsvLogger(run / "train.csv", TRAIN_FIELDS)
    metric_log = CsvLogger(run / "metrics.csv", METRIC_FIELDS)
    evaluator = TrainingEvaluator(run, env_kwargs, ROUND0["eval_opponents"], args.eval_episodes)
    best = {"score": -float("inf")}

    def run_eval(step: int) -> None:
        summary = evaluator(agent, step)
        score = float(np.mean([s["win_rate"] for s in summary]))
        if score > best["score"]:
            best["score"] = score
            agent.save(str(run / "best.pt"), extra={"env": env_kwargs, "step": step, "mean_win_rate": score})
        agent.save(str(run / "checkpoints" / f"agent_{step}.pt"), extra={"env": env_kwargs, "step": step})

    obs, _ = env.reset(seed=args.seed)
    ep_ret, episode, losses = 0.0, 0, []
    run_eval(0)
    last_eval = 0
    t0 = t_log = time.time()

    for step in range(1, args.steps + 1):
        eps = epsilon_at(step, args.steps, cfg)
        action = agent.act(obs, deterministic=False, epsilon=eps)
        next_obs, reward, terminated, truncated, info = env.step(action)

        # done = terminated only: at the step limit the game didn't really end, so we still bootstrap
        buffer.add(obs, action, reward, next_obs, terminated)
        ep_ret += reward
        obs = next_obs

        if terminated or truncated:
            train_log.log({
                "step": step, "episode": episode, "return": ep_ret, "length": info["steps"],
                "territory_frac": info["territory_frac"], "peak_territory": info["peak_territory"],
                "total_captured": info["total_captured"], "kills": info["kills"], "outcome": info["outcome"],
                "death_cause": info["death_cause"] or "", "opponent": "+".join(info["opponents"]),
            })
            episode += 1
            ep_ret = 0.0
            obs, _ = env.reset()

        if step >= cfg.learning_starts and step % cfg.train_freq == 0:
            losses.append(agent.update(buffer.sample(cfg.batch_size, agent.device)))

        if step % args.log_every == 0:
            now = time.time()
            loss = float(np.mean(losses)) if losses else float("nan")
            sps = args.log_every / (now - t_log)
            metric_log.log({"step": step, "q_updates": agent.q_updates, "epsilon": eps, "loss": loss,
                            "steps_per_sec": sps})
            print(f"[step {step:>7}/{args.steps}] eps {eps:.3f}  loss {loss:.4f}  "
                  f"episodes {episode}  {sps:.0f} steps/s", flush=True)
            losses, t_log = [], now

        if step % args.eval_every == 0:
            run_eval(step)
            last_eval = step

    if last_eval != args.steps:
        run_eval(args.steps)
    agent.save(str(run / "agent.pt"), extra={"env": env_kwargs, "step": args.steps})
    for log in (train_log, metric_log, evaluator):
        log.close()
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {run / 'agent.pt'}")
    return run / "agent.pt"


def main(argv=None) -> None:
    train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()