import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from .agents.dyna import DynaAgent, DynaConfig, ReplayBuffer, pick_device
from .env import SplixEnv
from .evaluation import CsvLogger, TrainingEvaluator
from .experiment import ROUND0, round0_env_kwargs


def add_dataclass_args(parser, cls):
    for f in dataclasses.fields(cls):
        typ = type(f.default)
        if typ is bool:
            typ = lambda v: str(v).lower() in ("1", "true", "yes")
        parser.add_argument("--" + f.name.replace("_", "-"), type=typ, default=None)


def dataclass_from_args(cls, args):
    kw = {f.name: getattr(args, f.name) for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in kw.items() if v is not None})


def train(args):
    run = Path(args.run_dir)
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg = dataclass_from_args(DynaConfig, args)
    env_kwargs = round0_env_kwargs()
    (run / "config.json").write_text(json.dumps(
        {"algo": "dyna", "seed": args.seed, "steps": args.steps, "env": env_kwargs, "dyna": cfg.to_dict()}, indent=2))
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    env = SplixEnv(**env_kwargs)
    grid_shape = env.observation_space["grid"].shape
    n_vec = env.observation_space["vec"].shape[0]
    agent = DynaAgent(env.obs_config, grid_shape, n_vec, cfg, device=pick_device(args.device), seed=args.seed)
    real = ReplayBuffer(cfg.buffer_size, grid_shape, n_vec, seed=args.seed)
    imagined = ReplayBuffer(cfg.model_buffer_size, grid_shape, n_vec, seed=args.seed + 1)
    log = CsvLogger(run / "metrics.csv", ("step", "q_loss", "model_loss"))
    evaluator = TrainingEvaluator(run, env_kwargs, ROUND0["eval_opponents"], ROUND0["eval_episodes"])
    best = -1.0
    def run_eval(step):
        nonlocal best
        agent.sync_actor()
        score = np.mean([s["win_rate"] for s in evaluator(agent, step)])
        if score > best:
            best = score
            agent.save(run / "best.pt", {"env": env_kwargs, "step": step, "mean_win_rate": float(score)})
        agent.save(run / "checkpoints" / f"agent_{step}.pt", {"env": env_kwargs, "step": step})
    obs, _ = env.reset(seed=args.seed)
    q_loss = model_loss = float("nan")
    run_eval(0)
    for step in range(1, args.steps + 1):
        eps = cfg.eps_start + min(1, step / (cfg.eps_fraction * args.steps)) * (cfg.eps_end - cfg.eps_start)
        action = agent.act(obs, deterministic=False, epsilon=eps)
        next_obs, r, term, trunc, _ = env.step(action)
        real.add(obs["grid"], obs["vec"], action, r, next_obs["grid"], next_obs["vec"], float(term))
        obs = env.reset()[0] if term or trunc else next_obs
        if step >= cfg.learning_starts and step % cfg.train_freq == 0:
            q_loss = agent.q_update(real.sample(cfg.batch_size, agent.device))
            if cfg.planning_updates:
                model_loss = agent.model_update(real.sample(cfg.model_batch_size, agent.device))
                if step >= cfg.model_warmup and imagined.size >= cfg.batch_size:
                    for _ in range(cfg.planning_updates):
                        agent.q_update(imagined.sample(cfg.batch_size, agent.device))
        if cfg.planning_updates and step >= cfg.model_warmup and step % cfg.rollout_freq == 0:
            agent.imagine(real, imagined, eps)
        if step % 2000 == 0:
            log.log({"step": step, "q_loss": float(q_loss), "model_loss": float(model_loss)})
            print(f"step {step}  eps {eps:.2f}  q_loss {float(q_loss):.4f}", flush=True)
        if step % ROUND0["eval_every"] == 0 or step == args.steps:
            run_eval(step)
    agent.save(run / "agent.pt", {"env": env_kwargs, "step": args.steps})
    log.close()
    evaluator.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=ROUND0["steps"])
    p.add_argument("--device", default="auto")
    add_dataclass_args(p, DynaConfig)
    train(p.parse_args())
