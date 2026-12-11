"""
PPO
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ..game import N_ACTIONS
from ..obs import ObsConfig
from .base import Agent, obs_to_torch


@dataclass
class PPOConfig:
    gamma: float = 0.99
    # gae is # important for PPO, it estimates if the value take now is better or worse than the policy. 
    # setting it to 0.96 sets it near monte carlo while closer to 0 means it trusts the critic heavily
    gae_lambda: float = 0.95 
    lr: float = 2.5e-4
    anneal_lr: bool = True # linearly decay lr to 0 over training
    num_envs: int = 8 # parallel games per rollout
    rollout_steps: int = 128 # steps per game per rollout batch = 8 * 128 = 1024
    epochs: int = 4 # passes over each batch
    minibatch_size: int = 256
    clip_coef: float = 0.2 # PPO ratio clip
    clip_vloss: bool = False # value clipping
    ent_coef: float = 0.01 # entropy bonus (exploration)
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.0 # > 0: stop an update's epochs early if KL exceeds this
    norm_adv: bool = True # normalize advantages per minibatch
    hidden: int = 256
    n_actions: int = N_ACTIONS # evaluate() reads this to decide on pausing

    def to_dict(self) -> dict:
        return asdict(self)

# setup the neural network for actor critic
def layer_init(layer: nn.Linear | nn.Conv2d, std: float = float(np.sqrt(2)), bias: float = 0.0) -> nn.Linear | nn.Conv2d:
    "Initalizes each layer's weights usign orthagonal initalization"

    nn.init.orthogonal_(layer.weight, std) # ortahgonal so that there's no stretching or shrinking while a signal passes through several layers in row
    if layer.bias is not None: 
      nn.init.constant_(layer.bias, bias) 
    return layer

class ActorCritic(nn.Module): 
    "grid is a (c, h, w) image -> conv trunk"
    "concat vec -> hidden -> (policy logits, value)"

    def __init__(self, grid_shape: tuple[int, int, int], n_vec: int, hidden: int, n_actions: int):
        super().__init__()
        c, h, w = grid_shape
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(c, 32, 3, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 3, stride=2, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=2, padding=1)), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad(): 
            n = self.conv(torch.zeros(1, c, h, w)).shape[1]
        
        # Setting up the actor critic. policy maps that representation to n_action logits. The actor
        self.body = nn.Sequential(layer_init(nn.Linear(n + n_vec, hidden)), nn.ReLU())
        self.policy = layer_init(nn.Linear(hidden, n_actions), std=0.01) # near-uniform at the start
        # this maps the same represenation to a number V(s) which is the critic 
        self.value = layer_init(nn.Linear(hidden, 1), std=1.0)
    
    def forward(self, grid: torch.Tensor, vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: 
        h = self.body(torch.cat([self.conv(grid), vec], 1))
        return self.policy(h), self.value(h).squeeze(-1)

class PPOAgent(Agent):
    algo = "ppo"
    options: dict | None = None # is set only for an options agent (Experiemtn 2)

    def __init__(self, obs_config: ObsConfig, grid_shape, n_vec: int,
                 cfg: PPOConfig | None = None, device: str = "cpu", seed: int = 0):
        self.obs_config = obs_config
        self.grid_shape = tuple(grid_shape)
        self.n_vec = n_vec
        self.cfg = cfg or PPOConfig()
        self.device = torch.device(device)
        torch.manual_seed(seed)
        c = self.cfg 
        self.net = ActorCritic(self.grid_shape, n_vec, c.hidden, c.n_actions).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=c.lr, eps=1e-5)

        
        # acts with a cpu copy, refreshed after every update 
        if self.device.type == "cpu": 
            self.net_cpu = self.net
        else: 
            self.net_cpu = ActorCritic(self.grid_shape, n_vec, c.hidden, c.n_actions)
            self.sync_actor()
    
    def sync_actor(self) -> None: 
        if self.net_cpu is not self.net: 
          self.net_cpu.load_state_dict({k: v.detach().cpu() for k, v in self.net.state_dict().items()})


    # ACTING
    @torch.no_grad()
    def act(self, obs, deterministic: bool = True) -> int: 
        "evaluation, watch and frozen oppoents: one obs on cpu"
        grid, vec = obs_to_torch(obs, "cpu")
        logits, _ = self.net_cpu(grid, vec) 
        if deterministic: 
            return int(logits.argmax(1).item())
        return int(Categorical(logits=logits).sample().item())

    @torch.no_grad()
    def step_batch(self, obs:dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        "Training rollouts: sample actions for a batch, returns actions, log-probs, values"
        grid, vec = obs_to_torch(obs, "cpu")
        logits, value = self.net_cpu(grid, vec)
        dist = Categorical(logits=logits)
        a = dist.sample() 
        return a.numpy(), dist.log_prob(a).numpy(), value.numpy()

    @torch.no_grad()
    def value_batch(self, obs:dict) -> np.ndarray:
        "Critic's value estiamtes for a batch (bootstrapping)"
        grid, vec = obs_to_torch(obs, "cpu")
        return self.net_cpu(grid, vec)[1].numpy()

    # LEARNING
    def update(self, batch: dict[str, np.ndarray], lr: float) -> dict[str, float]:
        "PPO update on one rollout"
        "batch holds flat arrays: grid, vec, actions, logprobs, advantages, returns, values (one row per transition)"
        c = self.cfg
        for g in self.opt.param_groups:
            g["lr"] = lr 
        t = {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}
        n = len(t["actions"])
        stats: dict[str, list[float]] = defaultdict(list)
        for _ in range(c.epochs): 
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, c.minibatch_size):
                idx = perm[start:start + c.minibatch_size]
                logits, value = self.net(t["grid"][idx], t["vec"][idx])
                dist = Categorical(logits=logits)
                log_ratio = dist.log_prob(t["actions"][idx]) - t["logprobs"][idx]
                ratio = log_ratio.exp()

                adv = t["advantages"][idx]
                if c.norm_adv: 
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pg_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - c.clip_coef, 1 + c.clip_coef)).mean()


                ret = t["returns"][idx]
                if c.clip_vloss:
                    old_v = t["values"][idx]
                    v_clip = old_v + (value - old_v).clamp(-c.clip_coef, c.clip_coef)
                    v_loss = 0.5 * torch.max((value - ret) ** 2, (v_clip - ret) ** 2).mean()
                else:
                    v_loss = 0.5 * ((value - ret) ** 2).mean()

                entropy = dist.entropy().mean()
                loss = pg_loss + c.vf_coef * v_loss - c.ent_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.opt.step()

                with torch.no_grad(): 
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    clipfrac = ((ratio - 1).abs() > c.clip_coef).float().mean().item()
                stats["policy_loss"].append(pg_loss.item())
                stats["value_loss"].append(v_loss.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(approx_kl)
                stats["clipfrac"].append(clipfrac)
            if c.target_kl > 0 and approx_kl > c.target_kl: 
              break
        self.sync_actor()
        return {k: float(np.mean(v)) for k, v in stats.items()}
  
    # CHECKPOINTS
    def save(self, path: str, extra: dict | None = None) -> None:
        extra = dict(extra or {})
        if self.options is not None:
            extra["options"] = self.options

        torch.save({
            "algo": self.algo, 
            "obs_config": self.obs_config.to_dict(), 
            "grid_shape": self.grid_shape, 
            "n_vec": self.n_vec, 
            "config": self.cfg.to_dict(),
            "net": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            **extra,
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> PPOAgent:
        ck = torch.load(path, map_location=device, weights_only=False)
        agent = cls(ObsConfig.from_dict(ck["obs_config"]), tuple(ck["grid_shape"]), ck["n_vec"],
                    PPOConfig(**ck["config"]), device=device)
        agent.net.load_state_dict(ck["net"])
        agent.sync_actor()
        agent.options = ck.get("options")
        return agent


# Note for PPO: ``act(obs, deterministic=True)`` should return the most likely
# action (used by evaluation and frozen opponents); sample when
# deterministic=False. gymnasium.vector.SyncVectorEnv works with SplixEnv if
# you want several environments per update.
