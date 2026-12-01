"""Double DQN (van Hasselt, Guez and Silver 2016) -- Akul's part.

Q-network trained from a replay buffer, with a target network. The Double DQN
target lets the online net pick the next action and the target net score it:

    target = r + gamma * (1 - done) * Q_target(s', argmax_a Q_online(s', a))

Hyperparameters match Dyna's defaults (splixrl/agents/dyna.py, DynaConfig), so
a comparison with Dyna's planning-off run isolates the algorithm, not tuning.

Interface the rest of the project needs: act, save, load (see base.py).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..game import N_ACTIONS
from ..obs import ObsConfig
from .base import Agent, obs_to_torch


@dataclass
class DDQNConfig:
    gamma: float = 0.99
    lr: float = 2.5e-4
    batch_size: int = 64
    buffer_size: int = 50_000
    learning_starts: int = 2_000  # env steps before the first update
    train_freq: int = 4  # env steps per Q-update
    target_update: int = 1_000  # Q-updates between target-net copies
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.3  # fraction of training over which epsilon decays
    grad_clip: float = 10.0
    hidden: int = 256
    n_actions: int = N_ACTIONS

    def to_dict(self) -> dict:
        return asdict(self)


class ReplayBuffer:
    """Fixed-size circular buffer of (s, a, r, s', done) transitions.

    Grids are stored as uint8 (their values are 0/1), which cuts memory 4x.
    ``done`` is True only when the episode really ended (death or a decided
    game), never on the step limit: at the step limit we still bootstrap.
    """

    def __init__(self, capacity: int, grid_shape: tuple[int, int, int], n_vec: int, seed: int = 0):
        self.capacity = capacity
        self.grid = np.zeros((capacity, *grid_shape), np.uint8)
        self.vec = np.zeros((capacity, n_vec), np.float32)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.next_grid = np.zeros((capacity, *grid_shape), np.uint8)
        self.next_vec = np.zeros((capacity, n_vec), np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(self, obs: dict, action: int, reward: float, next_obs: dict, done: bool) -> None:
        i = self.pos
        self.grid[i] = obs["grid"]
        self.vec[i] = obs["vec"]
        self.action[i] = action
        self.reward[i] = reward
        self.next_grid[i] = next_obs["grid"]
        self.next_vec[i] = next_obs["vec"]
        self.done[i] = float(done)
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, device) -> tuple[torch.Tensor, ...]:
        idx = self.rng.integers(0, self.size, size=n)

        def t(x, dtype=torch.float32):
            return torch.as_tensor(x[idx], dtype=dtype, device=device)

        return (t(self.grid), t(self.vec), t(self.action, torch.int64), t(self.reward),
                t(self.next_grid), t(self.next_vec), t(self.done))


class QNetwork(nn.Module):
    """Conv layers on the (6, 15, 15) grid, joined with the (11,) vector, then an MLP to one Q-value per action."""

    def __init__(self, grid_shape: tuple[int, int, int], n_vec: int, hidden: int, n_actions: int):
        super().__init__()
        c, h, w = grid_shape
        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_conv = self.conv(torch.zeros(1, c, h, w)).shape[1]
        self.head = nn.Sequential(
            nn.Linear(n_conv + n_vec, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, grid: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.conv(grid), vec], dim=1))


class DDQNAgent(Agent):
    algo = "ddqn"

    def __init__(
        self,
        obs_config: ObsConfig,
        grid_shape: tuple[int, int, int],
        n_vec: int,
        cfg: DDQNConfig | None = None,
        device: str = "cpu",
        seed: int = 0,
    ):
        self.obs_config = obs_config
        self.grid_shape = tuple(grid_shape)
        self.n_vec = n_vec
        self.cfg = cfg or DDQNConfig()
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.options = None  # only set for the optional Experiment 2
        torch.manual_seed(seed)

        c = self.cfg
        self.q = QNetwork(self.grid_shape, n_vec, c.hidden, c.n_actions).to(self.device)
        self.q_target = QNetwork(self.grid_shape, n_vec, c.hidden, c.n_actions).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=c.lr)
        self.q_updates = 0

    # -- acting ------------------------------------------------------------------
    @torch.no_grad()
    def act(self, obs, deterministic: bool = True, epsilon: float = 0.0) -> int:
        """Greedy action; with deterministic=False, a random action with probability epsilon."""
        if not deterministic and self.rng.random() < epsilon:
            return int(self.rng.integers(self.cfg.n_actions))
        grid, vec = obs_to_torch(obs, self.device)
        return int(self.q(grid, vec).argmax(dim=1).item())

    # -- learning ------------------------------------------------------------------
    def update(self, batch: tuple[torch.Tensor, ...]) -> float:
        """One Double DQN gradient step on a replay batch. Returns the loss."""
        grid, vec, action, reward, next_grid, next_vec, done = batch
        q = self.q(grid, vec).gather(1, action[:, None]).squeeze(1)
        with torch.no_grad():
            next_action = self.q(next_grid, next_vec).argmax(dim=1, keepdim=True)  # online net selects
            next_q = self.q_target(next_grid, next_vec).gather(1, next_action).squeeze(1)  # target net evaluates
            target = reward + self.cfg.gamma * (1.0 - done) * next_q
        loss = F.smooth_l1_loss(q, target)  # Huber loss, as in the DQN papers

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        self.q_updates += 1
        if self.q_updates % self.cfg.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    # -- checkpoints ---------------------------------------------------------------
    def save(self, path: str, extra: dict | None = None) -> None:
        """Checkpoint in the shared format: load_agent, evaluate, watch and frozen:<path> all read it.

        ``extra`` lets the training script add things like the step count.
        """
        ckpt = {
            "algo": self.algo,
            "obs_config": self.obs_config.to_dict(),
            "grid_shape": self.grid_shape,
            "n_vec": self.n_vec,
            "config": self.cfg.to_dict(),
            "q": {k: v.detach().cpu() for k, v in self.q.state_dict().items()},
        }
        if self.options is not None:
            ckpt["options"] = self.options
        torch.save({**ckpt, **(extra or {})}, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "DDQNAgent":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        agent = cls(
            ObsConfig.from_dict(ckpt["obs_config"]),
            tuple(ckpt["grid_shape"]),
            ckpt["n_vec"],
            DDQNConfig(**ckpt["config"]),
            device=device,
        )
        agent.q.load_state_dict(ckpt["q"])
        agent.q_target.load_state_dict(ckpt["q"])
        agent.options = ckpt.get("options")
        return agent