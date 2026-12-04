from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..game import N_ACTIONS, STRAIGHT, TURN_LEFT, TURN_RIGHT
from ..obs import ObsConfig
from .base import Agent, obs_to_torch


@dataclass
class DynaConfig:
    gamma: float = 0.99
    lr: float = 2.5e-4
    batch_size: int = 64
    buffer_size: int = 50_000
    learning_starts: int = 2_000
    train_freq: int = 4
    target_update: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.3
    grad_clip: float = 10.0
    hidden: int = 256
    planning_updates: int = 3
    model_lr: float = 1e-3
    model_batch_size: int = 64
    model_warmup: int = 5_000
    rollout_freq: int = 250
    rollout_batch: int = 512
    model_buffer_size: int = 20_000
    model_hidden: int = 48
    actor_sync: int = 50

    def to_dict(self):
        return asdict(self)


class QNetwork(nn.Module):
    def __init__(self, grid_shape, n_vec, hidden):
        super().__init__()
        c, h, w = grid_shape
        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        n = self.conv(torch.zeros(1, c, h, w)).shape[1]
        self.head = nn.Sequential(nn.Linear(n + n_vec, hidden), nn.ReLU(), nn.Linear(hidden, N_ACTIONS))

    def forward(self, grid, vec):
        return self.head(torch.cat([self.conv(grid), vec], 1))


class WorldModel(nn.Module):
    def __init__(self, grid_shape, n_vec, hidden):
        super().__init__()
        c = grid_shape[0]
        in_c = c + N_ACTIONS
        self.body = nn.Sequential(
            nn.Conv2d(in_c, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(),
        )
        self.grid_head = nn.Conv2d(hidden + in_c, c, 1)
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden + n_vec + N_ACTIONS, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        self.vec_head = nn.Linear(256, n_vec)
        self.reward_head = nn.Linear(256, 1)
        self.done_head = nn.Linear(256, 1)

    def forward(self, grid, vec, action):
        a = F.one_hot(action, N_ACTIONS).float()
        x = torch.cat([grid, a[:, :, None, None].expand(-1, -1, *grid.shape[2:])], 1)
        h = self.body(x)
        z = self.mlp(torch.cat([h.mean((2, 3)), h.amax((2, 3)), vec, a], 1))
        return (self.grid_head(torch.cat([h, x], 1)), vec + self.vec_head(z),
                self.reward_head(z).squeeze(1), self.done_head(z).squeeze(1))


def pick_device(name="auto"):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def align(grid, action, mode):
    if mode != "local":
        return grid
    out = torch.zeros_like(grid)
    s = action == STRAIGHT
    l = action == TURN_LEFT
    r = action == TURN_RIGHT
    out[s, :, 1:] = grid[s, :, :-1]
    sh = torch.zeros_like(grid[l])
    sh[..., 1:] = grid[l, ..., :-1]
    out[l] = torch.rot90(sh, 3, (2, 3))
    sh = torch.zeros_like(grid[r])
    sh[..., :-1] = grid[r, ..., 1:]
    out[r] = torch.rot90(sh, 1, (2, 3))
    return out


class ReplayBuffer:
    def __init__(self, capacity, grid_shape, n_vec, seed=0):
        self.capacity = capacity
        self.grid = np.zeros((capacity, *grid_shape), np.uint8)
        self.vec = np.zeros((capacity, n_vec), np.float32)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.next_grid = np.zeros((capacity, *grid_shape), np.uint8)
        self.next_vec = np.zeros((capacity, n_vec), np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.size = self.ptr = 0
        self.rng = np.random.default_rng(seed)

    def add(self, grid, vec, action, reward, next_grid, next_vec, done):
        n = len(grid) if np.ndim(grid) == self.grid.ndim else 1
        idx = (self.ptr + np.arange(n)) % self.capacity
        self.grid[idx] = grid
        self.vec[idx] = vec
        self.action[idx] = action
        self.reward[idx] = reward
        self.next_grid[idx] = next_grid
        self.next_vec[idx] = next_vec
        self.done[idx] = done
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n, device):
        idx = self.rng.integers(0, self.size, size=n)
        f = lambda a: torch.as_tensor(a[idx], dtype=torch.float32, device=device)
        return (f(self.grid), f(self.vec), torch.as_tensor(self.action[idx], device=device), f(self.reward),
                f(self.next_grid), f(self.next_vec), f(self.done))


class DynaAgent(Agent):
    algo = "dyna"

    def __init__(self, obs_config, grid_shape, n_vec, cfg=None, device="cpu", seed=0):
        self.obs_config = obs_config
        self.grid_shape = tuple(grid_shape)
        self.n_vec = n_vec
        self.cfg = c = cfg or DynaConfig()
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.q = QNetwork(self.grid_shape, n_vec, c.hidden).to(self.device)
        self.q_target = QNetwork(self.grid_shape, n_vec, c.hidden).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=c.lr)
        self.model = WorldModel(self.grid_shape, n_vec, c.model_hidden).to(self.device)
        self.model_opt = torch.optim.Adam(self.model.parameters(), lr=c.model_lr)
        self.q_updates = 0
        self.q_actor = self.q if self.device.type == "cpu" else QNetwork(self.grid_shape, n_vec, c.hidden)
        self.sync_actor()

    def sync_actor(self):
        if self.q_actor is not self.q:
            self.q_actor.load_state_dict({k: v.cpu() for k, v in self.q.state_dict().items()})

    @torch.no_grad()
    def act(self, obs, deterministic=True, epsilon=0.0):
        if not deterministic and self.rng.random() < epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return int(self.q_actor(*obs_to_torch(obs, "cpu")).argmax(1))

    def q_update(self, batch):
        grid, vec, action, reward, next_grid, next_vec, done = batch
        q = self.q(grid, vec).gather(1, action[:, None]).squeeze(1)
        with torch.no_grad():
            next_a = self.q(next_grid, next_vec).argmax(1, keepdim=True)
            next_q = self.q_target(next_grid, next_vec).gather(1, next_a).squeeze(1)
            target = reward + self.cfg.gamma * (1 - done) * next_q
        loss = F.smooth_l1_loss(q, target)
        self.q_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.grad_clip)
        self.q_opt.step()
        self.q_updates += 1
        if self.q_updates % self.cfg.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        if self.q_updates % self.cfg.actor_sync == 0:
            self.sync_actor()
        return loss.detach()

    def model_update(self, batch):
        grid, vec, action, reward, next_grid, next_vec, done = batch
        logits, pvec, prew, pdone = self.model(align(grid, action, self.obs_config.mode), vec, action)
        alive = 1 - done
        n_alive = alive.sum().clamp(min=1)
        grid_loss = F.binary_cross_entropy_with_logits(logits, next_grid, reduction="none").mean((1, 2, 3))
        grid_loss = (grid_loss * alive).sum() / n_alive
        vec_loss = (((pvec - next_vec) ** 2).mean(1) * alive).sum() / n_alive
        loss = grid_loss + vec_loss + F.mse_loss(prew, reward) + F.binary_cross_entropy_with_logits(pdone, done)
        self.model_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.model_opt.step()
        return loss.detach()

    @torch.no_grad()
    def imagine(self, real, imagined, epsilon):
        grid, vec = real.sample(self.cfg.rollout_batch, self.device)[:2]
        action = self.q(grid, vec).argmax(1)
        explore = torch.as_tensor(self.rng.random(len(grid)) < epsilon, device=self.device)
        action = torch.where(explore, torch.randint(0, N_ACTIONS, action.shape, device=self.device), action)
        logits, next_vec, reward, done = self.model(align(grid, action, self.obs_config.mode), vec, action)
        next_grid = (torch.sigmoid(logits) > 0.5).float()
        done = (done > 0).float()
        imagined.add(*(t.cpu().numpy() for t in (grid, vec, action, reward, next_grid, next_vec, done)))

    def save(self, path, extra=None):
        torch.save({
            "algo": self.algo,
            "obs_config": self.obs_config.to_dict(),
            "grid_shape": self.grid_shape,
            "n_vec": self.n_vec,
            "config": self.cfg.to_dict(),
            "q": {k: v.cpu() for k, v in self.q.state_dict().items()},
            "model": {k: v.cpu() for k, v in self.model.state_dict().items()},
            **(extra or {}),
        }, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        names = {f.name for f in fields(DynaConfig)}
        cfg = DynaConfig(**{k: v for k, v in ck["config"].items() if k in names})
        agent = cls(ObsConfig.from_dict(ck["obs_config"]), ck["grid_shape"], ck["n_vec"], cfg, device=device)
        agent.q.load_state_dict(ck["q"])
        agent.q_target.load_state_dict(ck["q"])
        agent.model.load_state_dict(ck["model"])
        agent.sync_actor()
        return agent
