from abc import ABC, abstractmethod

import torch

from ..obs import ObsConfig


class Agent(ABC):
    algo: str = "base"
    obs_config: ObsConfig

    @abstractmethod
    def act(self, obs, deterministic=True):
        pass

    @abstractmethod
    def save(self, path):
        pass

    @classmethod
    @abstractmethod
    def load(cls, path, device="cpu"):
        ...


def obs_to_torch(obs, device):
    grid = torch.as_tensor(obs["grid"], dtype=torch.float32, device=device)
    vec = torch.as_tensor(obs["vec"], dtype=torch.float32, device=device)
    if grid.dim() == 3:
        grid, vec = grid.unsqueeze(0), vec.unsqueeze(0)
    return grid, vec
