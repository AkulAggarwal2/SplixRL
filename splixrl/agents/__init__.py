import importlib

import torch

from .base import Agent

REGISTRY = {
    "dyna": "splixrl.agents.dyna:DynaAgent",
    "ddqn": "splixrl.agents.ddqn:DDQNAgent",
    "ppo": "splixrl.agents.ppo:PPOAgent",
}


def agent_class(algo):
    module, _, name = REGISTRY[algo].partition(":")
    return getattr(importlib.import_module(module), name)


def load_agent(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    agent = agent_class(ckpt["algo"]).load(path, device=device)
    if getattr(agent, "options", None) is None and ckpt.get("options") is not None:
        agent.options = ckpt["options"]
    return agent


__all__ = ["Agent", "REGISTRY", "agent_class", "load_agent"]
