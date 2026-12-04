from ..obs import build_obs
from .base import Opponent

_CACHE = {}


class FrozenOpponent(Opponent):
    def __init__(self, path, deterministic=True, device="cpu"):
        from ..agents import load_agent
        key = (path, device)
        if key not in _CACHE:
            _CACHE[key] = load_agent(path, device=device)
        self.agent = _CACHE[key]
        self.deterministic = deterministic
        self.name = f"frozen:{path}"

    def reset(self, game, pid, rng):
        super().reset(game, pid, rng)

    def act(self, game, pid):
        if getattr(self.agent, "options", None) is not None:
            if not hasattr(self, "_options_actor"):
                from ..options import OptionsActor
                self._options_actor = OptionsActor(self.agent, deterministic=self.deterministic)
                self._options_actor.reset(None, int(self.rng.integers(2**31)) if hasattr(self, "rng") else 0)
            class _G:
                pass
            view = _G()
            view.game, view.allow_pause = game, True
            return int(self._options_actor.act(view, None, pid))
        obs = build_obs(game, pid, self.agent.obs_config)
        return int(self.agent.act(obs, deterministic=self.deterministic))
