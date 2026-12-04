from pathlib import Path

from .base import Opponent, bfs_first_action, safe_actions
from .bots import ChaserBot, CutterBot, InvaderBot, LoopBot, ProwlerBot, RandomBot

BOTS = {
    "random": lambda **kw: RandomBot(safe=False, **kw),
    "random_safe": lambda **kw: RandomBot(safe=True, **kw),
    "loop": LoopBot,
    "chaser": ChaserBot,
    "invader": InvaderBot,
    "cutter": CutterBot,
    "prowler": ProwlerBot,
    "hunter": lambda **kw: ChaserBot(**{"chase_radius": 20, "chase_max_trail": 45, **kw}),
    "stalker": lambda **kw: ChaserBot(**{"chase_radius": 80, "chase_max_trail": 90, **kw}),
    "human": lambda **kw: ChaserBot(**{"chase_radius": 40, "chase_max_trail": 60, "vision": 25, "reaction": 4, **kw}),
    "greedy": lambda **kw: LoopBot(**{
        "min_out": 5, "max_out": 12, "min_side": 5, "max_side": 14,
        "danger_dist": 1, "max_trail": 70, "keep_away": 1, **kw,
    }),
}

DEFAULT_POOL = ("random_safe", "loop", "chaser")


def _parse_value(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def make_opponent(spec):
    if isinstance(spec, Opponent):
        raise TypeError("pass a spec string or a factory, not an Opponent instance (they hold per-episode state)")
    if callable(spec) and not isinstance(spec, str):
        return spec()
    if not isinstance(spec, str):
        raise TypeError(f"bad opponent spec {spec!r}")
    if spec.startswith("frozen:"):
        from .frozen import FrozenOpponent
        return FrozenOpponent(spec[len("frozen:") :])
    name, _, query = spec.partition("?")
    if name not in BOTS:
        raise ValueError(f"unknown opponent {name!r}; choose from {sorted(BOTS)} or frozen:<path>")
    kwargs = {}
    if query:
        for part in query.split("&"):
            k, _, v = part.partition("=")
            kwargs[k] = _parse_value(v)
    return BOTS[name](**kwargs)


def opponent_label(spec):
    if isinstance(spec, str):
        if spec.startswith("frozen:"):
            p = Path(spec[len("frozen:") :])
            return "frozen:" + "/".join(p.with_suffix("").parts[-3:])
        return spec
    return getattr(spec, "__name__", repr(spec))


__all__ = [
    "BOTS",
    "DEFAULT_POOL",
    "ChaserBot",
    "InvaderBot",
    "LoopBot",
    "Opponent",
    "RandomBot",
    "bfs_first_action",
    "make_opponent",
    "opponent_label",
    "safe_actions",
]
