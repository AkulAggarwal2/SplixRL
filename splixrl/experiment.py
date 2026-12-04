from .opponents import DEFAULT_POOL
from .rewards import RewardConfig

ROUND0 = {
    "env": {
        "size": 20,
        "opponents": list(DEFAULT_POOL),
        "n_opponents": 1,
        "max_steps": 500,
        "spawn_radius": 2,
        "obs_mode": "local",
        "view_radius": 7,
        "lag_prob": 0.0,
    },
    "reward_preset": "v2",
    "gamma": 0.99,
    "steps": 200_000,
    "seeds": (0, 1, 2),
    "eval_opponents": list(DEFAULT_POOL),
    "eval_episodes": 20,
    "eval_every": 10_000,
    "final_eval_episodes": 100,
}


def round0_env_kwargs():
    reward = RewardConfig.preset(ROUND0["reward_preset"])
    reward.gamma = ROUND0["gamma"]
    return {**ROUND0["env"], "opponents": list(ROUND0["env"]["opponents"]), "reward": reward.to_dict()}
