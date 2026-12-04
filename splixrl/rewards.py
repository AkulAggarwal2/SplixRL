from dataclasses import asdict, dataclass


@dataclass
class RewardConfig:
    capture_per_cell: float = 0.1
    lost_per_cell: float = 0.0
    kill: float = 3.0
    death: float = -3.0
    death_per_cell: float = 0.0
    win: float = 0.0
    rank_bonus: float = 0.0
    step: float = 0.0
    turn_cost: float = 0.0
    pause_cost: float = 0.0
    pause_free_radius: int = 0
    shaping: float = 0.0
    gamma: float = 0.99

    @classmethod
    def preset(cls, name):
        presets = {
            "v1": {},
            "v2": {"death_per_cell": 0.1, "lost_per_cell": 0.1},
            "score": {"capture_per_cell": 0.01, "kill": 5.0, "death": 0.0,
                      "death_per_cell": 0.01, "lost_per_cell": 0.01},
            "score_rank": {"capture_per_cell": 0.01, "kill": 5.0, "death": 0.0,
                           "death_per_cell": 0.01, "lost_per_cell": 0.01, "rank_bonus": 3.0},
        }
        return cls(**presets[name])

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**(d or {}))
