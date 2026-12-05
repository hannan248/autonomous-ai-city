"""Quarterly multi-agent environment independent of rendering and RL libraries."""
from numbers import Integral

import numpy as np

from .simulation import BUILDINGS, ROLES, City, Config

REWARD_WEIGHTS = {
    "housing": {"housing": 1.1, "population": 0.7},
    "healthcare": {"healthcare": 1.4},
    "infrastructure": {"electricity": 0.6, "water": 0.6, "congestion": -0.6},
    "economy": {"employment": 0.9, "finance": 0.6, "pollution": -0.6},
    "public_services": {"education": 0.8, "parks": 0.45, "satisfaction": 0.5},
}


class CityEnv:
    """All roles submit actions before the budget is allocated for a quarter."""

    metadata = {"name": "autonomous_city_v1", "render_modes": []}
    render_mode = None
    observation_size = 32

    def __init__(self, config: Config = Config()):
        self.config = config
        self.possible_agents = list(ROLES)
        self.agents = []

    def action_count(self, agent: str) -> int:
        return len(ROLES[agent]) + 1

    def reset(self, seed=None, options=None):
        self.city = City(self.config, seed)
        self.agents = self.possible_agents.copy()
        return self.observations(), {role: {} for role in self.agents}

    def observations(self):
        m = self.city.metrics()
        pending = [sum(k == kind for k, _ in self.city.projects.values()) for kind in BUILDINGS]
        counts = [sum(k == kind for k in self.city.tiles.values()) for kind in BUILDINGS]
        values = np.array([
            m["population"] / (m["population"] + 300), m["budget"] / (m["budget"] + 1800),
            *(m[k] for k in ("housing", "healthcare", "education", "electricity", "water",
                             "employment", "congestion", "pollution", "parks", "satisfaction",
                             "resource_efficiency")),
            self.city.quarter / (4 * self.config.years),
            *(count / (1 + count) for count in pending),
            *(count / (1 + count) for count in counts),
        ], dtype=np.float32)
        return {role: values.copy() for role in self.agents}

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Reset the environment before stepping")
        if set(actions) != set(self.agents) or any(
            not isinstance(action, Integral) or not 0 <= action < self.action_count(role)
            for role, action in actions.items()
        ):
            raise ValueError("Supply one valid discrete action for each active role")
        before = self.city.metrics()
        offset = self.city.quarter % len(self.agents)
        order = self.agents[offset:] + self.agents[:offset]
        infos = {}
        self.construction_charges = {}
        for role in order:
            action = actions[role]
            kind = ROLES[role][action - 1] if action else "wait"
            treasury = self.city.cash
            outcome = self.city.build(kind) if action else "wait"
            self.construction_charges[role] = treasury - self.city.cash
            infos[role] = {"action": kind, "outcome": outcome}
        self.city.advance()
        after = self.city.metrics()
        delta = {key: after[key] - before[key] for key in before}
        delta["population"] /= 100
        rewards = {}
        for role, info in infos.items():
            reward = 0.025 * delta["score"] + sum(
                weight * delta[key] for key, weight in REWARD_WEIGHTS[role].items()
            )
            if info["outcome"] == "started":
                reward -= 0.025 + BUILDINGS[info["action"]].cost / 12000
            elif info["outcome"] != "wait":
                reward -= 0.13
            reward -= min(0.25, after["arrears"] / 2000)
            rewards[role] = reward
        done = self.city.quarter >= 4 * self.config.years
        observations = self.observations()
        terminated = dict.fromkeys(self.agents, done)
        truncated = dict.fromkeys(self.agents, False)
        if done:
            self.agents = []
        return observations, rewards, terminated, truncated, infos
