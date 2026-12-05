"""Versioned learning inputs and rewards. City dynamics remain in CityEnv."""
import numpy as np

from .environment import CityEnv, REWARD_WEIGHTS
from .simulation import BUILDINGS, ROLES


class LearningCityEnv(CityEnv):
    observation_size = 55

    def action_masks(self):
        """Exclude only individually impossible proposals; simultaneous bids may conflict."""
        city = self.city
        room = len(city.land) > len(city.river) + len(city.tiles) + len(city.projects)
        return {
            role: np.array([True, *(room and city.cash >= BUILDINGS[k].cost for k in kinds)],
                           dtype=np.bool_)
            for role, kinds in ROLES.items()
        }

    def observations(self):
        base = super().observations()
        city = self.city
        m = city.metrics()
        occupied = len(city.tiles) + len(city.projects)
        demand = max(1, m["population"])
        counts = {kind: 0 for kind in BUILDINGS}
        for kind in city.tiles.values():
            counts[kind] += 1
        pipeline = {kind: 0.0 for kind in BUILDINGS}
        for kind, due in city.projects.values():
            pipeline[kind] += BUILDINGS[kind].capacity / (1 + max(0, due - city.quarter - 1))
        usable_land = len(city.land) - len(city.river)
        features = np.array([
            *(counts[k] * spec.capacity / (demand + counts[k] * spec.capacity)
              for k, spec in BUILDINGS.items()),
            *(pipeline[k] / (demand + pipeline[k]) for k in BUILDINGS),
            max(0.0, 1 - occupied / usable_land),
            m["arrears"] / (m["arrears"] + 1000),
            m["upkeep"] / (1 + m["upkeep"] + m["tax_revenue"]),
            m["finance"], m["score"] / 100,
        ], dtype=np.float32)
        return {role: np.concatenate((obs, features)) for role, obs in base.items()}

    def step(self, actions):
        observations, rewards, done, truncated, infos = super().step(actions)
        metrics = self.city.metrics()
        for role, info in infos.items():
            weights = REWARD_WEIGHTS[role]
            local = sum(abs(weight) * self.service(key, weight, metrics)
                        for key, weight in weights.items()) / sum(map(abs, weights.values()))
            # Persistent service gaps carry a cost every quarter. Centers keep targets near zero.
            reward = .8 * (metrics["score"] / 100 - .65) + .45 * (local - .75)
            if info["outcome"] == "started":
                reward -= BUILDINGS[info["action"]].cost / 20000
            elif info["outcome"] != "wait":
                reward -= .07
            reward -= min(.25, metrics["arrears"] / 2000)
            rewards[role] = reward
        return observations, rewards, done, truncated, infos

    @staticmethod
    def service(key, weight, metrics):
        if key == "population":
            population = metrics[key]
            return population / (population + 400)
        return metrics[key] if weight > 0 else 1 - metrics[key]

class CommitmentCityEnv(LearningCityEnv):
    """Add immediate service-balance credit when funding reserves capacity."""

    def capacity_balance(self):
        city = self.city
        population = max(1, city.population)
        counts = dict.fromkeys(BUILDINGS, 0)
        for kind in city.tiles.values():
            counts[kind] += 1
        for kind, _ in city.projects.values():
            counts[kind] += 1
        ratios = {k: counts[k] * b.capacity / population for k, b in BUILDINGS.items()}
        ratios["house"] /= 1.15
        jobs = ratios["shop"] + ratios["factory"]
        jobs += (counts["hospital"] * 8 + counts["school"] * 4
                 + counts["power"] * 3 + counts["water"] * 3) / population
        supplies = {
            "housing": (ratios["house"],),
            "healthcare": (ratios["hospital"],),
            "infrastructure": (ratios["road"], ratios["power"], ratios["water"]),
            "economy": (jobs / .56,),
            "public_services": (ratios["school"], ratios["park"]),
        }
        return {role: -sum(max(0., 1 - value) ** 2 + .15 * min(3., max(0., value - 1)) ** 2
                           for value in values) / len(values) for role, values in supplies.items()}

    def step(self, actions):
        before = self.capacity_balance()
        obs, rewards, done, truncated, infos = super().step(actions)
        after = self.capacity_balance()
        for role in rewards:
            rewards[role] += 1.25 * (after[role] - before[role]) + .25 * after[role]
        return obs, rewards, done, truncated, infos
