"""Comparison policies with distinct, reproducible random streams."""
from .simulation import BUILDINGS, ROLES


def baseline(env, mode, rng):
    if mode == "random":
        return {role: rng.randrange(env.action_count(role)) for role in env.agents}
    city = env.city
    m = city.metrics()
    population = m["population"]
    thresholds = {
        "house": (population * 1.16, m["housing_capacity"]),
        "hospital": (population * 1.02, m["healthcare_capacity"]),
        "school": (population * 1.01, m["education_capacity"]),
        "power": (population * 1.06, sum(k == "power" for k in city.tiles.values()) * 190),
        "water": (population * 1.06, sum(k == "water" for k in city.tiles.values()) * 190),
        "road": (population, sum(k == "road" for k in city.tiles.values()) * 90),
        "shop": (population * 0.60, m["jobs"]),
        "factory": (population * 0.75 if m["pollution"] < 0.13 else 0, m["jobs"]),
        "park": (population * 0.8, sum(k == "park" for k in city.tiles.values()) * 115),
    }

    def priority(kind):
        demand, supply = thresholds[kind]
        supply += BUILDINGS[kind].capacity * sum(k == kind for k, _ in city.projects.values())
        if city.cash < BUILDINGS[kind].cost + 240:
            return 0
        return (demand - supply) / max(1, demand)

    actions = {}
    for role, kinds in ROLES.items():
        index = max(range(len(kinds)), key=lambda i: priority(kinds[i]))
        actions[role] = index + 1 if priority(kinds[index]) > 0 else 0
    return actions
