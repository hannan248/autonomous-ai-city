"""Simulation state and deterministic construction rules."""
from collections import Counter
from dataclasses import dataclass, field
from math import exp
from random import Random


@dataclass(frozen=True)
class Building:
    cost: int
    upkeep: int
    capacity: int
    quarters: int


BUILDINGS = {
    "house": Building(180, 2, 32, 2),
    "hospital": Building(440, 12, 130, 4),
    "road": Building(65, 1, 90, 1),
    "power": Building(400, 10, 190, 3),
    "water": Building(360, 9, 190, 3),
    "shop": Building(240, 3, 21, 2),
    "factory": Building(330, 5, 38, 3),
    "school": Building(290, 8, 95, 3),
    "park": Building(95, 2, 115, 1),
}

ROLES = {
    "housing": ("house",),
    "healthcare": ("hospital",),
    "infrastructure": ("road", "power", "water"),
    "economy": ("shop", "factory"),
    "public_services": ("school", "park"),
}


@dataclass(frozen=True)
class Config:
    years: int = 40
    size: int = 20
    budget: int = 2400
    population: int = 68
    start_year: int = 2025

    def __post_init__(self):
        if self.years < 1 or not 10 <= self.size <= 40 or self.budget < 0 or self.population < 1:
            raise ValueError("Use years >= 1, 10 <= size <= 40, budget >= 0 and population >= 1")


@dataclass
class City:
    config: Config
    seed: int | None
    quarter: int = 0
    tiles: dict[tuple[int, int], str] = field(default_factory=dict)
    projects: dict[tuple[int, int], tuple[str, int]] = field(default_factory=dict)

    def __post_init__(self):
        self.rng = Random(self.seed)
        self.cash = float(self.config.budget)
        self.population = self.config.population
        self.spent = self.revenue = self.upkeep = self.industrial_income = 0
        self.births = self.deaths = self.migration = 0
        self.arrears = 0.0
        center = self.config.size // 2
        settlement = {
            "road": [(0, 0), (1, 0)],
            "house": [(-1, 0), (0, 1), (1, 1)],
            "shop": [(0, -1), (1, -1)],
            "power": [(2, 0)],
            "water": [(2, 1)],
            "school": [(-1, 1)],
        }
        for kind, offsets in settlement.items():
            for x, y in offsets:
                self.tiles[center + x, center + y] = kind
        self.land = [(x, y) for x in range(self.config.size) for y in range(self.config.size)]
        edge = self.config.size - 1
        self.river = {(edge - (y // 4) % 2, y) for y in range(self.config.size)}
        self.ore = {(x, y) for x, y in self.land if x < 3 and (x + y) % 4 == 0}
        self.land.sort(key=lambda p: (abs(p[0] - center) + abs(p[1] - center), p))

    def site(self, kind: str) -> tuple[int, int] | None:
        """Assign land deterministically. Industrial parcels prioritize mineral deposits."""
        choices = self.land
        if kind == "factory":
            choices = sorted(self.land, key=lambda p: p not in self.ore)
        return next((p for p in choices if p not in self.tiles and p not in self.projects
                     and p not in self.river), None)

    def build(self, kind: str) -> str:
        spec = BUILDINGS[kind]
        site = self.site(kind) if self.cash >= spec.cost else None
        if site is None:
            return "unaffordable" if self.cash < spec.cost else "no land"
        self.cash -= spec.cost
        self.spent += spec.cost
        self.projects[site] = kind, self.quarter + spec.quarters
        return "started"

    def metrics(self) -> dict[str, float]:
        counts = Counter(self.tiles.values())
        capacity = {k: counts[k] * b.capacity for k, b in BUILDINGS.items()}
        population = max(1, self.population)
        jobs = capacity["shop"] + capacity["factory"] + counts["hospital"] * 8
        jobs += counts["school"] * 4 + counts["power"] * 3 + counts["water"] * 3
        employment = min(1.0, jobs / max(1, population * 0.56))
        coverage = lambda kind: min(1.0, capacity[kind] / population)  # noqa: E731
        healthcare, education = coverage("hospital"), coverage("school")
        power, water = coverage("power"), coverage("water")
        congestion = max(0.0, 1 - capacity["road"] / population)
        pollution = 1 - exp(-max(0, counts["factory"] * 0.13 - counts["park"] * 0.045))
        housing, parks = coverage("house"), coverage("park")
        satisfaction = max(0.0, 0.20 * housing + 0.20 * employment + 0.15 * healthcare
                           + 0.10 * education + 0.12 * power + 0.12 * water + 0.11 * parks
                           - 0.15 * pollution - 0.12 * congestion)
        reliability = (power + water + 1 - congestion) / 3
        finance = self.cash / (self.cash + 1500 + 3 * self.arrears)
        growth = 1 - exp(-population / 500)
        efficiency = (min(population, capacity["power"]) + min(population, capacity["water"])) / max(
            1, capacity["power"] + capacity["water"]
        )
        score = (0.25 * satisfaction + 0.15 * finance + 0.15 * growth + 0.10 * healthcare
                 + 0.10 * education + 0.10 * reliability + 0.10 * employment + 0.05 * efficiency)
        return dict(population=self.population, budget=self.cash, satisfaction=satisfaction,
                    employment=employment, unemployment=1-employment, healthcare=healthcare,
                    education=education, electricity=power, water=water, congestion=congestion,
                    pollution=pollution, housing=housing, parks=parks, reliability=reliability,
                    resource_efficiency=efficiency, finance=finance, score=score * 100,
                    housing_capacity=capacity["house"], healthcare_capacity=capacity["hospital"],
                    education_capacity=capacity["school"], jobs=jobs, buildings=sum(counts.values()),
                    tax_revenue=self.revenue, upkeep=self.upkeep, arrears=self.arrears,
                    construction_spend=self.spent, births=self.births, deaths=self.deaths,
                    net_migration=self.migration, projects=len(self.projects))

    def advance(self) -> None:
        """Complete projects, settle finances and update demographics for one quarter."""
        self.quarter += 1
        for site, (kind, due) in list(self.projects.items()):
            if due <= self.quarter:
                self.tiles[site] = kind
                del self.projects[site]
        m = self.metrics()
        workers = min(m["jobs"], self.population * 0.56)
        ore_income = 6 * sum(self.tiles.get(p) == "factory" for p in self.ore)
        self.revenue = round(workers * 2.5 + self.population * 0.25 + ore_income, 2)
        self.industrial_income = ore_income
        self.upkeep = sum(BUILDINGS[k].upkeep for k in self.tiles.values())
        balance = self.cash + self.revenue - self.upkeep - self.arrears
        self.cash, self.arrears = max(0, balance), max(0, -balance)

        def stochastic_round(value):
            return int(value + self.rng.random()) if value >= 0 else -int(-value + self.rng.random())

        self.births = stochastic_round(self.population * (0.004 + 0.003 * m["satisfaction"]))
        self.deaths = stochastic_round(self.population * (0.002 + 0.003 * (1 - m["healthcare"])))
        demand = stochastic_round(self.population * (m["satisfaction"] - 0.61) * 0.16)
        vacancy = max(0, m["housing_capacity"] - self.population - self.births + self.deaths)
        self.migration = min(demand, vacancy)
        self.population = max(0, self.population + self.births - self.deaths + self.migration)
