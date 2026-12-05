"""Simulation invariants and API integration checks."""
from random import Random

import pytest
import numpy as np

from city.baselines import baseline
from city.environment import CityEnv
from city.simulation import BUILDINGS, City, Config


def test_construction_reserves_land_and_charges_once():
    city = City(Config(budget=BUILDINGS["hospital"].cost), 1)
    assert city.build("hospital") == "started"
    assert city.cash == 0
    assert city.build("road") == "unaffordable"
    site = next(iter(city.projects))
    assert site not in city.river
    for _ in range(3):
        city.advance()
        assert site not in city.tiles
    city.advance()
    assert city.tiles[site] == "hospital"
    assert city.spent == BUILDINGS["hospital"].cost


def test_validation_is_atomic():
    env = CityEnv()
    env.reset(seed=9)
    actions = dict.fromkeys(env.agents, 1)
    actions["public_services"] = 500
    with pytest.raises(ValueError):
        env.step(actions)
    assert env.city.quarter == 0
    assert env.city.cash == env.config.budget
    assert not env.city.projects


def test_budget_conflict_rotates():
    env = CityEnv(Config(budget=240))
    env.reset(seed=9)
    actions = dict.fromkeys(env.agents, 0)
    actions.update(housing=1, economy=1)
    _, _, _, _, info = env.step(actions)
    assert info["housing"]["outcome"] == "started"
    assert info["economy"]["outcome"] == "unaffordable"


def test_reproducible_full_horizon():
    def trajectory():
        env = CityEnv(Config(years=2))
        env.reset(seed=13)
        rng = Random(4)
        states = []
        while env.agents:
            obs, _, _, _, _ = env.step(baseline(env, "random", rng))
            for value in obs.values():
                assert value.shape == (env.observation_size,)
                assert value.dtype == np.float32
                assert np.all((0 <= value) & (value <= 1))
            assert env.city.cash >= 0
            states.append(env.city.metrics())
        return states

    assert trajectory() == trajectory()
    assert len(trajectory()) == 8


def test_pettingzoo_contract():
    pettingzoo_test = pytest.importorskip("pettingzoo.test")
    from city.pettingzoo_env import PettingZooCityEnv

    pettingzoo_test.parallel_api_test(PettingZooCityEnv(Config(years=2)), num_cycles=10)
