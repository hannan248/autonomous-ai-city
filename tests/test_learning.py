"""Check learner constraints and compatibility with the original city."""
import numpy as np
import torch

from city.environment import CityEnv
from city.learning import CommitmentCityEnv, LearningCityEnv
from city.masked_dqn import MaskedDQN


def test_observations_and_rewards_keep_city_dynamics():
    old, new = CityEnv(), LearningCityEnv()
    old.reset(seed=37)
    observations, _ = new.reset(seed=37)
    assert all(obs.shape == (55,) for obs in observations.values())
    assert all(np.all((0 <= obs) & (obs <= 1)) for obs in observations.values())
    for _ in range(10):
        actions = {role: 1 for role in old.agents}
        _, previous_reward, _, _, previous_info = old.step(actions)
        _, reward, _, _, info = new.step(actions)
        assert old.city.metrics() == new.city.metrics()
        assert previous_info == info
    assert previous_reward != reward


def test_action_mask_keeps_wait_and_masks_only_impossible_actions():
    env = LearningCityEnv()
    obs, _ = env.reset(seed=1)
    env.city.cash = 65
    mask = env.action_masks()["infrastructure"]
    assert mask.tolist() == [True, True, False, False]
    agent = MaskedDQN(env.observation_size, 4, 5)
    with torch.no_grad():
        agent.network[-1].bias.copy_(torch.tensor([0.0, 0.0, 10.0, 20.0]))
    assert agent.act(obs["infrastructure"], mask=mask) in (0, 1)
    assert {agent.act(obs["infrastructure"], 1.0, mask) for _ in range(40)} == {0, 1}


def test_masked_double_dqn_uses_feasible_bootstrap():
    agent = MaskedDQN(1, 2, 5)
    agent.capacity = 64
    agent.batch_size = 2
    agent.warmup = 2
    with torch.no_grad():
        for network in (agent.network, agent.target):
            for layer in network.parameters():
                layer.zero_()
            network[-1].bias[1] = 100
    observation = np.zeros(1, dtype=np.float32)
    transition = (observation, 0, 0., observation, False, np.array([True, False]))
    assert agent.learn(transition) is None
    assert agent.learn(transition) == 0.



def test_commitment_reward_counts_capacity_when_it_is_reserved():
    env = CommitmentCityEnv()
    env.reset(seed=1)
    empty = env.capacity_balance()["healthcare"]
    env.city.build("hospital")
    reserved = env.capacity_balance()["healthcare"]
    assert reserved > empty
    site = next(iter(env.city.projects))
    kind, _ = env.city.projects.pop(site)
    env.city.tiles[site] = kind
    assert env.capacity_balance()["healthcare"] == reserved
