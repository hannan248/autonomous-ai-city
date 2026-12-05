"""Verify optimizer updates and portable frozen weights."""
import numpy as np

from city.agents import DQN
from city.environment import CityEnv
from city.experiment import load_models, policies, save_models


def test_learning_and_checkpoint(tmp_path):
    env = CityEnv()
    models = policies(env, 7)
    model = models["housing"]
    state = np.ones(env.observation_size, dtype=np.float32)
    before = model.network[0].weight.detach().clone()
    for _ in range(65):
        model.learn((state, 0, 1.0, state, True))
    assert isinstance(model, DQN)
    assert model.updates == 2
    assert not before.equal(model.network[0].weight)
    save_models(models, tmp_path)
    loaded = policies(env, 8)
    load_models(loaded, tmp_path / "policies.pt")
    assert loaded["housing"].network[0].weight.equal(model.network[0].weight)
    assert loaded["housing"].act(state) == model.act(state)
