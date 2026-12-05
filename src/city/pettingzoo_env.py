"""Gymnasium spaces and the PettingZoo ParallelEnv adapter."""
import numpy as np
from gymnasium.spaces import Box, Discrete
from pettingzoo import ParallelEnv

from .environment import CityEnv
from .simulation import Config


class PettingZooCityEnv(CityEnv, ParallelEnv):
    def __init__(self, config: Config = Config()):
        super().__init__(config)
        self.action_spaces = {role: Discrete(self.action_count(role)) for role in self.possible_agents}
        self.observation_spaces = {
            role: Box(0, 1, shape=(self.observation_size,), dtype=np.float32)
            for role in self.possible_agents
        }

    def action_space(self, agent):
        return self.action_spaces[agent]

    def observation_space(self, agent):
        return self.observation_spaces[agent]
