"""Independent CPU Deep Q-Networks with replay and target networks."""
from collections import deque
from random import Random

import numpy as np
import torch
from torch import nn


class DQN:
    def __init__(self, features: int, actions: int, seed: int):
        torch.manual_seed(seed)
        self.rng = Random(seed)
        self.actions = actions
        self.network = nn.Sequential(nn.Linear(features, 64), nn.ReLU(), nn.Linear(64, 64),
                                     nn.ReLU(), nn.Linear(64, actions))
        self.target = nn.Sequential(nn.Linear(features, 64), nn.ReLU(), nn.Linear(64, 64),
                                    nn.ReLU(), nn.Linear(64, actions))
        self.target.load_state_dict(self.network.state_dict())
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=0.001)
        self.replay = deque(maxlen=12000)
        self.updates = 0

    @torch.no_grad()
    def act(self, observation, epsilon=0.0):
        if epsilon and self.rng.random() < epsilon:
            return self.rng.randrange(self.actions)
        return int(self.network(torch.from_numpy(observation)).argmax().item())

    def learn(self, transition):
        self.replay.append(transition)
        if len(self.replay) < 64:
            return None
        obs, actions, rewards, next_obs, done = zip(*self.rng.sample(list(self.replay), 64))
        values = self.network(torch.from_numpy(np.stack(obs))).gather(
            1, torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        ).squeeze(1)
        with torch.no_grad():
            next_tensor = torch.from_numpy(np.stack(next_obs))
            best = self.network(next_tensor).argmax(dim=1, keepdim=True)
            targets = torch.tensor(rewards, dtype=torch.float32)
            targets += 0.98 * (~torch.tensor(done)) * self.target(next_tensor).gather(
                1, best
            ).squeeze(1)
        loss = nn.functional.smooth_l1_loss(values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 5)
        self.optimizer.step()
        self.updates += 1
        if self.updates % 100 == 0:
            self.target.load_state_dict(self.network.state_dict())
        return loss.item()
