"""Masked Double DQN with fixed-size array replay for CPU experiments."""
import numpy as np
import torch
from torch import nn

from .agents import DQN


class MaskedDQN(DQN):
    capacity = 20000
    batch_size = 64
    update_every = 2
    target_interval = 250
    discount = .97
    learning_rate = .0004
    warmup = 256

    def __init__(self, features, actions, seed):
        super().__init__(features, actions, seed)
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.learning_rate)
        self.random = np.random.default_rng(seed)
        self.replay = (
            np.empty((self.capacity, features), dtype=np.float32),
            np.empty(self.capacity, dtype=np.int64),
            np.empty(self.capacity, dtype=np.float32),
            np.empty((self.capacity, features), dtype=np.float32),
            np.empty(self.capacity, dtype=np.bool_),
            np.empty((self.capacity, actions), dtype=np.bool_),
        )
        self.transitions = 0

    @torch.no_grad()
    def act(self, observation, epsilon=0.0, mask=None):
        if mask is None:
            mask = np.ones(self.actions, dtype=np.bool_)
        if epsilon and self.random.random() < epsilon:
            return int(self.random.choice(np.flatnonzero(mask)))
        values = self.network(torch.from_numpy(observation))
        return int(values.masked_fill(~torch.from_numpy(mask), -torch.inf).argmax().item())

    def learn(self, transition):
        if len(transition) == 5:
            transition = (*transition, np.ones(self.actions, dtype=np.bool_))
        index = self.transitions % self.capacity
        for field, value in zip(self.replay, transition):
            field[index] = value
        self.transitions += 1
        if self.transitions < self.warmup or self.transitions % self.update_every:
            return None
        indices = self.random.choice(min(self.transitions, self.capacity), self.batch_size, replace=False)
        obs, actions, rewards, next_obs, done, masks = (
            torch.from_numpy(field[indices]) for field in self.replay
        )
        values = self.network(obs).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            best = self.network(next_obs).masked_fill(~masks, -torch.inf).argmax(dim=1, keepdim=True)
            future = self.target(next_obs).gather(1, best).squeeze(1)
            targets = rewards + self.discount * (~done) * future
        loss = nn.functional.smooth_l1_loss(values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 5)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.network.state_dict())
        return loss.item()
