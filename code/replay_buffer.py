"""Fixed-capacity experience replay."""

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, observation_dim, seed=None):
        self.capacity = capacity
        self.observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.action_counts = np.zeros(2, dtype=np.int64)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def push(self, observation, action, reward, next_observation, terminated):
        """Store a transition. `terminated` must be False for time-limit truncation."""
        i = self.position
        if self.size == self.capacity:
            self.action_counts[self.actions[i]] -= 1  # This transition is being overwritten
        else:
            self.size += 1

        self.observations[i] = observation
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_observations[i] = next_observation
        self.terminated[i] = terminated
        self.action_counts[action] += 1
        self.position = (i + 1) % self.capacity

    def sample(self, batch_size, balance_above=1.0):
        """Sample uniformly, or half from each action if one exceeds the given fraction."""
        half = batch_size // 2
        skewed = self.action_counts.max() > balance_above * self.size
        if skewed and self.action_counts.min() >= batch_size - half:
            actions = self.actions[: self.size]
            index = np.concatenate([
                self.rng.choice(np.flatnonzero(actions == 0), half, replace=False),
                self.rng.choice(np.flatnonzero(actions == 1), batch_size - half, replace=False),
            ])
        else:
            index = self.rng.choice(self.size, batch_size, replace=False)

        return (
            self.observations[index],
            self.actions[index],
            self.rewards[index],
            self.next_observations[index],
            self.terminated[index],
        )
