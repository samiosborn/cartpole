import numpy as np

from replay_buffer import ReplayBuffer


def filled(actions, capacity):
    buffer = ReplayBuffer(capacity, 1, seed=0)
    for i, action in enumerate(actions):
        buffer.push([i], action, i, [i + 1], False)
    return buffer


def test_overwriting_replaces_the_oldest_and_keeps_counts_correct():
    buffer = filled([0, 0, 0, 1, 1], capacity=3)
    assert len(buffer) == 3
    assert buffer.action_counts.tolist() == [1, 2]
    assert sorted(buffer.rewards) == [2, 3, 4]


def test_sample_keeps_transitions_intact():
    buffer = filled([0, 1] * 10, capacity=20)
    observations, actions, rewards, next_observations, _ = buffer.sample(8)
    np.testing.assert_array_equal(observations[:, 0], rewards)
    np.testing.assert_array_equal(next_observations, observations + 1)
    np.testing.assert_array_equal(actions, rewards.astype(int) % 2)
    assert len(set(rewards)) == 8


def test_skewed_buffer_is_sampled_evenly():
    buffer = filled([0] * 90 + [1] * 10, capacity=100)
    assert buffer.sample(20, balance_above=0.7)[1].sum() == 10
    # Too few of the rare action to fill half the batch: fall back to uniform
    assert len(buffer.sample(40, balance_above=0.7)[1]) == 40
