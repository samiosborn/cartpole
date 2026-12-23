import numpy as np
import torch

from agent import Agent
from environment import THETA_DOT_SCALE, THETA_THRESHOLD, X_DOT_SCALE, X_THRESHOLD
from observations import STATE_SCALES, observe

STATE = np.array([1.0, -1.5, 0.5, 2.0])


def test_two_state_observation_is_angle_and_angular_velocity():
    expected = [0.5 / THETA_THRESHOLD, 2.0 / THETA_DOT_SCALE]
    np.testing.assert_allclose(observe(STATE, ["theta", "theta_dot"]), expected, rtol=1e-6)


def test_four_state_observation_order():
    expected = [
        1.0 / X_THRESHOLD, -1.5 / X_DOT_SCALE, 0.5 / THETA_THRESHOLD, 2.0 / THETA_DOT_SCALE
    ]
    names = ["x", "x_dot", "theta", "theta_dot"]
    np.testing.assert_allclose(observe(STATE, names), expected, rtol=1e-6)


def test_batched_and_single_observations_agree(config):
    names = config["observation"]
    batch = np.stack([STATE, -STATE, STATE_SCALES])
    observed = observe(batch, names)
    assert observed.shape == (3, len(names))
    assert observed.dtype == np.float32
    np.testing.assert_array_equal(observed, [observe(state, names) for state in batch])
    np.testing.assert_array_equal(observed[2], np.ones(len(names)))


def test_network_input_follows_the_configuration(config):
    agent = Agent(config)
    assert agent.online.hidden[0].in_features == len(config["observation"])


def test_acting_and_diagnostics_use_the_training_normalisation(config):
    agent = Agent(config)
    with torch.no_grad():
        q = agent.online(torch.from_numpy(observe(STATE, config["observation"]))).numpy()
    np.testing.assert_allclose(agent.q_values(STATE), q, rtol=1e-6)

    corner = np.array([0, 0, THETA_THRESHOLD, -THETA_DOT_SCALE])
    q = agent.q_values(corner)
    grid = agent.q_difference_grid(points=5)
    assert grid.shape == (5, 5)
    np.testing.assert_allclose(grid[-1, 0], q[1] - q[0], atol=1e-5)
