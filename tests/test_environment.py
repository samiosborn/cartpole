import numpy as np
import pytest

from environment import REWARD_MIN, THETA_THRESHOLD, X_THRESHOLD, Environment


def rollout(seed, actions):
    env = Environment()
    return [env.reset(seed)] + [env.step(action)[0] for action in actions]


def test_same_seed_and_actions_give_identical_trajectories():
    actions = np.random.default_rng(0).choice([-1, 1], 100)
    np.testing.assert_array_equal(rollout(3, actions), rollout(3, actions))
    assert not np.array_equal(rollout(3, actions)[0], rollout(4, actions)[0])


def test_physics_and_reward_match_the_legacy_implementation():
    """Expected values were produced by the simulator at the tag legacy-2-state."""
    env = Environment()
    env.x, env.x_dot, env.theta, env.theta_dot = 0.05, -0.02, 0.03, 0.01
    total = sum(env.step([1, 1, -1, 1, -1][i % 5])[1] for i in range(100))
    expected = [0.565862949356398, 0.977225429661162, -0.4162317708792219, -1.0453628635634598]
    np.testing.assert_allclose(env.state, expected, rtol=1e-12)
    assert total == pytest.approx(84.78064972539902)


@pytest.mark.parametrize(
    ("name", "limit"), [("x", X_THRESHOLD), ("theta", THETA_THRESHOLD)]
)
def test_leaving_the_allowed_range_terminates(name, limit):
    env = Environment(max_steps=1)  # Failure on the last step is still a failure
    setattr(env, name, limit + 0.1)
    _, reward, terminated, truncated = env.step(1)
    assert (reward, terminated, truncated) == (REWARD_MIN, True, False)


def test_time_limit_truncates_after_exactly_max_steps():
    env = Environment(max_steps=5, seed=0)
    flags = [env.step(1)[2:] for _ in range(5)]
    assert flags == [(False, False)] * 4 + [(False, True)]
    env.reset()
    assert env.steps == 0
