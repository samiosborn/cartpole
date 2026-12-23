"""CartPole physics, reward and termination.

The simulator always holds the complete state [x, x_dot, theta, theta_dot] in SI units,
with theta measured from upright. What a policy sees of it is decided in observations.py.
"""

import math

import numpy as np

# Dynamics
GRAVITY = 4.0
TIME_STEP = 0.01
MASS_CART = 10.0
MASS_POLE = 1.0
POLE_LENGTH_HALF = 1.0
CART_FORCE = 50.0

# Termination
X_THRESHOLD = 2.0
THETA_THRESHOLD = math.radians(60)

# Speeds used for scaling only; exceeding them does not end an episode
X_DOT_SCALE = 3.0
THETA_DOT_SCALE = 5.0

# Reward bounds; the minimum is also the reward for termination
REWARD_MIN = -5.0
REWARD_MAX = 1.0

# Half-widths of the uniform initial distribution of [x, x_dot, theta, theta_dot]
INITIAL_STATE_RANGE = np.array([0.10, 0.05, 0.05, 0.05])

# Force directions available to an agent, indexed by network output
ACTIONS = (-1, 1)


def horizon_steps(seconds):
    return round(seconds / TIME_STEP)


class Environment:
    def __init__(self, max_steps=None, seed=None):
        """max_steps is the time limit; None means the episode is never truncated."""
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset()

    @property
    def state(self):
        return np.array([self.x, self.x_dot, self.theta, self.theta_dot])

    def reset(self, seed=None):
        """Draw a new initial state. Passing a seed makes it reproducible."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        initial = self.rng.uniform(-INITIAL_STATE_RANGE, INITIAL_STATE_RANGE)
        self.x, self.x_dot, self.theta, self.theta_dot = initial.tolist()
        self.steps = 0
        return self.state

    def step(self, direction):
        """Push the cart with direction * CART_FORCE for one time step.

        Returns (state, reward, terminated, truncated). `terminated` is a physical failure;
        `truncated` means only that time ran out, so the final state still has future value.
        """
        x_ddot, theta_ddot = self.dynamics(direction * CART_FORCE)

        # Semi-implicit Euler: positions are advanced with the updated velocities
        self.x_dot += x_ddot * TIME_STEP
        self.theta_dot += theta_ddot * TIME_STEP
        self.x += self.x_dot * TIME_STEP
        self.theta += self.theta_dot * TIME_STEP
        self.steps += 1

        terminated = abs(self.x) > X_THRESHOLD or abs(self.theta) > THETA_THRESHOLD
        truncated = not terminated and self.max_steps is not None and self.steps >= self.max_steps
        return self.state, self.reward(terminated), terminated, truncated

    def dynamics(self, force):
        total_mass = MASS_CART + MASS_POLE
        sin_theta = math.sin(self.theta)
        cos_theta = math.cos(self.theta)

        temp = (force + MASS_POLE * POLE_LENGTH_HALF * self.theta_dot**2 * sin_theta) / total_mass
        numerator = GRAVITY * sin_theta - cos_theta * temp
        denominator = POLE_LENGTH_HALF * (4.0 / 3.0 - MASS_POLE * cos_theta**2 / total_mass)
        theta_ddot = numerator / denominator
        x_ddot = temp - MASS_POLE * POLE_LENGTH_HALF * theta_ddot * cos_theta / total_mass
        return x_ddot, theta_ddot

    def reward(self, terminated):
        if terminated:
            return REWARD_MIN

        angle = abs(self.theta) / THETA_THRESHOLD
        speed = min(abs(self.theta_dot) / THETA_DOT_SCALE, 1.0)
        reward = 1.0 - 0.7 * angle - 0.3 * speed

        # Scale down sharply when close to falling
        if angle > 0.75:
            reward *= 0.2
        elif angle > 0.5:
            reward *= 0.5

        reward -= 0.1 * abs(self.theta_dot)
        return min(max(reward, REWARD_MIN), REWARD_MAX)
