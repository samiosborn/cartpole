"""The single mapping from simulator state to network input.

Training, evaluation and diagnostics all go through `observe`, so they cannot disagree
about which state variables are used or how they are scaled.
"""

import numpy as np

from environment import THETA_DOT_SCALE, THETA_THRESHOLD, X_DOT_SCALE, X_THRESHOLD

STATE_NAMES = ("x", "x_dot", "theta", "theta_dot")
STATE_SCALES = np.array([X_THRESHOLD, X_DOT_SCALE, THETA_THRESHOLD, THETA_DOT_SCALE])


def observe(state, names):
    """Select the named variables from state(s) of shape (..., 4) and scale each linearly."""
    index = [STATE_NAMES.index(name) for name in names]
    return (np.asarray(state)[..., index] / STATE_SCALES[index]).astype(np.float32)
