"""Shock entering from the right boundary.

Interval [0, 2]. State 0 inside, value -1 prescribed at the right end. A
shock from 0 to -1 enters and moves left with speed -1/2.
"""


def initial_condition(x):
    """Initial value at position x."""
    return 0.0


left_boundary = None  # outflow only


def right_boundary(t):
    """Value at the right end at time t."""
    return -1.0


def exact_solution(x, t):
    """Entropy solution at position x and time t."""
    return 0.0 if x < 2 - t / 2 else -1.0
