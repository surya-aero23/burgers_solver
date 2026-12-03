"""Rarefaction entering from the left boundary.

Interval [0, 2]. Constant state 1 inside, value 1/2 prescribed at the left
end, outflow at the right end. A rarefaction fan from 1/2 to 1 enters.
"""


def initial_condition(x):
    """Initial value at position x."""
    return 1.0


def left_boundary(t):
    """Value at the left end at time t."""
    return 0.5


right_boundary = None  # outflow only


def exact_solution(x, t):
    """Entropy solution at position x and time t."""
    if x < t / 2:
        return 0.5
    if x < t:
        return x / t
    return 1.0
