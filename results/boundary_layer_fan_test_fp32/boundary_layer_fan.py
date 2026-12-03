"""Boundary value -1 at the left end of a state 1: a fan from 0 enters.

Interval [0, 2]. State 1 inside, value -1 given at the left end, outflow at
the right end. The Riemann problem between -1 and 1 is a fan through the
sonic state 0. Only its right half, from 0 to 1, enters the interval, so the
solution next to the wall is 0, not the given value -1.
"""


def initial_condition(x):
    """Initial value at position x."""
    return 1.0


def left_boundary(t):
    """Value at the left end at time t."""
    return -1.0


right_boundary = None  # outflow only


def exact_solution(x, t):
    """Entropy solution at position x and time t."""
    if x < t:
        return x / t
    return 1.0
