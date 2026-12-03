"""Boundary value that cannot enter: a boundary layer at the left end.

Interval [0, 2]. State -1 inside, value 1/2 given at the left end, value -1
at the right end. The Riemann problem between 1/2 and -1 is a shock with
speed -1/4, so it never enters the interval. The solution stays -1 up to the
wall and differs from the given value 1/2 there.
"""


def initial_condition(x):
    """Initial value at position x."""
    return -1.0


def left_boundary(t):
    """Value at the left end at time t."""
    return 0.5


def right_boundary(t):
    """Value at the right end at time t."""
    return -1.0


def exact_solution(x, t):
    """Entropy solution at position x and time t."""
    return -1.0
