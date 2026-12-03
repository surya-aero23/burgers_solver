"""Example problem: a sine wave with inflow at the left end.

Interval [0, 2]. Initial value 1/2 + sin(pi x) / 2, value 1/2 prescribed at
the left end, outflow at the right end. The wave steepens into a shock.
No exact solution is given, so none is written.
"""

import math


def initial_condition(x):
    """Initial value at position x."""
    return 0.5 + 0.5 * math.sin(math.pi * x)


def left_boundary(t):
    """Value at the left end at time t."""
    return 0.5


right_boundary = None  # outflow only
