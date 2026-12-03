"""Transonic rarefaction: a fan through the sonic state u = 0.

Interval [0, 2]. Value -1 left of x = 1, value 1 right of it, outflow at
both ends. The entropy solution is a fan centred at x = 1. The jump sits on
a cell edge for every even number of cells, so schemes that accept a
stationary expansion shock keep it there.
"""

left_boundary = None  # outflow only
right_boundary = None  # outflow only


def initial_condition(x):
    """Initial value at position x."""
    return -1.0 if x < 1 else 1.0


def exact_solution(x, t):
    """Entropy solution at position x and time t, valid until t = 1."""
    if x <= 1 - t:
        return -1.0
    if x >= 1 + t:
        return 1.0
    return (x - 1) / t
