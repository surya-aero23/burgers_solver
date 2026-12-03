"""Shock formation from a compression ramp.

Interval [0, 3]. Initial value 1 left of 0.5, falling linearly to 0 at 1.5,
and 0 after. Value 1 prescribed at the left end, outflow at the right end.
The ramp steepens and a shock forms at t = 1, x = 1.5, then moves with
speed 1/2.
"""


def initial_condition(x):
    """Initial value at position x."""
    if x < 0.5:
        return 1.0
    if x < 1.5:
        return 1.0 - (x - 0.5)
    return 0.0


def left_boundary(t):
    """Value at the left end at time t."""
    return 1.0


right_boundary = None  # outflow only


def exact_solution(x, t):
    """Entropy solution at position x and time t."""
    if t < 1:
        if x < 0.5 + t:
            return 1.0
        if x < 1.5:
            return (1.5 - x) / (1 - t)
        return 0.0
    shock_position = 1.5 + (t - 1) / 2
    return 1.0 if x < shock_position else 0.0
