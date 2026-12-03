"""Solver for scalar conservation laws in one space dimension.

Part 1: the initial value problem with piecewise constant initial data, solved
by front tracking. Part 2, the initial boundary value problem, is in
ibvp_burgers.py.

Usage
-----
    python solvers/ivp_burgers.py ivp_inputs/ivp_input.txt

All choices (problem, flux grid spacings, precision, output, test flag) are
read from the input file. Without an argument, ivp_inputs/ivp_input.txt is used.
"""

import math
import os
import shutil
import sys
from typing import Callable

import matplotlib

matplotlib.use("Agg")  # write figures to files only; never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

# Every number inside the solver is a NumPy scalar of the precision chosen in the
# input file (float32 or float64). Real is the type hint for such a number.
Real = np.floating

# ---------------------------------------------------------------------------
# Flux on a grid of states
# ---------------------------------------------------------------------------


class PiecewiseLinearFlux:
    """Piecewise linear interpolant of a flux function on a uniform grid of states.

    Parameters
    ----------
    flux_function : callable
        Exact flux, evaluated only at the breakpoints.
    spacing : Real
        Distance between neighbouring breakpoints.
    lowest_state, highest_state : Real
        Range of states the grid must cover. Both must be multiples of spacing.
    dtype : numpy dtype
        Floating point type (np.float32 or np.float64) of every number.
    """

    def __init__(
        self,
        flux_function: Callable[[Real], Real],
        spacing: Real,
        lowest_state: Real,
        highest_state: Real,
        dtype: type,
    ) -> None:
        self.dtype = dtype
        self.spacing = dtype(spacing)
        self.tolerance = 100 * np.finfo(dtype).eps

        first_index = self.grid_index(lowest_state)
        last_index = self.grid_index(highest_state)
        number_of_breakpoints = last_index - first_index + 1

        self.breakpoints = np.zeros(number_of_breakpoints, dtype=dtype)
        self.flux_values = np.zeros(number_of_breakpoints, dtype=dtype)
        for k in range(number_of_breakpoints):
            state = (first_index + k) * spacing
            self.breakpoints[k] = state
            self.flux_values[k] = flux_function(state)

        self.first_index = first_index

    def grid_index(self, state: Real) -> int:
        """Return i with state == i * spacing; raise if state is off the grid."""
        state = self.dtype(state)
        index = round(state / self.spacing)
        if not math.isclose(
            index * self.spacing, state, rel_tol=self.tolerance, abs_tol=self.tolerance
        ):
            raise ValueError(
                f"state {state} is not a multiple of spacing {self.spacing}"
            )
        return index

    def position_in_arrays(self, state: Real) -> int:
        """Return k such that self.breakpoints[k] equals state."""
        k = self.grid_index(state) - self.first_index
        if k < 0 or k >= len(self.breakpoints):
            raise ValueError(f"state {state} lies outside the flux grid")
        return k

    def evaluate(self, state: Real) -> Real:
        """Evaluate the interpolated flux at any state inside the grid."""
        state = self.dtype(state)
        lowest = self.breakpoints[0]
        highest = self.breakpoints[-1]
        if state < lowest or state > highest:
            raise ValueError(f"state {state} lies outside [{lowest}, {highest}]")

        k = min(int((state - lowest) // self.spacing), len(self.breakpoints) - 2)
        left_state = self.breakpoints[k]
        left_flux = self.flux_values[k]
        slope = (self.flux_values[k + 1] - left_flux) / self.spacing
        return left_flux + slope * (state - left_state)

    def turn_direction(self, a: int, b: int, c: int) -> Real:
        """Sign of the turn made by the graph points a -> b -> c.

        Positive for a left turn (graph bends upward), negative for a right
        turn, zero when the three points lie on one line.
        """
        u = self.breakpoints
        f = self.flux_values
        return (u[b] - u[a]) * (f[c] - f[a]) - (f[b] - f[a]) * (u[c] - u[a])

    def lower_convex_envelope(self, first: int, last: int) -> list[int]:
        """Corners of the lower convex envelope on [first, last], as positions.

        Collinear breakpoints are dropped, so every returned segment has its
        own slope.
        """
        corners: list[int] = []
        for k in range(first, last + 1):
            while (
                len(corners) >= 2
                and self.turn_direction(corners[-2], corners[-1], k) <= 0
            ):
                corners.pop()
            corners.append(k)
        return corners

    def upper_concave_envelope(self, first: int, last: int) -> list[int]:
        """Corners of the upper concave envelope on [first, last], as positions."""
        corners: list[int] = []
        for k in range(first, last + 1):
            while (
                len(corners) >= 2
                and self.turn_direction(corners[-2], corners[-1], k) >= 0
            ):
                corners.pop()
            corners.append(k)
        return corners

    def solve_riemann_problem(
        self, left_state: Real, right_state: Real
    ) -> list[tuple[Real, Real, Real]]:
        """Entropy solution of the Riemann problem for the interpolated flux.

        Returns
        -------
        list of (left_state, right_state, speed)
            One entry per front, ordered from left to right. Speeds increase
            strictly from left to right. Empty when the two states are equal.
        """
        left_state = self.dtype(left_state)
        right_state = self.dtype(right_state)
        if left_state == right_state:
            return []

        k_left = self.position_in_arrays(left_state)
        k_right = self.position_in_arrays(right_state)

        if left_state < right_state:
            corners = self.lower_convex_envelope(k_left, k_right)
        else:
            corners = self.upper_concave_envelope(k_right, k_left)
            corners.reverse()

        fronts = []
        for a, b in zip(corners[:-1], corners[1:]):
            u_a = self.breakpoints[a]
            u_b = self.breakpoints[b]
            speed = (self.flux_values[b] - self.flux_values[a]) / (u_b - u_a)
            fronts.append((u_a, u_b, speed))
        return fronts


# ---------------------------------------------------------------------------
# Front tracking
# ---------------------------------------------------------------------------


class Front:
    """A discontinuity moving with constant speed between two constant states.

    Parameters
    ----------
    left_state, right_state : Real
        Values of the solution just left and just right of the front.
    speed : Real
        Constant speed of the front.
    birth_time, birth_position : Real
        Point in the (x, t) plane where the front starts.
    """

    def __init__(
        self,
        left_state: Real,
        right_state: Real,
        speed: Real,
        birth_time: Real,
        birth_position: Real,
    ) -> None:
        self.left_state = left_state
        self.right_state = right_state
        self.speed = speed
        self.birth_time = birth_time
        self.birth_position = birth_position

    def position(self, time: Real) -> Real:
        """Position of the front at the given time."""
        return self.birth_position + self.speed * (time - self.birth_time)


class FrontTracker:
    """Front tracking solver for the initial value problem with step data.

    Parameters
    ----------
    flux_function : callable
        Exact flux. It is replaced by its piecewise linear interpolant.
    spacing : Real
        Distance between breakpoints of the interpolated flux.
    jump_positions : list of Real
        Positions of the jumps in the initial data, in increasing order.
    states : list of Real
        Constant values of the initial data, one more than jump_positions.
        Every value must be a multiple of spacing.
    dtype : numpy dtype
        Floating point type (np.float32 or np.float64) of every number.
    """

    def __init__(
        self,
        flux_function: Callable[[Real], Real],
        spacing: Real,
        jump_positions: list[Real],
        states: list[Real],
        dtype: type,
    ) -> None:
        if len(states) != len(jump_positions) + 1:
            raise ValueError("need exactly one more state than jump positions")
        for left, right in zip(jump_positions[:-1], jump_positions[1:]):
            if left >= right:
                raise ValueError("jump positions must be strictly increasing")

        self.flux = PiecewiseLinearFlux(
            flux_function, spacing, min(states), max(states), dtype
        )
        self.dtype = dtype
        self.jump_positions = [dtype(x) for x in jump_positions]
        self.states = [dtype(u) for u in states]
        self.far_left_state = self.states[0]
        self.position_tolerance = 100 * np.finfo(dtype).eps

        self.time = dtype(0)
        self.fronts: list[Front] = []
        self.finished_paths: list[tuple[Real, Real, Real, Real]] = []
        self.interactions: list[tuple[Real, Real, Real, Real]] = []

        for k, x in enumerate(self.jump_positions):
            self.fronts.extend(
                self.new_fronts(self.states[k], self.states[k + 1], self.time, x)
            )

    def new_fronts(
        self, left_state: Real, right_state: Real, time: Real, position: Real
    ) -> list[Front]:
        """Fronts that solve the Riemann problem centred at (position, time)."""
        fronts = []
        for left, right, speed in self.flux.solve_riemann_problem(
            left_state, right_state
        ):
            fronts.append(Front(left, right, speed, time, position))
        return fronts

    def next_collision_time(self) -> Real | None:
        """Earliest future time at which two neighbouring fronts meet."""
        earliest = None
        for front, neighbour in zip(self.fronts[:-1], self.fronts[1:]):
            if front.speed <= neighbour.speed:
                continue
            gap = neighbour.position(self.time) - front.position(self.time)
            collision_time = self.time + gap / (front.speed - neighbour.speed)
            if earliest is None or collision_time < earliest:
                earliest = collision_time
        return earliest

    def retire(self, front: Front, time: Real) -> None:
        """Store the path of a front that stops existing at the given time."""
        self.finished_paths.append(
            (front.birth_time, front.birth_position, time, front.position(time))
        )

    def resolve_collisions(self) -> None:
        """Replace every group of fronts meeting at one point by a new Riemann fan."""
        updated_fronts = []
        i = 0
        while i < len(self.fronts):
            meeting_point = self.fronts[i].position(self.time)
            j = i
            while j + 1 < len(self.fronts) and math.isclose(
                self.fronts[j + 1].position(self.time),
                meeting_point,
                rel_tol=self.position_tolerance,
                abs_tol=self.position_tolerance,
            ):
                j += 1

            if j == i:
                updated_fronts.append(self.fronts[i])
            else:
                left_state = self.fronts[i].left_state
                right_state = self.fronts[j].right_state
                for k in range(i, j + 1):
                    self.retire(self.fronts[k], self.time)
                self.interactions.append(
                    (self.time, meeting_point, left_state, right_state)
                )
                updated_fronts.extend(
                    self.new_fronts(left_state, right_state, self.time, meeting_point)
                )
            i = j + 1
        self.fronts = updated_fronts

    def solve(self, final_time: Real, max_interactions: int = 100000) -> None:
        """Advance the solution from the current time to final_time."""
        final_time = self.dtype(final_time)
        while len(self.interactions) < max_interactions:
            collision_time = self.next_collision_time()
            if collision_time is None or collision_time > final_time:
                break
            self.time = collision_time
            self.resolve_collisions()
        else:
            raise RuntimeError("max_interactions reached before final_time")
        self.time = final_time

    def solution_at(self, x_values: np.ndarray) -> np.ndarray:
        """Values of the solution at the current time, at the given positions."""
        values = np.zeros(len(x_values), dtype=self.dtype)
        for n, x in enumerate(x_values):
            state = self.far_left_state
            for front in self.fronts:
                if x > front.position(self.time):
                    state = front.right_state
                else:
                    break
            values[n] = state
        return values

    def integral(self, left_end: Real, right_end: Real) -> Real:
        """Exact integral of the current solution over [left_end, right_end]."""
        left_end = self.dtype(left_end)
        right_end = self.dtype(right_end)
        total = self.dtype(0)
        segment_start = left_end
        state = self.far_left_state
        for front in self.fronts:
            x = min(max(front.position(self.time), left_end), right_end)
            total += state * (x - segment_start)
            segment_start = x
            state = front.right_state
        total += state * (right_end - segment_start)
        return total

    def initial_integral(self, left_end: Real, right_end: Real) -> Real:
        """Exact integral of the initial data over [left_end, right_end]."""
        left_end = self.dtype(left_end)
        right_end = self.dtype(right_end)
        total = self.dtype(0)
        segment_start = left_end
        for k, jump in enumerate(self.jump_positions):
            x = min(max(jump, left_end), right_end)
            total += self.states[k] * (x - segment_start)
            segment_start = x
        total += self.states[-1] * (right_end - segment_start)
        return total

    def total_variation(self) -> Real:
        """Sum of the jump sizes over all current fronts."""
        return sum(
            (abs(f.right_state - f.left_state) for f in self.fronts), self.dtype(0)
        )

    def state_range(self) -> tuple[Real, Real]:
        """Smallest and largest value of the current solution."""
        current_states = [self.far_left_state] + [f.right_state for f in self.fronts]
        return min(current_states), max(current_states)

    def all_paths(self) -> list[tuple[Real, Real, Real, Real]]:
        """Paths (t_start, x_start, t_end, x_end) of all fronts up to now."""
        paths = list(self.finished_paths)
        for front in self.fronts:
            paths.append(
                (
                    front.birth_time,
                    front.birth_position,
                    self.time,
                    front.position(self.time),
                )
            )
        return paths

    def first_exit_time(self, left_end: Real, right_end: Real) -> Real | None:
        """Earliest time at which any front is outside [left_end, right_end].

        Every front path is a straight segment, so it leaves the window if and
        only if one of its two end points lies outside. Returns None if no
        front has left the window up to the current time.
        """
        left_end = self.dtype(left_end)
        right_end = self.dtype(right_end)
        earliest = None
        for t_start, x_start, t_end, x_end in self.all_paths():
            if left_end <= x_start <= right_end and left_end <= x_end <= right_end:
                continue
            if x_start < left_end or x_start > right_end:
                exit_time = t_start
            else:
                boundary = left_end if x_end < left_end else right_end
                fraction = (boundary - x_start) / (x_end - x_start)
                exit_time = t_start + fraction * (t_end - t_start)
            if earliest is None or exit_time < earliest:
                earliest = exit_time
        return earliest

    def print_diagnostics(self, left_end: Real, right_end: Real) -> None:
        """Print conservation error, total variation, range and interaction count.

        The window [left_end, right_end] must contain every front at all times,
        so the solution at both ends keeps its initial value.
        """
        left_value = self.states[0]
        right_value = self.states[-1]
        inflow = self.flux.evaluate(left_value) - self.flux.evaluate(right_value)
        expected_change = self.time * inflow
        actual_change = self.integral(left_end, right_end) - self.initial_integral(
            left_end, right_end
        )

        initial_variation = sum(
            (abs(b - a) for a, b in zip(self.states[:-1], self.states[1:])),
            self.dtype(0),
        )
        n_fronts = len(self.fronts)
        n_interactions = len(self.interactions)
        conservation_error = actual_change - expected_change
        current_variation = self.total_variation()
        lowest_now, highest_now = self.state_range()

        print(f"    time                    : {self.time}")
        print(f"    fronts / interactions   : {n_fronts} / {n_interactions}")
        print(f"    conservation error      : {conservation_error:.3e}")
        print(f"    total variation (t=0, t): {initial_variation}, {current_variation}")
        print(f"    min / max (t=0)         : {min(self.states)}, {max(self.states)}")
        print(f"    min / max (t)           : {lowest_now}, {highest_now}")

        exit_time = self.first_exit_time(left_end, right_end)
        if exit_time is not None:
            print(
                f"    WARNING: a front left [x_min, x_max] = [{left_end}, {right_end}]"
                f" at t = {exit_time:.6g}."
            )
            print(
                "             After that the solution at the window ends is no longer"
                " the initial state,"
            )
            print(
                "             so the conservation error above measures flux through"
                " the window ends,"
            )
            print(
                "             not a solver error. Widen x_min / x_max to make the"
                " check valid."
            )


# ---------------------------------------------------------------------------
# Flux functions available from the input file
# ---------------------------------------------------------------------------


def burgers_flux(u: float) -> float:
    """Flux of Burgers' equation."""
    return 0.5 * u * u


FLUX_FUNCTIONS = {"burgers": burgers_flux}
PRECISIONS = {"float32": np.float32, "float64": np.float64}


# ---------------------------------------------------------------------------
# Exact entropy solutions of Burgers' equation for the test problems
# ---------------------------------------------------------------------------


def exact_shock_value(x: Real, t: Real) -> Real:
    """Left state 1, right state 0, jump at 0: one shock with speed 1/2."""
    return 1 if x < t / 2 else 0


def exact_rarefaction_value(x: Real, t: Real) -> Real:
    """Left state 0, right state 1, jump at 0: a fan u = x / t for 0 <= x <= t."""
    if x < 0:
        return 0
    if x > t:
        return 1
    return x / t


def exact_interaction_value(x: Real, t: Real) -> Real:
    """States 2, -1, 1 with jumps at 0 and 1.

    A shock (2 | -1) moves right with speed 1/2. A fan from -1 to 1 opens at
    x = 1. The shock reaches the fan at t = 2/3, x = 1/3, and then moves
    through it along x = 1 + 2t - sqrt(6t). It leaves the fan at t = 6,
    x = 7, and continues as a shock (2 | 1) with speed 3/2.
    """
    if t == 0:
        if x <= 0:
            return 2
        return -1 if x <= 1 else 1

    if t <= 2 / 3:
        if x < t / 2:
            return 2
        if x < 1 - t:
            return -1
    elif t <= 6:
        if x < 1 + 2 * t - np.sqrt(6 * t):
            return 2
    else:
        return 2 if x < 7 + 1.5 * (t - 6) else 1

    if x > 1 + t:
        return 1
    return (x - 1) / t


EXACT_SOLUTIONS = {
    "shock": exact_shock_value,
    "rarefaction": exact_rarefaction_value,
    "interaction": exact_interaction_value,
}


def exact_solution(name: str, x_values: np.ndarray, t: Real) -> np.ndarray:
    """Exact solution called name, at time t, at every position in x_values.

    The result has the floating point type of x_values.
    """
    value_at = EXACT_SOLUTIONS[name]
    dtype = x_values.dtype.type
    t = dtype(t)
    values = np.zeros(len(x_values), dtype=dtype)
    for n, x in enumerate(x_values):
        values[n] = value_at(x, t)
    return values


# ---------------------------------------------------------------------------
# Input file
# ---------------------------------------------------------------------------


REQUIRED_KEYS = [
    "run_tests",
    "run_problem",
    "problem_name",
    "flux",
    "jump_positions",
    "states",
    "spacings",
    "precision",
    "final_time",
    "number_of_snapshots",
    "x_min",
    "x_max",
    "number_of_points",
    "output_directory",
    "plot",
]

# Written only into the input files that run_tests generates. It names the
# exact solution in EXACT_SOLUTIONS, which scripts/ivp_convergence.py needs.
OPTIONAL_KEYS = ["exact_solution"]


def parse_value(text: str):
    """Convert one value from the input file to bool, int, float, list or str."""
    if text.startswith("[") and text.endswith("]"):
        inside = text[1:-1].strip()
        if inside == "":
            return []
        return [float(item) for item in inside.split(",")]
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def read_input_file(filename: str) -> dict:
    """Read lines of the form 'key = value'; text after '#' is a comment.

    Lists are written in brackets, for example [0.5, 0.25]. A single number
    is accepted wherever a list is expected.
    """
    settings = {}
    with open(filename) as file:
        for line_number, line in enumerate(file, start=1):
            line = line.split("#")[0].strip()
            if line == "":
                continue
            if "=" not in line:
                raise ValueError(f"{filename}, line {line_number}: missing '='")
            key, value = line.split("=", 1)
            settings[key.strip()] = parse_value(value.strip())

    for key in REQUIRED_KEYS:
        if key not in settings:
            raise ValueError(f"{filename}: missing key '{key}'")
    for key in settings:
        if key not in REQUIRED_KEYS and key not in OPTIONAL_KEYS:
            raise ValueError(f"{filename}: unknown key '{key}'")

    for key in ("jump_positions", "states", "spacings"):
        if not isinstance(settings[key], list):
            settings[key] = [float(settings[key])]
    if settings["flux"] not in FLUX_FUNCTIONS:
        raise ValueError(f"flux must be one of {list(FLUX_FUNCTIONS)}")
    if settings["precision"] not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}")
    if "exact_solution" in settings:
        if settings["exact_solution"] not in EXACT_SOLUTIONS:
            raise ValueError(f"exact_solution must be one of {list(EXACT_SOLUTIONS)}")
    return settings


def format_value(value) -> str:
    """Write a setting back in the syntax that read_input_file accepts."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(repr(float(item)) for item in value) + "]"
    return str(value)


def write_input_file(filename: str, settings: dict, comment: str) -> None:
    """Write settings as an input file that reproduces the run."""
    with open(filename, "w") as file:
        file.write(f"# {comment}\n")
        for key in REQUIRED_KEYS + OPTIONAL_KEYS:
            if key in settings:
                file.write(f"{key:<20s}= {format_value(settings[key])}\n")


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------


def confirm_overwrite(folder: str) -> bool:
    """Ask whether an existing output folder may be deleted; delete it if yes."""
    print(f"WARNING: output folder '{folder}' already exists.")
    try:
        answer = input("Delete it and run again? [yes/no]: ")
    except EOFError:
        answer = ""
    if answer.strip().lower() in ("y", "yes"):
        shutil.rmtree(folder)
        return True
    return False


def create_output_folder(settings: dict) -> str:
    """Create output_directory/problem_name_fpXX; stop the program if refused.

    The suffix is fp32 or fp64, from the precision in the settings.
    """
    suffix = settings["precision"].replace("float", "fp")
    folder_name = f"{settings['problem_name']}_{suffix}"
    folder = os.path.join(settings["output_directory"], folder_name)
    if os.path.exists(folder) and not confirm_overwrite(folder):
        print("Stopped. Nothing was changed.")
        sys.exit(1)
    os.makedirs(folder)
    return folder


def snapshot_times(settings: dict) -> list[Real]:
    """Equally spaced output times from 0 to final_time."""
    dtype = PRECISIONS[settings["precision"]]
    final_time = dtype(settings["final_time"])
    number_of_snapshots = settings["number_of_snapshots"]
    times = []
    for k in range(number_of_snapshots):
        times.append(final_time * k / max(number_of_snapshots - 1, 1))
    return times


def sampling_grid(settings: dict) -> np.ndarray:
    """Equally spaced sampling positions from x_min to x_max."""
    dtype = PRECISIONS[settings["precision"]]
    return np.linspace(
        settings["x_min"], settings["x_max"], settings["number_of_points"], dtype=dtype
    )


def csv_number(value) -> str:
    """Write a number at float64 precision in scientific notation.

    Seventeen significant digits are enough to recover the float64 value
    exactly when the file is read back.
    """
    return f"{np.float64(value):.16e}"


def write_header(file, settings: dict, spacing: float | None) -> None:
    """Write the '#' lines that record the problem settings."""
    file.write(f"# problem_name = {settings['problem_name']}\n")
    file.write(f"# flux = {settings['flux']}\n")
    if spacing is not None:
        file.write(f"# delta = {spacing!r}\n")
    file.write(f"# precision = {settings['precision']}\n")
    file.write(f"# jump_positions = {settings['jump_positions']}\n")
    file.write(f"# states = {settings['states']}\n")
    file.write("# all numbers written at float64 precision\n")


def write_x_grid_csv(filename: str, x_values: np.ndarray) -> None:
    """Write the sampling positions, one per line."""
    with open(filename, "w") as file:
        file.write("# sampling positions x, one per line, at float64 precision\n")
        for x in x_values:
            file.write(csv_number(x) + "\n")


def write_solution_csv(
    filename: str,
    settings: dict,
    spacing: float | None,
    times: list[Real],
    snapshots: list[np.ndarray],
) -> None:
    """Write one row per time: the time, then u at every sampling position.

    The sampling positions are stored separately in x_grid.csv. Use
    spacing = None for the exact solution, which has no flux grid.
    """
    with open(filename, "w") as file:
        write_header(file, settings, spacing)
        file.write("# each row: time, u(x_1), u(x_2), ..., with x from x_grid.csv\n")
        for time, values in zip(times, snapshots):
            row = [csv_number(time)]
            for u in values:
                row.append(csv_number(u))
            file.write(",".join(row) + "\n")


def write_fronts_csv(
    filename: str,
    settings: dict,
    spacing: float,
    front_rows: list[tuple[Real, Real, Real, Real]],
) -> None:
    """Write every front at every output time, one front per row.

    Together with the leftmost initial state, these rows define the solution
    exactly: u = u_left + sum over fronts of (jump) * H(x - position).
    """
    with open(filename, "w") as file:
        write_header(file, settings, spacing)
        file.write("# each row: time, position, left_state, right_state\n")
        for row in front_rows:
            file.write(",".join(csv_number(value) for value in row) + "\n")


def write_paths_csv(
    filename: str,
    settings: dict,
    spacing: float,
    paths: list[tuple[Real, Real, Real, Real]],
) -> None:
    """Write every straight front path in the (x, t) plane, one per row."""
    with open(filename, "w") as file:
        write_header(file, settings, spacing)
        file.write("# each row: t_start, x_start, t_end, x_end\n")
        for path in paths:
            file.write(",".join(csv_number(value) for value in path) + "\n")


def write_diagnostics_csv(
    filename: str,
    settings: dict,
    spacing: float,
    diagnostic_rows: list[tuple],
) -> None:
    """Write one row of diagnostics per output time."""
    with open(filename, "w") as file:
        write_header(file, settings, spacing)
        file.write("# mass is the integral of u over [x_min, x_max]\n")
        file.write(
            "# each row: time, mass, total_variation, min_u, max_u,"
            " number_of_fronts, number_of_interactions\n"
        )
        for row in diagnostic_rows:
            numbers = [csv_number(value) for value in row[:5]]
            counts = [str(value) for value in row[5:]]
            file.write(",".join(numbers + counts) + "\n")


def find_input_file(folder: str) -> str:
    """Return the single input file (*.txt) stored in a results folder."""
    candidates = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".txt"):
            candidates.append(os.path.join(folder, name))
    if len(candidates) != 1:
        raise ValueError(f"expected exactly one .txt input file in {folder}")
    return candidates[0]


# ---------------------------------------------------------------------------
# Running a problem
# ---------------------------------------------------------------------------


def solve_and_write(settings: dict, folder: str) -> dict[float, FrontTracker]:
    """Solve the problem once per flux grid spacing and write all output files.

    Returns
    -------
    dict
        The finished FrontTracker for every spacing, keyed by spacing.
    """
    name = settings["problem_name"]
    flux_function = FLUX_FUNCTIONS[settings["flux"]]
    dtype = PRECISIONS[settings["precision"]]
    times = snapshot_times(settings)
    x_values = sampling_grid(settings)
    write_x_grid_csv(os.path.join(folder, "x_grid.csv"), x_values)

    if settings["plot"]:
        figure, axis = plt.subplots(figsize=(7, 4))

    trackers = {}
    for spacing in settings["spacings"]:
        print(f"Problem {name}, delta = {spacing:g}")
        tracker = FrontTracker(
            flux_function,
            spacing,
            settings["jump_positions"],
            settings["states"],
            dtype,
        )
        snapshots = []
        front_rows = []
        diagnostic_rows = []
        for time in times:
            tracker.solve(time)
            snapshots.append(tracker.solution_at(x_values))
            for front in tracker.fronts:
                front_rows.append(
                    (time, front.position(time), front.left_state, front.right_state)
                )
            lowest, highest = tracker.state_range()
            diagnostic_rows.append(
                (
                    time,
                    tracker.integral(settings["x_min"], settings["x_max"]),
                    tracker.total_variation(),
                    lowest,
                    highest,
                    len(tracker.fronts),
                    len(tracker.interactions),
                )
            )
        trackers[spacing] = tracker

        tracker.print_diagnostics(settings["x_min"], settings["x_max"])
        filename = os.path.join(folder, f"{name}_delta_{spacing:g}.csv")
        write_solution_csv(filename, settings, spacing, times, snapshots)
        fronts_filename = os.path.join(folder, f"{name}_fronts_delta_{spacing:g}.csv")
        write_fronts_csv(fronts_filename, settings, spacing, front_rows)
        paths_filename = os.path.join(folder, f"{name}_paths_delta_{spacing:g}.csv")
        write_paths_csv(paths_filename, settings, spacing, tracker.all_paths())
        diagnostics_filename = os.path.join(
            folder, f"{name}_diagnostics_delta_{spacing:g}.csv"
        )
        write_diagnostics_csv(diagnostics_filename, settings, spacing, diagnostic_rows)
        print(f"    written to              : {filename}")
        print(f"                              {fronts_filename}")
        print(f"                              {paths_filename}")
        print(f"                              {diagnostics_filename}")

        if settings["plot"]:
            axis.plot(x_values, snapshots[-1], label=f"delta = {spacing:g}")

    if settings["plot"]:
        axis.set_xlabel("x")
        axis.set_ylabel("u")
        axis.set_title(f"{name}, t = {settings['final_time']}")
        axis.legend()
        figure.tight_layout()
        figure.savefig(os.path.join(folder, f"{name}.png"), dpi=120)
        plt.close(figure)
    return trackers


def run_problem(settings: dict, input_filename: str) -> None:
    """Solve the problem defined in the input file.

    Output goes to output_directory/problem_name_fpXX: a copy of the input file,
    x_grid.csv, and per spacing a solution, a fronts, a paths and a
    diagnostics file and, if requested, a plot.
    """
    folder = create_output_folder(settings)
    shutil.copy(input_filename, folder)
    solve_and_write(settings, folder)


# ---------------------------------------------------------------------------
# Test problems for Burgers' equation
# ---------------------------------------------------------------------------


def test_settings(
    user_settings: dict,
    name: str,
    jump_positions: list[float],
    states: list[float],
    spacings: list[float],
    final_time: float,
    x_min: float,
    x_max: float,
) -> dict:
    """Settings for one test; precision, output and plot come from the user."""
    return {
        "run_tests": False,
        "run_problem": True,
        "problem_name": f"{name}_test",
        "flux": "burgers",
        "jump_positions": jump_positions,
        "states": states,
        "spacings": spacings,
        "precision": user_settings["precision"],
        "final_time": final_time,
        "number_of_snapshots": user_settings["number_of_snapshots"],
        "x_min": x_min,
        "x_max": x_max,
        "number_of_points": user_settings["number_of_points"],
        "output_directory": user_settings["output_directory"],
        "plot": user_settings["plot"],
        "exact_solution": name,
    }


def prepare_test(settings: dict) -> tuple[str, dict[float, FrontTracker]]:
    """Create the test folder, write its input, run it and write the exact solution."""
    folder = create_output_folder(settings)
    write_input_file(
        os.path.join(folder, f"{settings['problem_name']}_input.txt"),
        settings,
        "Generated by run_tests. Rerunning it repeats the run without the checks.",
    )
    trackers = solve_and_write(settings, folder)

    times = snapshot_times(settings)
    x_values = sampling_grid(settings)
    snapshots = []
    for time in times:
        snapshots.append(exact_solution(settings["exact_solution"], x_values, time))
    filename = os.path.join(folder, "exact_solution.csv")
    write_solution_csv(filename, settings, None, times, snapshots)
    print(f"Exact solution written to     : {filename}")
    return folder, trackers


def plot_paths(axis, tracker: FrontTracker) -> None:
    """Draw every front as a line segment in the (x, t) plane."""
    for t_start, x_start, t_end, x_end in tracker.all_paths():
        axis.plot([x_start, x_end], [t_start, t_end], color="black", linewidth=0.8)
    axis.set_xlabel("x")
    axis.set_ylabel("t")


def save_test_figure(
    folder: str,
    settings: dict,
    plotted: dict[str, FrontTracker],
    path_tracker: FrontTracker,
    x: np.ndarray,
) -> None:
    """Save solutions against the exact solution, next to the front paths.

    plotted maps a legend label to a finished tracker; path_tracker is the
    tracker whose fronts are drawn in the (x, t) plane.
    """
    final_time = settings["final_time"]
    exact = exact_solution(settings["exact_solution"], x, final_time)

    figure, (solution_axis, path_axis) = plt.subplots(1, 2, figsize=(11, 4))
    solution_axis.plot(x, exact, "r--", label="exact (Burgers)")
    for label, tracker in plotted.items():
        solution_axis.plot(x, tracker.solution_at(x), label=label)
    solution_axis.set_xlabel("x")
    solution_axis.set_ylabel("u")
    solution_axis.set_title(f"{settings['problem_name']}, t = {final_time}")
    solution_axis.legend()
    plot_paths(path_axis, path_tracker)
    path_axis.set_title(
        f"fronts in the (x, t) plane, delta = {path_tracker.flux.spacing}"
    )
    figure.tight_layout()
    figure.savefig(
        os.path.join(folder, f"{settings['problem_name']}_check.png"), dpi=120
    )
    plt.close(figure)


def test_shock(user_settings: dict) -> bool:
    """Riemann problem with left state 1 and right state 0."""
    print("Test 1: shock, left state 1, right state 0")
    settings = test_settings(
        user_settings, "shock", [0.0], [1.0, 0.0], [0.25], 1.0, -1.0, 2.0
    )
    folder, trackers = prepare_test(settings)
    tracker = trackers[0.25]
    final_time = settings["final_time"]

    passed = (
        len(tracker.fronts) == 1
        and tracker.fronts[0].speed == 0.5
        and tracker.fronts[0].position(final_time) == 0.5
    )

    dtype = PRECISIONS[settings["precision"]]
    x = np.linspace(settings["x_min"], settings["x_max"], 1201, dtype=dtype)
    save_test_figure(folder, settings, {"delta = 0.25": tracker}, tracker, x)
    return passed


def test_rarefaction(user_settings: dict) -> bool:
    """Riemann problem with left state 0 and right state 1, several flux grids."""
    print("Test 2: rarefaction, left state 0, right state 1")
    spacings = [1 / 2, 1 / 4, 1 / 8, 1 / 16, 1 / 32]
    settings = test_settings(
        user_settings, "rarefaction", [0.0], [0.0, 1.0], spacings, 1.0, -1.0, 2.0
    )
    folder, trackers = prepare_test(settings)
    final_time = settings["final_time"]

    dtype = PRECISIONS[settings["precision"]]
    x = np.linspace(settings["x_min"], settings["x_max"], 300001, dtype=dtype)
    exact = exact_solution("rarefaction", x, final_time)
    cell_width = x[1] - x[0]

    print("  L1 error at final time:")
    print("    spacing     L1 error     observed order")
    errors = []
    for spacing in spacings:
        tracker = trackers[spacing]
        error = np.sum(np.abs(tracker.solution_at(x) - exact)) * cell_width
        if errors:
            order = math.log(errors[-1] / error) / math.log(2)
            print(f"    {spacing:<10.5f}  {error:.4e}   {order:.3f}")
        else:
            print(f"    {spacing:<10.5f}  {error:.4e}")
        errors.append(error)

    observed_order = math.log(errors[-2] / errors[-1]) / math.log(2)
    passed = abs(observed_order - 1.0) < 0.1

    x_plot = np.linspace(settings["x_min"], settings["x_max"], 1201, dtype=dtype)
    save_test_figure(
        folder, settings, {"delta = 1/8": trackers[1 / 8]}, trackers[1 / 8], x_plot
    )
    return passed


def test_interaction(user_settings: dict) -> bool:
    """States 2, -1, 1 with jumps at 0 and 1.

    With spacing 1 this is the worked front tracking example, which has two
    interactions. The finer spacings converge to the exact Burgers solution.
    """
    print("Test 3: interactions, states 2, -1, 1, jumps at 0 and 1")
    spacings = [1.0, 1 / 2, 1 / 4, 1 / 8, 1 / 16, 1 / 32, 1 / 64]
    settings = test_settings(
        user_settings,
        "interaction",
        [0.0, 1.0],
        [2.0, -1.0, 1.0],
        spacings,
        4.0,
        -2.0,
        7.0,
    )
    folder, trackers = prepare_test(settings)
    tracker = trackers[1.0]
    final_time = settings["final_time"]

    print("    interactions for spacing 1 (time, position, left state, right state):")
    for interaction in tracker.interactions:
        print(f"      {interaction}")

    expected_interactions = [(1.0, 0.5, 2.0, 0.0), (3.0, 2.5, 2.0, 1.0)]
    final_front_position = 1.5 * final_time - 2.0
    passed = (
        len(tracker.interactions) == len(expected_interactions)
        and all(
            math.isclose(a, b)
            for found, expected in zip(tracker.interactions, expected_interactions)
            for a, b in zip(found, expected)
        )
        and len(tracker.fronts) == 1
        and math.isclose(tracker.fronts[0].position(final_time), final_front_position)
    )

    dtype = PRECISIONS[settings["precision"]]
    x = np.linspace(-1.0, 6.0, 1401, dtype=dtype)
    plotted = {"delta = 1": trackers[1.0], "delta = 1/64": trackers[1 / 64]}
    save_test_figure(folder, settings, plotted, trackers[1.0], x)
    return passed


def run_tests(user_settings: dict) -> None:
    """Run the three Burgers test problems and print a pass/fail summary.

    Each test writes to output_directory/<name>_test_fpXX, like a normal problem,
    plus the exact solution and a figure comparing with it.
    """
    results = {
        "shock": test_shock(user_settings),
        "rarefaction": test_rarefaction(user_settings),
        "interaction": test_interaction(user_settings),
    }
    print()
    for name, passed in results.items():
        print(f"{name:12s}: {'PASS' if passed else 'FAIL'}")
    print()


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------


def main() -> None:
    input_filename = sys.argv[1] if len(sys.argv) > 1 else "ivp_inputs/ivp_input.txt"
    settings = read_input_file(input_filename)

    if settings["run_tests"]:
        run_tests(settings)
    if settings["run_problem"]:
        run_problem(settings, input_filename)


if __name__ == "__main__":
    main()
