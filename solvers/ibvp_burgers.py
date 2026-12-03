"""Solver for scalar conservation laws on an interval with boundary data.

Part 2: the initial boundary value problem on [x_min, x_max], solved by a
conservative finite volume method with forward Euler time steps.

Usage
-----
    python solvers/ibvp_burgers.py ibvp_inputs/ibvp_input.txt

All numerical choices are read from the input file. The initial and boundary
data come from a problem file: a Python file, named in the input file, that
defines

    initial_condition(x)   value of u at time 0 and position x
    left_boundary(t)       value at x_min at time t (or left_boundary = None)
    right_boundary(t)      value at x_max at time t (or right_boundary = None)
    exact_solution(x, t)   optional; if present, its cell averages are written
                           next to the numerical solution for comparison

None means outflow only at that end. A given boundary value need not be
attained: where waves leave the interval, the solution next to the wall can
differ from it (a boundary layer). The problem file is run as Python code,
so use only problem files you trust. Without an argument,
ibvp_inputs/ibvp_input.txt is used.
"""

import importlib.util
import math
import os
import shutil
import sys
from typing import Callable

import matplotlib

matplotlib.use("Agg")  # write figures to files only; never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ivp_burgers import (  # noqa: E402
    PRECISIONS,
    Real,
    create_output_folder,
    csv_number,
    snapshot_times,
)
from ivp_burgers import parse_value as parse_single_value  # noqa: E402

# ---------------------------------------------------------------------------
# Flux functions
# ---------------------------------------------------------------------------


class ConvexFlux:
    """A convex flux function, its derivative and the state where it is smallest.

    Parameters
    ----------
    name : str
        Name used in the input file.
    value : callable
        Flux as a function of the state.
    derivative : callable
        Characteristic speed as a function of the state.
    minimum_point : float
        State where the flux takes its smallest value.
    """

    def __init__(
        self,
        name: str,
        value: Callable[[Real], Real],
        derivative: Callable[[Real], Real],
        minimum_point: float,
    ) -> None:
        self.name = name
        self.value = value
        self.derivative = derivative
        self.minimum_point = minimum_point


def burgers_value(u: Real) -> Real:
    """Flux of Burgers' equation."""
    return u * u / type(u)(2)


def burgers_derivative(u: Real) -> Real:
    """Characteristic speed of Burgers' equation."""
    return u


FLUXES = {"burgers": ConvexFlux("burgers", burgers_value, burgers_derivative, 0.0)}


# ---------------------------------------------------------------------------
# Numerical fluxes
#
# Each takes the states on both sides of a cell edge, the flux, and the ratio
# dt / dx, and returns the flux across that edge.
# ---------------------------------------------------------------------------


def godunov_flux(
    left_state: Real, right_state: Real, flux: ConvexFlux, ratio: Real
) -> Real:
    """Godunov flux for a convex flux."""
    smallest_point = type(left_state)(flux.minimum_point)
    return max(
        flux.value(max(left_state, smallest_point)),
        flux.value(min(right_state, smallest_point)),
    )


def lax_friedrichs_flux(
    left_state: Real, right_state: Real, flux: ConvexFlux, ratio: Real
) -> Real:
    """Lax-Friedrichs flux."""
    two = type(left_state)(2)
    average = (flux.value(left_state) + flux.value(right_state)) / two
    return average - (right_state - left_state) / (two * ratio)


def lax_wendroff_flux(
    left_state: Real, right_state: Real, flux: ConvexFlux, ratio: Real
) -> Real:
    """Lax-Wendroff flux (second order, not upwind)."""
    two = type(left_state)(2)
    middle_speed = flux.derivative((left_state + right_state) / two)
    flux_jump = flux.value(right_state) - flux.value(left_state)
    flux_sum = flux.value(left_state) + flux.value(right_state)
    return (flux_sum - ratio * middle_speed * flux_jump) / two


NUMERICAL_FLUXES = {
    "godunov": godunov_flux,
    "lax_friedrichs": lax_friedrichs_flux,
    "lax_wendroff": lax_wendroff_flux,
}

# Schemes that keep every value between the smallest and largest data value.
MONOTONE_FLUXES = ["godunov", "lax_friedrichs"]


# ---------------------------------------------------------------------------
# Problem file
# ---------------------------------------------------------------------------


REQUIRED_PROBLEM_NAMES = ["initial_condition", "left_boundary", "right_boundary"]


def load_problem(filename: str):
    """Run a problem file and return it as a module.

    Raises an error naming any required function that is missing.
    """
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"problem file '{filename}' not found")
    specification = importlib.util.spec_from_file_location("problem", filename)
    problem = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(problem)

    for name in REQUIRED_PROBLEM_NAMES:
        if not hasattr(problem, name):
            raise ValueError(f"{filename}: missing '{name}'")
    if not callable(problem.initial_condition):
        raise ValueError(f"{filename}: 'initial_condition' must be a function")
    for name in ("left_boundary", "right_boundary"):
        boundary = getattr(problem, name)
        if boundary is not None and not callable(boundary):
            raise ValueError(f"{filename}: '{name}' must be a function or None")
    return problem


SAMPLES_PER_CELL = 16


def cell_average(
    function: Callable[[Real], float], left_end: Real, right_end: Real
) -> Real:
    """Average of function over [left_end, right_end] by the midpoint rule.

    The interval is split into SAMPLES_PER_CELL equal parts. The result has
    the floating point type of left_end.
    """
    dtype = type(left_end)
    number_of_parts = dtype(SAMPLES_PER_CELL)
    part_width = (right_end - left_end) / number_of_parts
    total = dtype(0)
    for k in range(SAMPLES_PER_CELL):
        x = left_end + (dtype(k) + dtype(0.5)) * part_width
        total += dtype(function(x))
    return total / number_of_parts


# ---------------------------------------------------------------------------
# Finite volume solver
# ---------------------------------------------------------------------------


class FiniteVolumeSolver:
    """Conservative finite volume method on equal cells, forward Euler in time.

    Parameters
    ----------
    flux : ConvexFlux
        Flux of the conservation law.
    numerical_flux : callable
        One of the functions in NUMERICAL_FLUXES.
    problem : module
        Problem file with initial_condition, left_boundary, right_boundary.
    x_min, x_max : float
        Ends of the interval.
    number_of_cells : int
        Number of equal cells.
    cfl : float
        Largest allowed fraction of a cell that a wave may cross in one step.
    dtype : numpy dtype
        Floating point type (np.float32 or np.float64) of every number.
    """

    def __init__(
        self,
        flux: ConvexFlux,
        numerical_flux: Callable[[Real, Real, ConvexFlux, Real], Real],
        problem,
        x_min: float,
        x_max: float,
        number_of_cells: int,
        cfl: float,
        dtype: type,
    ) -> None:
        self.flux = flux
        self.numerical_flux = numerical_flux
        self.problem = problem
        self.dtype = dtype
        self.number_of_cells = number_of_cells
        self.x_min = dtype(x_min)
        self.x_max = dtype(x_max)
        self.cell_width = (self.x_max - self.x_min) / dtype(number_of_cells)
        self.cfl = dtype(cfl)

        self.cell_edges = np.zeros(number_of_cells + 1, dtype=dtype)
        for j in range(number_of_cells):
            self.cell_edges[j] = self.x_min + dtype(j) * self.cell_width
        self.cell_edges[number_of_cells] = self.x_max

        self.cell_centers = np.zeros(number_of_cells, dtype=dtype)
        self.values = np.zeros(number_of_cells, dtype=dtype)
        for j in range(number_of_cells):
            left_edge = self.cell_edges[j]
            right_edge = self.cell_edges[j + 1]
            self.cell_centers[j] = (left_edge + right_edge) / dtype(2)
            self.values[j] = cell_average(
                problem.initial_condition, left_edge, right_edge
            )

        self.time = dtype(0)
        self.number_of_steps = 0
        self.boundary_inflow = dtype(0)
        self.initial_mass = self.mass()
        self.initial_variation = self.total_variation()
        self.initial_lowest, self.initial_highest = self.value_range()
        # Range of all data: initial values and every boundary value used.
        self.data_lowest = self.initial_lowest
        self.data_highest = self.initial_highest
        # Range of the numerical solution over all time steps so far.
        self.lowest_seen = self.initial_lowest
        self.highest_seen = self.initial_highest

    def boundary_value(self, boundary, inside_value: Real) -> Real:
        """Value for the ghost cell outside one end of the interval.

        A given boundary value is always placed in the ghost cell. The
        numerical flux at the boundary edge then decides what enters: with
        an upwind flux, waves that would leave the interval do not bring the
        boundary value in, and the solution can keep a different value next
        to the wall. With no boundary value (None) the nearest cell is
        copied, which lets waves leave freely.
        """
        if boundary is not None:
            value = self.dtype(boundary(self.time))
            self.data_lowest = min(self.data_lowest, value)
            self.data_highest = max(self.data_highest, value)
            return value
        return inside_value

    def allowed_time_step(self, left_ghost: Real, right_ghost: Real) -> Real | None:
        """Largest step allowed by the CFL number; None if every speed is zero."""
        largest_speed = max(
            abs(self.flux.derivative(left_ghost)),
            abs(self.flux.derivative(right_ghost)),
        )
        for u in self.values:
            largest_speed = max(largest_speed, abs(self.flux.derivative(u)))
        if largest_speed == 0:
            return None
        return self.cfl * self.cell_width / largest_speed

    def take_step(self, dt: Real, left_ghost: Real, right_ghost: Real) -> None:
        """Advance the cell values by one forward Euler step of size dt."""
        n = self.number_of_cells
        ratio = dt / self.cell_width

        # interface_fluxes[j] is the flux across the left edge of cell j;
        # interface_fluxes[n] is the flux across x_max.
        interface_fluxes = np.zeros(n + 1, dtype=self.dtype)
        for j in range(n + 1):
            left_state = left_ghost if j == 0 else self.values[j - 1]
            right_state = right_ghost if j == n else self.values[j]
            interface_fluxes[j] = self.numerical_flux(
                left_state, right_state, self.flux, ratio
            )

        new_values = np.zeros(n, dtype=self.dtype)
        for j in range(n):
            new_values[j] = self.values[j] - ratio * (
                interface_fluxes[j + 1] - interface_fluxes[j]
            )
        self.values = new_values

        self.boundary_inflow += dt * (interface_fluxes[0] - interface_fluxes[n])
        self.number_of_steps += 1
        lowest, highest = self.value_range()
        self.lowest_seen = min(self.lowest_seen, lowest)
        self.highest_seen = max(self.highest_seen, highest)

    def advance_to(self, end_time: float) -> None:
        """Take steps until end_time.

        The steps up to end_time are made equal in length, so the last one is
        never much shorter than the others.
        """
        end_time = self.dtype(end_time)
        while self.time < end_time:
            left_ghost = self.boundary_value(self.problem.left_boundary, self.values[0])
            right_ghost = self.boundary_value(
                self.problem.right_boundary, self.values[-1]
            )
            remaining = end_time - self.time
            allowed = self.allowed_time_step(left_ghost, right_ghost)
            if allowed is None:
                steps_left = 1
            else:
                steps_left = max(math.ceil(remaining / allowed), 1)
            dt = remaining / self.dtype(steps_left)

            self.take_step(dt, left_ghost, right_ghost)
            if steps_left == 1:
                self.time = end_time
            else:
                self.time = self.time + dt

    def mass(self) -> Real:
        """Integral of the numerical solution over [x_min, x_max]."""
        total = self.dtype(0)
        for u in self.values:
            total += u
        return total * self.cell_width

    def total_variation(self) -> Real:
        """Sum of the absolute jumps between neighbouring cells."""
        total = self.dtype(0)
        for j in range(self.number_of_cells - 1):
            total += abs(self.values[j + 1] - self.values[j])
        return total

    def value_range(self) -> tuple[Real, Real]:
        """Smallest and largest cell value now."""
        return min(self.values), max(self.values)

    def conservation_error(self) -> Real:
        """Change of mass minus the net flux that entered through both ends."""
        return self.mass() - self.initial_mass - self.boundary_inflow

    def conservation_tolerance(self) -> Real:
        """Largest conservation error that rounding alone can explain."""
        epsilon = np.finfo(self.dtype).eps
        largest = max(abs(self.lowest_seen), abs(self.highest_seen), self.dtype(1))
        length = self.x_max - self.x_min
        operations = self.dtype(self.number_of_steps + self.number_of_cells)
        return self.dtype(10) * epsilon * operations * largest * largest * length

    def stays_within_data(self) -> bool:
        """True if every value so far lies between the extreme data values."""
        epsilon = np.finfo(self.dtype).eps
        margin = self.dtype(10) * epsilon * max(
            abs(self.data_lowest), abs(self.data_highest), self.dtype(1)
        )
        return (
            self.lowest_seen >= self.data_lowest - margin
            and self.highest_seen <= self.data_highest + margin
        )

    def print_diagnostics(self) -> None:
        """Print conservation error, total variation and value range."""
        error = self.conservation_error()
        tolerance = self.conservation_tolerance()
        lowest_now, highest_now = self.value_range()
        print(f"    time / steps            : {self.time} / {self.number_of_steps}")
        print(f"    net boundary inflow     : {self.boundary_inflow:.6e}")
        print(f"    conservation error      : {error:.3e} (rounding: {tolerance:.1e})")
        print(
            f"    total variation (t=0, t): {self.initial_variation:.6g},"
            f" {self.total_variation():.6g}"
        )
        print(
            f"    min / max (data)        : {self.data_lowest:.6g},"
            f" {self.data_highest:.6g}"
        )
        print(
            f"    min / max (all steps)   : {self.lowest_seen:.6g},"
            f" {self.highest_seen:.6g}"
        )
        print(f"    min / max (t)           : {lowest_now:.6g}, {highest_now:.6g}")
        if abs(error) > tolerance:
            print(
                "    WARNING: the conservation error is larger than rounding can"
                " explain."
            )
            print(
                "             The change of mass should equal the net flux through"
                " x_min and x_max."
            )


# ---------------------------------------------------------------------------
# Input file
# ---------------------------------------------------------------------------


REQUIRED_KEYS = [
    "run_tests",
    "run_problem",
    "problem_name",
    "problem_file",
    "flux",
    "numerical_fluxes",
    "cell_counts",
    "cfl",
    "precision",
    "final_time",
    "number_of_snapshots",
    "x_min",
    "x_max",
    "output_directory",
    "plot",
]

LIST_KEYS = ["numerical_fluxes", "cell_counts"]


def parse_value(text: str):
    """Convert one value to bool, int, float, str, or a list of those."""
    if text.startswith("[") and text.endswith("]"):
        inside = text[1:-1].strip()
        if inside == "":
            return []
        return [parse_single_value(item.strip()) for item in inside.split(",")]
    return parse_single_value(text)


def read_input_file(filename: str) -> dict:
    """Read lines of the form 'key = value'; text after '#' is a comment.

    Lists are written in brackets, for example [godunov, lax_friedrichs]. A
    single value is accepted wherever a list is expected.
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
        if key not in REQUIRED_KEYS:
            raise ValueError(f"{filename}: unknown key '{key}'")

    for key in LIST_KEYS:
        if not isinstance(settings[key], list):
            settings[key] = [settings[key]]
    if settings["flux"] not in FLUXES:
        raise ValueError(f"flux must be one of {list(FLUXES)}")
    for name in settings["numerical_fluxes"]:
        if name not in NUMERICAL_FLUXES:
            raise ValueError(f"numerical_fluxes must be from {list(NUMERICAL_FLUXES)}")
    for count in settings["cell_counts"]:
        if not isinstance(count, int) or count < 1:
            raise ValueError("cell_counts must be positive integers")
    if settings["precision"] not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}")
    if not 0 < settings["cfl"] <= 1:
        raise ValueError("cfl must lie in (0, 1]")
    if not settings["x_min"] < settings["x_max"]:
        raise ValueError("x_min must be smaller than x_max")
    if not settings["final_time"] > 0:
        raise ValueError("final_time must be positive")
    if settings["number_of_snapshots"] < 2:
        raise ValueError("number_of_snapshots must be at least 2")
    return settings


def format_value(value) -> str:
    """Write a setting back in the syntax that read_input_file accepts."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(str(item) for item in value) + "]"
    return str(value)


def write_input_file(filename: str, settings: dict, comment: str) -> None:
    """Write settings as an input file that reproduces the run."""
    with open(filename, "w") as file:
        file.write(f"# {comment}\n")
        for key in REQUIRED_KEYS:
            file.write(f"{key:<20s}= {format_value(settings[key])}\n")


def problem_path(input_filename: str, settings: dict) -> str:
    """Path of the problem file; it is relative to the input file's folder."""
    return os.path.join(os.path.dirname(input_filename), settings["problem_file"])


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------


def write_header(
    file, settings: dict, numerical_flux: str | None, number_of_cells: int
) -> None:
    """Write the '#' lines that record the problem settings."""
    file.write(f"# problem_name = {settings['problem_name']}\n")
    file.write(f"# problem_file = {settings['problem_file']}\n")
    file.write(f"# flux = {settings['flux']}\n")
    if numerical_flux is not None:
        file.write(f"# numerical_flux = {numerical_flux}\n")
        file.write(f"# cfl = {settings['cfl']}\n")
    file.write(f"# number_of_cells = {number_of_cells}\n")
    file.write(f"# x_min = {settings['x_min']}, x_max = {settings['x_max']}\n")
    file.write(f"# precision = {settings['precision']}\n")
    file.write("# all numbers written at float64 precision\n")


def write_cell_centers_csv(filename: str, cell_centers: np.ndarray) -> None:
    """Write the cell centres, one per line."""
    with open(filename, "w") as file:
        file.write("# cell centres x, one per line, at float64 precision\n")
        for x in cell_centers:
            file.write(csv_number(x) + "\n")


def write_solution_csv(
    filename: str,
    settings: dict,
    numerical_flux: str | None,
    number_of_cells: int,
    times: list[Real],
    snapshots: list[np.ndarray],
) -> None:
    """Write one row per time: the time, then the value in every cell.

    Use numerical_flux = None for the cell averages of the exact solution.
    """
    with open(filename, "w") as file:
        write_header(file, settings, numerical_flux, number_of_cells)
        file.write(
            "# each row: time, u_1, u_2, ..., cell averages, with centres from"
            f" x_grid_N_{number_of_cells}.csv\n"
        )
        for time, values in zip(times, snapshots):
            row = [csv_number(time)]
            for u in values:
                row.append(csv_number(u))
            file.write(",".join(row) + "\n")


def write_diagnostics_csv(
    filename: str,
    settings: dict,
    numerical_flux: str,
    number_of_cells: int,
    diagnostic_rows: list[tuple],
) -> None:
    """Write one row of diagnostics per output time."""
    with open(filename, "w") as file:
        write_header(file, settings, numerical_flux, number_of_cells)
        file.write("# mass is the integral of u over [x_min, x_max]\n")
        file.write("# boundary_inflow is the net flux in through both ends so far\n")
        file.write(
            "# conservation_error = mass - initial mass - boundary_inflow\n"
            "# each row: time, mass, boundary_inflow, conservation_error,"
            " total_variation, min_u, max_u, number_of_steps\n"
        )
        for row in diagnostic_rows:
            numbers = [csv_number(value) for value in row[:7]]
            file.write(",".join(numbers + [str(row[7])]) + "\n")


def solution_filename(folder: str, name: str, numerical_flux: str, cells: int) -> str:
    """Path of the solution file of one run."""
    return os.path.join(folder, f"{name}_{numerical_flux}_N_{cells}.csv")


def diagnostics_filename(
    folder: str, name: str, numerical_flux: str, cells: int
) -> str:
    """Path of the diagnostics file of one run."""
    return os.path.join(folder, f"{name}_{numerical_flux}_diagnostics_N_{cells}.csv")


# ---------------------------------------------------------------------------
# Running a problem
# ---------------------------------------------------------------------------


def exact_cell_averages(
    exact_solution: Callable[[Real, Real], float],
    cell_edges: np.ndarray,
    time: Real,
) -> np.ndarray:
    """Average of the exact solution over every cell at one time."""
    dtype = cell_edges.dtype.type
    values = np.zeros(len(cell_edges) - 1, dtype=dtype)
    for j in range(len(cell_edges) - 1):
        values[j] = cell_average(
            lambda x: exact_solution(x, time), cell_edges[j], cell_edges[j + 1]
        )
    return values


def solve_and_write(
    settings: dict, folder: str, problem
) -> tuple[dict, dict[int, list[np.ndarray]]]:
    """Solve the problem for every numerical flux and cell count; write all files.

    Returns
    -------
    runs : dict
        For every (numerical flux name, cell count): the finished solver and
        the list of cell values at the output times.
    exact : dict
        For every cell count: cell averages of the exact solution at the
        output times. Empty if the problem file has no exact_solution.
    """
    name = settings["problem_name"]
    flux = FLUXES[settings["flux"]]
    dtype = PRECISIONS[settings["precision"]]
    times = snapshot_times(settings)
    exact_solution = getattr(problem, "exact_solution", None)

    runs = {}
    exact = {}
    for numerical_flux_name in settings["numerical_fluxes"]:
        for cells in settings["cell_counts"]:
            print(f"Problem {name}, {numerical_flux_name}, N = {cells}")
            solver = FiniteVolumeSolver(
                flux,
                NUMERICAL_FLUXES[numerical_flux_name],
                problem,
                settings["x_min"],
                settings["x_max"],
                cells,
                settings["cfl"],
                dtype,
            )
            snapshots = []
            diagnostic_rows = []
            for time in times:
                solver.advance_to(time)
                snapshots.append(solver.values.copy())
                lowest, highest = solver.value_range()
                diagnostic_rows.append(
                    (
                        time,
                        solver.mass(),
                        solver.boundary_inflow,
                        solver.conservation_error(),
                        solver.total_variation(),
                        lowest,
                        highest,
                        solver.number_of_steps,
                    )
                )
            runs[(numerical_flux_name, cells)] = (solver, snapshots)
            solver.print_diagnostics()

            grid_file = os.path.join(folder, f"x_grid_N_{cells}.csv")
            if not os.path.exists(grid_file):
                write_cell_centers_csv(grid_file, solver.cell_centers)
            filename = solution_filename(folder, name, numerical_flux_name, cells)
            write_solution_csv(
                filename, settings, numerical_flux_name, cells, times, snapshots
            )
            diagnostics_file = diagnostics_filename(
                folder, name, numerical_flux_name, cells
            )
            write_diagnostics_csv(
                diagnostics_file, settings, numerical_flux_name, cells, diagnostic_rows
            )
            print(f"    written to              : {filename}")
            print(f"                              {diagnostics_file}")

            if exact_solution is not None and cells not in exact:
                exact[cells] = []
                for time in times:
                    exact[cells].append(
                        exact_cell_averages(exact_solution, solver.cell_edges, time)
                    )
                exact_file = os.path.join(folder, f"exact_solution_N_{cells}.csv")
                write_solution_csv(
                    exact_file, settings, None, cells, times, exact[cells]
                )
                print(f"    exact cell averages     : {exact_file}")

    if settings["plot"]:
        plot_final_solutions(folder, settings, runs, exact)
    return runs, exact


def plot_final_solutions(folder: str, settings: dict, runs: dict, exact: dict) -> None:
    """Plot u at the final time: one figure per numerical flux with every cell
    count, and one figure with every numerical flux on the finest mesh."""
    name = settings["problem_name"]
    final_time = settings["final_time"]
    finest = max(settings["cell_counts"])

    def draw_exact(axis) -> None:
        if finest in exact:
            centers = runs[(settings["numerical_fluxes"][0], finest)][0].cell_centers
            axis.plot(centers, exact[finest][-1], "k--", lw=1, label="exact")

    for numerical_flux_name in settings["numerical_fluxes"]:
        figure, axis = plt.subplots(figsize=(7, 4))
        draw_exact(axis)
        for cells in settings["cell_counts"]:
            solver, snapshots = runs[(numerical_flux_name, cells)]
            axis.plot(solver.cell_centers, snapshots[-1], label=f"N = {cells}")
        axis.set_xlabel("x")
        axis.set_ylabel("u")
        axis.set_title(f"{name}, {numerical_flux_name}, t = {final_time}")
        axis.legend()
        figure.tight_layout()
        filename = os.path.join(folder, f"{name}_{numerical_flux_name}.png")
        figure.savefig(filename, dpi=120)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    draw_exact(axis)
    for numerical_flux_name in settings["numerical_fluxes"]:
        solver, snapshots = runs[(numerical_flux_name, finest)]
        axis.plot(solver.cell_centers, snapshots[-1], label=numerical_flux_name)
    axis.set_xlabel("x")
    axis.set_ylabel("u")
    axis.set_title(f"{name}, N = {finest}, t = {final_time}")
    axis.legend()
    figure.tight_layout()
    figure.savefig(os.path.join(folder, f"{name}.png"), dpi=120)
    plt.close(figure)


def run_problem(settings: dict, input_filename: str) -> None:
    """Solve the problem defined in the input file and its problem file.

    Output goes to output_directory/problem_name_fpXX: copies of the input
    file and the problem file, and per numerical flux and cell count a
    solution and a diagnostics file.
    """
    problem_file = problem_path(input_filename, settings)
    problem = load_problem(problem_file)
    folder = create_output_folder(settings)
    shutil.copy(input_filename, folder)
    shutil.copy(problem_file, folder)
    solve_and_write(settings, folder, problem)


# ---------------------------------------------------------------------------
# Test problems for Burgers' equation
# ---------------------------------------------------------------------------


TEST_PROBLEM_FOLDER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "ibvp_tests"
)
TEST_CELL_COUNTS = [50, 100, 200, 400, 800]
PLOT_CELL_COUNT = 100

# expected_to_fail: numerical fluxes expected not to converge to the exact
# (entropy) solution on that test.
TESTS = [
    {
        "name": "rarefaction_inflow",
        "description": "rarefaction entering from the left boundary",
        "x_min": 0.0,
        "x_max": 2.0,
        "final_time": 1.5,
        "check_times": [1.5],
        "expected_to_fail": [],
    },
    {
        "name": "shock_formation",
        "description": "compression ramp, shock forms at t = 1",
        "x_min": 0.0,
        "x_max": 3.0,
        "final_time": 2.0,
        "check_times": [0.5, 2.0],
        "expected_to_fail": [],
    },
    {
        "name": "shock_entry",
        "description": "shock entering from the right boundary",
        "x_min": 0.0,
        "x_max": 2.0,
        "final_time": 2.0,
        "check_times": [2.0],
        "expected_to_fail": [],
    },
    {
        "name": "transonic_rarefaction",
        "description": "rarefaction fan through u = 0, outflow at both ends",
        "x_min": 0.0,
        "x_max": 2.0,
        "final_time": 0.5,
        "check_times": [0.5],
        "expected_to_fail": ["lax_wendroff"],
    },
    {
        "name": "boundary_layer_jump",
        "description": "left value 1/2 cannot enter, layer from 1/2 to -1",
        "x_min": 0.0,
        "x_max": 2.0,
        "final_time": 1.0,
        "check_times": [1.0],
        "expected_to_fail": [],
    },
    {
        "name": "boundary_layer_fan",
        "description": "left value -1, fan from 0 enters, layer from -1 to 0",
        "x_min": 0.0,
        "x_max": 2.0,
        "final_time": 1.0,
        "check_times": [1.0],
        "expected_to_fail": ["lax_wendroff"],
    },
]


def test_settings(user_settings: dict, test: dict) -> dict:
    """Settings for one test; fluxes, cfl, precision and output from the user."""
    return {
        "run_tests": False,
        "run_problem": True,
        "problem_name": f"{test['name']}_test",
        "problem_file": f"{test['name']}.py",
        "flux": "burgers",
        "numerical_fluxes": user_settings["numerical_fluxes"],
        "cell_counts": TEST_CELL_COUNTS,
        "cfl": user_settings["cfl"],
        "precision": user_settings["precision"],
        "final_time": test["final_time"],
        "number_of_snapshots": user_settings["number_of_snapshots"],
        "x_min": test["x_min"],
        "x_max": test["x_max"],
        "output_directory": user_settings["output_directory"],
        "plot": user_settings["plot"],
    }


def l1_error(values: np.ndarray, exact: np.ndarray, cell_width: Real) -> Real:
    """Discrete L1 norm of the difference of two arrays of cell values."""
    total = cell_width.dtype.type(0)
    for u, v in zip(values, exact):
        total += abs(u - v)
    return total * cell_width


def save_test_figure(
    folder: str, settings: dict, test: dict, problem, runs: dict
) -> None:
    """Numerical solutions on PLOT_CELL_COUNT cells against the exact solution,
    one panel per check time."""
    times = snapshot_times(settings)
    check_times = test["check_times"]
    figure, axes = plt.subplots(
        1, len(check_times), figsize=(4 + 6 * len(check_times), 4.5), squeeze=False
    )
    x_fine = np.linspace(settings["x_min"], settings["x_max"], 2001)
    for axis, check_time in zip(axes[0], check_times):
        index = int(np.argmin([abs(float(t) - check_time) for t in times]))
        time = times[index]
        exact = [problem.exact_solution(x, time) for x in x_fine]
        axis.plot(x_fine, exact, "k--", lw=1.2, label="exact (Burgers)")
        for numerical_flux_name in settings["numerical_fluxes"]:
            solver, snapshots = runs[(numerical_flux_name, PLOT_CELL_COUNT)]
            axis.plot(
                solver.cell_centers,
                snapshots[index],
                ".-",
                ms=3,
                lw=0.8,
                label=numerical_flux_name,
            )
        axis.set_xlabel("x")
        axis.set_ylabel("u")
        axis.set_title(f"t = {float(time):.4g}, N = {PLOT_CELL_COUNT}")
        axis.legend()
    figure.suptitle(f"{settings['problem_name']}: {test['description']}")
    figure.tight_layout()
    figure.savefig(
        os.path.join(folder, f"{settings['problem_name']}_check.png"), dpi=120
    )
    plt.close(figure)


def run_test(user_settings: dict, test: dict) -> dict[str, tuple[bool, str]]:
    """Run one test with every numerical flux; return verdict and note per flux.

    A numerical flux passes if mass changes only by the boundary fluxes, if a
    monotone scheme keeps every value within the data range, and if the L1
    error at the final time converges exactly when convergence is expected.
    """
    settings = test_settings(user_settings, test)
    folder = create_output_folder(settings)
    shutil.copy(os.path.join(TEST_PROBLEM_FOLDER, settings["problem_file"]), folder)
    write_input_file(
        os.path.join(folder, f"{settings['problem_name']}_input.txt"),
        settings,
        "Generated by run_tests. Rerunning it repeats the run without the checks.",
    )
    problem = load_problem(os.path.join(folder, settings["problem_file"]))
    runs, exact = solve_and_write(settings, folder, problem)
    save_test_figure(folder, settings, test, problem, runs)

    print(f"  L1 error at t = {settings['final_time']} (order against previous N):")
    header = "    N     "
    for numerical_flux_name in settings["numerical_fluxes"]:
        header += f"  {numerical_flux_name:>22s}"
    print(header)

    errors = {}
    for numerical_flux_name in settings["numerical_fluxes"]:
        errors[numerical_flux_name] = []
        for cells in TEST_CELL_COUNTS:
            solver, snapshots = runs[(numerical_flux_name, cells)]
            errors[numerical_flux_name].append(
                l1_error(snapshots[-1], exact[cells][-1], solver.cell_width)
            )
    for k, cells in enumerate(TEST_CELL_COUNTS):
        line = f"    {cells:<6d}"
        for numerical_flux_name in settings["numerical_fluxes"]:
            error = errors[numerical_flux_name][k]
            previous = errors[numerical_flux_name][k - 1] if k > 0 else None
            if k == 0 or error == 0 or previous == 0:
                line += f"  {error:.4e}        "
            else:
                order = math.log2(errors[numerical_flux_name][k - 1] / error)
                line += f"  {error:.4e} ({order:5.2f})"
        print(line)

    results = {}
    for numerical_flux_name in settings["numerical_fluxes"]:
        flux_errors = errors[numerical_flux_name]
        if flux_errors[-1] == 0:
            # Exact on the finest mesh.
            last_order = math.inf
        elif flux_errors[-2] == 0:
            last_order = -math.inf
        else:
            last_order = math.log2(flux_errors[-2] / flux_errors[-1])
        converges = last_order > 0.5
        expected = numerical_flux_name not in test["expected_to_fail"]

        conserves = True
        within_data = True
        for cells in TEST_CELL_COUNTS:
            solver = runs[(numerical_flux_name, cells)][0]
            if abs(solver.conservation_error()) > solver.conservation_tolerance():
                conserves = False
            monotone = numerical_flux_name in MONOTONE_FLUXES
            if monotone and not solver.stays_within_data():
                within_data = False

        notes = []
        if not conserves:
            notes.append("mass not conserved")
        if not within_data:
            notes.append("values outside data range")
        if converges and not expected:
            notes.append("converges, but was expected not to")
        if not converges and expected:
            notes.append(f"no convergence (last L1 order {last_order:.2f})")
        if not converges and not expected:
            notes.append(f"expected failure: L1 error stalls at {flux_errors[-1]:.2e}")
        passed = conserves and within_data and converges == expected
        results[numerical_flux_name] = (passed, "; ".join(notes))
    return results


def run_tests(user_settings: dict) -> None:
    """Run the Burgers test problems and print a pass/fail summary.

    Each test writes to output_directory/<name>_test_fpXX, like a normal
    problem, plus a figure comparing every numerical flux with the exact
    solution.
    """
    all_results = {}
    for number, test in enumerate(TESTS, start=1):
        print(f"Test {number}: {test['name']}, {test['description']}")
        all_results[test["name"]] = run_test(user_settings, test)

    print()
    for test_name, results in all_results.items():
        for numerical_flux_name, (passed, note) in results.items():
            verdict = "PASS" if passed else "FAIL"
            label = f"{test_name} / {numerical_flux_name}"
            line = f"{label:44s}: {verdict}"
            if note:
                line += f"  ({note})"
            print(line)
    print()


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------


def main() -> None:
    input_filename = sys.argv[1] if len(sys.argv) > 1 else "ibvp_inputs/ibvp_input.txt"
    settings = read_input_file(input_filename)

    if settings["run_tests"]:
        run_tests(settings)
    if settings["run_problem"]:
        run_problem(settings, input_filename)


if __name__ == "__main__":
    main()
