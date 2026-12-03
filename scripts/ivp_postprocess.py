"""x-t plots for any finished run of ivp_burgers.py.

Usage
-----
    python scripts/ivp_postprocess.py results/interaction_fp64 [delta]

For every flux grid spacing delta in the run (or only the one given), the
script writes into the same folder:
    x_t_delta_<delta>.png  with two panels,
        left:  u(x, t) as a colour map, from the solution file,
        right: the paths of all fronts in the (x, t) plane, from the paths file;
    u_delta_<delta>.gif    an animation of u(x) as t increases, one frame per
                           output time, with the exact solution for test runs;
    diagnostics_delta_<delta>.png  total variation, max |u|, front and
                           interaction counts and conservation error against t.

Matplotlib uses Pillow to write the GIF.

Run it from the project folder. It imports the solver from solvers/.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")  # write figures to files only; never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

# The solvers live in ../solvers; add that folder to the import path.
SOLVER_FOLDER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "solvers"
)
sys.path.insert(0, SOLVER_FOLDER)

from ivp_burgers import (  # noqa: E402
    FLUX_FUNCTIONS,
    exact_solution,
    find_input_file,
    read_input_file,
)

FRAMES_PER_SECOND = 10


def read_solution(filename: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the output times and u, with u[n, j] = u(x_j, t_n)."""
    rows = np.loadtxt(filename, delimiter=",", ndmin=2)
    return rows[:, 0], rows[:, 1:]


def read_paths(filename: str) -> np.ndarray:
    """Rows (t_start, x_start, t_end, x_end), one per straight front path."""
    return np.loadtxt(filename, delimiter=",", ndmin=2).reshape(-1, 4)


def plot_x_t(
    filename: str,
    title: str,
    x_values: np.ndarray,
    times: np.ndarray,
    u: np.ndarray,
    paths: np.ndarray,
) -> None:
    """Colour map of u(x, t) next to the front paths, on the same axes ranges."""
    figure, (map_axis, path_axis) = plt.subplots(1, 2, figsize=(12, 5))

    image = map_axis.pcolormesh(x_values, times, u, shading="nearest", cmap="viridis")
    figure.colorbar(image, ax=map_axis, label="u")
    map_axis.set_title("u(x, t)")

    for t_start, x_start, t_end, x_end in paths:
        path_axis.plot([x_start, x_end], [t_start, t_end], color="black", lw=0.8)
    path_axis.set_title("fronts")

    for axis in (map_axis, path_axis):
        axis.set_xlim(x_values[0], x_values[-1])
        axis.set_ylim(times[0], times[-1])
        axis.set_xlabel("x")
        axis.set_ylabel("t")

    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(filename, dpi=120)
    plt.close(figure)


def animate_u(
    filename: str,
    title: str,
    x_values: np.ndarray,
    times: np.ndarray,
    u: np.ndarray,
    exact_name: str | None,
) -> None:
    """GIF of u(x) at every output time; adds the exact solution if named."""
    lowest = np.min(u)
    highest = np.max(u)
    margin = 0.05 * max(highest - lowest, 1e-12)

    figure, axis = plt.subplots(figsize=(7, 4))
    (numerical_line,) = axis.plot([], [], "b-", label="front tracking")
    if exact_name is not None:
        (exact_line,) = axis.plot([], [], "r--", label="exact")
    axis.set_xlim(x_values[0], x_values[-1])
    axis.set_ylim(lowest - margin, highest + margin)
    axis.set_xlabel("x")
    axis.set_ylabel("u")
    axis.legend(loc="upper right")
    axis.set_title(title)
    figure.tight_layout()

    def draw_frame(n: int):
        numerical_line.set_data(x_values, u[n])
        changed = [numerical_line]
        if exact_name is not None:
            exact_line.set_data(
                x_values, exact_solution(exact_name, x_values, times[n])
            )
            changed.append(exact_line)
        axis.set_title(f"{title}, t = {times[n]:.4g}")
        return changed

    animation = FuncAnimation(figure, draw_frame, frames=len(times))
    animation.save(filename, writer=PillowWriter(fps=FRAMES_PER_SECOND))
    plt.close(figure)


def plot_diagnostics(filename: str, title: str, settings: dict, rows: np.ndarray):
    """Four panels against t; total variation and max |u| on log-log axes.

    The conservation error is mass(t) - mass(0) - t * (f(u_left) - f(u_right)),
    which is zero while no front leaves [x_min, x_max].
    """
    times = rows[:, 0]
    mass = rows[:, 1]
    total_variation = rows[:, 2]
    largest_size = np.maximum(np.abs(rows[:, 3]), np.abs(rows[:, 4]))
    number_of_fronts = rows[:, 5]
    number_of_interactions = rows[:, 6]

    flux = FLUX_FUNCTIONS[settings["flux"]]
    inflow = flux(settings["states"][0]) - flux(settings["states"][-1])
    conservation_error = mass - mass[0] - times * inflow

    later = times > 0
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].loglog(times[later], total_variation[later], "o-", ms=3)
    axes[0, 0].set_ylabel("total variation")

    axes[0, 1].loglog(times[later], largest_size[later], "o-", ms=3)
    axes[0, 1].set_ylabel("max |u|")

    axes[1, 0].plot(times, number_of_fronts, label="fronts")
    axes[1, 0].plot(times, number_of_interactions, label="interactions")
    axes[1, 0].set_ylabel("count")
    axes[1, 0].legend()

    axes[1, 1].plot(times, conservation_error)
    axes[1, 1].set_ylabel("conservation error")

    for axis in axes.flat:
        axis.set_xlabel("t")
        axis.grid(True, which="both", alpha=0.3)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(filename, dpi=120)
    plt.close(figure)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/ivp_postprocess.py <results folder> [delta]")
        sys.exit(1)
    folder = sys.argv[1]

    settings = read_input_file(find_input_file(folder))
    name = settings["problem_name"]
    if len(sys.argv) > 2:
        spacings = [float(sys.argv[2])]
    else:
        spacings = settings["spacings"]

    x_values = np.loadtxt(os.path.join(folder, "x_grid.csv"))

    for spacing in spacings:
        solution_file = os.path.join(folder, f"{name}_delta_{spacing:g}.csv")
        paths_file = os.path.join(folder, f"{name}_paths_delta_{spacing:g}.csv")
        if not os.path.exists(solution_file) or not os.path.exists(paths_file):
            print(f"delta = {spacing:g}: output files not found, skipped")
            continue

        times, u = read_solution(solution_file)
        paths = read_paths(paths_file)
        title = f"{name}, delta = {spacing:g}, {settings['precision']}"
        png_file = os.path.join(folder, f"x_t_delta_{spacing:g}.png")
        plot_x_t(png_file, title, x_values, times, u, paths)
        print(f"Written: {png_file}")

        gif_file = os.path.join(folder, f"u_delta_{spacing:g}.gif")
        exact_name = settings.get("exact_solution")
        animate_u(gif_file, title, x_values, times, u, exact_name)
        print(f"         {gif_file}")

        diagnostics_file = os.path.join(
            folder, f"{name}_diagnostics_delta_{spacing:g}.csv"
        )
        if os.path.exists(diagnostics_file):
            rows = np.loadtxt(diagnostics_file, delimiter=",", ndmin=2)
            png_file = os.path.join(folder, f"diagnostics_delta_{spacing:g}.png")
            plot_diagnostics(png_file, title, settings, rows)
            print(f"         {png_file}")


if __name__ == "__main__":
    main()
