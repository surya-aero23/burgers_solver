"""x-t plots, animations and diagnostics for a finished run of ibvp_burgers.py.

Usage
-----
    python scripts/ibvp_postprocess.py results/shock_entry_test_fp64 [flux] [N]

By default every numerical flux in the run is processed on the finest mesh.
For each one the script writes into the same folder:
    x_t_<flux>_N_<N>.png          u(x, t) as a colour map;
    u_<flux>_N_<N>.gif            an animation of u(x) as t increases, with the
                                  exact cell averages when they are available;
    diagnostics_<flux>_N_<N>.png  mass against net boundary inflow,
                                  conservation error, total variation and
                                  min / max of u against t.

Matplotlib uses Pillow to write the GIF.

Run it from the project folder. It imports the solvers from solvers/.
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

from ibvp_burgers import (  # noqa: E402
    diagnostics_filename,
    read_input_file,
    solution_filename,
)
from ivp_burgers import find_input_file  # noqa: E402
from ivp_postprocess import read_solution  # noqa: E402

FRAMES_PER_SECOND = 10


def plot_x_t(
    filename: str,
    title: str,
    x_values: np.ndarray,
    times: np.ndarray,
    u: np.ndarray,
) -> None:
    """Colour map of the cell values u(x, t)."""
    figure, axis = plt.subplots(figsize=(7, 5))
    image = axis.pcolormesh(x_values, times, u, shading="nearest", cmap="viridis")
    figure.colorbar(image, ax=axis, label="u")
    axis.set_xlabel("x")
    axis.set_ylabel("t")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(filename, dpi=120)
    plt.close(figure)


def animate_u(
    filename: str,
    title: str,
    x_values: np.ndarray,
    times: np.ndarray,
    u: np.ndarray,
    exact: np.ndarray | None,
) -> None:
    """GIF of the cell values at every output time, with exact values if given."""
    lowest = np.min(u)
    highest = np.max(u)
    if exact is not None:
        lowest = min(lowest, np.min(exact))
        highest = max(highest, np.max(exact))
    margin = 0.05 * max(highest - lowest, 1e-12)

    figure, axis = plt.subplots(figsize=(7, 4))
    (numerical_line,) = axis.plot([], [], "b.-", ms=3, lw=0.8, label="finite volume")
    if exact is not None:
        (exact_line,) = axis.plot([], [], "r--", label="exact cell averages")
    axis.set_xlim(x_values[0], x_values[-1])
    axis.set_ylim(lowest - margin, highest + margin)
    axis.set_xlabel("x")
    axis.set_ylabel("u")
    axis.legend(loc="upper right")
    figure.tight_layout()

    def draw_frame(n: int):
        numerical_line.set_data(x_values, u[n])
        changed = [numerical_line]
        if exact is not None:
            exact_line.set_data(x_values, exact[n])
            changed.append(exact_line)
        axis.set_title(f"{title}, t = {times[n]:.4g}")
        return changed

    animation = FuncAnimation(figure, draw_frame, frames=len(times))
    animation.save(filename, writer=PillowWriter(fps=FRAMES_PER_SECOND))
    plt.close(figure)


def plot_diagnostics(filename: str, title: str, rows: np.ndarray) -> None:
    """Four panels against t, from the rows of a diagnostics file."""
    times = rows[:, 0]
    mass_change = rows[:, 1] - rows[0, 1]
    boundary_inflow = rows[:, 2]
    conservation_error = rows[:, 3]
    total_variation = rows[:, 4]
    lowest = rows[:, 5]
    highest = rows[:, 6]

    figure, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].plot(times, mass_change, label="mass(t) - mass(0)")
    axes[0, 0].plot(times, boundary_inflow, "--", label="net boundary inflow")
    axes[0, 0].legend()

    axes[0, 1].plot(times, conservation_error)
    axes[0, 1].set_ylabel("conservation error")

    axes[1, 0].plot(times, total_variation)
    axes[1, 0].set_ylabel("total variation")

    axes[1, 1].plot(times, lowest, label="min u")
    axes[1, 1].plot(times, highest, label="max u")
    axes[1, 1].legend()

    for axis in axes.flat:
        axis.set_xlabel("t")
        axis.grid(True, alpha=0.3)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(filename, dpi=120)
    plt.close(figure)


def main() -> None:
    if len(sys.argv) < 2:
        print(
            "Usage: python scripts/ibvp_postprocess.py <results folder>"
            " [numerical_flux] [N]"
        )
        sys.exit(1)
    folder = sys.argv[1]

    settings = read_input_file(find_input_file(folder))
    name = settings["problem_name"]
    numerical_fluxes = settings["numerical_fluxes"]
    if len(sys.argv) > 2:
        numerical_fluxes = [sys.argv[2]]
    cells = max(settings["cell_counts"])
    if len(sys.argv) > 3:
        cells = int(sys.argv[3])

    x_values = np.loadtxt(os.path.join(folder, f"x_grid_N_{cells}.csv"))
    exact_file = os.path.join(folder, f"exact_solution_N_{cells}.csv")
    exact = None
    if os.path.exists(exact_file):
        exact = read_solution(exact_file)[1]

    for numerical_flux in numerical_fluxes:
        solution_file = solution_filename(folder, name, numerical_flux, cells)
        if not os.path.exists(solution_file):
            print(f"{numerical_flux}, N = {cells}: output files not found, skipped")
            continue
        times, u = read_solution(solution_file)
        title = f"{name}, {numerical_flux}, N = {cells}, {settings['precision']}"
        suffix = f"{numerical_flux}_N_{cells}"

        png_file = os.path.join(folder, f"x_t_{suffix}.png")
        plot_x_t(png_file, title, x_values, times, u)
        print(f"Written: {png_file}")

        gif_file = os.path.join(folder, f"u_{suffix}.gif")
        animate_u(gif_file, title, x_values, times, u, exact)
        print(f"         {gif_file}")

        rows = np.loadtxt(
            diagnostics_filename(folder, name, numerical_flux, cells),
            delimiter=",",
            ndmin=2,
        )
        png_file = os.path.join(folder, f"diagnostics_{suffix}.png")
        plot_diagnostics(png_file, title, rows)
        print(f"         {png_file}")


if __name__ == "__main__":
    main()
