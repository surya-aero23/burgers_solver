"""Mesh convergence study for a finished run of ibvp_burgers.py.

Usage
-----
    python scripts/ibvp_convergence.py results/shock_entry_test_fp64

The folder must hold cell averages of the exact solution (exact_solution_N_*.csv),
which the solver writes when the problem file defines exact_solution. For
every numerical flux and cell count, the numerical cell values at the final
time are compared with the exact cell averages. The script writes
convergence.csv and convergence.png into the same folder.

Run it from the project folder. It imports the solvers from solvers/.
"""

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")  # write figures to files only; never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# The solvers live in ../solvers; add that folder to the import path.
SOLVER_FOLDER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "solvers"
)
sys.path.insert(0, SOLVER_FOLDER)

from ivp_convergence import error_norms, observed_orders  # noqa: E402
from ibvp_burgers import read_input_file, solution_filename  # noqa: E402
from ivp_burgers import csv_number, find_input_file  # noqa: E402

NORMS = ["L1", "L2", "Linf"]


def final_row(filename: str) -> np.ndarray:
    """Cell values in the last row (the final time) of a solution file."""
    rows = np.loadtxt(filename, delimiter=",", ndmin=2)
    return rows[-1, 1:]


def write_convergence_csv(
    filename: str,
    problem_name: str,
    cell_widths: list[float],
    cell_counts: list[int],
    errors: dict[str, dict[str, list[float]]],
    orders: dict[str, dict[str, list[float]]],
) -> None:
    """One row per numerical flux and cell count: errors and observed orders."""
    with open(filename, "w") as file:
        file.write(f"# problem_name = {problem_name}\n")
        file.write("# errors at the final time against exact cell averages\n")
        file.write(
            "# columns: numerical_flux, N, dx, L1, L2, Linf,"
            " order_L1, order_L2, order_Linf\n"
        )
        for numerical_flux in errors:
            for k, cells in enumerate(cell_counts):
                row = [numerical_flux, str(cells), csv_number(cell_widths[k])]
                for norm in NORMS:
                    row.append(csv_number(errors[numerical_flux][norm][k]))
                for norm in NORMS:
                    row.append(csv_number(orders[numerical_flux][norm][k]))
                file.write(",".join(row) + "\n")


def plot_convergence(
    filename: str,
    problem_name: str,
    final_time: float,
    cell_widths: list[float],
    errors: dict[str, dict[str, list[float]]],
) -> None:
    """Three log-log panels, one per norm, one line per numerical flux."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    widths = np.array(cell_widths)
    for axis, norm in zip(axes, NORMS):
        anchor = None
        for numerical_flux, flux_errors in errors.items():
            values = np.array(flux_errors[norm])
            positive = values > 0
            axis.loglog(widths[positive], values[positive], "o-", label=numerical_flux)
            if anchor is None and np.any(positive):
                anchor = (widths[positive][0], values[positive][0])
        if anchor is not None:
            for slope, style in ((1.0, "k--"), (0.5, "k:")):
                reference = anchor[1] * (widths / anchor[0]) ** slope
                axis.loglog(widths, reference, style, lw=1, label=f"slope {slope:g}")
        axis.set_xlabel("dx")
        axis.set_ylabel(f"{norm} error")
        axis.set_title(f"{norm}, t = {final_time}")
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle(f"Mesh convergence: {problem_name}")
    figure.tight_layout()
    figure.savefig(filename, dpi=120)
    plt.close(figure)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/ibvp_convergence.py <results folder>")
        sys.exit(1)
    folder = sys.argv[1]

    settings = read_input_file(find_input_file(folder))
    name = settings["problem_name"]
    cell_counts = sorted(settings["cell_counts"])
    if len(cell_counts) < 2:
        print(f"{name}: a convergence study needs at least two cell counts.")
        sys.exit(0)
    exact_files = [
        os.path.join(folder, f"exact_solution_N_{cells}.csv") for cells in cell_counts
    ]
    if not all(os.path.exists(filename) for filename in exact_files):
        print(f"{name}: no exact solution in this folder, so no convergence study.")
        print("The problem file must define exact_solution(x, t).")
        sys.exit(0)

    length = settings["x_max"] - settings["x_min"]
    cell_widths = [length / cells for cells in cell_counts]

    errors = {}
    orders = {}
    for numerical_flux in settings["numerical_fluxes"]:
        errors[numerical_flux] = {norm: [] for norm in NORMS}
        for cells, cell_width, exact_file in zip(cell_counts, cell_widths, exact_files):
            values = final_row(solution_filename(folder, name, numerical_flux, cells))
            exact = final_row(exact_file)
            for norm, value in zip(NORMS, error_norms(values - exact, cell_width)):
                errors[numerical_flux][norm].append(value)
        orders[numerical_flux] = {
            norm: observed_orders(cell_widths, errors[numerical_flux][norm])
            for norm in NORMS
        }

    final_time = settings["final_time"]
    print(f"Convergence study: {name}, t = {final_time}")
    for numerical_flux in errors:
        print(f"  {numerical_flux}")
        print("    N       L1          order   L2          order   Linf        order")
        for k, cells in enumerate(cell_counts):
            line = f"    {cells:<6d}"
            for norm in NORMS:
                order = orders[numerical_flux][norm][k]
                order_text = "      " if math.isnan(order) else f"{order:6.3f}"
                line += f"  {errors[numerical_flux][norm][k]:.4e}  {order_text}"
            print(line)

    csv_file = os.path.join(folder, "convergence.csv")
    png_file = os.path.join(folder, "convergence.png")
    write_convergence_csv(csv_file, name, cell_widths, cell_counts, errors, orders)
    plot_convergence(png_file, name, final_time, cell_widths, errors)
    print(f"Written: {csv_file}")
    print(f"         {png_file}")


if __name__ == "__main__":
    main()
