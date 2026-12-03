"""Grid convergence study for a finished test run of ivp_burgers.py.

Usage
-----
    python scripts/ivp_convergence.py results/rarefaction_test_fp64 [number_of_points]

The folder must come from run_tests: its input file names the exact solution.
For every flux grid spacing delta, the solution at the final time is rebuilt
exactly from the fronts file and compared with the exact solution on a fine
grid (default 1 000 001 points over [x_min, x_max]). The script writes
convergence.csv and convergence.png into the same folder.

Run it from the project folder. It imports the solver from solvers/.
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

from ivp_burgers import (  # noqa: E402
    PRECISIONS,
    csv_number,
    exact_solution,
    find_input_file,
    read_input_file,
)

DEFAULT_NUMBER_OF_POINTS = 1_000_001


def read_fronts_at_time(filename: str, time: float) -> np.ndarray:
    """Rows (time, position, left_state, right_state) of the fronts at one time."""
    rows = np.loadtxt(filename, delimiter=",", ndmin=2)
    if rows.shape[0] == 0:
        return np.zeros((0, 4))
    return rows[rows[:, 0] == time]


def rebuild_solution(
    far_left_state: float, fronts: np.ndarray, x_values: np.ndarray
) -> np.ndarray:
    """Piecewise constant solution: the leftmost state plus one jump per front.

    A point lying exactly on a front gets the left state.
    """
    values = np.full(len(x_values), far_left_state)
    for time, position, left_state, right_state in fronts:
        values[x_values > position] += right_state - left_state
    return values


def error_norms(error: np.ndarray, cell_width: float) -> tuple[float, float, float]:
    """Discrete L1, L2 and Linf norms of the error on a uniform grid."""
    l1 = np.sum(np.abs(error)) * cell_width
    l2 = math.sqrt(np.sum(error * error) * cell_width)
    linf = np.max(np.abs(error))
    return l1, l2, linf


def observed_orders(spacings: list[float], errors: list[float]) -> list[float]:
    """Order between each spacing and the previous one; nan for the first."""
    orders = [math.nan]
    for k in range(1, len(spacings)):
        if errors[k] > 0 and errors[k - 1] > 0:
            ratio = errors[k - 1] / errors[k]
            orders.append(math.log(ratio) / math.log(spacings[k - 1] / spacings[k]))
        else:
            orders.append(math.nan)
    return orders


def write_convergence_csv(
    filename: str,
    problem_name: str,
    spacings: list[float],
    errors: dict[str, list[float]],
    orders: dict[str, list[float]],
) -> None:
    """Write delta, the three error norms and their observed orders."""
    with open(filename, "w") as file:
        file.write(f"# problem_name = {problem_name}\n")
        file.write("# errors at the final time against the exact solution\n")
        file.write("# columns: delta, L1, L2, Linf, order_L1, order_L2, order_Linf\n")
        for k, spacing in enumerate(spacings):
            row = [csv_number(spacing)]
            for norm in errors:
                row.append(csv_number(errors[norm][k]))
            for norm in orders:
                row.append(csv_number(orders[norm][k]))
            file.write(",".join(row) + "\n")


def plot_convergence(
    filename: str,
    problem_name: str,
    final_time: float,
    spacings: list[float],
    errors: dict[str, list[float]],
) -> None:
    """Three log-log panels, one per norm, with reference slopes 1 and 1/2."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    delta = np.array(spacings)
    for axis, (norm, values) in zip(axes, errors.items()):
        values = np.array(values)
        positive = values > 0
        if not np.all(positive):
            print(f"  note: {norm} error is zero for some delta; those are not drawn")
        axis.loglog(delta[positive], values[positive], "o-", label=f"{norm} error")

        if np.any(positive):
            anchor_delta = delta[positive][0]
            anchor_error = values[positive][0]
            for slope, style in ((1.0, "k--"), (0.5, "k:")):
                reference = anchor_error * (delta / anchor_delta) ** slope
                axis.loglog(delta, reference, style, label=f"slope {slope:g}")

        axis.set_xlabel("delta")
        axis.set_ylabel(f"{norm} error")
        axis.set_title(f"{norm}, t = {final_time}")
        axis.grid(True, which="both", alpha=0.3)
        axis.legend()

    figure.suptitle(f"Grid convergence: {problem_name}")
    figure.tight_layout()
    figure.savefig(filename, dpi=120)
    plt.close(figure)


def main() -> None:
    if len(sys.argv) < 2:
        print(
            "Usage: python scripts/ivp_convergence.py <results folder>"
            " [number_of_points]"
        )
        sys.exit(1)
    folder = sys.argv[1]
    if len(sys.argv) > 2:
        number_of_points = int(sys.argv[2])
    else:
        number_of_points = DEFAULT_NUMBER_OF_POINTS

    settings = read_input_file(find_input_file(folder))
    name = settings["problem_name"]
    if "exact_solution" not in settings:
        print(f"{name}: no exact solution is known, so no convergence study is done.")
        print("Convergence studies are available only for folders made by run_tests.")
        sys.exit(0)
    spacings = sorted(settings["spacings"], reverse=True)
    if len(spacings) < 2:
        print(f"{name}: a convergence study needs at least two values of delta.")
        sys.exit(0)

    # The solver wrote the final time at its own precision; match that value.
    dtype = PRECISIONS[settings["precision"]]
    final_time = np.float64(dtype(settings["final_time"]))

    x_values = np.linspace(settings["x_min"], settings["x_max"], number_of_points)
    cell_width = x_values[1] - x_values[0]
    exact = exact_solution(settings["exact_solution"], x_values, final_time)

    errors = {"L1": [], "L2": [], "Linf": []}
    for spacing in spacings:
        fronts_file = os.path.join(folder, f"{name}_fronts_delta_{spacing:g}.csv")
        fronts = read_fronts_at_time(fronts_file, final_time)
        values = rebuild_solution(settings["states"][0], fronts, x_values)
        l1, l2, linf = error_norms(values - exact, cell_width)
        errors["L1"].append(l1)
        errors["L2"].append(l2)
        errors["Linf"].append(linf)

    orders = {}
    for norm in errors:
        orders[norm] = observed_orders(spacings, errors[norm])

    print(f"Convergence study: {name}, t = {final_time}, {number_of_points} points")
    print("    delta       L1          order   L2          order   Linf        order")
    for k, spacing in enumerate(spacings):
        line = f"    {spacing:<10.6g}"
        for norm in errors:
            line += f"  {errors[norm][k]:.4e}  {orders[norm][k]:6.3f}"
        print(line)

    csv_file = os.path.join(folder, "convergence.csv")
    png_file = os.path.join(folder, "convergence.png")
    write_convergence_csv(csv_file, name, spacings, errors, orders)
    plot_convergence(png_file, name, final_time, spacings, errors)
    print(f"Written: {csv_file}")
    print(f"         {png_file}")


if __name__ == "__main__":
    main()
