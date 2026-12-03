"""Animation comparing a float32 run with a float64 run of the same problem.

Usage
-----
    python scripts/precision_gif.py <solution file A> <solution file B> <output.gif>

The two solution files (one row per output time: t, u_1, u_2, ...) come from
ivp_burgers.py or ibvp_burgers.py runs that differ only in precision, so
they have the same number of output times and of positions. The positions
are read from the x_grid file named in each file's header.

Each frame has two panels:
    top:    u(x) of both runs;
    bottom: |u_A - u_B| at every position, on a logarithmic axis.

Matplotlib uses Pillow to write the GIF.
"""

import os
import re
import sys

import matplotlib

matplotlib.use("Agg")  # write figures to files only; never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

FRAMES_PER_SECOND = 10
# Differences below this are drawn at this value, so exact zeros stay visible.
DIFFERENCE_FLOOR = 1e-18


def header_lines(filename: str) -> list[str]:
    """The '#' lines at the top of a CSV file."""
    lines = []
    with open(filename) as file:
        for line in file:
            if not line.startswith("#"):
                break
            lines.append(line)
    return lines


def header_value(lines: list[str], key: str) -> str:
    """Value of '# key = value' in the header, or '?' if missing."""
    for line in lines:
        match = re.match(rf"#\s*{key}\s*=\s*(.*)", line)
        if match:
            return match.group(1).strip()
    return "?"


def read_run(filename: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return positions x, output times, u[n, j] and the header lines."""
    lines = header_lines(filename)
    grid_name = "x_grid.csv"
    for line in lines:
        match = re.search(r"(x_grid\S*\.csv)", line)
        if match:
            grid_name = match.group(1)
    x_values = np.loadtxt(os.path.join(os.path.dirname(filename), grid_name))
    rows = np.loadtxt(filename, delimiter=",", ndmin=2)
    return x_values, rows[:, 0], rows[:, 1:], lines


def main() -> None:
    if len(sys.argv) != 4:
        print(
            "Usage: python scripts/precision_gif.py <solution A> <solution B>"
            " <output.gif>"
        )
        sys.exit(1)
    file_a, file_b, gif_file = sys.argv[1:]

    x_a, times_a, u_a, header_a = read_run(file_a)
    x_b, times_b, u_b, header_b = read_run(file_b)
    if u_a.shape != u_b.shape:
        raise ValueError(f"the two runs differ in shape: {u_a.shape}, {u_b.shape}")
    label_a = header_value(header_a, "precision")
    label_b = header_value(header_b, "precision")
    name = header_value(header_a, "problem_name")

    difference = np.abs(u_a - u_b)
    largest_difference = max(np.max(difference), DIFFERENCE_FLOOR)
    lowest = min(np.min(u_a), np.min(u_b))
    highest = max(np.max(u_a), np.max(u_b))
    margin = 0.05 * max(highest - lowest, 1e-12)

    figure, (solution_axis, difference_axis) = plt.subplots(
        2, 1, figsize=(8, 6.5), sharex=True, height_ratios=[3, 2]
    )
    (line_b,) = solution_axis.plot([], [], "b-", lw=1.5, label=label_b)
    (line_a,) = solution_axis.plot([], [], "r--", lw=1.2, label=label_a)
    solution_axis.set_xlim(min(x_a[0], x_b[0]), max(x_a[-1], x_b[-1]))
    solution_axis.set_ylim(lowest - margin, highest + margin)
    solution_axis.set_ylabel("u")
    solution_axis.legend(loc="upper right")
    solution_axis.grid(True, alpha=0.3)

    (difference_line,) = difference_axis.semilogy([], [], "k-", lw=0.8)
    difference_axis.set_ylim(DIFFERENCE_FLOOR / 2, max(largest_difference * 5, 1e-14))
    if np.max(difference) == 0:
        difference_axis.text(
            0.5,
            0.5,
            "identical at every position and time",
            transform=difference_axis.transAxes,
            ha="center",
        )
    difference_axis.set_xlabel("x")
    difference_axis.set_ylabel(f"|u {label_a} - u {label_b}|")
    difference_axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    figure.subplots_adjust(top=0.93)

    cell_width = (x_b[-1] - x_b[0]) / max(len(x_b) - 1, 1)

    def draw_frame(n: int):
        line_a.set_data(x_a, u_a[n])
        line_b.set_data(x_b, u_b[n])
        difference_line.set_data(x_b, np.maximum(difference[n], DIFFERENCE_FLOOR))
        l1 = np.sum(difference[n]) * cell_width
        solution_axis.set_title(
            f"{name}, t = {times_b[n]:.4g}   max diff {np.max(difference[n]):.2e},"
            f" L1 diff {l1:.2e}"
        )
        return [line_a, line_b, difference_line]

    animation = FuncAnimation(figure, draw_frame, frames=len(times_b))
    animation.save(gif_file, writer=PillowWriter(fps=FRAMES_PER_SECOND))
    plt.close(figure)
    print(f"Written: {gif_file}")
    print(f"    largest |difference| over all times: {np.max(difference):.3e}")


if __name__ == "__main__":
    main()
