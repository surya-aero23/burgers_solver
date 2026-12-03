"""Studies that combine several runs of ivp_burgers.py.

Usage
-----
    python scripts/ivp_studies.py compare <folder A> <folder B>
        L1 and Linf distance between two runs at every output time, computed
        exactly from the fronts files. Used for irreversibility (different
        data, same later solution) and L1 contraction (the distance never
        grows). Both runs need the same final time, number of snapshots and
        far states; their precisions may differ.

    python scripts/ivp_studies.py random-input <M> <seed> [precision]
        Write ivp_inputs/ivp_random_M<M>_seed<seed>.txt: M jumps at x = 1, ..., M
        with random states, multiples of 1/4 in [-1, 1].

    python scripts/ivp_studies.py complexity <folder> [<folder> ...]
        Number of interactions and fronts against delta and M, collected
        from the diagnostics files of several random runs.

Run it from the project folder. It imports the solver from solvers/.
"""

import os
import shutil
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
    confirm_overwrite,
    csv_number,
    find_input_file,
    read_input_file,
    snapshot_times,
    write_input_file,
)

RANDOM_STATE_STEP = 0.25
RANDOM_SPACINGS = [1 / 4, 1 / 8, 1 / 16, 1 / 32]


def new_study_folder(folder: str) -> str:
    """Create a study folder; ask before replacing an old one."""
    if os.path.exists(folder) and not confirm_overwrite(folder):
        print("Stopped. Nothing was changed.")
        sys.exit(1)
    os.makedirs(folder)
    return folder


# ---------------------------------------------------------------------------
# compare: distance between two runs
# ---------------------------------------------------------------------------


def fronts_by_snapshot(folder: str, settings: dict, spacing: float) -> list:
    """Fronts of one run, as one array of (position, jump) rows per output time."""
    name = settings["problem_name"]
    filename = os.path.join(folder, f"{name}_fronts_delta_{spacing:g}.csv")
    rows = np.loadtxt(filename, delimiter=",", ndmin=2).reshape(-1, 4)

    snapshots = []
    for time in snapshot_times(settings):
        at_time = rows[rows[:, 0] == np.float64(time)]
        positions = at_time[:, 1]
        jumps = at_time[:, 3] - at_time[:, 2]
        snapshots.append(np.column_stack([positions, jumps]))
    return snapshots


def distance(
    far_left_state: float, fronts_a: np.ndarray, fronts_b: np.ndarray
) -> tuple[float, float]:
    """Exact L1 and Linf distance between two piecewise constant functions.

    Both functions start from far_left_state and jump at their fronts. The
    sweep moves from left to right through all front positions; between two
    consecutive positions both functions are constant.
    """
    events = []
    for position, jump in fronts_a:
        events.append((position, jump, 0.0))
    for position, jump in fronts_b:
        events.append((position, 0.0, jump))
    events.sort()

    u_a = far_left_state
    u_b = far_left_state
    l1 = 0.0
    linf = 0.0
    previous_position = None
    for position, jump_a, jump_b in events:
        if previous_position is not None and position > previous_position:
            gap = abs(u_a - u_b)
            l1 += gap * (position - previous_position)
            linf = max(linf, gap)
        u_a += jump_a
        u_b += jump_b
        previous_position = position
    return l1, linf


def compare(folder_a: str, folder_b: str) -> None:
    """Write compare.csv and compare.png for every delta the two runs share."""
    input_a = find_input_file(folder_a)
    input_b = find_input_file(folder_b)
    settings_a = read_input_file(input_a)
    settings_b = read_input_file(input_b)

    for key in ("final_time", "number_of_snapshots"):
        if settings_a[key] != settings_b[key]:
            raise ValueError(f"the two runs differ in {key}")
    for k in (0, -1):
        if settings_a["states"][k] != settings_b["states"][k]:
            raise ValueError("the two runs need the same far left and right states")
    spacings = [d for d in settings_a["spacings"] if d in settings_b["spacings"]]
    if not spacings:
        raise ValueError("the two runs share no value of delta")

    name_a = os.path.basename(os.path.normpath(folder_a))
    name_b = os.path.basename(os.path.normpath(folder_b))
    folder = new_study_folder(
        os.path.join(settings_a["output_directory"], f"compare_{name_a}__{name_b}")
    )
    shutil.copy(input_a, os.path.join(folder, f"A_{os.path.basename(input_a)}"))
    shutil.copy(input_b, os.path.join(folder, f"B_{os.path.basename(input_b)}"))

    times = [np.float64(t) for t in snapshot_times(settings_a)]
    far_left_state = settings_a["states"][0]
    l1 = {}
    linf = {}
    for spacing in spacings:
        snapshots_a = fronts_by_snapshot(folder_a, settings_a, spacing)
        snapshots_b = fronts_by_snapshot(folder_b, settings_b, spacing)
        l1[spacing] = []
        linf[spacing] = []
        for fronts_a, fronts_b in zip(snapshots_a, snapshots_b):
            distance_l1, distance_linf = distance(far_left_state, fronts_a, fronts_b)
            l1[spacing].append(distance_l1)
            linf[spacing].append(distance_linf)

    print(f"Compare {name_a} (A) with {name_b} (B)")
    print(
        "    delta       L1 at t=0    L1 at end    largest L1 increase"
        "  L1 = 0 from    Linf at t=0  largest Linf"
    )
    for spacing in spacings:
        values = l1[spacing]
        largest_increase = 0.0
        for k in range(1, len(values)):
            largest_increase = max(largest_increase, values[k] - values[k - 1])
        zero_from = "never"
        for k in range(len(values)):
            if all(value == 0.0 for value in values[k:]):
                zero_from = f"t = {times[k]:g}"
                break
        print(
            f"    {spacing:<10g}  {values[0]:.4e}   {values[-1]:.4e}   "
            f"{largest_increase:.3e}            {zero_from:<13s}  "
            f"{linf[spacing][0]:.4e}   {max(linf[spacing]):.4e}"
        )

    with open(os.path.join(folder, "compare.csv"), "w") as file:
        file.write(f"# A = {name_a}\n# B = {name_b}\n")
        columns = ["time"]
        for spacing in spacings:
            columns += [f"L1_delta_{spacing:g}", f"Linf_delta_{spacing:g}"]
        file.write("# columns: " + ", ".join(columns) + "\n")
        for k, time in enumerate(times):
            row = [csv_number(time)]
            for spacing in spacings:
                row += [csv_number(l1[spacing][k]), csv_number(linf[spacing][k])]
            file.write(",".join(row) + "\n")

    figure, (axis_l1, axis_linf) = plt.subplots(1, 2, figsize=(11, 4))
    for spacing in spacings:
        axis_l1.plot(times, l1[spacing], "o-", ms=3, label=f"delta = {spacing:g}")
        axis_linf.plot(times, linf[spacing], "o-", ms=3, label=f"delta = {spacing:g}")
    axis_l1.set_ylabel("||u_A - u_B|| in L1")
    axis_linf.set_ylabel("||u_A - u_B|| in Linf")
    for axis in (axis_l1, axis_linf):
        axis.set_xlabel("t")
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle(f"A = {name_a},  B = {name_b}")
    figure.tight_layout()
    figure.savefig(os.path.join(folder, "compare.png"), dpi=120)
    plt.close(figure)
    print(f"Written: {folder}/compare.csv and compare.png")


# ---------------------------------------------------------------------------
# random-input: an input file with M random jumps
# ---------------------------------------------------------------------------


def random_input(number_of_jumps: int, seed: int, precision: str) -> str:
    """Write an input file with random step data and return its name.

    States are multiples of RANDOM_STATE_STEP in [-1, 1], and neighbouring
    states differ, so every jump is a real jump. Fronts move with speed at
    most 1, so the window [-T, M + 1 + T] holds every front up to time T.
    """
    generator = np.random.default_rng(seed)
    largest_index = round(1 / RANDOM_STATE_STEP)
    states = [generator.integers(-largest_index, largest_index + 1) * RANDOM_STATE_STEP]
    while len(states) < number_of_jumps + 1:
        state = (
            generator.integers(-largest_index, largest_index + 1) * RANDOM_STATE_STEP
        )
        if state != states[-1]:
            states.append(state)

    final_time = 2.0 * number_of_jumps
    name = f"random_M{number_of_jumps}_seed{seed}"
    settings = {
        "run_tests": False,
        "run_problem": True,
        "problem_name": name,
        "flux": "burgers",
        "jump_positions": [float(k) for k in range(1, number_of_jumps + 1)],
        "states": [float(u) for u in states],
        "spacings": RANDOM_SPACINGS,
        "precision": precision,
        "final_time": final_time,
        "number_of_snapshots": 41,
        "x_min": -final_time,
        "x_max": number_of_jumps + 1 + final_time,
        "number_of_points": 2001,
        "output_directory": "results",
        "plot": False,
    }
    os.makedirs("ivp_inputs", exist_ok=True)
    filename = os.path.join("ivp_inputs", f"ivp_{name}.txt")
    write_input_file(
        filename,
        settings,
        "Generated by: python scripts/ivp_studies.py random-input"
        f" {number_of_jumps} {seed} {precision}",
    )
    print(f"Written: {filename}")
    return filename


# ---------------------------------------------------------------------------
# complexity: interactions and fronts against delta and M
# ---------------------------------------------------------------------------


def complexity(folders: list[str]) -> None:
    """Collect final counts from random runs; plot them against delta and M."""
    table = []
    for run_folder in folders:
        settings = read_input_file(find_input_file(run_folder))
        number_of_jumps = len(settings["jump_positions"])
        for spacing in settings["spacings"]:
            filename = os.path.join(
                run_folder,
                f"{settings['problem_name']}_diagnostics_delta_{spacing:g}.csv",
            )
            rows = np.loadtxt(filename, delimiter=",", ndmin=2)
            interactions = int(rows[-1, 6])
            final_fronts = int(rows[-1, 5])
            most_fronts = int(np.max(rows[:, 5]))
            table.append(
                (number_of_jumps, spacing, interactions, final_fronts, most_fronts)
            )
    table.sort()

    output_directory = read_input_file(find_input_file(folders[0]))["output_directory"]
    folder = new_study_folder(os.path.join(output_directory, "complexity"))

    print("    M      delta      interactions   final fronts   most fronts")
    with open(os.path.join(folder, "complexity.csv"), "w") as file:
        file.write("# folders: " + ", ".join(folders) + "\n")
        file.write("# columns: M, delta, interactions, final_fronts, most_fronts\n")
        for number_of_jumps, spacing, interactions, final_fronts, most in table:
            print(
                f"    {number_of_jumps:<6d} {spacing:<10g} {interactions:<14d}"
                f" {final_fronts:<14d} {most}"
            )
            file.write(
                f"{number_of_jumps},{csv_number(spacing)},{interactions},"
                f"{final_fronts},{most}\n"
            )

    all_jumps = sorted({row[0] for row in table})
    all_spacings = sorted({row[1] for row in table}, reverse=True)
    figure, (axis_delta, axis_jumps) = plt.subplots(1, 2, figsize=(11, 4.5))
    for number_of_jumps in all_jumps:
        rows = [row for row in table if row[0] == number_of_jumps]
        axis_delta.loglog(
            [row[1] for row in rows],
            [row[2] for row in rows],
            "o-",
            label=f"M = {number_of_jumps}",
        )
    for spacing in all_spacings:
        rows = [row for row in table if row[1] == spacing]
        axis_jumps.loglog(
            [row[0] for row in rows],
            [row[2] for row in rows],
            "o-",
            label=f"delta = {spacing:g}",
        )
    axis_delta.set_xlabel("delta")
    axis_jumps.set_xlabel("M (number of initial jumps)")
    for axis in (axis_delta, axis_jumps):
        axis.set_ylabel("interactions up to final time")
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle("Front tracking complexity, random step data")
    figure.tight_layout()
    figure.savefig(os.path.join(folder, "complexity.png"), dpi=120)
    plt.close(figure)
    print(f"Written: {folder}/complexity.csv and complexity.png")


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    arguments = sys.argv[2:]

    if command == "compare" and len(arguments) == 2:
        compare(arguments[0], arguments[1])
    elif command == "random-input" and len(arguments) in (2, 3):
        precision = arguments[2] if len(arguments) == 3 else "float64"
        random_input(int(arguments[0]), int(arguments[1]), precision)
    elif command == "complexity" and len(arguments) >= 1:
        complexity(arguments)
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
