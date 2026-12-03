# Burgers solver

A small Python solver for the 1D scalar conservation law `u_t + f(u)_x = 0` with the Burgers flux
`f(u) = u^2/2`. It is meant to be read by mathematicians as well as engineers.

- **IVP:** piecewise-constant data on the real line, solved exactly by front tracking.
- **IBVP:** data `u0(x)` on `[0, L]` with boundary data at either end, solved by a conservative
  finite-volume method. The numerical fluxes are Godunov, Lax–Friedrichs and Lax–Wendroff, with
  forward Euler time stepping and an adaptive time step from a CFL number.

Every run can be done in float32 or float64.

## Requirements

Python 3.10+, NumPy and Matplotlib.

## Usage

Run everything from the project folder.

```bash
make solve              # IVP, input ivp_inputs/ivp_input.txt
make convergence        # IVP solve + convergence study of the tests
make postprocess        # IVP solve + x-t plots, GIFs, diagnostics
make ibvp-solve         # IBVP, input ibvp_inputs/ibvp_input.txt
make ibvp-convergence   # IBVP solve + mesh convergence study of the tests
make ibvp-postprocess   # IBVP solve + x-t plots, GIFs, diagnostics
```

To use another input file, pass it to make:

```bash
make solve INPUT=ivp_inputs/ivp_n_wave.txt
make ibvp-solve IBVP_INPUT=ibvp_inputs/my_input.txt
```

See the `Makefile` header for the other targets (`compare`, `complexity`, `clean`).

## Input files

Input files are plain `key = value` text, with `#` for comments. The comments in
`ivp_inputs/ivp_input.txt` and `ibvp_inputs/ibvp_input.txt` explain every key.

For the IBVP, the initial and boundary data come from a Python file named by `problem_file`. The
example is `ibvp_inputs/ibvp_problem.py`. It defines:
- `initial_condition(x)`;
- `left_boundary(t)` and `right_boundary(t)`, either of which can be `None` for an outflow end;
- optionally `exact_solution(x, t)`.

Setting `run_tests = true` runs the built-in tests, which have exact solutions, and prints a
pass/fail summary.

## Layout

| Path | Contents |
|---|---|
| `solvers/` | `ivp_burgers.py`, `ibvp_burgers.py`, and the IBVP test problems in `ibvp_tests/` |
| `scripts/` | Convergence studies, postprocessing, IVP studies, precision comparison GIFs |
| `ivp_inputs/`, `ibvp_inputs/` | Input files |
| `theory/` | Notes on the mathematics of both methods |
| `results/` | Output of the test runs, as CSV files and figures |

Output goes to `<output_directory>/<problem_name>_fp32` or `_fp64`. Each output folder holds a
copy of the input file that produced it.
