"""Fit cost against the number of fitted parameters: the Vivarium side.

The fitted set is the published four plus the first n - 4 parameters of the
ranking in ``parameter_sets.json`` (written by ``fit_scaling_hallsim.py
select``; this file reads it as data and imports nothing from hallsim). An
added parameter starts at, and has its prior centred on, the value in the
SBML file, with the same prior width and weight as the published four and
bounds a hundredfold either side.

    python fit_scaling_vivarium.py start MODEL_DIR DATA.json OUT_DIR
    python fit_scaling_vivarium.py time MODEL_DIR DATA.json OUT_DIR [N ...]
    python fit_scaling_vivarium.py fit MODEL_DIR DATA.json OUT_DIR N MAX_EVALS
"""

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import libsbml
import numpy as np

import calibrate
import spec
from objective import Problem

PUBLISHED_FIT = dict(spec.FIT)
PUBLISHED_START = np.array(calibrate.START)
PERTURB = 1.1  # the agreement check's second point: every value x or / this
FD_STEP_LOG10 = 1e-3  # the step calibrate.py gives L-BFGS-B
LOSS_REPEATS = 3
NO_WALL_CAP = 1e9


def power():
    """The power source and the low-power-mode setting, as pmset gives
    them: every timing is stored beside the state it was measured in."""
    settings = subprocess.run(
        ["pmset", "-g"], capture_output=True, text=True
    ).stdout.splitlines()
    low = [line.split() for line in settings if "lowpowermode" in line]
    state = (
        calibrate.power()
        + "; lowpowermode "
        + (low[0][-1] if low else "unknown")
    )
    print("power:", state, flush=True)
    return state


def load_sets(out_dir):
    return json.loads(
        (Path(out_dir) / "parameter_sets.json").read_text(encoding="utf-8")
    )


def use_set(sets, n, model_dir):
    """Point ``spec.FIT`` and ``calibrate.START`` at the set of ``n``."""
    added = sets["ranked"][: n - len(PUBLISHED_FIT)]
    in_file = {}
    for model in {row["model"] for row in added}:
        sbml = libsbml.readSBMLFromFile(
            str(Path(model_dir) / f"{model}.xml")
        ).getModel()
        in_file[model] = {
            p.getId(): p.getValue() for p in sbml.getListOfParameters()
        }
    for row in added:
        value = in_file[row["model"]][row["sbml_id"]]
        assert np.isclose(value, row["value"], rtol=1e-12), (row, value)
    spec.FIT = {
        **PUBLISHED_FIT,
        **{
            row["name"]: (row["model"], row["sbml_id"], row["value"], None)
            for row in added
        },
    }
    calibrate.START = np.concatenate(
        [PUBLISHED_START, [row["value"] for row in added]]
    )
    assert len(spec.FIT) == len(calibrate.START) == n, (n, len(spec.FIT))


def perturbed(theta):
    """Every value moved by ``PERTURB``, up and down in turn."""
    odd = np.arange(len(theta)) % 2 == 1
    return np.where(odd, theta / PERTURB, theta * PERTURB)


def cmd_start(model_dir, data_json, out_dir):
    """The loss at the start and at one moved point, for every size."""
    sets, out = load_sets(out_dir), {}
    for n in sets["sizes"]:
        use_set(sets, n, model_dir)
        prob = Problem(model_dir, data_json, refine=1)
        start, moved = calibrate.START, perturbed(calibrate.START)
        out[n] = dict(
            names=prob.names,
            start=dict(zip(prob.names, map(float, start))),
            loss_start=prob.loss(start),
            moved=dict(zip(prob.names, map(float, moved))),
            loss_moved=prob.loss(moved),
        )
        print(
            f"n={n}  loss at start {out[n]['loss_start']:.6f}  at the moved "
            f"point {out[n]['loss_moved']:.6f}",
            flush=True,
        )
        (Path(out_dir) / "vivarium_start.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8"
        )


def cmd_time(model_dir, data_json, out_dir, *sizes):
    """One loss (median of three) and one forward-difference gradient,
    n + 1 losses, executed."""
    power()
    sets = load_sets(out_dir)
    path = Path(out_dir) / "vivarium_timing.json"
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for n in map(int, sizes or sets["sizes"]):
        use_set(sets, n, model_dir)
        prob = Problem(model_dir, data_json, refine=1)
        start = calibrate.START
        calls = []
        for _ in range(LOSS_REPEATS + 1):
            t0 = time.perf_counter()
            value = prob.loss(start)
            calls.append(time.perf_counter() - t0)
        x0 = np.log10(start)
        evals_before = prob.n_eval
        t0 = time.perf_counter()
        base = prob.loss(start)
        moved = np.array(
            [
                prob.loss(10.0 ** (x0 + FD_STEP_LOG10 * np.eye(n)[i]))
                for i in range(n)
            ]
        )
        gradient_s = time.perf_counter() - t0
        gradient = (moved - base) / FD_STEP_LOG10
        out[str(n)] = dict(
            n=n,
            power=power(),
            loss_start=value,
            loss_first_s=calls[0],
            loss_calls_s=calls[1:],
            loss_s=float(np.median(calls[1:])),
            gradient_s=gradient_s,
            gradient_losses=prob.n_eval - evals_before,
            gradient_step_log10=FD_STEP_LOG10,
            gradient=dict(zip(prob.names, map(float, gradient))),
        )
        print(
            f"n={n}  loss {value:.6f}: {out[str(n)]['loss_s']:.3f} s (median "
            f"of {LOSS_REPEATS}; first call {calls[0]:.3f} s); finite-"
            f"difference gradient, {out[str(n)]['gradient_losses']} losses: "
            f"{gradient_s:.2f} s; |grad| {np.linalg.norm(gradient):.4g}",
            flush=True,
        )
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")


def cmd_fit(model_dir, data_json, out_dir, n, max_evals):
    """calibrate.py's Nelder-Mead on the set of ``n``, stopped by its own
    tolerance or by ``max_evals``."""
    power_start = power()
    n = int(n)
    use_set(load_sets(out_dir), n, model_dir)
    out_json = Path(out_dir) / f"vivarium_simplex_n{n}.json"
    calibrate.main(
        model_dir, data_json, out_json, "Nelder-Mead", max_evals, NO_WALL_CAP
    )
    run = json.loads(out_json.read_text(encoding="utf-8"))
    history = np.array(run["history"])  # evaluation, seconds, loss
    best_so_far = np.minimum.accumulate(history[:, 2])
    # The final loss is positive, so "within 1 %" is a bound from above.
    first = int(np.argmax(best_so_far <= 1.01 * run["loss"]))
    by_tolerance = run["status"].startswith(
        "Optimization terminated successfully"
    )
    summary = dict(
        n=n,
        max_evals=int(max_evals),
        evaluations=run["evaluations"],
        wall_s=run["wall_s"],
        loss_start=run["loss_start"],
        loss=run["loss"],
        data_loss=run["data_loss"],
        prior=run["prior"],
        status=run["status"],
        stopped_by="tolerance" if by_tolerance else "cap",
        within_1pct_at_evaluation=int(history[first, 0]),
        within_1pct_at_s=float(history[first, 1]),
        seconds_per_evaluation=run["wall_s"] / (run["evaluations"] - 1),
        power_start=power_start,
        power_end=power(),
    )
    (Path(out_dir) / f"vivarium_simplex_n{n}_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    {"start": cmd_start, "time": cmd_time, "fit": cmd_fit}[command](*rest)
