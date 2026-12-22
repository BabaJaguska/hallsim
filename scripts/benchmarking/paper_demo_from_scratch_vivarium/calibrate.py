"""Stage: calibrate. The published fit's four parameters and objective,
minimised with scipy over log10 of the parameters.

    python calibrate.py MODEL_DIR DATA.json OUT.json METHOD MAX_EVALS [CAP_S]

METHOD is Nelder-Mead (gradient-free) or L-BFGS-B (finite differences).
Nothing in the Vivarium stack differentiates through a composite, so the
optimiser sees only loss values.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.optimize import minimize

import spec
from objective import Problem

START = np.array(
    [0.154821166783837, 0.0852182335681166, 0.8, 0.325724769122274]
)


class Capped(Exception):
    pass


def power():
    out = subprocess.run(
        ["pmset", "-g", "batt"], capture_output=True, text=True
    ).stdout
    return out.splitlines()[0].strip() if out else "unknown"


def main(model_dir, data_json, out_json, method, max_evals, cap_s=3600.0):
    max_evals, cap_s = int(max_evals), float(cap_s)
    prob = Problem(model_dir, data_json, refine=1)
    names = prob.names
    bounds = []
    for n, x0 in zip(names, START):
        clamp = spec.FIT[n][3]
        lo, hi = clamp if clamp else (x0 / 100.0, x0 * 100.0)
        bounds.append((np.log10(lo), np.log10(hi)))
    print("power at start:", power(), flush=True)
    t0 = time.perf_counter()
    first = prob.loss(START)
    t_eval = time.perf_counter() - t0
    print(
        f"exchange step {prob.step_minutes:.2f} min; one objective "
        f"evaluation {t_eval:.2f} s, loss at start {first:.6f}; projected "
        f"total for {max_evals} evaluations {max_evals * t_eval / 60:.1f} "
        f"min; wall cap {cap_s / 60:.0f} min",
        flush=True,
    )
    before = {c: prob.scores(START, c) for c in ("DDIS", "RAPA")}

    best = dict(loss=first, x=np.log10(START), n=1)
    history = [(1, 0.0, first)]
    started = time.perf_counter()

    def objective(x):
        if time.perf_counter() - started > cap_s:
            raise Capped
        theta = 10.0 ** np.asarray(x)
        value = prob.loss(theta)
        n = len(history) + 1
        history.append((n, time.perf_counter() - started, value))
        if value < best["loss"]:
            best.update(loss=value, x=np.array(x), n=n)
        if n % 10 == 0 or value == best["loss"]:
            print(
                f"  eval {n:4d}  {time.perf_counter() - started:7.1f} s  "
                f"loss {value:.6f}  best {best['loss']:.6f}  "
                + "  ".join(f"{k}={v:.4g}" for k, v in zip(names, theta)),
                flush=True,
            )
        return value

    options = (
        dict(maxfev=max_evals, xatol=1e-4, fatol=1e-7)
        if method == "Nelder-Mead"
        else dict(maxfun=max_evals, eps=1e-3, ftol=1e-9, gtol=1e-6)
    )
    status = "finished"
    try:
        res = minimize(
            objective,
            np.log10(START),
            method=method,
            bounds=bounds,
            options=options,
        )
        status = f"{res.message}"
    except Capped:
        status = f"stopped at the {cap_s / 60:.0f} min wall cap"
    wall = time.perf_counter() - started
    theta = 10.0 ** best["x"]
    after = {c: prob.scores(theta, c) for c in ("DDIS", "RAPA")}
    out = dict(
        method=method,
        status=status,
        wall_s=wall,
        evaluations=len(history),
        best_at_evaluation=best["n"],
        exchange_step_min=prob.step_minutes,
        seconds_per_evaluation=t_eval,
        loss_start=first,
        loss=best["loss"],
        data_loss=prob.data_loss(theta),
        prior=prob.prior(theta),
        fitted=dict(zip(names, map(float, theta))),
        start=dict(zip(names, map(float, START))),
        scores_before=before,
        scores_after=after,
        history=history,
        power_end=power(),
    )
    Path(out_json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(
        f"{method}: {status}; {len(history)} evaluations in {wall:.0f} s; "
        f"loss {first:.6f} -> {best['loss']:.6f}",
        flush=True,
    )
    print(
        "fitted: "
        + "  ".join(f"{k}={v:.5g}" for k, v in out["fitted"].items())
    )
    for cond in ("DDIS", "RAPA"):
        for day in spec.QUERY_DAYS:
            b, a = before[cond][day], after[cond][day]
            print(
                f"  {cond} day {day:g}: mean|err| {b['mean_abs_err']:.3f} -> "
                f"{a['mean_abs_err']:.3f}  sign {100 * b['sign_agreement']:.0f}"
                f" -> {100 * a['sign_agreement']:.0f} %  rho "
                f"{b['spearman']:+.2f} -> {a['spearman']:+.2f}"
            )
    print("power at end:", power(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
