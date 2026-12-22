"""The calibrated composite under etoposide, unsplit against each splitting
method at several exchange steps: wall time, error against one group at
tight tolerance, and the p53 oscillation's period and amplitude.

    python scripts/benchmarking/splitting_sweep.py OUT.csv [PER_WINDOW]

With PER_WINDOW (15 gives the default coupling sample of 16 points per
exchange step) every split run saves that many points per exchange step;
without it every run saves every six minutes, which also samples the
coupling that finely.

Error is per state: the largest deviation over the saved times divided by
that state's largest reference value. Reported as the worst, mean and median
over the evolved states.
"""

import csv
import json
import logging
import sys
import time

import numpy as np

logging.basicConfig(level=logging.ERROR)

from demos.models.hallmarks import HALLMARK_REGISTRY  # noqa: E402
from demos.models.multi_hallmark import (  # noqa: E402
    build_multi_hallmark_composite,
)
from hallsim.handles import with_handles  # noqa: E402
from hallsim.scheduler import Scheduler  # noqa: E402

RUN = "outputs/multi_hallmark_calibrate/2026-12-09_17-00-19/summary.json"
SPAN = (0.0, 14.0)
SAVE_DT = 1.0 / 240.0  # six minutes
WINDOW = (7.0, 14.0)
P53 = "gz06/x"
STEPS_H = (12.0, 6.0, 4.0, 2.0, 1.0, 0.5)
REPEATS = 3
PER_WINDOW = int(sys.argv[2]) if len(sys.argv) > 2 else None

summary = json.load(open(RUN, encoding="utf-8"))
fitted = {
    f"{p['process_name']}.{p['field']}": summary["fitted_params"][name]
    for name, p in summary["params"].items()
}
comp = with_handles(
    build_multi_hallmark_composite(validate=False),
    {"Genomic Instability": 1.0},
    registry=HALLMARK_REGISTRY,
).with_params(fitted)
everything = list(comp.continuous_processes())
own = np.asarray(comp.evolved_indices())
keys = [list(comp.store_keys())[i] for i in own]

METHODS = (
    ("Lie, interpolated inputs (default)", {}),
    ("Lie, frozen inputs", dict(coupling_mode="frozen")),
    ("Strang, frozen inputs", dict(splitting="strang")),
    ("Waveform relaxation, interpolated, 2 sweeps", dict(waveform_sweeps=2)),
)


def cycle_summary(ts, x):
    """Mean peak-to-peak interval in hours and mean peak-to-trough height
    over WINDOW, each extremum placed by a parabola through three saves."""
    keep = (ts >= WINDOW[0]) & (ts <= WINDOW[1])
    t, y = ts[keep], x[keep]
    mid = y[1:-1]
    peaks = np.where((mid > y[:-2]) & (mid >= y[2:]))[0] + 1
    troughs = np.where((mid < y[:-2]) & (mid <= y[2:]))[0] + 1

    def refine(i):
        a, b, c = y[i - 1], y[i], y[i + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c)
        return t[i] + shift * (t[1] - t[0]), b - 0.25 * (a - c) * shift

    pk = np.array([refine(i) for i in peaks])
    tr = np.array([refine(i) for i in troughs])
    return (
        24.0 * float(np.mean(np.diff(pk[:, 0]))),
        float(pk[:, 1].mean() - tr[:, 1].mean()),
    )


def run(macro_dt, save_dt=SAVE_DT, **kw):
    sched = Scheduler(**kw)

    def once():
        t0 = time.perf_counter()
        res = sched.run(comp, t_span=SPAN, macro_dt=macro_dt, save_dt=save_dt)
        ys = np.asarray(res.ys)
        return time.perf_counter() - t0, res, ys

    once()
    timed = [once() for _ in range(REPEATS)]
    warm = float(np.median([t for t, _, _ in timed]))
    _, res, ys = timed[-1]
    steps = sum(
        int(np.asarray(v["num_solver_steps"]).sum())
        for v in res.stats.values()
        if isinstance(v, dict) and "num_solver_steps" in v
    )
    return (
        warm,
        bool(np.all(res.ok)),
        steps,
        np.asarray(res.ts),
        np.asarray(res.get(P53)),
        ys[:, own],
    )


_, _, _, ts_ref, x_ref, ys_ref = run(
    SPAN[1], groups={"all": everything}, rtol=1e-10, atol=1e-13
)
p_ref, h_ref = cycle_summary(ts_ref, x_ref)
scale = np.max(np.abs(ys_ref), axis=0)
scale = np.where(scale > 0, scale, 1.0)

rows = []


def record(label, step_h, result):
    warm, ok, steps, ts, x, ys = result
    # Interpolated inputs save at least their sample size per window, so a
    # short window returns a finer grid than asked for; compare where the
    # two grids meet, which is every reference time or every other one.
    at = np.isin(np.round(ts_ref, 9), np.round(ts, 9))
    mine = np.isin(np.round(ts, 9), np.round(ts_ref[at], 9))
    assert at.sum() == mine.sum() >= 400, (at.sum(), mine.sum())
    err = np.max(np.abs(ys[mine] - ys_ref[at]), axis=0) / scale
    period, height = cycle_summary(ts, x)
    rows.append(
        dict(
            method=label,
            exchange_step_h=step_h,
            ok=ok,
            time_s=round(warm, 3),
            solver_steps=steps,
            points_compared=int(at.sum()),
            worst_state_pct=100 * float(err.max()),
            worst_state=keys[int(err.argmax())],
            mean_state_pct=100 * float(err.mean()),
            median_state_pct=100 * float(np.median(err)),
            p53_period_h=period,
            p53_period_dev_pct=100 * (period / p_ref - 1),
            p53_amplitude_dev_pct=100 * (height / h_ref - 1),
        )
    )
    r = rows[-1]
    print(
        f"{label:44s} {str(step_h):>5s} h  {r['time_s']:6.2f} s  "
        f"steps {steps:6d}  worst {r['worst_state_pct']:9.4f}% "
        f"({r['worst_state']})  mean {r['mean_state_pct']:8.4f}%  "
        f"median {r['median_state_pct']:8.5f}%  period {period:.4f} h  "
        f"amplitude {r['p53_amplitude_dev_pct']:+.3f}%",
        flush=True,
    )


print(f"reference: period {p_ref:.4f} h, amplitude {h_ref:.5f}", flush=True)
record("Unsplit", "", run(SPAN[1], groups={"all": everything}))
for step_h in STEPS_H:
    for label, kw in METHODS:
        save_dt = step_h / 24.0 / PER_WINDOW if PER_WINDOW else SAVE_DT
        record(label, step_h, run(step_h / 24.0, save_dt, **kw))
# Unsplit again at the end: the drift over the session.
record(
    "Unsplit (end of session)", "", run(SPAN[1], groups={"all": everything})
)

with open(sys.argv[1], "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"wrote {sys.argv[1]}")
