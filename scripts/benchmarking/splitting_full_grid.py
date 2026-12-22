"""The calibrated composite under etoposide: every splitting method at every
exchange step under both groupings, against one group at tight tolerance.

    python scripts/benchmarking/splitting_full_grid.py OUT.csv

Groupings: the default two groups, which keep the p53-damage feedback loop
inside one group, and three groups that cut it (the p53-Mdm2 oscillator
apart from the DNA-damage model that drives it and that it acts on).

Every split run saves 15 points per exchange step, which gives the default
coupling sample of 16. The reference is saved on the finest of those grids
and every comparison, the oscillation summary included, is made on the
points a run shares with it.

Error is per state: the largest deviation over the shared saved times
divided by that state's largest reference value. Phase shift is the median
offset of the run's p53 peaks from the nearest reference peak over WINDOW.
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
WINDOW = (7.0, 14.0)
P53 = "gz06/x"
STEPS_H = (12.0, 6.0, 2.0, 0.5)
REPEATS = 3
PER_WINDOW = 15

CUT = {
    "p53": ["damage_bridge", "gz06"],
    "damage": ["p53_cdkn1a", "dp14", "irradiation_pulse", "rapamycin_drive"],
    "proteostasis": ["mtor_synthesis", "p07", "ros_identity", "aggregates"],
}
GROUPINGS = (
    ("two groups, loop whole", {}),
    ("three groups, loop cut", dict(groups=CUT)),
)
METHODS = (
    ("Lie, interpolated", dict(coupling_mode="interpolated")),
    ("Lie, held", dict(coupling_mode="frozen")),
    ("Strang, held", dict(splitting="strang")),
    ("Two sweeps", dict(coupling_mode="interpolated", waveform_sweeps=2)),
    ("Three sweeps", dict(coupling_mode="interpolated", waveform_sweeps=3)),
)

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
assert sorted(sum(CUT.values(), [])) == sorted(everything)
own = np.asarray(comp.evolved_indices())
keys = [list(comp.store_keys())[i] for i in own]
i_p53 = keys.index(P53)


def extrema(ts, x):
    """Peak times in hours, and mean peak and trough heights, over WINDOW,
    each extremum placed by a parabola through three saves."""
    keep = (ts >= WINDOW[0]) & (ts <= WINDOW[1])
    t, y = ts[keep], x[keep]
    mid = y[1:-1]
    peaks = np.where((mid > y[:-2]) & (mid >= y[2:]))[0] + 1
    troughs = np.where((mid < y[:-2]) & (mid <= y[2:]))[0] + 1

    def refine(i):
        a, b, c = y[i - 1], y[i], y[i + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c)
        return (
            24.0 * (t[i] + shift * (t[1] - t[0])),
            b - 0.25 * (a - c) * shift,
        )

    pk_t, pk_y = refine(peaks)
    _, tr_y = refine(troughs)
    return pk_t, pk_y, tr_y


def oscillation(ts, x, ts_r, x_r):
    """Phase shift in hours, and period and amplitude deviations in percent,
    of ``x`` against ``x_r`` saved at the same times."""
    pk, hi, lo = extrema(ts, x)
    pk_r, hi_r, lo_r = extrema(ts_r, x_r)
    period_r = float(np.mean(np.diff(pk_r)))
    if len(pk) < 2 or len(lo) < 1:
        return float("nan"), float("nan"), float("nan"), period_r
    nearest = pk_r[np.abs(pk_r[None, :] - pk[:, None]).argmin(axis=1)]
    shift = float(np.median(pk - nearest))
    period = float(np.mean(np.diff(pk)))
    height, height_r = hi.mean() - lo.mean(), hi_r.mean() - lo_r.mean()
    return (
        shift,
        100 * (period / period_r - 1),
        100 * float(height / height_r - 1),
        period_r,
    )


def run(macro_dt, save_dt, **kw):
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
    return warm, bool(np.all(res.ok)), steps, np.asarray(res.ts), ys[:, own]


FINE = min(STEPS_H) / 24.0 / PER_WINDOW
_, _, _, ts_ref, ys_ref = run(
    SPAN[1], FINE, groups={"all": everything}, rtol=1e-10, atol=1e-13
)
scale = np.max(np.abs(ys_ref), axis=0)
scale = np.where(scale > 0, scale, 1.0)

for name, kw in GROUPINGS:
    plan = Scheduler(**kw).plan(
        comp, SPAN, macro_dt=0.5, save_dt=0.5 / PER_WINDOW
    )
    print(
        f"{name}:",
        {
            g: (
                list(p),
                type(plan.integrators[g].solver).__name__,
                int(comp.evolved_indices(p).shape[0]),
            )
            for g, p in plan.groups.items()
        },
        "default coupling",
        plan.coupling,
        flush=True,
    )

rows = []


def record(grouping, label, step_h, result):
    warm, ok, steps, ts, ys = result
    at = np.isin(np.round(ts_ref, 9), np.round(ts, 9))
    mine = np.isin(np.round(ts, 9), np.round(ts_ref[at], 9))
    assert at.sum() == mine.sum() >= 400, (at.sum(), mine.sum())
    err = np.max(np.abs(ys[mine] - ys_ref[at]), axis=0) / scale
    shift, d_period, d_height, period_r = oscillation(
        ts[mine], ys[mine][:, i_p53], ts_ref[at], ys_ref[at][:, i_p53]
    )
    rows.append(
        dict(
            grouping=grouping,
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
            p53_pct=100 * float(err[i_p53]),
            p53_phase_shift_h=shift,
            p53_phase_shift_pct_of_cycle=100 * shift / period_r,
            p53_period_dev_pct=d_period,
            p53_amplitude_dev_pct=d_height,
        )
    )
    r = rows[-1]
    print(
        f"{grouping:24s} {label:18s} {str(step_h):>5s} h  "
        f"{r['time_s']:6.2f} s  steps {steps:6d}  ok {ok}  "
        f"worst {r['worst_state_pct']:9.4f}% ({r['worst_state']})  "
        f"mean {r['mean_state_pct']:8.4f}%  "
        f"median {r['median_state_pct']:8.5f}%  p53 {r['p53_pct']:8.4f}%  "
        f"phase {shift:+.4f} h ({r['p53_phase_shift_pct_of_cycle']:+.2f}%)  "
        f"period {d_period:+.4f}%  amplitude {d_height:+.4f}%",
        flush=True,
    )


def unsplit(label):
    record(
        "one group", label, "", run(SPAN[1], FINE, groups={"all": everything})
    )


unsplit("Unsplit")
for grouping, groups_kw in GROUPINGS:
    for step_h in STEPS_H:
        for label, kw in METHODS:
            record(
                grouping,
                label,
                step_h,
                run(
                    step_h / 24.0,
                    step_h / 24.0 / PER_WINDOW,
                    **groups_kw,
                    **kw,
                ),
            )
unsplit("Unsplit (end of session)")

with open(sys.argv[1], "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
