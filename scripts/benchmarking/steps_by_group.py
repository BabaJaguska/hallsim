"""Solver steps per group, frozen against interpolated inputs, at each
exchange step: which group takes the extra steps, and how many per window.
"""

import json
import logging

import numpy as np

logging.basicConfig(level=logging.ERROR)

from demos.models.hallmarks import HALLMARK_REGISTRY  # noqa: E402
from demos.models.multi_hallmark import (  # noqa: E402
    build_multi_hallmark_composite,
)
from hallsim.handles import with_handles  # noqa: E402
from hallsim.scheduler import Scheduler  # noqa: E402

RUN = "outputs/multi_hallmark_calibrate/2026-12-09_17-00-19/summary.json"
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
groups = comp.auto_groups()
print({g: procs for g, procs in groups.items()})


def counts(step_h, **kw):
    res = Scheduler(**kw).run(
        comp, t_span=(0.0, 14.0), macro_dt=step_h / 24.0, save_dt=1.0 / 240.0
    )
    return {
        g: (
            int(np.asarray(v["num_solver_steps"]).sum()),
            int(np.asarray(v["num_rejected_steps"]).sum()),
        )
        for g, v in res.stats.items()
        if isinstance(v, dict) and "num_solver_steps" in v
    }


print(
    f"{'step h':>6s} {'windows':>7s} {'group':>8s} {'interp':>7s} "
    f"{'frozen':>7s} {'extra':>6s} {'per window':>10s} "
    f"{'rejected i':>10s} {'rejected f':>10s}"
)
for step_h in (12.0, 6.0, 4.0, 2.0, 1.0, 0.5):
    windows = int(round(14.0 * 24.0 / step_h))
    interp = counts(step_h)
    frozen = counts(step_h, coupling_mode="frozen")
    for g in interp:
        extra = frozen[g][0] - interp[g][0]
        print(
            f"{step_h:6.1f} {windows:7d} {g:>8s} {interp[g][0]:7d} "
            f"{frozen[g][0]:7d} {extra:6d} {extra / windows:10.2f} "
            f"{interp[g][1]:10d} {frozen[g][1]:10d}",
            flush=True,
        )
