"""COMPARISON ONLY: imports hallsim. The published fit's own predictions at
its starting parameters, as it solves them (two groups, half-day exchange,
default tolerance) and again as one group at 1e-10/1e-13, to tell which
side a small gap to the Vivarium objective belongs to.

    python hallsim_objective_check.py OUT.json
"""

import json
import logging
import sys

import numpy as np

logging.basicConfig(level=logging.ERROR)

from demos.multi_hallmark_calibrate import (
    DEFAULT_FIT,
    build_problem,
)  # noqa: E402
from hallsim.scheduler import Scheduler  # noqa: E402

prob = build_problem(fitted=DEFAULT_FIT)
p0 = prob.initial_params()
genes = [r.key for r in prob.readouts]
out = {"genes": genes, "params": {k: float(v) for k, v in p0.items()}}
everything = list(prob.composite.continuous_processes())
print("scheduler settings of the fit:", prob.scheduler_kwargs)
for tag in ("as_fitted", "one_group_default_tolerance", "one_group_tight"):
    if tag == "one_group_default_tolerance":
        prob._scheduler = Scheduler(groups={"all": everything})
    if tag == "one_group_tight":
        prob._scheduler = Scheduler(
            groups={"all": everything}, rtol=1e-10, atol=1e-13
        )
    out[tag] = {
        arm: np.asarray(prob.predicted(p0, arm, [7.0, 14.0])).tolist()
        for arm in ("DDIS_vs_ctrl", "RAPA_vs_ctrl")
    }
    out[tag]["loss"] = float(prob.loss(p0))
    print(tag, "loss", out[tag]["loss"])
    for g, row in zip(genes, out[tag]["DDIS_vs_ctrl"]):
        print(f"   DDIS {g:7s} day 7 {row[0]:+.4f}  day 14 {row[1]:+.4f}")

# hallsim's own loss (one group, tight) at parameter sets fitted elsewhere.
for path in sys.argv[2:]:
    fitted = json.load(open(path, encoding="utf-8"))["fitted"]
    params = {k: np.asarray(fitted[k]) for k in p0}
    out[path] = {
        "params": fitted,
        "loss_one_group_tight": float(prob.loss(params)),
        **{
            arm: np.asarray(prob.predicted(params, arm, [7.0, 14.0])).tolist()
            for arm in ("DDIS_vs_ctrl", "RAPA_vs_ctrl")
        },
    }
    print(
        path,
        "hallsim loss, one group, tight:",
        out[path]["loss_one_group_tight"],
    )
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
