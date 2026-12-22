"""COMPARISON ONLY: the one file here that imports hallsim.

Writes hallsim's unsplit solve of the same condition at tight tolerance
(one group, rtol 1e-10, atol 1e-13, saved every six minutes), defined as in
outputs/tutorial-check/splitting_sweep.py, for the Vivarium runs to be
measured against. Nothing in the Vivarium build reads this file's imports.

    python hallsim_reference.py OUT.npz
"""

import json
import logging
import sys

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
SAVE_DT = 1.0 / 240.0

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

out = {}
for tag, kw in (("tight", dict(rtol=1e-10, atol=1e-13)), ("default", {})):
    res = Scheduler(groups={"all": everything}, **kw).run(
        comp, t_span=SPAN, macro_dt=SPAN[1], save_dt=SAVE_DT
    )
    assert bool(np.all(res.ok))
    out[f"ys_{tag}"] = np.asarray(res.ys)[:, own]
    out[f"ts_{tag}"] = np.asarray(res.ts)
np.savez(sys.argv[1], names=np.array(keys), fitted=json.dumps(fitted), **out)
print(
    f"{len(keys)} evolved states, {len(out['ts_tight'])} saves; "
    f"fitted {fitted}"
)
