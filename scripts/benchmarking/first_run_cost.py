"""Cost of the first run of one cell of the splitting grid in a fresh process.

    python scripts/benchmarking/first_run_cost.py GROUPING METHOD STEP_H [validate]

GROUPING is one, whole or cut; METHOD is unsplit, lie_interp, lie_held,
strang_held, sweeps2 or sweeps3; STEP_H is the exchange step in hours.
Prints one JSON line: seconds to import, to build the composite, for the
first run (compilation included) and for a warm run (median of three); then
where the process spent its compile time (seconds tracing, lowering, and in
XLA, the last one including reads from the compilation cache), how many
programs it compiled or read, and how many of those the cache holds no copy
of afterwards.
FIRST_RUN_SESSION labels the line: "first" for a process that starts with an
empty compilation cache, "later" for one that finds the cache the first left.
"""

import time

T0 = time.perf_counter()

import collections  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from jax import monitoring  # noqa: E402

SECONDS = collections.Counter()
EVENTS = collections.Counter()
monitoring.register_event_duration_secs_listener(
    lambda event, secs, **_: SECONDS.update({event: secs})
)
monitoring.register_event_listener(lambda event, **_: EVENTS.update([event]))

logging.basicConfig(level=logging.ERROR)

from demos.models.hallmarks import HALLMARK_REGISTRY  # noqa: E402
from demos.models.multi_hallmark import (  # noqa: E402
    build_multi_hallmark_composite,
)
from hallsim.handles import with_handles  # noqa: E402
from hallsim.scheduler import Scheduler  # noqa: E402

T_IMPORT = time.perf_counter()

CACHE = "/jax/compilation_cache/"
RUN = "outputs/multi_hallmark_calibrate/2026-12-09_17-00-19/summary.json"
SPAN = (0.0, 14.0)
PER_WINDOW = 15
FINE_H = 0.5
CUT = {
    "p53": ["damage_bridge", "gz06"],
    "damage": ["p53_cdkn1a", "dp14", "irradiation_pulse", "rapamycin_drive"],
    "proteostasis": ["mtor_synthesis", "p07", "ros_identity", "aggregates"],
}
METHODS = {
    "unsplit": {},
    "lie_interp": dict(coupling_mode="interpolated"),
    "lie_held": dict(coupling_mode="frozen"),
    "strang_held": dict(splitting="strang"),
    "sweeps2": dict(coupling_mode="interpolated", waveform_sweeps=2),
    "sweeps3": dict(coupling_mode="interpolated", waveform_sweeps=3),
}

grouping, method, step_h = sys.argv[1], sys.argv[2], float(sys.argv[3])
validate = len(sys.argv) > 4 and sys.argv[4] == "validate"

summary = json.load(open(RUN, encoding="utf-8"))
fitted = {
    f"{p['process_name']}.{p['field']}": summary["fitted_params"][name]
    for name, p in summary["params"].items()
}
comp = with_handles(
    build_multi_hallmark_composite(validate=validate),
    {"Genomic Instability": 1.0},
    registry=HALLMARK_REGISTRY,
).with_params(fitted)
T_BUILD = time.perf_counter()

kw = dict(METHODS[method])
if grouping == "one":
    kw["groups"] = {"all": list(comp.continuous_processes())}
    macro_dt, save_dt = SPAN[1], FINE_H / 24.0 / PER_WINDOW
else:
    if grouping == "cut":
        kw["groups"] = CUT
    macro_dt, save_dt = step_h / 24.0, step_h / 24.0 / PER_WINDOW
sched = Scheduler(**kw)


def once():
    t0 = time.perf_counter()
    res = sched.run(comp, t_span=SPAN, macro_dt=macro_dt, save_dt=save_dt)
    np.asarray(res.ys)
    return time.perf_counter() - t0


first = once()
warm = float(np.median([once() for _ in range(3)]))
print(
    json.dumps(
        dict(
            grouping=grouping,
            method=method,
            exchange_step_h=step_h,
            validate=validate,
            session=os.environ.get("FIRST_RUN_SESSION", ""),
            import_s=round(T_IMPORT - T0, 3),
            build_s=round(T_BUILD - T_IMPORT, 3),
            first_run_s=round(first, 3),
            warm_run_s=round(warm, 3),
            trace_s=round(
                SECONDS["/jax/core/compile/jaxpr_trace_duration"], 3
            ),
            lower_s=round(
                SECONDS["/jax/core/compile/jaxpr_to_mlir_module_duration"], 3
            ),
            xla_s=round(
                SECONDS["/jax/core/compile/backend_compile_duration"], 3
            ),
            programs=EVENTS[CACHE + "compile_requests_use_cache"],
            not_in_cache=EVENTS[CACHE + "compile_requests_use_cache"]
            - EVENTS[CACHE + "cache_hits"]
            - EVENTS[CACHE + "cache_misses"],
        )
    ),
    flush=True,
)
