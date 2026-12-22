"""A parameter sweep two ways: a Python loop over single runs against one
batched run through the member axis.

    python scripts/benchmarking/sweep_batch_vs_loop.py OUT.json [N] [K]

N points over K parameters of the multi-hallmark composite, each point a
multiplier on the published value, laid out so no two points coincide. The
loop calls `Scheduler.run` once per point with `with_params`; the batch
declares the same values with `with_member_params` and runs once. Both end
at the same saved states, so the agreement column says whether the batch
lane reproduces the loop, and the times say what the loop costs.

Writes one JSON object: seconds for each route, the batch cold and warm, and
the largest relative disagreement over every saved state of every point.
"""

import json
import logging
import sys
import time

import numpy as np

logging.basicConfig(level=logging.ERROR)

from demos.models.multi_hallmark import (  # noqa: E402
    build_multi_hallmark_composite,
)
from hallsim.scheduler import Scheduler  # noqa: E402

OUT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
K = int(sys.argv[3]) if len(sys.argv) > 3 else 3
SPAN = (0.0, 14.0)
SAVE_DT = 0.5

base = build_multi_hallmark_composite()
sched = Scheduler()

targets = [
    (f"{p.process_name}.{p.field}", float(p.default))
    for p in base.calibration_targets()
    if np.ndim(p.default) == 0 and float(p.default) > 0
][:K]
assert len(targets) == K, f"only {len(targets)} scalar targets"

# One multiplier grid per parameter, offset so the points are distinct.
side = int(np.ceil(N ** (1.0 / K)))
axis = np.geomspace(0.5, 2.0, side)
mesh = np.stack(np.meshgrid(*([axis] * K), indexing="ij"), axis=-1)
points = mesh.reshape(-1, K)[:N]
rows = {k: points[:, j] * v for j, (k, v) in enumerate(targets)}
print(f"{N} points over {K} parameters: " + ", ".join(k for k, _ in targets))

t0 = time.perf_counter()
loop = np.stack(
    [
        np.asarray(
            sched.run(
                base.with_params({k: float(rows[k][n]) for k, _ in targets}),
                t_span=SPAN,
                macro_dt=SPAN[1],
                save_dt=SAVE_DT,
            ).ys
        )
        for n in range(N)
    ]
)
loop_s = time.perf_counter() - t0
print(
    f"loop over single runs:   {loop_s:8.2f} s "
    f"({1e3 * loop_s / N:7.2f} ms a point)"
)


def batched():
    return sched.sweep(
        base, rows, t_span=SPAN, macro_dt=SPAN[1], save_dt=SAVE_DT
    ).ys


t0 = time.perf_counter()
batch = batched()
cold_s = time.perf_counter() - t0
t0 = time.perf_counter()
batched()
warm_s = time.perf_counter() - t0
print(
    f"one batched run, first:  {cold_s:8.2f} s "
    f"({1e3 * cold_s / N:7.2f} ms a point, compile included)"
)
print(
    f"one batched run, again:  {warm_s:8.2f} s "
    f"({1e3 * warm_s / N:7.2f} ms a point)"
)

scale = np.maximum(np.abs(loop).max(axis=(0, 1)), 1e-30)
gap = float(np.max(np.abs(batch - loop) / scale))
print(
    f"speed-up {loop_s / cold_s:.1f}x first, {loop_s / warm_s:.1f}x after; "
    f"largest relative disagreement {gap:.3g}"
)

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(
        dict(
            composite="multi_hallmark",
            points=N,
            parameters=[k for k, _ in targets],
            t_span=SPAN,
            save_dt=SAVE_DT,
            loop_seconds=loop_s,
            batch_cold_seconds=cold_s,
            batch_warm_seconds=warm_s,
            speedup_cold=loop_s / cold_s,
            speedup_warm=loop_s / warm_s,
            max_relative_gap=gap,
        ),
        fh,
        indent=1,
    )
print(f"wrote {OUT}")
