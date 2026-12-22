"""Run the etoposide arm for 14 days through the Scheduler and compare with
the reference trajectory.

    python compare_reference.py REFERENCE.npz OUT.json [rtol atol]
"""

import json
import logging
import sys
import time

import numpy as np

logging.basicConfig(level=logging.INFO, stream=sys.stdout)

import build as B  # noqa: E402
from hallsim.handles import with_handles  # noqa: E402
from hallsim.scheduler import Scheduler  # noqa: E402

log = logging.getLogger("compare_reference")

ref = np.load(sys.argv[1], allow_pickle=True)
out_path = sys.argv[2]
rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-10
atol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-13
names = [str(n) for n in ref["names"]]
fitted = json.loads(str(ref["fitted"]))
ts_ref, ys_ref = ref["ts_tight"], ref["ys_tight"]

t0 = time.time()
comp = with_handles(
    B.build(), B.handles_for("DDIS"), registry=B.registry()
).with_params(fitted)
log.info(
    "built in %.1f s; %d store keys", time.time() - t0, len(comp.store_keys())
)

index = comp.store_index()
missing = [n for n in names if n not in index]
log.info("reference states missing from my store: %s", missing)
evolved = [
    list(comp.store_keys())[i] for i in np.asarray(comp.evolved_indices())
]
log.info(
    "my evolved states not in the reference: %s",
    sorted(set(evolved) - set(names)),
)

t0 = time.time()
res = Scheduler(rtol=rtol, atol=atol).run(
    comp, t_span=(0.0, 14.0), macro_dt=14.0, save_dt=1.0 / 240.0
)
log.info("solve %.1f s, ok=%s", time.time() - t0, bool(np.all(res.ok)))
ts = np.asarray(res.ts)
ys = np.asarray(res.ys)[:, [index[n] for n in names]]
assert ts.shape == ts_ref.shape and np.allclose(ts, ts_ref, atol=1e-9), (
    ts.shape,
    ts_ref.shape,
)

start_gap = np.abs(ys[0] - ys_ref[0]) / np.maximum(np.abs(ys_ref[0]), 1e-30)
log.info(
    "largest relative gap at t=0: %.3g (%s)",
    start_gap.max(),
    names[int(start_gap.argmax())],
)

scale = np.abs(ys_ref).max(axis=0)
dev = np.abs(ys - ys_ref).max(axis=0)
ok = scale > 0
err = np.full(len(names), np.nan)
err[ok] = 100.0 * dev[ok] / scale[ok]
order = np.argsort(-np.nan_to_num(err))
for i in order[:10]:
    log.info(
        "%-28s %.6f %%  (max dev %.3g of %.3g)",
        names[i],
        err[i],
        dev[i],
        scale[i],
    )
log.info(
    "states with zero reference: %s; their max |dev|: %.3g",
    [names[i] for i in np.where(~ok)[0]],
    dev[~ok].max() if (~ok).any() else 0.0,
)
summary = dict(
    rtol=rtol,
    atol=atol,
    worst_pct=float(np.nanmax(err)),
    worst_state=names[int(np.nanargmax(err))],
    mean_pct=float(np.nanmean(err)),
    median_pct=float(np.nanmedian(err)),
    n_states=int(ok.sum()),
    per_state=dict(zip(names, map(float, err))),
)
log.info(
    "worst %.6f %% (%s), mean %.6f %%, median %.6f %%",
    summary["worst_pct"],
    summary["worst_state"],
    summary["mean_pct"],
    summary["median_pct"],
)
json.dump(summary, open(out_path, "w", encoding="utf-8"), indent=1)
