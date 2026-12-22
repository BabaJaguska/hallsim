"""The coupled composite at a list of exchange steps.

    python sweep.py MODEL_DIR CONDITION.json OUT_DIR RTOL ATOL REPEATS MIN [MIN ...]

Writes one .npz per step (times, state names, values at every exchange
step or every six minutes, whichever is coarser) and timings.csv.
"""

import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import pbg_build as B

T0, T1 = 0.0, 14.0
SAVE_MIN = 6.0


def power():
    out = subprocess.run(
        ["pmset", "-g", "batt"], capture_output=True, text=True
    ).stdout
    return out.splitlines()[0].strip() if out else "unknown"


def main(model_dir, condition, out_dir, rtol, atol, repeats, minutes):
    cond = json.loads(Path(condition).read_text(encoding="utf-8"))
    params = {tuple(k.split(".", 1)): v for k, v in cond["params"].items()}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"rtol{rtol:.0e}"
    rows = []
    print("power at start:", power(), flush=True)
    for m in minutes:
        walls, inside, framework, builds = [], [], [], []
        for _ in range(repeats):
            core = B.make_core()
            t0 = time.perf_counter()
            sim = B.Composite(
                {
                    "state": B.document(
                        model_dir,
                        m,
                        exposure=cond["exposure"],
                        rapa=cond["rapa"],
                        params=params,
                        rtol=rtol,
                        atol=atol,
                    )
                },
                core=core,
            )
            builds.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            sim.run((T1 - T0) * B.CLOCK_PER_DAY)
            walls.append(time.perf_counter() - t0)
            inside.append(getattr(sim, "process_update_time", float("nan")))
            framework.append(getattr(sim, "framework_time", float("nan")))
        rec = B.gather_emitter_results(sim)[("emitter",)]
        ts = np.array([r["time"] for r in rec]) / B.CLOCK_PER_DAY
        every = max(1, int(round(SAVE_MIN / m)))
        keep = slice(None, None, every)
        names, cols = [], []
        for model in ("dp14", "gz06", "p07"):
            for sid in rec[0][model]:
                names.append(f"{model}/{sid}")
                cols.append(np.array([r[model][sid] for r in rec])[keep])
        np.savez(
            out_dir / f"step_{m:g}min_{tag}.npz",
            ts=ts[keep],
            names=np.array(names),
            ys=np.array(cols).T,
        )
        row = dict(
            step_min=m,
            rtol=rtol,
            atol=atol,
            ticks=len(ts) - 1,
            repeats=repeats,
            run_s=statistics.median(walls),
            build_s=statistics.median(builds),
            inside_processes_s=statistics.median(inside),
            framework_s=statistics.median(framework),
        )
        rows.append(row)
        print(row, flush=True)
    print("power at end:", power(), flush=True)
    with open(
        out_dir / f"timings_{tag}.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    a = sys.argv
    main(
        a[1],
        a[2],
        a[3],
        float(a[4]),
        float(a[5]),
        int(a[6]),
        [float(x) for x in a[7:]],
    )
