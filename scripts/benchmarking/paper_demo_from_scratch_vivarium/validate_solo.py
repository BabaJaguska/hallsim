"""Each roadrunner-backed process alone in a process-bigraph composite,
against roadrunner driven directly over the same protocol.

    python validate_solo.py MODEL_DIR

Error per species: largest deviation over the shared times divided by that
species' largest value in the direct run.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import tellurium as te
from process_bigraph import Composite
from process_bigraph.emitter import emitter_from_wires, gather_emitter_results

import pbg_build as B
import spec

T_END = 14.0


def direct(model_dir, name, times, rtol, atol):
    """roadrunner by hand: one instance, stopped only where the protocol
    changes a parameter (the dose window's end, for dp14)."""
    rr = te.loadSBMLModel(f"{model_dir}/{name}.xml")
    rr.integrator.relative_tolerance = rtol
    rr.integrator.absolute_tolerance = atol
    for pid, val in spec.OVERRIDES[name].items():
        rr[pid] = val
    scale = spec.MODELS[name]["per_day"]
    ids = list(rr.getFloatingSpeciesIds())
    rr.timeCourseSelections = ["time"] + ids
    stops = [0.0, T_END]
    if name == "dp14":
        rr["Irradiation"] = 1.0
        stops = [0.0, spec.DOSE_WINDOW[1], T_END]
    rows = [np.array([rr[i] for i in ids])]
    seen = [0.0]
    for a, b in zip(stops[:-1], stops[1:]):
        seg = [t for t in times if a < t <= b + 1e-12]
        grid = [a * scale] + [t * scale for t in seg]
        res = rr.simulate(times=grid)
        rows.extend(np.asarray(res)[1:, 1:])
        seen.extend(seg)
        if name == "dp14" and b == spec.DOSE_WINDOW[1]:
            rr["Irradiation"] = 0.0
    return np.array(seen), ids, np.array(rows)


def in_composite(model_dir, name, h, rtol, atol):
    doc = B.document(
        model_dir, h, exposure=1.0, rtol=rtol, atol=atol, emit=False
    )
    keep = {name, f"{name}_drive"}
    if name == "dp14":
        keep |= {"irradiation_pulse", "rapamycin_drive"}
    doc = {k: v for k, v in doc.items() if k in keep}
    if name == "gz06":
        # alone, nothing drives alpha_x: hold the deposit's own value, at
        # which p53 oscillates, as the direct run does
        doc["gz06_drive"] = {"alpha_x": spec.ALPHA_X_DAMAGED}
    doc["emitter"] = emitter_from_wires(
        {"species": [f"{name}_species"], "time": ["global_time"]}
    )
    sim = Composite({"state": doc}, core=B.make_core())
    t0 = time.perf_counter()
    sim.run(T_END * B.CLOCK_PER_DAY)
    wall = time.perf_counter() - t0
    rows = gather_emitter_results(sim)[("emitter",)]
    ts = np.array([r["time"] for r in rows]) / B.CLOCK_PER_DAY
    return ts, rows, wall


def main(model_dir):
    print(
        f"{'model':5s} {'step':>7s} {'tolerance':>14s} {'vs direct at':>14s} "
        f"{'worst %':>10s} {'worst species':>18s} {'median %':>10s} "
        f"{'wall s':>7s}"
    )
    for name in ("dp14", "gz06", "p07"):
        for h_hours in (12.0, 0.5):
            h = h_hours * 60.0
            for rtol, atol in ((1e-6, 1e-9), (1e-10, 1e-13)):
                ts, rows, wall = in_composite(model_dir, name, h, rtol, atol)
                for ref_tol in ((rtol, atol), (1e-10, 1e-13)):
                    td, ids, yd = direct(model_dir, name, ts[1:], *ref_tol)
                    assert np.allclose(td, ts)
                    yc = np.array(
                        [[r["species"][i] for i in ids] for r in rows]
                    )
                    scale = np.max(np.abs(yd), axis=0)
                    live = scale > 0
                    err = np.max(np.abs(yc - yd), axis=0)[live] / scale[live]
                    worst = np.argmax(err)
                    print(
                        f"{name:5s} {h_hours:6.1f}h {rtol:6.0e}/{atol:6.0e} "
                        f"{ref_tol[0]:6.0e}/{ref_tol[1]:6.0e} "
                        f"{100 * err[worst]:10.2e} "
                        f"{np.array(ids)[live][worst]:>18s} "
                        f"{100 * np.median(err):10.2e} {wall:7.2f}"
                    )
                    if ref_tol == (1e-10, 1e-13) and (rtol, atol) == ref_tol:
                        break


if __name__ == "__main__":
    main(sys.argv[1])
