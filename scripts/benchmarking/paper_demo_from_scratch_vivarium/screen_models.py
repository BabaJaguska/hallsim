"""Stage: screen each downloaded model on its own, by hand.

    python screen_models.py MODEL_DIR

Neither engine screens a model, so this is libsbml plus roadrunner and
whatever the user thinks to ask: does it load, does it declare a time unit,
does a 14-day run stay finite and non-negative, does the answer move with
the tolerance, and is the declared start a rest state.
"""

import sys
from pathlib import Path

import libsbml
import numpy as np
import tellurium as te

DAYS = 14.0
GUESS_PER_DAY = {
    "BIOMD0000000582": 1.0,
    "BIOMD0000000157": 24.0,
    "BIOMD0000000105": 86400.0,
}


def declared_time_unit(model):
    for u in model.getListOfUnitDefinitions():
        if u.getId() == "time":
            unit = u.getUnit(0)
            return (
                f"{unit.getMultiplier():g} x "
                f"{libsbml.UnitKind_toString(unit.getKind())}"
            )
    return None


def run(path, horizon, rtol, atol, n=561):
    rr = te.loadSBMLModel(str(path))
    rr.integrator.relative_tolerance = rtol
    rr.integrator.absolute_tolerance = atol
    ids = list(rr.getFloatingSpeciesIds())
    rr.timeCourseSelections = ["time"] + ids
    y0 = np.array([rr[i] for i in ids])
    rates = np.asarray(rr.getRatesOfChange())
    res = np.asarray(rr.simulate(0, horizon, n))
    return ids, y0, rates, res[:, 1:]


def main(model_dir):
    for bm, per_day in GUESS_PER_DAY.items():
        path = Path(model_dir) / f"{bm}.xml"
        doc = libsbml.readSBML(str(path))
        model = doc.getModel()
        unit = declared_time_unit(model)
        horizon = DAYS * per_day
        print(f"== {bm}  {model.getName()[:60]}")
        print(
            f"   SBML L{doc.getLevel()}V{doc.getVersion()}, "
            f"{doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR)} read errors, "
            f"{model.getNumSpecies()} species, "
            f"{model.getNumReactions()} reactions, "
            f"{model.getNumRules()} rules, {model.getNumEvents()} events"
        )
        print(
            f"   time unit declared: {unit or 'NONE (seconds assumed here)'}"
        )
        zero = [
            p.getId()
            for p in model.getListOfParameters()
            if p.getValue() == 0.0
        ]
        print(f"   parameters set to zero: {zero or 'none'}")
        try:
            ids, y0, rates, tight = run(path, horizon, 1e-10, 1e-13)
        except Exception as exc:  # noqa: BLE001
            print(f"   FAILED to run: {exc}")
            continue
        scale = np.where(
            np.max(np.abs(tight), 0) > 0, np.max(np.abs(tight), 0), 1.0
        )
        print(
            f"   14-day run at 1e-10: finite {bool(np.isfinite(tight).all())}"
            f", most negative value {tight.min():.3g}, "
            f"largest value {tight.max():.4g}"
        )
        for rtol, atol in ((1e-4, 1e-7), (1e-6, 1e-9)):
            try:
                _, _, _, loose = run(path, horizon, rtol, atol)
                err = np.max(np.abs(loose - tight), 0) / scale
                print(
                    f"   at {rtol:g}/{atol:g}: finite "
                    f"{bool(np.isfinite(loose).all())}, worst species "
                    f"differs from the tight run by {100 * err.max():.3g} % "
                    f"({ids[int(err.argmax())]}), largest value "
                    f"{loose.max():.4g}"
                )
            except Exception as exc:  # noqa: BLE001
                print(f"   at {rtol:g}/{atol:g}: FAILED: {str(exc)[:120]}")
        live = np.abs(y0) > 0
        tau = np.min(
            np.abs(y0[live]) / np.maximum(np.abs(rates[live]), 1e-300)
        )
        resid = np.linalg.norm(rates) / max(np.linalg.norm(y0), 1e-300)
        fastest = np.array(ids)[live][
            int(
                np.argmin(
                    np.abs(y0[live]) / np.maximum(np.abs(rates[live]), 1e-300)
                )
            )
        ]
        print(
            f"   declared start: |f(y0)|/|y0| = {resid:.3g} per model time "
            f"unit; fastest species ({fastest}) changes by its own size in "
            f"{tau / per_day * 86400:.3g} s"
        )


if __name__ == "__main__":
    main(sys.argv[1])
