"""The fit through hallsim's CalibrationProblem: the specification's six
readouts, loss and priors, scored against GSE248823.

    python calibrate.py GEO_DIR OUT.json [STEPS]

STEPS = 0 evaluates the objective at the starting values and stops.
"""

import json
import logging
import sys
import time
import numpy as np

logging.basicConfig(level=logging.INFO, stream=sys.stdout)

import build as B  # noqa: E402
import prepare_data as D  # noqa: E402
from hallsim.calibration import (  # noqa: E402
    Arm,
    CalibrationProblem,
    Condition,
    FitParam,
)
from hallsim.gene_reporters import (  # noqa: E402
    Readout,
    zerophase_mean,
    zerophase_rms_raw,
)

spec = B.spec
log = logging.getLogger("calibrate")
SUMMARY = {"mean": zerophase_mean, "rms": zerophase_rms_raw}
FIT_ARMS, HELD_OUT = ["DDIS"], ["RAPA"]


def problem(geo_dir):
    composite = B.build()
    readouts = [
        Readout(
            path=f"{model}/{species}",
            key=gene,
            summary=SUMMARY[kind](tau),
            description="reporter correspondence stated by the specification",
        )
        for gene, (model, species, kind, tau) in spec.REPORTERS.items()
    ]
    conditions = {
        name: Condition(name, B.handles_for(name)) for name in spec.CONDITIONS
    }
    params = {
        name: FitParam(
            model,
            f"parameters.{sbml_name}",
            clamp=clamp,
            prior=centre,
            prior_sigma=spec.PRIOR_SIGMA_LOG10,
        )
        for name, (model, sbml_name, centre, clamp) in spec.FIT.items()
    }
    for name, (model, sbml_name, centre, _) in spec.FIT.items():
        log.info(
            "%s: composite holds %.10g, prior centre %.10g",
            name,
            float(composite.processes[model].parameters[sbml_name]),
            centre,
        )
    return CalibrationProblem(
        composite=composite,
        readouts=readouts,
        conditions=conditions,
        data=D.deltas(D.load(geo_dir)),
        arms={a: Arm(a, "t0") for a in FIT_ARMS + HELD_OUT},
        params=params,
        fit_arms=FIT_ARMS,
        held_out_arms=HELD_OUT,
        t_start=spec.FIT_T_START,
        t_end=spec.FIT_T_END,
        macro_dt=spec.FIT_T_END - spec.FIT_T_START,
        n_save=spec.FIT_N_SAVE,
        prior_weight=spec.PRIOR_WEIGHT,
        registry=B.registry(),
    )


def table(prob, values):
    out = {}
    for arm in FIT_ARMS + HELD_OUT:
        pred = np.asarray(prob.predicted(values, arm, spec.QUERY_DAYS))
        for j, day in enumerate(spec.QUERY_DAYS):
            for i, r in enumerate(prob.readouts):
                data = float(prob.data[arm][day][r.key])
                out[f"{arm}@{day:g}/{r.key}"] = (float(pred[i, j]), data)
                log.info(
                    "%-5s day %4.1f %-7s model %+.4f  data %+.4f",
                    arm,
                    day,
                    r.key,
                    pred[i, j],
                    data,
                )
    return out


if __name__ == "__main__":
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    prob = problem(sys.argv[1])
    start = prob.initial_params()
    log.info("start %s", {k: float(v) for k, v in start.items()})
    t0 = time.time()
    loss0 = float(prob.loss(start))
    data0 = float(prob.data_loss(start, FIT_ARMS))
    held0 = float(prob.data_loss(start, HELD_OUT))
    log.info(
        "loss at start %.6f (data %.6f, prior %.6f), held-out data term "
        "%.6f; %.1f s",
        loss0,
        data0,
        loss0 - data0,
        held0,
        time.time() - t0,
    )
    result = dict(
        start={k: float(v) for k, v in start.items()},
        loss_start=loss0,
        data_loss_start=data0,
        held_out_start=held0,
        predicted_start=table(prob, start),
    )
    json.dump(result, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
    if steps:
        t0 = time.time()
        history = prob.fit(steps=steps)
        wall = time.time() - t0
        best = {k: float(v) for k, v in history.best_params.items()}
        log.info("%s; fit call %.1f s", history, wall)
        log.info("best loss %.6f at %s", history.best_loss, best)
        data1 = float(prob.data_loss(history.best_params, FIT_ARMS))
        held1 = float(prob.data_loss(history.best_params, HELD_OUT))
        log.info(
            "at the fit: data %.6f, prior %.6f, held-out data term %.6f",
            data1,
            history.best_loss - data1,
            held1,
        )
        result.update(
            steps=steps,
            fit_wall_s=wall,
            loss_fit=float(history.best_loss),
            loss_last=float(history.losses[-1]),
            data_loss_fit=data1,
            held_out_fit=held1,
            fitted=best,
            losses=[float(v) for v in history.losses],
            settings=history.settings,
            predicted_fit=table(prob, history.best_params),
        )
        json.dump(result, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
        if history.identifiability is not None:
            log.info("identifiability: %s", history.identifiability)
