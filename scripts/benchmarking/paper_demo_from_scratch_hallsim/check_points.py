"""hallsim's objective at named parameter points, on a fresh problem.

python check_points.py GEO_DIR CALIBRATION.json OUT.json
"""

import json
import logging
import sys

import numpy as np

logging.basicConfig(level=logging.WARNING, stream=sys.stdout)

import calibrate as C  # noqa: E402

log = logging.getLogger("check_points")
log.setLevel(logging.INFO)
NAMES = (
    "sa_beta_gal_decay",
    "CDKN1A_transcr",
    "mdm2_degradation",
    "dna_repair",
)
fit = json.load(open(sys.argv[2], encoding="utf-8"))
POINTS = {
    "my Adam fit (best_params)": [fit["fitted"][n] for n in NAMES],
    "published hallsim fit": [
        0.33598313722214035,
        0.13704977144306452,
        0.7154294366871213,
        0.274800791528702,
    ],
    "Vivarium Nelder-Mead": [0.60222, 0.099806, 0.70155, 0.28793],
    "Vivarium L-BFGS-B": [0.59302, 0.095136, 0.9729, 0.27486],
}
prob = C.problem(sys.argv[1])
losses = np.asarray(fit["losses"])
log.info(
    "fit history: min loss %.6f at step %d, last %.6f, reported best %.6f",
    losses.min(),
    int(losses.argmin()) + 1,
    losses[-1],
    fit["loss_fit"],
)
out = {}
for label, theta in POINTS.items():
    values = dict(zip(NAMES, map(float, theta)))
    loss = float(prob.loss(values))
    data = float(prob.data_loss(values, C.FIT_ARMS))
    held = float(prob.data_loss(values, C.HELD_OUT))
    pred = np.asarray(prob.predicted(values, "DDIS", C.spec.QUERY_DAYS))
    out[label] = dict(theta=values, loss=loss, data=data, held_out=held)
    log.info(
        "%-28s loss %.6f (data %.6f, prior %.6f) held-out %.6f  HSPA1A d7 %+.4f",
        label,
        loss,
        data,
        loss - data,
        held,
        pred[-1, 0],
    )
json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), indent=1)
