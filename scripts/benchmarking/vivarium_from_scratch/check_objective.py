"""The Vivarium objective at the published starting point and the published
fit, across exchange steps, beside the numbers the published fit's log
reports (starting loss 0.3063, best loss 0.142185, and its per-gene
predictions before fitting).

    python check_objective.py MODEL_DIR DATA.json REFINE [REFINE ...]

REFINE divides the base exchange step of 1/149 day (9.66 min).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import spec
from objective import GENES, Problem

START = [0.154821166783837, 0.0852182335681166, 0.8, 0.325724769122274]
PUBLISHED_FIT = [
    0.33598313722214035,
    0.13704977144306452,
    0.7154294366871213,
    0.274800791528702,
]
LOGGED_START = {  # per gene, day 7 and day 14, from the published fit's log
    "DDIS": [
        (0.8108, 0.2605),
        (1.2499, 1.4992),
        (0.0380, -0.0729),
        (0.3646, 0.0268),
        (0.2534, 0.0583),
        (-0.1752, -0.2581),
    ],
    "RAPA": [
        (0.3528, -0.4514),
        (0.9353, 0.9445),
        (-0.2551, -0.4038),
        (0.2523, -0.0613),
        (0.1817, -0.0287),
        (-0.4005, -0.4844),
    ],
}


def main(model_dir, data_json, *refines):
    assert list(spec.FIT) == [
        "sa_beta_gal_decay",
        "CDKN1A_transcr",
        "mdm2_degradation",
        "dna_repair",
    ]
    for refine in map(int, refines):
        prob = Problem(model_dir, data_json, refine)
        m = prob.step_minutes
        t0 = time.perf_counter()
        l0 = prob.loss(START)
        wall = time.perf_counter() - t0
        l1 = prob.loss(PUBLISHED_FIT)
        worst = 0.0
        for cond, logged in LOGGED_START.items():
            pred = prob.predict(START, cond)
            worst = max(worst, float(np.max(np.abs(pred - np.array(logged)))))
        print(
            f"step {m:5.2f} min: one evaluation {wall:5.2f} s | loss at "
            f"start {l0:.4f} (logged 0.3063) | loss at the published fit "
            f"{l1:.6f} (logged 0.142185) | largest gap to the 24 logged "
            f"starting predictions {worst:.4f} log2",
            flush=True,
        )
    pred = prob.predict(START, "DDIS")
    for g, row, lg in zip(GENES, pred, LOGGED_START["DDIS"]):
        print(
            f"   DDIS {g:7s} day 7 {row[0]:+.4f} (logged {lg[0]:+.4f})  "
            f"day 14 {row[1]:+.4f} (logged {lg[1]:+.4f})"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
