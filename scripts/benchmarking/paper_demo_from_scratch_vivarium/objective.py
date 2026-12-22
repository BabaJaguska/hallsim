"""The fit's objective, written out for the Vivarium composite.

Transcribed from the published fit's definition: each condition is run from
day -1 to day 14 and saved at 150 uniform times; each reporter's trajectory
is smoothed by a forward-backward exponential average on that grid (the
mean for four reporters, the root-mean-square for the two p53-axis ones);
the model's value is the log2 ratio of the smoothed reporter at day 7 or 14
to day 0; the data term is the mean squared difference from the measured
log2 fold change over the fit arm; the prior is log-normal.
"""

import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.stats import spearmanr

import pbg_build as B
import spec

SAVE_TIMES = np.linspace(spec.FIT_T_START, spec.FIT_T_END, spec.FIT_N_SAVE)
GENES = list(spec.REPORTERS)


def zerophase_ema(seq, a):
    n = len(seq)
    padded = np.concatenate([seq[1:][::-1], seq, seq[:-1][::-1]])

    def ema(s):
        return lfilter([1.0 - a], [1.0, -a], s, zi=[a * s[0]])[0]

    fwd = ema(padded)
    return ema(fwd[::-1])[::-1][n - 1 : 2 * n - 1]


def summaries(ts, traj, query):
    """One smoothed value per reporter per query time."""
    rows = []
    for gene, (model, species, kind, tau) in spec.REPORTERS.items():
        y = traj[f"{model}/{species}"]
        a = np.exp(-(ts[1] - ts[0]) / tau)
        if kind == "rms":
            sm = np.sqrt(np.clip(zerophase_ema(y**2, a), 0.0, None))
        else:
            sm = zerophase_ema(y, a)
        rows.append(np.interp(query, ts, sm))
    return np.array(rows)


# The run starts at day -1, saves 150 times 15/149 of a day apart, and the
# dose window opens at day 0 and closes at day 2. Vivarium returns values and
# applies a protocol change only where an exchange step ends, so the step has
# to divide all of those: 1/149 of a day (9.66 min) is the largest that does.
BASE_STEPS_PER_DAY = 149


class Problem:
    def __init__(self, model_dir, data_json, refine=1, rtol=1e-6, atol=1e-9):
        """``refine`` divides the base step: 1 is 9.66 min, 2 is 4.83 min."""
        self.model_dir, self.rtol, self.atol = model_dir, rtol, atol
        self.clock = float(BASE_STEPS_PER_DAY * refine)
        self.step_minutes = 1440.0 / self.clock
        data = json.loads(Path(data_json).read_text(encoding="utf-8"))[
            "log2_fold_change"
        ]
        self.data = {
            arm: np.array(
                [
                    [data[arm][str(d)][g] for d in spec.QUERY_DAYS]
                    for g in GENES
                ]
            )
            for arm in data
        }
        self.core = B.make_core()
        self.names = list(spec.FIT)
        self.n_eval = 0

    def predict(self, theta, condition):
        """(n_reporters, n_days) log2 fold change against the arm's day 0."""
        params = {
            (spec.FIT[n][0], spec.FIT[n][1]): float(v)
            for n, v in zip(self.names, theta)
        }
        ts, traj, _ = B.run(
            self.model_dir,
            1.0,
            spec.FIT_T_START,
            spec.FIT_T_END,
            save_times=SAVE_TIMES,
            clock_per_day=self.clock,
            core=self.core,
            params=params,
            rtol=self.rtol,
            atol=self.atol,
            **spec.CONDITIONS[condition],
        )
        assert len(ts) == spec.FIT_N_SAVE, len(ts)
        self.n_eval += 1
        at = summaries(ts, traj, np.array(spec.QUERY_DAYS))
        ref = summaries(ts, traj, np.array([0.0]))
        return np.log2(np.clip(at, 1e-12, None)) - np.log2(
            np.clip(ref, 1e-12, None)
        )

    def prior(self, theta):
        z = [
            (np.log10(max(v, 1e-30)) - np.log10(spec.FIT[n][2]))
            / spec.PRIOR_SIGMA_LOG10
            for n, v in zip(self.names, theta)
        ]
        return spec.PRIOR_WEIGHT * float(np.sum(np.square(z)))

    def data_loss(self, theta, condition="DDIS"):
        return float(
            np.mean(
                (self.predict(theta, condition) - self.data[condition]) ** 2
            )
        )

    def loss(self, theta):
        return self.data_loss(theta) + self.prior(theta)

    def scores(self, theta, condition):
        """Per day: mean |error|, sign agreement, Spearman rho."""
        pred, data = self.predict(theta, condition), self.data[condition]
        out = {}
        for j, day in enumerate(spec.QUERY_DAYS):
            p, d = pred[:, j], data[:, j]
            out[day] = dict(
                mean_abs_err=float(np.mean(np.abs(p - d))),
                sign_agreement=float(np.mean(np.sign(p) == np.sign(d))),
                spearman=float(spearmanr(p, d).statistic),
                predicted=dict(zip(GENES, map(float, p))),
            )
        return out
