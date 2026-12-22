"""Error of each Vivarium run against a reference trajectory file.

    python convergence.py REFERENCE.npz SWEEP_DIR TAG OUT.csv [REF_KEY]

Per state: largest deviation over the shared saved times divided by that
state's largest reference value; reported as worst, mean and median over
states. p53 (gz06/x) period and peak-to-trough amplitude over days 7-14,
each extremum placed by a parabola through three saves.
"""

import csv
import sys
from pathlib import Path

import numpy as np

WINDOW = (7.0, 14.0)
P53 = "gz06/x"


def cycle_summary(ts, x):
    keep = (ts >= WINDOW[0]) & (ts <= WINDOW[1])
    t, y = ts[keep], x[keep]
    mid = y[1:-1]
    peaks = np.where((mid > y[:-2]) & (mid >= y[2:]))[0] + 1
    troughs = np.where((mid < y[:-2]) & (mid <= y[2:]))[0] + 1
    if len(peaks) < 3 or len(troughs) < 2:
        return float("nan"), float("nan"), len(peaks)

    def refine(i):
        a, b, c = y[i - 1], y[i], y[i + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c)
        return t[i] + shift * (t[1] - t[0]), b - 0.25 * (a - c) * shift

    pk = np.array([refine(i) for i in peaks])
    tr = np.array([refine(i) for i in troughs])
    return (
        24.0 * float(np.mean(np.diff(pk[:, 0]))),
        float(pk[:, 1].mean() - tr[:, 1].mean()),
        len(peaks),
    )


def main(reference, sweep_dir, tag, out_csv, ref_key="tight"):
    ref = np.load(reference, allow_pickle=False)
    names = [str(n) for n in ref["names"]]
    ts_ref, ys_ref = ref[f"ts_{ref_key}"], ref[f"ys_{ref_key}"]
    scale = np.max(np.abs(ys_ref), axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    p_ref, a_ref, _ = cycle_summary(ts_ref, ys_ref[:, names.index(P53)])
    print(
        f"reference ({ref_key}): p53 period {p_ref:.4f} h, "
        f"amplitude {a_ref:.5f}"
    )
    rows = []
    files = sorted(
        Path(sweep_dir).glob(f"step_*min_{tag}.npz"),
        key=lambda p: -float(p.name.split("_")[1][:-3]),
    )
    for f in files:
        run = np.load(f, allow_pickle=False)
        mine_names = [str(n) for n in run["names"]]
        missing = [n for n in names if n not in mine_names]
        assert not missing, missing
        cols = [mine_names.index(n) for n in names]
        ts, ys = run["ts"], run["ys"][:, cols]
        at = np.isin(np.round(ts_ref, 7), np.round(ts, 7))
        mine = np.isin(np.round(ts, 7), np.round(ts_ref[at], 7))
        assert at.sum() == mine.sum() == len(ts), (at.sum(), mine.sum())
        err = np.max(np.abs(ys[mine] - ys_ref[at]), axis=0) / scale
        period, amp, n_peaks = cycle_summary(ts, ys[:, names.index(P53)])
        step_min = float(f.name.split("_")[1][:-3])
        rows.append(
            dict(
                step_min=step_min,
                points_compared=int(at.sum()),
                worst_state_pct=100 * float(err.max()),
                worst_state=names[int(err.argmax())],
                mean_state_pct=100 * float(err.mean()),
                median_state_pct=100 * float(np.median(err)),
                p53_peaks_seen=n_peaks,
                p53_period_h=period,
                p53_period_dev_pct=100 * (period / p_ref - 1),
                p53_amplitude_dev_pct=100 * (amp / a_ref - 1),
            )
        )
        r = rows[-1]
        print(
            f"step {step_min:7.1f} min  points {r['points_compared']:5d}  "
            f"worst {r['worst_state_pct']:9.4f}% ({r['worst_state']})  "
            f"mean {r['mean_state_pct']:8.4f}%  "
            f"median {r['median_state_pct']:8.5f}%  "
            f"period {period:.4f} h ({r['p53_period_dev_pct']:+.3f}%)  "
            f"amplitude {r['p53_amplitude_dev_pct']:+.3f}%"
        )
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
