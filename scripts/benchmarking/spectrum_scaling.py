"""How accurate a model's slow eigenvalues are, solved as the framework
solves them and solved after rescaling every state to its own size.

For each model and each of two states (the start, and the state after a
run, polished to a rest state where Newton finds one) the Jacobian is
projected onto the leaf its conservation laws leave, and three things are
compared with the eigenvalues of that same projected matrix computed in
60-digit arithmetic:

    plain    numpy's eigenvalue solve of the projected matrix, in the order
             `hallsim.bifurcation.spectrum` uses and in random other orders
    scaled   the same solve after the similarity J_ij * w_j / w_i, with w
             the size of each state (two choices of floor for a state at 0)

and, for the eigenvalue nearest zero, two condition numbers. The normwise
one, |left||right| / |left . right|, is how far an error the size of the
whole matrix's rounding moves it, which is all a standard solve promises.
The componentwise one, |left|.|M|.|right| / (|left . right| |eigenvalue|),
is how far it moves when every entry is wrong by one part in 1e16 of
itself, which is how well the entries determine it at all.  An eigenvalue
with a small componentwise and a large normwise condition number is known
to the model and lost by the solve; one with both large is not determined
by a double-precision Jacobian.  The last column times the same solve in
34 digits, the cost of not losing it.

    python scripts/benchmarking/spectrum_scaling.py MODEL [MODEL ...]

MODEL is an SBML path or a BioModels id.  `--t-end` is the run length in
the model's own time unit, `--orders` the number of random orders.
"""

import argparse
import json
import logging
import pathlib
import time

import jax.numpy as jnp
import mpmath as mp
import numpy as np

logging.basicConfig(level=logging.ERROR)

from hallsim import bifurcation as B  # noqa: E402
from hallsim.composite import single_process_composite  # noqa: E402
from hallsim.sbml_import import process_from_sbml  # noqa: E402
from hallsim.scheduler import Scheduler  # noqa: E402
from hallsim.steady_state import conservation_laws  # noqa: E402

mp.mp.dps = 60
RTOL, ATOL = 1e-6, 1e-9
FLOORS = {"size": None, "size+atol/rtol": ATOL / RTOL}


def leaf(laws, n):
    """Orthonormal basis of the directions no conservation law pins."""
    if not laws.size:
        return np.eye(n)
    return np.linalg.svd(laws)[2][len(laws) :].T


def weights(y, floor):
    size = np.abs(np.asarray(y, float))
    return np.where(size > 0, size, 1.0) if floor is None else size + floor


def projected(jac, laws, w):
    """The Jacobian in states divided by ``w``, on its leaf."""
    scaled = jac * w[None, :] / w[:, None]
    basis = leaf(laws * w[None, :] if laws.size else laws, len(w))
    return basis, scaled


def reference(basis, scaled):
    """Eigenvalues of ``basis.T @ scaled @ basis`` in 60 digits, with the
    normwise and the componentwise condition number of each."""
    v = mp.matrix(basis.tolist())
    m = v.T * mp.matrix(scaled.tolist()) * v
    vals, left, right = mp.eig(m, left=True, right=True)
    n = len(vals)
    size = [[abs(m[j, k]) for k in range(n)] for j in range(n)]
    normwise, componentwise = [], []
    for i in range(n):
        row = [left[i, j] for j in range(n)]
        col = [right[j, i] for j in range(n)]
        dot = abs(mp.fsum(a * b for a, b in zip(row, col)))
        norms = mp.norm(mp.matrix(row)) * mp.norm(mp.matrix(col))
        spread = mp.fsum(
            abs(row[j]) * size[j][k] * abs(col[k])
            for j in range(n)
            for k in range(n)
        )
        lam = abs(vals[i])
        normwise.append(float(norms / dot) if dot else float("inf"))
        componentwise.append(
            float(spread / (dot * lam)) if dot and lam else float("inf")
        )
    return (
        np.array([complex(x) for x in vals]),
        np.array(normwise),
        np.array(componentwise),
    )


def seconds_in_34_digits(matrix):
    """Wall time of the eigenvalues alone at quadruple precision."""
    t0 = time.time()
    with mp.workdps(34):
        mp.eig(mp.matrix(matrix.tolist()), left=False, right=False)
    return time.time() - t0


def worst_error(matrix, ref, target, orders, rng):
    """Largest relative error of ``ref[target]`` over ``orders`` random
    orders of the coordinates, and in how many of them the computed
    eigenvalue nearest it has the other sign."""
    n = len(matrix)
    worst, wrong_sign = 0.0, 0
    for k in range(orders):
        p = np.arange(n) if k == 0 else rng.permutation(n)
        ev = np.linalg.eigvals(matrix[np.ix_(p, p)])
        gap = np.abs(ev - ref[target])
        worst = max(worst, gap.min() / abs(ref[target]))
        wrong_sign += bool(ev[gap.argmin()].real * ref[target].real < 0)
    return float(worst), wrong_sign


def states_of(comp, f, keys, t_end):
    y0 = np.asarray(comp.initial_state_vec(keys), float)
    yield "start", y0
    res = Scheduler(progress=False, throw=False).run(
        comp,
        t_span=(0.0, t_end),
        macro_dt=t_end,
        save_dt=t_end,
        antialias=False,
    )
    end = np.asarray(res.ys)[-1]
    if not (bool(np.asarray(res.ok).all()) and np.isfinite(end).all()):
        return
    laws = conservation_laws(comp, jnp.asarray(end))
    rest = B.equilibrium(f, end, laws=laws)
    if rest is not None and np.isfinite(rest).all():
        yield "rest", np.asarray(rest, float)
    else:
        yield f"t={t_end:g}", end


def measure(name, comp, t_end, orders, rng):
    f, keys = B.field_from_composite(comp)
    rows = []
    for label, y in states_of(comp, f, keys, t_end):
        t0 = time.time()
        laws = np.asarray(conservation_laws(comp, jnp.asarray(y)), float)
        jac = np.asarray(B.jacobian(f, y), float)
        if not np.isfinite(jac).all():
            continue
        ones = np.ones(len(y))
        basis, plain = projected(jac, laws, ones)
        ref, cond, cond_entries = reference(basis, plain)
        live = np.abs(ref) > 1e-13 * np.abs(ref).max()
        if not live.any():
            continue
        target = int(np.flatnonzero(live)[np.abs(ref[live]).argmin()])
        nonzero = np.abs(jac[jac != 0])
        row = dict(
            model=name,
            state=label,
            n_leaf=int(len(ref)),
            n_laws=int(len(laws)),
            not_resolved=int((~live).sum()),
            entry_decades=float(np.log10(nonzero.max() / nonzero.min())),
            rate_decades=float(
                np.log10(np.abs(ref[live]).max() / abs(ref[target]))
            ),
            slowest=[float(ref[target].real), float(ref[target].imag)],
        )
        m_plain = basis.T @ plain @ basis
        err, bad = worst_error(m_plain, ref, target, orders, rng)
        first = np.abs(np.linalg.eigvals(m_plain) - ref[target]).min() / abs(
            ref[target]
        )
        row["plain"] = dict(
            condition=float(cond[target]),
            componentwise=float(cond_entries[target]),
            framework_order=float(first),
            worst=err,
            wrong_sign=bad,
        )
        row["seconds_34_digits"] = seconds_in_34_digits(m_plain)
        for tag, floor in FLOORS.items():
            w = weights(y, floor)
            b_s, j_s = projected(jac, laws, w)
            vals_s, cond_s, _ = reference(b_s, j_s)
            m_s = b_s.T @ j_s @ b_s
            # the similarity leaves the eigenvalues as they were, so the
            # unscaled reference is what both forms are measured against
            err_s, bad_s = worst_error(m_s, ref, target, orders, rng)
            near = int(np.abs(vals_s - ref[target]).argmin())
            row[tag] = dict(
                condition=float(cond_s[near]), worst=err_s, wrong_sign=bad_s
            )
        row["seconds"] = time.time() - t0
        rows.append(row)
        s = row["size+atol/rtol"]
        z = row["size"]
        p = row["plain"]
        print(
            f"{name} | {label} | {row['n_leaf']} | "
            f"{row['entry_decades']:.0f} | {row['rate_decades']:.1f} | "
            f"{ref[target].real:+.3e} | {p['componentwise']:.1e} | "
            f"{p['condition']:.1e} | "
            f"{p['framework_order']:.1e} | {p['worst']:.1e} | "
            f"{p['wrong_sign']} | {z['condition']:.1e} | {z['worst']:.1e} | "
            f"{z['wrong_sign']} | {s['condition']:.1e} | {s['worst']:.1e} | "
            f"{s['wrong_sign']} | {row['seconds_34_digits']:.2f}",
            flush=True,
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("models", nargs="+")
    ap.add_argument("--t-end", type=float, default=100.0)
    ap.add_argument("--orders", type=int, default=200)
    ap.add_argument("--max-states", type=int, default=120)
    ap.add_argument("--out", default="outputs/spectrum_scaling/results.json")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    print(
        "model | state | leaf dim | decades spanned by Jacobian entries | "
        "decades between fastest and slowest rate | slowest eigenvalue "
        "(real part) | componentwise condition | PLAIN normwise condition | "
        "relative error in the framework's order | worst over orders | "
        "orders with the wrong sign | SCALED BY SIZE condition | worst | "
        "wrong sign | SCALED BY SIZE + ATOL/RTOL condition | worst | wrong "
        "sign | seconds for the solve in 34 digits",
        flush=True,
    )
    rows = []
    for model in args.models:
        path = pathlib.Path(model)
        name = path.parent.name + "/" + path.stem if path.exists() else model
        try:
            comp = single_process_composite(
                process_from_sbml(str(model), name="m").without_events()
            )
            if len(comp.store_keys()) > args.max_states:
                print(f"{name} | skipped: {len(comp.store_keys())} states")
                continue
            rows += measure(name, comp, args.t_end, args.orders, rng)
        except Exception as exc:  # noqa: BLE001 - one model, not the run
            print(
                f"{name} | skipped: {type(exc).__name__}: {str(exc)[:120]}",
                flush=True,
            )
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
