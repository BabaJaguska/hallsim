"""Fit cost against the number of fitted parameters: the hallsim side.

The three-model demo fit, with its fitted set grown from the published four
by a rule. Every parameter of the three source SBML files that sits in a
kinetic law, is nonzero, and is not set by the protocol, the build or a
coupling edge is a candidate; the candidates are ranked by the size of the
data loss's gradient in the log of the parameter at the start, and a set of
n takes the published four and the first n - 4 of that ranking.

    python fit_scaling_hallsim.py select OUT_DIR
    python fit_scaling_hallsim.py start OUT_DIR
    python fit_scaling_hallsim.py time OUT_DIR [N ...]
    python fit_scaling_hallsim.py fit OUT_DIR N [reverse|forward] [STEPS]
    python fit_scaling_hallsim.py at OUT_DIR N VIVARIUM_FIT.json

``select`` writes ``parameter_sets.json``, which every other command here
and ``paper_demo_from_scratch_vivarium/fit_scaling_vivarium.py`` read.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "paper_demo_from_scratch_vivarium"))

import spec  # noqa: E402  (constants only: the Vivarium build's transcription)

from demos.models.multi_hallmark import (  # noqa: E402
    DP14_SBML_PATH,
    GZ06_SBML_PATH,
    PROCTOR07_SBML_PATH,
)
from demos.multi_hallmark_calibrate import (  # noqa: E402
    DEFAULT_FIT,
    build_problem,
)
from hallsim.calibration import FitParam  # noqa: E402
from hallsim.scheduler import Scheduler  # noqa: E402

log = logging.getLogger("fit_scaling")

SIZES = (4, 8, 16, 32, 64)
SBML_FILES = {
    "dp14": DP14_SBML_PATH,
    "gz06": GZ06_SBML_PATH,
    "p07": PROCTOR07_SBML_PATH,
}
# What an edge or the protocol drives, beside spec.OVERRIDES and spec.FIT.
DRIVEN = {
    ("dp14", spec.DP14_MTOR_PHOS_RATE_NAME),
    ("dp14", "Irradiation"),
    ("gz06", "alpha_x"),
    ("p07", "k1"),
}
BOUND_DECADES = 2.0
PERTURB = 1.1  # the agreement check's second point: every value x or / this
TIMED_CALLS = 5
PUBLISHED_STEPS = 150
PUBLISHED_LR = 0.005


def power() -> str:
    """The power source and the low-power-mode setting, as pmset gives
    them: every timing is stored beside the state it was measured in."""

    def pmset(*args):
        return subprocess.run(
            ["pmset", "-g", *args], capture_output=True, text=True
        ).stdout.splitlines()

    source = pmset("batt")
    low = [line.split() for line in pmset() if "lowpowermode" in line]
    return (
        (source[0].strip() if source else "unknown")
        + "; lowpowermode "
        + (low[0][-1] if low else "unknown")
    )


def note_power() -> str:
    state = power()
    log.info("power: %s", state)
    return state


def _names(ast, found: set) -> None:
    if ast is None:
        return
    if ast.isName():
        found.add(ast.getName())
    for i in range(ast.getNumChildren()):
        _names(ast.getChild(i), found)


def sbml_pool() -> tuple[list[dict], dict]:
    """The candidates, in file order, and how many each condition removed."""
    import libsbml

    published = {(m, sid) for m, sid, _, _ in spec.FIT.values()}
    overridden = {(m, k) for m, d in spec.OVERRIDES.items() for k in d}
    pool, dropped = [], {}

    def drop(reason):
        dropped[reason] = dropped.get(reason, 0) + 1

    for model, path in SBML_FILES.items():
        sbml = libsbml.readSBMLFromFile(str(path)).getModel()
        ruled = {r.getVariable() for r in sbml.getListOfRules()}
        in_laws: set = set()
        for reaction in sbml.getListOfReactions():
            law = reaction.getKineticLaw()
            _names(law.getMath() if law else None, in_laws)
        for p in sbml.getListOfParameters():
            key = (model, p.getId())
            if key in published:
                drop("one of the published four")
            elif key in overridden or key in DRIVEN:
                drop("set by the protocol, the build or an edge")
            elif p.getId() in ruled or not p.getConstant():
                drop("defined by a rule")
            elif p.getId() not in in_laws:
                drop("in no kinetic law")
            elif p.getValue() == 0.0:
                drop("zero at the start")
            else:
                pool.append(
                    dict(
                        name=f"{model}.{p.getId()}",
                        model=model,
                        sbml_id=p.getId(),
                        value=p.getValue(),
                    )
                )
    return pool, dropped


def _box(value: float) -> tuple[float, float]:
    return (value / 10.0**BOUND_DECADES, value * 10.0**BOUND_DECADES)


def problem_for(added: list[dict]):
    """The demo's problem with ``added`` joined to its published four."""
    demo = build_problem(fitted=DEFAULT_FIT)
    start = demo.initial_params()
    params = {
        name: (
            ref if ref.clamp else replace(ref, clamp=_box(float(start[name])))
        )
        for name, ref in demo.fittables.items()
    }
    for row in added:
        params[row["name"]] = FitParam(
            row["model"],
            f"parameters.{row['sbml_id']}",
            prior=row["value"],
            prior_sigma=spec.PRIOR_SIGMA_LOG10,
            clamp=_box(row["value"]),
        )
    return build_problem(composite=demo.composite, parameters=params)


def load_sets(out_dir: Path) -> dict:
    return json.loads(
        (out_dir / "parameter_sets.json").read_text(encoding="utf-8")
    )


def added_for(sets: dict, n: int) -> list[dict]:
    return sets["ranked"][: n - len(DEFAULT_FIT)]


def perturbed(params: dict) -> dict:
    """Every value moved by ``PERTURB``, up and down in turn."""
    return {
        k: v * (PERTURB if i % 2 == 0 else 1.0 / PERTURB)
        for i, (k, v) in enumerate(params.items())
    }


def as_floats(params: dict) -> dict:
    return {k: float(v) for k, v in params.items()}


def as_arrays(params: dict) -> dict:
    return {k: jnp.asarray(v) for k, v in params.items()}


# ── select ───────────────────────────────────────────────────────────────


def cmd_select(out_dir: Path) -> None:
    pool, dropped = sbml_pool()
    log.info("pool: %d candidates; removed: %s", len(pool), dropped)
    problem = problem_for(pool)
    start = problem.initial_params()
    off = [
        row["name"]
        for row in pool
        if not np.isclose(float(start[row["name"]]), row["value"], rtol=1e-12)
    ]
    if off:
        raise SystemExit(f"composite value differs from the SBML file: {off}")
    problem.warm_up(start)
    start_loss = float(problem.loss(start))  # eager: sizes the reverse pass
    names = list(start)

    def data_loss(log10_params):
        values = {k: 10.0 ** log10_params[k] for k in names}
        return problem.data_loss(values, problem.fit_arms)

    t0 = time.perf_counter()
    value, grad = jax.jit(jax.value_and_grad(data_loss))(
        {k: jnp.log10(v) for k, v in start.items()}
    )
    wall = time.perf_counter() - t0
    for row in pool:
        row["dloss_dlog10"] = float(grad[row["name"]])
    # Stable sort: equal gradients keep file order.
    ranked = sorted(pool, key=lambda row: -abs(row["dloss_dlog10"]))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    largest = len(DEFAULT_FIT) + len(ranked)
    sizes = sorted({min(n, largest) for n in SIZES})
    published = [
        dict(
            name=name,
            model=spec.FIT[name][0],
            sbml_id=spec.FIT[name][1],
            start=float(start[name]),
            prior=problem.fittables[name].prior,
            clamp=problem.fittables[name].clamp,
            dloss_dlog10=float(grad[name]),
        )
        for name in DEFAULT_FIT
    ]
    out = dict(
        rule=(
            "SBML global parameters of the three source files that are "
            "constant, defined by no rule, named in at least one kinetic "
            "law, nonzero, not one of the published four, and not set by "
            "the protocol, the build or an edge; ranked by |d(data loss)/"
            "d(log10 parameter)| at the start, ties in file order; a set of "
            "n is the published four plus the first n - 4"
        ),
        removed=dropped,
        pool_size=len(ranked),
        sizes=sizes,
        requested_sizes=list(SIZES),
        start_loss=start_loss,
        data_loss_at_start=float(value),
        gradient_wall_s_with_compile=wall,
        published=published,
        ranked=ranked,
    )
    (out_dir / "parameter_sets.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )
    log.info(
        "start loss %.6f, data loss %.6f; gradient over %d parameters in "
        "%.1f s with compilation; sizes %s",
        start_loss,
        float(value),
        len(names),
        wall,
        sizes,
    )
    for row in ranked:
        log.info(
            "  %2d  %-48s value %-12.6g dL/dlog10 %+.3e",
            row["rank"],
            row["name"],
            row["value"],
            row["dloss_dlog10"],
        )


# ── start ────────────────────────────────────────────────────────────────


def cmd_start(out_dir: Path) -> None:
    """The loss at the start and at one moved point, for every size."""
    sets = load_sets(out_dir)
    out = {}
    for n in sets["sizes"]:
        problem = problem_for(added_for(sets, n))
        start = problem.initial_params()
        moved = as_arrays(perturbed(as_floats(start)))
        problem.warm_up(start)
        out[n] = dict(
            names=list(start),
            start=as_floats(start),
            loss_start=float(problem.loss(start)),
            moved=as_floats(moved),
            loss_moved=float(problem.loss(moved)),
        )
        log.info(
            "n=%d  loss at start %.6f  at the moved point %.6f",
            n,
            out[n]["loss_start"],
            out[n]["loss_moved"],
        )
        (out_dir / "hallsim_start.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8"
        )


# ── time ─────────────────────────────────────────────────────────────────


class StepClock(logging.Handler):
    """Reads the clock at each of the fit's own per-step log lines."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.at: list[float] = []

    def emit(self, record):
        if record.getMessage().lstrip().startswith("["):
            self.at.append(time.perf_counter())


def timed_fit(problem, **fit_kwargs):
    """``problem.fit`` with the wall time of each step. The first step
    carries tracing and compilation."""
    clock = StepClock()
    logger = logging.getLogger("hallsim.calibration")
    logger.addHandler(clock)
    t0 = time.perf_counter()
    try:
        history = problem.fit(**fit_kwargs)
    finally:
        logger.removeHandler(clock)
    call = time.perf_counter() - t0
    later = np.diff(clock.at)
    first = history.wall_time_s - float(later.sum())
    return history, dict(
        call_s=call,
        loop_s=history.wall_time_s,
        first_step_s=first,
        later_steps_s=later.tolist(),
    )


def cmd_time(out_dir: Path, sizes: list[int]) -> None:
    note_power()
    sets = load_sets(out_dir)
    path = out_dir / "hallsim_timing.json"
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for n in sizes or sets["sizes"]:
        problem = problem_for(added_for(sets, n))
        start = problem.initial_params()
        problem.warm_up(start)
        row = dict(n=n, power_start=power())

        t0 = time.perf_counter()
        row["loss_start"] = float(problem.loss(start))
        row["loss_untraced_first_s"] = time.perf_counter() - t0

        compiled = jax.jit(problem.loss)
        calls = []
        for _ in range(TIMED_CALLS + 1):
            t0 = time.perf_counter()
            value = float(compiled(start))
            calls.append(time.perf_counter() - t0)
        row["loss_compiled"] = value
        row["loss_first_s"] = calls[0]
        row["loss_calls_s"] = calls[1:]
        row["loss_s"] = float(np.median(calls[1:]))
        row["loss_compile_s"] = calls[0] - row["loss_s"]
        log.info(
            "n=%d loss %.6f: %.3f s (median of %d), compile %.1f s",
            n,
            value,
            row["loss_s"],
            TIMED_CALLS,
            row["loss_compile_s"],
        )

        for mode in ("reverse", "forward"):
            # Two steps beyond the timed five: the first compiles, and the
            # second is kept apart in case it compiles again.
            history, t = timed_fit(
                problem,
                steps=TIMED_CALLS + 2,
                mode=mode,
                learning_rate=0.0,
                identifiability=False,
                allow_unidentifiable=True,
                verbose=True,
            )
            steps = t["later_steps_s"]
            median = float(np.median(steps[-TIMED_CALLS:]))
            row[mode] = dict(
                **t,
                step_s=median,
                compile_s=t["first_step_s"]
                - median
                + max(0.0, steps[0] - median),
                losses=history.losses,
                grad_norm=history.grad_norms[0],
            )
            log.info(
                "n=%d %s: one loss-and-gradient step %.3f s (median of %d: "
                "%s), first step %.1f s, second %.3f s, loss %.6f, |grad| "
                "%.4g",
                n,
                mode,
                median,
                TIMED_CALLS,
                " ".join(f"{s:.3f}" for s in steps[-TIMED_CALLS:]),
                t["first_step_s"],
                steps[0],
                history.losses[-1],
                history.grad_norms[0],
            )
        row["power_end"] = note_power()
        out[str(n)] = row
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")


# ── fit ──────────────────────────────────────────────────────────────────


def cmd_fit(
    out_dir: Path, n: int, mode: str = "reverse", steps: str | None = None
) -> None:
    """The demo's fit settings on a set of ``n``; ``steps`` replaces the
    demo's step budget, and the learning rate decays over that many."""
    import optax

    note_power()
    sets = load_sets(out_dir)
    problem = problem_for(added_for(sets, n))
    start = problem.initial_params()
    budget = int(steps) if steps else PUBLISHED_STEPS
    tag = f"hallsim_fit_n{n}_{mode}" + (f"_{budget}steps" if steps else "")
    settings = dict(
        steps=budget,
        mode=mode,
        learning_rate=optax.cosine_decay_schedule(
            PUBLISHED_LR, decay_steps=budget
        ),
        grad_clip=None,
        reduce_on_plateau=False,
        plateau_patience=8,
        early_stop_patience=12,
        early_stop_tol=1e-3,
        verbose=True,
        checkpoint_path=out_dir / f"{tag}.npz",
    )
    refused = None
    power_start = power()
    try:
        history, t = timed_fit(problem, **settings)
    except ValueError as error:
        refused = str(error).splitlines()[0]
        log.info("the fit's identifiability gate refused: %s", refused)
        history, t = timed_fit(problem, allow_unidentifiable=True, **settings)
    best = history.best_params
    out = dict(
        n=n,
        mode=mode,
        refused_without_allow_unidentifiable=refused,
        power_start=power_start,
        power_end=power(),
        **t,
        steps_run=len(history.losses),
        stopped_epoch=history.stopped_epoch,
        loss_start=history.losses[0],
        loss=history.best_loss,
        loss_recomputed=float(problem.loss(best)),
        data_loss=float(problem.data_loss(best, problem.fit_arms)),
        losses=history.losses,
        grad_norms=history.grad_norms,
        start=as_floats(start),
        fitted=as_floats(best),
    )
    (out_dir / f"{tag}.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )
    later = np.asarray(t["later_steps_s"])
    log.info(
        "n=%d %s: %d steps, fit loop %.1f s (whole call %.1f s; first step "
        "%.1f s, later steps median %.3f s), loss %.6f -> %.6f",
        n,
        mode,
        out["steps_run"],
        t["loop_s"],
        t["call_s"],
        t["first_step_s"],
        float(np.median(later)),
        out["loss_start"],
        out["loss"],
    )


# ── at ───────────────────────────────────────────────────────────────────


def cmd_at(out_dir: Path, n: int, fit_json: str) -> None:
    """hallsim's loss at a point fitted elsewhere: as the demo solves it,
    and as one group at 1e-10/1e-13."""
    sets = load_sets(out_dir)
    problem = problem_for(added_for(sets, n))
    start = problem.initial_params()
    elsewhere = json.loads(Path(fit_json).read_text(encoding="utf-8"))
    point = as_arrays({k: elsewhere["fitted"][k] for k in start})
    out = dict(n=n, source=fit_json, loss_there=elsewhere["loss"])
    everything = list(problem.composite.continuous_processes())
    for tag in ("as_fitted", "one_group_tight"):
        if tag == "one_group_tight":
            problem._scheduler = Scheduler(
                groups={"all": everything}, rtol=1e-10, atol=1e-13
            )
        out[tag] = dict(
            loss_start=float(problem.loss(start)),
            loss=float(problem.loss(point)),
            data_loss=float(problem.data_loss(point, problem.fit_arms)),
        )
        log.info(
            "n=%d %s: hallsim loss at the Vivarium-fitted point %.6f (data "
            "%.6f); there %.6f; at the start %.6f",
            n,
            tag,
            out[tag]["loss"],
            out[tag]["data_loss"],
            out["loss_there"],
            out[tag]["loss_start"],
        )
    (out_dir / f"hallsim_at_vivarium_fit_n{n}.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )


def main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    log.setLevel(logging.INFO)
    logging.getLogger("hallsim.calibration").setLevel(logging.INFO)
    command, out_dir, *rest = sys.argv[1:]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if command == "select":
        cmd_select(out_dir)
    elif command == "start":
        cmd_start(out_dir)
    elif command == "time":
        cmd_time(out_dir, [int(n) for n in rest])
    elif command == "fit":
        cmd_fit(out_dir, int(rest[0]), *rest[1:])
    elif command == "at":
        cmd_at(out_dir, int(rest[0]), rest[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
