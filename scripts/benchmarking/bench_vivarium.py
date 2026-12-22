"""The multi-hallmark composite in vivarium-core beside the Scheduler: the
same right-hand sides, coupled the way each framework couples them.

Not a test and not a dependency of anything: run by hand, with vivarium-core
installed by hand (``pip install vivarium-core``). Each imported model
becomes one Vivarium process that integrates its own states over its
timestep with scipy, reading its inputs once at the start of the step; the
flux edge becomes a process adding ``rate * timestep``; every algebraic edge
and both dosing sources become Vivarium steps that set a shared variable;
Vivarium's own ``Clock`` carries time. Each right-hand side is the hallsim
process's own ``derivative``, compiled, so the only thing that differs
between the two frameworks is the orchestration. The reference every error
is measured against is the Scheduler's one-group solve at tight tolerance.

    python scripts/benchmarking/bench_vivarium.py pieces     # the licence: same maths
    python scripts/benchmarking/bench_vivarium.py compare    # error, oscillation, time
    python scripts/benchmarking/bench_vivarium.py gradient   # d readout / d parameter
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import odeint, solve_ivp  # noqa: E402
from vivarium.core.engine import Engine  # noqa: E402
from vivarium.core.process import Process as VivariumProcess  # noqa: E402
from vivarium.core.process import Step as VivariumStep  # noqa: E402
from vivarium.processes.clock import Clock  # noqa: E402

from demos.models.hallmarks import HALLMARK_REGISTRY  # noqa: E402
from demos.models.multi_hallmark import (
    build_multi_hallmark_composite,
)  # noqa: E402
from hallsim.composite import Composite, single_process_composite  # noqa: E402
from hallsim.config import DEFAULT_ATOL, DEFAULT_RTOL  # noqa: E402
from hallsim.handles import with_handles  # noqa: E402
from hallsim.process import PortRole  # noqa: E402
from hallsim.scheduler import Scheduler  # noqa: E402

FIT = (
    ROOT / "outputs/multi_hallmark_calibrate/2026-12-09_17-00-19/summary.json"
)
T_END = 14.0
# One Vivarium time unit is six minutes, so every timestep below is a whole
# number of units and Vivarium's clock stays exact.
UNIT = 1.0 / 240.0
STEPS = {"12 h": 120, "6 h": 60, "4 h": 40, "2 h": 20, "1 h": 10, "30 min": 5}
WINDOW = (7.0, 14.0)
P53 = "gz06/x"
TIME = "global_time"
TIME_SCHEMA = {"_default": 0.0, "_updater": "accumulate"}

# Vivarium deep-merges a process's parameters, so a process is handed the
# key of its entry here and never the compiled functions themselves.
SPECS: dict[str, "Spec"] = {}


# ── the hallsim side ─────────────────────────────────────────────────────
def calibrated_composite(overrides: dict | None = None) -> Composite:
    """The demo composite under etoposide at the fitted parameters."""
    summary = json.load(open(FIT, encoding="utf-8"))
    fitted = {
        f"{p['process_name']}.{p['field']}": summary["fitted_params"][name]
        for name, p in summary["params"].items()
    }
    fitted.update(overrides or {})
    return with_handles(
        build_multi_hallmark_composite(validate=False),
        {"Genomic Instability": 1.0},
        registry=HALLMARK_REGISTRY,
    ).with_params(fitted)


def scheduler_run(comp, macro_dt=0.5, repeats=0, **kw):
    """``(ts, ys, ok, warm_seconds)`` over every store path, saved every
    UNIT. ``repeats`` warm calls are timed after one that compiles."""
    sched = Scheduler(**kw)

    def once():
        res = sched.run(
            comp, t_span=(0.0, T_END), macro_dt=macro_dt, save_dt=UNIT
        )
        jax.block_until_ready(res.ys)
        return res

    res = once()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = once()
        times.append(time.perf_counter() - t0)
    warm = statistics.median(times) if times else float("nan")
    return np.asarray(res.ts), np.asarray(res.ys), bool(np.all(res.ok)), warm


# ── one hallsim process, as what a Vivarium process needs of it ──────────
@dataclass
class Spec:
    name: str
    kind: str  # "model", "flux" or "assign"
    evolved: list[str]
    inputs: list[str]
    outputs: list[str]
    paths: dict[str, str]
    schema: dict[str, dict]
    rhs: object = None
    jac: object = None
    assign: object = None
    stats: dict = field(default_factory=dict)

    def reset(self):
        self.stats = dict(calls=0, nfev=0, njev=0, seconds=0.0)


def _ports(proc, role):
    return [p for p, s in proc.ports_schema().items() if s.role is role]


def make_spec(name, proc, wiring, kind, schema, warm=True) -> Spec:
    evolved = _ports(proc, PortRole.EVOLVED) if kind != "assign" else []
    inputs = [p for p in _ports(proc, PortRole.INPUT) if len(wiring[p]) == 1]
    outputs = _ports(proc, PortRole.ASSIGNED) if kind == "assign" else []
    paths = {p: wiring[p][0] for p in evolved + inputs + outputs}

    def state_of(y, u):
        state = {p: y[k] for k, p in enumerate(evolved)}
        state.update({p: u[k] for k, p in enumerate(inputs)})
        return state

    def rhs(t, y, u):
        d = proc.derivative(t, state_of(y, u))
        return jnp.stack([jnp.asarray(d[p], dtype=float) for p in evolved])

    def assign(t, u):
        a = proc.assign(t, state_of((), u))
        return jnp.stack([jnp.asarray(a[p], dtype=float) for p in outputs])

    spec = Spec(name, kind, evolved, inputs, outputs, paths, schema)
    if evolved:
        spec.rhs = jax.jit(rhs)
        spec.jac = jax.jit(jax.jacfwd(rhs, argnums=1))
    if outputs:
        spec.assign = jax.jit(assign)
    spec.reset()
    return _warmed(spec) if warm else spec


def _warmed(spec: Spec) -> Spec:
    """Compile now, so no timed run pays for it."""
    y = np.array(
        [spec.schema[spec.paths[p]]["_default"] for p in spec.evolved]
    )
    u = np.array([spec.schema[spec.paths[p]]["_default"] for p in spec.inputs])
    if spec.rhs is not None:
        np.asarray(spec.rhs(0.0, y, u))
        np.asarray(spec.jac(0.0, y, u))
    if spec.assign is not None:
        np.asarray(spec.assign(0.0, u))
    spec.reset()
    return spec


def make_block(name, comp, members, keys, schema) -> Spec:
    """Several hallsim processes merged by hand into one model with one
    right-hand side: what a Vivarium user writes to keep a feedback loop
    inside a single process."""
    rhs_full, rhs_keys = comp.build_rhs(members)
    assert list(rhs_keys) == list(keys)
    idx = np.asarray(comp.evolved_indices(members))
    base = jnp.asarray(comp.initial)
    paths = [keys[i] for i in idx]

    def rhs(t, y, u):
        return rhs_full(t, base.at[idx].set(y))[idx]

    spec = Spec(name, "model", paths, [], [], {k: k for k in paths}, schema)
    spec.rhs = jax.jit(rhs)
    spec.jac = jax.jit(jax.jacfwd(rhs, argnums=1))
    return _warmed(spec)


class Build:
    """A hallsim composite taken apart into the pieces Vivarium runs."""

    def __init__(self, comp: Composite, tag: str, merge=(), warm=True):
        self.comp, self.tag = comp, tag
        self.keys = list(comp.store_keys())
        self.own = np.asarray(comp.evolved_indices())
        self.evolved_keys = [self.keys[i] for i in self.own]
        init = {k: float(v) for k, v in comp.initial_state().items()}
        evolved = set(self.evolved_keys)
        self.schema = {
            k: {
                "_default": v,
                "_updater": "accumulate" if k in evolved else "set",
                "_emit": k in evolved,
            }
            for k, v in init.items()
        }
        self.init = init
        read = {
            path
            for name, proc in comp.processes.items()
            for p in _ports(proc, PortRole.INPUT)
            for path in comp.topology[name][p]
        }
        self.specs: dict[str, Spec] = {}
        self.dropped: list[str] = []
        if merge:
            spec = make_block(
                "block", comp, list(merge), self.keys, self.schema
            )
            self.specs["block"] = spec
            SPECS[f"{tag}:block"] = spec
        for name, proc in comp.processes.items():
            if name in merge:
                continue
            wiring = comp.topology[name]
            has_states = bool(_ports(proc, PortRole.EVOLVED))
            if hasattr(proc, "native_time_seconds"):
                kind = "model"
            elif has_states:
                kind = "flux"
            elif any(
                wiring[p][0] in read for p in _ports(proc, PortRole.ASSIGNED)
            ):
                kind = "assign"
            else:
                # An observer nothing reads: it feeds no dynamics.
                self.dropped.append(name)
                continue
            spec = make_spec(name, proc, wiring, kind, self.schema, warm)
            self.specs[name] = spec
            SPECS[f"{tag}:{name}"] = spec

    def reset(self):
        for spec in self.specs.values():
            spec.reset()

    # the pieces summed back into one derivative, for the licence check
    def summed_rhs(self, t, y_full):
        state = dict(zip(self.keys, np.asarray(y_full, dtype=float)))
        for spec in self.specs.values():
            if spec.kind == "assign":
                u = np.array([state[spec.paths[p]] for p in spec.inputs])
                out = np.asarray(spec.assign(t, u))
                state.update(
                    {spec.paths[p]: out[k] for k, p in enumerate(spec.outputs)}
                )
        total = dict.fromkeys(self.evolved_keys, 0.0)
        for spec in self.specs.values():
            if spec.kind == "assign":
                continue
            y = np.array([state[spec.paths[p]] for p in spec.evolved])
            u = np.array([state[spec.paths[p]] for p in spec.inputs])
            d = np.asarray(spec.rhs(t, y, u))
            for k, p in enumerate(spec.evolved):
                total[spec.paths[p]] += d[k]
        return np.array([total[k] for k in self.evolved_keys]), state


# ── the Vivarium side ────────────────────────────────────────────────────
class _Wrapped:
    def _bind(self):
        self.spec = SPECS[self.parameters["spec"]]

    def ports_schema(self):
        s = self.spec
        schema = {
            p: dict(s.schema[s.paths[p]])
            for p in s.evolved + s.inputs + s.outputs
        }
        schema[TIME] = dict(TIME_SCHEMA)
        return schema

    def _read(self, states):
        s = self.spec
        y = np.array([states[p] for p in s.evolved], dtype=float)
        u = np.array([states[p] for p in s.inputs], dtype=float)
        return y, u, states[TIME] * UNIT


class Model(_Wrapped, VivariumProcess):
    """An imported model: its own states integrated across the timestep,
    its inputs held at what the store showed when the step began."""

    defaults = {"spec": "", "integrator": "lsoda"}

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self._bind()

    def next_update(self, timestep, states):
        s = self.spec
        y0, u, t0 = self._read(states)
        t1 = t0 + timestep * UNIT

        def f(t, y):
            return np.asarray(s.rhs(t, y, u))

        def j(t, y):
            return np.asarray(s.jac(t, y, u))

        tic = time.perf_counter()
        how = self.parameters["integrator"]
        if how == "odeint":
            ys, info = odeint(
                f,
                y0,
                [t0, t1],
                Dfun=j,
                tfirst=True,
                rtol=DEFAULT_RTOL,
                atol=DEFAULT_ATOL,
                full_output=True,
                mxstep=100000,
            )
            y1, nfev, njev = ys[-1], int(info["nfe"][-1]), int(info["nje"][-1])
        else:
            sol = solve_ivp(
                f,
                (t0, t1),
                y0,
                method=how.upper(),
                jac=j,
                rtol=DEFAULT_RTOL,
                atol=DEFAULT_ATOL,
            )
            if not sol.success:
                raise RuntimeError(f"{s.name}: {sol.message}")
            y1, nfev, njev = sol.y[:, -1], sol.nfev, sol.njev
        s.stats["seconds"] += time.perf_counter() - tic
        s.stats["calls"] += 1
        s.stats["nfev"] += nfev
        s.stats["njev"] += njev
        return dict(zip(s.evolved, (y1 - y0).tolist()))


class Flux(_Wrapped, VivariumProcess):
    """A flux edge: the rate its source sets at the start of the step,
    times the step, added to the target."""

    defaults = {"spec": ""}

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self._bind()

    def next_update(self, timestep, states):
        y, u, t = self._read(states)
        rate = np.asarray(self.spec.rhs(t, y, u))
        return dict(zip(self.spec.evolved, (rate * timestep * UNIT).tolist()))


class Assign(_Wrapped, VivariumStep):
    """An algebraic edge or a dosing source: sets its output from the
    store as it stands after the processes' updates."""

    defaults = {"spec": ""}

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self._bind()

    def next_update(self, timestep, states):
        _, u, t = self._read(states)
        out = np.asarray(self.spec.assign(t, u))
        return dict(zip(self.spec.outputs, out.tolist()))


def _nest(flat: dict) -> dict:
    out: dict = {}
    for path, value in flat.items():
        node = out
        *parents, leaf = path.split("/")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return out


def vivarium_engine(build: Build, dt_units, emitter, integrator="lsoda"):
    processes = {"clock": Clock({"time_step": dt_units})}
    steps = {}
    topology = {"clock": {TIME: (TIME,)}}
    for name, spec in build.specs.items():
        cfg = {"spec": f"{build.tag}:{name}"}
        if spec.kind == "model":
            processes[f"{name}_process"] = Model(
                {**cfg, "time_step": dt_units, "integrator": integrator}
            )
        elif spec.kind == "flux":
            processes[f"{name}_process"] = Flux({**cfg, "time_step": dt_units})
        else:
            steps[f"{name}_process"] = Assign(cfg)
        wires = {p: tuple(path.split("/")) for p, path in spec.paths.items()}
        wires[TIME] = (TIME,)
        topology[f"{name}_process"] = wires
    return Engine(
        processes=processes,
        steps=steps,
        topology=topology,
        initial_state=_nest(build.init),
        emitter=emitter,
        emit_step=dt_units,
        display_info=False,
        progress_bar=False,
    )


def vivarium_run(build: Build, dt_units, emitter="timeseries", **kw):
    """``(ts_days, ys over the evolved paths, run_seconds, build_seconds)``.
    With the null emitter only the final state comes back."""
    tic = time.perf_counter()
    engine = vivarium_engine(build, dt_units, emitter, **kw)
    built = time.perf_counter() - tic
    build.reset()
    tic = time.perf_counter()
    engine.update(T_END / UNIT)
    ran = time.perf_counter() - tic
    if emitter == "null":
        final = engine.state.get_value()
        ys = np.array(
            [[_get(final, k) for k in build.evolved_keys]], dtype=float
        )
        return np.array([T_END]), ys, ran, built
    series = engine.emitter.get_timeseries()
    ts = np.asarray(series["time"], dtype=float) * UNIT
    ys = np.stack(
        [np.asarray(_get(series, k), dtype=float) for k in build.evolved_keys],
        axis=1,
    )
    return ts, ys, ran, built


def _get(tree, path):
    for part in path.split("/"):
        tree = tree[part]
    return tree


# ── measures ─────────────────────────────────────────────────────────────
def state_errors(ts, ys, ts_ref, ys_ref):
    """Largest error per state at the times both runs saved, each state
    scaled by its own largest reference value."""
    at = np.isin(np.round(ts_ref, 9), np.round(ts, 9))
    mine = np.isin(np.round(ts, 9), np.round(ts_ref[at], 9))
    scale = np.max(np.abs(ys_ref), axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return np.max(np.abs(ys[mine] - ys_ref[at]), axis=0) / scale, int(at.sum())


# A cycle is read only from at least this many saved points per period.
MIN_POINTS_PER_CYCLE = 8


def cycle_summary(ts, x, period_h=6.5):
    """Mean peak-to-peak interval in hours and mean peak-to-trough height
    over WINDOW, each extremum placed by a parabola through three saved
    points; ``nan`` where the saved points cannot show a cycle."""
    keep = (ts >= WINDOW[0]) & (ts <= WINDOW[1])
    t, y = ts[keep], x[keep]
    if len(t) < 5 or period_h / ((t[1] - t[0]) * 24.0) < MIN_POINTS_PER_CYCLE:
        return np.nan, np.nan, 0
    mid = y[1:-1]
    peaks = np.where((mid > y[:-2]) & (mid >= y[2:]))[0] + 1
    troughs = np.where((mid < y[:-2]) & (mid <= y[2:]))[0] + 1

    def refine(i):
        a, b, c = y[i - 1], y[i], y[i + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c)
        return t[i] + shift * (t[1] - t[0]), b - 0.25 * (a - c) * shift

    pk = np.array([refine(i) for i in peaks])
    tr = np.array([refine(i) for i in troughs])
    if len(pk) < 2 or len(tr) < 1:
        return np.nan, np.nan, len(pk)
    period = float(np.mean(np.diff(pk[:, 0]))) * 24.0
    return period, float(pk[:, 1].mean() - tr[:, 1].mean()), len(pk)


def conditions() -> str:
    batt = subprocess.run(
        ["pmset", "-g", "batt"], capture_output=True, text=True
    ).stdout.splitlines()[0]
    busy = subprocess.run(
        ["pgrep", "-f", "python.*(pytest|splitting_sweep|bench_scheduler)"],
        capture_output=True,
        text=True,
    ).stdout.split()
    return (
        f"{time.strftime('%H:%M:%S')} {batt.strip()}; other timed or test "
        f"job {'RUNNING' if busy else 'not running'}"
    )


# ── pieces: the licence ──────────────────────────────────────────────────
def cmd_pieces(args):
    comp = calibrated_composite()
    build = Build(comp, "coupled")
    print(
        "vivarium processes:",
        {n: s.kind for n, s in build.specs.items()},
        "| left out (observers nothing reads):",
        build.dropped,
    )
    everything = list(comp.continuous_processes())
    ts, ys, ok, _ = scheduler_run(
        comp, groups={"all": everything}, rtol=1e-10, atol=1e-13
    )
    rhs, keys = comp.build_rhs()
    assert list(keys) == build.keys
    worst = 0.0
    for day in (0.0, 0.5, 1.0, 2.0, 3.0, 7.3, 12.0, 14.0):
        i = int(round(day / UNIT))
        full = np.asarray(rhs(ts[i], jnp.asarray(ys[i])))[build.own]
        mine, state = build.summed_rhs(float(ts[i]), ys[i])
        algebraic = max(
            abs(state[k] - ys[i][build.keys.index(k)])
            / max(abs(ys[i][build.keys.index(k)]), 1e-30)
            for s in build.specs.values()
            if s.kind == "assign"
            for k in (s.paths[p] for p in s.outputs)
        )
        gap = np.max(np.abs(mine - full) / np.maximum(np.abs(full), 1e-12))
        worst = max(worst, gap)
        print(
            f"day {day:5.1f}: pieces summed vs the composite's own "
            f"derivative, largest relative gap {gap:.1e} over "
            f"{len(full)} states; algebraic edges vs saved {algebraic:.1e}"
        )
    print(f"largest gap anywhere {worst:.1e}")

    loop = next(g for g in comp.auto_groups().values() if "gz06" in g)
    merged = Build(comp, "merged", merge=loop)
    gaps = []
    for day in (0.0, 0.5, 1.0, 2.0, 3.0, 7.3, 12.0, 14.0):
        i = int(round(day / UNIT))
        full = np.asarray(rhs(ts[i], jnp.asarray(ys[i])))[merged.own]
        mine, _ = merged.summed_rhs(float(ts[i]), ys[i])
        gaps.append(
            np.max(np.abs(mine - full) / np.maximum(np.abs(full), 1e-12))
        )
    print(
        f"with {loop} merged into one process "
        f"({len(merged.specs['block'].evolved)} states): largest gap "
        f"{max(gaps):.1e}; pieces {dict((n, s.kind) for n, s in merged.specs.items())}"
    )

    i7 = int(round(7.0 / UNIT))
    level7 = float(ys[i7][build.keys.index("gz06/alpha_x_signal")])
    print("\neach model alone, inputs constant, 14 days, against its own")
    print("hallsim solo run at rtol 1e-10:")
    for name, held in (
        ("gz06", None),
        ("gz06", level7),
        ("dp14", None),
        ("p07", None),
    ):
        solo = single_process_composite(comp.processes[name], name)
        label = name
        if held is not None:
            idx = solo.store_index()[f"{name}/alpha_x_in"]
            solo = solo.with_initial(solo.initial.at[idx].set(held))
            label = f"{name}, input held at {held:.4f} (day 7)"
        sbuild = Build(solo, f"solo:{label}")
        t_ref, y_ref, _, _ = scheduler_run(solo, rtol=1e-10, atol=1e-13)
        y_ref = y_ref[:, sbuild.own]
        _, y_def, _, _ = scheduler_run(solo)
        e_def, _ = state_errors(t_ref, y_def[:, sbuild.own], t_ref, y_ref)
        row = f"  {label:42s} hallsim default {100 * e_def.max():9.5f}%"
        for step in ("12 h", "30 min"):
            tv, yv, _, _ = vivarium_run(
                sbuild, STEPS[step], integrator=args.integrator
            )
            e, n = state_errors(tv, yv, t_ref, y_ref)
            w = int(np.argmax(e))
            row += (
                f" | vivarium {step}: {100 * e[w]:9.5f}% "
                f"({sbuild.evolved_keys[w]}, {n} pts)"
            )
        print(row, flush=True)


# ── compare ──────────────────────────────────────────────────────────────
COLUMNS = (
    "framework",
    "arrangement",
    "method",
    "step",
    "run_s",
    "worst_pct",
    "worst_state",
    "mean_pct",
    "median_pct",
    "p53_pct",
    "period_h",
    "d_period_pct",
    "d_height_pct",
    "points",
    "note",
)

ONE_PER_MODEL = "one unit per model"
LOOP_TOGETHER = "p53 and damage together"


def model_groups(comp) -> dict[str, list[str]]:
    """Every imported model in a group of its own, each edge and source
    with the model it writes into, each observer with the model it reads."""
    models = [
        n
        for n, p in comp.processes.items()
        if hasattr(p, "native_time_seconds")
    ]
    owner = {
        path: m
        for m in models
        for port, paths in comp.topology[m].items()
        for path in paths
    }
    groups: dict[str, list[str]] = {m: [m] for m in models}
    for name, proc in comp.processes.items():
        if name in models:
            continue
        ports = proc.ports_schema()
        written = [
            path
            for port, spec in ports.items()
            if spec.role is not PortRole.INPUT
            for path in comp.topology[name][port]
        ]
        read = [
            path
            for port, spec in ports.items()
            if spec.role is PortRole.INPUT
            for path in comp.topology[name][port]
        ]
        home = next(
            (owner[q] for q in written + read if q in owner), models[0]
        )
        groups[home].append(name)
    return groups


def cmd_compare(args):
    comp = calibrated_composite()
    everything = list(comp.continuous_processes())
    loop = next(g for g in comp.auto_groups().values() if "gz06" in g)
    builds = {
        ONE_PER_MODEL: Build(comp, "coupled"),
        LOOP_TOGETHER: Build(comp, "merged", merge=loop),
    }
    keys = builds[ONE_PER_MODEL].evolved_keys
    own = builds[ONE_PER_MODEL].own
    assert builds[LOOP_TOGETHER].evolved_keys == keys
    three = model_groups(comp)
    print("start:", conditions(), flush=True)
    print("block merged for Vivarium:", loop)
    print("hallsim groups, one per model:", three)
    ts_ref, ys_ref, _, _ = scheduler_run(
        comp, groups={"all": everything}, rtol=1e-10, atol=1e-13
    )
    ys_ref = ys_ref[:, own]
    ix = keys.index(P53)
    p_ref, h_ref, _ = cycle_summary(ts_ref, ys_ref[:, ix])
    print(
        f"reference: one group at rtol 1e-10; p53 period {p_ref:.4f} h, "
        f"peak-to-trough {h_ref:.5f}, days {WINDOW}"
    )
    rows = []

    def row(framework, arrangement, method, step, seconds, ts, ys, note=""):
        err, n = state_errors(ts, ys, ts_ref, ys_ref)
        w = int(np.argmax(err))
        period, height, _ = cycle_summary(ts, ys[:, ix], p_ref)
        rows.append(
            dict(
                framework=framework,
                arrangement=arrangement,
                method=method,
                step=step,
                run_s=round(seconds, 3),
                worst_pct=100 * err[w],
                worst_state=keys[w],
                mean_pct=100 * err.mean(),
                median_pct=100 * float(np.median(err)),
                p53_pct=100 * err[ix],
                period_h=period,
                d_period_pct=100 * (period / p_ref - 1),
                d_height_pct=100 * (height / h_ref - 1),
                points=n,
                note=note,
            )
        )
        r = rows[-1]
        print(
            f"{framework:9s} {arrangement:24s} {method:26s} {step:>6s} "
            f"{seconds:7.2f} s  worst {r['worst_pct']:9.4f}% "
            f"({r['worst_state']}) mean {r['mean_pct']:8.4f}% median "
            f"{r['median_pct']:8.5f}%  p53 {r['p53_pct']:8.4f}%  period "
            f"{period:7.4f} h ({r['d_period_pct']:+.3f}%) height "
            f"{r['d_height_pct']:+.3f}%  {n} pts  {note}",
            flush=True,
        )

    hallsim = (
        (LOOP_TOGETHER, "Lie interpolated", {}),
        (LOOP_TOGETHER, "Lie frozen", dict(coupling_mode="frozen")),
        (ONE_PER_MODEL, "Lie interpolated", dict(groups=three)),
        (
            ONE_PER_MODEL,
            "Lie frozen",
            dict(groups=three, coupling_mode="frozen"),
        ),
        (
            ONE_PER_MODEL,
            "interpolated, 2 sweeps",
            dict(groups=three, waveform_sweeps=2),
        ),
    )
    if not args.skip_hallsim:
        ts, ys, ok, warm = scheduler_run(
            comp, repeats=args.repeats, groups={"all": everything}
        )
        row(
            "hallsim",
            "unsplit",
            "one implicit solve",
            "-",
            warm,
            ts,
            ys[:, own],
        )
    for step, units in STEPS.items():
        if args.steps and step not in args.steps:
            continue
        if not args.skip_hallsim:
            for arrangement, method, kw in hallsim:
                ts, ys, ok, warm = scheduler_run(
                    comp, macro_dt=units * UNIT, repeats=args.repeats, **kw
                )
                row(
                    "hallsim",
                    arrangement,
                    method,
                    step,
                    warm,
                    ts,
                    ys[:, own],
                    "" if ok else "FAILED",
                )
        for arrangement, build in builds.items():
            runs, marks = [], []
            for _ in range(max(1, args.repeats)):
                before = conditions()
                tv, yv, ran, built = vivarium_run(
                    build, units, integrator=args.integrator
                )
                runs.append(ran)
                marks.append(f"{before} -> {conditions()}: {ran:.2f} s")
            stats = [
                s.stats for s in build.specs.values() if s.kind == "model"
            ]
            _, _, ran_null, _ = vivarium_run(
                build, units, emitter="null", integrator=args.integrator
            )
            row(
                "vivarium",
                arrangement,
                f"{args.integrator}, inputs held",
                step,
                statistics.median(runs),
                tv,
                yv,
                f"engine built in {built:.2f} s; null emitter "
                f"{ran_null:.2f} s; scipy "
                f"{sum(s['seconds'] for s in stats):.2f} s over "
                f"{sum(s['calls'] for s in stats)} solves, "
                f"{sum(s['nfev'] for s in stats)} derivative and "
                f"{sum(s['njev'] for s in stats)} Jacobian calls",
            )
            for m in marks:
                print("    ", m, flush=True)
    print("end:", conditions())
    if args.csv:
        import csv

        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print("wrote", args.csv)


# ── gradient ─────────────────────────────────────────────────────────────
def cmd_gradient(args):
    import traceback

    key = "gz06.parameters.alpha_y"
    base = float(
        json.load(open(FIT, encoding="utf-8"))["fitted_params"][
            "mdm2_degradation"
        ]
    )
    lo, hi = int(round(WINDOW[0] / UNIT)), int(round(WINDOW[1] / UNIT))
    comp = calibrated_composite()
    sched = Scheduler()
    sched.warm_up(comp, (0.0, T_END), macro_dt=0.5)

    def readout_hallsim(a):
        res = sched.run(
            comp.with_params({key: a}),
            t_span=(0.0, T_END),
            macro_dt=0.5,
            save_dt=UNIT,
        )
        return jnp.mean(res.get(P53)[lo : hi + 1])

    print("start:", conditions())
    print(
        "readout: mean p53 over days 7-14; parameter: Mdm2 degradation "
        f"(gz06 alpha_y) at {base:.6f}"
    )
    tic = time.perf_counter()
    value = float(readout_hallsim(base))
    forward = time.perf_counter() - tic
    tic = time.perf_counter()
    value = float(readout_hallsim(base))
    forward_warm = time.perf_counter() - tic
    grad = jax.grad(readout_hallsim)
    tic = time.perf_counter()
    g = float(grad(base))
    cold = time.perf_counter() - tic
    tic = time.perf_counter()
    g = float(grad(base))
    again = time.perf_counter() - tic
    eps = 1e-4 * base
    fd = float(
        (readout_hallsim(base + eps) - readout_hallsim(base - eps)) / (2 * eps)
    )
    print(
        f"hallsim: readout {value:.6f} (forward run {forward:.1f} s first, "
        f"{forward_warm:.2f} s after); jax.grad through Scheduler.run "
        f"{g:+.6f} (first call {cold:.1f} s, second {again:.1f} s); "
        f"central difference of two hallsim runs {fd:+.6f}"
    )

    def readout_vivarium(a, units=STEPS["30 min"], tag="fd"):
        build = Build(
            comp.with_params({key: a}), f"grad:{tag}", warm=not is_traced(a)
        )
        ts, ys, ran, _ = vivarium_run(build, units, integrator=args.integrator)
        x = ys[:, build.evolved_keys.index(P53)]
        keep = (ts >= WINDOW[0]) & (ts <= WINDOW[1])
        return jnp.mean(jnp.asarray(x[keep])), ran

    try:
        out = jax.grad(lambda a: readout_vivarium(a, tag="traced")[0])(base)
        print(f"vivarium, jax.grad: returned {float(out):+.6f}")
    except Exception as exc:  # which error it is, is the result
        text = str(exc).strip().splitlines()[0][:300]
        here = [
            f"{Path(f.filename).name}:{f.lineno} in {f.name}"
            for f in traceback.extract_tb(exc.__traceback__)
            if "vivarium" in f.filename or "scipy" in f.filename
        ]
        print(f"vivarium, jax.grad: {type(exc).__name__}: {text}")
        print("  raised under:", " > ".join(here[-6:]))
    up, t_up = readout_vivarium(base + eps, tag="up")
    down, t_down = readout_vivarium(base - eps, tag="down")
    print(
        f"vivarium, central difference of two runs at a 30 min step: "
        f"{float((up - down) / (2 * eps)):+.6f} ({t_up + t_down:.1f} s for "
        f"the two runs, one parameter); readouts {float(up):.6f} and "
        f"{float(down):.6f}"
    )
    print("end:", conditions())


def is_traced(x) -> bool:
    return isinstance(x, jax.core.Tracer)


def main():
    logging.basicConfig(level=logging.ERROR)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("pieces", "compare", "gradient"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument(
        "--integrator", choices=("lsoda", "bdf", "odeint"), default="lsoda"
    )
    ap.add_argument(
        "--steps", nargs="*", default=None, help=f"of {list(STEPS)}"
    )
    ap.add_argument("--csv", default=None, help="write compare's rows here")
    ap.add_argument(
        "--skip-hallsim",
        action="store_true",
        help="compare: Vivarium rows only",
    )
    args = ap.parse_args()
    {"pieces": cmd_pieces, "compare": cmd_compare, "gradient": cmd_gradient}[
        args.command
    ](args)


if __name__ == "__main__":
    main()
