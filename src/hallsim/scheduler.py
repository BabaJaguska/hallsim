"""Scheduler — multi-rate orchestrator for heterogeneous process composites.

Continuous groups (Diffrax, one solve per timescale group), discrete
processes (fired at their ``dt_step``), and event processes (conditions
checked at sync points) advance on a shared ``macro_dt`` communication
interval.

State is a flat ``jnp.ndarray`` indexed by ``sorted(composite.store_paths())``.
Dict shape appears only at the API boundary and inside
``Process.derivative/update/handler``. Scheduling concepts borrow from
Vivarium's Engine (Agmon et al., 2022) and Ptolemy II's Directors.

Example
-------
>>> scheduler = Scheduler()
>>> result = scheduler.run(composite, t_span=(0.0, 1000.0), macro_dt=1.0)
>>> result.ts      # macro step times
>>> result.ys      # (n_time, ..., n_vars); per-path via .get(key)
>>> result.events  # fired event log
"""

from __future__ import annotations

import functools
import hashlib
import logging
import math
import operator
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from collections import OrderedDict
from functools import cached_property
from typing import TYPE_CHECKING, Any, NamedTuple

log = logging.getLogger(__name__)

import diffrax as dfx
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from jax.interpreters import ad
import numpy as np

from hallsim.composite import SLICE_RUNS_MAX, Composite, _runs_of
from hallsim.store import as_paths, read_write_paths
from hallsim.tracing import checks_as_nan, is_traced
from hallsim.config import (
    ADAPTIVE_CHECKPOINTS,
    CHECKPOINT_MEMORY_BUDGET,
    CHECKPOINT_STEP_HEADROOM,
    DEFAULT_ATOL,
    DEFAULT_BATCH_CHUNK,
    DEFAULT_NEWTON_ATOL,
    DEFAULT_DT0,
    DEFAULT_MAX_EXPLICIT_SUBSTEPS,
    DEFAULT_MAX_STEPS,
    EXPLICIT_STEP_BUDGET,
    LADDER_STEP_BUDGET,
    DEFAULT_RTOL,
    UNROLL_MAX_STATES,
    VERDICT_MEMORY_SIZE,
)
from hallsim.process import PortRole
from hallsim.root_finders import StageChord
from hallsim.solvers import is_unrolled, rolled, unrolled
from hallsim.stiffness import (
    GroupStiffness,
    StiffnessInconclusive,
    StiffnessNotConcrete,
    analyze_groups,
    fastest_oscillations,
)

if TYPE_CHECKING:  # the sweep result imports nothing from here
    from hallsim.sweep import SweepResult

# Float epsilon for floating-point time comparisons in the macro-step loop
# (start/end of run, save_dt alignment, dt_step alignment for discrete
# processes). Sized for second-scale ``t_span`` values; runs that span
# ranges < ~1e-9 should pass an explicit save_dt and not rely on this.
_TIME_EPS: float = 1e-12


def _lockstep_steps(window: float, step: float) -> int:
    """Steps a constant-step solve takes over ``window``: the whole steps,
    the clipped last one when ``window`` is not a multiple, and one more
    for rounding in the summed time."""
    return int(np.ceil(window / step - 1e-9)) + 1


def _on_step_grid(elapsed: float, restart: float, dt: float) -> bool:
    """Whether a time ``elapsed`` after the start lies on the grid of a
    constant step ``dt`` that restarts every ``restart``."""
    offset = elapsed - np.floor(elapsed / restart + 1e-9) * restart
    tol = 1e-9 * max(1.0, abs(elapsed))
    return abs(offset - round(offset / dt) * dt) <= tol


def _inherits_controller_tolerances(root_finder) -> bool:
    """Whether a root finder is diffrax's default for an implicit solver:
    one carrying a sentinel in place of ``rtol``/``atol`` that copies the
    step controller's tolerances at solve time."""
    tol = getattr(root_finder, "rtol", None)
    return (
        tol is not None
        and not isinstance(tol, (int, float))
        and not hasattr(tol, "shape")
    )


#: Routing verdicts by structural signature, shared by every Scheduler
#: instance in the process: which rung of the solver ladder each group ended
#: on. A screen builds a Scheduler per tolerance, a census a Scheduler per
#: deposit, and a verdict climbed once should not be climbed again.
_RUNG_MEMORY: dict = {}


def _bounded_put(memory: dict, key, value) -> None:
    """``memory[key] = value``, dropping the oldest value-keyed entries past
    ``VERDICT_MEMORY_SIZE``. A key is ``(structure, digest)``; the entries
    keyed by structure alone (digest ``None``) are one per structure and
    stay."""
    memory[key] = value
    if len(memory) > VERDICT_MEMORY_SIZE:
        for old in list(memory):
            if old[1] is not None:
                del memory[old]
                break


#: Per-group spectra for the Nyquist guard, by the same signature.
_OSCILLATION_MEMORY: dict = {}

#: Compiled solve cores by scheduler configuration and structural signature,
#: shared by every Scheduler instance in the process. A calibration builds a
#: Scheduler per problem, and the core compiled for one is the core the next
#: needs; keyed per instance, each paid the compile again. Bounded, since a
#: census builds one per deposit and a core holds an executable.
CORE_MEMORY_SIZE = 32
_CORE_MEMORY: OrderedDict = OrderedDict()


def _remember_core(key, fn) -> None:
    _CORE_MEMORY[key] = fn
    _CORE_MEMORY.move_to_end(key)
    while len(_CORE_MEMORY) > CORE_MEMORY_SIZE:
        _CORE_MEMORY.popitem(last=False)


def _hashable(value):
    """``value`` as a dict key: containers become tuples, and anything that
    still refuses is keyed by identity, which keeps the key valid and only
    stops two schedulers from sharing a core."""
    if isinstance(value, dict):
        return tuple((k, _hashable(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    try:
        hash(value)
    except TypeError:
        return ("id", id(value))
    return value


def _with_own_root_finder(solver, root_finder):
    """``solver`` with ``root_finder`` in place of one that would copy the
    controller's tolerances; any other solver, and one whose root finder the
    caller chose, unchanged."""
    if isinstance(
        solver, dfx.AbstractImplicitSolver
    ) and _inherits_controller_tolerances(solver.root_finder):
        log.info(
            "%s: its root finder would copy the step controller's "
            "tolerances; using the Scheduler's %s instead.",
            type(solver).__name__,
            type(root_finder).__name__,
        )
        return eqx.tree_at(lambda s: s.root_finder, solver, root_finder)
    return solver


#: Reaction events one stochastic member may fire per macro window in the
#: compiled lane. A loop bound, not a buffer, so it is generous; a window
#: that reaches it stops short and the run reports it.
SSA_MAX_EVENTS_PER_WINDOW: int = 10_000_000

#: The raised error carries this, and the solver ladder reads it there.
STEP_COLLAPSE = "step size collapsed"
#: Rejected share of an exhausted budget past which the step size collapsed.
STEP_COLLAPSE_REJECTED_SHARE = 0.9


def _step_collapsed(result, num_steps, num_rejected):
    """Did a solve spend its budget on rejected steps, as one that blows up
    in finite time does? Traced-safe, elementwise over a batch."""
    return (result == dfx.RESULTS.max_steps_reached) & (
        num_rejected > STEP_COLLAPSE_REJECTED_SHARE * num_steps
    )


class SolveFailed(RuntimeError):
    """A group did not solve. ``group`` names it; ``collapsed`` says its
    step size collapsed, which no other solver setting integrates past."""

    def __init__(self, message: str, group: str, collapsed: bool):
        super().__init__(message)
        self.group = group
        self.collapsed = collapsed


class _Tally(NamedTuple):
    """Per-group record of the solves a run has made, carried through a
    compiled loop. A group keeps the first result that failed, and whether
    that solve collapsed its step size, whatever its later solves return."""

    steps: Any
    rejected: Any
    results: tuple
    collapsed: Any

    @classmethod
    def empty(cls, n_groups: int) -> "_Tally":
        return cls(
            jnp.zeros((n_groups,), jnp.int64),
            jnp.zeros((n_groups,), jnp.int64),
            tuple(dfx.RESULTS.successful for _ in range(n_groups)),
            jnp.zeros((n_groups,), bool),
        )

    def add(self, gi: int, n_steps, n_rejected, result) -> "_Tally":
        held = self.results[gi]
        first = held == dfx.RESULTS.successful
        return _Tally(
            self.steps.at[gi].add(n_steps),
            self.rejected.at[gi].add(n_rejected),
            self.results[:gi]
            + (dfx.RESULTS.where(first, result, held),)
            + self.results[gi + 1 :],
            self.collapsed.at[gi].set(
                self.collapsed[gi]
                | (first & _step_collapsed(result, n_steps, n_rejected))
            ),
        )

    def failed(self):
        """Has any group failed? False, not an array, with no groups."""
        return functools.reduce(
            operator.or_,
            (r != dfx.RESULTS.successful for r in self.results),
            False,
        )

    def stats(self, gi: int) -> dict:
        return {
            "num_solver_steps": self.steps[gi],
            "num_rejected_steps": self.rejected[gi],
            "result": self.results[gi],
            "step_collapsed": self.collapsed[gi],
        }


def _worst_state(ys: jnp.ndarray):
    """``(index, magnitude, any_nonfinite)`` for the largest ``|state|``,
    non-finite ranking above everything. Reduces every leading axis, so it
    takes a final vector or a whole trajectory, batched or not."""
    absy = jnp.abs(ys)
    per_state = jnp.max(
        jnp.where(jnp.isfinite(absy), absy, jnp.inf),
        axis=tuple(range(absy.ndim - 1)),
    )
    idx = jnp.argmax(per_state)
    return idx, per_state[idx], jnp.any(~jnp.isfinite(ys))


def _attach_diagnosis(stats: dict, ys: jnp.ndarray) -> dict:
    """Composite-wide worst-state summary as traced data, so a jitted or
    vmapped run stays diagnosable. ``worst_state_index`` indexes
    ``SchedulerResult.keys``."""
    idx, mag, nonfinite = _worst_state(ys)
    stats["diagnosis"] = {
        "worst_state_index": idx,
        "worst_magnitude": mag,
        "any_nonfinite": nonfinite,
    }
    return stats


@dataclass
class EventRecord:
    """Log entry for a fired event. ``members`` is the ``(batch,)`` mask of
    the members it fired for, ``None`` when the run is not batched."""

    time: float
    process: str
    delta: dict[str, jnp.ndarray]
    members: np.ndarray | None = None


@dataclass
class GroupIntegrator:
    """Resolved per-group solver + step-size controller, from
    :meth:`Scheduler._resolve_integrators`. Stiff groups get an implicit
    (A-stable) solver, the rest the cheaper explicit one; both carry the
    same scalar controller: ``rtol`` already scales the error allowance by
    the *current* state, so a stiff group needs no tolerance of its own.
    ``info`` is the stiffness verdict (``None`` in manual-solver mode, where
    none runs)."""

    solver: dfx.AbstractSolver
    controller: dfx.AbstractStepSizeController
    stiff: bool
    info: GroupStiffness | None = None
    #: Step budget on this rung of the solver ladder; ``None`` is the
    #: Scheduler's ``max_steps``. A stiff group starts on the fifth-order
    #: implicit solver under ``LADDER_STEP_BUDGET`` and moves to the
    #: third-order one, unbudgeted, if it runs out.
    max_steps: int | None = None
    #: A lockstep group's step count over its window, which is also its
    #: ``max_steps``; ``None`` for an error-controlled group.
    lockstep_steps: int | None = None
    #: Checkpoints an error-controlled group's reverse pass stores, sized
    #: from the steps an eager solve of it took; ``None`` is
    #: ``ADAPTIVE_CHECKPOINTS``.
    checkpoints: int | None = None


@dataclass(frozen=True)
class RunPlan:
    """Everything a run resolves before it can integrate, as a value.

    Resolving a run means picking groups, deciding the coupling mode,
    measuring each group's stiffness to route a solver, choosing an
    anti-aliased ``save_dt``, collecting the discontinuity times and tracing a
    core. All of it is a function of *(policy, composite, span)* and none of it
    is a function of the runner alone — so it lives here rather than in a cache
    on :class:`Scheduler`, where the key has to reconstruct the composite's
    identity and has to be complete to be sound.

    A plan carries the composite it was built for, so there is no key to get
    wrong. Hold one and reuse it across a parameter sweep and you have said, in
    one place, that the routing verdict is stable over that sweep — which is an
    assumption worth being able to see, and worth being able to check by
    re-planning at the end and comparing.

    ``core`` is ``None`` for composites that take the eager path (DISCRETE or
    EVENT processes, or ``debug``); there is no compiled core to carry.
    """

    composite: Composite
    t_span: tuple[float, float]
    macro_dt: float
    keys: list[str]
    groups: dict[str, list[str]]
    coupling: str
    integrators: dict[str, GroupIntegrator]
    save_dt: float
    requested_save_dt: float
    jump_ts: Any
    adjoint: Any
    fast: bool
    core: Any
    state_shape: tuple[int, ...]
    state_dtype: Any
    #: Where this plan's eager runs record the steps each group took.
    steps_key: Any = None

    def __repr__(self) -> str:
        path = "fast" if self.fast else ("scan" if self.core else "eager")
        sizes = {g: len(p) for g, p in self.groups.items()}
        solvers = {
            g: type(i.solver).__name__ for g, i in self.integrators.items()
        }
        return (
            f"RunPlan({path}, groups={sizes}, "
            f"coupling={self.coupling!r}, solvers={solvers}, "
            f"save_dt={self.save_dt:g}, t_span={self.t_span})"
        )


def _group_edges(composite, groups, keys) -> tuple[bool, bool]:
    """``(forward, cycle)`` over the groups in solve order: whether an
    earlier group's variable is read by a later one, and whether the groups
    read each other around a loop. Static structure only, so it stays
    concrete when ``run()`` is traced."""
    key_to_idx = {k: i for i, k in enumerate(keys)}
    writes: list[set[int]] = []
    reads: list[set[int]] = []
    for procs in groups.values():
        w: set[int] = set()
        r: set[int] = set()
        for pname in procs:
            topo_p = composite.topology[pname]
            schema = composite.processes[pname].ports_schema()
            for port, entry in topo_p.items():
                for path in as_paths(entry):
                    if path not in key_to_idx:
                        raise KeyError(
                            f"{pname}.{port} wired to unknown path {path!r}"
                        )
            p_reads, p_writes = read_write_paths(schema, topo_p)
            r |= {key_to_idx[p] for p in p_reads}
            w |= {key_to_idx[p] for p in p_writes}
        writes.append(w)
        reads.append(r)
    n = len(writes)
    edges = {
        a: {b for b in range(n) if b != a and writes[a] & reads[b]}
        for a in range(n)
    }
    forward = any(b > a for a, bs in edges.items() for b in bs)

    def reaches_itself(start: int) -> bool:
        seen: set[int] = set()
        stack = [start]
        while stack:
            for nxt in edges[stack.pop()]:
                if nxt == start:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    return forward, any(reaches_itself(a) for a in range(n))


@dataclass
class SchedulerResult:
    """JAX-native scheduler output. ``ys`` is the raw stacked tensor (Diffrax's
    ``sol.ys`` convention), so it composes with ``vmap``/``grad`` without a
    Python-side dict of arrays in the middle.

    ``ts`` is ``(n_time,)``; ``ys`` is ``(n_time, n_vars)`` or
    ``(n_time, batch, n_vars)``, trailing axis indexed by ``keys`` (every
    store path, including materialized ASSIGNED ports). ``stats`` carries
    per-group solver statistics plus a ``"diagnosis"`` entry as traced,
    batch-carrying arrays — pair with :attr:`ok` to diagnose a jitted or
    vmapped run."""

    ts: jnp.ndarray
    ys: jnp.ndarray
    keys: list[str]
    events: list[EventRecord] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    #: Paths import froze as inert sinks; :meth:`get` warns on them.
    frozen: frozenset = field(default_factory=frozenset)

    @cached_property
    def _index(self) -> dict[str, int]:
        """``key -> trailing-axis position``, built once. A list scan per
        readout is O(n_vars), and callers read every path in a loop."""
        return {k: i for i, k in enumerate(self.keys)}

    def get(self, key: str) -> jnp.ndarray:
        """Per-path trajectory — ``(n_time,)``, or ``(n_time, batch)``
        batched."""
        if key in self.frozen:
            log.warning(
                "%r holds its initial value for the whole run: import froze "
                "it as an inert sink (written by reactions, read by nothing). "
                "It is not a prediction; proc.with_unfrozen(...) integrates "
                "it.",
                key,
            )
        return self.ys[..., self._index[key]]

    @property
    def ok(self) -> jnp.ndarray:
        """Did every group solve? Traced boolean carrying the batch axis under
        ``vmap`` — with ``throw=False``, the thing to branch on."""
        codes = [
            st["result"]
            for st in self.stats.values()
            if isinstance(st, dict) and "result" in st
        ]
        if not codes:
            return jnp.asarray(True)

        # Lanes report either a diffrax RESULTS enum or a plain string;
        # comparing a string to the enum raises rather than returning False,
        # which took `ok` away from every composite with a stochastic member.
        def _succeeded(code):
            if isinstance(code, str):
                return jnp.asarray(code == "successful")
            return jnp.asarray(code == dfx.RESULTS.successful)

        # A batched run carries the batch axis on its diffrax lanes and a
        # scalar on a stochastic one; put them on one shape before stacking.
        flags = jnp.broadcast_arrays(*[_succeeded(c) for c in codes])
        return jnp.all(jnp.stack(flags), axis=0)

    def __contains__(self, key: str) -> bool:
        return key in self._index


def _varying_paths(state, keys, cols) -> list[str]:
    """The paths among ``cols`` whose batched values differ between members."""
    if not cols:
        return []
    flat = np.asarray(state).reshape(-1, np.shape(state)[-1])[:, cols]
    spread = flat.max(axis=0) - flat.min(axis=0)
    return [keys[cols[j]] for j in range(len(cols)) if spread[j] != 0.0]


def _met_at_start(proc, t0, state, read_pairs):
    """Whether an event that fires on a crossing only starts with its
    condition met, so that the first sync point does not take a condition
    that was never false for one that just turned true."""
    if not getattr(proc, "crossing_only", False):
        return False
    view = {port: state[..., idx] for port, idx in read_pairs}
    return jnp.asarray(proc.condition(t0, view), dtype=bool)


def _batch_varies_only_on_assigned(composite, state, keys) -> list[str]:
    """The ASSIGNED paths a batch varies on, when it varies on nothing else.

    A per-member value on an ASSIGNED path never survives the first RHS
    call, so a population that differs *only* there is a population of
    identical members — silently, which is what makes it worth refusing. A
    population that also differs on an integrated state is a real one, and
    the assigned values are simply overwritten as they would be unbatched.
    """
    if is_traced(state):
        return []
    assigned = composite.assigned_paths()
    on_assigned = _varying_paths(
        state, keys, [i for i, k in enumerate(keys) if k in assigned]
    )
    if not on_assigned:
        return []
    on_integrated = _varying_paths(
        state, keys, [i for i, k in enumerate(keys) if k not in assigned]
    )
    return [] if on_integrated else on_assigned


def _build_proc_index_maps(
    proc, proc_topo: dict[str, str], key_to_idx: dict[str, int]
) -> tuple[tuple, tuple]:
    """``(read_pairs, write_pairs)`` for a discrete/event process — gather the
    port view from state, scatter LATCHED writes back. Each is
    ``((port_name, store_idx), ...)``."""
    read_pairs = tuple(
        (port, key_to_idx[sp])
        for port, entry in proc_topo.items()
        for sp in as_paths(entry)
    )
    schema = proc.ports_schema()
    write_pairs = tuple(
        (port, key_to_idx[sp])
        for port, p in schema.items()
        if p.role == PortRole.LATCHED
        for sp in as_paths(proc_topo[port])
    )
    return read_pairs, write_pairs


def _apply_delta(
    state_vec: jnp.ndarray,
    raw_delta: dict[str, jnp.ndarray],
    write_pairs: tuple,
) -> jnp.ndarray:
    """Scatter-add a process's delta dict into the flat state vector.

    ``state_vec`` is ``(n_vars,)`` or ``(batch, n_vars)``; a delta entry is a
    scalar, applied to every member, or ``(batch,)``, one per member."""
    out = [
        (idx, raw_delta[port])
        for port, idx in write_pairs
        if port in raw_delta
    ]
    if not out:
        return state_vec
    idxs = jnp.array([i for i, _ in out])
    lead = state_vec.shape[:-1]
    vals = jnp.stack(
        [jnp.broadcast_to(jnp.asarray(v), lead) for _, v in out], axis=-1
    )
    return state_vec.at[..., idxs].add(vals)


def _interp_uniform(
    t: jnp.ndarray, t0: jnp.ndarray, t1: jnp.ndarray, ys: jnp.ndarray
) -> jnp.ndarray:
    """Linear interpolation along axis 0 of a uniform ``(K, ...)`` sample over
    ``[t0, t1]``, at scalar ``t``. Static ``K`` keeps the coupling
    representation a constant shape so the loop compiles under ``lax.scan``,
    unlike a dense interpolant sized by the adaptive step count."""
    k = ys.shape[0]
    pos = jnp.clip((t - t0) / (t1 - t0) * (k - 1), 0.0, k - 1.0)
    i0 = jnp.minimum(jnp.floor(pos).astype(jnp.int32), k - 2)
    frac = pos - i0
    return ys[i0] * (1.0 - frac) + ys[i0 + 1] * frac


class _FrozenFill(eqx.Module):
    """Exogenous states held at their macro-step-start values."""

    full: jnp.ndarray

    def __call__(self, t):
        return self.full


class _InterpFill(eqx.Module):
    """Exogenous states with the previous group's own states read from its
    dense output — interpolated coupling's time-varying inputs."""

    full: jnp.ndarray
    t0: jnp.ndarray
    t1: jnp.ndarray
    ys: jnp.ndarray
    idx: jnp.ndarray
    #: ``idx`` as static runs, as in :class:`_ReducedRHS`; empty keeps the
    #: index form.
    runs: tuple = eqx.field(static=True, default=())
    width: int = eqx.field(static=True, default=0)

    def __call__(self, t):
        value = _interp_uniform(t, self.t0, self.t1, self.ys)
        if self.runs:
            return _splice(self.full, value, self.runs, self.width)
        return self.full.at[..., self.idx].set(value)


def _interp_fill(full, t0, t1, ys, idx) -> _InterpFill:
    """An :class:`_InterpFill` in slice form when ``idx`` is concrete and
    falls in few runs; the columns are put in ascending order, with the
    dense output's columns alongside, so the splice is slices."""
    runs = ()
    if not is_traced(idx):
        cols = np.asarray(idx)
        order = np.argsort(cols, kind="stable")
        if cols.size and np.any(order != np.arange(cols.size)):
            cols, ys = cols[order], ys[..., order]
            idx = cols
        runs = _static_runs(cols)
    return _InterpFill(
        full=full,
        t0=t0,
        t1=t1,
        ys=ys,
        idx=idx,
        runs=runs,
        width=full.shape[-1],
    )


def _static_runs(idx) -> tuple:
    """``idx`` as ``(lo, hi)`` runs when it is concrete, strictly ascending
    and falls in at most ``SLICE_RUNS_MAX`` of them; ``()`` otherwise."""
    if is_traced(idx):
        return ()
    cols = np.asarray(idx)
    if not cols.size or not np.all(np.diff(cols) > 0):
        return ()
    runs = _runs_of(cols)
    return runs if len(runs) <= SLICE_RUNS_MAX else ()


def _splice(full, value, runs, width: int):
    """``full`` with ``value`` in the columns ``runs`` cover, by slices and
    one concatenate."""
    parts, at, k = [], 0, 0
    for lo, hi in runs:
        if lo > at:
            parts.append(full[..., at:lo])
        parts.append(value[..., k : k + hi - lo])
        k += hi - lo
        at = hi
    if at < width:
        parts.append(full[..., at:])
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)


class _ReducedRHS(eqx.Module):
    """A group's RHS over only the states it evolves.

    The full-width RHS zeroes every state the group does not own, but the
    solver cannot see that: an implicit method forms its stage system over
    whatever it is handed, so a 24-state group inside a 52-state composite
    factorizes a 52x52 Jacobian for 24 unknowns, and the waste grows with
    every model composed. States this group does not own are not unknowns —
    they are inputs, supplied by ``fill`` at the time asked for. Frozen
    coupling makes that a constant, interpolated a function of ``t``; the
    solved dimension is the same either way.

    A Module, not a closure, for the same reason as :class:`_FlatRHS`.
    """

    base: Any
    own: jnp.ndarray
    fill: Any
    #: ``own`` as static ``(lo, hi)`` runs, with the full width, when
    #: ``own`` is concrete and ascending: the splice is then slices and one
    #: concatenate, which XLA fuses, where a scatter and a gather stay as
    #: they are on every stage. Empty keeps the index form.
    runs: tuple = eqx.field(static=True, default=())
    width: int = eqx.field(static=True, default=0)

    def __call__(self, t, y_own, args=None):
        if not self.runs:
            full = self.fill(t).at[..., self.own].set(y_own)
            return self.base(t, full, args)[..., self.own]
        if self.runs == ((0, self.width),):
            return self.base(t, y_own, args)
        full = _splice(self.fill(t), y_own, self.runs, self.width)
        dy = self.base(t, full, args)
        if len(self.runs) == 1:
            ((lo, hi),) = self.runs
            return dy[..., lo:hi]
        return jnp.concatenate(
            [dy[..., lo:hi] for lo, hi in self.runs], axis=-1
        )


def _reduced(base, own, fill, width: int) -> _ReducedRHS:
    """A :class:`_ReducedRHS` over ``own``: in slice form when ``own`` is
    concrete, ascending and falls in few runs, in index form otherwise."""
    return _ReducedRHS(
        base=base, own=own, fill=fill, runs=_static_runs(own), width=width
    )


def _fingerprint_difference(want, got) -> str:
    """Which part of a structural fingerprint disagrees, for an error message.

    The three parts are store layout, process classes and wiring; naming the
    one that moved is the difference between a usable error and "they differ".
    """
    labels = ("store paths", "process classes", "wiring")
    for label, a, b in zip(labels, want, got):
        if a != b:
            only_a = sorted(set(a) - set(b))[:3]
            only_b = sorted(set(b) - set(a))[:3]
            return (
                f"They disagree on {label}: "
                f"plan-only {only_a}, given-only {only_b}."
            )
    return "They disagree, but not in store paths, classes or wiring."


def _param_digest(composite: Composite) -> str | None:
    """A digest of ``composite``'s concrete parameter values, or ``None`` when
    any of them is a tracer.

    The stiffness verdict is a function of parameter *values* -- a rate
    constant of 1 and one of 1e6 are the same structure and different
    problems -- so a structural key alone lets a sweep's second arm inherit
    the first arm's solver. ``None`` marks "cannot be measured here", which is
    the traced case, and sends the lookup to the last eagerly-resolved verdict
    for this structure.
    """
    h = hashlib.blake2b(digest_size=16)
    for leaf in jax.tree_util.tree_leaves(composite.processes):
        if isinstance(leaf, jax.core.Tracer):
            return None
        arr = np.asarray(leaf)
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


class Scheduler:
    """Multi-rate orchestrator for composites with mixed process kinds.

    Continuous groups are solved sequentially by Lie operator splitting, each
    seeing the previous group's updated state. Single-group composites with no
    events / discrete / Strang / interpolated coupling take a
    fast path: one ``dfx.diffeqsolve`` over the whole ``t_span``.

    Parameters
    ----------
    solver:
        Pin one Diffrax solver for every group. Pinning switches per-group
        routing off (and warns), so it always means that solver everywhere.
        ``None`` (default) leaves the choice to ``auto_stiffness``.
    auto_stiffness:
        Per-group solver routing, on by default. Each group's local Jacobian
        spectrum is measured once eagerly via
        :func:`hallsim.stiffness.analyze_groups`; stiff groups get
        ``implicit_solver``, the rest keep ``explicit_solver``; both run
        under the same scalar controller. Routing needs a concrete Jacobian —
        under grad/jvp/vmap with a cold cache it warns and uses
        ``implicit_solver`` for every group, so call :meth:`warm_up` once
        eagerly first (``CalibrationProblem`` does this for you).
    explicit_solver, implicit_solver:
        The two solvers routing chooses between. Default ``Tsit5()`` and
        ``Kvaerno5()`` running the Scheduler's chord
        (:class:`hallsim.root_finders.StageChord`: one Jacobian per nonlinear
        solve, stops on divergence, never returns a non-finite iterate).
        An implicit solver passed here gets the same chord unless its root
        finder was chosen by the caller; diffrax's default copies the step
        controller's tolerances and needs ~18x more steps on real
        biochemical RHSs at tight tolerance (see docs/benchmarks.md).
        ``explicit_solver`` is also the fallback whenever routing is
        unavailable.
        For large GPU batches, ``Kvaerno5(root_finder=StepChord(...))``
        from :mod:`hallsim.root_finders` can amortize factorization work;
        benchmark it first, as small batches can be slower.
    max_explicit_substeps:
        Stiffness threshold: a group is stiff when its fastest decay rate ×
        ``macro_dt`` exceeds this. Default 100.
    rtol, atol:
        Adaptive-stepping tolerances, default ``1e-6`` / ``1e-9``. Oscillatory
        biology is accuracy-limited; loosening this without screening every
        oscillator risks numerical anti-damping (see CLAUDE.md). ``atol`` is a
        true floor near zero and applies to every group — scaling it by the
        state duplicates what ``rtol`` already does, and freezing that scale
        at ``|y0|`` broke any state with a large dynamic range.
    newton_rtol, newton_atol:
        The Newton solve *inside* each implicit stage — algebraic, not an
        accuracy target. A stage is converged when its update moves the
        stage's state by less than a tenth of ``atol + newton_rtol *
        |state|``; ``newton_rtol`` defaults to ``rtol``. ``newton_atol``
        (default ``1e-6``) is the stage residual below which an update is
        never refused as divergence. Ignored when the passed
        ``implicit_solver`` carries a root finder of the caller's own
        choosing. See :class:`~hallsim.root_finders.StageChord`.
    max_steps:
        Safety limit on solver steps per macro step.
    dt0:
        The adaptive controller's first step. ``None`` (default): each group's
        first step is estimated from its field at the launch state — Hairer's
        rule, what diffrax does for ``dt0=None`` — so a group whose fastest
        relaxation is far below any fixed guess does not open with a
        rejected step and a nonlinear solve that has to diverge first.
        Later macro steps continue from the last step taken. A float pins
        the first step for every group.
    fixed_dt:
    Lockstep mode for non-stiff groups. A fixed step (one scalar, or
    ``{group: dt}``) replaces error control there, so every member of a
    batched ``y0`` takes the same number of steps. Stiffness-routed
    implicit groups retain adaptive error control for launch transients
    and Newton convergence; this keeps a valid stiff solve from failing
    merely because the population mode was selected. Accuracy for
    lockstep groups is not controlled: compare readouts with an adaptive
    reference first. A lockstep group's step count over its window is
    known, so it is the group's step bound in place of ``max_steps``, and
    under the default adjoint the reverse pass checkpoints every step
    within ``CHECKPOINT_MEMORY_BUDGET`` instead of recomputing.
    groups:
        Manual group assignment ``{group_name: [proc_name, ...]}``. ``None``
        uses ``composite.auto_groups()``.
    coupling_mode:
        How inter-group state is communicated during Lie splitting.

        - ``"auto"`` (default): ``"interpolated"`` when the composite has a
          forward cross-group edge, else ``"frozen"`` — so the extra cost is
          paid only where it buys accuracy.
        - ``"frozen"``: each group sees the previous group's final state.
        - ``"interpolated"``: each group reads a fixed-size
          (``coupling_interp_points``) sample of the previous group's
          trajectory, interpolated at ``t``, so it feels that trajectory
          within the macro step. Fixed sample size keeps the loop
          ``lax.scan``-compilable. Requires ``splitting="lie"``.
    splitting:
        ``"lie"`` (default, O(macro_dt)) or ``"strang"`` (symmetric
        half-steps, O(macro_dt²)).
    throw:
        If ``True`` (default), a group that does not return
        ``RESULTS.successful`` raises: :class:`SolveFailed` from a run
        called eagerly, and from inside a caller's own ``jit``/``grad`` a
        runtime check baked into the trajectory, which keeps the caller's
        program out of the persistent compilation cache. ``False`` records
        the code in ``result.stats[group]['result']`` instead — the path
        for diagnosing a non-converging composite, and for a traced run
        that should be cached: branch on ``result.ok``.
    progress:
        tqdm bar over macro steps. Default ``False``: the Python-side update
        is a side effect that interferes with ``vmap`` over batched runs.
    batch_mode:
        How a batched ``y0`` maps over its members. ``"vectorized"`` is one
        program over every member. ``"threaded"`` is one compiled
        single-member program per host thread. ``"auto"`` (default) picks
        threaded for a batch carrying a stochastic reaction process **on the
        CPU** and vectorized otherwise: a Gillespie batch steps every lane
        per event in one loop on one core, so vectorized members serialize,
        while an ODE batch shares real work across its lanes. Off the CPU
        there is one device for every member, so threads there buy launch
        overhead and nothing else. A traced call is always vectorized,
        threads being Python; ``"threaded"`` is honored wherever asked.
    max_batch_workers:
        Cap on host threads a threaded batch uses. ``None`` (default) uses
        the cores this process is scheduled on, which on a shared machine is
        what ``taskset`` was set to.
    batch_chunk:
        Members per vectorized pass. One vmapped ``while_loop`` has a single
        trip count, so every member steps as many times as the slowest one in
        its pass, and a wide batch pays the worst member across all of it.
        Splitting the leading axis bounds that waste to a chunk. ``None``
        (default) chunks a CPU batch at 64 and never chunks on an
        accelerator, where the batch is already near-flat and more passes
        would only add launch overhead, nor a lockstep (``fixed_dt``) run,
        whose members all take the same steps. ``0`` disables chunking. Per
        member the result is the same either way — the members are
        independent.
    """

    def __init__(
        self,
        solver: dfx.AbstractSolver | None = None,
        rtol: float = DEFAULT_RTOL,
        atol: float = DEFAULT_ATOL,
        max_steps: int = DEFAULT_MAX_STEPS,
        dt0: float = DEFAULT_DT0,
        fixed_dt: float | dict[str, float] | None = None,
        explicit_solver: dfx.AbstractSolver | None = None,
        implicit_solver: dfx.AbstractSolver | None = None,
        auto_stiffness: bool = True,
        newton_rtol: float | None = None,
        newton_atol: float = DEFAULT_NEWTON_ATOL,
        max_explicit_substeps: float = DEFAULT_MAX_EXPLICIT_SUBSTEPS,
        groups: dict[str, list[str]] | None = None,
        coupling_mode: str = "auto",
        coupling_interp_points: int = 16,
        splitting: str = "lie",
        waveform_sweeps: int = 1,
        adjoint: dfx.AbstractAdjoint | None = None,
        throw: bool = True,
        debug: bool = False,
        progress: bool = False,
        batch_mode: str = "auto",
        max_batch_workers: int | None = None,
        batch_chunk: int | None = None,
    ) -> None:
        # Every constructor argument, so two schedulers built alike share
        # compiled cores and two built differently never do.
        args = locals()
        self._config = (
            type(self).__qualname__,
            _hashable({k: v for k, v in args.items() if k != "self"}),
        )
        if batch_mode not in ("auto", "vectorized", "threaded"):
            raise ValueError(
                f"batch_mode must be 'auto', 'vectorized' or 'threaded', "
                f"got {batch_mode!r}"
            )
        if max_batch_workers is not None and int(max_batch_workers) < 1:
            raise ValueError(
                f"max_batch_workers must be at least 1, got "
                f"{max_batch_workers!r}"
            )
        if batch_chunk is not None and int(batch_chunk) < 0:
            raise ValueError(
                f"batch_chunk must be 0 (no chunking) or positive, got "
                f"{batch_chunk!r}"
            )
        self.batch_mode = batch_mode
        self.max_batch_workers = max_batch_workers
        self.batch_chunk = batch_chunk
        if coupling_mode not in ("auto", "frozen", "interpolated"):
            raise ValueError(
                f"coupling_mode must be 'auto', 'frozen', or "
                f"'interpolated', got {coupling_mode!r}"
            )
        if splitting not in ("lie", "strang"):
            raise ValueError(
                f"splitting must be 'lie' or 'strang', got {splitting!r}"
            )
        if splitting == "strang" and coupling_mode == "interpolated":
            raise ValueError(
                "splitting='strang' is incompatible with "
                "coupling_mode='interpolated'. Strang's reverse pass "
                "needs each prior group's interpolant over the second "
                "half-step, but that interpolant has not been produced "
                "yet - the group runs after, not before. Use "
                "splitting='lie' with coupling_mode='interpolated' "
                "(O(macro_dt^p) splitting error), or splitting='strang' "
                "with coupling_mode='frozen' (O(macro_dt^2))."
            )
        # Solver selection. Routing is on by default; a pinned `solver` wins
        # over it — "this solver, everywhere" is unambiguous, so honour it
        # and say out loud that routing is off rather than silently ignoring
        # one of the two arguments.
        if auto_stiffness and solver is not None:
            log.warning(
                "solver=%s is pinned, so per-group stiffness routing is off "
                "and every group uses it. Drop solver= to let the Scheduler "
                "route stiff groups to %s.",
                type(solver).__name__,
                type(implicit_solver or dfx.Kvaerno5()).__name__,
            )
            auto_stiffness = False
        self.auto_solver = auto_stiffness
        # Every implicit solver here, passed or default, runs the
        # Scheduler's root finder: optimistix's chord, one Jacobian per
        # nonlinear solve, converged on the move it makes in the state, not
        # diffrax's chord that tests the stage rate against the step
        # controller's tolerances. That one rejects half its steps on
        # real biochemical RHSs once the controller tolerance is tight
        # (18 260 steps against 1 142 on DallePezze at rtol 1e-10, atol
        # 1e-12), and a user matching another tool's tolerances should not
        # have to know to replace it. Against a full Newton the chord takes
        # the same steps on DallePezze and runs 14–34% faster, since the
        # Newton refreshes its Jacobian every iteration. A root finder the
        # caller set explicitly is theirs and stays.
        newton = StageChord(
            rtol=rtol if newton_rtol is None else newton_rtol,
            atol=newton_atol,
            state_atol=atol,
        )
        # Explicit Runge–Kutta solvers run with their stages unrolled: the
        # same steps and saves as diffrax's stage loop, without its cost on
        # a small right-hand side under vmap.
        self.explicit_solver = unrolled(
            _with_own_root_finder(explicit_solver or dfx.Tsit5(), newton)
        )
        self.implicit_solver = _with_own_root_finder(
            implicit_solver or dfx.Kvaerno5(), newton
        )
        # The rung below the implicit solver: lower order, and diffrax's own
        # chord, which linearises once per step rather than per stage and
        # tests convergence in the controller's norm. On Kerkhoven 2013 at
        # rtol 1e-3 that chord takes 806 steps where optimistix's per-stage
        # chord runs out of 500 000; on the multi-hallmark composite at tight
        # tolerance the per-stage chord is the faster one, which is why it
        # stays the default and this is the fallback.
        self.fallback_solver = dfx.Kvaerno3(
            root_finder=dfx.VeryChord(rtol=rtol, atol=atol)
        )
        self.solver = (
            unrolled(_with_own_root_finder(solver, newton))
            if solver is not None
            else self.explicit_solver
        )
        self.max_explicit_substeps = max_explicit_substeps
        self.rtol = rtol
        self.atol = atol
        if fixed_dt is not None:
            fixed_steps = (
                list(fixed_dt.values())
                if isinstance(fixed_dt, dict)
                else [fixed_dt]
            )
            if not fixed_steps or any(
                not np.isfinite(float(step)) or float(step) <= 0
                for step in fixed_steps
            ):
                raise ValueError(
                    "fixed_dt must be a positive finite step size, or a "
                    "non-empty group-to-step dictionary"
                )
        # Lockstep mode: a fixed step per group instead of error control.
        # Every member of a batch then takes the same number of steps by
        # construction, so one vmapped loop wastes nothing on its slowest
        # member; accuracy is checked against an adaptive run, not
        # controlled. Stiffness routing still picks the solver.
        self.fixed_dt = fixed_dt
        self.controller = dfx.PIDController(rtol=rtol, atol=atol)
        self.lockstep_controller = (
            dfx.ConstantStepSize() if fixed_dt is not None else self.controller
        )
        # Per-(group structure) cache of resolved integrators. Keyed by a
        # structural signature so the eager resolution (concrete params)
        # is reused under later grad/jvp/vmap tracing, where the Jacobian
        # eigenvalues would be tracers.
        # One resolved plan, kept so a sweep loop does not re-trace. Replaced
        # rather than accumulated: a plan carries its own composite, so a stale
        # entry is a miss, never a wrong answer.
        self._last_plan: tuple[Any, RunPlan] | None = None
        self._integrator_cache: dict[Any, dict[str, GroupIntegrator]] = {}
        # The most recent verdict resolved from *concrete* parameters, per
        # structure. A traced run cannot measure its own, so it reads this;
        # an eager run always measures its own and refreshes it.
        self._eager_verdict: dict[Any, dict[str, GroupIntegrator]] = {}
        # Checkpoints per group, sized from the steps an eager solve of it
        # took, per structure and window. A traced run cannot count its own
        # steps, so its reverse pass is sized from this.
        self._checkpoint_counts: dict[Any, dict[str, int]] = {}
        # Compiled continuous cores by structure. Not an optimization: an
        # unjitted run re-traces its scan of N diffeqsolve bodies every call.
        # Save-grid decisions already logged, so each is said once.
        self._save_grid_said: set[str] = set()
        # Adjoint method used by every diffeqsolve in this run.
        # Default (None) → diffrax picks RecursiveCheckpointAdjoint, which
        # is memory-cheap but step-expensive. For calibration through
        # stiff/oscillatory composites, pass dfx.BacksolveAdjoint() for
        # near-forward-cost backward passes.
        self.adjoint = adjoint or dfx.RecursiveCheckpointAdjoint()
        self._adjoint_explicit = adjoint is not None
        self.throw = throw
        self.max_steps = max_steps
        self.dt0 = dt0
        self.manual_groups = groups
        self.coupling_mode = coupling_mode
        self.coupling_interp_points = coupling_interp_points
        if waveform_sweeps < 1:
            raise ValueError(
                f"waveform_sweeps must be >= 1, got {waveform_sweeps}"
            )
        self.splitting = splitting
        self.waveform_sweeps = waveform_sweeps
        self.debug = debug
        self.progress = progress

    def run(
        self,
        composite: Composite | RunPlan,
        t_span: tuple[float, float] | None = None,
        macro_dt: float = 1.0,
        save_dt: float | None = None,
        adjoint: dfx.AbstractAdjoint | None = None,
        antialias: bool = True,
        params_from: Composite | None = None,
        seed: int = 0,
        key: jax.Array | None = None,
    ) -> SchedulerResult:
        """Run the composite with multi-rate scheduling.

        Parameters
        ----------
        composite:
            Wired bundle of processes, or a :class:`RunPlan` from
            :meth:`plan` — which already fixes the span, ``macro_dt``,
            ``save_dt`` and ``adjoint``, so passing those alongside it is an
            error rather than a silent override; the start varies per run
            through ``params_from``.
        params_from:
            With a plan, take parameter *values* from this composite instead of
            the one the plan was built for. Its structure must match the plan's
            — checked, not assumed — since only values may differ. Turns a
            sweep into one compiled call per arm rather than a re-resolution
            per arm, and **asserts the plan's stiffness verdict holds at these
            values**; :meth:`verify_plan` checks that assertion.
        t_span:
            ``(t0, t1)``. Required unless a plan is given.
        macro_dt:
            Fixed communication interval. Each macro step solves the
            continuous groups, fires any due discrete processes, then checks
            event conditions.
        save_dt:
            Output density, decoupled from ``macro_dt`` via dense output — it
            costs memory, not ODE steps. ``None`` uses
            ``_DEFAULT_SAVE_SAMPLES`` points across the span, refined for
            aliasing (see ``antialias``).
        adjoint:
            Per-run override of the differentiation method. ``None`` uses the
            constructor's. Pass ``dfx.ForwardMode()`` for forward-mode
            calibration without changing scheduler identity, so one instance
            (and its stiffness cache) serves both the eager evaluate pass and
            the differentiated loss.
        antialias:
            Nyquist guardrail: refine the save grid finer (never coarser) if
            ``save_dt`` would undersample the fastest oscillation and alias a
            raw readout. An oscillation is a complex mode of the start-state
            Jacobian whose amplitude outlasts its own period; the refinement
            stops at ``_ANTIALIAS_MAX_VALUES`` saved values, and every
            decision is logged with the mode behind it. ``False`` takes the
            grid verbatim.
        seed, key:
            Randomness for stochastic reaction processes: ``key`` is a
            ``jax.random`` key, and ``seed`` builds one when ``key`` is
            None. A batched ``y0`` splits it per member, so replicates draw
            independent noise. No effect on a deterministic composite.

        Returns
        -------
        :class:`SchedulerResult`
        """
        rng_key = jax.random.PRNGKey(seed) if key is None else jnp.asarray(key)
        if isinstance(composite, RunPlan):
            conflicting = [
                n
                for n, v in (
                    ("t_span", t_span),
                    ("save_dt", save_dt),
                    ("adjoint", adjoint),
                )
                if v is not None
            ]
            if conflicting:
                raise TypeError(
                    f"run() got {conflicting} alongside a RunPlan, which "
                    "already fixes them. Build a new plan instead - the "
                    "resolution they feed (solver routing, save grid, "
                    "discontinuity times) is what a plan *is*."
                )
            return self._execute(
                composite, params_from=params_from, rng_key=rng_key
            )
        if params_from is not None:
            raise TypeError(
                "run() got params_from= without a RunPlan. It substitutes "
                "values into a plan's resolution; without a plan there is no "
                "resolution to reuse - pass the composite itself."
            )
        if t_span is None:
            raise TypeError("run() requires t_span unless given a RunPlan")
        y0 = composite.initial_state_vec()
        plan = self._plan_for(
            composite, t_span, macro_dt, y0, save_dt, adjoint, antialias
        )
        # The solver ladder. The stiffness verdict is measured at y0, so a
        # model that turns stiff along its trajectory runs its explicit
        # solver out of steps; a very stiff one at a loose tolerance runs
        # the fifth-order implicit solver out of its budget. Each failure
        # moves the failing groups one rung up, twice at most.
        for _ in range(3):
            try:
                result = self._execute(
                    plan, params_from=composite, rng_key=rng_key
                )
            except SolveFailed as exc:
                # A collapsed step size is a singularity, not stiffness: the
                # next rung would step across it and call that a solve.
                if exc.collapsed or not self._promote_failed(
                    plan, composite, macro_dt, str(exc), [exc.group]
                ):
                    raise
            else:
                ok = result.ok
                if isinstance(ok, jax.core.Tracer) or bool(jnp.all(ok)):
                    return result
                failed = [
                    g
                    for g, st in result.stats.items()
                    if isinstance(st, dict)
                    and "result" in st
                    and not isinstance(st["result"], str)
                    and not bool(
                        jnp.all(st["result"] == dfx.RESULTS.successful)
                    )
                ]
                failed = self._without_collapsed(plan, result, failed)
                if not self._promote_failed(
                    plan, composite, macro_dt, "result.ok is False", failed
                ):
                    return result
            plan = self._plan_for(
                composite, t_span, macro_dt, y0, save_dt, adjoint, antialias
            )
        return self._execute(plan, params_from=composite, rng_key=rng_key)

    def _without_collapsed(self, plan: RunPlan, result, failed: list) -> list:
        """``failed`` less the explicit groups whose every failed member
        collapsed its step size, each reported with the last time its
        trajectory was finite. Those stay failed: the next rung would step
        across the singularity and return a trajectory that means nothing."""
        keep = []
        for g in failed:
            st = result.stats[g]
            bad = st["result"] != dfx.RESULTS.successful
            if plan.integrators[g].stiff or not bool(
                jnp.all(~bad | st["step_collapsed"])
            ):
                keep.append(g)
                continue
            finite = jnp.all(
                jnp.isfinite(result.ys),
                axis=tuple(range(1, jnp.ndim(result.ys))),
            )
            reached = (
                float(result.ts[finite][-1]) if bool(finite.any()) else None
            )
            log.error(
                "group %r did not solve: %s on the explicit solver (%s of %s "
                "steps rejected), so the solution blows up in finite time "
                "- last finite saved time %s. Not re-running on %s, which "
                "can step across a singularity and return a finite "
                "trajectory that means nothing; read result.ys up to that "
                "time for the state that diverges.",
                g,
                STEP_COLLAPSE,
                int(jnp.max(st["num_rejected_steps"])),
                int(jnp.max(st["num_solver_steps"])),
                reached,
                type(self.implicit_solver).__name__,
            )
        return keep

    def _promote_failed(
        self, plan: RunPlan, composite, macro_dt, why: str, failed=None
    ) -> bool:
        """After a failed solve, move the failing groups (every group when
        the failure did not name one) one rung up the ladder — explicit to
        the implicit solver, the implicit solver to the lower-order one —
        and remember that as the composite's verdict, so the retry and every
        later run take it. False when no group can move (routing is pinned,
        or the failing groups are on the top rung already)."""
        if not self.auto_solver:
            return False
        candidates = [
            g for g in plan.integrators if failed is None or g in failed
        ]
        integ = dict(plan.integrators)
        moved = []
        for g in candidates:
            current = plan.integrators[g]
            if not current.stiff:
                integ[g] = GroupIntegrator(
                    self.implicit_solver,
                    self.controller,
                    stiff=True,
                    info=current.info,
                    max_steps=min(self.max_steps, LADDER_STEP_BUDGET),
                )
                moved.append((g, "explicit"))
            elif current.solver is self.implicit_solver:
                integ[g] = GroupIntegrator(
                    self.fallback_solver,
                    self.controller,
                    stiff=True,
                    info=current.info,
                )
                moved.append((g, type(self.implicit_solver).__name__))
        if not moved:
            return False
        state = composite.initial_state_vec(plan.keys)
        base = self._integrator_signature(
            composite, plan.groups, state, macro_dt
        )
        digest = _param_digest(composite)
        self._remember_verdict((base, digest), base, digest, integ)
        self._last_plan = None
        for g, came_from in moved:
            log.warning(
                "group %r did not solve on the %s solver (%s); re-running on "
                "%s and keeping that verdict for this composite. The "
                "stiffness verdict is measured at y0; this model is stiffer "
                "along its trajectory than it is there.",
                g,
                came_from,
                why[:120],
                type(integ[g].solver).__name__,
            )
        return True

    def sweep(
        self,
        composite: Composite,
        points: dict[str, Any],
        start: dict[str, Any] | None = None,
        **run_kwargs: Any,
    ) -> "SweepResult":
        """Run every point of a parameter sweep as one batched call.

        A sweep over parameters *is* the batch lane: each point becomes a
        member, so the whole grid costs one trace and one solve instead of
        one per point. Never loop :meth:`run` over parameter values.

        Parameters
        ----------
        points:
            ``{parameter_key: values}``, keyed as
            :meth:`Composite.with_params` keys it, every value an array of
            one entry per point. :func:`hallsim.sweep.grid` builds these
            from axes; :func:`hallsim.sweep.points_from_variants` reads
            them off composite variants when a point is a setting rather
            than a value.
        start:
            The state to start every point from, ``{path: value}`` over the
            composite's own initial state. A scalar is used for every point;
            an array of one entry per point gives each point its own, which
            is how a second stretch continues from a first one's
            :attr:`~hallsim.sweep.SweepResult.final`.
        run_kwargs:
            Passed to :meth:`run` — ``t_span``, ``macro_dt``, ``save_dt``
            and the rest.

        Returns
        -------
        :class:`hallsim.sweep.SweepResult`, whose trajectories are indexed
        point-first.

        Notes
        -----
        Members share one adaptive step controller, so a grid whose points
        differ widely in stiffness steps at its stiffest point's size
        throughout. On such a composite the batch saves little; it is still
        the correct way to express the sweep.
        """
        from hallsim.sweep import SweepResult

        if not points:
            raise ValueError(
                "a sweep needs at least one swept parameter; for a single "
                "run use run()."
            )
        rows = {k: np.atleast_1d(np.asarray(v)) for k, v in points.items()}
        sizes = {k: v.shape[0] for k, v in rows.items()}
        if len(set(sizes.values())) != 1:
            raise ValueError(
                f"every swept parameter needs one value per point, got "
                f"{sizes}. hallsim.sweep.grid() lays out a product."
            )
        n = next(iter(sizes.values()))

        def per_point(path, value):
            arr = np.atleast_1d(np.asarray(value, dtype=float))
            if arr.shape == (1,):
                return np.full(n, float(arr[0]))
            if arr.shape != (n,):
                raise ValueError(
                    f"start path {path!r} has shape {arr.shape}: a start is "
                    f"one value for every point, or one for all {n}."
                )
            return arr

        keys = composite.store_keys()
        base = np.asarray(composite.initial, dtype=float)
        if base.shape[:-1] not in ((), (1,), (n,)):
            per_point(keys[0], base[..., 0])
        base = np.broadcast_to(base.reshape(-1, len(keys)), (n, len(keys)))
        result = self.run(
            composite.with_member_params(rows)
            .with_initial(base)
            .with_initial(
                {p: per_point(p, v) for p, v in (start or {}).items()}
            ),
            **run_kwargs,
        )
        return SweepResult(result=result, points=rows)

    def plan(
        self,
        composite: Composite,
        t_span: tuple[float, float],
        macro_dt: float = 1.0,
        save_dt: float | None = None,
        adjoint: dfx.AbstractAdjoint | None = None,
        antialias: bool = True,
    ) -> RunPlan:
        """Resolve a run without executing it.

        Returns the :class:`RunPlan` :meth:`run` would build — groups, coupling
        mode, per-group solver, anti-aliased ``save_dt``, discontinuity times
        and traced core. Hold one and pass it to :meth:`run` to reuse the
        resolution across many initial conditions or parameter values, which is
        what makes a sweep cheap; ``repr`` it to see what was chosen.

        The stiffness verdict is measured at the composite's start. Reusing
        the plan across other starts or parameters asserts the verdict holds
        there too.
        """
        y0 = composite.initial_state_vec()
        return self._plan_for(
            composite, t_span, macro_dt, y0, save_dt, adjoint, antialias
        )

    def _plan_for(
        self, composite, t_span, macro_dt, y0, save_dt, adjoint, antialias
    ) -> RunPlan:
        """The plan for this call, reusing the last one when it still applies.

        A one-entry memo, not a dictionary: the key only has to be
        *conservative* -- any doubt re-plans -- where a growing cache's key has
        to be *complete* or it hands one composite's resolution to another.
        That is the whole reason the artefacts moved onto a plan, so the memo
        is deliberately the weakest thing that keeps a sweep loop off the
        re-tracing path.
        """
        # The adjoint the run will actually use, not the one asked for: a
        # forward-mode trace swaps in ForwardMode, and a plan built eagerly
        # carries a custom_vjp that a later jvp through a memo hit cannot use.
        resolved = (
            adjoint
            if adjoint is not None
            else self._resolve_adjoint(composite, y0)
        )
        key = (
            composite.structural_fingerprint(),
            _param_digest(composite),
            tuple(float(t) for t in t_span),
            float(macro_dt),
            None if save_dt is None else float(save_dt),
            type(resolved).__name__,
            bool(antialias),
            (tuple(jnp.shape(y0)), str(jnp.asarray(y0).dtype)),
        )
        cached = self._last_plan
        if cached is not None and cached[0] == key:
            return cached[1]
        plan = self._build_plan(
            composite, t_span, macro_dt, y0, save_dt, adjoint, antialias
        )
        # A plan built under an outer trace closes over that trace's tracers,
        # which would escape it on reuse.
        if not any(
            isinstance(leaf, jax.core.Tracer)
            for leaf in jax.tree_util.tree_leaves((composite, y0))
        ):
            self._last_plan = (key, plan)
        return plan

    def _reject_unsupported_batch(
        self, composite, state, keys, compiled: bool
    ) -> None:
        """Refuse a batched ``y0`` on the paths that cannot carry a batch axis.

        These branch on Python ``bool()``/``float()`` of the state, which would
        crash under vmap or silently collapse the batch axis — and a collapsed
        batch reads as a legitimate null result, every member following the
        same trajectory.
        """
        if state.ndim <= 1:
            return
        blockers = []
        if composite.member_params and not compiled:
            blockers.append(
                "per-member parameters are mapped by the compiled lanes "
                "only, and this configuration runs eagerly"
            )
        if composite.stochastic_processes() and not compiled:
            blockers.append(
                "stochastic reaction processes on an eager (non-scan) "
                "configuration require an unbatched state"
            )
        only_assigned = _batch_varies_only_on_assigned(composite, state, keys)
        if only_assigned:
            blockers.append(
                f"per-member values only on ASSIGNED paths {only_assigned} "
                "(an assignment is recomputed from its own process "
                "every step, so those values are overwritten before "
                "anything reads them; with every integrated state "
                "identical across members, every member would run "
                "identically)"
            )
        if blockers:
            raise ValueError(
                f"A batched start of shape {tuple(state.shape)} is not "
                "supported with: " + "; ".join(blockers) + ". "
                "Run unbatched, drop the blocking feature, or vmap "
                "Scheduler.run from outside - over the seed as well as the "
                "start when a process is stochastic, or every member draws "
                "the same noise."
            )

    def verify_plan(
        self, plan: RunPlan, composite: Composite
    ) -> dict[str, tuple[bool, bool]]:
        """Did the plan's routing verdict survive to ``composite``'s values?

        Reusing a plan across a sweep or a fit asserts the stiffness verdict is
        stable over the values walked. This measures it: ``{group: (planned,
        actual)}`` for every group whose verdict moved, empty when none did.
        Run it at the end of a fit against the fitted parameters.
        """
        fresh = self._resolve_integrators(
            composite,
            plan.groups,
            composite.initial_state_vec(plan.keys),
            plan.t_span[0],
            plan.macro_dt,
        )
        return {
            g: (plan.integrators[g].stiff, fresh[g].stiff)
            for g in plan.groups
            if plan.integrators[g].stiff != fresh[g].stiff
        }

    def _build_plan(
        self, composite, t_span, macro_dt, y0, save_dt, adjoint, antialias
    ) -> RunPlan:
        t0, t1 = t_span
        adjoint = (
            adjoint
            if adjoint is not None
            else self._resolve_adjoint(composite, y0)
        )
        # Discontinuities the solver should land on exactly rather than
        # resolve by adaptive step-rejection.
        jump_ts = self._collect_jump_ts(composite, t0, t1)

        # Flat state layout, pinned for the whole run. Batched y0 is
        # (batch, n_vars); the batch axis rides through every group's solve.
        keys = composite.store_keys()
        state = composite.initial_state_vec(keys)
        members = composite.member_count()
        if members is not None and (
            state.ndim != 2 or state.shape[0] != members
        ):
            raise ValueError(
                f"per-member parameters {composite.member_params} carry "
                f"{members} members, so the start must be batched to "
                f"({members}, n_vars); got shape {tuple(state.shape)}."
            )

        groups = self.manual_groups or composite.auto_groups()
        stochastic_procs = composite.stochastic_processes()
        discrete_procs = composite.discrete_processes()
        event_procs = composite.event_processes()

        # If no groups and no discrete/event, single-group fallback
        if not groups and not discrete_procs and not event_procs:
            continuous = composite.continuous_processes()
            if continuous:
                groups = {"default": list(continuous.keys())}

        coupling = self._effective_coupling(composite, groups, keys)
        integrators = self._resolve_integrators(
            composite, groups, state, t0, macro_dt
        )
        requested_save_dt = (
            save_dt
            if save_dt is not None
            else (t1 - t0) / max(1, self._DEFAULT_SAVE_SAMPLES - 1)
        )
        save_dt = (
            self._resolve_save_dt(
                self._group_oscillations(
                    composite, groups, integrators, state, t0, macro_dt
                ),
                requested_save_dt,
                span=t1 - t0,
                width=math.prod(state.shape),
                defaulted=save_dt is None,
            )
            if antialias
            else requested_save_dt
        )

        # Fast path: one diffeqsolve over the full span, so the adaptive
        # stepper sizes its steps once instead of restarting per macro step.
        fast_path_eligible = (
            len(groups) == 1
            and not discrete_procs
            and not event_procs
            and self.splitting == "lie"
            and coupling == "frozen"
            and not stochastic_procs
        )
        if self.fixed_dt is not None and jump_ts is not None:
            # A fixed step is never clipped, so every jump has to lie on the
            # step grid of the lane that runs: the solve restarts at t0 on
            # the fast path and at every macro step elsewhere.
            restart = (t1 - t0) if fast_path_eligible else macro_dt
            steps = (
                tuple(self.fixed_dt.values())
                if isinstance(self.fixed_dt, dict)
                else (self.fixed_dt,)
            )
            off = sorted(
                {
                    float(j)
                    for j in jump_ts
                    for dt in steps
                    if not _on_step_grid(float(j) - t0, restart, float(dt))
                }
            )
            if off:
                raise ValueError(
                    f"fixed_dt cannot step onto discontinuities at {off}: a "
                    "fixed step is never clipped, so every jump must be a "
                    "whole number of steps from where the solve restarts "
                    "(the span's start on the single-group fast path, each "
                    "macro step otherwise). Choose fixed_dt or macro_dt so "
                    "it is, or run adaptively."
                )
        # The fast path's window is the span; every other lane solves one
        # macro step at a time.
        integrators = self._lockstep_budget(
            integrators, (t1 - t0) if fast_path_eligible else macro_dt
        )
        steps_key = (
            None
            if is_traced(t0, t1)
            else (
                self._integrator_signature(composite, groups, state, macro_dt),
                float(t0),
                float(t1),
                fast_path_eligible,
            )
        )
        # Only a traced run has a reverse pass to size; an eager one keeps
        # the plan it measured with, and so its compiled program.
        if is_traced(*jax.tree_util.tree_leaves((composite, state))):
            integrators = self._checkpoint_budget(integrators, steps_key)
        # Scan path: a statically-known macro-step count, so the whole
        # multi-group run is one lax.scan — bounded compile, reverse-mode
        # memory flat in macro-step count.
        scan_eligible = (
            coupling in ("frozen", "interpolated")
            and not self.debug
            and not self.progress
            and (
                not (discrete_procs or event_procs)
                or (
                    self.splitting == "lie"
                    and coupling == "frozen"
                    and self.waveform_sweeps == 1
                )
            )
        )
        self._reject_unsupported_batch(
            composite,
            state,
            keys,
            compiled=fast_path_eligible or scan_eligible,
        )
        core = (
            self._continuous_core(
                composite,
                groups,
                integrators,
                keys,
                t0,
                t1,
                macro_dt,
                save_dt,
                adjoint,
                coupling,
                fast=fast_path_eligible,
                state=state,
                jump_ts=jump_ts,
                stochastic_procs=stochastic_procs,
                discrete_procs=discrete_procs,
                event_procs=event_procs,
            )
            if (fast_path_eligible or scan_eligible)
            else None
        )
        return RunPlan(
            composite=composite,
            t_span=(t0, t1),
            macro_dt=macro_dt,
            keys=keys,
            groups=groups,
            coupling=coupling,
            integrators=integrators,
            save_dt=save_dt,
            requested_save_dt=requested_save_dt,
            jump_ts=jump_ts,
            adjoint=adjoint,
            fast=fast_path_eligible,
            core=core,
            state_shape=tuple(state.shape),
            state_dtype=state.dtype,
            steps_key=steps_key,
        )

    def _execute(
        self,
        plan: RunPlan,
        params_from: Composite | None = None,
        rng_key: jax.Array | None = None,
    ) -> SchedulerResult:
        """Run a resolved :class:`RunPlan` from its composite's start, or
        from ``params_from``'s when values are substituted."""
        if rng_key is None:
            rng_key = jax.random.PRNGKey(0)
        composite = plan.composite
        if params_from is not None and params_from is not plan.composite:
            want = plan.composite.structural_fingerprint()
            got = params_from.structural_fingerprint()
            if got != want:
                raise ValueError(
                    "params_from= must match the plan's structure - only "
                    "parameter values may differ. "
                    + _fingerprint_difference(want, got)
                    + " Build a plan for this composite instead."
                )
            composite = params_from
        keys, groups = plan.keys, plan.groups
        t0, t1 = plan.t_span
        macro_dt, save_dt = plan.macro_dt, plan.save_dt
        coupling, adjoint = plan.coupling, plan.adjoint
        integrators = plan.integrators
        state = composite.initial_state_vec(keys)
        self._reject_unsupported_batch(
            composite, state, keys, compiled=plan.core is not None
        )
        key_to_idx = {k: i for i, k in enumerate(keys)}
        stochastic_procs = composite.stochastic_processes()
        if len(stochastic_procs) > 1:
            raise NotImplementedError(
                "Scheduler currently supports one stochastic reaction "
                "process per composite; multiple stochastic groups need "
                "explicit coupling semantics."
            )
        discrete_procs = composite.discrete_processes()
        event_procs = composite.event_processes()

        if plan.core is not None:
            core = plan.core
            if tuple(state.shape) != plan.state_shape:
                # A plan fixes numerical routing, but y0 may switch between
                # one member and a population. The compiled core's vmap
                # wrapper was selected from the planning state's rank.
                core = self._continuous_core(
                    composite,
                    groups,
                    integrators,
                    keys,
                    t0,
                    t1,
                    macro_dt,
                    save_dt,
                    adjoint,
                    coupling,
                    fast=plan.fast,
                    state=state,
                    jump_ts=plan.jump_ts,
                    stochastic_procs=stochastic_procs,
                    discrete_procs=discrete_procs,
                    event_procs=event_procs,
                )
            ts, ys, dyn = core(composite, state, rng_key)
            self._note_steps(plan.steps_key, dyn)
            compiled_events = dyn.pop("_events", None)
            events = []
            if compiled_events is not None:
                event_times, event_fired, event_deltas, event_names = (
                    compiled_events
                )
                if isinstance(event_fired, jax.core.Tracer):
                    # Under a trace (a jitted loss) the deltas were applied
                    # inside the scan; the eager record needs concrete
                    # values, so there is none to build here.
                    pass
                elif event_fired.ndim == 2:
                    for i, name in enumerate(event_names):
                        for j in range(event_fired.shape[0]):
                            if bool(event_fired[j, i]):
                                delta = {
                                    keys[k]: event_deltas[j, i, k]
                                    for k in range(len(keys))
                                    if bool(event_deltas[j, i, k] != 0)
                                }
                                events.append(
                                    EventRecord(
                                        time=float(event_times[j, i]),
                                        process=name,
                                        delta=delta,
                                    )
                                )
                else:
                    for i, name in enumerate(event_names):
                        for j in range(event_fired.shape[1]):
                            members = np.asarray(event_fired[:, j, i])
                            if members.any():
                                first = int(np.flatnonzero(members)[0])
                                delta = {
                                    keys[k]: event_deltas[first, j, i, k]
                                    for k in range(len(keys))
                                    if bool(event_deltas[first, j, i, k] != 0)
                                }
                                events.append(
                                    EventRecord(
                                        time=float(event_times[first, j, i]),
                                        process=name,
                                        delta=delta,
                                        members=members,
                                    )
                                )
            stats = {
                g: {
                    **values,
                    **(
                        {
                            "solver": type(integrators[g].solver).__name__,
                            "stiff": integrators[g].stiff,
                        }
                        if g in integrators
                        else {}
                    ),
                }
                for g, values in dyn.items()
            }
            ys = self._guard(ys, stats, integrators, keys)
            return SchedulerResult(
                ts=ts,
                ys=ys,
                keys=keys,
                events=events,
                stats=_attach_diagnosis(stats, ys),
                frozen=composite.frozen_paths(),
            )

        jump_ts = plan.jump_ts

        # Per-group RHS, plus the indices each group writes — interpolated
        # coupling splices the previous group's state at those positions.
        group_rhs: dict[str, Any] = {}
        group_write_idxs: dict[str, jnp.ndarray] = {}
        for gname, proc_names in groups.items():
            fn, _ = composite.build_rhs(proc_names)
            group_rhs[gname] = fn
            group_write_idxs[gname] = composite.evolved_columns(
                proc_names, keys
            )
        stochastic_idxs = {
            name: (
                _build_proc_index_maps(
                    proc, composite.topology[name], key_to_idx
                )[0],
                tuple(
                    (port, key_to_idx[path])
                    for port, port_spec in proc.ports_schema().items()
                    if port_spec.role in (PortRole.EVOLVED, PortRole.EXCLUSIVE)
                    for path in as_paths(composite.topology[name][port])
                ),
            )
            for name, proc in stochastic_procs.items()
        }
        discrete_idxs = {
            name: _build_proc_index_maps(
                proc, composite.topology[name], key_to_idx
            )
            for name, proc in discrete_procs.items()
        }
        event_idxs = {
            name: _build_proc_index_maps(
                proc, composite.topology[name], key_to_idx
            )
            for name, proc in event_procs.items()
        }

        was_active: dict[str, Any] = {
            n: _met_at_start(proc, t0, state, event_idxs[n][0])
            for n, proc in event_procs.items()
        }

        save_dt = save_dt or macro_dt
        trajectory_ts: list[float] = [t0]
        trajectory_snapshots: list[jnp.ndarray] = [state]
        last_save_t = t0
        events: list[EventRecord] = []

        # Carries each group's first failed RESULTS code so a non-converging
        # composite stays inspectable through the API under throw=False.
        stats: dict[str, Any] = {
            gname: {
                "num_macro_steps": 0,
                **_Tally.empty(1).stats(0),
                "solver": type(integrators[gname].solver).__name__,
                "stiff": integrators[gname].stiff,
            }
            for gname in groups
        }
        for name in stochastic_procs:
            stats[name] = {
                "num_events": 0,
                "result": "not_started",
                "solver": "GillespieDirect",
                "stochastic": True,
            }

        def _record(gname: str, diag) -> None:
            result, n_steps, n_rej = diag
            st = stats[gname]
            tally = _Tally(
                jnp.asarray(st["num_solver_steps"])[None],
                jnp.asarray(st["num_rejected_steps"])[None],
                (st["result"],),
                jnp.asarray(st["step_collapsed"])[None],
            ).add(0, n_steps, n_rej, result)
            st.update(tally.stats(0))
            # A concrete failure stops the loop here; a traced one is
            # guarded once, on the trajectory this lane returns.
            if not is_traced(*tally):
                self._guard(state, {gname: st}, integrators, keys)

        n_macro = int((t1 - t0) / macro_dt) + 1
        pbar = None
        if self.progress:
            try:
                from tqdm import tqdm

                pbar = tqdm(
                    total=n_macro, desc="Scheduler", unit="step", leave=False
                )
            except ImportError:
                pbar = None

        # Each group's settled step size warm-starts the next macro step, so
        # the controller doesn't restart from self.dt0 every time.
        group_dt0_hint: dict[str, float] = {}

        t = t0
        while t < t1 - _TIME_EPS:
            t_next = min(t + macro_dt, t1)
            if jump_ts is not None:
                # A known discontinuity — a forcing edge, a time-triggered
                # event — is a sync point too, so an event pair inside one
                # macro step is seen and fires where it is due.
                ahead = jump_ts[jump_ts > t + _TIME_EPS]
                if ahead.size and ahead[0] < t_next - _TIME_EPS:
                    t_next = float(ahead[0])

            if self.splitting == "strang" and len(group_rhs) > 1:
                t_mid = t + (t_next - t) / 2.0
                items = list(group_rhs.items())
                for gname, rhs_fn in items:
                    state, last_dt, diag = self._solve_group(
                        rhs_fn,
                        state,
                        group_write_idxs[gname],
                        keys,
                        t,
                        t_mid,
                        integ=integrators[gname],
                        adjoint=adjoint,
                        group_name=gname,
                        dt0_hint=group_dt0_hint.get(gname),
                        jump_ts=jump_ts,
                    )
                    group_dt0_hint[gname] = last_dt
                    stats[gname]["num_macro_steps"] += 1
                    _record(gname, diag)
                for gname, rhs_fn in reversed(items):
                    state, last_dt, diag = self._solve_group(
                        rhs_fn,
                        state,
                        group_write_idxs[gname],
                        keys,
                        t_mid,
                        t_next,
                        integ=integrators[gname],
                        adjoint=adjoint,
                        group_name=gname,
                        dt0_hint=group_dt0_hint.get(gname),
                        jump_ts=jump_ts,
                    )
                    group_dt0_hint[gname] = last_dt
                    stats[gname]["num_macro_steps"] += 1
                    _record(gname, diag)
            else:  # Lie: sequential, one pass
                # Every group solved this window, not just the previous one —
                # they share the window and its grid, so their dense outputs
                # concatenate into one interpolant.
                names = list(group_rhs)
                state_in = state
                last_sweep: dict[str, jnp.ndarray] = {}
                for _sweep in range(self.waveform_sweeps):
                    state = state_in  # every sweep re-solves the same window
                    solved_ys: list[jnp.ndarray] = []
                    solved_idx: list[jnp.ndarray] = []
                    for gpos, (gname, rhs_fn) in enumerate(group_rhs.items()):
                        if coupling == "interpolated":
                            # Groups before this one from this sweep, groups
                            # after it from the last -- the second half is the
                            # backward edge a one-pass split never sees.
                            segs_y = list(solved_ys)
                            segs_i = list(solved_idx)
                            for later in names[gpos + 1 :]:
                                if later in last_sweep:
                                    segs_y.append(last_sweep[later])
                                    segs_i.append(group_write_idxs[later])
                            # Array bounds: a float here is baked into the
                            # next group's compiled fill as a constant, and
                            # every macro window would compile anew.
                            prev = (
                                (
                                    jnp.asarray(t, dtype=float),
                                    jnp.asarray(t_next, dtype=float),
                                    jnp.concatenate(segs_y, axis=-1),
                                )
                                if segs_y
                                else None
                            )
                            state, interp_out, last_dt, diag = (
                                self._solve_group_interpolated(
                                    rhs_fn,
                                    state,
                                    group_write_idxs[gname],
                                    t,
                                    t_next,
                                    prev,
                                    (
                                        jnp.concatenate(segs_i)
                                        if segs_i
                                        else None
                                    ),
                                    integ=integrators[gname],
                                    adjoint=adjoint,
                                    dt0_hint=group_dt0_hint.get(gname),
                                    jump_ts=jump_ts,
                                )
                            )
                            group_dt0_hint[gname] = last_dt
                            _record(gname, diag)
                            solved_ys.append(interp_out[2])
                            solved_idx.append(group_write_idxs[gname])
                            last_sweep[gname] = interp_out[2]
                        else:
                            state, last_dt, diag = self._solve_group(
                                rhs_fn,
                                state,
                                group_write_idxs[gname],
                                keys,
                                t,
                                t_next,
                                integ=integrators[gname],
                                adjoint=adjoint,
                                group_name=gname,
                                dt0_hint=group_dt0_hint.get(gname),
                                jump_ts=jump_ts,
                            )
                            group_dt0_hint[gname] = last_dt
                            _record(gname, diag)
                        stats[gname]["num_macro_steps"] += 1

            if stochastic_procs:
                from hallsim.stochastic import simulate_ssa

                materialised = Composite._apply_assignments(
                    composite.assignment_pass(),
                    t,
                    state,
                )
                for proc_name, proc in stochastic_procs.items():
                    read_pairs, write_pairs = stochastic_idxs[proc_name]
                    view = {
                        port: materialised[..., idx]
                        for port, idx in read_pairs
                    }
                    process_y0 = {
                        species: float(view[species])
                        for species in proc._species_names
                    }
                    process_y0.update(
                        {
                            port: float(value)
                            for port, value in view.items()
                            if port not in process_y0
                        }
                    )
                    rng_key, window_key = jax.random.split(rng_key)
                    ssa = simulate_ssa(
                        proc,
                        t_span=(t, t_next),
                        y0=process_y0,
                        key=window_key,
                        max_events=10_000_000,
                    )
                    for species, value in zip(
                        proc._species_names, ssa.states[-1]
                    ):
                        if species in proc._species_inputs:
                            continue
                        if species not in view:
                            continue
                        path_idx = next(
                            idx for port, idx in write_pairs if port == species
                        )
                        state = state.at[path_idx].set(value)
                    stats[proc_name]["num_events"] += int(
                        ssa.reaction_indices.size
                    )
                    stats[proc_name]["result"] = "successful"

            for proc_name, proc in discrete_procs.items():
                if self._is_due(t, t_next, proc.dt_step):
                    read_pairs, write_pairs = discrete_idxs[proc_name]
                    view = {p: state[..., i] for p, i in read_pairs}
                    delta = proc.update(t_next, view)
                    state = _apply_delta(state, delta, write_pairs)

            for proc_name, proc in event_procs.items():
                read_pairs, write_pairs = event_idxs[proc_name]
                view = {p: state[..., i] for p, i in read_pairs}
                # One verdict per member: an edge fires for the members whose
                # condition just turned True, and only their deltas land.
                cond = jnp.asarray(proc.condition(t_next, view), dtype=bool)
                fire = cond & ~jnp.asarray(was_active[proc_name], dtype=bool)
                # Under a trace the verdict is not concrete: the masked delta
                # lands every window (zero where nothing fired) and no record
                # is kept; the record needs concrete values.
                traced = is_traced(fire)
                if traced or bool(jnp.any(fire)):
                    delta = {
                        port: jnp.where(fire, v, 0.0)
                        for port, v in proc.handler(t_next, view).items()
                    }
                    state = _apply_delta(state, delta, write_pairs)
                if not traced and bool(jnp.any(fire)):
                    routed = {
                        keys[idx]: delta[port]
                        for port, idx in write_pairs
                        if port in delta
                    }
                    events.append(
                        EventRecord(
                            time=float(t_next),
                            process=proc_name,
                            delta=routed,
                            members=np.asarray(fire) if fire.ndim else None,
                        )
                    )
                was_active[proc_name] = cond

            t = t_next
            if pbar is not None:
                pbar.update(1)

            if t - last_save_t >= save_dt - _TIME_EPS or t >= t1 - _TIME_EPS:
                trajectory_ts.append(t)
                trajectory_snapshots.append(state)
                last_save_t = t

        if pbar is not None:
            pbar.close()

        ts = jnp.array(trajectory_ts)
        ys = jnp.stack(trajectory_snapshots)
        ys = self._guard(
            composite.materialize_assigned(ts, ys), stats, integrators, keys
        )

        return SchedulerResult(
            ts=ts,
            ys=ys,
            keys=keys,
            events=events,
            stats=_attach_diagnosis(stats, ys),
            frozen=composite.frozen_paths(),
        )

    def _continuous_core(
        self,
        composite,
        groups,
        integrators,
        keys,
        t0,
        t1,
        macro_dt,
        save_dt,
        adjoint,
        coupling,
        *,
        fast,
        state,
        jump_ts,
        stochastic_procs=None,
        discrete_procs=None,
        event_procs=None,
    ):
        """Compiled ``(composite, y0) -> (ts, ys, per_group_stats)`` for the
        continuous paths, cached by structure.

        The caller resolves groups, coupling, integrators and the save grid
        eagerly — stiffness routing needs a concrete Jacobian — and this
        captures them, so only ``composite`` (its parameter arrays) and ``y0``
        cross the trace boundary. Without the cache each call rebuilds a jaxpr
        containing one ``diffeqsolve`` per group per macro step, which costs
        hundreds of ms while reporting zero recompiles.
        """
        sig = (
            composite.structural_fingerprint(),
            tuple(sorted((g, tuple(sorted(p))) for g, p in groups.items())),
            coupling,
            self.waveform_sweeps,
            self.splitting,
            bool(fast),
            float(t0),
            float(t1),
            float(macro_dt),
            None if save_dt is None else float(save_dt),
            type(adjoint).__name__,
            tuple(
                type(integrators[g].solver).__name__ for g in sorted(groups)
            ),
            tuple(
                (
                    bool(integrators[g].stiff),
                    integrators[g].max_steps,
                    integrators[g].checkpoints,
                )
                for g in sorted(groups)
            ),
            tuple(state.shape),
            str(state.dtype),
            (None if jump_ts is None else tuple(float(t) for t in jump_ts)),
            tuple(sorted(stochastic_procs or {})),
        )
        cached = _CORE_MEMORY.get((self._config, sig))
        if cached is not None:
            _CORE_MEMORY.move_to_end((self._config, sig))
            return cached

        if discrete_procs or event_procs:

            def core(comp, y0, rng_key=None):
                return self._run_scan_hybrid(
                    comp,
                    groups,
                    integrators,
                    y0,
                    keys,
                    t0,
                    t1,
                    macro_dt,
                    save_dt,
                    adjoint,
                    jump_ts,
                    discrete_procs or {},
                    event_procs or {},
                )

            if state.ndim > 1:
                fn = self._per_member(
                    core,
                    bool(stochastic_procs),
                    composite,
                    all(
                        isinstance(i.controller, dfx.ConstantStepSize)
                        for i in integrators.values()
                    ),
                )
            else:
                fn = eqx.filter_jit(core)
            if not any(
                isinstance(leaf, jax.core.Tracer)
                for leaf in jax.tree_util.tree_leaves((composite, state))
            ):
                _remember_core((self._config, sig), fn)
            return fn

        if fast:
            (gname,) = groups
            (proc_names,) = groups.values()
            save_ts = self._save_grid(
                t0, t1, save_dt if save_dt is not None else macro_dt
            )

            own = composite.evolved_columns(proc_names, keys)
            # Decided here, where the grid is concrete: inside the core a
            # closed-over array may already be a tracer.
            on_grid = integrators[gname].lockstep_steps is not None and (
                self._saves_on_grid(save_ts, t0, t1, self._fixed_step(gname))
            )

            def core(comp, y0, rng_key=None):
                integ = integrators[gname]
                rhs_fn, _ = comp.build_rhs(proc_names)
                sol, ys = self._reduced_solve(
                    rhs_fn,
                    y0,
                    own,
                    t0,
                    t1,
                    integ,
                    adjoint,
                    dfx.SaveAt(ts=save_ts),
                    group_name=gname,
                    jump_ts=jump_ts,
                    grid_saves=on_grid,
                )
                # ASSIGNED ports aren't integrated, so their saved columns
                # hold a stale initial value until recomputed per saved state.
                ys = comp.materialize_assigned(sol.ts, ys)
                return (
                    sol.ts,
                    ys,
                    {
                        gname: {
                            "num_macro_steps": 1,
                            **_Tally.empty(1)
                            .add(
                                0,
                                sol.stats["num_steps"],
                                sol.stats["num_rejected_steps"],
                                sol.result,
                            )
                            .stats(0),
                        }
                    },
                )

        else:

            def core(comp, y0, rng_key=None):
                return self._run_scan_continuous(
                    comp,
                    groups,
                    integrators,
                    y0,
                    keys,
                    t0,
                    t1,
                    macro_dt,
                    save_dt,
                    adjoint,
                    coupling,
                    jump_ts,
                    stochastic_procs or {},
                    rng_key,
                )

        if state.ndim > 1:
            fn = self._per_member(
                core,
                bool(stochastic_procs),
                composite,
                all(
                    isinstance(i.controller, dfx.ConstantStepSize)
                    for i in integrators.values()
                ),
            )
        else:
            fn = eqx.filter_jit(core)
        # Only cache a core built eagerly. Built under an outer trace it can
        # close over that trace's tracers, which would escape it on reuse.
        if not any(
            isinstance(leaf, jax.core.Tracer)
            for leaf in jax.tree_util.tree_leaves((composite, state))
        ):
            _remember_core((self._config, sig), fn)
        return fn

    def _batch_workers(self) -> int:
        """Host threads a threaded batch may use, bounded by the cores this
        process is actually allowed to run on."""
        if self.max_batch_workers is not None:
            return max(1, int(self.max_batch_workers))
        affinity = getattr(os, "sched_getaffinity", None)
        if affinity is not None:
            return max(1, len(affinity(0)))
        return max(1, os.cpu_count() or 1)

    def _chunk_width(
        self, y0, lockstep: bool = False, comp=None
    ) -> int | None:
        """Members per vectorized pass, or None to run the batch whole.

        Chunking trades vectorisation for a tighter trip count, which pays on
        a CPU and costs on an accelerator, where one device runs the batch and
        extra passes are extra launches. A lockstep run has one trip count
        for every member, so it is never chunked unless asked; nor is a
        traced one — the start, or the composite's parameters under a
        transformation — since its passes would be inlined into the
        caller's trace, each with its own copy of the solve.
        """
        if self.batch_chunk is not None:
            return int(self.batch_chunk) or None
        if lockstep or is_traced(*jax.tree_util.tree_leaves((comp, y0))):
            return None
        return DEFAULT_BATCH_CHUNK if self._platform(y0) == "cpu" else None

    @staticmethod
    def _platform(y0) -> str | None:
        """Backend the batch lives on, or None if it will not say."""
        devices = getattr(y0, "devices", None)
        if devices is None:
            return None
        try:
            return next(iter(devices())).platform
        except (StopIteration, RuntimeError, AttributeError):
            return None

    def _threaded_batch(self, stochastic: bool, y0, *values) -> bool:
        """Which lane this call takes.

        Threads run Python, so a traced call takes the vectorized lane
        whatever the mode asks for. ``auto`` also stays vectorized off the
        CPU: host threads win by giving each member its own core, and an
        accelerator has one device for all of them, so N threads there buy
        N times the launch overhead and nothing else. ``"threaded"`` is an
        explicit choice and is honored wherever it is asked for.
        """
        if self.batch_mode == "vectorized":
            return False
        if is_traced(*jax.tree_util.tree_leaves((y0, values))):
            return False
        if self.batch_mode == "threaded":
            return True
        return stochastic and self._platform(y0) == "cpu"

    def _per_member(
        self, core, stochastic: bool, composite: Composite, lockstep: bool
    ):
        """Map a single-member ``core`` over the leading batch axis of the
        state and of ``composite``'s declared per-member parameters.

        Batch members are independent, and the state layout has to say so: as
        one flat ``(batch, n_vars)`` state an implicit solver treats it as a
        single unknown vector and factorizes a dense ``(batch·n_vars)²``
        Jacobian, cubic in population size. Per member the solve is
        ``n_vars``-sized, which is the block structure the Jacobian already
        has. ``ys`` keeps the ``(n_time, batch, n_vars)`` layout; per-group
        stats come back per-member. The key is split per member, so
        stochastic replicates draw independent noise.

        Two lanes, chosen per call rather than per build, since a core built
        eagerly may still be called under a later trace. *Vectorized* is one
        program over every member, which shares work across lanes and is what
        a batched ODE wants. *Threaded* is one compiled single-member program
        per host thread, which a Gillespie batch wants instead: its event
        loop steps every lane per event on a single core, so vectorized
        members serialize while threaded ones do not (32 cells, 58.1 s
        vectorized against 12.8 s threaded; docs/benchmarks.md §6).
        """
        mapped = eqx.filter_jit(
            eqx.filter_vmap(
                core,
                in_axes=(composite.member_axes(), eqx.if_array(0), 0),
                out_axes=(eqx.if_array(0), eqx.if_array(1), eqx.if_array(0)),
            )
        )
        single = eqx.filter_jit(core)

        def vectorized(comp, y0, rng_key):
            keys = jax.random.split(rng_key, y0.shape[0])
            width = self._chunk_width(y0, lockstep, comp)
            if width is None or y0.shape[0] <= width:
                ts, ys, stats = mapped(comp, y0, keys)
                return ts[0], ys, stats
            # Keys are split over the whole population first, so a member
            # draws the same noise whatever the chunking.
            passes = [
                mapped(
                    comp.member(slice(i, i + width)),
                    y0[i : i + width],
                    keys[i : i + width],
                )
                for i in range(0, y0.shape[0], width)
            ]
            ys = jnp.concatenate([p[1] for p in passes], axis=1)
            stats = jax.tree_util.tree_map(
                lambda *xs: (
                    jnp.concatenate(xs, axis=0)
                    if eqx.is_array(xs[0]) and jnp.ndim(xs[0]) > 0
                    else xs[0]
                ),
                *[p[2] for p in passes],
            )
            return passes[0][0][0], ys, stats

        compiled = threading.Event()

        def member(comp, y0, keys, i):
            return jax.block_until_ready(
                single(comp.member(i), y0[i], keys[i])
            )

        def threaded(comp, y0, rng_key):
            keys = jax.random.split(rng_key, y0.shape[0])
            pending = list(range(len(keys)))
            out = []
            if not compiled.is_set():
                # Entering an uncompiled core from N threads traces and
                # compiles it N times, so the first call pays one member
                # alone to populate the cache the rest hit. Once only: doing
                # it every call costs a whole member of the sample.
                out.append(member(comp, y0, keys, pending.pop(0)))
                compiled.set()
            if pending:
                workers = min(len(pending), self._batch_workers())
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    out += list(
                        pool.map(lambda i: member(comp, y0, keys, i), pending)
                    )
            ys = jnp.stack([m[1] for m in out], axis=1)
            stats = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs) if eqx.is_array(xs[0]) else xs[0],
                *[m[2] for m in out],
            )
            return out[0][0], ys, stats

        def batched(comp, y0, rng_key):
            if self._threaded_batch(stochastic, y0, comp, rng_key):
                return threaded(comp, y0, rng_key)
            return vectorized(comp, y0, rng_key)

        return batched

    def _effective_coupling(
        self,
        composite: Composite,
        groups: dict[str, list[str]],
        keys: list[str],
    ) -> str:
        """Resolve ``coupling_mode="auto"`` for this run.

        Interpolated only improves accuracy on a *forward* cross-group edge —
        an earlier group's variables read by a later one. Without such an edge
        it does identical work at higher cost, so auto picks frozen (as do
        Strang and single-group runs). Explicit modes pass through. A cycle
        between groups run with one sweep is warned about in every mode: the
        group solved first sees the other frozen for the whole window, so the
        split is first order in ``macro_dt`` whatever the coupling.
        """
        multi = len(groups) > 1
        forward, cycle = (
            _group_edges(composite, groups, keys) if multi else (False, False)
        )
        if cycle and self.waveform_sweeps == 1:
            log.warning(
                "the coupling graph has a cycle between groups; with one "
                "sweep the group solved first sees the other frozen for the "
                "whole window, so the split is first order in macro_dt "
                "whatever the coupling mode. waveform_sweeps=2 converges the "
                "loop at twice the cost; a smaller macro_dt shrinks it."
            )
        if self.coupling_mode != "auto":
            if (
                self.waveform_sweeps > 1
                and multi
                and self.coupling_mode == "frozen"
            ):
                # A frozen fill is the same constant on every sweep, so the
                # extra passes would cost k x and change nothing.
                raise ValueError(
                    "waveform_sweeps>1 with coupling_mode='frozen' does "
                    "nothing: each sweep re-reads the same constant. The "
                    "sweeps converge a *trajectory*, so they need "
                    "coupling_mode='interpolated' (or 'auto')."
                )
            return self.coupling_mode
        if self.waveform_sweeps > 1 and multi:
            return "interpolated"
        if self.splitting == "strang" or not forward:
            return "frozen"
        return "interpolated"

    def _run_scan_hybrid(
        self,
        composite,
        groups,
        integrators,
        state,
        keys,
        t0,
        t1,
        macro_dt,
        save_dt,
        adjoint,
        jump_ts,
        discrete_procs,
        event_procs,
    ):
        """Compiled fixed-grid lane for continuous + discrete/event processes."""
        key_to_idx = {key: i for i, key in enumerate(keys)}
        group_rhs = [
            (name, composite.build_rhs(names)[0])
            for name, names in groups.items()
        ]
        # Concrete, so the reduced form is decided before the trace.
        write_idxs = [
            composite.evolved_columns(names, keys)
            for _, names in groups.items()
        ]

        def _bound(names):
            """Each process as this call passes it, not as the core was
            built with it: a core is cached per structure and reused across
            parameter values, so a process read from the closure runs every
            arm of a sweep at the first arm's parameters."""
            return [
                (
                    name,
                    composite.processes[name],
                    *_build_proc_index_maps(
                        composite.processes[name],
                        composite.topology[name],
                        key_to_idx,
                    ),
                )
                for name in names
            ]

        discrete_info = _bound(discrete_procs)
        event_info = _bound(event_procs)
        n_regular = max(1, int(math.ceil((t1 - t0) / macro_dt - 1e-12)))
        edges = {float(t0 + i * macro_dt) for i in range(n_regular)}
        edges.add(float(t1))
        # A known discontinuity — a forcing edge, a time-triggered event —
        # is a sync point too, so an event due inside a macro step fires
        # where it is due and a pair inside one step are both seen.
        if jump_ts is not None:
            edges |= {float(j) for j in jump_ts if t0 < float(j) < t1}
        edges_np = np.asarray(sorted(edges))
        t_starts = jnp.asarray(edges_np[:-1])
        t_ends = jnp.asarray(edges_np[1:])
        n_macro = len(edges_np) - 1
        due = jnp.asarray(
            [
                [
                    self._is_due(
                        float(edges_np[i]),
                        float(edges_np[i + 1]),
                        proc.dt_step,
                    )
                    for _, proc, _, _ in discrete_info
                ]
                for i in range(n_macro)
            ],
            dtype=bool,
        )
        dt0_init = self._initial_steps(
            group_rhs, write_idxs, integrators, state, t0
        )
        was_init = jnp.zeros((len(event_info),), dtype=bool)
        if event_info:
            was_init = jnp.stack(
                [
                    jnp.asarray(_met_at_start(proc, t0, state, reads))
                    for _, proc, reads, _ in event_info
                ]
            )
        event_times_init = jnp.zeros(
            (n_macro, len(event_info)), dtype=state.dtype
        )
        event_fired_init = jnp.zeros((n_macro, len(event_info)), dtype=bool)
        event_deltas_init = jnp.zeros(
            (n_macro, len(event_info), state.shape[-1]), dtype=state.dtype
        )

        def body(carry, inputs):
            (
                st,
                dt0h,
                tally,
                was_active,
                event_times,
                event_fired,
                event_deltas,
            ) = carry
            t_start, t_next, step_index = inputs
            next_dt = []
            for gi, (gname, rhs) in enumerate(group_rhs):
                st, last_dt, result, n_steps, n_rej = self._group_step(
                    rhs,
                    st,
                    write_idxs[gi],
                    t_start,
                    t_next,
                    integrators[gname],
                    adjoint,
                    gname,
                    dt0h[gi],
                    jump_ts,
                )
                next_dt.append(last_dt)
                tally = tally.add(gi, n_steps, n_rej, result)

            for di, (_, proc, read_pairs, write_pairs) in enumerate(
                discrete_info
            ):
                view = {port: st[..., idx] for port, idx in read_pairs}
                delta = _apply_delta(
                    st, proc.update(t_next, view), write_pairs
                )
                st = jnp.where(due[step_index, di], delta, st)

            for ei, (name, proc, read_pairs, write_pairs) in enumerate(
                event_info
            ):
                view = {port: st[..., idx] for port, idx in read_pairs}
                condition = jnp.asarray(
                    proc.condition(t_next, view), dtype=bool
                )
                fire = condition & ~was_active[ei]
                delta = _apply_delta(
                    jnp.zeros_like(st), proc.handler(t_next, view), write_pairs
                )
                st = st + jnp.where(fire, delta, 0.0)
                was_active = was_active.at[ei].set(condition)
                event_times = event_times.at[step_index, ei].set(t_next)
                event_fired = event_fired.at[step_index, ei].set(fire)
                event_deltas = event_deltas.at[step_index, ei].set(
                    jnp.where(fire, delta, 0.0)
                )

            return (
                (
                    st,
                    (
                        jnp.stack(next_dt)
                        if next_dt
                        else jnp.zeros((0,), dtype=state.dtype)
                    ),
                    tally,
                    was_active,
                    event_times,
                    event_fired,
                    event_deltas,
                ),
                st,
            )

        init = (
            state,
            dt0_init,
            _Tally.empty(len(group_rhs)),
            was_init,
            event_times_init,
            event_fired_init,
            event_deltas_init,
        )
        final, snapshots = jax.lax.scan(
            self._until_failure(body, lambda carry: carry[0]),
            init,
            (t_starts, t_ends, jnp.arange(n_macro)),
        )
        all_ts = jnp.concatenate((jnp.asarray([t0]), t_ends))
        ys = jnp.concatenate((state[None], snapshots), axis=0)
        (
            _,
            _,
            tally,
            _,
            event_times,
            event_fired,
            event_deltas,
        ) = final
        stats = {
            gname: {"num_macro_steps": n_macro, **tally.stats(i)}
            for i, (gname, _) in enumerate(group_rhs)
        }
        if event_info:
            stats["_events"] = (
                event_times,
                event_fired,
                event_deltas,
                tuple(name for name, *_ in event_info),
            )
        return all_ts, composite.materialize_assigned(all_ts, ys), stats

    def _run_scan_continuous(
        self,
        composite: Composite,
        groups: dict[str, list[str]],
        integrators: dict[str, GroupIntegrator],
        state: jnp.ndarray,
        keys: list[str],
        t0: float,
        t1: float,
        macro_dt: float,
        save_dt: float | None,
        adjoint: dfx.AbstractAdjoint,
        coupling: str = "frozen",
        jump_ts=None,
        stochastic_procs=None,
        rng_key=None,
    ):
        """Continuous-only multi-group run as a single ``lax.scan``, returning
        ``(ts, ys, per_group_stats)``.

        One fixed-length scan over ``macro_dt`` windows; each solves every
        group in turn (Lie) or forward-then-reversed (Strang), threading each
        group's settled step size as the next window's warm-start. The whole
        trajectory compiles to one executable, so compile time and
        reverse-mode memory don't scale with the macro-step count.
        """
        stochastic_procs = stochastic_procs or {}
        if len(stochastic_procs) > 1:
            raise NotImplementedError(
                "compiled stochastic scheduling supports one reaction process"
            )
        group_rhs = [
            (g, composite.build_rhs(procs)[0]) for g, procs in groups.items()
        ]
        n_groups = len(group_rhs)
        strang = self.splitting == "strang" and n_groups > 1
        interp = coupling == "interpolated" and n_groups > 1
        write_idxs = [
            composite.evolved_columns(p, keys) for p in groups.values()
        ]
        stochastic_info = None
        stochastic_event_count = jnp.asarray(0, dtype=jnp.int32)
        if stochastic_procs:
            # The process this call passed, not the one the core was built
            # with. A core is cached per structure and reused across
            # parameter values, and the reaction rates live in the process:
            # read from the closure, a sweep runs every arm at the first
            # arm's rates while the continuous groups follow the composite.
            proc_name = next(iter(stochastic_procs))
            proc = composite.processes[proc_name]
            key_to_idx = {key: i for i, key in enumerate(keys)}
            topo = composite.topology[proc_name]

            def idx_of(port):
                return key_to_idx[as_paths(topo[port])[0]]

            species_idxs = jnp.asarray(
                [idx_of(s) for s in proc._species_names], dtype=jnp.int32
            )
            # A species read from another pool is not this member's to move.
            owned = jnp.asarray(
                [
                    s not in getattr(proc, "_species_inputs", ())
                    for s in proc._species_names
                ]
            )
            # Every other port — a driven constant, a driven boundary input —
            # is read at the window start and held, as any Lie-coupled
            # input is.
            held_ports = tuple(
                p for p in proc.ports_schema() if p not in proc._species_names
            )
            held_idxs = tuple(idx_of(p) for p in held_ports)
            # The member reads the store with every ASSIGNED path holding
            # its algebraic value, which the flat state itself does not carry
            # between windows. The complete pass, not the derivative's: an
            # edge that feeds only this member is one no derivative reads.
            assign_pre = composite.assignment_pass()
            stochastic_info = (
                proc_name,
                proc,
                species_idxs,
                owned,
                held_ports,
                held_idxs,
                assign_pre,
            )
        stochastic_capped = jnp.asarray(False)

        # Enough windows to reach t1, not the nearest whole number of them:
        # the body clamps the last one to t1, so a span that is not a multiple
        # of macro_dt ends in a short window rather than stopping early.
        n_macro = int(round((t1 - t0) / macro_dt))
        if n_macro * macro_dt < (t1 - t0) - _TIME_EPS:
            n_macro += 1
        n_macro = max(1, n_macro)
        t_starts = t0 + macro_dt * jnp.arange(n_macro)

        # n_save equally-spaced times per macro window, endpoints included so
        # the sample doubles as interpolated coupling's representation.
        # Dropping the left endpoint (it repeats the previous window's end)
        # decouples output resolution from the coupling cadence.
        if not save_dt or save_dt >= macro_dt:
            base_out = 1
        else:
            base_out = max(1, int(round(macro_dt / save_dt)))
        n_save = base_out + 1
        if interp:
            n_save = max(n_save, self.coupling_interp_points)
        n_out = n_save - 1
        save_frac = jnp.linspace(0.0, 1.0, n_save)
        # A Strang window is two half-window solves per group, so each save
        # belongs to the half it falls in, as a fraction of that half. A
        # half with no save of its own still ends on one: its last state.
        out_frac_np = np.linspace(0.0, 1.0, n_save)[1:]
        n_first = int(np.sum(out_frac_np <= 0.5 + 1e-12))
        first_frac = np.minimum(2.0 * out_frac_np[:n_first], 1.0)
        if n_first == 0 or first_frac[-1] < 1.0:
            first_frac = np.append(first_frac, 1.0)
        half_fracs = (first_frac, 2.0 * out_frac_np[n_first:] - 1.0)
        # Lockstep groups whose saves all fall on their step grid in every
        # window: a span that is not a whole number of windows ends in a
        # short one, whose saves move off it.
        whole = abs(n_macro * macro_dt - (t1 - t0)) <= 1e-9 * max(
            1.0, abs(t1 - t0)
        )
        grid_saves = {
            g: whole
            and all(
                _on_step_grid(f * macro_dt, macro_dt, self._fixed_step(g))
                for f in np.linspace(0.0, 1.0, n_save)
            )
            for g, integ in integrators.items()
            if integ.lockstep_steps is not None
        }
        half_grid_saves = {
            g: whole
            and all(
                _on_step_grid(
                    f * macro_dt / 2.0, macro_dt / 2.0, self._fixed_step(g)
                )
                for frac in half_fracs
                for f in frac
            )
            for g, integ in integrators.items()
            if integ.lockstep_steps is not None
        }

        dt0_init = self._initial_steps(
            group_rhs, write_idxs, integrators, state, t0
        )

        def solve_dense(gi, st, t_a, t_b, dt0hi, fill):
            g, rhs = group_rhs[gi]
            own = write_idxs[gi]
            grid = t_a + save_frac * (t_b - t_a)
            sol, saved = self._reduced_solve(
                rhs,
                st,
                own,
                t_a,
                t_b,
                integrators[g],
                adjoint,
                dfx.SaveAt(ts=grid),
                fill=fill,
                dt0_hint=dt0hi,
                group_name=g,
                jump_ts=jump_ts,
                grid_saves=grid_saves.get(g, False),
            )
            final = saved[-1]
            ld = (t_b - t_a) / jnp.maximum(sol.stats["num_steps"], 1)
            return (
                final,
                sol.ys,
                ld,
                sol.stats["num_steps"],
                sol.stats["num_rejected_steps"],
                sol.result,
            )

        def solve_half(gi, st, t_a, t_b, dt0hi, frac):
            """One group over one half of a Strang window, saved at
            ``frac`` of the half; the last save is the half's end."""
            g, rhs = group_rhs[gi]
            sol, saved = self._reduced_solve(
                rhs,
                st,
                write_idxs[gi],
                t_a,
                t_b,
                integrators[g],
                adjoint,
                (
                    dfx.SaveAt(t1=True)
                    if len(frac) == 1
                    else dfx.SaveAt(ts=t_a + jnp.asarray(frac) * (t_b - t_a))
                ),
                dt0_hint=dt0hi,
                group_name=g,
                jump_ts=jump_ts,
                grid_saves=(
                    None if len(frac) == 1 else half_grid_saves.get(g, False)
                ),
            )
            ld = (t_b - t_a) / jnp.maximum(sol.stats["num_steps"], 1)
            return (
                saved[-1],
                sol.ys,
                ld,
                sol.stats["num_steps"],
                sol.stats["num_rejected_steps"],
                sol.result,
            )

        def body(carry, t_start):
            (
                st,
                dt0h,
                tally,
                rng,
                stochastic_event_count,
                stochastic_capped,
            ) = carry
            t_next = jnp.minimum(t_start + macro_dt, t1)
            dt0_next = [None] * n_groups

            if strang:
                t_mid = t_start + (t_next - t_start) / 2.0
                traj = jnp.broadcast_to(st, (n_out,) + st.shape)
                for gi in range(n_groups):
                    st, gy, _, ns, nr, r = solve_half(
                        gi, st, t_start, t_mid, dt0h[gi], half_fracs[0]
                    )
                    traj = traj.at[:n_first, write_idxs[gi]].set(gy[:n_first])
                    tally = tally.add(gi, ns, nr, r)
                for gi in range(n_groups - 1, -1, -1):
                    st, gy, ld, ns, nr, r = solve_half(
                        gi, st, t_mid, t_next, dt0h[gi], half_fracs[1]
                    )
                    traj = traj.at[n_first:, write_idxs[gi]].set(gy)
                    tally = tally.add(gi, ns, nr, r)
                    dt0_next[gi] = ld
            else:
                traj = jnp.broadcast_to(st, (n_out,) + st.shape)
                # Every group solved this window, not just the previous one:
                # they share the window and its grid, so their dense outputs
                # concatenate into one interpolant. Carrying only the previous
                # group left every non-adjacent edge frozen.
                st_in = st
                last: list[tuple[jnp.ndarray, jnp.ndarray]] | None = None
                for _sweep in range(self.waveform_sweeps):
                    st = st_in  # every sweep re-solves the same window
                    solved: list[tuple[jnp.ndarray, jnp.ndarray]] = []
                    for gi in range(n_groups):
                        # Gauss-Seidel: groups before gi from this sweep,
                        # groups after it from the last one. The second half is
                        # what a one-pass Lie split never has, and it is the
                        # backward edge of a feedback loop.
                        segs = list(solved)
                        if last is not None:
                            segs += last[gi + 1 :]
                        if interp and segs:
                            fill = _interp_fill(
                                st,
                                t_start,
                                t_next,
                                jnp.concatenate(
                                    [gy_s for _, gy_s in segs], axis=-1
                                ),
                                np.concatenate([ix for ix, _ in segs]),
                            )
                        else:
                            fill = _FrozenFill(full=st)

                        st, gy, ld, ns, nr, r = solve_dense(
                            gi, st, t_start, t_next, dt0h[gi], fill
                        )
                        w = write_idxs[gi]
                        traj = traj.at[:, w].set(gy[1:])
                        tally = tally.add(gi, ns, nr, r)
                        dt0_next[gi] = ld
                        solved.append((w, gy))
                    last = solved

            if stochastic_info is not None:
                from hallsim.stochastic import ssa_window_jax

                (
                    proc_name,
                    proc,
                    species_idxs,
                    owned,
                    held_ports,
                    held_idxs,
                    assign_pre,
                ) = stochastic_info
                rng, step_key = jax.random.split(rng)
                # A jump process has no tangent: the sample path is piecewise
                # constant in every parameter, so the member enters the
                # gradient as a sampled forcing and nothing routes through
                # it. Stopping the tangents at its inputs keeps the loop out
                # of the reverse pass altogether.
                view = jax.lax.stop_gradient(
                    Composite._apply_assignments(assign_pre, t_next, st)
                )
                local = view[species_idxs]
                # Recorded at every save point of the window, so a saved
                # trajectory carries the sampled path rather than the
                # window-start value held across it.
                window_saves = (
                    t_start
                    + (t_next - t_start)
                    * jnp.linspace(0.0, 1.0, n_out + 1)[1:]
                )
                new_local, n_events, saved_local = ssa_window_jax(
                    proc,
                    t_span=(t_start, t_next),
                    state=local,
                    key=step_key,
                    save_times=window_saves,
                    max_events=SSA_MAX_EVENTS_PER_WINDOW,
                    inputs={p: view[i] for p, i in zip(held_ports, held_idxs)},
                )
                new_local = jnp.where(owned, new_local, st[species_idxs])
                st = st.at[species_idxs].set(new_local)
                stochastic_event_count = stochastic_event_count + n_events
                stochastic_capped = stochastic_capped | (
                    n_events >= SSA_MAX_EVENTS_PER_WINDOW
                )
                if n_out:
                    traj = traj.at[:, species_idxs].set(
                        jnp.where(
                            owned[None, :], saved_local, traj[:, species_idxs]
                        )
                    )
            carry = (
                st,
                (
                    jnp.stack(dt0_next)
                    if n_groups
                    else jnp.zeros((0,), dtype=st.dtype)
                ),
                tally,
                rng,
                stochastic_event_count,
                stochastic_capped,
            )
            return carry, traj

        init = (
            state,
            dt0_init,
            _Tally.empty(n_groups),
            jax.random.PRNGKey(0) if rng_key is None else rng_key,
            stochastic_event_count,
            stochastic_capped,
        )
        (
            final_state,
            _,
            tally,
            _,
            event_count,
            event_cap_hit,
        ), ys_stack = jax.lax.scan(
            self._until_failure(
                body,
                lambda carry: jnp.broadcast_to(
                    carry[0], (n_out,) + carry[0].shape
                ),
            ),
            init,
            t_starts,
        )

        # y0, then each window's n_out fresh samples; flatten window into time.
        step_len = jnp.minimum(t_starts + macro_dt, t1) - t_starts
        out_frac = save_frac[1:]
        sub_ts = t_starts[:, None] + out_frac[None, :] * step_len[:, None]
        all_ts = jnp.concatenate([jnp.asarray([t0]), sub_ts.reshape(-1)])
        all_ys = jnp.concatenate(
            [state[None], ys_stack.reshape((n_macro * n_out,) + state.shape)],
            axis=0,
        )
        if n_out == 1 and save_dt and save_dt > macro_dt:
            stride = max(1, int(round(save_dt / macro_dt)))
            keep = list(range(0, n_macro + 1, stride))
            if keep[-1] != n_macro:
                keep.append(n_macro)
            keep = jnp.asarray(keep)
            ts, ys = all_ts[keep], all_ys[keep]
        else:
            ts, ys = all_ts, all_ys

        stats = {
            g: {
                "num_macro_steps": n_macro * (2 if strang else 1),
                **tally.stats(gi),
            }
            for gi, (g, _) in enumerate(group_rhs)
        }
        if stochastic_info is not None:
            stats[stochastic_info[0]] = {
                "num_events": event_count,
                "event_cap_hit": event_cap_hit,
                "result": "successful",
                "solver": "GillespieDirect",
                "stochastic": True,
            }
            if not is_traced(event_cap_hit) and bool(event_cap_hit):
                log.warning(
                    "%s: a macro window reached the %d-event bound of the "
                    "compiled stochastic lane and stopped short; the "
                    "trajectory is truncated there. Shorten macro_dt.",
                    stochastic_info[0],
                    SSA_MAX_EVENTS_PER_WINDOW,
                )
        return ts, composite.materialize_assigned(ts, ys), stats

    def _remember_verdict(self, sig, base, digest, integ):
        """Cache a routing verdict under its exact key, and — when it was
        measured from concrete parameters — as *the* verdict a later traced
        run of this structure should inherit, in this instance and in every
        other."""
        _bounded_put(self._integrator_cache, sig, integ)
        if digest is not None:
            self._eager_verdict[base] = integ
            rungs = {g: self._rung_of(i) for g, i in integ.items()}
            # Under its exact key, since a rate constant of 1 and one of
            # 1e6 are the same structure and different problems; and as
            # the structure's latest eager verdict, for a traced run that
            # cannot measure its own.
            # Keyed by the tolerances too: a rung a group was promoted to
            # at one tolerance is no evidence at a tighter one.
            tols = (self.rtol, self.atol)
            _bounded_put(_RUNG_MEMORY, sig + (tols,), rungs)
            _RUNG_MEMORY[(base, None, tols)] = rungs

    def _rung_of(self, integ) -> str:
        if not integ.stiff:
            return "explicit"
        if integ.solver is self.fallback_solver:
            return "fallback"
        return "implicit"

    def _integrator_on(self, rung: str, info=None):
        if rung == "explicit":
            return GroupIntegrator(
                self.explicit_solver,
                self.lockstep_controller,
                stiff=False,
                info=info,
                max_steps=min(self.max_steps, EXPLICIT_STEP_BUDGET),
            )
        if rung == "fallback":
            return GroupIntegrator(
                self.fallback_solver, self.controller, stiff=True, info=info
            )
        return GroupIntegrator(
            self.implicit_solver,
            self.controller,
            stiff=True,
            info=info,
            max_steps=min(self.max_steps, LADDER_STEP_BUDGET),
        )

    def _lockstep_budget(self, integrators: dict, window: float) -> dict:
        """``integrators`` with each lockstep group's step count over
        ``window`` as its step bound: a constant step takes a known number
        of steps, so the safety limit is the count itself."""
        out = {}
        for g, integ in integrators.items():
            if isinstance(integ.controller, dfx.ConstantStepSize):
                n = _lockstep_steps(float(window), self._fixed_step(g))
                integ = replace(integ, max_steps=n, lockstep_steps=n)
            out[g] = integ
        return out

    def _note_steps(self, key, stats: dict) -> None:
        """Size each group's checkpoints from the steps one solve of it took
        in an eager run: its count on the fast path, its mean per macro
        window elsewhere. A solve that outruns what the group stores raises
        it to ``CHECKPOINT_STEP_HEADROOM`` times its steps; one within it
        changes nothing, so the plan and the programs compiled from it
        stay. A traced run records nothing."""
        if key is None:
            return
        for g, st in stats.items():
            n = st.get("num_solver_steps") if isinstance(st, dict) else None
            if n is None or is_traced(n):
                continue
            windows = max(int(st.get("num_macro_steps", 1)), 1)
            per_solve = -(-int(np.max(np.asarray(n))) // windows)
            stored = self._checkpoint_counts.setdefault(key, {})
            if per_solve > stored.get(g, ADAPTIVE_CHECKPOINTS):
                stored[g] = CHECKPOINT_STEP_HEADROOM * per_solve

    def _checkpoint_budget(self, integrators: dict, key) -> dict:
        """``integrators`` with each error-controlled group that an eager
        solve showed to outrun ``ADAPTIVE_CHECKPOINTS`` given the count
        :meth:`_note_steps` sized for it, so its reverse pass stores every
        step instead of recomputing between a few. A group never measured,
        or measured shorter, keeps the default."""
        stored = self._checkpoint_counts.get(key)
        if not stored:
            return integrators
        out = {}
        for g, integ in integrators.items():
            n = stored.get(g)
            if n and not isinstance(integ.controller, dfx.ConstantStepSize):
                integ = replace(integ, checkpoints=n)
            out[g] = integ
        return out

    @staticmethod
    def _checkpoints(steps: int, y, saveat: dfx.SaveAt) -> int:
        """Every step, within ``CHECKPOINT_MEMORY_BUDGET``. A checkpoint
        holds the solve's loop carry — the state, its stage slopes and the
        save buffer — taken as eight states plus one per saved time."""
        ts = saveat.subs.ts
        n_save = 0 if ts is None else int(jnp.shape(ts)[0])
        per = (8 + n_save) * int(y.size) * y.dtype.itemsize
        return max(1, min(steps, CHECKPOINT_MEMORY_BUDGET // max(per, 1)))

    @staticmethod
    def _saves_on_grid(ts, t0, t1, dt) -> bool:
        """Whether every save time in ``ts`` is a whole number of steps
        ``dt`` from ``t0``, decided before tracing: a traced time is taken
        as off the grid. Read the grid before it is wrapped in a ``SaveAt``,
        whose conversion inside a trace already makes it a tracer."""
        if ts is None or dt is None or is_traced(ts, t0, t1, dt):
            return False
        start, window = float(t0), float(t1) - float(t0)
        return all(
            _on_step_grid(float(t) - start, window, float(dt))
            for t in np.asarray(ts).ravel()
        )

    @staticmethod
    def _integrator_signature(composite, groups, state, macro_dt):
        """Structural key for the integrator cache: the composite's own
        identity, group→process structure, state width, and ``macro_dt``,
        never state *values* — so the eager resolution is reused under later
        traced runs of the same composite.

        The fingerprint is what makes "the same composite" mean it. Without it
        the key is satisfied by any composite of the same width whose
        processes happen to share names, and the artefacts cached against the
        first one — column indices, a traced core — are handed to the second.
        """
        gstruct = tuple(
            sorted((g, tuple(sorted(procs))) for g, procs in groups.items())
        )
        return (
            composite.structural_fingerprint(),
            gstruct,
            int(state.shape[-1]),
            # Rounded, because callers derive macro_dt by subtracting window
            # bounds: `(t0 + span) - t0` differs from `span` by an ULP that
            # varies with t0, and an exact float compare turns one warmed
            # verdict into a miss on every window but one. No two macro_dt a
            # stiffness verdict can tell apart are this close.
            float(f"{float(macro_dt):.12g}"),
        )

    @staticmethod
    def _save_grid(t0: float, t1: float, save_step: float) -> jnp.ndarray:
        """Save times spanning ``[t0, t1]`` inclusive, ~``save_step`` apart.

        Picks the point *count* and places them with ``linspace``, which pins
        both endpoints and never overshoots ``t1`` — a ``SaveAt`` time past
        ``t1`` makes ``diffeqsolve`` raise. ``save_step`` need not divide the
        span. ``n`` is a Python int, so the output shape is static.

        Returns **numpy**, not ``jnp``: the grid is a constant captured by the
        compiled core, and a ``jnp`` array built while an outer trace is live
        would be a tracer that escapes it."""
        span = t1 - t0
        if not save_step or save_step <= 0.0 or save_step >= span:
            return np.asarray([t0, t1], dtype=float)
        n = int(round(span / save_step)) + 1
        return np.linspace(t0, t1, n)

    #: samples per oscillation period the auto-reducer targets (well under the
    #: Nyquist limit of 2, so a raw amplitude/RMS readout is faithful).
    _SAVE_SAMPLES_PER_PERIOD = 10.0
    # Default output density when the caller passes no ``save_dt`` — points
    # across the span, before the antialias refinement.
    _DEFAULT_SAVE_SAMPLES = 201
    #: Saved values (rows × states × members) the antialias refinement may
    #: reach on its own: 128 MiB of float64 per copy of the trajectory.
    _ANTIALIAS_MAX_VALUES = 2**24

    def _collect_jump_ts(self, composite, t0, t1):
        """Sorted interior discontinuity times from ``Process.discontinuity_times``
        within ``(t0, t1)`` — forcing-pulse edges, timed steps — for
        :class:`diffrax.ClipStepSizeController`, or ``None``. Endpoints are
        excluded; the solver already lands on them. Numpy for the same reason
        as :meth:`_save_grid`."""
        times = {
            float(t)
            for proc in composite.processes.values()
            for t in proc.discontinuity_times()
            if t0 < float(t) < t1
        }
        return np.asarray(sorted(times)) if times else None

    @staticmethod
    def _controller_with_jumps(controller, jump_ts):
        """Wrap a step-size controller so it steps exactly onto ``jump_ts``
        (forcing/step discontinuities); pass-through when there are none.

        The times come from the plan rather than the runner: they are a
        property of *(composite, span)*, and holding them on the Scheduler made
        it non-reentrant while feeding a cache key set by a previous run.
        """
        if jump_ts is None or isinstance(controller, dfx.ConstantStepSize):
            # A fixed step is never clipped; plan() has already required the
            # jumps to lie on the step grid.
            return controller
        return dfx.ClipStepSizeController(controller, jump_ts=jump_ts)

    def _resolve_adjoint(self, composite, y0):
        """``dfx.ForwardMode()`` when this run is being forward-differentiated,
        else the configured adjoint; an explicit one always wins.

        The default ``RecursiveCheckpointAdjoint`` is a ``custom_vjp``, so
        ``jvp``/``jacfwd`` through it raises an error naming neither the solve
        nor the fix. A ``JVPTracer`` among the leaves is the tell.
        """
        if self._adjoint_explicit:
            return self.adjoint
        leaves = jax.tree_util.tree_leaves((composite, y0))
        if any(isinstance(leaf, ad.JVPTracer) for leaf in leaves):
            log.debug(
                "Forward-mode trace detected; using dfx.ForwardMode() "
                "(the default adjoint is a custom_vjp and cannot be jvp'd)."
            )
            return dfx.ForwardMode()
        return self.adjoint

    def _group_oscillations(
        self, composite, groups, integrators, state, t0, macro_dt
    ):
        """``[(group, sustained, damped)]`` for the Nyquist guard: each
        group's fastest complex eigenvalue of either kind at the start state
        (:func:`~hallsim.stiffness.fastest_oscillations`). Reuses the
        stiffness verdict's spectrum when routing computed one, else measures
        it eagerly (cached). Empty under tracing with no concrete Jacobian —
        call ``warm_up`` first."""
        spectra = {
            name: gi.info.eigenvalues
            for name, gi in integrators.items()
            if gi.info is not None
        }

        def members(name):
            procs = list(groups.get(name, ()))
            more = f" and {len(procs) - 3} more" if len(procs) > 3 else ""
            return ", ".join(procs[:3]) + more or name

        def modes(spectra):
            return [
                (members(name), *fastest_oscillations(eig))
                for name, eig in spectra.items()
            ]

        if spectra:
            return modes(spectra)
        if isinstance(state, jax.core.Tracer):
            return []
        sig = (
            self._integrator_signature(composite, groups, state, macro_dt),
            _param_digest(composite),
        )
        if sig not in _OSCILLATION_MEMORY:
            try:
                report = analyze_groups(
                    composite.member(0).with_initial(state),
                    groups=groups,
                    t0=t0,
                    dt=macro_dt,
                    max_explicit_substeps=self.max_explicit_substeps,
                )
                spectra = {n: v.eigenvalues for n, v in report.items()}
            except (RuntimeError, np.linalg.LinAlgError):
                spectra = {}
            _OSCILLATION_MEMORY[sig] = modes(spectra)
        return _OSCILLATION_MEMORY[sig]

    def _resolve_save_dt(
        self,
        modes,
        save_dt: float,
        *,
        span: float,
        width: int = 1,
        defaulted: bool = False,
    ) -> float:
        """Return a Nyquist-safe ``save_dt`` for raw-state readouts, and say
        which grid was chosen and why.

        ``modes`` is :meth:`_group_oscillations`' reading. A sustained mode
        of period ``T`` sampled at ``save_dt > T/2`` aliases, corrupting any
        readout of it, so an interval coarser than
        ``T / _SAVE_SAMPLES_PER_PERIOD`` is reduced to that — dense output
        decouples the grid from ``macro_dt``, so this costs memory, not ODE
        steps. A damped mode leaves the grid alone. The refinement stops at
        ``_ANTIALIAS_MAX_VALUES`` saved values, counting ``width`` per row,
        and never below the rows asked for. Unchanged when already fine or
        no spectrum is available.
        """
        if not save_dt:
            return save_dt

        def rows(dt):
            return int(round(span / dt)) + 1

        asked = (
            f"the default {rows(save_dt)} rows"
            if defaulted
            else f"the {rows(save_dt)} rows asked for"
        )

        def described(group, lam):
            period = 2.0 * math.pi / abs(lam.imag)
            return period, (
                f"group [{group}] has a mode of period {period:.4g} whose "
                f"amplitude changes by a factor {math.exp(lam.real * period):.3g} "
                f"each period (eigenvalue {lam.real:.4g} +/- "
                f"{abs(lam.imag):.4g}i at the start state)"
            )

        sustained = [(g, s) for g, s, _ in modes if s is not None]
        damped = [(g, d) for g, _, d in modes if d is not None]
        if not sustained:
            if damped:
                _, mode = described(*max(damped, key=lambda m: abs(m[1].imag)))
                self._say_save_grid(
                    logging.WARNING,
                    f"save grid kept at {asked} (save_dt {save_dt:.4g}): "
                    f"{mode}, a transient gone before it completes a cycle, "
                    f"so nothing periodic needs sampling.",
                )
            elif defaulted and modes:
                self._say_save_grid(
                    logging.INFO,
                    f"save grid is {asked} (save_dt {save_dt:.4g}): no "
                    f"group has an oscillating mode at the start state.",
                )
            return save_dt

        period, mode = described(*max(sustained, key=lambda m: abs(m[1].imag)))
        per_period = int(self._SAVE_SAMPLES_PER_PERIOD)
        safe = period / self._SAVE_SAMPLES_PER_PERIOD
        if save_dt <= safe:
            self._say_save_grid(
                logging.INFO,
                f"save grid kept at {asked} (save_dt {save_dt:.4g}): {mode}, "
                f"and the grid already gives it {period / save_dt:.3g} "
                f"samples per period.",
            )
            return save_dt
        budget = max(
            rows(save_dt), self._ANTIALIAS_MAX_VALUES // max(width, 1)
        )
        if rows(safe) <= budget:
            self._say_save_grid(
                logging.WARNING,
                f"save grid refined from {asked} to {rows(safe)} rows "
                f"(save_dt {save_dt:.4g} -> {safe:.4g}): {mode}, and "
                f"{per_period} samples per period keep a raw readout of it "
                f"from aliasing. antialias=False takes the grid as asked.",
            )
            return safe
        capped = span / (budget - 1)
        self._say_save_grid(
            logging.WARNING,
            f"save grid refined from {asked} to {budget} rows (save_dt "
            f"{save_dt:.4g} -> {capped:.4g}) and stopped there: {mode}, and "
            f"{per_period} samples per period would take {rows(safe)} rows of "
            f"{width} values, over the {self._ANTIALIAS_MAX_VALUES}-value "
            f"budget. The grid gives that mode {period / capped:.3g} samples "
            f"per period, so a raw readout of it off this grid aliases below "
            f"2. Shorten the span, or pass save_dt with antialias=False.",
        )
        return capped

    def _say_save_grid(self, level: int, message: str) -> None:
        """Log one automatic save-grid decision, once per distinct decision
        on this Scheduler so a sweep that keeps making it stays readable."""
        if message not in self._save_grid_said:
            self._save_grid_said.add(message)
            log.log(level, message)

    def _resolve_integrators(
        self,
        composite: Composite,
        groups: dict[str, list[str]],
        state: jnp.ndarray,
        t0: float,
        macro_dt: float,
    ) -> dict[str, GroupIntegrator]:
        """Pick a solver for each group.

        Routing (default): stiff groups get the implicit solver, the rest the
        explicit one. Pinned (``solver=`` or ``auto_stiffness=False``): every
        group uses ``self.solver``. Every group leaves here with the scalar
        controller; every group shares it (the stiff ones' vector
        ``atol`` per run, since only the routing verdict is state-independent
        enough to cache.

        Cached by structural signature so the analysis runs once, eagerly.
        Under grad/jvp/vmap the eigenvalues are tracers, so a traced call with
        a cold cache warns its way down to the explicit solver — run
        :meth:`warm_up` first to resolve the verdict outside the trace.
        """
        base = self._integrator_signature(composite, groups, state, macro_dt)
        digest = _param_digest(composite)
        sig = (base, digest)
        cached = self._integrator_cache.get(sig)
        if cached is None and digest is None:
            # Traced: the values needed to measure a verdict are tracers, so
            # reuse the one resolved eagerly for this structure. That is the
            # warm_up-then-differentiate contract, and it assumes the verdict
            # holds across the parameter search space.
            cached = self._eager_verdict.get(base)
        if cached is not None:
            return cached
        rungs = (
            _RUNG_MEMORY.get(sig + ((self.rtol, self.atol),))
            if self.auto_solver
            else None
        )
        if rungs is not None and set(rungs) == set(groups):
            integ = {g: self._integrator_on(rungs[g]) for g in groups}
            # Recorded as this instance's own verdict too, so its traced
            # runs follow the arm it was last warmed on, not the process's.
            self._remember_verdict(sig, base, digest, integ)
            return integ

        if not self.auto_solver:
            # A pinned choice is this instance's own, not a measured
            # verdict, so it stays out of the process-wide memory that
            # routed Schedulers built later inherit from.
            integ = {
                g: GroupIntegrator(
                    self.solver, self.lockstep_controller, stiff=False
                )
                for g in groups
            }
            _bounded_put(self._integrator_cache, sig, integ)
            if digest is not None:
                self._eager_verdict[base] = integ
            return integ

        def _all_explicit():
            return {g: self._integrator_on("explicit") for g in groups}

        def _all_implicit():
            return {
                g: GroupIntegrator(
                    self.implicit_solver,
                    self.controller,
                    stiff=True,
                    max_steps=min(self.max_steps, LADDER_STEP_BUDGET),
                )
                for g in groups
            }

        # The cache signature excludes state values, so the verdict is already
        # declared independent of them: a traced state can be analysed at the
        # composite's concrete initial state instead of abandoning the
        # analysis. Only a traced *composite* (parameters under grad) leaves
        # nothing concrete to measure.
        probe = (
            composite.initial_state_vec(composite.store_keys())
            if isinstance(state, jax.core.Tracer)
            else state
        )
        try:
            report = analyze_groups(
                composite.member(0).with_initial(probe),
                groups=groups,
                t0=t0,
                dt=macro_dt,
                max_explicit_substeps=self.max_explicit_substeps,
            )
        except StiffnessNotConcrete:
            report = None  # tracers in the RHS — same cold-trace situation
        except (np.linalg.LinAlgError, StiffnessInconclusive) as exc:
            # A deterministic property of the composite, not a trace artifact,
            # so this verdict is safe to cache.
            if isinstance(exc, np.linalg.LinAlgError) and (
                "inf" in str(exc).lower() or "nan" in str(exc).lower()
            ):
                # The Jacobian at y0 is not finite — a sqrt or a power of a
                # state that starts at zero. Newton cannot use that Jacobian
                # either, so the implicit solver would fail at its first
                # step; the explicit solver needs no Jacobian and integrates
                # away from the singular point.
                log.warning(
                    "the Jacobian at the initial state is not finite (%s); "
                    "using the explicit solver %s for all groups",
                    exc,
                    type(self.explicit_solver).__name__,
                )
                integ = {g: self._integrator_on("explicit") for g in groups}
                self._remember_verdict(sig, base, digest, integ)
                return integ
            # Degrade toward correctness: an implicit solve of a non-stiff
            # group is slow, an explicit solve of a stiff one is wrong.
            log.warning(
                "stiffness analysis was inconclusive (%s); using the implicit "
                "solver %s for all groups",
                exc,
                type(self.implicit_solver).__name__,
            )
            integ = _all_implicit()
            self._remember_verdict(sig, base, digest, integ)
            return integ

        if report is None:
            # Not cached, so a later eager call still gets to measure and route.
            # Degrade to the *implicit* solver, not the explicit one: an
            # implicit solve of a non-stiff group is slower but correct, while
            # an explicit solve of a stiff one returns finite, plausible and
            # wrong sensitivities. Fall back toward correctness and let
            # warm_up buy the speed back.
            log.warning(
                "cannot measure group stiffness under tracing (grad/jvp/vmap) "
                "with a cold cache; using the implicit solver %s for all "
                "groups. That is correct either way, but a non-stiff group "
                "pays for it - call warm_up() once eagerly before "
                "differentiating so the per-group verdict is resolved outside "
                "the trace (CalibrationProblem.fit does this for you).",
                type(self.implicit_solver).__name__,
            )
            return _all_implicit()
        integ: dict[str, GroupIntegrator] = {}
        for g, verdict in report.items():
            if verdict.stiff:
                integ[g] = GroupIntegrator(
                    self.implicit_solver,
                    self.controller,
                    stiff=True,
                    info=verdict,
                    max_steps=min(self.max_steps, LADDER_STEP_BUDGET),
                )
            else:
                integ[g] = self._integrator_on("explicit", info=verdict)
            if self.debug:
                log.info("  stiffness: %s", verdict)
        self._remember_verdict(sig, base, digest, integ)
        return integ

    def warm_up(
        self,
        composite: Composite,
        t_span: tuple[float, float],
        macro_dt: float = 1.0,
    ) -> dict[str, GroupIntegrator]:
        """Eagerly resolve and cache this composite's per-group solvers.

        Run once with concrete parameters before differentiating through
        :meth:`run` (forward- or reverse-mode), so the stiffness analysis
        — which needs concrete Jacobian eigenvalues — happens outside the
        trace and the verdict is cached for the traced runs. Returns the
        resolved integrators for inspection.
        """
        keys = composite.store_keys()
        state = composite.initial_state_vec(keys)
        groups = self.manual_groups or composite.auto_groups()
        if not groups:
            continuous = composite.continuous_processes()
            if continuous:
                groups = {"default": list(continuous.keys())}
        return self._resolve_integrators(
            composite, groups, state, t_span[0], macro_dt
        )

    def _reduced_solve(
        self,
        rhs_fn,
        state_vec: jnp.ndarray,
        own: jnp.ndarray,
        t0,
        t1,
        integ: GroupIntegrator,
        adjoint: dfx.AbstractAdjoint,
        saveat: dfx.SaveAt,
        fill=None,
        dt0_hint=None,
        group_name: str = "",
        jump_ts=None,
        grid_saves: bool | None = None,
    ):
        """Solve one group over ``own`` and scatter the saved states back to
        full width. Returns ``(sol, saved)`` — ``sol.ys`` is the group's own
        states (what interpolated coupling passes on), ``saved`` the
        full-width trajectory.

        The single solve site: every path (fast, scan, Strang, eager,
        interpolated) differs only in ``saveat`` and ``fill``. ``grid_saves``
        says whether every save lies on a lockstep group's step grid; None
        reads it off a concrete ``saveat``.
        """
        own_state = state_vec[..., own]
        # The unrolled stages pay on a narrow right-hand side; from a few
        # dozen states up they run no faster than diffrax's stage loop and
        # compile several times slower.
        solver = integ.solver
        if own_state.shape[-1] > UNROLL_MAX_STATES:
            solver = rolled(solver)
        if isinstance(integ.controller, dfx.ConstantStepSize):
            dt0_base = self._fixed_step(group_name)
            if integ.lockstep_steps is not None:
                # The default adjoint picks a handful of checkpoints from
                # the step bound and recomputes the forward pass between
                # them; a lockstep group knows its step count and stores
                # every step.
                if adjoint is self.adjoint and not self._adjoint_explicit:
                    adjoint = dfx.RecursiveCheckpointAdjoint(
                        checkpoints=self._checkpoints(
                            integ.lockstep_steps, own_state, saveat
                        )
                    )
                # Saves on the step grid read the interpolant at step ends
                # alone, where its endpoints are exact, so the stage slopes
                # are not carried.
                if grid_saves is None:
                    grid_saves = self._saves_on_grid(
                        saveat.subs.ts, t0, t1, dt0_base
                    )
                if grid_saves and is_unrolled(solver):
                    solver = unrolled(solver, dense=False)
        else:
            dt0_base = dt0_hint if dt0_hint is not None else self.dt0
            # An error-controlled group's step count is unknown here, and
            # a schedule spread over its step bound costs twice on a short
            # solve; it stores a fixed number of steps and recomputes past
            # them, or the count its plan sized from an eager solve.
            if adjoint is self.adjoint and not self._adjoint_explicit:
                adjoint = dfx.RecursiveCheckpointAdjoint(
                    checkpoints=self._checkpoints(
                        integ.checkpoints or ADAPTIVE_CHECKPOINTS,
                        own_state,
                        saveat,
                    )
                )
        # Nothing in the solve raises: a failure is its RESULTS code, which
        # _guard reads where the run's output leaves the compiled program.
        with checks_as_nan():
            sol = dfx.diffeqsolve(
                dfx.ODETerm(
                    _reduced(
                        rhs_fn,
                        own,
                        fill if fill is not None else _FrozenFill(state_vec),
                        state_vec.shape[-1],
                    )
                ),
                solver,
                t0=t0,
                t1=t1,
                dt0=(
                    None
                    if dt0_base is None
                    else jnp.minimum(dt0_base, t1 - t0)
                ),
                y0=own_state,
                saveat=saveat,
                stepsize_controller=self._controller_with_jumps(
                    integ.controller, jump_ts
                ),
                adjoint=adjoint,
                max_steps=integ.max_steps or self.max_steps,
                throw=False,
            )
        saved = (
            jnp.broadcast_to(
                state_vec, sol.ys.shape[:-1] + state_vec.shape[-1:]
            )
            .at[..., own]
            .set(sol.ys)
        )
        return sol, saved

    def _initial_step(self, rhs_fn, state_vec, own, t0, integ):
        """A group's first step at its launch state: Hairer's estimate from
        the field and its first-order change, scaled by the controller's
        tolerances — diffrax's own rule for ``dt0=None``, evaluated here so
        the compiled lanes can carry it as the group's first hint."""
        if own.size == 0:  # nothing to integrate: the window in one step
            return jnp.asarray(jnp.inf)
        term = dfx.ODETerm(
            _reduced(rhs_fn, own, _FrozenFill(state_vec), state_vec.shape[-1])
        )
        y0 = state_vec[..., own]
        ctrl = integ.controller
        order = integ.solver.error_order(term)
        if order is None:
            order = integ.solver.order(term)
        scale = ctrl.atol + ctrl.rtol * jnp.abs(y0)
        f0 = term.vf(t0, y0, None)
        d0, d1 = ctrl.norm(y0 / scale), ctrl.norm(f0 / scale)
        small = (d0 < 1e-5) | (d1 < 1e-5)
        h0 = jnp.where(small, 1e-6, 0.01 * d0 / jnp.where(small, 1.0, d1))
        f1 = term.vf(t0 + h0, y0 + h0 * f0, None)
        d2 = ctrl.norm((f1 - f0) / scale) / h0
        max_d = jnp.maximum(d1, d2)
        h1 = jnp.where(
            max_d <= 1e-15,
            jnp.maximum(1e-6, h0 * 1e-3),
            (0.01 / max_d) ** (1.0 / order),
        )
        return jnp.minimum(100 * h0, h1)

    def _initial_steps(self, group_rhs, write_idxs, integrators, state, t0):
        """The compiled lanes' first step per group: ``dt0`` when pinned, a
        lockstep group's fixed step, otherwise :meth:`_initial_step`."""
        if self.dt0 is not None:
            return jnp.full((len(group_rhs),), float(self.dt0))
        if not group_rhs:
            return jnp.zeros((0,))
        steps = []
        for gi, (gname, rhs) in enumerate(group_rhs):
            integ = integrators[gname]
            if isinstance(integ.controller, dfx.ConstantStepSize):
                steps.append(jnp.asarray(self._fixed_step(gname)))
            else:
                steps.append(
                    self._initial_step(rhs, state, write_idxs[gi], t0, integ)
                )
        return jnp.stack(steps)

    def _fixed_step(self, group_name: str) -> float:
        """The lockstep step for ``group_name``: the scalar ``fixed_dt``, or
        its entry in the per-group dict. The interpolated-coupling pass has
        no group of its own and takes the finest step named."""
        fd = self.fixed_dt
        if not isinstance(fd, dict):
            return float(fd)
        if group_name in fd:
            return float(fd[group_name])
        if group_name == "interpolated":
            return float(min(fd.values()))
        raise KeyError(
            f"fixed_dt names {sorted(fd)} but group {group_name!r} has no "
            "step; name every group, or pass one scalar for all of them."
        )

    def _group_step(
        self,
        rhs_fn,
        state_vec: jnp.ndarray,
        own: jnp.ndarray,
        t0,
        t1,
        integ: GroupIntegrator,
        adjoint: dfx.AbstractAdjoint,
        group_name: str = "",
        dt0_hint=None,
        jump_ts=None,
    ):
        """Trace-safe single-group ``diffeqsolve`` over ``[t0, t1]``, solved
        over ``own`` (the states this group evolves) with the rest held frozen.

        No Python-side guards or logging — ``t0``/``t1`` may be tracers, so
        this is the core used both inside ``lax.scan`` and by the eager
        :meth:`_solve_group`. Returns
        ``(final_vec, last_dt, result, num_steps, num_rejected)``.
        """
        sol, saved = self._reduced_solve(
            rhs_fn,
            state_vec,
            own,
            t0,
            t1,
            integ,
            adjoint,
            dfx.SaveAt(t1=True),
            dt0_hint=dt0_hint,
            group_name=group_name,
            jump_ts=jump_ts,
        )
        final_vec = saved[-1]
        # Average step over the interval — the settled step size, without
        # depending on Diffrax's internal controller_state API.
        last_dt = (t1 - t0) / jnp.maximum(sol.stats["num_steps"], 1)
        return (
            final_vec,
            last_dt,
            sol.result,
            sol.stats["num_steps"],
            sol.stats["num_rejected_steps"],
        )

    def _solve_group(
        self,
        rhs_fn,
        state_vec: jnp.ndarray,
        own: jnp.ndarray,
        keys: list[str],
        t0: float,
        t1: float,
        integ: GroupIntegrator,
        adjoint: dfx.AbstractAdjoint,
        group_name: str = "",
        dt0_hint: float | None = None,
        jump_ts=None,
    ) -> tuple[jnp.ndarray, float]:
        """Eager single-group solve — :meth:`_group_step` plus the
        empty-interval guard and optional debug logging. Returns
        ``(final_state_vec, last_dt, diag)``, ``diag`` being the
        ``(result, num_steps, num_rejected)`` triple recorded into stats."""
        if t1 <= t0:
            return (
                state_vec,
                (dt0_hint if dt0_hint is not None else self.dt0),
                (dfx.RESULTS.successful, 0, 0),
            )

        state_before = jnp.asarray(state_vec) if self.debug else None

        # Arrays, not Python floats: a float bound is baked into the traced
        # solve as a constant, so every macro window would compile anew.
        t0, t1 = jnp.asarray(t0, dtype=float), jnp.asarray(t1, dtype=float)
        final_vec, last_dt, result, n_steps_s, n_rej_s = self._group_step(
            rhs_fn,
            state_vec,
            own,
            t0,
            t1,
            integ,
            adjoint,
            group_name,
            dt0_hint,
            jump_ts,
        )
        diag = (result, n_steps_s, n_rej_s)

        if self.debug:
            deltas = jnp.abs(final_vec - state_before)
            max_idx = int(jnp.argmax(deltas))
            max_delta = float(deltas[max_idx])
            max_delta_key = keys[max_idx]
            any_nan = bool(jnp.isnan(final_vec).any())
            log.info(
                f"  [{group_name}] [{t0:.1f} -> {t1:.1f}]: "
                f"{int(n_steps_s)} steps ({int(n_rej_s)} rej) | "
                f"result={result} | "
                f"max Δ: {max_delta_key}={max_delta:.4g}"
                + (" *** NaN ***" if any_nan else "")
            )

        return final_vec, last_dt, diag

    def _until_failure(self, body, idle):
        """``body`` as a scan step that does nothing once a group has
        failed, emitting ``idle(carry)`` in its place.

        Only when the run raises on failure: nothing past the first failed
        solve is kept then, and every later window would spend its whole
        step budget on a state that is already lost. ``throw=False`` runs
        on, since its trajectory is what the caller reads. In a batch one
        failed member stops them all.
        """
        if not self.throw:
            return body

        def step(carry, x):
            failed = next(c for c in carry if isinstance(c, _Tally)).failed()
            if failed is False:
                return body(carry, x)
            return jax.lax.cond(
                eqxi.unvmap_any(failed),
                lambda: (carry, idle(carry)),
                lambda: body(carry, x),
            )

        return step

    def _guard(self, value, stats, integrators, keys):
        """``value``, unless a group failed and ``self.throw``: then a
        labelled error naming the group and the kind of failure.

        Called where a run's output leaves the Scheduler's own compiled
        program, never inside it: a raise from compiled code is a host
        callback, and XLA's persistent cache stores no program that holds
        one. Concrete results raise :class:`SolveFailed` from Python.
        Traced ones are part of a caller's program, and the check is baked
        into ``value`` with ``eqx.branched_error_if``, which keeps that
        program out of the cache; ``throw=False`` and
        :attr:`SchedulerResult.ok` keep it in.
        """
        if not self.throw:
            return value
        solved = [
            (g, st, integrators[g])
            for g, st in stats.items()
            if isinstance(st, dict) and "step_collapsed" in st
        ]
        if not solved:
            return value
        failed, collapsed = [], []
        for _, st, integ in solved:
            bad = st["result"] != dfx.RESULTS.successful
            failed.append(jnp.any(bad))
            # Measured on the explicit rung only; an implicit solve also
            # counts failed Newton iterations as rejections.
            collapsed.append(
                (not integ.stiff) & jnp.all(~bad | st["step_collapsed"])
            )
        reasons = [
            reason
            for g, _, integ in solved
            for reason in self._failure_reasons(g, integ)
        ]
        if is_traced(*failed, *collapsed):
            first = jnp.argmax(jnp.stack(failed))
            return eqx.branched_error_if(
                value,
                jnp.any(jnp.stack(failed)),
                2 * first + jnp.stack(collapsed)[first],
                reasons,
            )
        for i, (g, st, integ) in enumerate(solved):
            if not bool(failed[i]):
                continue
            idx, mag, nonfinite = _worst_state(value)
            idx = int(idx)
            kind = (
                f"{STEP_COLLAPSE} - nearly every step was rejected, so the "
                "solution blows up in finite time (a pole in a rate law, a "
                "runaway feedback); find the state that diverges, no solver "
                "setting integrates past it"
                if bool(collapsed[i])
                else (
                    "max_steps_reached - the stiff solve ran out of steps; "
                    "raise Scheduler(max_steps=...) or reduce the group's stiffness"
                    if bool(
                        jnp.any(st["result"] == dfx.RESULTS.max_steps_reached)
                    )
                    else "stiff/implicit-Newton divergence - the state got too "
                    "stiff for the implicit step (a fast mode; find the parameter "
                    "driving it)"
                )
            )
            log.error(
                "Scheduler SOLVE FAILED - group=%r solver=%s stiff=%s: %s. "
                "worst state=%s (|y|=%.3g)  any_nonfinite=%s",
                g,
                type(integ.solver).__name__,
                bool(integ.stiff),
                kind,
                (
                    keys[idx]
                    if keys is not None and 0 <= idx < len(keys)
                    else f"state#{idx}"
                ),
                float(mag),
                bool(nonfinite),
            )
            raise SolveFailed(
                reasons[2 * i + int(collapsed[i])], g, bool(collapsed[i])
            )
        return value

    @staticmethod
    def _failure_reasons(group_name: str, integ) -> tuple[str, str]:
        """What a failed group's error says: plainly, and when its step
        size collapsed."""
        head = (
            f"Scheduler: group {group_name!r} did not solve "
            f"(solver={type(integ.solver).__name__}, "
            f"stiff={bool(integ.stiff)})"
        )
        return (
            f"{head} - inspect result.ok / result.stats['diagnosis'] "
            "(run with throw=False) for the RESULTS kind and worst state.",
            f"{head}: {STEP_COLLAPSE}, nearly every step was rejected. The "
            "solution blows up in finite time at these parameter values (a "
            "pole in a rate law, a runaway feedback), which no solver "
            "integrates past - run with throw=False and read the saved "
            "trajectory for the state that diverges.",
        )

    def _solve_group_interpolated(
        self,
        rhs_fn,
        state_vec: jnp.ndarray,
        own: jnp.ndarray,
        t0: float,
        t1: float,
        prev_interpolant: Any | None = None,
        prev_idxs: jnp.ndarray | None = None,
        *,
        integ: GroupIntegrator,
        adjoint: dfx.AbstractAdjoint,
        dt0_hint: float | None = None,
        jump_ts=None,
    ) -> tuple[jnp.ndarray, Any, float, tuple]:
        """Solve one group, sampling its trajectory on a fixed grid so the next
        group can splice in this group's evolving variables.

        Given ``prev_interpolant`` (a ``(t0, t1, ys)`` fixed-size sample), this
        group's RHS sees the previous group's evolved variables interpolated at
        the current solver time, keeping its own ``y`` for everything else — so
        it feels that trajectory inside the macro step rather than a frozen
        snapshot. The static sample size lets the same routine run eagerly and
        inside the compiled ``lax.scan``.

        Returns ``(final_state_vec, sample, last_dt, diag)``.
        """
        k = self.coupling_interp_points
        if t1 > t0:
            # Arrays for the same reason as in _solve_group; the empty-interval
            # guard below still compares the Python values.
            t0_arr, t1_arr = jnp.asarray(t0, dtype=float), jnp.asarray(
                t1, dtype=float
            )
        else:
            t0_arr, t1_arr = t0, t1
        grid = t0_arr + jnp.linspace(0.0, 1.0, k) * (t1_arr - t0_arr)
        own_vec = state_vec[..., own]
        if t1 <= t0:
            ys_deg = jnp.broadcast_to(own_vec, (k,) + own_vec.shape)
            return (
                state_vec,
                (t0, t1, ys_deg),
                (dt0_hint if dt0_hint is not None else self.dt0),
                (dfx.RESULTS.successful, 0, 0),
            )

        if prev_interpolant is not None and prev_idxs is not None:
            p_t0, p_t1, p_ys = prev_interpolant
            fill = _interp_fill(state_vec, p_t0, p_t1, p_ys, prev_idxs)
        else:
            fill = _FrozenFill(full=state_vec)

        sol, saved = self._reduced_solve(
            rhs_fn,
            state_vec,
            own,
            t0_arr,
            t1_arr,
            integ,
            adjoint,
            dfx.SaveAt(ts=grid),
            fill=fill,
            dt0_hint=dt0_hint,
            group_name="interpolated",
            jump_ts=jump_ts,
        )
        final_vec = saved[-1]
        last_dt = (t1 - t0) / jnp.maximum(sol.stats["num_steps"], 1)
        diag = (
            sol.result,
            sol.stats["num_steps"],
            sol.stats["num_rejected_steps"],
        )
        return final_vec, (t0_arr, t1_arr, sol.ys), last_dt, diag

    @staticmethod
    def _is_due(t: float, t_next: float, dt_step: float) -> bool:
        """Check if a discrete process should fire in the interval (t, t_next].

        A process with dt_step fires whenever a multiple of dt_step falls
        within the interval.
        """
        if dt_step <= 0:
            return False
        # Number of complete periods at t and t_next
        n_before = int(t / dt_step)
        n_after = int(t_next / dt_step)
        if t_next % dt_step < _TIME_EPS:  # exact alignment
            n_after = int(round(t_next / dt_step))
        return n_after > n_before
