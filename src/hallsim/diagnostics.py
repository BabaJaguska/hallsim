"""Pre-flight stability screening for composed models.

A composite is only as trustworthy as its parts, and the dangerous failures are
silent: a model that *looks* like it ran but produced numerical garbage. Screen
each constituent on its own for three modes:

- **exploding** — unbounded growth / NaN. Often numerical rather than
  biological: an explicit solver at loose tolerance pumps energy into an
  oscillator until it diverges (Geva-Zatorsky 2006 p53 does this at
  ``rtol=1e-4``, and is bounded at ``1e-5``).
- **vanishing** — every state collapses to ~0; the subsystem contributes
  nothing.
- **tolerance-sensitive** — the load-bearing check. If the trajectory changes
  materially between a loose and a tight tolerance, the result is
  solver-dependent and is not yet a result *at the loose tolerance*. The
  finding names the tolerance to use (``NumericalReport.rtol_required``); it does
  not condemn the model, and only ``exploding`` gates
  :attr:`NumericalReport.blocking`.

  Read it with care on an oscillator. The measure is pointwise
  ``max|y_loose - y_tight|``, so a limit cycle whose period shifts by one part
  in 1e5 accumulates phase until the two runs are half a period apart, at
  which point the difference is the full amplitude on an orbit that is
  otherwise identical. Compare cycle-average or phase-aligned quantities
  before concluding a cycling model is solver-dependent.

Each model runs on its **native clock** over a window in its own time unit — a
few characteristic times, not the composite's full horizon. Solver steps are
capped so a pathological model fails fast rather than hanging.

Use :func:`numerical_check` before trusting a composite, or on
``single_process_composite(proc)`` for one model;
``demos/subsystem_diagnostics.py`` is the visual version.

**Is it the model or is it us?** When an SBML import is flagged, the screen
re-integrates it with an independent explicit integrator and reports via
``NumericalReport.framework_suspect``. Bounded there but failing here means the
problem is solver config, atol scale, or timescale grouping — not the model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from hallsim.composite import Composite, single_process_composite
from hallsim.config import DEFAULT_ATOL, DEFAULT_MAX_STEPS
from hallsim.process import PortRole
from hallsim.scheduler import Scheduler

log = logging.getLogger(__name__)


@dataclass
class NumericalReport:
    """Verdict from screening one process solo.

    ``ok`` is True only when every check is clean, and is the strict gate.
    ``blocking`` is the narrow one: True only when the run produced no usable
    trajectory. Between them sit :attr:`advisories`, findings that qualify a
    run that did succeed — each carries an action, and none of them is
    "discard the model".

    ``undriven`` is the exception: it reports that the process only moves
    when something drives its INPUT ports (a coupling edge, a clamp, a
    param-input), so the flags were measured under a probe drive rather
    than at the port defaults. It describes the screen, not a defect, and
    does not gate ``ok``.

    ``not_at_rest`` is likewise descriptive: ``rest_tau`` is how fast the
    quickest state (``rest_state``) leaves the declared initial condition, and
    a stimulus applied at t=0 is *supposed* to move it. It gates nothing, but a
    τ far below the horizon means most of the run is relaxation — decide
    whether to equilibrate before reading anything off the trajectory.
    """

    name: str
    exploding: bool
    vanishing: bool
    tolerance_sensitive: bool
    max_abs: float
    tol_rel_diff: float
    detail: str = ""
    framework_suspect: bool = False
    tunes: bool | None = None
    negative: bool = False
    undriven: bool = False
    not_at_rest: bool = False
    rest_tau: float = float("inf")
    rest_state: str = ""
    #: States that never leave zero over the screen, by store path. The
    #: parameters reachable only through them are unidentifiable here.
    constant_zero: tuple[str, ...] = ()
    #: The tolerances the two comparison runs used, so a reader of the report
    #: can act on tolerance_sensitive without re-deriving them.
    rtol_loose: float = 1e-3
    rtol_tight: float = 1e-7
    #: The composite could not be built, so no trajectory exists. Distinct
    #: from ``exploding``: a model that never ran did not blow up, and calling
    #: it EXPLODING sends the reader to solver tolerances instead of to the
    #: construction error.
    did_not_construct: bool = False
    #: Grew past the growth threshold and is still rising at the horizon,
    #: and an independent integrator reaches the same peak: growth over the
    #: screened span, not divergence. Advisory — the horizon may simply be
    #: shorter than the model's own.
    growing: bool = False
    #: ASSIGNED paths that were not finite somewhere on the run: undefined
    #: quantities (a fraction that is 0/0 at t = 0), reported by name and
    #: kept out of the divergence verdict.
    undefined_assigned: tuple = ()
    #: Paths nothing in the composite reads that outgrew the states it does
    #: read — the accumulators whose exclusion changed the growth verdict.
    #: Their peak is still in :attr:`max_abs` and their tolerance sensitivity
    #: still counts.
    terminal: tuple[str, ...] = ()

    @property
    def failed(self) -> tuple[str, ...]:
        """The checks that keep :attr:`ok` False, by name: the report's own
        flags, and ``not_tunable`` for ``tunes is False``. Empty when ok."""
        hit = {
            "did_not_construct": self.did_not_construct,
            "exploding": self.exploding,
            "vanishing": self.vanishing,
            "tolerance_sensitive": self.tolerance_sensitive,
            "negative": self.negative,
            "growing": self.growing,
            "not_tunable": self.tunes is False,
        }
        return tuple(name for name, failed in hit.items() if failed)

    @property
    def ok(self) -> bool:
        """No concerns at all — every check clean. :attr:`failed` names the
        ones that are not."""
        return not self.failed

    @property
    def blocking(self) -> bool:
        """The run produced no usable trajectory.

        Only ``exploding`` qualifies. The other findings all describe a run
        that *succeeded*, and each has an action attached that is not
        "discard the model":

        - ``tolerance_sensitive`` compares two finite trajectories and reports
          that they differ. That says which rtol to integrate at
          (:attr:`rtol_required`), and it fires on any limit cycle whose
          period shifts slightly with tolerance — pointwise
          ``max|y_loose - y_tight|`` reaches full amplitude once the two are
          half a period apart, however well-behaved the orbit is.
        - ``negative`` may be a domain violation or a state that is not a
          concentration; the check cannot tell which.
        - ``vanishing`` is degenerate, not unusable.
        - ``tunes is False`` blocks calibration, not simulation.

        ``did_not_construct`` is the other member: there is no trajectory at
        all, so there is nothing to qualify.

        A caller wanting the strict gate still has :attr:`ok`.
        """
        return self.exploding or self.did_not_construct

    @property
    def advisories(self) -> tuple[str, ...]:
        """Findings that qualify the run without invalidating it."""
        out = []
        if self.tolerance_sensitive:
            out.append(
                f"tolerance-sensitive ({self.tol_rel_diff:.3g} peak-relative "
                f"between rtol {self.rtol_loose:.0e} and "
                f"{self.rtol_tight:.0e}) - integrate at rtol <= "
                f"{self.rtol_required:.0e}; on a limit cycle this is usually "
                f"phase drift rather than an unstable trajectory"
            )
        if self.negative:
            out.append(
                "a state that started non-negative went materially negative "
                "- a domain violation if it is a concentration"
            )
        if self.vanishing:
            out.append("every state decayed to zero")
        if self.undefined_assigned:
            out.append(
                "assigned quantity undefined (non-finite) on part of the run: "
                + ", ".join(self.undefined_assigned)
                + " - a 0/0 at t = 0 is the usual cause; the integrated "
                "states are judged without it"
            )
        if self.growing:
            out.append(
                "still growing at the horizon, past 1000x its initial scale; "
                "an independent integrator reaches the same peak, so this is "
                "growth over the screened span rather than divergence - "
                "screen over the model's own span before reading more into it"
            )
        if self.tunes is False:
            out.append("non-finite gradient - not calibratable as configured")
        if self.terminal:
            out.append(
                "nothing in this composite reads "
                + ", ".join(self.terminal)
                + ", and they outgrow every state it does read, so their "
                "growth is by construction and is not counted as divergence "
                "- wire a reader before treating one as an output"
            )
        return tuple(out)

    @property
    def rtol_required(self) -> float:
        """The tolerance this model needs, given what the screen measured."""
        return self.rtol_tight if self.tolerance_sensitive else self.rtol_loose

    def __str__(self) -> str:
        flags = [name.upper().replace("_", "-") for name in self.failed]
        if self.undriven:
            flags.append("UNDRIVEN")
        if self.not_at_rest:
            flags.append("NOT-AT-REST")
        if self.tunes is None:
            flags.append("TUNABILITY-NOT-CHECKED")
        if self.framework_suspect:
            flags.append("FRAMEWORK-SUSPECT")
        verdict = " + ".join(flags) if flags else "ok"
        return (
            f"{self.name:>14}: {verdict:<38} "
            f"max|y|={self.max_abs:.3g}  tol-rel-diff={self.tol_rel_diff:.3g}"
            + (f"  [{self.detail}]" if self.detail else "")
        )


def _on_native_clock(process):
    """Return the process running on its own native clock (time_scale=1).

    An SBMLProcess reconciled into a composite carries a non-unit
    ``time_scale``; screening should test the model's intrinsic dynamics,
    so normalise it back to native. Non-SBML processes pass through.
    """
    if hasattr(process, "native_time_seconds") and hasattr(
        process, "reconciled_to"
    ):
        return process.reconciled_to(process.native_time_seconds)
    return process


def rest_timescale(composite, t=0.0, exclude=None) -> tuple[float, str]:
    """Fastest state's ``τ = |y₀| / |f(t, y₀)|`` at ``y0`` → ``(τ, path)``.

    How long the quickest-moving state would take to change by 100% of itself
    from the declared initial condition. A published initial condition is often
    a fitted experimental starting point rather than a rest state, and one far
    from rest spends the run relaxing — a transient that, in a composite, is
    injected into every process downstream of it through the coupling edges.

    ``τ`` rather than ``‖f(y₀)‖`` because the norm carries the model's units and
    is not comparable between models, while a time compares directly against the
    horizon and the save interval. Returns ``inf`` for a genuine rest state.
    States at zero are scaled by the median magnitude of the non-zero ones, so
    an empty pool is not reported as infinitely fast. A state nothing reads is
    skipped: it has no rest state to be away from. ``exclude`` names those
    paths where the caller knows them from a wider composite than this one.
    """
    keys = list(composite.store_keys())
    y0 = composite.initial_state_vec()
    rhs, _ = composite.build_rhs()
    f = np.abs(np.asarray(rhs(t, y0)))
    y = np.abs(np.asarray(y0))
    nonzero = y[y > 0]
    scale = np.maximum(y, np.median(nonzero) if nonzero.size else 1.0)
    tau = np.where(f > 0, scale / np.maximum(f, 1e-300), np.inf)
    skip = (
        _terminal_paths(composite) if exclude is None else frozenset(exclude)
    )
    terminal = np.asarray(
        [j for j, k in enumerate(keys) if k in skip], dtype=int
    )
    if 0 < terminal.size < tau.size:
        tau[terminal] = np.inf
    i = int(np.argmin(tau))
    return float(tau[i]), keys[i]


def _solo_run(
    comp, t_end, rtol, atol, n_save, max_steps, sched_kwargs, probe=None
):
    if probe is not None:
        comp = comp.with_initial(
            comp.initial_state_vec().at[comp.unfed_input_indices()].set(probe)
        )
    res = Scheduler(
        rtol=rtol, atol=atol, max_steps=max_steps, **sched_kwargs
    ).run(
        comp,
        t_span=(0.0, t_end),
        macro_dt=t_end,
        save_dt=t_end / n_save,
    )
    ys = np.asarray(res.ys)
    keys = list(res.keys)
    # An assigned column is recomputed from the state, never integrated; a
    # non-finite one is an undefined quantity (0/0 at t = 0), not a
    # diverging solve, so it is reported by name and kept out of the verdict.
    assigned = np.asarray(comp.assigned_indices(keys))
    undefined = tuple(
        keys[int(i)]
        for i in assigned
        if not np.isfinite(ys[..., int(i)]).all()
    )
    drop = list(assigned)
    if probe is not None:
        # The probed paths are held constants, not dynamics — judging the run
        # on them would let the probe value itself pass for a live trajectory.
        drop += list(np.asarray(comp.unfed_input_indices(keys)))
    full = ys
    dropped = set(int(i) for i in drop)
    kept = tuple(k for i, k in enumerate(keys) if i not in dropped)
    if drop:
        ys = np.delete(ys, np.asarray(sorted(dropped), dtype=int), axis=-1)
    return ys, undefined, full, kept


def operating_range(
    model,
    paths=None,
    *,
    t_end: float = 100.0,
    n_save: int = 200,
    rtol: float = 1e-6,
    atol: float = DEFAULT_ATOL,
    max_steps: int = DEFAULT_MAX_STEPS,
):
    """``{path: OperatingRange}`` — the band each path spans over a solo run.

    The envelope a deposit occupies under its own dynamics, so a coupling edge
    can be placed from the models rather than from experimental data
    (:func:`hallsim.models.gain_edge.place_gain_from_ranges`). Pass a
    ``Process`` or a ``Composite``; ``paths`` defaults to every stored path.

    A single run gives the band the model reaches unperturbed. For the band it
    spans *across conditions* — usually the one an edge should be placed from
    — run it once per condition and take the union, or use
    :meth:`hallsim.calibration.CalibrationProblem.operating_ranges`, which
    routes through the same simulation the loss uses.
    """
    from hallsim.calibration import OperatingRange

    comp = (
        model
        if isinstance(model, Composite)
        else single_process_composite(model)
    )
    res = Scheduler(rtol=rtol, atol=atol, max_steps=max_steps).run(
        comp,
        t_span=(0.0, t_end),
        macro_dt=t_end,
        save_dt=t_end / n_save,
    )
    keys = list(res.keys)
    wanted = list(paths) if paths is not None else keys
    missing = [p for p in wanted if p not in keys]
    if missing:
        raise KeyError(
            f"{missing} are not stored paths of this model; it stores "
            f"{keys[:12]}{' ...' if len(keys) > 12 else ''}."
        )
    ys = np.asarray(res.ys)
    out = {}
    for path in wanted:
        col = ys[..., keys.index(path)]
        out[path] = OperatingRange(
            lo=float(np.min(col)),
            mean=float(np.mean(col)),
            hi=float(np.max(col)),
        )
    return out


def _and(detail: str, clause: str) -> str:
    return (detail + "; " if detail else "") + clause


@dataclass
class _Verdict:
    """Flags read off one loose/tight pair of solo trajectories."""

    exploding: bool
    vanishing: bool
    tolerance_sensitive: bool
    negative: bool
    #: Peak over the states something reads — what the growth gate compares.
    peak: float
    #: Peak over every state, including the unread ones: what the trajectory
    #: actually reached, and what an independent integrator is compared to.
    full_peak: float
    tol_rel_diff: float
    detail: str


def _terminal_paths(comp) -> frozenset:
    """Store paths nothing in ``comp`` reads; empty if the structure cannot be
    read — a screen must never be the thing that fails."""
    from hallsim.structure import terminal_states

    try:
        keys = list(comp.store_keys())
        return frozenset(keys[i] for i in terminal_states(comp, keys))
    except Exception as exc:
        log.warning(
            "could not read which paths are read (%s: %s); every state is "
            "judged, so an accumulator may read as growth.",
            type(exc).__name__,
            exc,
        )
        return frozenset()


def _unread_in_field(comp, candidates, states) -> frozenset:
    """Of ``candidates``, those whose column is exactly zero in the RHS at
    every probed state.

    A declared dependency that omits a read leaves a state's column empty in
    the sparsity pattern while the field excites it, so terminality is checked
    against the field as well as the declaration — otherwise an
    under-declaration turns into hidden divergence.
    """
    if not candidates:
        return frozenset()
    try:
        keys = list(comp.store_keys())
        rhs, _ = comp.build_rhs()
        index = {k: i for i, k in enumerate(keys)}
        probes = [comp.initial_state_vec()] + [
            jnp.asarray(s) for s in (states or ())
        ]

        def moves(j):
            tangent = jnp.zeros(len(keys)).at[j].set(1.0)
            return any(
                float(
                    jnp.max(
                        jnp.abs(
                            jax.jvp(lambda y: rhs(0.0, y), (p,), (tangent,))[1]
                        )
                    )
                )
                != 0.0
                for p in probes
            )

        return frozenset(
            p for p in candidates if p in index and not moves(index[p])
        )
    except Exception:
        return frozenset()


def _verdict(
    y_tight,
    y_loose,
    growth_threshold,
    tol_rel_threshold,
    rtol_loose,
    rtol_tight,
    atol: float = DEFAULT_ATOL,
    terminal: np.ndarray | None = None,
) -> _Verdict:
    finite = bool(np.all(np.isfinite(y_tight)))
    # Growth and collapse are judged on the states something reads, because an
    # unread one accumulates by construction. Every column still reports its
    # own peak and its own tolerance sensitivity.
    # Every column terminal leaves nothing to judge growth on, and judging
    # them instead would make the verdict turn on whether one bounded state
    # happens to sit beside them.
    core_t = y_tight
    if terminal is not None and terminal.any():
        core_t = y_tight[..., ~terminal]
    all_terminal = core_t.shape[-1] == 0 if core_t.ndim else True
    if all_terminal:
        core_t = np.zeros_like(y_tight[..., :1])
    peak = float(np.nanmax(np.abs(core_t))) if core_t.size else 0.0
    full_peak = float(np.nanmax(np.abs(y_tight))) if y_tight.size else 0.0
    init_scale = max(float(np.max(np.abs(core_t[0]))) if finite else 0.0, 1.0)
    final_peak = (
        float(np.max(np.abs(core_t[int(0.9 * len(core_t)) :])))
        if finite
        else float("inf")
    )
    mid_peak = (
        float(np.max(np.abs(core_t[: int(0.5 * len(core_t))])))
        if finite
        else 0.0
    )
    exploding = (not finite) or (
        peak > growth_threshold * init_scale and final_peak > 2.0 * mid_peak
    )
    # Collapsed to nothing on its own scale, or below what the solver can
    # resolve: an absolute floor alone would call every molar-scale model
    # dead.
    vanishing = (
        finite
        and not all_terminal
        and bool(np.all(np.abs(core_t[-1]) < max(atol, 1e-6 * peak)))
    )

    # Domain violation: a state that starts non-negative but dips materially
    # below zero during the run — a concentration/activity that went negative.
    # Gating on "started non-negative" exempts legitimately-signed states
    # (e.g. ERiQ's negative-valued regulatory integrators); the scaled
    # threshold ignores sub-percent numerical undershoot near zero.
    negative = False
    if finite and y_tight.size:
        started_nonneg = y_tight[0] >= -1e-9
        most_neg = np.min(y_tight, axis=0)
        neg_thresh = -0.02 * np.maximum(np.max(np.abs(y_tight), axis=0), 1e-12)
        negative = bool(np.any(started_nonneg & (most_neg < neg_thresh)))

    # Every column counts, each against its own scale: an unread column shares
    # its scale with nothing, so normalising it by the peak of the states that
    # are read would hide a solver-dependent accumulator behind them.
    tol_rel_diff = float("inf")
    if finite and y_loose.shape == y_tight.shape:
        per_column = np.nanmax(np.abs(y_loose - y_tight), axis=0)
        column_scale = np.maximum(
            np.nanmax(np.abs(y_tight), axis=0), max(atol, 1e-12)
        )
        core_scale = max(peak, 1e-12)
        if terminal is not None and terminal.size == per_column.size:
            column_scale = np.where(terminal, column_scale, core_scale)
        else:
            column_scale = np.full_like(per_column, core_scale)
        tol_rel_diff = float(np.nanmax(per_column / column_scale))
    tolerance_sensitive = tol_rel_diff > tol_rel_threshold

    detail = ""
    if exploding and not finite:
        detail = "non-finite (NaN/Inf)"
    elif exploding:
        detail = f"grew {peak / init_scale:.0f}x initial, still rising"
    elif tolerance_sensitive:
        detail = (
            f"rtol {rtol_loose:.0e} vs {rtol_tight:.0e} disagree "
            f"by {tol_rel_diff * 100:.0f}%"
        )
    elif negative:
        detail = "a non-negative state went materially negative"

    return _Verdict(
        exploding=exploding,
        vanishing=vanishing,
        tolerance_sensitive=tolerance_sensitive,
        negative=negative,
        peak=peak,
        full_peak=full_peak,
        tol_rel_diff=tol_rel_diff,
        detail=detail,
    )


def _native_finite(
    process, t_end: float, n_steps: int, atol: float = DEFAULT_ATOL, y0=None
):
    """Integrate an SBML-imported process with a solver configuration the
    Scheduler does not use — bare diffrax ``Kvaerno5`` with its own
    per-step chord, no routing, no ladder — over ``[0, t_end]`` on the
    model's native clock, recomputing the assignment rules between saved
    points. The independent reference for the "is it the model or is it
    us?" check. Bounded: a million steps, and a solve that does not finish
    returns ``None`` rather than an answer. Returns ``(max_abs, finite)``,
    or ``None`` for a non-SBML process or a reference that could not run.
    """
    core = getattr(process, "_model", None)
    if core is None or not hasattr(process, "_species_y0"):
        return None
    try:
        import diffrax as dfx

        y0 = jnp.asarray(process._species_y0 if y0 is None else y0)
        c0 = process._c
        w0 = process._w0

        def rhs(t, y, args):
            w = core.assignmentfunc(y, w0, c0, t) if w0 is not None else w0
            return core.ratefunc(y, t, w, c0)

        sol = dfx.diffeqsolve(
            dfx.ODETerm(rhs),
            dfx.Kvaerno5(root_finder=dfx.VeryChord(rtol=1e-6, atol=atol)),
            0.0,
            float(t_end),
            None,
            y0,
            saveat=dfx.SaveAt(ts=jnp.linspace(0.0, float(t_end), n_steps)),
            stepsize_controller=dfx.PIDController(rtol=1e-6, atol=atol),
            max_steps=1_000_000,
            throw=False,
        )
        if sol.result != dfx.RESULTS.successful:
            return None
        ys = np.asarray(sol.ys)
    except Exception:
        return None
    finite = bool(np.all(np.isfinite(ys)))
    max_abs = float(np.nanmax(np.abs(ys))) if ys.size else 0.0
    return max_abs, finite


def _core_field(process, core, comp, cp, ts, rows):
    """``val -> stacked rates`` of an imported model's compiled core with
    the probed constant set to ``val``, at the given times and store rows;
    ``None`` when the constant is not in the core's vector."""
    name = str(cp.field).split(".", 1)[1]
    j = core.c_indexes.get(name)
    if j is None:
        return None
    idx = comp.store_index()
    pname = next(iter(comp.processes))
    cols = [idx.get(f"{pname}/{n}") for n in core.y_indexes]
    y_init = jnp.asarray(process._species_y0, float)
    c0 = jnp.asarray(process._c, float)
    w0 = jnp.asarray(process._w0, float) if process._w0 is not None else None
    core_rows = [
        jnp.asarray(
            [
                (row[c] if c is not None else y_init[k])
                for k, c in enumerate(cols)
            ]
        )
        for row in rows
    ]

    def fn(val):
        c = c0.at[j].set(val)
        outs = []
        for t, y in zip(ts, core_rows):
            w = core.assignmentfunc(y, w0, c, t) if w0 is not None else w0
            outs.append(core.ratefunc(y, t, w, c))
        return jnp.stack(outs)

    return fn


def _tunes(
    comp,
    t_end: float,
    n_probe: int = 2,
    sched_kwargs=None,
    probe=None,
    atol: float = DEFAULT_ATOL,
    through_solve: bool = False,
    states=None,
):
    """Forward-mode gradient finiteness — the 'tunes' half of the rule.

    The constituents-first rule requires each model both *runs* and
    *tunes*: a finite forward-mode gradient w.r.t. one of its parameters.
    By default that is the gradient of the *field* at the initial state and
    at ``states`` sampled from the run — an eager ``jax.jvp`` of the
    right-hand side, no compile, milliseconds — which catches what makes a
    deposit uncalibratable in practice: a square root or a power whose
    derivative is not finite where the model sits. ``through_solve=True``
    differentiates a state summary through ``Scheduler.run`` instead (the
    ForwardMode path calibration uses), retrying a stiff model on the
    implicit solver; that is one compile and one solve per probe.

    Returns ``(tunes, needs_implicit)``: ``tunes`` True if the gradients
    are finite, False if not, ``needs_implicit`` True when only the implicit
    solver works (through the solve only). ``(None, False)`` when the
    process exposes no calibratable parameters.
    """
    sched_kwargs = sched_kwargs or {}
    name = next(iter(comp.processes))
    process = comp.processes[name]
    probes = process.calibratable_params()[:n_probe]
    if not probes:
        return None, False

    if not through_solve:
        y0 = comp.initial_state_vec()
        if probe is not None:
            y0 = y0.at[comp.unfed_input_indices()].set(probe)
        rows = [y0] + [jnp.asarray(r) for r in (states or [])]
        ts = [0.0] + [
            t_end * (i + 1) / (len(rows)) for i in range(len(rows) - 1)
        ]
        core = getattr(process, "_model", None)
        for cp in probes:
            if core is not None and str(cp.field).startswith("parameters."):
                # An imported model: differentiate the compiled core's rate
                # function in its constants vector directly. No composite
                # is rebuilt and nothing is traced beyond the field.
                fn = _core_field(process, core, comp, cp, ts, rows)
            else:

                def fn(val, field=cp.field):
                    varied = comp.with_params({f"{name}.{field}": val})
                    rhs, _ = varied.build_rhs()
                    return jnp.stack([rhs(t, y) for t, y in zip(ts, rows)])

            if fn is None:
                continue
            try:
                _, tangent = jax.jvp(
                    fn, (jnp.asarray(cp.default, float),), (jnp.ones(()),)
                )
            except Exception as exc:
                log.debug("tunability probe on %s raised: %s", cp.field, exc)
                return False, False
            if not bool(jnp.all(jnp.isfinite(tangent))):
                return False, False
        return True, False

    def all_finite(sched):
        for cp in probes:

            def loss(val, field=cp.field):
                varied = comp.with_params({f"{name}.{field}": val})
                if probe is not None:
                    varied = varied.with_initial(
                        varied.initial_state_vec()
                        .at[varied.unfed_input_indices()]
                        .set(probe)
                    )
                res = sched.run(
                    varied,
                    t_span=(0.0, t_end),
                    macro_dt=t_end,
                )
                return jnp.sum(res.ys[-1])

            try:
                _, tangent = jax.jvp(loss, (cp.default,), (1.0,))
            except Exception:
                return False
            if not bool(jnp.isfinite(tangent)):
                return False
        return True

    # warm_up runs eagerly outside the jvp trace so the stiffness verdict is
    # cached before tracing (analysis can't read tracer Jacobians). Warming
    # the first probe too: cold, it falls back to Tsit5 for every group,
    # which warns on a model that passes and grinds on a stiff one.
    s_first = Scheduler(atol=atol, **sched_kwargs)
    try:
        s_first.warm_up(comp, t_span=(0.0, t_end), macro_dt=t_end)
    except Exception:
        pass
    if all_finite(s_first):
        return True, False

    s_imp = Scheduler(auto_stiffness=True, atol=atol)
    try:
        s_imp.warm_up(comp, t_span=(0.0, t_end), macro_dt=t_end)
    except Exception:
        return False, False
    if all_finite(s_imp):
        return True, True
    return False, False


def numerical_check(
    composite: Composite,
    t_end: float | dict[str, float],
    *,
    rtol_loose: float = 1e-3,
    rtol_tight: float = 1e-7,
    atol: float = DEFAULT_ATOL,
    tol_rel_threshold: float = 0.05,
    growth_threshold: float = 1e3,
    n_save: int = 400,
    max_steps: int = DEFAULT_MAX_STEPS,
    check_tunability: bool | str = True,
    input_probe: float = 1.0,
    **sched_kwargs,
) -> list[NumericalReport]:
    """Screen every continuous member of ``composite`` solo, each from the
    composite's start, over ``[0, t_end]`` **native** time units of that
    member — a few of the model's own characteristic times (~30000 for a
    second-scale NF-κB oscillator, ~50 for a day-scale senescence model), on
    its native clock regardless of composite reconciliation.

    One :class:`NumericalReport` per member, in order; ``assert all(r.ok for r
    in reports)`` in a test. ``t_end`` is one window for every member, or
    ``{member: window}`` to screen only those named, since each model needs
    a window matched to its own timescale. A lone process is screened as
    ``numerical_check(single_process_composite(proc), t_end)``.

    A member runs alone but starts where the composite starts it: its paths
    take the composite's values, so an equilibrated or declared start is
    what gets screened, and the composite's values on its INPUT paths stand
    in for the probe drive. The report says when that start differs from the
    member's own port defaults.

    Flags ``exploding`` (non-finite, or peak > ``growth_threshold`` × initial
    scale and still rising), ``vanishing`` (all states end within 1e-9 of
    zero), ``tolerance_sensitive`` (loose vs tight differ by more than
    ``tol_rel_threshold``, peak-normalised), and ``negative`` (a non-negative
    state dipped out of domain). Exceeding ``max_steps`` reads as exploding.

    An SBML import flagged exploding is re-integrated with an independent
    stepper; bounded there sets ``framework_suspect``. A component that only
    moves when driven would read as ``vanishing``, so it is re-screened with
    unfed INPUT paths held at ``input_probe`` — if that wakes it the report is
    ``undriven`` (not a defect) and every flag describes the driven run.

    ``atol`` is the absolute tolerance every run here integrates at, the
    production default unless given; a model whose concentrations sit far
    below it (molar units) needs a smaller one, the same one it will be
    simulated at.

    ``check_tunability`` (default) also verifies the *tunes* half of the
    constituents-first rule via a finite forward-mode gradient through
    ``Scheduler.run``.

    ``sched_kwargs`` reach the :class:`Scheduler`, so the screen runs under the
    same solver configuration production will — required for a stiff model,
    which the default explicit solver would flag as exploding.
    """
    procs = composite.continuous_processes()
    if isinstance(t_end, dict):
        unknown = sorted(set(t_end) - set(procs))
        if unknown:
            raise ValueError(
                f"screen: no continuous process named {unknown}. Known: "
                f"{sorted(procs)}. A window whose name no longer matches (a "
                "renamed process) would otherwise screen nothing and read "
                "as a pass."
            )
        unscreened = sorted(set(procs) - set(t_end))
        if unscreened:
            log.warning(
                "screen: no window given for %s - not screened.", unscreened
            )
        windows = {name: float(w) for name, w in t_end.items()}
    else:
        windows = {name: float(t_end) for name in procs}
    settings = dict(
        rtol_loose=rtol_loose,
        rtol_tight=rtol_tight,
        atol=atol,
        tol_rel_threshold=tol_rel_threshold,
        growth_threshold=growth_threshold,
        n_save=n_save,
        max_steps=max_steps,
        check_tunability=check_tunability,
        input_probe=input_probe,
        **sched_kwargs,
    )
    state = composite.initial_state()
    parent_terminal = _terminal_paths(composite)
    reports = []
    for name, window in windows.items():
        proc = _on_native_clock(procs[name])
        try:
            solo = single_process_composite(proc, name)
        except Exception as exc:
            reports.append(
                NumericalReport(
                    name=name,
                    exploding=False,
                    vanishing=False,
                    tolerance_sensitive=False,
                    max_abs=float("nan"),
                    tol_rel_diff=float("nan"),
                    did_not_construct=True,
                    detail=(
                        "composite did not build: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                    rtol_loose=rtol_loose,
                    rtol_tight=rtol_tight,
                )
            )
            continue
        parent_row = composite.topology.get(name, {})
        start = {}
        member_terminal = set()
        for port, own in solo.topology[name].items():
            for own_path, parent_path in zip(own, parent_row.get(port, own)):
                start[own_path] = state[parent_path]
                if parent_path in parent_terminal:
                    member_terminal.add(own_path)
        defaults = np.asarray(solo.initial_state_vec())
        solo = solo.with_initial(start)
        moved = not np.allclose(defaults, np.asarray(solo.initial_state_vec()))
        note = (
            "screened from the composite's start, not the port defaults"
            if moved
            else ""
        )
        reports.append(
            _check_member(
                solo,
                name,
                window,
                start_note=note,
                terminal_paths=frozenset(member_terminal),
                **settings,
            )
        )
    return reports


def _check_member(
    comp,
    name,
    t_end,
    *,
    rtol_loose,
    rtol_tight,
    atol,
    tol_rel_threshold,
    growth_threshold,
    n_save,
    max_steps,
    check_tunability,
    input_probe,
    start_note="",
    terminal_paths=None,
    **sched_kwargs,
) -> NumericalReport:
    proc = comp.processes[name]
    core = getattr(proc, "_model", None)
    species_start = None
    if core is not None:
        idx = comp.store_index()
        cols = [idx.get(f"{name}/{s}") for s in core.y_indexes]
        if all(c is not None for c in cols):
            species_start = comp.initial_state_vec()[jnp.asarray(cols)]

    undefined_assigned: tuple = ()
    sampled: list = []
    kept_keys: list = []

    def solo(rtol, probe=None):
        nonlocal undefined_assigned
        ys, undefined, full, kept = _solo_run(
            comp, t_end, rtol, atol, n_save, max_steps, sched_kwargs, probe
        )
        if not kept_keys:
            kept_keys.extend(kept)
        if undefined and not undefined_assigned:
            undefined_assigned = undefined
        if not sampled and len(full):
            step = max(1, len(full) // 4)
            sampled.extend(full[step::step][:4])
        return ys

    def tight_and_loose(probe=None):
        # atol is the same across both runs so the loose-vs-tight comparison
        # isolates rtol sensitivity. The tight run is the screen; a loose
        # run that fails where the tight one integrates is a tolerance
        # finding, not a failed model.
        y_tight = solo(rtol_tight, probe)
        try:
            y_loose = solo(rtol_loose, probe)
        except TypeError:
            raise
        except Exception as exc:
            return y_tight, np.full_like(y_tight, np.nan), type(exc).__name__
        return y_tight, y_loose, None

    integrating = {PortRole.EVOLVED, PortRole.EXCLUSIVE, PortRole.LATCHED}
    if not any(p.role in integrating for p in proc.ports_schema().values()):
        # A forcing source or a level-mode edge assigns from its inputs and
        # integrates nothing: there is no trajectory of its own to judge,
        # and a verdict on an empty state slice is a crash, not a finding.
        return NumericalReport(
            name=name,
            exploding=False,
            vanishing=False,
            tolerance_sensitive=False,
            max_abs=0.0,
            tol_rel_diff=0.0,
            detail=(
                "no integrated state: the process only assigns from its "
                "inputs; nothing to screen alone, screen the composite it "
                "drives"
            ),
            rtol_loose=rtol_loose,
            rtol_tight=rtol_tight,
        )

    try:
        y_tight, y_loose, loose_failed = tight_and_loose()
    except TypeError:  # bad sched_kwargs, not an unintegrable model
        raise
    except Exception as exc:  # max_steps / non-finite blow the solve up
        native = _native_finite(proc, t_end, n_save, atol, y0=species_start)
        suspect = native is not None and native[1]
        detail = f"solver failed: {type(exc).__name__}"
        if suspect:
            detail += (
                f"; an independent integrator keeps it bounded (max|y|={native[0]:.3g})"
                " - framework issue, not the model"
            )
        return NumericalReport(
            name=name,
            exploding=True,
            vanishing=False,
            tolerance_sensitive=True,
            max_abs=float("inf"),
            tol_rel_diff=float("inf"),
            detail=detail,
            framework_suspect=suspect,
            rtol_loose=rtol_loose,
            rtol_tight=rtol_tight,
        )

    # Terminality is a property of the composite under certification, not of
    # the one-process wrapper this member runs in: inside the wrapper a path a
    # neighbour reads looks unread. `screen` passes what the parent says;
    # only a lone process falls back to the wrapper.
    if terminal_paths is None:
        terminal_paths = _terminal_paths(comp)
    terminal_paths = _unread_in_field(comp, terminal_paths, sampled)
    mask_full = np.asarray(
        [k in terminal_paths for k in kept_keys], dtype=bool
    )

    def terminal_of(y):
        return mask_full if mask_full.size == y.shape[-1] else None

    v = _verdict(
        y_tight,
        y_loose,
        growth_threshold,
        tol_rel_threshold,
        rtol_loose,
        rtol_tight,
        atol=atol,
        terminal=terminal_of(y_tight),
    )
    if loose_failed:
        v.tolerance_sensitive = True
        v.tol_rel_diff = float("inf")
        v.detail = _and(
            v.detail,
            f"rtol {rtol_loose:.0e} fails ({loose_failed}) where rtol "
            f"{rtol_tight:.0e} integrates",
        )

    # A component that only moves when driven (coupling edge, clamp,
    # param-input) sits flat at its port defaults, which reads as VANISHING.
    # Re-screen it under a probe drive: if it comes alive it was undriven,
    # and the flags now describe a live trajectory instead of a flat zero.
    undriven = False
    if v.vanishing and comp.unfed_input_indices().size > 0:
        try:
            yt, yl, _ = tight_and_loose(input_probe)
            v_driven = _verdict(
                yt,
                yl,
                growth_threshold,
                tol_rel_threshold,
                rtol_loose,
                rtol_tight,
                atol=atol,
                terminal=terminal_of(yt),
            )
        except Exception:
            v_driven = None
        if v_driven is not None and not v_driven.vanishing:
            undriven, v = True, v_driven
            v.detail = _and(
                v.detail,
                "flat at port defaults; screened with unfed INPUTs held "
                f"at {input_probe:g}",
            )

    framework_suspect = False
    growing = False
    if v.exploding:
        native = _native_finite(proc, t_end, n_save, atol, y0=species_start)
        if native is not None and native[0] <= 1e-12 * max(v.full_peak, 1.0):
            # A flat-zero reference saw none of the dynamics (a dose that
            # enters through an event or a rate-ruled parameter it does not
            # carry) and says nothing about this run.
            native = None
        if native is not None and native[1]:
            # The reference integrates every species, so it compares against
            # the whole-state peak rather than the gated one.
            agree = (
                np.isfinite(v.full_peak)
                and native[0] <= 1.5 * v.full_peak
                and v.full_peak <= 1.5 * native[0]
            )
            if agree:
                # Both integrators reach the same peak: the model grows
                # past the threshold over this span, and nothing diverged.
                v.exploding = False
                growing = True
                v.detail = _and(
                    v.detail,
                    f"an independent integrator reaches the same peak "
                    f"(max|y|={native[0]:.3g}) - growth over the screened "
                    "span, not divergence",
                )
            else:
                framework_suspect = True
                v.detail = _and(
                    v.detail,
                    f"an independent integrator keeps it bounded "
                    f"(max|y|={native[0]:.3g}) - framework issue, not the "
                    "model",
                )

    tunes = None
    if check_tunability and not v.exploding:
        tunes, needs_implicit = _tunes(
            comp,
            t_end,
            sched_kwargs=sched_kwargs,
            probe=input_probe if undriven else None,
            atol=atol,
            through_solve=check_tunability == "solve",
            states=sampled,
        )
        if tunes is False:
            v.detail = _and(v.detail, "non-finite gradient")
        elif needs_implicit:
            v.detail = _and(
                v.detail,
                "tunes only under the implicit solver (auto_stiffness=True)",
            )

    tau, state, at_rest_detail = _rest_verdict(
        comp, t_end, n_save, exclude=terminal_paths
    )
    if at_rest_detail:
        v.detail = _and(v.detail, at_rest_detail)
    constant_zero = tuple(
        k
        for j, k in enumerate(kept_keys)
        if j < y_tight.shape[-1]
        and bool(np.all(np.abs(y_tight[..., j]) < atol))
    )
    if constant_zero and not v.vanishing:
        v.detail = _and(
            v.detail,
            f"never leaves zero: {', '.join(constant_zero)}; parameters "
            "reachable only through these are unidentifiable here",
        )
    outsized = tuple(
        k
        for j, k in enumerate(kept_keys)
        if k in terminal_paths
        and j < y_tight.shape[-1]
        and float(np.nanmax(np.abs(y_tight[..., j]))) > v.peak
    )

    detail = "; ".join(s for s in (start_note, v.detail) if s)
    return NumericalReport(
        name=name,
        exploding=v.exploding,
        vanishing=v.vanishing,
        tolerance_sensitive=v.tolerance_sensitive,
        max_abs=v.full_peak,
        terminal=outsized,
        tol_rel_diff=v.tol_rel_diff,
        detail=detail,
        framework_suspect=framework_suspect,
        tunes=tunes,
        negative=v.negative,
        undriven=undriven,
        not_at_rest=bool(at_rest_detail),
        rest_tau=tau,
        rest_state=state,
        constant_zero=constant_zero,
        rtol_loose=rtol_loose,
        rtol_tight=rtol_tight,
        growing=growing,
        undefined_assigned=undefined_assigned,
    )


def _rest_verdict(comp, t_end: float, n_save: int, exclude=None):
    """``(tau, state, detail)`` for the not-at-rest flag on a solo process.

    Flags when the fastest state's τ is below the save interval: that state has
    already relaxed before the first sample, so nothing in the saved trajectory
    is the initial condition the model declares. A live time-dependent term at
    t=0 is named in the detail rather than silently counted as disequilibrium —
    a stimulus is supposed to move the state.
    """
    from hallsim.steady_state import is_autonomous

    try:
        tau, state = rest_timescale(comp, exclude=exclude)
    except Exception:  # a screen must never be the thing that fails
        return float("inf"), "", ""
    save_dt = t_end / max(n_save, 1)
    if not np.isfinite(tau) or tau >= save_dt:
        return tau, state, ""
    driven = not is_autonomous(comp, comp.initial_state_vec())
    return (
        tau,
        state,
        f"{state} moves 100% in {tau:.3g} vs a {save_dt:.3g} save step"
        + (
            " (a time-dependent term is live at t=0, so this includes the "
            "stimulus)"
            if driven
            else " - the initial condition is not a rest state"
        ),
    )


# ═══════════════════════════════════════════════════════════════════════════
# Coupling-source suitability — "is this model a good addition to a composite?"
# ═══════════════════════════════════════════════════════════════════════════

SUITABLE = "suitable"
DEAD_SINK = "dead_sink"
UNBOUNDED_ACCUMULATOR = "unbounded_accumulator"
DEPLETING_RESERVOIR = "depleting_reservoir"
STATIC = "static"


@dataclass(frozen=True)
class CouplingSource:
    """Verdict for one state of a candidate model used as a coupling source.

    A *coupling source* is a state another model reads (via an INPUT port)
    and adds into its own derivative. Only a **bounded, actively-turned-over**
    state is safe to drive another model with; the other verdicts each name a
    concrete failure mode:

    - ``suitable`` — produced and consumed; reaches a bounded quasi-steady
      level under sustained input. Safe to couple from.
    - ``dead_sink`` — produced, consumed by nothing, read by no rate law, and
      held at its initial value by a caller's `with_frozen`. Reads as a
      constant, so an edge from it carries nothing. **Never couple.**
    - ``unbounded_accumulator`` — produced, never consumed, but read by the
      dynamics. Grows without bound under sustained input, so an additive
      edge from it diverges. **Never couple.**
    - ``depleting_reservoir`` — consumed, never produced; only declines
      toward zero. Exports a monotone drain, not a signal. Marginal.
    - ``static`` — neither produced nor consumed; carries no dynamics.
    """

    state: str
    verdict: str
    produced: bool
    consumed: bool
    frozen: bool
    reason: str

    @property
    def ok(self) -> bool:
        return self.verdict == SUITABLE


@dataclass
class CouplingRecommendation:
    """Whether a candidate model exposes a usable coupling source.

    ``recommended`` is True when at least one *focused* state (those named
    in ``focus``, else all states) is ``suitable``. ``notes`` carry dynamic
    caveats that structure alone cannot settle — e.g. a native forcing clock
    far finer than the composite's, which makes a built-in input pulse
    unresolvable so the constituent needs a sustained external driver to
    activate under composition.
    """

    name: str
    sources: tuple[CouplingSource, ...]
    focus: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def source(self, state: str) -> CouplingSource:
        for s in self.sources:
            if s.state == state:
                return s
        raise KeyError(f"{self.name!r} has no state {state!r}")

    @property
    def _focused(self) -> tuple[CouplingSource, ...]:
        if not self.focus:
            return self.sources
        return tuple(s for s in self.sources if s.state in self.focus)

    @property
    def suitable(self) -> tuple[str, ...]:
        return tuple(s.state for s in self._focused if s.ok)

    @property
    def recommended(self) -> bool:
        return bool(self.suitable)

    def __str__(self) -> str:
        scope = f" (for {', '.join(self.focus)})" if self.focus else ""
        verdict = "RECOMMENDED" if self.recommended else "NOT RECOMMENDED"
        lines = [
            f"{self.name}: {verdict} as a coupling source{scope}.",
            f"  {'state':<24}{'verdict':<22}why",
        ]
        shown = self._focused if self.focus else self.sources
        for s in sorted(shown, key=lambda x: (x.ok, x.state), reverse=True):
            lines.append(f"  {s.state:<24}{s.verdict:<22}{s.reason}")
        if self.suitable:
            lines.append(f"  -> couple from: {', '.join(self.suitable)}")
        for note in self.notes:
            lines.append(f"  ! {note}")
        return "\n".join(lines)


def _reaction_roles(proc):
    """``(produced, consumed)`` boolean arrays per species.

    Read off the compiled core's stoichiometric matrix (species ×
    reactions): a positive entry produces the species in
    some reaction, a negative one consumes it. This is the same matrix the
    rate law integrates, so producer/consumer structure is exact, not
    re-parsed from the SBML.
    """
    sm = np.asarray(proc._model.stoichiometry)
    return np.any(sm > 0, axis=1), np.any(sm < 0, axis=1)


def coupling_source_verdict(proc, state: str) -> CouplingSource:
    """Classify one state of an imported model as a coupling source.

    See :class:`CouplingSource` for the verdict meanings. Used both
    standalone (guard a single proposed edge) and by
    :func:`recommend_coupling_source` (survey every state).
    """
    if not hasattr(proc, "_species_names"):
        raise TypeError(
            "coupling-source analysis needs an imported SBML process "
            "(stoichiometry-based); got a generic Process."
        )
    names = list(proc._species_names)
    if state not in names:
        raise KeyError(f"{proc._name!r} has no state {state!r}")
    i = names.index(state)
    produced, consumed = _reaction_roles(proc)
    p, c = bool(produced[i]), bool(consumed[i])
    frozen = i in proc._frozen_indices

    if frozen:
        verdict, reason = DEAD_SINK, (
            "produced, consumed by nothing, read by no rate law - frozen at "
            "its initial value; coupling from it feeds a constant"
        )
    elif p and not c:
        verdict, reason = UNBOUNDED_ACCUMULATOR, (
            "produced but never consumed - grows without bound under "
            "sustained input; an additive edge from it diverges"
        )
    elif c and not p:
        verdict, reason = DEPLETING_RESERVOIR, (
            "consumed but never replenished - only declines toward zero; "
            "exports a monotone drain, not a signal"
        )
    elif p and c:
        verdict, reason = SUITABLE, (
            "produced and consumed - bounded, actively turned over"
        )
    else:
        verdict, reason = STATIC, "neither produced nor consumed - no dynamics"
    return CouplingSource(
        state=state,
        verdict=verdict,
        produced=p,
        consumed=c,
        frozen=frozen,
        reason=reason,
    )


def recommend_coupling_source(
    proc,
    *,
    target_states: tuple[str, ...] = (),
    canonical_time_seconds: float | None = None,
) -> CouplingRecommendation:
    """Recommend whether an imported model is a good coupling addition.

    Surveys every state's coupling-source suitability (structural, from the
    stoichiometry) and, when ``canonical_time_seconds`` is given, adds a
    clock-scale caveat: a model whose native forcing clock is far finer than
    the composite's cannot resolve its own built-in input pulse on the shared
    axis, so it needs a sustained external driver to activate at all.

    Pass ``target_states`` to focus the verdict on the biologically-intended
    output(s) — the states you actually mean to couple from — so
    ``recommended`` answers *for that coupling intent*, not merely whether
    some usable state exists somewhere in the model.
    """
    sources = tuple(
        coupling_source_verdict(proc, s) for s in proc._species_names
    )
    notes: list[str] = []

    bad = [s for s in sources if s.state in target_states and not s.ok]
    if bad:
        notes.append(
            "requested source(s) unusable: "
            + ", ".join(f"{s.state} ({s.verdict})" for s in bad)
        )

    native = getattr(proc, "native_time_seconds", None)
    if canonical_time_seconds is not None and native:
        ratio = canonical_time_seconds / native
        if ratio > 100.0:
            notes.append(
                f"native forcing clock ({native:g}s) is {ratio:.0f}x finer "
                f"than the composite clock ({canonical_time_seconds:g}s); a "
                "built-in input pulse is unresolved on the shared axis - this "
                "constituent needs a sustained external driver to activate"
            )
    return CouplingRecommendation(
        name=proc._name,
        sources=sources,
        focus=tuple(target_states),
        notes=tuple(notes),
    )


@dataclass
class SensitivityReport:
    """Whether a reporter responds to a control in a given operating regime.

    A composite can be perfectly composed and still be useless for
    calibrating or validating a reporter *in a particular regime*: if the
    control's effect saturates or dies before it reaches the reporter, the
    reporter is flat there and any fit against it is uninformative (and hides
    bugs). ``live`` is the guardrail — a nonzero in-regime sensitivity means
    there is actually a gradient to trust. ``finite`` catches a broken
    derivative path (the composite is not differentiable here at all).
    """

    reporter: str
    control: str
    value: float
    sensitivity: float
    rel_sensitivity: float
    live: bool
    finite: bool
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.finite and self.live

    def __str__(self) -> str:
        if not self.finite:
            verdict = "NON-FINITE-GRAD"
        elif not self.live:
            verdict = "FLAT (dead in this regime)"
        else:
            verdict = "live"
        return (
            f"{self.reporter:>10} <- {self.control:<24}: {verdict:<26} "
            f"d/dctrl={self.sensitivity:+.3g}  value={self.value:.3g}  "
            f"rel={self.rel_sensitivity:.3g}"
            + (f"  [{self.detail}]" if self.detail else "")
        )


def handle_sensitivity(
    composite: Composite,
    reporters,
    handles,
    *,
    baseline: dict[str, float] | None = None,
    t_end: float = 14.0,
    macro_dt: float | None = None,
    query_time: float | None = None,
    rel_threshold: float = 1e-3,
    auto_stiffness: bool = True,
    registry,
) -> list["SensitivityReport"]:
    """Flag reporters that are insensitive to a hallmark *in this regime*.

    For each ``hallmark`` it differentiates every reporter's summary with
    respect to that hallmark's severity at ``baseline`` (the operating point —
    sensitivity is regime-dependent, which is the whole point), using the same
    differentiable ``apply_handles`` → ``Scheduler.run`` path the calibrator
    does. A reporter whose relative sensitivity falls below ``rel_threshold``
    is ``FLAT`` — calibrating or validating it in this regime is
    uninformative. A non-finite gradient means the composite is not
    differentiable here. One pre-flight check that would catch a coupling
    driven into saturation or a reporter read outside its dynamic range.

    Reverse-mode (the multi-group scan path is a ``custom_vjp``, so forward
    mode is unavailable); the Scheduler is warmed on the concrete baseline
    first so ``auto_stiffness`` resolves its solvers outside the trace.
    """
    from hallsim.handles import apply_handles

    handles = list(handles)
    base = dict(baseline or {h: 1.0 for h in handles})
    qt = jnp.atleast_1d(
        jnp.asarray(
            query_time if query_time is not None else t_end, dtype=float
        )
    )
    mdt = macro_dt if macro_dt is not None else t_end / 4.0
    sched = Scheduler(auto_stiffness=auto_stiffness)
    base_vec = jnp.asarray([float(base[h]) for h in handles])

    def _build(hm):
        return Composite(
            apply_handles(composite.processes, hm, registry),
            composite.topology,
            validate=False,
            semantic_validation=False,
        )

    def reporter_values(sev_vec):
        hm = dict(base)
        for i, h in enumerate(handles):
            hm[h] = sev_vec[i]
        comp = _build(hm)
        res = sched.run(
            comp,
            t_span=(0.0, t_end),
            macro_dt=mdt,
        )
        return jnp.stack(
            [
                jnp.atleast_1d(r.summary(res.ts, res.get(r.path), qt))[0]
                for r in reporters
            ]
        )

    base_comp = _build(base)
    sched.warm_up(
        base_comp,
        t_span=(0.0, t_end),
        macro_dt=mdt,
    )
    values = reporter_values(base_vec)
    jac = jax.jacrev(reporter_values)(base_vec)  # (n_reporter, n_handle)

    reports = []
    for i, r in enumerate(reporters):
        val = float(values[i])
        for j, h in enumerate(handles):
            sens = float(jac[i, j])
            finite = bool(jnp.isfinite(sens))
            rel = abs(sens) / (abs(val) + 1e-12)
            reports.append(
                SensitivityReport(
                    reporter=getattr(r, "key", r.path),
                    control=h,
                    value=val,
                    sensitivity=sens,
                    rel_sensitivity=rel,
                    live=finite and rel >= rel_threshold,
                    finite=finite,
                )
            )
    return reports


# ── Trajectory agreement ──────────────────────────────────────────────


@dataclass(frozen=True)
class Agreement:
    """How far a candidate trajectory sits from a reference one.

    ``kind`` says which test applied: ``"level"`` scores the pointwise
    maximum deviation against the reference's peak magnitude; ``"cycle"``
    is used when the reference oscillates (at least ``min_peaks`` peaks) and
    scores the cycle mean, the amplitude and the period instead — a phase
    shift on an otherwise identical orbit reads as the full amplitude
    pointwise and as nothing here. ``rel_dev`` is the number to threshold.
    """

    kind: str
    rel_dev: float
    detail: str


def _cycle_statistics(ts, y, peaks):
    from scipy.signal import find_peaks

    lo, hi = peaks[0], peaks[-1]
    mean = float(
        np.trapezoid(y[lo : hi + 1], ts[lo : hi + 1]) / (ts[hi] - ts[lo])
    )
    troughs, _ = find_peaks(-y[lo:hi])
    trough = (
        float(np.mean(y[lo:hi][troughs]))
        if troughs.size
        else float(np.min(y[lo:hi]))
    )
    amplitude = float(np.mean(y[peaks])) - trough
    period = float(np.mean(np.diff(ts[peaks])))
    return mean, amplitude, period


def trajectory_agreement(
    ts,
    reference,
    candidate,
    *,
    min_peaks: int = 3,
    prominence: float = 0.05,
    floor: float = 1e-12,
) -> Agreement:
    """Score one candidate signal against one reference signal on ``ts``.

    The reference decides the test: a signal with ``min_peaks`` or more
    peaks of prominence ``prominence`` × its range is scored on cycle
    statistics, anything else pointwise. Deviations are relative to the
    reference's peak magnitude, floored at ``floor``: pass a fraction of
    the model's largest state so a species living at the integrator's
    absolute tolerance is not judged against its own noise.
    """
    from scipy.signal import find_peaks

    ts = np.asarray(ts, float)
    ref = np.asarray(reference, float)
    cand = np.asarray(candidate, float)
    if ref.shape != cand.shape or ref.shape != ts.shape:
        raise ValueError(
            f"shapes differ: ts {ts.shape}, reference {ref.shape}, "
            f"candidate {cand.shape}"
        )
    if not (np.isfinite(ref).all() and np.isfinite(cand).all()):
        return Agreement("level", float("inf"), "non-finite values")
    scale = max(float(np.max(np.abs(ref))), floor, 1e-12)
    span = float(np.max(ref) - np.min(ref))
    peaks, _ = (
        find_peaks(ref, prominence=prominence * span)
        if span > max(floor, 1e-12)
        else ([], None)
    )
    if len(peaks) >= min_peaks:
        cand_peaks, _ = find_peaks(cand, prominence=prominence * span)
        if len(cand_peaks) < min_peaks:
            return Agreement(
                "cycle",
                float("inf"),
                f"reference has {len(peaks)} peaks, candidate {len(cand_peaks)}",
            )
        m0, a0, p0 = _cycle_statistics(ts, ref, peaks)
        m1, a1, p1 = _cycle_statistics(ts, cand, cand_peaks)
        d_mean = abs(m1 - m0) / scale
        d_amp = abs(a1 - a0) / max(abs(a0), 1e-12)
        d_period = abs(p1 - p0) / max(abs(p0), 1e-12)
        return Agreement(
            "cycle",
            float(max(d_mean, d_amp, d_period)),
            f"cycle mean {d_mean:.2e}, amplitude {d_amp:.2e}, "
            f"period {d_period:.2e} over {len(peaks)} peaks",
        )
    dev = float(np.max(np.abs(cand - ref)) / scale)
    return Agreement("level", dev, f"max |Δ| / peak = {dev:.2e}")


def trajectory_agreements(
    ts, reference: dict, candidate: dict, **kwargs
) -> dict[str, Agreement]:
    """:func:`trajectory_agreement` per name present in both dicts."""
    return {
        name: trajectory_agreement(
            ts, reference[name], candidate[name], **kwargs
        )
        for name in reference
        if name in candidate
    }
