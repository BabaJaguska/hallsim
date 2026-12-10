"""SBML auto-import — convert BioModels SBML files into Process instances.

The model's math is compiled by :mod:`hallsim.sbml_core` (libsbml → sympy →
JAX); this module wraps the compiled core as a :class:`Process` with
auto-generated ports and metadata.

Example
-------
>>> proc = process_from_sbml(10, name="mapk_cascade")
>>> proc.ports_schema()    # auto-generated from SBML species
>>> proc.metadata()        # SBML annotations
"""

from __future__ import annotations

import logging
import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import sympy

from hallsim.imported import ImportedODEProcess
from hallsim.process import Annotation, Port, PortRole, ReactionChannel
from hallsim.search.models import download_biomodel_main, download_jws_model
from hallsim.sbml_core import (  # noqa: F401  (re-exported)
    SBMLCore,
    UnsupportedSBMLFeatureError,
    compile_sbml,
)

log = logging.getLogger(__name__)


SBMLReactionChannel = ReactionChannel


class SBMLProcess(ImportedODEProcess):
    """Process built on a compiled SBML model, exposing
    SBML species as EVOLVED ports. Built by :func:`process_from_sbml`, not
    directly.

    The inherited ``parameters`` field is the substitutable surface for every
    SBML ``<parameter>`` and constant-rate species, auto-populated at import
    with published defaults — so the full mechanism surface is discoverable via
    :meth:`calibratable_params`. Hallmarks and Calibrator substitute into it
    through a dotted ``parameters.<key>`` path.
    """

    _param_label = "SBML constant"

    # Everything below is structure, not fitted values: static, so
    # ports_schema() stays concrete under a trace and these round-trip
    # untouched through eqx.tree_at substitutions on `parameters`.
    _species_names: tuple[str, ...] = eqx.field(static=True, default=())
    _species_y0: tuple[float, ...] = eqx.field(static=True, default=())
    # ``((species_id, display_name), ...)``. A CellDesigner export — a large
    # part of BioModels — gives every species a UUID id and puts the gene
    # symbol in the name, so matching on id alone cannot find IL6.
    _species_labels: tuple = eqx.field(static=True, default=())
    _species_annotations: tuple[tuple[Annotation, ...], ...] = eqx.field(
        static=True, default=()
    )
    # An assignment-rule species carries annotations like any other, and a
    # curated deposit's stated observables are exactly these, so they are the
    # ones a readout most needs.
    _assigned_annotations: tuple[tuple[Annotation, ...], ...] = eqx.field(
        static=True, default=()
    )
    #: The unit the file states for each species and assigned quantity, as
    #: a pint expression, ``""`` where it states none; and ``(name, unit)``
    #: for every quantity that has one, which a promoted port consults.
    _species_units: tuple[str, ...] = eqx.field(static=True, default=())
    _assigned_units: tuple[str, ...] = eqx.field(static=True, default=())
    _units: tuple[tuple[str, str], ...] = eqx.field(static=True, default=())
    # A boundary input is a species too, so it carries annotations the same way
    # — and it is exactly the quantity an experiment sets and a dataset
    # measures, so identity has to survive the move onto a driver's port.
    # Kept for every `_w_names` entry, driven or not: identity belongs to the
    # quantity, not to whichever port happens to be addressing it today.
    #: Every annotated quantity the file declares, as ``(name, annotations)``
    #: pairs — one map, so what the file says of a quantity survives it
    #: moving between vectors or gaining a port. The positional tuples above
    #: index their own vectors; this is what a promotion consults.
    _annotations: tuple[tuple[str, tuple[Annotation, ...]], ...] = eqx.field(
        static=True, default=()
    )
    # Boundary-input initial values as plain floats, like ``_assigned_y0``:
    # ``_w0`` is traced, and taking ``float()`` of it while building a schema
    # raises under JIT.
    _w_y0: tuple[float, ...] = eqx.field(static=True, default=())
    # Param constancy + SBO, dynamic variables, and the assignment-rule graph,
    # so a driver aimed at a rate constant the model modulates via a rule can
    # be flagged (see hallsim.coupling_wiring).
    _coupling_meta: dict = eqx.field(static=True, default=None)
    # The source reactions with their kinetic laws as sympy, in the model's
    # own symbols; reaction_channels() presents them over the ports.
    _reaction_channels: tuple[SBMLReactionChannel, ...] = eqx.field(
        static=True, default=()
    )
    _stochastic_enabled: bool = eqx.field(static=True, default=False)
    _model: Any = None  # the compiled SBMLCore
    _w0: Any = None
    _c: Any = None
    # Parallel to _param_names, fixed at construction so derivative-time
    # lookup stays JIT-safe even when tree_at reorders the parameters dict.
    _param_indexes: tuple[int, ...] = eqx.field(static=True, default=())
    # Boundary-input species (Irradiation, Insulin) — the model's experimental
    # input ports. They live in the `w` vector but are exposed through the same
    # `parameters` surface; these route their values into `_w0`.
    _w_names: tuple[str, ...] = eqx.field(static=True, default=())
    _w_indexes: tuple[int, ...] = eqx.field(static=True, default=())
    # Quantities the SBML determines by an <assignmentRule> rather than by
    # integration. They live in the generated model's `w` vector, which
    # `derivative` already evaluates every step and then discarded: without a
    # port they are invisible (`geneProduct`), and a species that is also in
    # `y` reads its unchanging `y` slot instead of the rule (`CRP` held its
    # initial value for a whole run while the rule evaluated to 158). Surfaced
    # as ASSIGNED, which is the role for exactly this.
    _assigned_names: tuple[str, ...] = eqx.field(static=True, default=())
    _assigned_indexes: tuple[int, ...] = eqx.field(static=True, default=())
    # Static, like _species_y0: ports_schema() must stay concrete under a
    # trace, and reading them off the traced _w0 breaks that.
    _assigned_y0: tuple[float, ...] = eqx.field(static=True, default=())
    # Inert sinks: written by degradation, read by nothing. Frozen to dy/dt=0
    # so they can't accumulate unboundedly and wreck the state scaling — exact,
    # since no rate law reads them.
    _frozen_indices: tuple[int, ...] = eqx.field(static=True, default=())
    # Translated SBML <event> elements; expand with sbml_events.expand_events.
    # Compartment sizes live in `parameters` but are geometry, not mechanism;
    # excluded from the calibration surface.
    _compartment_names: frozenset = eqx.field(static=True, default=frozenset())
    _events: tuple = eqx.field(static=True, default=())
    # ``((input_name, input_port), ...)`` — boundary inputs driven from an
    # INPUT port, overriding their native SBML rule (:meth:`with_input_driver`).
    # Undriven inputs keep that rule, so a raw import reproduces the source
    # model's own experiment.
    _input_drivers: tuple = eqx.field(static=True, default=())
    # ``((param_name, t_step, value_before), ...)`` — a constant that holds
    # ``value_before`` until ``t_step``, for a timed intervention rather than a
    # severity applied across the whole trajectory.
    _param_steps: tuple = eqx.field(static=True, default=())
    # Species read from the store instead of integrated: the port keeps the
    # species' name and ontology and becomes INPUT, so another model's pool
    # can be wired to it (:meth:`with_species_input`).
    _species_inputs: tuple[str, ...] = eqx.field(static=True, default=())

    def coupling_structure(self) -> dict:
        """SBML equation structure for the coupling-wiring check (extracted at
        import; see :func:`_extract_coupling_metadata`)."""
        return self._coupling_meta

    def reaction_channels(self) -> tuple[SBMLReactionChannel, ...]:
        """The source reactions: id, net stoichiometry, and the kinetic law
        in the model's own symbols and time — species and rule-assigned
        quantities as port symbols, constants and boundary inputs as
        parameter symbols (:meth:`symbol_values`), a driven quantity as the
        port that drives it. A stepped constant appears as its own symbol;
        the step is an intervention the exporter writes as an event.

        Deliberately separate from :meth:`derivative`: the same channels are
        what the stochastic lane executes as propensities, while the
        deterministic ODE stays the default execution. The stoichiometry is
        the source's, sink included; :meth:`stoichiometry` is what this
        process integrates, with a frozen sink's row zero.
        """
        subs = self._driver_symbols()
        if not subs:
            return self._reaction_channels
        return tuple(
            ReactionChannel(
                ch.reaction_id, ch.stoichiometry, ch.rate_law.xreplace(subs)
            )
            for ch in self._reaction_channels
        )

    def stoichiometry(self) -> dict | None:
        """``N`` over the species this process integrates: the source
        reactions' stoichiometry, with a frozen sink's row zero because its
        derivative is held at zero, and a rate-ruled quantity left out."""
        declared = super().stoichiometry()
        frozen = {self._species_names[i] for i in self._frozen_indices}
        if declared is None or not frozen:
            return declared
        matrix = tuple(
            (0.0,) * len(row) if sp in frozen else row
            for sp, row in zip(declared["species"], declared["matrix"])
        )
        return {**declared, "matrix": matrix}

    def rate_rules(self) -> tuple:
        """The source rate rules on integrated ports, in the same symbols."""
        subs = self._driver_symbols()
        skip = {self._species_names[i] for i in self._frozen_indices} | set(
            self._species_inputs
        )
        return tuple(
            (target, expr.xreplace(subs) if subs else expr)
            for target, expr in self._model.rate_rules
            if target in self._species_names and target not in skip
        )

    def assignment_rules(self) -> tuple:
        """The source assignment rules behind the ASSIGNED ports, in the
        same symbols; a driven input's rule is replaced by its port."""
        subs = self._driver_symbols()
        driven = dict(self._input_drivers)
        rules = dict(self._model.assignment_rules)
        return tuple(
            (name, rules[name].xreplace(subs) if subs else rules[name])
            for name in self._assigned_names
            if name in rules and name not in driven
        )

    def symbol_values(self) -> dict:
        """Every SBML constant and boundary input at its current value —
        the ``parameters`` surface, which is what the laws read."""
        return dict(self.parameters)

    def boundary_rules(self) -> tuple:
        """The rules of boundary species the field reads, in the model's own
        symbols: inputs that vary with time without being integrated or
        exposed as ports. A symbolic form substitutes these where the
        derivative reads them; a driven one is replaced by its port."""
        subs = self._driver_symbols()
        driven = dict(self._input_drivers)
        rules = dict(self._model.assignment_rules)
        names = [self._model._w_names[j] for j in self._model._boundary_slots]
        return tuple(
            (name, rules[name].xreplace(subs) if subs else rules[name])
            for name in names
            if name in rules and name not in driven
        )

    def _driver_symbols(self) -> dict:
        """Substitutions taking a driven quantity's symbol to the port that
        drives it, so the symbolic forms read what the RHS reads."""
        subs = {
            sympy.Symbol(w): sympy.Symbol(port)
            for w, port in self._input_drivers
        }
        for d in self._param_drivers:
            sym = sympy.Symbol(d.param_name)
            subs[sym] = d.symbolic(sym, sympy.Symbol(d.input_port))
        return subs

    def as_stochastic(self) -> "SBMLProcess":
        """Copy selecting reaction-level execution in the Scheduler.

        Counts have no scaling problem, so a sink the ODE import froze is
        integrated here: the reactions move it exactly as the source says,
        and :meth:`reaction_channels`, :meth:`stoichiometry` and the SSA
        lane then describe the same network.
        """
        import copy

        new = copy.copy(self)
        object.__setattr__(new, "_stochastic_enabled", True)
        if self._frozen_indices:
            log.info(
                "%s: reaction-level execution lifts the freeze on %s; a "
                "count is bounded by its pool and needs no scaling guard.",
                self._name,
                [self._species_names[i] for i in self._frozen_indices],
            )
            object.__setattr__(new, "_frozen_indices", ())
        return new

    def reaction_propensities(self, t, state):
        """Evaluate source reaction rates without collapsing them into ``dy``.

        The returned vector follows :meth:`reaction_channels` order.  These
        values are the imported SBML kinetic laws; an SSA caller must still
        validate that the source law has the molecule-count units and
        combinatorial interpretation required for a propensity.
        """
        y = jnp.stack([state[name] for name in self._species_names])
        c = self._constants(t)
        if self._param_drivers:
            driven = self._driven_param_values(state)
            names = list(driven)
            indexes = jnp.asarray(
                [
                    self._param_indexes[self._param_names.index(n)]
                    for n in names
                ]
            )
            c = c.at[indexes].set(jnp.stack([driven[n] for n in names]))
        t_native = t * self.time_scale
        w = self._model.boundaryfunc(y, self._w0, c, t_native)
        if self._input_drivers:
            name_to_widx = dict(zip(self._w_names, self._w_indexes))
            for input_name, port in self._input_drivers:
                w = w.at[name_to_widx[input_name]].set(state[port])
        values = self._model.reaction_velocities(y, w, c, t_native)
        return values * self.time_scale

    def with_param_step(
        self, param_name: str, t_step: float, value_before: float
    ) -> "SBMLProcess":
        """Return a copy whose SBML constant ``param_name`` steps at
        ``t_step``: it holds ``value_before`` while ``t < t_step`` and its
        configured ``parameters[param_name]`` value once ``t >= t_step``.
        ``t_step`` is in composite time. Use for a timed pharmacological
        intervention where the pre-intervention level differs from the
        (severity-set) post-intervention level."""
        if param_name not in self._param_names:
            raise KeyError(
                f"{param_name!r} is not an SBML constant on {self._name!r}; "
                f"available: {sorted(self._param_names)}"
            )
        import copy

        new = copy.copy(self)
        object.__setattr__(
            new,
            "_param_steps",
            self._param_steps
            + ((param_name, float(t_step), float(value_before)),),
        )
        return new

    def with_input_driver(
        self, input_name: str, input_port: str
    ) -> "SBMLProcess":
        """Return a copy that drives boundary input ``input_name`` from an
        INPUT port ``input_port`` each step, overriding its native SBML rule.
        This is the general port-coupling path for boundary inputs — the
        ``w``-vector analogue of :meth:`with_param_input`. Wire ``input_port``
        via topology to a forcing source
        (:class:`hallsim.models.forcing.PulseSource`) or another model's
        state; undriven inputs keep their native SBML drive. A prescribed dose
        (pulse/ramp) is composed, not special-cased — see
        :func:`hallsim.models.forcing.drive_pulse`."""
        if input_name not in self._w_names:
            raise KeyError(
                f"{input_name!r} is not a boundary input on {self._name!r}; "
                f"available: {sorted(self._w_names)}"
            )
        import copy

        new = copy.copy(self)
        object.__setattr__(
            new,
            "_input_drivers",
            self._input_drivers + ((input_name, input_port),),
        )
        return new

    def _with_frozen_indices(self, indices: tuple[int, ...]):
        import copy

        new = copy.copy(self)
        object.__setattr__(new, "_frozen_indices", indices)
        return new

    def _species_indices(self, species: tuple[str, ...]) -> set[int]:
        unknown = [s for s in species if s not in self._species_names]
        if unknown:
            raise KeyError(
                f"{unknown} are not species on {self._name!r}; "
                f"available: {sorted(self._species_names)}"
            )
        return {self._species_names.index(s) for s in species}

    def with_frozen(self, *species: str):
        """Copy that holds ``species`` at their initial value instead of
        integrating them.

        Import holds nothing: a species nothing reads back is integrated and
        reported, because a terminal product is what an assay measures. This is
        for the case that made holding tempting — a degradation collector whose
        unbounded growth is costing the solve::

            dp14 = process_from_sbml(...).with_frozen("Nil")
        """
        return self._with_frozen_indices(
            tuple(
                sorted(
                    set(self._frozen_indices) | self._species_indices(species)
                )
            )
        )

    def with_unfrozen(self, *species: str):
        """Copy that integrates ``species`` normally instead of holding them
        at their initial value. Nothing is held at import, so this undoes a
        :meth:`with_frozen`."""
        drop = self._species_indices(species)
        return self._with_frozen_indices(
            tuple(i for i in self._frozen_indices if i not in drop)
        )

    def with_species_input(self, *species: str) -> "SBMLProcess":
        """Copy that reads ``species`` from the store instead of integrating
        them. Each port keeps the species' name and ontology and becomes
        INPUT, so the topology can point it at another model's pool::

            p07 = process_from_sbml(105).with_species_input("ROS")
            topology["ros_link"] = {"source": "dp14/ROS", "signal": "p07/ROS"}

        This is the composition move for one entity that two deposits both
        carry — SBML comp's replaced element: one model owns the pool, this
        one reads it, and a level edge between them holds the conversion
        factor. Every rate law here that reads the species sees the external
        value, and the species' own reactions stop moving anything, which is
        what handing the pool over means. Unwired, the port defaults to the
        species' published initial value, so a solo run of a species the
        deposit held constant reproduces the source model exactly.
        """
        unknown = [s for s in species if s not in self._species_names]
        if unknown:
            raise KeyError(
                f"{unknown} are not species on {self._name!r}; "
                f"available: {sorted(self._species_names)}"
            )
        ruled = [s for s in species if s in self._assigned_names]
        if ruled:
            raise ValueError(
                f"{ruled} are set by an assignment rule on {self._name!r}, "
                "so the model computes them itself and cannot read them "
                "from an external pool."
            )
        set_by_event = sorted(
            {
                s
                for s in species
                for ev in self._events
                for tgt, _ in getattr(ev, "_assignments", ())
                if tgt == s
            }
        )
        base = self
        if set_by_event:
            # The model's own schedule for a pool it no longer owns yields
            # to the driver. An event that also writes something else cannot
            # be split, so it is the caller's call.
            drop, mixed = [], []
            for ev in self._events:
                targets = {tgt for tgt, _ in ev._assignments}
                if not targets & set(set_by_event):
                    continue
                (drop if targets <= set(species) else mixed).append(ev)
            if mixed:
                raise ValueError(
                    f"{[ev._name for ev in mixed]} assign {set_by_event} "
                    f"and other targets on {self._name!r}; an event cannot "
                    "write a pool this model no longer owns, and these "
                    "cannot be dropped alone. Drop them all "
                    "(without_events) or keep the species."
                )
            from hallsim.sbml_events import describe_schedule, event_schedule

            log.warning(
                "%s: %s are now read from the store, so the events that set "
                "them are dropped: %s. That schedule is the input the model "
                "was calibrated under; hallsim.models.forcing.drive_pulse "
                "reads its level as the default dose.",
                self._name,
                set_by_event,
                describe_schedule(
                    event_schedule(drop), float(self.native_time_seconds)
                ),
            )
            base = self.without_events(*(ev._name for ev in drop))
        import copy

        new = copy.copy(base)
        object.__setattr__(
            new,
            "_species_inputs",
            tuple(dict.fromkeys(base._species_inputs + tuple(species))),
        )
        return new

    def _event_steps(self, name: str):
        """``[(t_native, value), ...]`` for a target every event sets to a
        number at a numeric time; ``None`` when any event setting it is not
        of that form, or none does."""
        steps = []
        for e in self.protocol():
            if name not in e["assigns"]:
                continue
            value = e["assigns"][name]
            if e["time"] is None or not isinstance(value, float):
                return None
            steps.append((e["time"], value))
        return sorted(steps) or None

    def native_input_level(self, name: str):
        """The level the model's own events set ``name`` to, the largest in
        magnitude, or ``None`` when no event sets it to a number. This is
        the dose the published protocol delivered."""
        steps = self._event_steps(name)
        if not steps:
            return None
        return max(steps, key=lambda s: abs(s[1]))[1]

    def native_input_exposure(self, input_name, t_start, t_end, *, n=8000):
        """``∫ native-drive dt`` for driveable quantity ``input_name`` over
        composite time ``[t_start, t_end]`` — the exposure the model's driven
        rates were calibrated to. A forcing source delivering a very different
        integrated exposure runs the model off that calibration;
        :func:`hallsim.models.forcing.drive_pulse` compares against this and
        warns. A constant's native drive is its published value held flat;
        a boundary input's is its assignment rule integrated; a quantity the
        model's events set is their schedule integrated. Returns 0.0 if
        the input has no time-dependent drive."""
        if t_end <= t_start:
            return 0.0
        steps = self._event_steps(input_name)
        if steps:
            if input_name in self._species_names:
                level = float(
                    self._species_y0[self._species_names.index(input_name)]
                )
            else:
                level = float((self.parameters or {}).get(input_name, 0.0))
            t_prev, total = float(t_start), 0.0
            for t_native, value in steps:
                t_c = t_native / float(self.time_scale)
                if t_c <= t_prev:
                    level = value
                    continue
                if t_c >= float(t_end):
                    break
                total += level * (t_c - t_prev)
                level, t_prev = value, t_c
            return total + level * (float(t_end) - t_prev)
        if input_name in self._species_names:
            return 0.0
        if input_name not in self._w_names:
            return float(self.parameters[input_name]) * (
                float(t_end) - float(t_start)
            )
        host = getattr(self._model, "modelstepfunc", self._model)
        af = getattr(host, "assignmentfunc", None)
        if af is None:
            return 0.0
        widx = dict(zip(self._w_names, self._w_indexes))[input_name]
        y0 = getattr(self._model, "y0", None)
        y = (
            jnp.asarray(y0)
            if y0 is not None
            else jnp.zeros(len(self._species_names))
        )
        ts = jnp.linspace(float(t_start), float(t_end), n)
        native = jax.vmap(
            lambda tt: af(y, self._w0, self._c, tt * self.time_scale)[widx]
        )(ts)
        return float(jnp.trapezoid(native, ts))

    def annotations_of(self, name: str) -> tuple[Annotation, ...]:
        """What the SBML says of ``name``, qualifiers included, whatever
        vector it is in now — so promoting a species to a parameter, or a
        parameter to a port, does not drop it."""
        return dict(self._annotations).get(name, ())

    def units_of(self, name: str) -> str:
        """The unit the SBML states for ``name``, ``""`` where it states
        none: a quantity the file left without a unit is unspecified, which
        is not the same claim as a pure number."""
        return dict(self._units).get(name, "")

    def ports_schema(self):
        schema = {
            name: Port(
                role=PortRole.EVOLVED,
                default=float(y0),
                units=units,
                description=f"SBML species: {name}",
                annotations=notes,
            )
            for name, y0, notes, units in zip(
                self._species_names,
                self._species_y0,
                self._species_annotations or ((),) * len(self._species_names),
                self._species_units or ("",) * len(self._species_names),
            )
        }
        # A species handed over to another model's pool keeps its name and
        # identity and is read, not integrated (with_species_input).
        for name in self._species_inputs:
            owned = schema[name]
            schema[name] = Port(
                role=PortRole.INPUT,
                default=owned.default,
                units=owned.units,
                description=f"SBML species {name}, read from an external pool",
                annotations=owned.annotations,
            )
        # An assignment rule determines its target outright, so ASSIGNED
        # replaces the EVOLVED port when the species is in `y` as well.
        schema.update(
            {
                name: Port(
                    role=PortRole.ASSIGNED,
                    default=y0,
                    units=units,
                    description=f"SBML assignment rule: {name}",
                    annotations=notes,
                )
                for name, y0, notes, units in zip(
                    self._assigned_names,
                    self._assigned_y0,
                    self._assigned_annotations
                    or ((),) * len(self._assigned_names),
                    self._assigned_units or ("",) * len(self._assigned_names),
                )
            }
        )
        schema.update(self._driver_input_ports())
        # A driven input keeps the driven quantity's identity and value.
        w_start = dict(zip(self._w_names, self._w_y0))
        schema.update(
            {
                port: Port(
                    role=PortRole.INPUT,
                    default=w_start.get(name, 0.0),
                    units=self.units_of(name),
                    description=f"drives boundary input {name!r}",
                    annotations=self.annotations_of(name),
                )
                for name, port in self._input_drivers
            }
        )
        return schema

    def assign(self, t, state):
        """Values of the ASSIGNED ports — the SBML assignment rules, evaluated
        at the current state on the model's own clock.

        Covers the boundary inputs too, so an undriven one is a port holding
        its rule's value rather than a quantity the composite cannot see. A
        *driven* input is excluded: its wired port supplies the value and the
        native rule is replaced, which is what ``with_input_driver`` means.
        """
        if not self._assigned_names:
            return {}
        assignmentfunc = self._model.assignmentfunc
        y = jnp.stack([state[name] for name in self._species_names], axis=-1)
        t_native = t * self.time_scale
        c, c_batched = self._driven_constants(t, state)
        if y.ndim > 1:
            c_in = 0 if c_batched else None
            w = jax.vmap(assignmentfunc, in_axes=(0, None, c_in, None))(
                y, self._w0, c, t_native
            )
        else:
            w = assignmentfunc(y, self._w0, c, t_native)
        return {
            name: w[..., idx]
            for name, idx in zip(self._assigned_names, self._assigned_indexes)
        }

    def _constants(self, t):
        """The SBML ``c`` vector with ``parameters`` scattered in — one
        vectorised write covering every constant.

        Left inside the RHS deliberately: memoising it on the instance would
        make the pytree structure change after first use and lose the JIT
        cache. It is loop-invariant unless a ``_param_step`` makes it depend
        on ``t``, and XLA hoists it out of the solver loop (measured: no
        runtime difference when hoisted by hand).
        """
        if not self._param_indexes:
            return self._c
        steps = {n: (ts, v0) for n, ts, v0 in self._param_steps}
        values = jnp.stack(
            [
                (
                    jnp.where(
                        t >= steps[n][0], self.parameters[n], steps[n][1]
                    )
                    if n in steps
                    else jnp.asarray(self.parameters[n], dtype=float)
                )
                for n in self._param_names
            ]
        )
        return self._c.at[jnp.asarray(self._param_indexes)].set(values)

    def _driven_constants(self, t, state):
        """``(c, batched)`` — constants with live parameter drivers scattered
        in. Every reader goes through here, or an assignment rule reports a
        value the derivative is not running on."""
        c = self._constants(t)
        if not self._param_drivers:
            return c, False
        dv = self._driven_param_values(state)  # {param_name: value}
        names = list(dv)
        driven = jnp.stack([dv[n] for n in names], axis=-1)
        d_idx = jnp.asarray(
            [self._param_indexes[self._param_names.index(n)] for n in names]
        )
        if driven.ndim > 1:
            batch = driven.shape[0]
            return (
                jnp.broadcast_to(c, (batch,) + c.shape)
                .at[:, d_idx]
                .set(driven),
                True,
            )
        return c.at[d_idx].set(driven), False

    def derivative(self, t, state):
        # Trailing-axis stack, matching Composite.flatten/unflatten, so this
        # Process is shape-polymorphic and batched runs need no extra vmap.
        y = jnp.stack([state[name] for name in self._species_names], axis=-1)
        ratefunc = self._model.ratefunc
        boundaryfunc = self._model.boundaryfunc
        is_batched = y.ndim > 1

        c, c_batched = self._driven_constants(t, state)

        # τ = t·time_scale, dy/dt = (dy/dτ)·time_scale — so time-referencing
        # assignment rules stay on the model's own clock.
        t_native = t * self.time_scale

        # The boundary rules the field reads, at the *current* state and
        # time; every other assignment is compiled into the rates already.
        # Freezing `w` at its initial value would leave a time-dependent
        # input stuck at t=0.
        w_batched = False
        if is_batched:
            w = jax.vmap(
                boundaryfunc, in_axes=(0, None, 0 if c_batched else None, None)
            )(y, self._w0, c, t_native)
            w_batched = True
        else:
            w = boundaryfunc(y, self._w0, c, t_native)

        # A driven input overrides the native SBML drive already in `w` with
        # its INPUT-port value, so a prescribed dose is a wired forcing source
        # rather than a special case.
        if self._input_drivers:
            name_to_widx = dict(zip(self._w_names, self._w_indexes))
            drv_idx = jnp.asarray(
                [name_to_widx[n] for n, _ in self._input_drivers]
            )
            drv_vals = jnp.stack(
                [
                    jnp.asarray(state[port], dtype=float)
                    for _, port in self._input_drivers
                ],
                axis=-1,
            )
            if drv_vals.ndim > 1 and not w_batched:  # batched drive, scalar w
                w = jnp.broadcast_to(w, drv_vals.shape[:-1] + w.shape)
                w_batched = True
            w = w.at[..., drv_idx].set(drv_vals)

        if is_batched:
            w_in = 0 if w_batched else None
            c_in = 0 if c_batched else None
            dydt = jax.vmap(ratefunc, in_axes=(0, None, w_in, c_in))(
                y, t_native, w, c
            )
        else:
            dydt = ratefunc(y, t_native, w, c)
        dydt = dydt * self.time_scale

        if self._frozen_indices:
            dydt = dydt.at[..., jnp.asarray(self._frozen_indices)].set(0.0)

        # A species read from an external pool is not this model's to move,
        # and one set by an assignment rule is ASSIGNED, not integrated.
        skip = set(self._species_inputs) | set(self._assigned_names)
        return {
            name: dydt[..., i]
            for i, name in enumerate(self._species_names)
            if name not in skip
        }

    def frozen_species(self) -> list[str]:
        return [self._species_names[i] for i in self._frozen_indices]

    def metadata(self):
        base = super().metadata()
        base["sbml_name"] = self._name
        base["n_species"] = len(self._species_names)
        base["species_inputs"] = list(self._species_inputs)
        return base


def _sbml_model(xml_path: str):
    """The parsed libsbml model, or ``None`` if the file will not parse.

    One parse, handed to every reader below. They each used to open the file
    again, so a single import paid for ten parses of the same bytes — 24 s each
    on the largest deposit in BioModels.
    """
    import libsbml

    return libsbml.SBMLReader().readSBMLFromFile(str(xml_path)).getModel()


def _species_labels(deposit) -> dict[str, str]:
    """``{species_id: display name}`` from the deposit record.

    A CellDesigner export gives every species a UUID id and puts the gene
    symbol in the ``name`` attribute, so anything matching on id alone is
    blind to it (Dwivedi 2014 produces IL6 under ``mwf626e95e_543f_...``).
    """
    return {s.id: s.name for s in deposit.species}


def _species_annotations(
    xml_path: str, sbml_model=None
) -> dict[str, tuple[Annotation, ...]]:
    """Every MIRIAM annotation on each species, qualifier included, as
    ``{species_id: (Annotation, ...)}`` for :class:`hallsim.process.Port`.

    A species carries as many as its curator wrote: a complex lists each
    component under ``hasPart``, a pooled species each member under
    ``hasVersion``. Nothing is chosen between them here; a reader that
    wants identity takes the ``is`` ones. A species with none gets ``()``,
    and a file libsbml cannot parse gives ``{}``.
    """
    from hallsim.sbml_read import _annotations

    model = sbml_model if sbml_model is not None else _sbml_model(xml_path)
    if model is None:
        return {}
    return {
        sp.getId(): tuple(Annotation(*term) for term in _annotations(sp))
        for sp in (model.getSpecies(i) for i in range(model.getNumSpecies()))
    }


#: SBML unit kinds pint names otherwise. An ``item`` is one molecule, which
#: pint converts to moles by Avogadro's number.
_PINT_KIND = {"item": "particle", "litre": "liter", "metre": "meter"}


def _pint_units(definition) -> str:
    """A libsbml ``UnitDefinition`` as a unit expression pint parses, or
    ``""`` where it holds a kind pint has no name for."""
    import libsbml

    from hallsim.units import UREG

    if definition is None or definition.getNumUnits() == 0:
        return ""
    quantity = UREG.Quantity(1.0)
    for i in range(definition.getNumUnits()):
        unit = definition.getUnit(i)
        kind = libsbml.UnitKind_toString(unit.getKind())
        factor = unit.getMultiplier() * 10.0 ** unit.getScale()
        try:
            base = UREG.Quantity(factor, _PINT_KIND.get(kind, kind))
        except Exception:
            return ""
        # A power of ten folds into the prefix, so 1e-3 mole reads millimole.
        quantity = quantity * base.to_compact() ** unit.getExponentAsDouble()
    magnitude = float(quantity.magnitude)
    if math.isclose(magnitude, 1.0, rel_tol=1e-9):
        return str(quantity.units)
    return f"{magnitude!r} * {quantity.units}"


def _stated_units(xml_path: str, sbml_model=None) -> dict[str, str]:
    """``{id: unit}`` for every species, parameter and compartment whose
    unit the file states, as a pint expression.

    A species' unit is that of the value its id stands for in the rate
    laws: an amount where it ``hasOnlySubstanceUnits``, a concentration
    otherwise. It is taken only where the substance unit is stated, on
    the species or for the model, as the time unit is: SBML Level 2 falls
    back on moles when a file says nothing, and a model written in
    molecule counts that never said so would come out in moles. A
    concentration also needs the compartment's unit, which Level 2 fixes
    as litres and Level 3 leaves to the file.
    """
    model = sbml_model if sbml_model is not None else _sbml_model(xml_path)
    if model is None:
        return {}
    level3 = model.getLevel() >= 3
    substance_stated = (
        model.isSetSubstanceUnits()
        if level3
        else model.getUnitDefinition("substance") is not None
    )
    size_of_model = {
        3.0: model.isSetVolumeUnits,
        2.0: model.isSetAreaUnits,
        1.0: model.isSetLengthUnits,
    }

    def size_stated(species) -> bool:
        if species.getHasOnlySubstanceUnits() or not level3:
            return True
        compartment = model.getCompartment(species.getCompartment())
        if compartment is None:
            return False
        return (
            compartment.isSetUnits()
            or size_of_model.get(
                compartment.getSpatialDimensionsAsDouble(), bool
            )()
        )

    stated = [
        s
        for s in (model.getSpecies(i) for i in range(model.getNumSpecies()))
        if (s.isSetSubstanceUnits() or substance_stated) and size_stated(s)
    ]
    stated += [
        p
        for p in (
            model.getParameter(i) for i in range(model.getNumParameters())
        )
        if p.isSetUnits()
    ]
    stated += [
        c
        for c in (
            model.getCompartment(i) for i in range(model.getNumCompartments())
        )
        if c.isSetUnits()
    ]
    units = {
        e.getId(): _pint_units(e.getDerivedUnitDefinition()) for e in stated
    }
    return {name: unit for name, unit in units.items() if unit}


def _extract_reaction_channels(
    xml_path: str, core: SBMLCore, sbml_model=None
) -> tuple[SBMLReactionChannel, ...]:
    """Each reaction's id, rate law and signed net stoichiometry."""
    model = sbml_model if sbml_model is not None else _sbml_model(xml_path)
    if model is None:
        return ()
    # A local parameter is read by its local id and stored under
    # ``<reaction>_<id>``; the law names the stored one.
    local_of = {
        rid: {
            sympy.Symbol(local): sympy.Symbol(stored)
            for local, stored in pairs
        }
        for rid, pairs in core.local_parameters
    }
    channels = []
    for i, law in enumerate(core.rate_laws):
        rxn = model.getReaction(i)
        subs = local_of.get(rxn.getId(), {})
        law = law.xreplace(subs) if subs else law
        net: dict[str, float] = {}
        for refs, sign in (
            (rxn.getListOfReactants(), -1.0),
            (rxn.getListOfProducts(), 1.0),
        ):
            for ref in refs:
                sid = ref.getSpecies()
                net[sid] = net.get(sid, 0.0) + sign * float(
                    ref.getStoichiometry()
                )
        channels.append(
            ReactionChannel(
                reaction_id=rxn.getId(),
                rate_law=law,
                stoichiometry=tuple(net.items()),
            )
        )
    return tuple(channels)


def _extract_coupling_metadata(xml_path: str, sbml_model=None) -> dict:
    """Structure a coupling-wiring checker needs to judge what may drive what.

    Returns ``{param_constant, param_sbo, variables, rules,
    rate_rule_targets, boundary}``:
    - ``param_constant`` — ``{param_id: bool}`` (SBML ``constant`` flag).
    - ``param_sbo`` — ``{param_id: int}`` SBO term (−1 if unset); lets a driver
      target be classified as a kinetic rate constant.
    - ``variables`` — ids of *dynamic* quantities: species, rule targets, and
      non-constant parameters. These are the model's own state / input
      channels.
    - ``rules`` — ``[(target_id, frozenset(referenced_ids)), …]`` for every
      rule with a set target and math, so the checker can see that e.g.
      ``kd2_0`` is modulated by both the constant ``kd2`` and the variable
      ``DNAdamage`` — i.e. the model routes the influence through
      ``DNAdamage``, not ``kd2``.
    - ``rate_rule_targets`` — the subset of ``rules`` targets set by *rate*
      rules. A rate rule declares ``d(target)/dt``, so its target is an
      integrated state that an added derivative contribution sums into;
      an assignment-rule target is recomputed algebraically and would
      overwrite one. Only the latter is a wiring error.

    Empty structure if libsbml cannot parse the file.
    """
    import libsbml

    model = sbml_model if sbml_model is not None else _sbml_model(xml_path)
    if model is None:
        return {
            "param_constant": {},
            "param_sbo": {},
            "variables": frozenset(),
            "rules": (),
            "rate_rule_targets": frozenset(),
        }

    def ast_names(node) -> frozenset:
        if node is None:
            return frozenset()
        names, stack = set(), [node]
        while stack:
            n = stack.pop()
            if n.getType() == libsbml.AST_NAME:
                names.add(n.getName())
            for i in range(n.getNumChildren()):
                stack.append(n.getChild(i))
        return frozenset(names)

    param_constant = {
        p.getId(): p.getConstant() for p in model.getListOfParameters()
    }
    param_sbo = {
        p.getId(): p.getSBOTerm() for p in model.getListOfParameters()
    }
    species_ids = {s.getId() for s in model.getListOfSpecies()}
    boundary = frozenset(
        s.getId()
        for s in model.getListOfSpecies()
        if s.getBoundaryCondition() or s.getConstant()
    )
    rules, rule_targets, rate_rule_targets = [], set(), set()
    for r in model.getListOfRules():
        if r.isSetVariable() and r.isSetMath():
            rules.append((r.getVariable(), ast_names(r.getMath())))
            rule_targets.add(r.getVariable())
            if r.isRate():
                rate_rule_targets.add(r.getVariable())
    nonconst_params = {k for k, c in param_constant.items() if not c}
    variables = frozenset(species_ids | rule_targets | nonconst_params)
    return {
        "param_constant": param_constant,
        "param_sbo": param_sbo,
        "variables": variables,
        "rules": tuple(rules),
        "rate_rule_targets": frozenset(rate_rule_targets),
        "boundary": boundary,
    }


def _extract_native_time_seconds(
    xml_path: str, sbml_model=None
) -> tuple[float, bool]:
    """``(seconds_per_time_unit, declared)`` for the model's rate constants.

    SBML rate laws use a model-specific time unit, so composing models that
    disagree (days vs hours vs seconds) silently runs them at different
    real-world speeds on a shared ``t``. This is the conversion
    :attr:`SBMLProcess.time_scale` uses to put them on one clock.

    ``declared`` is False when the seconds value is the SBML fallback rather
    than something the modeller stated — a per-minute model that omits
    ``timeUnits`` is indistinguishable by value from a genuine seconds model,
    so reconciling it is silently 60x wrong. Callers warn on it.

    Resolution order: model-level ``timeUnits`` naming a ``<unitDefinition>``
    (L3); a ``<unitDefinition id="time">`` (the L2 convention); a base-unit
    ``timeUnits``; otherwise ``(1.0, False)``.
    """
    model = sbml_model if sbml_model is not None else _sbml_model(xml_path)
    if model is None:
        return 1.0, False

    tu = model.getTimeUnits()  # "" when unset (L3); empty on L2 models
    unit_def = model.getUnitDefinition(tu or "time")
    if unit_def is None:
        # No <unitDefinition> resolved. A base-unit timeUnits ("second") is a
        # real declaration (SBML's only base time unit); unset or dimensionless
        # is not — treat as a guess so the caller can warn.
        if tu and tu != "dimensionless":
            return 1.0, True
        return 1.0, False

    seconds = 1.0
    for k in range(unit_def.getNumUnits()):
        u = unit_def.getUnit(k)
        seconds *= (
            u.getMultiplier() * 10.0 ** u.getScale()
        ) ** u.getExponent()
    return float(seconds), True


def _load_local_sbml(sbml_path: str, document=None):
    """``(core, y0, w0, c)`` for an SBML file, from :func:`compile_sbml`."""
    core = compile_sbml(sbml_path, document)
    as_vec = lambda values: jnp.asarray(values, dtype=float)  # noqa: E731
    return core, as_vec(core.y0), as_vec(core.w0), as_vec(core.c0)


def _collect_boundary_inputs(xml_path: str, sbml_model=None) -> set[str]:
    """Boundary species that are exogenous inputs, not observable outputs.

    A boundary species in SBML is imposed on the model rather than computed
    by its reactions — i.e. an input port. Those whose assignment rule
    references only ``time`` and constants (or that have no rule) are
    experimental forcing inputs (DallePezze 2014's ``Irradiation``,
    ``Insulin``, ``Amino_Acids``); hallsim surfaces them as settable
    ``parameters`` so hallmarks / Calibrator can drive them. Boundary
    species whose rule references other species are observable readouts (the
    ``_obs`` outputs) and are left alone.

    Returns the set of input-species ids. Empty if the file cannot be parsed.
    """
    import re

    import libsbml

    model = sbml_model if sbml_model is not None else _sbml_model(xml_path)
    if model is None:
        return set()

    species_ids = {
        model.getSpecies(i).getId() for i in range(model.getNumSpecies())
    }
    rule_formula: dict[str, str] = {}
    for i in range(model.getNumRules()):
        r = model.getRule(i)
        if r.isSetVariable() and r.isSetMath():
            rule_formula[r.getVariable()] = libsbml.formulaToString(
                r.getMath()
            )

    inputs: set[str] = set()
    for i in range(model.getNumSpecies()):
        s = model.getSpecies(i)
        if not s.getBoundaryCondition():
            continue
        sid = s.getId()
        formula = rule_formula.get(sid)
        if formula is None:
            inputs.add(sid)  # constant boundary species, no rule
            continue
        references_species = any(
            re.search(r"\b" + re.escape(other) + r"\b", formula)
            for other in species_ids
        )
        if not references_species:
            inputs.add(sid)
    return inputs


def _detect_inert_sinks(xml_path: str, sbml_model=None) -> set[str]:
    """Species that are written by reactions but read by nothing.

    A degradation "sink" (conventionally named ``Nil``/``Sink``/``∅``):
    reactions dump degraded material into it as a formal product, but no
    rate law or rule ever reads it. Integrating such a species is
    pointless and, because it only accumulates, it grows without bound
    (a "total-degraded" counter) — ruining the state's numerical scaling.
    It should be a boundary species. We detect it (read by no kinetic law
    or rule, yet a product of some reaction) so the caller can freeze it.

    Returns the set of inert-sink species ids. Empty if unparseable.
    """
    import re

    import libsbml

    model = sbml_model if sbml_model is not None else _sbml_model(xml_path)
    if model is None:
        return set()

    # Every identifier that appears in a kinetic law or rule expression —
    # i.e. every quantity the dynamics actually read.
    read: set[str] = set()
    for i in range(model.getNumReactions()):
        kl = model.getReaction(i).getKineticLaw()
        if kl is not None and kl.isSetMath():
            read.update(
                re.findall(
                    r"[A-Za-z_]\w*", libsbml.formulaToString(kl.getMath())
                )
            )
    for i in range(model.getNumRules()):
        r = model.getRule(i)
        if r.isSetMath():
            read.update(
                re.findall(
                    r"[A-Za-z_]\w*", libsbml.formulaToString(r.getMath())
                )
            )

    sinks: set[str] = set()
    for i in range(model.getNumSpecies()):
        s = model.getSpecies(i)
        sid = s.getId()
        if s.getBoundaryCondition() or sid in read:
            continue
        is_product = any(
            model.getReaction(j).getProduct(k).getSpecies() == sid
            for j in range(model.getNumReactions())
            for k in range(model.getReaction(j).getNumProducts())
        )
        if is_product:
            sinks.add(sid)
    return sinks


def _resolve_source(model_id, name):
    """``(xml_path, name)`` for a local path, a BioModels ID, ``jws:<slug>``
    or a ``PMC`` id.

    A bare integer or ``BIOMD...`` is BioModels; ``jws:glycolysis1`` is JWS
    Online; ``PMC1234567`` is a paper whose supplement holds the model, the
    id a Europe PMC search hit carries. All cache to disk, so a repeated
    import is a local read. A local path ending ``.cps`` is a COPASI model
    and one ending ``.cellml`` a CellML model; both are converted to SBML
    first.
    """
    import os
    import re

    # A Path is a local path; without this it falls through to the downloader
    # and dies on the JSON it gets back.
    if isinstance(model_id, os.PathLike):
        model_id = os.fspath(model_id)

    if isinstance(model_id, str) and os.path.isfile(model_id):
        name = name or os.path.splitext(os.path.basename(model_id))[0]
        # COPASI and CellML files are converted to SBML here, at the
        # boundary, so every downstream check sees an ordinary SBML import
        # (hallsim.cps_import, hallsim.cellml_import).
        if model_id.lower().endswith(".cps"):
            from hallsim.cps_import import cps_to_sbml

            log.info(f"Converting COPASI file '{model_id}' as '{name}'...")
            return cps_to_sbml(model_id), name
        if model_id.lower().endswith(".cellml"):
            from hallsim.cellml_import import cellml_to_sbml

            log.info(f"Converting CellML file '{model_id}' as '{name}'...")
            return cellml_to_sbml(model_id), name
        log.info(f"Loading local SBML file '{model_id}' as '{name}'...")
        return model_id, name
    if isinstance(model_id, str) and model_id.lower().startswith("jws:"):
        slug = model_id.split(":", 1)[1]
        name = name or f"jws_{slug}"
        log.info(f"Fetching JWS Online '{slug}' as '{name}'...")
        return str(download_jws_model(slug)), name
    if isinstance(model_id, str) and re.fullmatch(r"PMC\d+", model_id):
        # A paper, not a deposit: the model is in its supplement, which is
        # what a Europe PMC search hit points at.
        from hallsim.search.literature import supplementary_model_files

        files = [
            str(p)
            for p in supplementary_model_files(model_id)
            if str(p).lower().endswith((".xml", ".sbml", ".cps", ".cellml"))
        ]
        if not files:
            raise LookupError(
                f"{model_id} deposited no SBML, COPASI or CellML file in "
                "its supplement; hallsim.search.literature."
                "supplementary_model_files "
                "lists what it holds."
            )
        if len(files) > 1:
            log.info(
                "%s: %d model files in the supplement, importing %s.",
                model_id,
                len(files),
                os.path.basename(files[0]),
            )
        return _resolve_source(files[0], name or model_id.lower())
    name = name or f"biomodel_{model_id}"
    log.info(f"Fetching BioModels #{model_id} as '{name}'...")
    return str(download_biomodel_main(model_id)), name


def _ordered_species(core) -> tuple[str, ...]:
    """Species names in state-vector order."""
    return tuple(core.y_indexes)


def _index_maps(core):
    """``(c_indexes, w_indexes)`` — the core's constant and assigned maps."""
    return core.c_indexes, core.w_indexes


def _settable_surface(xml_path, c, w0, c_indexes, w_indexes, sbml_model=None):
    """Every SBML constant at its published default, plus boundary-input
    species (Irradiation, Insulin, …) at theirs — the whole surface addressable
    by calibration targets and hallmark substitution, uncurated.

    Boundary inputs live in the ``w`` vector but are surfaced through the same
    dict and routed at derivative time. Returns ``(params_dict, param_names,
    param_indexes, w_names, w_index_tuple, boundary_inputs)``.
    """
    if c_indexes is None:
        params_dict, param_names, param_indexes = {}, (), ()
    else:
        params_dict = {n: float(c[i]) for n, i in c_indexes.items()}
        param_names = tuple(c_indexes.keys())
        param_indexes = tuple(c_indexes[n] for n in param_names)

    boundary_inputs = _collect_boundary_inputs(xml_path, sbml_model) & set(
        w_indexes
    )
    params_dict.update({n: float(w0[w_indexes[n]]) for n in boundary_inputs})
    w_names = tuple(sorted(boundary_inputs))
    # Everything else in `w` is determined by an <assignmentRule> each step.
    # Those are outputs, not inputs, and go out as ASSIGNED ports.
    assigned = tuple(sorted(set(w_indexes) - boundary_inputs))
    return (
        params_dict,
        param_names,
        param_indexes,
        w_names,
        tuple(w_indexes[n] for n in w_names),
        boundary_inputs,
        assigned,
        tuple(w_indexes[n] for n in assigned),
    )


def _accumulator_indices(
    xml_path, species_names, name, sbml_model=None
) -> tuple[int, ...]:
    """Indices of species written by reactions and read by nothing: a pure
    accumulator, so it only grows.

    Integrated like any other state, and reported rather than held. Because no
    rate law or rule reads one, its value cannot reach another state, so
    integrating it cannot change the rest of the solution — while holding it
    turns a terminal product into a flat line, and a terminal product is what
    an assay measures. The step control scales per state, so an accumulator
    heading for 1e6 no longer dominates the error norm.
    """
    inert = _detect_inert_sinks(xml_path, sbml_model)
    found = tuple(i for i, n in enumerate(species_names) if n in inert)
    if found:
        log.info(
            "%s: %s are written but read by nothing, so each only "
            "accumulates. They are integrated and their values stand; a "
            "degradation collector among them grows without bound and the "
            "screen reports that as growth.",
            name,
            [species_names[i] for i in found],
        )
    return found


def _apply_parameter_overrides(
    params_dict, parameters, c_indexes, boundary_inputs
):
    """Overwrite defaults with caller-supplied values, validated against the
    combined settable surface (constants + boundary inputs)."""
    if not parameters:
        return
    settable = set(c_indexes or ()) | boundary_inputs
    missing = [p for p in parameters if p not in settable]
    if missing:
        raise KeyError(
            f"parameters {missing} not found in SBML constants or "
            f"boundary inputs. Available constants: "
            f"{sorted(c_indexes or ())}; boundary inputs: "
            f"{sorted(boundary_inputs)}"
        )
    for n, v in parameters.items():
        params_dict[n] = float(v)


def _native_clock(xml_path, name, supplied=None, sbml_model=None):
    """``(seconds_per_native_unit, source)`` where source is ``"declared"``,
    ``"supplied"`` or ``"assumed"``. Warns loudly when assumed — an assumed
    clock is silently 60x/3600x/86400x wrong once reconciled."""
    seconds, declared = _extract_native_time_seconds(xml_path, sbml_model)
    if supplied is not None:
        supplied = float(supplied)
        if supplied <= 0:
            raise ValueError(
                f"native_time_seconds must be positive, got {supplied}"
            )
        if declared and supplied != seconds:
            log.warning(
                "%s: SBML declares native_time_seconds=%g but the caller "
                "supplied %g; using the supplied value and overriding the "
                "source's own assertion.",
                name,
                seconds,
                supplied,
            )
        return supplied, "supplied"
    if not declared:
        log.warning(
            "%s: SBML declares no time unit; assuming native_time_seconds=1.0 "
            "(seconds). If this model's rate laws are in minutes/hours/days its "
            "clock is now a GUESS — reconciling it onto a shared canonical axis "
            "will be silently 60x/3600x/86400x wrong. Set the source SBML's "
            "timeUnits, or pass process_from_sbml(native_time_seconds=...) if "
            "you know the true value. Check `proc.native_time_source` before "
            "composing.",
            name,
        )
    return seconds, "declared" if declared else "assumed"


def process_from_sbml(
    model_id: int | str,
    name: str | None = None,
    timescale: float | None = None,
    parameters: dict[str, float] | None = None,
    native_time_seconds: float | None = None,
) -> SBMLProcess:
    """Load an SBML model and wrap it as a Process.

    Parameters
    ----------
    model_id:
        A BioModels numeric ID (``10`` = Kholodenko2000 MAPK) or a path to a
        local SBML XML file.
    name:
        Process name; defaults to ``"biomodel_{model_id}"`` or the filename.
    timescale:
        Characteristic timescale for multi-rate scheduling, in seconds.
        ``None`` leaves it undeclared; composing then names the members
        with none and offers each source's time unit as a value to declare.
    parameters:
        ``{c_name: value}`` overriding SBML defaults at construction. Every
        constant is auto-populated at its published default first, so this
        only replaces the listed keys.
    native_time_seconds:
        Real seconds per unit of the model's own time axis, for the common case
        of a file that declares no ``timeUnits`` and whose rate laws are not in
        seconds — Kallenberger 2014 is in minutes, so ``60.0``. Without it the
        importer assumes seconds and ``reconciled_to`` is silently 60×/3600×/
        86400× wrong. Recorded as ``native_time_source == "supplied"``, kept
        distinct from a clock the source actually asserts.

    Returns an :class:`SBMLProcess` with ports auto-generated from the species.
    Raises ``UnsupportedSBMLFeatureError`` for a construct the importer does
    not translate, ``KeyError`` on an unknown parameter name.
    """
    xml_path, name = _resolve_source(model_id, name)

    # One parse of the file, read once into the full record, and handed to
    # everything below — the compiler included. Each reader used to open the
    # file again: a single import paid for ten parses of the same bytes, and
    # the largest deposit in BioModels takes 24 s to parse.
    import libsbml

    from hallsim.sbml_read import read_deposit

    document = libsbml.SBMLReader().readSBMLFromFile(str(xml_path))
    sbml = document.getModel()
    deposit = read_deposit(sbml, document, name) if sbml is not None else None

    # Single import path: local files and downloads alike go through
    # _load_local_sbml, which caches one compiled core per file.
    model, y0, w0, c = _load_local_sbml(xml_path, document)
    species_names = _ordered_species(model)
    log.info(f"Loaded {len(species_names)} species: {species_names}")

    annotation_map = _species_annotations(xml_path, sbml)
    unit_map = _stated_units(xml_path, sbml)
    coupling_meta = _extract_coupling_metadata(xml_path, sbml)
    compartment_names = (
        frozenset(c.id for c in deposit.compartments)
        if deposit is not None
        else frozenset()
    )
    reaction_channels = _extract_reaction_channels(xml_path, model, sbml)
    species_annotations = tuple(
        annotation_map.get(s, ()) for s in species_names
    )
    _species_label_map = (
        _species_labels(deposit) if deposit is not None else {}
    )

    native_time_seconds, native_time_source = _native_clock(
        xml_path, name, native_time_seconds, sbml
    )

    c_indexes, w_indexes_map = _index_maps(model)
    (
        params_dict,
        param_names,
        param_indexes,
        w_names,
        w_index_tuple,
        boundary_inputs,
        assigned_names,
        assigned_indexes,
    ) = _settable_surface(xml_path, c, w0, c_indexes, w_indexes_map, sbml)
    # Detected and reported, not held: see `_accumulator_indices`. A caller
    # that wants one held passes it to `with_frozen`.
    _accumulator_indices(xml_path, species_names, name, sbml)
    frozen_indices: tuple[int, ...] = ()
    published = tuple(sorted(params_dict.items()))
    _apply_parameter_overrides(
        params_dict, parameters, c_indexes, boundary_inputs
    )
    # Hash the file the caller handed over when there is one (a .cps is
    # converted before it is read), else the cached download.
    import os

    from hallsim.io import file_sha256

    hashed = (
        model_id
        if isinstance(model_id, str) and os.path.isfile(model_id)
        else xml_path
    )

    # Translate SBML <event> elements (the compiled core ignores them)
    # into EVENT processes. Expand into a composite via
    # hallsim.sbml_events.expand_events(proc).
    from hallsim.sbml_events import translate_events

    events = translate_events(
        xml_path, species_names, params_dict, name, sbml, units=unit_map
    )
    # Through __init__, never object.__new__ + setattr: JAX rebuilds this pytree
    # at every jit/partition boundary, and a field-by-field instance does not
    # match what tree_unflatten produces — its structure shifts on the
    # round-trip and eqx.partition rejects it.
    proc = SBMLProcess(
        _species_names=species_names,
        _species_y0=tuple(float(y0[i]) for i in range(len(species_names))),
        _species_labels=tuple(
            (sid, _species_label_map.get(sid, "")) for sid in species_names
        ),
        _species_annotations=species_annotations,
        _species_units=tuple(unit_map.get(s, "") for s in species_names),
        _assigned_units=tuple(unit_map.get(n, "") for n in assigned_names),
        _units=tuple(unit_map.items()),
        _coupling_meta=coupling_meta,
        _reaction_channels=reaction_channels,
        native_time_seconds=native_time_seconds,
        native_time_source=native_time_source,
        time_scale=1.0,
        _model=model,
        _w0=w0,
        _c=c,
        _name=name,
        source=str(model_id),
        source_path=str(xml_path),
        source_sha256=file_sha256(hashed),
        _published_parameters=published,
        parameters=params_dict,
        _param_names=param_names,
        _param_indexes=param_indexes,
        _w_names=w_names,
        _w_indexes=w_index_tuple,
        _assigned_names=assigned_names,
        _assigned_indexes=assigned_indexes,
        _assigned_y0=tuple(float(w0[i]) for i in assigned_indexes),
        _assigned_annotations=tuple(
            annotation_map.get(n, ()) for n in assigned_names
        ),
        _annotations=tuple(
            (n, notes) for n, notes in annotation_map.items() if notes
        ),
        _w_y0=tuple(float(w0[i]) for i in w_index_tuple),
        _frozen_indices=frozen_indices,
        _compartment_names=compartment_names,
        # Left unset unless the caller supplies one: `timescale` is a rate and
        # the time unit is not evidence of one, so inferring it from the unit
        # grouped composites by how their authors chose to write them.
        timescale=None if timescale is None else float(timescale),
        _events=tuple(events),
    )
    if events:
        from hallsim.sbml_events import (
            PLAUSIBLE_PROTOCOL_SECONDS,
            describe_schedule,
            duration_text,
            event_schedule,
            protocol_span_seconds,
        )

        schedule = event_schedule(events)
        text = describe_schedule(schedule, native_time_seconds)
        span = protocol_span_seconds(schedule, native_time_seconds)
        if span > PLAUSIBLE_PROTOCOL_SECONDS:
            log.warning(
                "%s: its protocol (%s) ends %s after t=0 on the %s clock "
                "(native_time_seconds=%g). No cell protocol runs that long: "
                "the clock is wrong, not the model. Pass the true "
                "native_time_seconds.",
                name,
                text,
                duration_text(span),
                native_time_source,
                native_time_seconds,
            )
        else:
            log.info(
                "%s: imported %d SBML event(s), the model's own protocol: "
                "%s. A Composite expands them; without_events() drops them.",
                name,
                len(events),
                text,
            )

    return proc
