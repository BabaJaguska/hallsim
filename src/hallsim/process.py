"""Process — the fundamental building block of composable simulations.

An Equinox module owning the derivatives of a subset of state variables. It
declares typed *ports* — named connection points with roles — and implements
``derivative`` (CONTINUOUS), ``update`` (DISCRETE), or ``condition`` +
``handler`` (EVENT), receiving only the ports it declared. Parameters are JAX
arrays, so a Process differentiates, JIT-compiles, and vmaps.

>>> class Decay(Process):
...     rate: float = 0.1
...
...     def ports_schema(self) -> dict[str, Port]:
...         return {"x": Port(role=PortRole.EVOLVED, default=1.0)}
...
...     def derivative(self, t, state):
...         return {"x": -self.rate * state["x"]}
"""

from __future__ import annotations

import dataclasses
import enum
import logging
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

log = logging.getLogger(__name__)


def _as_traced(value):
    """``value`` with its floats as JAX arrays, or ``None`` if nothing to do.
    Reaches one level into a dict/tuple/list — enough for a parameter dict or a
    per-source tuple of rate constants."""
    if type(value) is float:
        return jnp.asarray(value)
    if type(value) is dict and any(type(v) is float for v in value.values()):
        return {
            k: jnp.asarray(v) if type(v) is float else v
            for k, v in value.items()
        }
    if type(value) in (tuple, list) and any(type(v) is float for v in value):
        items = [jnp.asarray(v) if type(v) is float else v for v in value]
        return type(value)(items)
    return None


def _is_scalar(value) -> bool:
    """A number or a 0-d array (a traced one included) — a parameter value."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    return getattr(value, "shape", None) == ()


def stoichiometry_from_channels(species, channels) -> dict:
    """``N`` over ``species`` from a tuple of :class:`ReactionChannel`, one
    row per species and one column per channel. A stoichiometry entry naming
    anything outside ``species`` — a boundary quantity, a port the process
    does not integrate — is dropped."""
    index = {s: i for i, s in enumerate(species)}
    matrix = [[0.0] * len(channels) for _ in species]
    for j, channel in enumerate(channels):
        for name, coeff in channel.stoichiometry:
            i = index.get(name)
            if i is not None:
                matrix[i][j] += float(coeff)
    return {
        "species": tuple(species),
        "reactions": tuple(c.reaction_id for c in channels),
        "matrix": tuple(tuple(row) for row in matrix),
    }


def calibratable(
    default,
    *,
    clamp: "tuple[float, float] | None" = None,
    description: str = "",
    level: bool = False,
):
    """Declare a Process field as a fittable mechanism parameter::

        k_act: float = calibratable(0.02, description="edge strength")
        K_mtor: float = 4.0  # measurement-grounded — stays fixed

    Marked fields surface through :meth:`Composite.calibration_targets`; plain
    defaults stay out of the calibration surface. Set ``clamp`` only for a real
    bound — a fit runs in log space, so positivity needs no rail.

    ``level=True`` declares an input level rather than a rate: it has no
    reference value, rests at 0, and a perturbation handle sets it directly
    instead of scaling it (:class:`hallsim.handles.ParameterMapping`).
    """
    return eqx.field(
        default=default,
        metadata={
            "calibratable": True,
            "clamp": clamp,
            "description": description,
            "level": level,
        },
    )


def read_param(proc, field: str):
    """Current value at ``field`` on ``proc``, in the dotted convention shared
    by :attr:`hallsim.handles.ParameterMapping.param_name` and
    :class:`hallsim.calibration.FitParam`: ``"alpha"`` reads ``proc.alpha``,
    ``"parameters.<key>"`` one entry of a parameters dict."""
    if "." in field:
        field_name, key = field.split(".", 1)
        return getattr(proc, field_name)[key]
    return getattr(proc, field)


def split_param_address(address: str, processes) -> tuple[str, str]:
    """Split a ``"<process>.<field>"`` address into the process name and the
    dotted field :func:`read_param` reads. The name is the longest key of
    ``processes`` the address starts with: a nested process is itself named
    ``outer.inner``, and a parameters entry is ``parameters.k``."""
    for name in sorted(processes, key=len, reverse=True):
        if address.startswith(name + "."):
            return name, address[len(name) + 1 :]
    if "." not in address:
        raise ValueError(
            f"Parameter address {address!r} must be '<process>.<field>', "
            f"e.g. 'mtor_nfkb.k_act' or 'dp14.parameters.kdeg'."
        )
    raise KeyError(
        f"{address!r} starts with no process of this composite; "
        f"available: {sorted(processes)}"
    )


def write_param(proc, field: str, value):
    """A copy of ``proc`` with ``field`` set to ``value``, in the same dotted
    convention as :func:`read_param`.

    The one implementation of "change a parameter". Reach it as
    :meth:`Process.with_param`, :meth:`hallsim.composite.Composite.with_params`
    or :meth:`hallsim.calibration.CalibrationProblem.with_overrides` —
    whichever object is in hand. Hand-rolling ``eqx.tree_at`` instead is what
    the calibration guard rejects: an edit to a *fitted* field is overwritten by
    the next substitution, and an ablation that silently does nothing looks
    exactly like an edge with no influence.
    """
    # tree_at rebuilds via tree_unflatten, which skips __check_init__.
    coerced = _as_traced(value)
    if coerced is not None:
        value = coerced
    if "." in field:
        field_name, key = field.split(".", 1)
        current = getattr(proc, field_name)
        if not isinstance(current, dict):
            raise TypeError(
                f"Dotted field {field!r} requires {field_name!r} to be a dict "
                f"on {type(proc).__name__}; got {type(current).__name__}"
            )
        if key not in current:
            raise KeyError(
                f"Key {key!r} not in {field_name}; "
                f"available: {sorted(current.keys())}"
            )
        return eqx.tree_at(
            lambda p, fn=field_name, k=key: getattr(p, fn)[k], proc, value
        )
    if not hasattr(proc, field):
        raise AttributeError(
            f"{type(proc).__name__} has no field {field!r}. Fittable and "
            f"settable fields: {sorted(_settable_fields(proc))}"
        )
    static = {
        f.name for f in dataclasses.fields(proc) if f.metadata.get("static")
    }
    if field in static:
        # Structure, not a leaf: set it on a copy as the plain Python value
        # it must stay (a grouping field as a float), never as an array.
        import copy

        new = copy.copy(proc)
        if (
            field in ("timescale", "dt_step", "time_scale")
            and value is not None
        ):
            value = float(value)
        object.__setattr__(new, field, value)
        return new
    return eqx.tree_at(lambda p, pn=field: getattr(p, pn), proc, value)


def _settable_fields(proc) -> list[str]:
    """Field names ``write_param`` accepts, for an error message that answers
    the question rather than only refusing it."""
    names = [
        f.name
        for f in dataclasses.fields(proc)
        if not f.metadata.get("static", False)
    ]
    params = getattr(proc, "parameters", None)
    if isinstance(params, dict):
        names += [f"parameters.{k}" for k in sorted(params)]
    return names


# ---------------------------------------------------------------------------
# Port role enum
# ---------------------------------------------------------------------------


class ProcessKind(enum.Enum):
    """What kind of update rule a process uses: CONTINUOUS (the default)
    implements ``derivative(t, state) -> dy/dt``, solved by Diffrax; DISCRETE
    implements ``update(t, state) -> delta`` every ``dt_step``; EVENT pairs
    ``condition`` with a ``handler`` that fires once on a False→True crossing.
    """

    CONTINUOUS = "continuous"
    DISCRETE = "discrete"
    EVENT = "event"


def block_element(schema, name):
    """``(port, index)`` when ``name`` is ``<block port>_<index>`` — how a
    symbolic form names one element of a port that binds several paths, in
    the order the topology lists them. ``None`` for any other name."""
    port, _, index = name.rpartition("_")
    if not index.isdigit() or port not in schema:
        return None
    elements = getattr(schema[port], "elements", ()) or ()
    if int(index) >= len(elements):
        return None
    return port, int(index)


@dataclasses.dataclass(frozen=True)
class ReactionChannel:
    """One reaction of a process's symbolic form.

    ``stoichiometry`` is ``((port_or_species, coefficient), ...)`` with the
    sign giving the direction; ``rate_law`` is a sympy expression over port
    symbols and :data:`hallsim.sbml_math.TIME`.
    """

    reaction_id: str
    stoichiometry: tuple
    rate_law: object


class PortRole(enum.Enum):
    """How a port participates. Write semantics are validated at composition
    time.

    INPUT read-only, no derivative. EVOLVED contributes a derivative, and
    several processes writing one path sum. EXCLUSIVE is sole owner of that
    derivative; a second writer raises. LATCHED is written only by
    DISCRETE/EVENT processes and read as constant within a macro step.

    ASSIGNED is an algebraic output: the process *computes* the path's value
    each step via ``assign`` instead of integrating it — a cross-process
    assignment rule, evaluated before the derivative pass so integrated
    processes read the fresh value. Sole owner, like EXCLUSIVE.
    """

    INPUT = "input"
    EVOLVED = "evolved"
    EXCLUSIVE = "exclusive"
    LATCHED = "latched"
    ASSIGNED = "assigned"


# ---------------------------------------------------------------------------
# Port descriptor
# ---------------------------------------------------------------------------


class Annotation(NamedTuple):
    """One statement a source makes about a quantity: how it relates
    (``qualifier``) to an entry (``identifier``) of a registry
    (``namespace``).

    The qualifier is MIRIAM's, spelled as libsbml spells it. ``is`` asserts
    identity. ``isVersionOf`` says the quantity is a kind of that entry (a
    phosphorylated form), ``hasPart`` that it is a complex containing it,
    ``isEncodedBy`` that the entry is its gene, ``isHomologTo`` that the
    entry is the corresponding molecule in another organism.
    """

    qualifier: str
    namespace: str
    identifier: str


#: The qualifier that licenses an identity join.
IDENTITY = "is"


def identity(annotations) -> dict[str, str]:
    """``{namespace: identifier}`` over the annotations that assert identity,
    the first per namespace."""
    out: dict[str, str] = {}
    for qualifier, namespace, identifier in annotations:
        if qualifier == IDENTITY:
            out.setdefault(namespace, identifier)
    return out


class _RecordingView(dict):
    """A port view that remembers which ports were read. Iterating it, copying
    or merging it, or listing its keys, values or items, counts as reading
    every port."""

    def __init__(self, view):
        super().__init__(view)
        self.read: set = set()
        self.everything = False

    def __getitem__(self, port):
        self.read.add(port)
        return super().__getitem__(port)

    def get(self, port, default=None):
        self.read.add(port)
        return super().get(port, default)

    def __iter__(self):
        self.everything = True
        return super().__iter__()

    def keys(self):
        self.everything = True
        return super().keys()

    def values(self):
        self.everything = True
        return super().values()

    def items(self):
        self.everything = True
        return super().items()

    def copy(self):
        self.everything = True
        return super().copy()

    def __or__(self, other):
        self.everything = True
        return super().__or__(other)

    def __ror__(self, other):
        self.everything = True
        return super().__ror__(other)

    def pop(self, port, *default):
        self.read.add(port)
        return super().pop(port, *default)

    def setdefault(self, port, default=None):
        self.read.add(port)
        return super().setdefault(port, default)


class Port:
    """A single named connection point on a Process.

    ``role`` is a :class:`PortRole`; ``default`` seeds the initial store, and
    ``None`` abstains — the port writes to the path but claims nothing about
    where it starts, which is what a coupling edge wiring into another model's
    species wants. A path every claimant abstains on has no initial value and
    raises. ``units`` (``"uM"``) and ``ontology``
    (``{"GO": "GO:0006915"}``) feed the validator and LLM-assisted composition.

    ``ontology`` is what the quantity *is*, and is what an identity join
    reads. ``annotations`` is everything the source says about it, each
    :class:`Annotation` with its qualifier, for a reader that wants more than
    identity and says which relations it accepts. Give one of the two: an
    ``ontology`` is recorded as ``is`` annotations, and ``annotations`` set
    ``ontology`` to the ones that assert identity.

    ``reads_value`` applies to EVOLVED ports only: set it False for a **pure
    source**, one whose contribution depends on the process's other inputs
    rather than the path it writes (a Hill-gated cross-model edge, a running
    integral), so the graph analyzer doesn't infer a spurious cycle.
    """

    __slots__ = (
        "role",
        "default",
        "units",
        "description",
        "_ontology",
        "_annotations",
        "reads_value",
        "elements",
    )

    def __init__(
        self,
        role: PortRole = PortRole.EVOLVED,
        default: float | jnp.ndarray | None = 0.0,
        units: str = "",
        description: str = "",
        ontology: dict[str, str] | None = None,
        reads_value: bool = True,
        elements: tuple[str, ...] | None = None,
        annotations: tuple[Annotation, ...] | None = None,
    ) -> None:
        self.role = role
        self.default = default
        self.units = units
        self.description = description
        if annotations is not None and ontology:
            raise ValueError(
                "give ontology= (what the quantity is) or annotations= "
                "(every statement, with its qualifier), not both"
            )
        # Whichever was given is kept as given; the other view is read off
        # it on first use, so a schema of thousands of ports pays for
        # neither.
        self._ontology = None if annotations is not None else ontology or {}
        self._annotations = annotations
        self.reads_value = reads_value
        self.elements = None if elements is None else tuple(elements)

    @property
    def ontology(self) -> dict[str, str]:
        """``{namespace: identifier}`` for what the quantity is."""
        if self._ontology is None:
            self._ontology = identity(self._annotations)
        return self._ontology

    @property
    def annotations(self) -> tuple[Annotation, ...]:
        """Every statement about the quantity, qualifier included."""
        if self._annotations is None:
            self._annotations = tuple(
                Annotation(IDENTITY, namespace, identifier)
                for namespace, identifier in self._ontology.items()
            )
        return self._annotations

    @property
    def width(self) -> int | None:
        """How many store paths this port binds, ``None`` if it binds one.

        ``None`` and ``1`` differ: a one-element block hands ``derivative``
        an array of shape ``(..., 1)``, a plain port hands it a scalar.
        """
        return None if self.elements is None else len(self.elements)

    def __repr__(self) -> str:
        return (
            f"Port(role={self.role.value!r}, default={self.default}, "
            f"units={self.units!r})"
        )


# ---------------------------------------------------------------------------
# Process base class
# ---------------------------------------------------------------------------


class Process(eqx.Module):
    """Abstract base for composable biological processes.

    Subclasses implement ``ports_schema()`` plus whatever their ``kind``
    requires (see :class:`ProcessKind`), and may override ``metadata()`` for
    LLM-assisted composition. ``timescale`` (seconds) is what the Scheduler
    groups on — processes within ~100x share a solve; ``dt_step`` spaces a
    DISCRETE process's updates.
    """

    kind: ProcessKind = ProcessKind.CONTINUOUS
    # Read by the Scheduler in plain Python (grouping, update spacing), never
    # inside the traced computation: structure, so static. A traced leaf here
    # breaks grouping inside any jitted or differentiated function that
    # carries a process pytree.
    timescale: float | None = eqx.field(static=True, default=None)
    dt_step: float | None = eqx.field(static=True, default=None)

    # Folded into metadata() when set. Plain class attributes, not fields, so
    # they add nothing to the traced pytree.
    handle = None
    reference = None
    description = None

    def __check_init__(self):
        """Coerce float parameters to JAX arrays, dict and tuple fields
        included (an imported model's ``parameters`` dict is the reason).

        A Python float is a *static* leaf to ``eqx.filter_jit``, so its value
        bakes into the compiled solve and every distinct value recompiles; as
        arrays, one executable serves them all. Ints stay put — in a container
        they are indices. ``__check_init__``, not ``__post_init__``: equinox
        always runs it and skips it on ``tree_unflatten``.
        """
        for f in dataclasses.fields(self):
            # A subclass that redeclares a grouping field as a plain leaf
            # still gets a Python float, never an array a trace could carry.
            if f.name in ("timescale", "dt_step"):
                value = getattr(self, f.name, None)
                if value is not None and not isinstance(value, float):
                    # Static, so it must be a plain float: an array here
                    # would be hashed into the treedef.
                    object.__setattr__(self, f.name, float(value))
                continue
            if f.metadata.get("static"):
                continue
            value = getattr(self, f.name, None)
            coerced = _as_traced(value)
            if coerced is not None:
                object.__setattr__(self, f.name, coerced)

    # --- Interface: CONTINUOUS -----------------------------------------------

    def ports_schema(self) -> dict[str, Port]:
        """``{port_name: Port(...)}`` — every port this process reads or
        writes must be declared here."""
        raise NotImplementedError

    def derivative(
        self, t: float, state: dict[str, jnp.ndarray]
    ) -> dict[str, jnp.ndarray]:
        """Time derivatives (CONTINUOUS processes).

        ``state`` maps port name → current value, restricted to the ports
        declared in ``ports_schema``. Returns port name → dy/dt; only EVOLVED
        and EXCLUSIVE ports may appear.
        """
        raise NotImplementedError

    def reaction_channels(self):
        """The process's flux as reactions: a tuple of
        :class:`ReactionChannel`, or ``None`` when it declares none.

        Each channel is a signed stoichiometry over ports and a rate law as
        a sympy expression over port symbols, parameter symbols (named as in
        :meth:`symbol_values`) and :data:`hallsim.sbml_math.TIME`, in the
        process's own time. It is the process's symbolic form: what an SBML
        export writes, what conservation and the Jacobian's sparsity read,
        what a collinearity check differentiates, and for an imported
        reaction network the propensity view the stochastic lane executes.
        ``None`` means undeclared, not "no flux".
        """
        return None

    def assignment_rules(self) -> tuple:
        """``((port, expr), ...)`` for each ASSIGNED port, as sympy over port
        and parameter symbols — the symbolic form of :meth:`assign`. Empty by
        default."""
        return ()

    def rate_rules(self) -> tuple:
        """``((port, expr), ...)`` for each written port whose derivative is
        given directly rather than through reactions — an SBML rate rule.
        It adds to whatever the channels contribute on that port. Empty by
        default."""
        return ()

    def symbol_values(self) -> dict:
        """``{name: value}`` for every parameter symbol the symbolic forms
        may use: by default each non-static numeric field under its own
        name, and each entry of a numeric tuple or 1-D array field as
        ``<field>_<i>``; an imported model returns its ``parameters``. Values may be tracers
        under a trace — the forms never need them, only a consumer that
        evaluates them does."""
        out = {}
        for f in dataclasses.fields(self):
            if f.metadata.get("static"):
                continue
            value = getattr(self, f.name, None)
            if isinstance(value, (tuple, list)):
                for i, v in enumerate(value):
                    if _is_scalar(v):
                        out[f"{f.name}_{i}"] = v
            elif getattr(value, "ndim", None) == 1:
                for i in range(value.shape[0]):
                    out[f"{f.name}_{i}"] = value[i]
            elif _is_scalar(value):
                out[f.name] = value
        return out

    def assignment_reads(self) -> frozenset:
        """Ports :meth:`assign` reads, found by tracing it once on abstract
        values. A port only :meth:`derivative` reads is not among them. An
        ``assign`` that iterates its state, or that the trace cannot follow,
        is taken to read every port."""
        schema = self.ports_schema()
        dtype = jnp.result_type(1.0)
        spec = {
            p: jax.ShapeDtypeStruct(
                () if s.width is None else (s.width,), dtype
            )
            for p, s in schema.items()
        }
        seen: dict = {}

        def probe(values):
            seen["view"] = view = _RecordingView(values)
            return self.assign(0.0, view)

        try:
            jax.eval_shape(probe, spec)
        except Exception as exc:  # noqa: BLE001 - the real trace reports it
            log.debug("assign probe of %s failed (%s)", self, exc)
            return frozenset(schema)
        view = seen["view"]
        return frozenset(schema) if view.everything else frozenset(view.read)

    def port_dependencies(self) -> dict:
        """``{port: frozenset(ports)}`` — for each port this process writes
        or assigns, the ports its value can depend on: the sparsity of its
        Jacobian. Read off the free symbols of :meth:`reaction_channels`,
        :meth:`rate_rules` and :meth:`assignment_rules`. A written port with
        no symbolic form depends on every port the process reads, which is
        exact for an opaque process and dense only on its own block; an
        ASSIGNED one with no rule depends on :meth:`assignment_reads`."""
        import sympy

        schema = self.ports_schema()
        ports = frozenset(schema)
        readable = frozenset(
            p
            for p, s in schema.items()
            if not (s.role is PortRole.EVOLVED and not s.reads_value)
        )
        written = [
            p
            for p, s in schema.items()
            if s.role in (PortRole.EVOLVED, PortRole.EXCLUSIVE)
        ]

        def reads(expr):
            return frozenset(
                s.name
                for s in sympy.sympify(expr).free_symbols
                if s.name in ports
            )

        channels = self.reaction_channels()
        out = {
            p: (readable if channels is None else frozenset()) for p in written
        }
        for channel in channels or ():
            deps = reads(channel.rate_law)
            for port, _ in channel.stoichiometry:
                if port in out:
                    out[port] = out[port] | deps
        for port, expr in self.rate_rules():
            if port in out:
                out[port] = out[port] | reads(expr)
        rules = dict(self.assignment_rules())
        assigned = frozenset(
            p for p, s in schema.items() if s.role is PortRole.ASSIGNED
        )
        opaque = (
            readable & self.assignment_reads() - assigned
            if assigned - rules.keys()
            else frozenset()
        )
        for p in assigned:
            # Not on this process's own assigned ports: one `assign` call
            # produces them all from the same inputs, so none is an input to
            # another, and claiming otherwise reads as an algebraic cycle.
            out[p] = reads(rules[p]) if p in rules else opaque
        return out

    def element_dependencies(self) -> dict:
        """``{(written_port, read_port): (rows, cols)}`` — within a pair of
        ports :meth:`port_dependencies` lists, which elements of the written
        block depend on which elements of the read one, as two integer arrays
        of element positions: a lattice lists each cell against itself and
        its neighbours.

        A pair left out counts every element against every element, so
        declaring nothing is always correct and costs a derivative pass per
        column wherever the Jacobian is formed. A declared pair is checked
        against the derivative itself before it is relied on."""
        return {}

    # --- Interface: ASSIGNED (algebraic) -------------------------------------

    def assign(
        self, t: float, state: dict[str, jnp.ndarray]
    ) -> dict[str, jnp.ndarray]:
        """``{port: value}`` for this process's ASSIGNED ports — a value, not a
        derivative. Evaluated in dependency order before each derivative pass,
        so integrated processes read the fresh result."""
        return {}

    def discontinuity_times(self) -> tuple[float, ...]:
        """Composite-clock times where this process's contribution jumps — a
        forcing pulse's edges, a timed step. The Scheduler passes them as
        ``jump_ts`` so the solver lands on each exactly, instead of resolving
        it by step rejection, which also keeps the gradient clean across it."""
        return ()

    # --- Interface: DISCRETE -------------------------------------------------

    def update(
        self, t: float, state: dict[str, jnp.ndarray]
    ) -> dict[str, jnp.ndarray]:
        """State delta (DISCRETE processes), called every ``dt_step`` seconds.
        Additive: ``new_state = old_state + delta``."""
        raise NotImplementedError

    # --- Interface: EVENT ----------------------------------------------------

    def condition(self, t: float, state: dict[str, jnp.ndarray]) -> bool:
        """Event trigger (EVENT processes). The Scheduler tracks the previous
        value and fires :meth:`handler` only on a False→True transition."""
        raise NotImplementedError

    def handler(
        self, t: float, state: dict[str, jnp.ndarray]
    ) -> dict[str, jnp.ndarray]:
        """Additive delta applied once when ``condition`` becomes True."""
        raise NotImplementedError

    # --- Metadata ------------------------------------------------------------

    def calibratable_params(self) -> list:
        """Mechanism parameters this Process exposes as fittable — every field
        declared with :func:`calibratable`, at its current value.

        Subclasses with a non-field parameter surface (``SBMLProcess``'s
        constants dict) extend this. Safe to expose a handle target too:
        :meth:`Composite.calibration_targets` subtracts those.
        """
        from hallsim.calibration import CalibratableParam

        out: list = []
        for f in dataclasses.fields(self):
            if not f.metadata.get("calibratable"):
                continue
            value = float(getattr(self, f.name))
            out.append(
                CalibratableParam(
                    process_name="",
                    field=f.name,
                    default=value,
                    clamp=f.metadata.get("clamp"),
                    description=f.metadata.get("description", ""),
                )
            )
        return out

    def metadata(self) -> dict[str, Any]:
        """Structured metadata for discovery and LLM-assisted composition.
        Override to add pathway IDs, GO terms, SBML annotations, etc."""
        meta = {
            "name": type(self).__name__,
            "kind": self.kind.value,
            "ports": {
                name: {
                    "role": port.role.value,
                    "units": port.units,
                    "description": port.description,
                    "ontology": port.ontology,
                    "annotations": [
                        f"{qualifier} {namespace}:{identifier}"
                        for qualifier, namespace, identifier in port.annotations
                    ],
                }
                for name, port in self.ports_schema().items()
            },
        }
        for key in ("handle", "reference", "description"):
            value = getattr(self, key, None)
            if value:
                meta[key] = value
        if self.timescale is not None:
            meta["timescale"] = self.timescale
        if self.dt_step is not None:
            meta["dt_step"] = self.dt_step
        return meta

    def coupling_structure(self) -> dict | None:
        """Equation structure for :mod:`hallsim.coupling_wiring`:
        ``param_constant``, ``param_sbo``, ``variables`` (dynamic quantity
        ids), ``rules`` (the algebraic dependency graph), ``boundary``.

        ``None`` for an *opaque* process — a hand-coded or neural one with no
        declared rule graph — which skips the structural check. Format
        importers override it, so the checker stays format-agnostic."""
        return None

    def stoichiometry(self) -> dict | None:
        """Species × reaction stoichiometry ``N``, as ``{"species": (port
        name, ...), "reactions": (id, ...), "matrix": ((coeff, ...), ...)}``
        with one row per species — derived from :meth:`reaction_channels`
        over the ports this process writes, or ``None`` when it declares no
        channels.

        ``N`` is the process's wiring, independent of every rate constant, so
        it settles the conserved moieties exactly — where the null space of a
        Jacobian only ever says "nothing much is moving *here*, at *these*
        parameters". Its rows are the ports whose whole derivative is
        ``N·v``: a port a :meth:`rate_rules` entry also moves is left out,
        and the composite then treats it as it treats a port an undeclared
        process writes (see :func:`hallsim.steady_state.conservation_laws`).
        ``None`` means undeclared, not "no conservation"."""
        channels = self.reaction_channels()
        if channels is None:
            return None
        ruled = {port for port, _ in self.rate_rules()}
        species = tuple(
            p
            for p, s in self.ports_schema().items()
            if s.role in (PortRole.EVOLVED, PortRole.EXCLUSIVE)
            and p not in ruled
        )
        return stoichiometry_from_channels(species, channels)

    # --- Helpers -------------------------------------------------------------

    def with_param(self, field: str, value) -> "Process":
        """A copy of this process with one parameter changed.

        ``field`` is a field name (``"k_act"``) or a dotted entry of a
        parameters dict (``"parameters.kdeg"``)::

            edge = edge.with_param("k_act", 0.0)      # ablate an edge
            proc = proc.with_param("parameters.k", 2.0)

        For a whole composite use
        :meth:`hallsim.composite.Composite.with_params`; inside a calibration
        use :meth:`hallsim.calibration.CalibrationProblem.with_overrides`, which
        also wins over the fitted iterate. All three are this one call.
        """
        return write_param(self, field, value)

    def ports_with_role(self, role: PortRole) -> dict[str, Port]:
        """Subset of ``ports_schema()`` filtered by port role."""
        return {k: v for k, v in self.ports_schema().items() if v.role == role}

    def output_port_names(self) -> set[str]:
        """Names of ports that write a store path (EVOLVED, EXCLUSIVE,
        LATCHED, or ASSIGNED)."""
        writes = (
            PortRole.EVOLVED,
            PortRole.EXCLUSIVE,
            PortRole.LATCHED,
            PortRole.ASSIGNED,
        )
        return {k for k, v in self.ports_schema().items() if v.role in writes}
