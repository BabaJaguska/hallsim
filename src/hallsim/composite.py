"""Composite — wires Processes together via a Topology into a single ODE RHS.

An Equinox module bundling named Processes with a topology mapping their port
names to store paths. It builds a flat ``f(t, y_vec) -> dy_vec`` that calls
each process's ``derivative()`` with a small per-process port view and
scatter-adds the contributions into one accumulator — so EVOLVED ports sum
implicitly, while EXCLUSIVE ports are enforced at composition time by topology
validation.

Example
-------
>>> composite = Composite(
...     processes={"decay": Decay(rate=0.1), "growth": Growth(rate=0.05)},
...     topology={
...         "decay": {"x": "pool/x"},
...         "growth": {"x": "pool/x", "nutrient": "env/nutrient"},
...     },
... )
>>> rhs, keys = composite.build_rhs()
>>> y0_vec = composite.flatten(composite.initial_state(), keys)
"""

from __future__ import annotations

import logging
import re
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hallsim.process import (
    PortRole,
    Process,
    ProcessKind,
    _RecordingView,
)
from hallsim.tracing import is_traced
from hallsim.store import (
    _same_default,
    as_paths,
    build_initial_store,
    read_write_paths,
    validate_topology,
)
from hallsim.units import canonical_units, conversion_factor

log = logging.getLogger(__name__)

# Groupings already warned about as cycle-cut (see `_warn_cyclic_groups`).
_CYCLIC_WARNED: set = set()

_DIGIT_RUN = re.compile(r"(\d+)")


def _natural_key(path: str) -> tuple[Any, ...]:
    """Sort key where digit runs compare numerically, so ``node2`` sorts
    before ``node10``.

    ``re.split`` on a capturing group alternates text/digits from index 0,
    so element types line up positionally and tuples stay comparable.
    """
    return tuple(
        int(part) if part.isdigit() else part
        for part in _DIGIT_RUN.split(path)
    )


def _flatten_subcomposites(
    items: dict[str, Process | "Composite"],
    extra_topology: dict[str, dict[str, str]],
) -> tuple[dict[str, Process], dict[str, dict[str, str]], dict[str, float]]:
    """Expand sub-Composites into a flat (processes, topology) pair.

    A value that is a :class:`Composite` contributes its internal
    processes under ``<outer_key>.<sub_name>`` and its internal store
    paths under ``<outer_key>/<path>`` (idempotent: paths already
    starting with ``<outer_key>/`` are kept as-is).

    A value that is a :class:`Process` contributes one entry directly
    under ``outer_key``, with its topology taken from
    ``extra_topology[outer_key]`` (the topology arg passed to
    :class:`Composite`).
    """
    flat_processes: dict[str, Process] = {}
    flat_topology: dict[str, dict[str, str]] = {}
    flat_initial: dict[str, float] = {}

    for outer_key, item in items.items():
        if isinstance(item, Composite):
            prefix = f"{outer_key}/"
            if outer_key in extra_topology:
                raise ValueError(
                    f"topology[{outer_key!r}] names a sub-composite, whose "
                    f"ports belong to its own processes. Wire the inner "
                    f"process by its flattened name "
                    f"({outer_key}.<process>), or pass rewire= to redirect "
                    f"a store path."
                )
            for q, v in item.initial_state().items():
                flat_initial[q if q.startswith(prefix) else prefix + q] = v
            for sub_name, sub_proc in item.processes.items():
                merged_name = f"{outer_key}.{sub_name}"
                if merged_name in flat_processes:
                    raise ValueError(
                        f"process name collision while flattening "
                        f"composite {outer_key!r}: {merged_name!r} "
                        f"already exists in the merged composite"
                    )
                flat_processes[merged_name] = sub_proc
                sub_topo = item.topology.get(sub_name, {})
                flat_topology[merged_name] = {
                    port: tuple(
                        q if q.startswith(prefix) else prefix + q
                        for q in as_paths(entry)
                    )
                    for port, entry in sub_topo.items()
                }
        elif isinstance(item, Process):
            if outer_key in flat_processes:
                raise ValueError(
                    f"process name collision: {outer_key!r} already "
                    f"exists in the merged composite"
                )
            flat_processes[outer_key] = item
            # Ports without an explicit topology entry get an
            # auto-prefixed store path ``<outer_key>/<port>``. This
            # matches sub-Composite flattening: the outer key becomes
            # the namespace by default. Caller-provided topology entries
            # win on a per-port basis, so an INPUT port reading from a
            # canonical path elsewhere stays explicit.
            user_topo = extra_topology.get(outer_key, {})
            schema = item.ports_schema()
            unknown = set(user_topo) - set(schema)
            if unknown:
                raise ValueError(
                    f"topology[{outer_key!r}] maps "
                    f"{sorted(unknown)}, which "
                    f"{'is' if len(unknown) == 1 else 'are'} not in "
                    f"{type(item).__name__}.ports_schema(); available: "
                    f"{sorted(schema)}"
                )
            flat_topology[outer_key] = {
                port: user_topo.get(port, _auto_paths(outer_key, port, spec))
                for port, spec in schema.items()
            }
        else:
            raise TypeError(
                f"processes[{outer_key!r}] must be a Process or Composite, "
                f"got {type(item).__name__}"
            )

    return flat_processes, flat_topology, flat_initial


def _auto_paths(outer_key, port, spec):
    """Default store path(s) for a port with no topology entry.

    A block gets one path per element, named by the element, so a generated
    field needs no topology in user code at all.
    """
    if spec.elements is None:
        return f"{outer_key}/{port}"
    return tuple(f"{outer_key}/{port}/{e}" for e in spec.elements)


def _order_assignments(assign_procs: list) -> list:
    """Topologically order algebraic-assignment processes so any that reads a
    path another *assigns* runs after it.

    ``assign_procs`` is a list of ``(proc, read_map, assign_map)`` where each
    ``*_map`` is ``(ports, store_indices, factors)``. The wiring settles most
    orders; where it closes a loop, each process left in the loop is asked
    which ports its ``assign`` reads (:meth:`Process.assignment_reads`), since
    a port only its derivative reads puts no order on the assignments. Raises
    on an algebraic cycle that remains.
    """
    writer_of = {
        int(idx): i
        for i, (_, _, assigns) in enumerate(assign_procs)
        for idx in assigns.idx
    }

    def writers_read(i, only=None):
        _, reads, _ = assign_procs[i]
        return {
            writer_of[int(idx)]
            for port, a, w in zip(reads.ports, reads.starts, reads.widths)
            if only is None or port in only
            for idx in reads.idx[a : a + (1 if w is None else w)]
            if int(idx) in writer_of and writer_of[int(idx)] != i
        }

    deps = {i: writers_read(i) for i in range(len(assign_procs))}
    order, done = [], set()
    narrowed = False
    while len(done) < len(assign_procs):
        progress = [
            i
            for i in range(len(assign_procs))
            if i not in done and deps[i] <= done
        ]
        if not progress:
            left = [i for i in deps if i not in done]
            if not narrowed:
                narrowed = True
                for i in left:
                    deps[i] = writers_read(
                        i, assign_procs[i][0].assignment_reads()
                    )
                continue
            raise ValueError(
                "Algebraic cycle among ASSIGNED store paths: an assignment "
                "depends on its own output through others. Processes left "
                f"unordered: {[assign_procs[i][2].owner for i in left]}. A "
                "process computes all its assigned ports in one call, so "
                "splitting independent ones into separate processes can "
                "also resolve this."
            )
        for i in progress:
            order.append(assign_procs[i])
            done.add(i)
    return order


class _PortMap:
    """A process's gather/scatter plan: which store columns, at what factor.

    The arrays are built once in ``build_rhs`` and live on the static side of
    the trace, so hashing is on their bytes rather than element-by-element —
    a 10,000-entry tuple would otherwise cost an O(n) Python hash per
    dispatch, and an O(n) conversion inside every RHS call.
    """

    __slots__ = (
        "ports",
        "idx",
        "fac",
        "starts",
        "widths",
        "owner",
        "declared",
        "runs",
        "unit",
        "columns",
        "_key",
    )

    def __init__(
        self, ports, idxs, factors, starts=None, widths=None, owner=""
    ):
        self.ports = tuple(ports)
        #: Whose plan this is, and the set form of ``ports`` — both for the
        #: undeclared-port check, which needs O(1) membership per returned key.
        self.owner = owner
        self.declared = frozenset(self.ports)
        self.idx = np.asarray(idxs, dtype=np.int32)
        self.fac = np.asarray(factors, dtype=float)
        self.idx.flags.writeable = False
        self.fac.flags.writeable = False
        #: The columns as ``(lo, hi)`` runs of consecutive indices, and
        #: whether every factor is 1. A few runs are read as static slices,
        #: which XLA fuses into the arithmetic; a constant-index gather
        #: stays a gather, and transposes to a scatter-add on the reverse
        #: pass.
        self.runs = _runs_of(self.idx)
        self.columns = frozenset(int(c) for c in self.idx)
        self.unit = bool(np.all(self.fac == 1.0))
        # A port occupies one contiguous run of the gather; width is None for
        # a plain port (hands back a scalar) and an int for a block.
        self.starts = (
            tuple(range(len(self.ports))) if starts is None else tuple(starts)
        )
        self.widths = (
            (None,) * len(self.ports) if widths is None else tuple(widths)
        )
        self._key = (
            self.ports,
            self.idx.tobytes(),
            self.fac.tobytes(),
            self.starts,
            self.widths,
            self.owner,
        )

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, _PortMap) and self._key == other._key


def _check_binding(port, paths, spec, owner=""):
    """A port binds exactly as many paths as it declares: one for a plain
    port, its element count for a block port. A plain port bound to several
    paths would read the first and drop the rest."""
    want = 1 if spec.width is None else spec.width
    if len(paths) != want:
        kind = (
            "a plain port"
            if spec.width is None
            else f"a {spec.width}-wide block port"
        )
        where = f"{owner}.{port}" if owner else port
        raise ValueError(
            f"{where} is {kind} bound to {len(paths)} store paths "
            f"{list(paths)}. Bind exactly {want}, or declare a block port "
            "with elements=(...) naming one per path."
        )


def _read_entry(port, entry, spec, canon, key_to_idx, owner=""):
    """One port's gather plan: its columns, canonical->port factors, width."""
    paths = as_paths(entry)
    _check_binding(port, paths, spec, owner)
    return (
        port,
        [key_to_idx[sp] for sp in paths],
        [conversion_factor(canon.get(sp, ""), spec.units) for sp in paths],
        spec.width,
    )


def _write_entry(port, entry, spec, canon, key_to_idx, owner=""):
    """One port's scatter plan: its columns, port->canonical factors, width."""
    paths = as_paths(entry)
    _check_binding(port, paths, spec, owner)
    return (
        port,
        [key_to_idx[sp] for sp in paths],
        [conversion_factor(spec.units, canon.get(sp, "")) for sp in paths],
        spec.width,
    )


def _as_port_map(entries, owner=""):
    """``(port, indices, factors, width)`` per port as a :class:`_PortMap`."""
    ports, idx, fac, starts, widths = [], [], [], [], []
    for port, indices, factors, width in entries:
        ports.append(port)
        starts.append(len(idx))
        widths.append(width)
        idx.extend(indices)
        fac.extend(factors)
    return _PortMap(ports, idx, fac, starts, widths, owner=owner)


def _reject_undeclared(raw, write_map, method):
    """Raise when a process returns a port the scatter has no column for.

    Such a key is dropped, and a dropped term reads downstream exactly like a
    term that was never modelled — the failure a renamed or mistyped port
    makes, and the one a generated ``Process`` makes most often. The check is
    Python at trace time, so it never enters the jaxpr.
    """
    extra = sorted(p for p in raw if p not in write_map.declared)
    if extra:
        raise ValueError(
            f"{write_map.owner or 'process'}.{method}() returned "
            f"{extra}, which it does not declare as a written port. "
            f"Written ports are {sorted(write_map.declared)}. The value "
            "would be dropped, so this raises instead. Declare the port in "
            "ports_schema(), or drop it from the return."
        )


def _runs_of(idx) -> tuple[tuple[int, int], ...]:
    """``idx`` as ``(lo, hi)`` runs of consecutive columns, in its order, so
    the slices ``[lo:hi]`` concatenated give exactly ``y[..., idx]``."""
    idx = [int(i) for i in idx]
    if not idx:
        return ()
    runs, lo, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            runs.append((lo, prev + 1))
            lo = i
        prev = i
    runs.append((lo, prev + 1))
    return tuple(runs)


#: Up to this many runs a port map's columns are read as static slices and
#: one concatenate; past it, as one gather.
SLICE_RUNS_MAX = 16


def _columns(y_vec, port_map):
    """``y_vec[..., port_map.idx]``, as static slices when the columns fall
    in few runs. XLA on a CPU keeps a constant-index gather as a gather and
    transposes it to a scatter-add, and both run on every stage; a slice
    fuses into the arithmetic that reads it."""
    runs = port_map.runs
    if len(runs) > SLICE_RUNS_MAX:
        return y_vec[..., port_map.idx]
    if len(runs) == 1:
        lo, hi = runs[0]
        return y_vec[..., lo:hi]
    return jnp.concatenate([y_vec[..., lo:hi] for lo, hi in runs], axis=-1)


def _port_view(y_vec, read_map, assigned=None):
    """The ``{port_name: value}`` dict a Process's ``derivative``/``assign``
    consumes, read from the flat state and converted to port units.

    One read and one elementwise multiply for the whole process, rather than
    a slice and a multiply per port; the multiply is skipped when every
    factor is 1. ``assigned`` maps a column to the value an assignment
    computed this call: a port fed by it takes the value as it is, so an
    algebraic value reaches its readers without a write into the state and
    a read back out of it on every stage.
    """
    if not read_map.ports:
        return {}
    if not assigned or not (read_map.columns & assigned.keys()):
        vals = _columns(y_vec, read_map)
        if not read_map.unit:
            vals = vals * read_map.fac
        out = {}
        for port, a, w in zip(
            read_map.ports, read_map.starts, read_map.widths
        ):
            out[port] = vals[..., a] if w is None else vals[..., a : a + w]
        return out
    out, base = {}, None
    for port, a, w in zip(read_map.ports, read_map.starts, read_map.widths):
        n = 1 if w is None else w
        cols = [int(c) for c in read_map.idx[a : a + n]]
        facs = read_map.fac[a : a + n]
        hit = [c in assigned for c in cols]
        if all(hit):
            vals = [assigned[c] for c in cols]
            value = vals[0] if w is None else jnp.stack(vals, axis=-1)
            if not np.all(facs == 1.0):
                value = value * (facs[0] if w is None else facs)
            out[port] = value
            continue
        if base is None:
            base = _columns(y_vec, read_map)
            if not read_map.unit:
                base = base * read_map.fac
        value = base[..., a] if w is None else base[..., a : a + w]
        for j, c in enumerate(cols):
            if hit[j]:
                value = value.at[..., j].set(assigned[c] * facs[j])
        out[port] = value
    return out


def _assigned_values(assign_pre, t, y_vec):
    """Each ASSIGNED port's value this call, by store column, in dependency
    order, so a later assignment reads an earlier one. The values go to
    their readers through :func:`_port_view`; the state is not written."""
    assigned: dict = {}
    for proc, read_map, assign_map in assign_pre:
        raw = proc.assign(t, _port_view(y_vec, read_map, assigned))
        _reject_undeclared(raw, assign_map, "assign")
        for i, port in enumerate(assign_map.ports):
            if port not in raw:
                continue
            a, w = assign_map.starts[i], assign_map.widths[i]
            n = 1 if w is None else w
            cols = assign_map.idx[a : a + n]
            facs = assign_map.fac[a : a + n]
            value = jnp.asarray(raw[port])
            value = jnp.broadcast_to(
                value[..., None] if w is None else value,
                y_vec.shape[:-1] + (n,),
            )
            if not np.all(facs == 1.0):
                value = value * facs
            for j, c in enumerate(cols):
                assigned[int(c)] = value[..., j]
    return assigned


def _apply_assignments(assign_pre, t, y_vec):
    """Inject each ASSIGNED path's algebraic value into ``y_vec`` (returns a
    new array; JAX-functional). Shared by the RHS and materialization.

    A port's columns in few runs are written by slice updates, whose
    transpose is a slice; a scatter and its scatter-add stay as they are
    on every stage."""
    for proc, read_map, assign_map in assign_pre:
        raw = proc.assign(t, _port_view(y_vec, read_map))
        _reject_undeclared(raw, assign_map, "assign")
        for i, port in enumerate(assign_map.ports):
            if port not in raw:
                continue
            a, w = assign_map.starts[i], assign_map.widths[i]
            n = 1 if w is None else w
            cols = assign_map.idx[a : a + n]
            facs = assign_map.fac[a : a + n]
            value = jnp.asarray(raw[port])
            value = value[..., None] if w is None else value
            if not np.all(facs == 1.0):
                value = value * facs
            value = jnp.broadcast_to(
                value.astype(y_vec.dtype), y_vec.shape[:-1] + (n,)
            )
            runs = _runs_of(cols)
            if len(runs) > SLICE_RUNS_MAX:
                y_vec = y_vec.at[..., cols].set(value)
                continue
            at = 0
            for lo, hi in runs:
                y_vec = jax.lax.dynamic_update_slice_in_dim(
                    y_vec, value[..., at : at + hi - lo], lo, axis=-1
                )
                at += hi - lo
    return y_vec


def _columns_read(pre, n_slots: int) -> set[int]:
    """Store columns the derivative pass reads, found by tracing each
    process once on an abstract state. A wired port the derivative never
    touches — a process's own algebraic outputs, typically — is not a read.
    A derivative the probe cannot trace is taken to read every wired port.
    """
    needed: set[int] = set()
    spec = jax.ShapeDtypeStruct((n_slots,), jnp.result_type(1.0))
    for proc, read_map, _ in pre:
        holder: dict = {}

        def probe(y, proc=proc, read_map=read_map, holder=holder):
            holder["view"] = view = _RecordingView(_port_view(y, read_map))
            return proc.derivative(0.0, view)

        try:
            jax.eval_shape(probe, spec)
            view = holder["view"]
            ports = None if view.everything else view.read
        except Exception as exc:  # noqa: BLE001 - the real trace reports it
            log.debug("read probe of %s failed (%s); keeping all", proc, exc)
            ports = None
        for i, port in enumerate(read_map.ports):
            if ports is not None and port not in ports:
                continue
            a, w = read_map.starts[i], read_map.widths[i]
            b = a + (1 if w is None else w)
            needed.update(int(c) for c in read_map.idx[a:b])
    return needed


def _check_assignments(assign_pre, n_slots: int) -> None:
    """Every assignment names only declared ports — checked once at build,
    on an abstract state, because an assignment nothing reads never runs
    inside the RHS and would otherwise fail only when the trajectory is
    materialized."""
    spec = jax.ShapeDtypeStruct((n_slots,), jnp.result_type(1.0))
    for proc, read_map, assign_map in assign_pre:
        raw = jax.eval_shape(
            lambda y, p=proc, r=read_map: p.assign(0.0, _port_view(y, r)),
            spec,
        )
        _reject_undeclared(raw, assign_map, "assign")


def _assignments_read_by(assign_pre, pre, n_slots: int):
    """The dependency-ordered subset of ``assign_pre`` whose values reach
    the derivative pass, directly or through another assignment.

    The rest are not integrated and nothing in the loop reads them: they
    belong to the saved trajectory (:meth:`Composite.materialize_assigned`),
    not to every RHS call. An SBML member recomputes its own assignment
    rules inside its program, so on its own it keeps none of them here.
    """
    needed = _columns_read(pre, n_slots)
    keep = []
    for entry in reversed(assign_pre):  # consumers before producers
        _, read_map, assign_map = entry
        if needed.intersection(int(c) for c in assign_map.idx):
            keep.append(entry)
            needed.update(int(c) for c in read_map.idx)
    keep.reverse()
    return keep


#: Which assignments each structure's RHS keeps, by structural key; one
#: entry per structure, oldest dropped past the cap.
_ASSIGNMENT_PLANS: dict = {}
ASSIGNMENT_PLAN_MEMORY = 256


class _FlatRHS(eqx.Module):
    """Flat-state RHS as a pytree rather than a closure.

    A closure inside ``ODETerm`` is a static leaf, so a fresh one per
    :meth:`Composite.build_rhs` hashes differently and every solve misses the
    JIT cache. As a Module, repeated builds share a treedef.
    """

    procs: tuple
    assign_procs: tuple
    read_maps: tuple = eqx.field(static=True, default=())
    write_maps: tuple = eqx.field(static=True, default=())
    assign_read_maps: tuple = eqx.field(static=True, default=())
    assign_write_maps: tuple = eqx.field(static=True, default=())

    def __call__(self, t, y_vec, args=None):
        # Assignments run first so the derivative pass reads fresh algebraic
        # values; they are not integrated, so a saved trajectory needs
        # Composite.materialize_assigned to see them.
        assigned = _assigned_values(
            zip(
                self.assign_procs,
                self.assign_read_maps,
                self.assign_write_maps,
            ),
            t,
            y_vec,
        )
        # Every process's contribution goes into one scatter. A scatter per
        # process costs four primitives each, so the graph grew with the
        # composition axis -- the axis the framework exists for -- while
        # block ports had already flattened the port axis.
        pieces, col_runs, fac_runs, scalar_only = [], [], [], True
        # A process that ignores its state returns a scalar; under a batched
        # y_vec it still owes one value per member.
        lead = y_vec.shape[:-1]
        for proc, read_map, write_map in zip(
            self.procs, self.read_maps, self.write_maps
        ):
            raw = proc.derivative(t, _port_view(y_vec, read_map, assigned))
            _reject_undeclared(raw, write_map, "derivative")
            for i, port in enumerate(write_map.ports):
                if port not in raw:
                    continue
                a, w = write_map.starts[i], write_map.widths[i]
                b = a + (1 if w is None else w)
                shape = lead if w is None else lead + (w,)
                pieces.append(jnp.broadcast_to(jnp.asarray(raw[port]), shape))
                col_runs.append(write_map.idx[a:b])
                fac_runs.append(write_map.fac[a:b])
                scalar_only &= w is None
        if not pieces:
            return jnp.zeros_like(y_vec)
        return _assemble(y_vec, pieces, col_runs, fac_runs, lead, scalar_only)


def _assemble(y_vec, pieces, col_runs, fac_runs, lead, scalar_only):
    """The derivative vector from every port's contribution and the columns
    it writes.

    When each column has one writer, the contributions are laid out in
    column order by static slices — zeros where nothing writes — and one
    concatenate. A column with several writers sums them in one scatter-add
    over every contribution, since EVOLVED is additive; that is the form
    XLA cannot turn into slices, so it is kept to the composites that need
    it.
    """
    n = y_vec.shape[-1]
    cols = np.concatenate(col_runs)
    if len(np.unique(cols)) != len(cols):
        facs = np.concatenate(fac_runs)
        # One stack beats an expand-dims per port; a block already carries
        # the axis, so a composite with any block concatenates instead.
        if scalar_only:
            vals = jnp.stack(pieces, axis=-1)
        else:
            vals = jnp.concatenate(
                [q[..., None] if q.ndim == len(lead) else q for q in pieces],
                axis=-1,
            )
        return jnp.zeros_like(y_vec).at[..., cols].add(vals * facs)
    segments = []
    for piece, run, fac in zip(pieces, col_runs, fac_runs):
        block = piece[..., None] if piece.ndim == len(lead) else piece
        if not np.all(fac == 1.0):
            block = block * fac
        at = 0
        for lo, hi in _runs_of(run):
            segments.append((lo, hi, block[..., at : at + hi - lo]))
            at += hi - lo
    segments.sort(key=lambda s: s[0])
    parts, at = [], 0
    for lo, hi, block in segments:
        if lo > at:
            parts.append(jnp.zeros(lead + (lo - at,), y_vec.dtype))
        parts.append(block.astype(y_vec.dtype))
        at = hi
    if at < n:
        parts.append(jnp.zeros(lead + (n - at,), y_vec.dtype))
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)


def _broadcast_values(state: dict) -> dict:
    """``state`` with every value on one shape, so a ``(batch,)`` entry
    makes the whole start a population."""
    shapes = {np.shape(v) for v in state.values()}
    if len(shapes) <= 1:
        return state
    if is_traced(*state.values()):
        return dict(zip(state, jnp.broadcast_arrays(*state.values())))
    shape = np.broadcast_shapes(*shapes)
    return {k: np.broadcast_to(np.asarray(v), shape) for k, v in state.items()}


def _compose_events(processes: dict, topology: dict) -> tuple[dict, dict]:
    """Expand any member process's imported events into EVENT processes.

    A model's events are its mechanism — a dose delivered at a time, a switch
    latching on a threshold — so this is the default rather than a second call
    the caller has to remember. Forgetting it produced a composite that ran the
    model with its input route removed and returned smooth, bounded,
    tolerance-insensitive numbers that every existing screen passed.

    To drop a model's events, say so at the call site with
    ``proc.without_events()``.
    """
    if not any(getattr(p, "_events", ()) for p in processes.values()):
        return processes, topology

    from hallsim.sbml_events import expand_events

    out_procs = dict(processes)
    out_topo = {name: dict(row) for name, row in topology.items()}
    for name, proc in processes.items():
        if not getattr(proc, "_events", ()):
            continue
        extra_procs, extra_topo = expand_events(
            proc, name=name, wiring=topology.get(name)
        )
        for key, value in extra_procs.items():
            if key != name and key in out_procs:
                raise ValueError(
                    f"event process {key!r} from {name!r} collides with an "
                    f"existing process of that name; rename one"
                )
            out_procs[key] = value
        for key, row in extra_topo.items():
            # The owner's row carries only the promoted-parameter ports, which
            # are namespaced (__par_*) and so cannot shadow the caller's wiring.
            out_topo[key] = {**out_topo.get(key, {}), **row}
    return out_procs, out_topo


def _unfreeze_coupled_sinks(processes: dict, topology: dict) -> dict:
    """Restore integration of any frozen inert sink another process reads.

    Import freezes species a model writes and never reads back, so an unbounded
    "total degraded" counter cannot wreck the state scaling. A model's terminal
    product is indistinguishable from one by that test, so the heuristic zeroes
    exactly the species a source model exists to export. Wiring one to
    another process's port is unambiguous evidence it is an output, so the
    freeze is lifted here rather than at every call site.
    """
    owners = {
        name: proc
        for name, proc in processes.items()
        if getattr(proc, "_frozen_indices", ())
        and hasattr(proc, "with_unfrozen")
    }
    if not owners:
        return processes

    def paths_of(name, proc, port):
        entry = topology.get(name, {}).get(port)
        if entry is not None:
            return as_paths(entry)
        return as_paths(_auto_paths(name, port, proc.ports_schema()[port]))

    read_by = {}
    for name, proc in processes.items():
        schema = proc.ports_schema()
        row = {p: paths_of(name, proc, p) for p in schema}
        reads, _ = read_write_paths(schema, row)
        for path in reads:
            read_by.setdefault(path, set()).add(name)

    out = dict(processes)
    for name, proc in owners.items():
        exported = [
            proc._species_names[i]
            for i in proc._frozen_indices
            if read_by.get(
                paths_of(name, proc, proc._species_names[i])[0], set()
            )
            - {name}
        ]
        if exported:
            log.warning(
                "%s: %s were frozen as inert sinks but are read by another "
                "process; un-freezing them so the coupling carries a value "
                "instead of a constant.",
                name,
                exported,
            )
            out[name] = proc.with_unfrozen(*exported)
    return out


class Composite(eqx.Module):
    """A wired bundle of Processes sharing a flat state store.

    Parameters
    ----------
    processes:
        ``{name: Process | Composite}``. A nested Composite is flattened in
        place — sub-processes renamed ``<outer_key>.<sub_name>``, store paths
        prefixed ``<outer_key>/`` — which is how published composites merge.
    topology:
        ``{name: {port_name: store_path}}`` for top-level Processes;
        sub-composites bring their own. Two processes writing one path
        contribute additively (EVOLVED) or exclusively (EXCLUSIVE).
    rewire:
        ``{old_path: new_path}`` applied after flattening, to declare that two
        merged models' states are the same quantity — e.g.
        ``{"dp14/mTORC1_pS2448": "eriq/mTOR_activity"}``.
    """

    processes: dict[str, Process]
    topology: dict[str, dict[str, str]]
    initial: jnp.ndarray
    #: Parameter addresses whose value carries a leading member axis; a
    #: batched run maps them through the batch lane with the state. See
    #: :meth:`with_member_params`.
    member_params: tuple[str, ...] = eqx.field(static=True, default=())
    #: The store paths in flat-state order, fixed by the wiring.
    _store_order: tuple[str, ...] = eqx.field(static=True, default=())

    def __init__(
        self,
        processes: dict[str, Process | Composite],
        topology: dict[str, dict[str, str]] | None = None,
        *,
        rewire: dict[str, str] | None = None,
        initial: dict[str, float] | None = None,
        validate: bool = True,
        semantic_validation: bool | dict = True,
    ) -> None:
        flat_processes, flat_topology, sub_initial = _flatten_subcomposites(
            processes, topology or {}
        )
        flat_processes, flat_topology = _compose_events(
            flat_processes, flat_topology
        )
        flat_processes = _unfreeze_coupled_sinks(flat_processes, flat_topology)
        if rewire:
            flat_topology = {
                proc_name: {
                    port: tuple(rewire.get(q, q) for q in as_paths(entry))
                    for port, entry in topo.items()
                }
                for proc_name, topo in flat_topology.items()
            }
            # A nested start follows its path. Where a redirected start lands
            # on a path that declares its own, the path's own stands.
            kept = {q: v for q, v in sub_initial.items() if q not in rewire}
            dropped = []
            for q, v in sub_initial.items():
                if q in rewire:
                    stands = kept.setdefault(rewire[q], v)
                    if rewire[q] not in (initial or {}) and not _same_default(
                        stands, v
                    ):
                        dropped.append((q, v, rewire[q], stands))
            if dropped:
                log.warning(
                    "%d merged path(s) start from the value of the path "
                    "they were merged onto, and their own differs. Declare "
                    "the start with initial={path: value} where the kept "
                    "one is not the one meant:\n%s",
                    len(dropped),
                    "\n".join(
                        f"  {onto} starts at {np.asarray(stands)}; "
                        f"{q} had {np.asarray(v)}"
                        for q, v, onto, stands in dropped
                    ),
                )
            sub_initial = kept
        # Name-sorted at construction, not at each consumer. JAX sorts dict
        # keys whenever it flattens a pytree, so an unsorted `processes` makes
        # a composite iterate differently before and after any jit / vmap /
        # tree_at round-trip. Order is semantic wherever the Scheduler applies
        # deltas in sequence (EVENT and DISCRETE dispatch), and guarding that
        # per call site is how the same defect reached `build_initial_store`
        # and then EVENT ordering. Sorting here makes it unreachable:
        # sorted order is exactly what survives the round-trip.
        self.processes = {n: flat_processes[n] for n in sorted(flat_processes)}
        self.topology = {
            proc_name: {port: as_paths(entry) for port, entry in topo.items()}
            for proc_name, topo in flat_topology.items()
        }
        flat_topology = self.topology
        self._store_order = tuple(
            sorted(
                {
                    path
                    for proc_topo in flat_topology.values()
                    for entry in proc_topo.values()
                    for path in entry
                },
                key=lambda p: (_natural_key(p), p),
            )
        )
        # A sub-composite's own initial= carries its namespace prefix; an
        # explicit initial= on this composite is the caller's last word.
        declared = {**sub_initial, **dict(initial or {})}
        if validate:
            errors = validate_topology(flat_processes, flat_topology)
            if errors:
                raise ValueError(
                    "Topology validation failed:\n"
                    + "\n".join(f"  - {e}" for e in errors)
                )
        # `is not False`, not truthiness: `{}` is the documented dict form
        # with no overrides, and reads as "defaults", so treating it as falsy
        # turned the whole layer off in the one call that looks like it asked
        # for it. Only False and None opt out.
        if (
            semantic_validation is not False
            and semantic_validation is not None
        ):
            from hallsim.validation import CompositeValidator

            if isinstance(semantic_validation, dict):
                validator = CompositeValidator(**semantic_validation)
            else:
                validator = CompositeValidator()
            report = validator.validate(flat_processes, flat_topology)
            if report.errors:
                raise ValueError(f"Semantic validation failed:\n{report}")
            if report.warnings:
                log.warning("Semantic validation warnings:\n%s", report)
        self._warn_undriven_param_inputs(flat_processes, flat_topology)
        self.initial = self._resolve_start(declared)
        self.member_params = ()

    @staticmethod
    def _warn_undriven_param_inputs(processes, topology) -> None:
        """A promoted constant whose port nothing writes holds its port
        default all run, substituting one value for the deposit's. Neither
        choice of default is safe, so say which ones are unwired."""
        written = {
            path
            for name, proc in processes.items()
            for port, spec in proc.ports_schema().items()
            if spec.role is not PortRole.INPUT
            for path in as_paths(
                topology.get(name, {}).get(port, f"{name}/{port}")
            )
        }
        loose = [
            f"{name}.{d.param_name} (port {d.input_port!r})"
            for name, proc in processes.items()
            for d in getattr(proc, "_param_drivers", ())
            if not (
                set(
                    as_paths(
                        topology.get(name, {}).get(
                            d.input_port, f"{name}/{d.input_port}"
                        )
                    )
                )
                & written
            )
        ]
        if loose:
            log.warning(
                "no process writes the driver port for %s - each holds its "
                "port default for the whole run, which is the deposit's "
                "published value and not a resting condition.",
                ", ".join(sorted(loose)),
            )

    # -----------------------------------------------------------------
    # State flattening: dict ↔ array
    # -----------------------------------------------------------------

    def store_keys(self) -> list[str]:
        """All store paths, in flat-state order. Natural-sorted, so
        ``net/node2`` precedes ``net/node10``.

        The path itself breaks ties: zero-padded spellings of one number
        (``node2``, ``node02``) share a natural key, and the source is a set,
        so without a total order the column layout varies between processes
        and an externally-saved state vector reloads permuted.

        The order is the wiring's, sorted once when the composite is built.
        """
        return list(self._store_order)

    def store_index(self) -> dict[str, int]:
        """Store path → its column in the flat state vector. Align any
        externally-built node-indexed array through this, not by re-deriving
        the order."""
        return {k: i for i, k in enumerate(self._store_order)}

    def port_columns(self, process: str, port: str) -> np.ndarray:
        """The flat-state columns ``port`` of ``process`` is bound to, in the
        order the topology lists its paths: one column for a plain port, one
        per element for a block port.

        ``result.ys[..., composite.port_columns("tissue", "V")]`` is a block's
        trajectory with its elements on the last axis, in element order. The
        same columns address :meth:`initial_state_vec` and any array laid out
        on :meth:`store_keys`.
        """
        if process not in self.topology:
            raise KeyError(
                f"no process named {process!r}; this composite has "
                f"{sorted(self.topology)}"
            )
        wired = self.topology[process]
        if port not in wired:
            raise KeyError(
                f"process {process!r} has no port {port!r}; its ports are "
                f"{sorted(wired)}"
            )
        index = self.store_index()
        return np.array([index[p] for p in wired[port]], dtype=np.int32)

    def flatten(
        self,
        state: dict[str, jnp.ndarray],
        keys: list[str] | None = None,
    ) -> jnp.ndarray:
        """State dict → ``(..., n_vars)`` array in sorted key order.

        Stacking on the *last* axis means scalars give ``(n_vars,)`` and
        ``(batch,)`` values give ``(batch, n_vars)`` with no code change —
        which is why ``Scheduler.run`` takes batched y0 without a vmap path.
        ``keys`` defaults to :meth:`store_keys`.
        """
        if keys is None:
            keys = self.store_keys()
        vals = [state[k] for k in keys]
        # One XLA operand per store path: the compile is superquadratic in the
        # path count, and composites here are large and generated. Outside a
        # trace the same array assembles in numpy without entering XLA at all
        # — measured at 2 000 paths, 59.6 ms → 1.56 ms for plain floats and
        # 32.7 ms → 4.73 ms for values already on device.
        if vals and not is_traced(*vals):
            return jnp.asarray(np.stack([np.asarray(v) for v in vals], -1))
        return jnp.stack([jnp.asarray(v) for v in vals], axis=-1)

    def initial_state_vec(self, keys: list[str] | None = None) -> jnp.ndarray:
        """The starting state as ``(n_vars,)``, or ``(batch, n_vars)`` for a
        population, in :meth:`store_keys` order or in ``keys``.

        This is the composite's start, the one every run, screen and fit
        begins from; :meth:`with_initial` changes it.
        """
        if keys is None or list(keys) == self.store_keys():
            return self.initial
        idx = self.store_index()
        return self.initial[..., jnp.asarray([idx[k] for k in keys])]

    def _resolve_start(self, declared: dict) -> jnp.ndarray:
        """Port defaults under ``declared``, as one flat array; ``(batch,)``
        values broadcast every other path to the population."""
        state = build_initial_store(
            self.processes, self.topology, dict(declared)
        )
        return self.flatten(_broadcast_values(state))

    def _check_paths(self, paths) -> None:
        known = self.store_paths()
        unknown = sorted(p for p in paths if p not in known)
        if unknown:
            sample = sorted(known)[:8]
            raise KeyError(
                f"no store path named {unknown!r} in this composite, so "
                "setting it would change nothing and every arm would start "
                f"identically. It has {len(known)} paths, e.g. {sample}. "
                "Paths are '<process-or-namespace>/<species>'; "
                "`store_keys()` lists them all."
            )

    def unflatten(
        self,
        vec: jnp.ndarray,
        keys: list[str] | None = None,
    ) -> dict[str, jnp.ndarray]:
        """Inverse of :meth:`flatten`: ``(..., n_vars)`` → state dict, so
        ``(n_vars,)`` gives scalars and ``(batch, n_vars)`` gives ``(batch,)``
        arrays. ``keys`` must match the order used in ``flatten``.
        """
        if keys is None:
            keys = self.store_keys()
        return {k: vec[..., i] for i, k in enumerate(keys)}

    # -----------------------------------------------------------------
    # Build the combined ODE right-hand side
    # -----------------------------------------------------------------

    def _assignment_pre(self, proc_names, keys, key_to_idx, canon):
        """Dependency-ordered ``(proc, read_pairs, assign_pairs)`` for the
        ASSIGNED (algebraic) ports of ``proc_names`` — the assignment-rule pass
        shared by :meth:`build_rhs` and :meth:`materialize_assigned`."""
        assign_procs = []
        for proc_name in proc_names:
            proc = self.processes[proc_name]
            proc_topo = self.topology[proc_name]
            schema = proc.ports_schema()
            read_pairs = _as_port_map(
                _read_entry(
                    port, entry, schema[port], canon, key_to_idx, proc_name
                )
                for port, entry in proc_topo.items()
            )
            assign_pairs = _as_port_map(
                (
                    _write_entry(
                        port, proc_topo[port], p, canon, key_to_idx, proc_name
                    )
                    for port, p in schema.items()
                    if p.role == PortRole.ASSIGNED
                ),
                owner=proc_name,
            )
            if assign_pairs.ports:
                assign_procs.append((proc, read_pairs, assign_pairs))
        # Dependency-order so an assignment reading a path another assigns runs
        # after it (SBML/DAE assignment-rule semantics).
        return _order_assignments(assign_procs)

    _apply_assignments = staticmethod(_apply_assignments)

    def assignment_pass(self, proc_names: list[str] | None = None):
        """The complete assignment-rule pass: dependency-ordered
        ``(proc, read_map, assign_map)`` for every ASSIGNED port of
        ``proc_names`` (default: every CONTINUOUS process), checked for
        duplicate writers. Apply it with :meth:`_apply_assignments` to put
        every algebraic value into a flat state.

        :meth:`build_rhs` keeps only the assignments a derivative reads;
        a reader outside the derivative — a stochastic member, a saved
        trajectory — needs this one, or it reads a slot the pruned pass
        never fills."""
        if proc_names is None:
            proc_names = list(self.continuous_processes().keys())
        keys = self.store_keys()
        key_to_idx = {k: i for i, k in enumerate(keys)}
        canon = canonical_units(self.processes, self.topology)
        assign_pre = self._assignment_pre(proc_names, keys, key_to_idx, canon)
        _check_assignments(assign_pre, len(keys))
        return tuple(assign_pre)

    def materialize_assigned(self, ts, ys, proc_names=None):
        """Overwrite the ASSIGNED (algebraic) columns of a saved trajectory
        ``ys`` with their true values, recomputed from each saved state.

        Algebraic paths are injected only transiently inside the RHS (they are
        not integrated), so a raw solve buffer would hold their stale *initial*
        value. :meth:`hallsim.scheduler.Scheduler.run` applies this before
        returning, so every SchedulerResult is already self-consistent.
        ``ys`` follows the :class:`hallsim.scheduler.SchedulerResult` layout
        ``(n_time, ..., n_vars)`` (time on axis 0, optional batch dims in the
        middle, vars trailing) and is materialized batch-aware. Returns the same
        shape. No-op when the composite has no ASSIGNED paths."""
        import jax

        assign_pre = self.assignment_pass(proc_names)
        if not assign_pre:
            return ys
        # vmap over TIME (axis 0, per SchedulerResult); _apply_assignments
        # indexes vars on the trailing axis so any batch dims ride through.
        return jax.vmap(
            lambda t, y: self._apply_assignments(assign_pre, t, y),
            in_axes=(0, 0),
            out_axes=0,
        )(jnp.asarray(ts), ys)

    def build_rhs(self, proc_names: list[str] | None = None):
        """Flat ``f(t, y_vec, args=None) -> dy_vec`` over a 1-D array indexed
        by :meth:`store_keys`, plus that key list.

        Index maps are precomputed here, so each process contributes via one
        batched ``.at[idxs].add(vals)`` scatter. ``proc_names`` selects a
        subset for operator splitting (the Scheduler does this per group);
        unnamed processes contribute zero, and ``keys`` is always the full
        layout, so one flat state vector serves every group's solve.
        """
        if proc_names is None:
            proc_names = list(self.continuous_processes().keys())

        keys = self.store_keys()
        key_to_idx = {k: i for i, k in enumerate(keys)}

        # Canonical unit per store path, taken over the whole composite so it
        # agrees across splitting groups and with the seeded initial state.
        canon = canonical_units(self.processes, self.topology)

        # Reads carry a canonical→port factor, writes port→canonical; 1.0
        # unless the units differ, so writers with compatible-but-different
        # units still sum correctly.
        pre = []  # derivative contributors: (proc, read_pairs, write_pairs)
        for proc_name in proc_names:
            proc = self.processes[proc_name]
            proc_topo = self.topology[proc_name]
            schema = proc.ports_schema()
            read_pairs = _as_port_map(
                _read_entry(
                    port, entry, schema[port], canon, key_to_idx, proc_name
                )
                for port, entry in proc_topo.items()
            )
            write_pairs = _as_port_map(
                (
                    _write_entry(
                        port, proc_topo[port], p, canon, key_to_idx, proc_name
                    )
                    for port, p in schema.items()
                    if p.role in (PortRole.EVOLVED, PortRole.EXCLUSIVE)
                ),
                owner=proc_name,
            )
            if write_pairs.ports:
                pre.append((proc, read_pairs, write_pairs))
        # Every assigning process is a candidate, not just this group's: an
        # algebraic value is a function of the shared state, so a group that
        # reads one assigned elsewhere must recompute it here. Restricted to
        # the group, the read falls through to the path's persisted slot,
        # which no integration ever writes, and the reader silently gets the
        # port default. `_assignments_read_by` then keeps only what this
        # group's derivatives actually reach, so the pruned cost is unchanged.
        assign_pre = self._assignment_pre(
            list(self.continuous_processes().keys()), keys, key_to_idx, canon
        )
        if assign_pre:
            assign_pre = self._assignments_for_rhs(
                assign_pre, pre, len(keys), tuple(proc_names)
            )

        return (
            _FlatRHS(
                procs=tuple(p for p, _, _ in pre),
                read_maps=tuple(r for _, r, _ in pre),
                write_maps=tuple(w for _, _, w in pre),
                assign_procs=tuple(p for p, _, _ in assign_pre),
                assign_read_maps=tuple(r for _, r, _ in assign_pre),
                assign_write_maps=tuple(a for _, _, a in assign_pre),
            ),
            keys,
        )

    def _assignments_for_rhs(self, assign_pre, pre, n_slots, proc_names):
        """``assign_pre`` checked, and pruned to what the derivatives of
        ``pre`` read. Both are found by tracing each process once on an
        abstract state and depend on structure alone, so the finding is
        kept per structure and a rebuild with new parameter values — every
        eager run of a sweep — skips the traces."""
        key = (
            self.structural_fingerprint(),
            jax.tree_util.tree_structure(self.processes),
            proc_names,
        )
        keep = _ASSIGNMENT_PLANS.get(key)
        if keep is None:
            _check_assignments(assign_pre, n_slots)
            kept = _assignments_read_by(assign_pre, pre, n_slots)
            keep = tuple(
                i
                for i, entry in enumerate(assign_pre)
                if any(entry is k for k in kept)
            )
            if len(_ASSIGNMENT_PLANS) >= ASSIGNMENT_PLAN_MEMORY:
                _ASSIGNMENT_PLANS.pop(next(iter(_ASSIGNMENT_PLANS)))
            _ASSIGNMENT_PLANS[key] = keep
        return [assign_pre[i] for i in keep]

    def assigned_paths(self) -> set[str]:
        """Store paths computed by an ASSIGNED port rather than integrated."""
        out: set[str] = set()
        for pname, proc in self.processes.items():
            topo = self.topology[pname]
            for port, p in proc.ports_schema().items():
                if p.role is PortRole.ASSIGNED:
                    out.update(as_paths(topo[port]))
        return out

    def evolved_indices(
        self,
        proc_names: list[str] | None = None,
        keys: list[str] | None = None,
    ) -> jnp.ndarray:
        """Sorted int32 trailing-axis indices these processes write derivatives
        to — the union over their EVOLVED / EXCLUSIVE ports, i.e. the states
        that actually evolve under ``build_rhs(proc_names)``.

        Used to restrict a group's Jacobian to its own dynamics and to scope
        coupling splices. Defaults: every CONTINUOUS process, :meth:`store_keys`.
        """
        return jnp.asarray(self.evolved_columns(proc_names, keys))

    def evolved_columns(
        self,
        proc_names: list[str] | None = None,
        keys: list[str] | None = None,
    ) -> np.ndarray:
        """:meth:`evolved_indices` as a numpy array: a fact about structure,
        concrete inside any trace, which is what decides a static layout."""
        if proc_names is None:
            proc_names = list(self.continuous_processes().keys())
        if keys is None:
            keys = self.store_keys()
        key_to_idx = {k: i for i, k in enumerate(keys)}
        written: set[int] = set()
        for pname in proc_names:
            proc = self.processes[pname]
            proc_topo = self.topology[pname]
            for port, p in proc.ports_schema().items():
                if p.role in (PortRole.EVOLVED, PortRole.EXCLUSIVE):
                    for sp in as_paths(proc_topo[port]):
                        written.add(key_to_idx[sp])
        return np.array(sorted(written), dtype=np.int32)

    def unfed_input_indices(
        self,
        keys: list[str] | None = None,
    ) -> jnp.ndarray:
        """Trailing-axis indices of INPUT paths that no process writes.

        These components hold their port default for the whole run — the
        state a driven component (coupling edge, clamp, param-input) sees
        when nothing drives it. Screening and validation use this to tell
        "undriven here" apart from "has no dynamics".

        Returns
        -------
        ``jnp.ndarray`` of sorted int32 indices.
        """
        if keys is None:
            keys = self.store_keys()
        key_to_idx = {k: i for i, k in enumerate(keys)}
        read: set[str] = set()
        written: set[str] = set()
        for pname, proc in self.processes.items():
            proc_topo = self.topology[pname]
            for port, p in proc.ports_schema().items():
                target = read if p.role == PortRole.INPUT else written
                target.update(as_paths(proc_topo[port]))
        return jnp.array(
            sorted(key_to_idx[p] for p in read - written), dtype=jnp.int32
        )

    def assigned_indices(self, keys: list[str] | None = None) -> jnp.ndarray:
        """Trailing-axis indices of ASSIGNED (algebraic) paths.

        These columns of a saved trajectory are recomputed from the
        integrated state each step, never integrated; a screen that judges
        finiteness should judge the integrated states and read a non-finite
        assigned value as what it is, an undefined quantity (0/0 at t = 0
        is the usual case), not a diverging solve.
        """
        if keys is None:
            keys = self.store_keys()
        key_to_idx = {k: i for i, k in enumerate(keys)}
        assigned: set[str] = set()
        for pname, proc in self.processes.items():
            proc_topo = self.topology[pname]
            for port, p in proc.ports_schema().items():
                if p.role == PortRole.ASSIGNED:
                    assigned.update(as_paths(proc_topo[port]))
        return jnp.array(
            sorted(key_to_idx[p] for p in assigned if p in key_to_idx),
            dtype=jnp.int32,
        )

    # -----------------------------------------------------------------
    # Initial state
    # -----------------------------------------------------------------

    def with_params(self, overrides: dict[str, Any]) -> "Composite":
        """A copy with parameters changed, keyed ``"<process>.<field>"``::

            comp = comp.with_params({"mtor_nfkb.k_act": 0.0})     # ablate
            comp = comp.with_params({"dp14.parameters.kdeg": 2.0})

        The route for an ablation or a sweep outside calibration — a
        bifurcation scan, a robustness probe, a bare :meth:`Scheduler.run`.
        Editing the pytree by hand instead is what
        :meth:`hallsim.calibration.CalibrationProblem.with_overrides` rejects
        for fitted fields, because the next substitution overwrites it and the
        ablation silently does nothing.

        Topology, rewiring and validation settings are untouched; only the
        named fields move.
        """
        import equinox as eqx

        from hallsim.process import split_param_address, write_param

        procs = dict(self.processes)
        for address, value in overrides.items():
            name, field = split_param_address(address, procs)
            procs[name] = write_param(procs[name], field, value)
        return eqx.tree_at(lambda c: c.processes, self, procs)

    def with_initial(self, overrides: dict[str, Any]) -> "Composite":
        """A copy with initial store values changed, keyed by store path::

            comp = comp.with_initial({"kok/Rec": 2982.3})            # set
            comp = comp.with_initial({"kok/Rec": lambda r: 1.5 * r})  # scale

        A value is either the new value outright, or a callable taking the
        path's currently resolved initial value and returning the new one.
        The callable form is how a *relative* change — a gene dosage, a fold
        change on a measured baseline — is written without the caller first
        resolving port defaults by hand, which is the step that otherwise
        leaks :func:`~hallsim.store.build_initial_store` into every script.

        The initial-state analogue of :meth:`with_params`, and the reason to
        prefer it over building ``y0``: it travels *with* the composite, so
        the screen, the calibrator and every ``Scheduler.run`` see the same
        start. A ``y0`` assembled at one call site is visible only there, and
        anything downstream that re-derives the start from the composite
        silently uses the unmodified value.

        **A dosage on an initial amount is not a dosage.** Where a species
        turns over, its synthesis and degradation rates set the steady state,
        so a scaled starting amount decays back to the unscaled one and is
        worth nothing at long times. Scale the synthesis rate with
        :meth:`with_params` for a dosage, and use this method for a genuine
        initial condition.

        A value may be traced, so a starting value can be fitted or
        differentiated through, and a ``(batch,)`` value makes every run of
        the composite a population run. A full ``(n_vars,)`` or
        ``(batch, n_vars)`` array in :meth:`store_keys` order is accepted in
        place of the dict, for continuing from a trajectory's last state.
        """
        if not isinstance(overrides, dict):
            start = jnp.asarray(overrides)
            n = len(self.store_keys())
            if start.shape[-1:] != (n,):
                raise ValueError(
                    f"a start vector needs {n} entries in `store_keys()` "
                    f"order along its last axis; got shape {start.shape}."
                )
            return eqx.tree_at(lambda c: c.initial, self, start)
        self._check_paths(overrides)
        if not overrides:
            return self
        index = self.store_index()
        start = self.initial
        cols = np.array([index[p] for p in overrides], dtype=np.int32)
        values = [
            v(start[..., index[p]]) if callable(v) else v
            for p, v in overrides.items()
        ]
        # Only the named columns are written: a start of any size is one
        # array, and reading it back path by path is one device operation
        # per path.
        xp = jnp if is_traced(*values) else np
        values = [xp.asarray(v) for v in values]
        lead = np.broadcast_shapes(
            start.shape[:-1], *(np.shape(v) for v in values)
        )
        block = xp.stack([xp.broadcast_to(v, lead) for v in values], axis=-1)
        dtype = jnp.result_type(start.dtype, block.dtype)
        start = jnp.broadcast_to(start.astype(dtype), lead + start.shape[-1:])
        return eqx.tree_at(
            lambda c: c.initial,
            self,
            start.at[..., cols].set(jnp.asarray(block, dtype=dtype)),
        )

    def with_member_params(self, overrides: dict[str, Any]) -> "Composite":
        """A copy with per-member parameters, keyed like :meth:`with_params`,
        each value carrying a leading member axis::

            comp = comp.with_member_params({"omm.log_params": rows})  # (n, 3)

        A batched run maps a declared parameter through the batch lane with
        the state, so a member's ``derivative`` sees its own row the way it
        sees its own state — no gather from a panel, nothing carried as a
        state. The start must be batched to the same count. The declaration
        is structural and persists through :meth:`with_params` and
        ``eqx.tree_at``, so a fit substitutes new rows at the same address.
        """
        import copy

        from hallsim.process import split_param_address, write_param

        procs = dict(self.processes)
        for address, value in overrides.items():
            value = jnp.asarray(value)
            if value.ndim == 0:
                raise ValueError(
                    f"{address!r}: a per-member parameter needs a leading "
                    "member axis; got a scalar."
                )
            name, field = split_param_address(address, procs)
            procs[name] = write_param(procs[name], field, value)
        out = eqx.tree_at(lambda c: c.processes, self, procs)
        # A static field is structure, which tree_at cannot move.
        out = copy.copy(out)
        object.__setattr__(
            out,
            "member_params",
            tuple(sorted(set(self.member_params) | set(overrides))),
        )
        out.member_count()
        return out

    def _member_leaves(self, c) -> list:
        from hallsim.process import read_param, split_param_address

        return [
            read_param(c.processes[name], field)
            for name, field in (
                split_param_address(a, c.processes) for a in c.member_params
            )
        ]

    def member_count(self) -> int | None:
        """How many members the declared per-member parameters carry, or
        ``None`` when none is declared."""
        sizes = {int(jnp.shape(v)[0]) for v in self._member_leaves(self)}
        if len(sizes) > 1:
            raise ValueError(
                f"per-member parameters {self.member_params} disagree on the "
                f"member count: {sorted(sizes)}."
            )
        return sizes.pop() if sizes else None

    def member_axes(self):
        """``in_axes`` for a ``vmap`` over members: 0 at every declared
        per-member parameter, ``None`` everywhere else."""
        if not self.member_params:
            return None
        axes = jax.tree_util.tree_map(lambda _: None, self)
        return eqx.tree_at(
            self._member_leaves,
            axes,
            replace=[0] * len(self.member_params),
            is_leaf=lambda x: x is None,
        )

    def member(self, i) -> "Composite":
        """The composite for member ``i`` (an index or a slice): every
        declared per-member parameter at its row(s), the rest untouched."""
        if not self.member_params:
            return self
        return eqx.tree_at(
            self._member_leaves, self, replace_fn=lambda leaf: leaf[i]
        )

    def initial_state(self) -> dict[str, jnp.ndarray]:
        """The starting state as ``{store_path: value}``, with ``(batch,)``
        values for a population."""
        return self.unflatten(self.initial)

    # -----------------------------------------------------------------
    # Introspection
    # -----------------------------------------------------------------

    def store_paths(self) -> set[str]:
        """All store paths referenced by any process via the topology."""
        return set(self._store_order)

    def frozen_paths(self) -> frozenset[str]:
        """Store paths held at their initial value because import froze the
        species as an inert sink (see ``SBMLProcess.with_unfrozen``). A
        trajectory read there is a constant, not a prediction."""
        out: set[str] = set()
        for name, proc in self.processes.items():
            species = getattr(proc, "frozen_species", lambda: [])()
            if not species:
                continue
            schema = proc.ports_schema()
            topo = self.topology.get(name, {})
            for port in species:
                entry = topo.get(port) or _auto_paths(name, port, schema[port])
                out.update(as_paths(entry))
        return frozenset(out)

    def to_sbml(
        self, path: str | None = None, *, model_id: str = "composite"
    ) -> str:
        """The composite as one SBML Level 3 document, written to ``path``
        when given; see :mod:`hallsim.sbml_export` for what it transcribes."""
        from hallsim.sbml_export import composite_to_sbml

        text = composite_to_sbml(self, model_id=model_id)
        if path is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return text

    def metadata(self) -> dict[str, Any]:
        """Aggregate metadata from all processes."""
        return {name: proc.metadata() for name, proc in self.processes.items()}

    def structural_fingerprint(self) -> tuple:
        """Structural identity: store layout, process classes and wiring.

        Everything that decides *which columns a process reads and writes*,
        and nothing that a parameter sweep changes. A cache holding artefacts
        built against one composite -- column indices, a traced core -- must
        key on this, or a second composite of the same width silently reuses
        the first one's.
        """
        return (
            tuple(self.store_keys()),
            tuple(
                (name, type(proc).__module__, type(proc).__qualname__)
                for name, proc in sorted(self.processes.items())
            ),
            tuple(
                (name, port, as_paths(entry))
                for name, proc_topo in sorted(self.topology.items())
                for port, entry in sorted(proc_topo.items())
            ),
            self.member_params,
        )

    # -----------------------------------------------------------------
    # Process kind filtering
    # -----------------------------------------------------------------

    def continuous_processes(self) -> dict[str, Process]:
        """All CONTINUOUS kind processes."""
        return {
            n: p
            for n, p in self.processes.items()
            if p.kind == ProcessKind.CONTINUOUS
            and not getattr(p, "_stochastic_enabled", False)
        }

    def stochastic_processes(self) -> dict[str, Process]:
        """CONTINUOUS processes with an explicit reaction-channel view."""
        return {
            n: p
            for n, p in self.processes.items()
            if p.kind == ProcessKind.CONTINUOUS
            and getattr(p, "_stochastic_enabled", False)
        }

    def _kind(self, kind: ProcessKind) -> dict[str, Process]:
        """Processes of one kind, **name-sorted**.

        Sorted rather than in insertion order for the same reason
        :func:`~hallsim.store.build_initial_store` tie-breaks by name: JAX
        sorts dict keys when it flattens a pytree, so ``processes`` comes back
        sorted from any ``jax.jit`` / ``vmap`` / ``eqx.tree_at`` round-trip of
        the owning Composite. The Scheduler fires these in iteration order and
        applies each delta immediately, so a later process sees the state an
        earlier one wrote — meaning insertion order would make a solo run and a
        round-tripped run fire interacting events in different orders and reach
        different states.
        """
        return {
            n: self.processes[n]
            for n in sorted(self.processes)
            if self.processes[n].kind is kind
        }

    def discrete_processes(self) -> dict[str, Process]:
        """All DISCRETE kind processes, name-sorted (see :meth:`_kind`)."""
        return self._kind(ProcessKind.DISCRETE)

    def event_processes(self) -> dict[str, Process]:
        """All EVENT kind processes, name-sorted (see :meth:`_kind`)."""
        return self._kind(ProcessKind.EVENT)

    # -----------------------------------------------------------------
    # Timescale auto-grouping
    # -----------------------------------------------------------------

    def auto_groups(self, max_ratio: float = 100.0) -> dict[str, list[str]]:
        """Partition continuous processes into timescale groups.

        Processes within ``max_ratio`` of each other share a group.
        Processes without a declared timescale go into a default group.

        Returns
        -------
        ``{group_name: [proc_name, ...]}``
        """
        continuous = self.continuous_processes()
        if not continuous:
            return {}

        # Separate declared vs undeclared timescales
        with_ts: list[tuple[str, float]] = []
        without_ts: list[str] = []
        for name, proc in continuous.items():
            if proc.timescale is not None:
                with_ts.append((name, proc.timescale))
            else:
                without_ts.append(name)

        if not with_ts:
            # All undeclared → single group
            return {"default": list(continuous.keys())}

        # Sort by timescale and cluster
        with_ts.sort(key=lambda x: x[1])
        groups: dict[str, list[str]] = {}
        group_idx = 0
        current_group: list[str] = [with_ts[0][0]]
        current_min_ts = with_ts[0][1]

        for name, ts in with_ts[1:]:
            if ts / current_min_ts <= max_ratio:
                current_group.append(name)
            else:
                groups[f"group_{group_idx}"] = current_group
                group_idx += 1
                current_group = [name]
                current_min_ts = ts

        groups[f"group_{group_idx}"] = current_group

        if without_ts:
            groups = self._attach_untimed(groups, without_ts)

        ordered = self._order_by_coupling(groups)
        self._warn_cyclic_groups(ordered)
        return ordered

    def _attach_untimed(
        self, groups: dict[str, list[str]], untimed: list[str]
    ) -> dict[str, list[str]]:
        """Place each process without a timescale in the group of a process
        that reads what it writes, failing that one whose output it reads,
        failing that a group of its own. A coupling edge then solves inside
        the window of the model it drives rather than across a split from
        it, where a Lie step the length of the run would freeze the model.
        """
        rw = {
            name: read_write_paths(
                self.processes[name].ports_schema(),
                self.topology.get(name, {}),
            )
            for name in self.continuous_processes()
        }
        group_of = {p: g for g, procs in groups.items() for p in procs}
        alone: list[str] = []
        for name in untimed:
            reads, writes = rw[name]
            consumers = [g for p, g in group_of.items() if rw[p][0] & writes]
            sources = [g for p, g in group_of.items() if rw[p][1] & reads]
            home = (consumers or sources or [None])[0]
            if home is None:
                alone.append(name)
            else:
                groups[home].append(name)
                group_of[name] = home
        if alone:
            groups["default"] = alone
        return groups

    def _group_drivers(
        self, groups: dict[str, list[str]]
    ) -> dict[str, set[str]]:
        """``{group: {groups that write something it reads}}``."""
        names = list(groups)
        known = set(self.store_keys())
        writes, reads = {}, {}
        for gname, procs in groups.items():
            w, r = set(), set()
            for pname in procs:
                topo_p = self.topology.get(pname, {})
                schema = self.processes[pname].ports_schema()
                for port, entry in topo_p.items():
                    for path in as_paths(entry):
                        if path not in known:
                            raise KeyError(
                                f"{pname}.{port} wired to unknown path "
                                f"{path!r}"
                            )
                p_reads, p_writes = read_write_paths(schema, topo_p)
                r |= p_reads
                w |= p_writes
            writes[gname], reads[gname] = w, r
        return {
            g: {
                other
                for other in names
                if other != g and writes[other] & reads[g]
            }
            for g in names
        }

    def cyclic_group_sets(
        self, groups: dict[str, list[str]] | None = None
    ) -> list[list[str]]:
        """Group sets a coupling cycle runs through — the splits where Lie or
        Strang cuts a feedback loop, so one direction always reads a
        macro-step-stale value and accuracy is governed by ``macro_dt``
        rather than by the integrator.
        """
        groups = self.auto_groups() if groups is None else groups
        if len(groups) < 2:
            return []
        import networkx as nx

        g = nx.DiGraph()
        g.add_nodes_from(groups)
        for name, srcs in self._group_drivers(groups).items():
            for src in srcs:
                g.add_edge(src, name)
        order = list(groups)
        return [
            sorted(scc, key=order.index)
            for scc in nx.strongly_connected_components(g)
            if len(scc) > 1
        ]

    def _warn_cyclic_groups(self, groups: dict[str, list[str]]) -> None:
        # Called per solve, per arm, per fit step; the condition is a
        # property of the wiring, so say it once per grouping.
        for members in self.cyclic_group_sets(groups):
            key = (self.structural_fingerprint(), tuple(members))
            if key in _CYCLIC_WARNED:
                continue
            _CYCLIC_WARNED.add(key)
            log.warning(
                "auto_groups: a coupling cycle runs through groups %s, so "
                "splitting cuts the feedback loop: one direction always reads "
                "a stale value and the error is set by macro_dt, not by the "
                "integrator. Size macro_dt accordingly, or pass groups={...} "
                "to keep the cycle in one group.",
                members,
            )

    def _order_by_coupling(
        self, groups: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        """Reorder groups so a group runs after the groups that drive it.

        Timescale decides which processes share a solver; the cross-group
        edges decide execution order. A driven group placed first reads its
        driver's previous-step value, and interpolated coupling cannot apply
        to an edge whose source has not run yet. Cycles keep timescale order.
        """
        if len(groups) < 2:
            return groups
        names = list(groups)
        drivers = self._group_drivers(groups)
        ordered, placed = [], set()
        while len(ordered) < len(names):
            ready = [
                g for g in names if g not in placed and drivers[g] <= placed
            ]
            if not ready:  # cycle: keep the remaining timescale order
                ready = [g for g in names if g not in placed]
            for g in ready:
                ordered.append(g)
                placed.add(g)
        return {g: groups[g] for g in ordered}

    def hill_gates(self) -> dict:
        """``{process_name: ([source_path, ...], (K, ...))}`` for every
        Hill-gated coupling edge — a process carrying a ``K`` whose INPUT ports
        are wired to store paths.

        Structure only, no solve. A gate placed outside the range its driver
        actually reaches is dead (above) or saturated (below), and both look
        like a weak coupling;
        :meth:`hallsim.calibration.CalibrationProblem.check_hill_gates`
        compares these against the measured operating range.
        """
        import numpy as np

        out: dict = {}
        for name, proc in self.processes.items():
            K = getattr(proc, "K", None)
            if K is None:
                continue
            wiring = self.topology.get(name, {})
            ports = [
                p
                for p, port in proc.ports_schema().items()
                if port.role == PortRole.INPUT and p in wiring
            ]
            if not ports:
                continue
            ks = tuple(float(k) for k in np.atleast_1d(np.asarray(K)))
            sources = [path for p in ports for path in as_paths(wiring[p])]
            out[name] = (sources, ks)
        return out

    def calibration_targets(
        self,
        *,
        include_handle_targets: bool = False,
        registry: dict | None = None,
    ) -> list:
        """Every process's ``calibratable_params()`` with the namespace filled
        in, minus the ``(process, field)`` pairs any hallmark mapping targets.

        Hallmarks are experimenter knobs set through
        ``Condition.handles[name] = severity``, so their targets aren't valid
        Calibrator inputs; everything else in those processes stays
        calibratable. Set ``include_handle_targets`` to keep them.

        Returns :class:`~hallsim.calibration.CalibratableParam` entries — pass
        one through ``FitParam(...)`` to wire it into a
        :class:`~hallsim.calibration.CalibrationProblem`.
        """
        from hallsim.calibration import CalibratableParam

        reg = {} if registry is None else registry

        handle_targets: set[tuple[str, str]] = set()
        for handle in reg.values():
            for mapping in handle.mappings:
                handle_targets.add((mapping.process_name, mapping.param_name))

        out: list = []
        for proc_name, proc in self.processes.items():
            for item in proc.calibratable_params():
                if (
                    not include_handle_targets
                    and (proc_name, item.field) in handle_targets
                ):
                    continue
                out.append(
                    CalibratableParam(
                        process_name=proc_name,
                        field=item.field,
                        default=item.default,
                        clamp=item.clamp,
                        description=item.description,
                    )
                )
        return out


def single_process_composite(process, name: str | None = None) -> Composite:
    """Wrap one Process as a runnable Composite with identity topology.

    Each port maps to its own name (no cross-model wiring), and validation
    is off — a lone process has no cross-model wiring to check, and its
    INPUT ports are unfed by construction, so the graph analyser's
    unfed-input warning is noise here.  The standard way to run or screen a
    single Process on its own; ``name`` defaults to the process's own
    ``_name`` (imported models) or class name.
    """
    name = name or getattr(process, "_name", None) or type(process).__name__
    return Composite(
        processes={name: process},
        topology={},
        validate=False,
        semantic_validation=False,
    )
