"""Semantic validation layer for composable simulations.

Catches unit mismatches, ontology conflicts, feedback loops, coupling
density issues, and potential reaction duplication at composition time —
before the simulation runs.

Four subsystems, orchestrated by :class:`CompositeValidator`:

1. **UnitChecker** — pint-based dimensional analysis across shared store paths.
2. **SemanticChecker** — ontology ID comparison (ChEBI, GO, SBO) for species disambiguation.
3. **RedundancyChecker** — one entity modeled in >1 namespace (ortholog-normalized cross-model duplication).
4. **GraphAnalyzer** — feedback cycle detection, fan-in analysis, coupling density.
5. **CouplingAuditor** — heuristic duplicate-reaction detection via description overlap.

Usage::

    validator = CompositeValidator()
    report = validator.validate(processes, topology)
    assert report.is_valid

Or integrated into Composite::

    composite = Composite(processes, topology, semantic_validation=True)
"""

from __future__ import annotations

import enum
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import pint

from hallsim.process import IDENTITY, Port, PortRole, Process, ProcessKind
from hallsim.store import (
    as_paths,
    ownership_conflict,
    read_write_paths,
    validate_topology,
)

log = logging.getLogger(__name__)

# Shared pint registry — created once, reused everywhere.
_UREG = pint.UnitRegistry()


# ═══════════════════════════════════════════════════════════════════════════
# Result types
# ═══════════════════════════════════════════════════════════════════════════


class Severity(enum.Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class ValidationResult:
    """A single finding from the validation layer."""

    level: Severity
    # "structure", "units", "scheduling", "semantics", "graph", "coupling"
    category: str
    message: str

    def __str__(self) -> str:
        return (
            f"[{self.level.value.upper():7s}] ({self.category}) {self.message}"
        )


@dataclass
class ValidationReport:
    """Aggregated output from all validation subsystems."""

    results: list[ValidationResult] = field(default_factory=list)
    interaction_graph: dict | None = None

    @property
    def errors(self) -> list[ValidationResult]:
        return [r for r in self.results if r.level == Severity.ERROR]

    @property
    def warnings(self) -> list[ValidationResult]:
        return [r for r in self.results if r.level == Severity.WARNING]

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    def summary(self) -> str:
        n_info = sum(1 for r in self.results if r.level == Severity.INFO)
        return (
            f"Validation: {len(self.errors)} error(s), "
            f"{len(self.warnings)} warning(s), {n_info} info"
        )

    def __str__(self) -> str:
        lines = [self.summary(), ""]
        # Errors first, then warnings, then info
        for sev in (Severity.ERROR, Severity.WARNING, Severity.INFO):
            for r in self.results:
                if r.level == sev:
                    lines.append(str(r))
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# Helper: build store-path → port mapping
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class _PortEntry:
    proc_name: str
    port_name: str
    port: Port


def _store_port_map(
    processes: dict[str, Process],
    topology: dict[str, dict[str, str]],
) -> dict[str, list[_PortEntry]]:
    """Group ports by their resolved store path."""
    result: dict[str, list[_PortEntry]] = {}
    for proc_name, proc in processes.items():
        topo = topology.get(proc_name, {})
        for port_name, port in proc.ports_schema().items():
            if port_name not in topo:
                continue
            for path in as_paths(topo[port_name]):
                result.setdefault(path, []).append(
                    _PortEntry(proc_name, port_name, port)
                )
    return result


def _writers(entries: list[_PortEntry]) -> list[_PortEntry]:
    """Entries whose role writes a store path (derivative, delta, or value)."""
    return [
        e
        for e in entries
        if e.port.role
        in (
            PortRole.EVOLVED,
            PortRole.EXCLUSIVE,
            PortRole.LATCHED,
            PortRole.ASSIGNED,
        )
    ]


# ═══════════════════════════════════════════════════════════════════════════
# Subsystem 1: Unit Checker
# ═══════════════════════════════════════════════════════════════════════════


class UnitChecker:
    """Validates unit compatibility across ports wired to the same store path.

    Uses pint for dimensional analysis.

    - ERROR: incompatible dimensionalities (concentration vs count).
    - WARNING: compatible but different units (uM vs nM).
    - WARNING: one or more ports have unspecified units.
    """

    def check(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> list[ValidationResult]:
        results: list[ValidationResult] = []
        spm = _store_port_map(processes, topology)

        for store_path, entries in spm.items():
            writers = _writers(entries)
            if len(writers) < 2:
                continue

            # Parse units
            parsed: list[tuple[_PortEntry, Any]] = []
            unspecified: list[_PortEntry] = []

            for entry in writers:
                unit_str = entry.port.units.strip()
                if not unit_str:
                    # A pure source injects a flux into a path it never
                    # reads: a coupling edge, whose unit is the path's.
                    if not _inherits_identity(entry.port):
                        unspecified.append(entry)
                    continue
                try:
                    parsed.append(
                        (
                            entry,
                            _UREG.Quantity(_UREG.parse_expression(unit_str)),
                        )
                    )
                except (
                    pint.UndefinedUnitError,
                    pint.errors.UndefinedUnitError,
                ):
                    results.append(
                        ValidationResult(
                            Severity.WARNING,
                            "units",
                            f"Cannot parse unit {unit_str!r} on "
                            f"{entry.proc_name}.{entry.port_name} -> {store_path!r}",
                        )
                    )

            # Warn about unspecified units on shared paths
            if unspecified and parsed:
                names = ", ".join(
                    f"{e.proc_name}.{e.port_name}" for e in unspecified
                )
                results.append(
                    ValidationResult(
                        Severity.WARNING,
                        "units",
                        f"Unspecified units at {store_path!r} for: {names}. "
                        f"Cannot verify compatibility with other writers.",
                    )
                )

            # Pairwise comparison of parsed units
            for i, (e1, u1) in enumerate(parsed):
                for e2, u2 in parsed[i + 1 :]:
                    if not u1.is_compatible_with(u2):
                        results.append(
                            ValidationResult(
                                Severity.ERROR,
                                "units",
                                f"Incompatible units at {store_path!r}: "
                                f"{e1.proc_name}.{e1.port_name}={u1.units} vs "
                                f"{e2.proc_name}.{e2.port_name}={u2.units}",
                            )
                        )
                    elif u1 != u2:
                        try:
                            factor = (u1 / u2).to("").magnitude
                        except Exception:
                            factor = "?"
                        results.append(
                            ValidationResult(
                                Severity.INFO,
                                "units",
                                f"Units auto-reconciled at {store_path!r}: "
                                f"{e1.proc_name}.{e1.port_name}={u1.units} vs "
                                f"{e2.proc_name}.{e2.port_name}={u2.units} "
                                f"(compatible; contributions rescaled to the "
                                f"path's canonical unit, factor {factor}).",
                            )
                        )

        return results


# ═══════════════════════════════════════════════════════════════════════════
# Subsystem 2: Semantic Checker
# ═══════════════════════════════════════════════════════════════════════════


def _path_identity(writers: list[_PortEntry]) -> dict[str, str]:
    """Annotation the path's writers agree on, per namespace. Namespaces
    where they disagree are dropped — those are the conflicts the checker
    is there to report."""
    merged: dict[str, str] = {}
    conflicted: set[str] = set()
    for e in writers:
        for ns, value in (e.port.ontology or {}).items():
            if merged.setdefault(ns, value) != value:
                conflicted.add(ns)
    return {ns: v for ns, v in merged.items() if ns not in conflicted}


def _inherits_identity(port: Port) -> bool:
    """A pure source (EVOLVED, ``reads_value=False``) injects flux into a
    path it never reads — a coupling edge. It has no entity of its own to
    conflict with, so it takes the path's identity."""
    return port.role is PortRole.EVOLVED and not port.reads_value


class SemanticChecker:
    """Validates that ports wired to the same store path refer to the same
    biological entity, using ontology annotations.

    - ERROR: conflicting ontology IDs on shared store path.
    - WARNING: partial annotation (one port has ontology, another doesn't).
    - INFO: no annotations on shared path (unverifiable).

    Unannotated pure-source ports inherit the path's agreed annotation
    instead of triggering the partial-annotation warning.
    """

    def check(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> list[ValidationResult]:
        results: list[ValidationResult] = []
        spm = _store_port_map(processes, topology)

        for store_path, entries in spm.items():
            writers = _writers(entries)
            if len(writers) < 2:
                continue

            inherited = _path_identity(writers)
            onts = [
                (
                    e,
                    e.port.ontology
                    or (inherited if _inherits_identity(e.port) else {}),
                )
                for e in writers
            ]

            for i, (e1, ont1) in enumerate(onts):
                for e2, ont2 in onts[i + 1 :]:
                    shared_ns = set(ont1.keys()) & set(ont2.keys())

                    # Conflict: same namespace, different value
                    for ns in shared_ns:
                        if ont1[ns] != ont2[ns]:
                            results.append(
                                ValidationResult(
                                    Severity.ERROR,
                                    "semantics",
                                    f"Semantic conflict at {store_path!r}: "
                                    f"{e1.proc_name}.{e1.port_name} has {ns}={ont1[ns]}, "
                                    f"{e2.proc_name}.{e2.port_name} has {ns}={ont2[ns]}. "
                                    f"These may represent different species.",
                                )
                            )

                    # Beyond same-namespace conflicts (handled above),
                    # characterize what can and cannot be verified.
                    if shared_ns:
                        pass  # a shared namespace was compared above
                    elif ont1 and ont2:
                        # Both annotated in disjoint ID namespaces. Two very
                        # different findings hide here, so separate them by
                        # what the annotations *are*: a protein against a
                        # biological process is not awaiting a cross-walk, it
                        # is one of the two describing the mechanism where the
                        # store path holds the entity. Same kind in different
                        # namespaces is genuinely unverifiable.
                        from hallsim.reporter_wiring import (
                            ObservableKind,
                            classify_ontology,
                        )

                        k1 = classify_ontology(ont1)
                        k2 = classify_ontology(ont2)
                        known = ObservableKind.UNKNOWN not in (k1, k2)
                        if known and k1 is not k2:
                            results.append(
                                ValidationResult(
                                    Severity.WARNING,
                                    "semantics",
                                    f"Annotation kind mismatch at "
                                    f"{store_path!r}: "
                                    f"{e1.proc_name}.{e1.port_name} is a "
                                    f"{k1.value} ({ont1}), "
                                    f"{e2.proc_name}.{e2.port_name} is a "
                                    f"{k2.value} ({ont2}). No cross-walk "
                                    f"relates these - one of them names the "
                                    f"mechanism where the path holds the "
                                    f"entity.",
                                )
                            )
                        else:
                            results.append(
                                ValidationResult(
                                    Severity.INFO,
                                    "semantics",
                                    f"Non-comparable annotations at "
                                    f"{store_path!r}: "
                                    f"{e1.proc_name}.{e1.port_name} has "
                                    f"{ont1}, "
                                    f"{e2.proc_name}.{e2.port_name} has "
                                    f"{ont2} - no shared ID namespace, cannot "
                                    f"verify same entity.",
                                )
                            )
                    elif ont1 or ont2:
                        annotated = e1 if ont1 else e2
                        bare = e2 if ont1 else e1
                        results.append(
                            ValidationResult(
                                Severity.WARNING,
                                "semantics",
                                f"Partial annotation at {store_path!r}: "
                                f"{annotated.proc_name}.{annotated.port_name} has "
                                f"ontology {annotated.port.ontology}, but "
                                f"{bare.proc_name}.{bare.port_name} has none.",
                            )
                        )
                    else:
                        results.append(
                            ValidationResult(
                                Severity.INFO,
                                "semantics",
                                f"No ontology annotations at {store_path!r}: "
                                f"cannot verify semantic compatibility between "
                                f"{e1.proc_name}.{e1.port_name} and "
                                f"{e2.proc_name}.{e2.port_name}.",
                            )
                        )

        return results


# ═══════════════════════════════════════════════════════════════════════════
# Subsystem 3: Cross-model redundancy
# ═══════════════════════════════════════════════════════════════════════════


def _symbol_resolver():
    """Return a ``uniprot_id -> human_symbol_or_None`` resolver.

    Orthologs (mouse vs human UniProt IDs for the same protein) map to a
    common human gene symbol, so entities can be compared across models
    annotated in different species. Degrades to ``None`` (raw-ID fallback)
    when the crosswalk tables are absent, so validation never hard-depends
    on reference data being provisioned.
    """
    try:
        from hallsim.reporter_wiring import _human_symbol
    except Exception:
        return lambda _u: None

    def resolve(uniprot_id: str) -> str | None:
        try:
            symbol, _err = _human_symbol(uniprot_id)
            return symbol
        except Exception:
            return None

    return resolve


def _canonical_entity(ontology: dict[str, str], resolve) -> str | None:
    """Species-agnostic identity for one port's ontology annotation.

    UniProt IDs are ortholog-normalized to a human symbol; ChEBI/GO/SBO
    are already species-agnostic and used as-is.
    """
    if not ontology:
        return None
    if "uniprot" in ontology:
        symbol = resolve(ontology["uniprot"])
        return (
            f"symbol:{symbol}" if symbol else f"uniprot:{ontology['uniprot']}"
        )
    for ns in ("chebi", "go", "sbo"):
        if ns in ontology:
            return f"{ns}:{ontology[ns]}"
    ns = sorted(ontology)[0]
    return f"{ns}:{ontology[ns]}"


class RedundancyChecker:
    """Flags the same biological entity modeled in more than one namespace.

    The store-path-keyed checkers only compare ports wired to the *same*
    path, so a species duplicated across two composed models — each living
    in its own ``<model>/`` namespace and never wired together — is
    invisible to them (the canonical example: IKKβ modeled independently by
    DallePezze 2014 and by an NF-κB module). This checker canonicalizes
    every annotated writer port to an ortholog-normalized identity and
    reports identities that surface under more than one namespace prefix.

    Within-namespace repeats (a protein and the complexes / phospho-forms it
    appears in, all sharing one ``<model>/`` prefix) collapse to a single
    representative and never fire — only genuine cross-model redundancy does.
    Pools already joined by a coupling process (one edge reads pool A and
    writes pool B) are *wired*, not redundant, and are suppressed.

    - WARNING: one entity modeled in ≥2 namespaces (unwired distinct pools).
    """

    def check(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> list[ValidationResult]:
        spm = _store_port_map(processes, topology)
        resolve = _symbol_resolver()
        # canonical entity -> {namespace: representative store path}
        seen: dict[str, dict[str, str]] = {}
        for store_path, entries in spm.items():
            writers = _writers(entries)
            if not writers:
                continue
            namespace = (
                store_path.split("/", 1)[0] if "/" in store_path else ""
            )
            ident = _canonical_entity(writers[0].port.ontology or {}, resolve)
            if ident is None:
                continue
            reps = seen.setdefault(ident, {})
            # Shortest path per namespace = the free species, not a complex.
            if namespace not in reps or len(store_path) < len(reps[namespace]):
                reps[namespace] = store_path

        # Store paths each process touches — a process spanning ≥2 of an
        # entity's pools is the coupling edge that wires them together.
        proc_paths = [
            {
                path
                for port in proc.ports_schema()
                if port in topology.get(pn, {})
                for path in as_paths(topology[pn][port])
            }
            for pn, proc in processes.items()
        ]

        results: list[ValidationResult] = []
        for ident, reps in seen.items():
            if len(reps) < 2:
                continue
            pools = set(reps.values())
            if any(len(pools & touched) >= 2 for touched in proc_paths):
                continue  # a coupling edge already joins these pools
            locs = ", ".join(repr(p) for p in sorted(reps.values()))
            results.append(
                ValidationResult(
                    Severity.WARNING,
                    "redundancy",
                    f"Entity {ident} is modeled in {len(reps)} namespaces "
                    f"({locs}) as unwired, distinct pools. If they are the "
                    f"same physical species, merge them onto one store path "
                    f"(rewire). If compartment-distinct, annotate the "
                    f"compartment to make the separation explicit.",
                )
            )
        return results


# ═══════════════════════════════════════════════════════════════════════════
# Subsystem 4: Interaction Graph Analyzer
# ═══════════════════════════════════════════════════════════════════════════


class GraphAnalyzer:
    """Builds and analyzes the process interaction graph.

    Nodes = processes.  An edge A → B exists when A writes
    (EVOLVED/EXCLUSIVE/LATCHED/ASSIGNED) to a store path that B reads
    (INPUT or EVOLVED).

    Analyses:
    - Feedback cycle detection.
    - Fan-in: how many EVOLVED writers per store path.
    - Coupling density (edges / possible edges).
    - Unfed INPUT ports (no writer at that store path).
    """

    def build_graph(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> nx.DiGraph:
        G = nx.DiGraph()
        for proc_name in processes:
            G.add_node(proc_name)

        # Who writes / reads each store path?
        path_writers: dict[str, list[str]] = {}
        path_readers: dict[str, list[str]] = {}

        for proc_name, proc in processes.items():
            topo = topology.get(proc_name, {})
            reads, writes = read_write_paths(proc.ports_schema(), topo)
            for sp in writes:
                path_writers.setdefault(sp, []).append(proc_name)
            for sp in reads:
                path_readers.setdefault(sp, []).append(proc_name)

        # Edges: writer → reader (skip self-loops)
        all_paths = set(path_writers.keys()) | set(path_readers.keys())
        for sp in all_paths:
            for w in path_writers.get(sp, []):
                for r in path_readers.get(sp, []):
                    if w != r:
                        G.add_edge(w, r, store_path=sp)

        return G

    def analyze(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> list[ValidationResult]:
        results: list[ValidationResult] = []
        G = self.build_graph(processes, topology)

        # 0. A process that reads, through an INPUT port, a path it also
        # writes drives that path with itself: feedback on the path by
        # construction, and a runaway if the flux grows with the value.
        for proc_name, proc in processes.items():
            topo = topology.get(proc_name, {})
            schema = proc.ports_schema()
            read_in = {
                p
                for port, spec in schema.items()
                if spec.role is PortRole.INPUT
                for p in as_paths(topo.get(port, f"{proc_name}/{port}"))
            }
            _, writes = read_write_paths(schema, topo)
            for sp in sorted(read_in & set(writes)):
                results.append(
                    ValidationResult(
                        Severity.WARNING,
                        "graph",
                        f"{proc_name!r} reads {sp!r} through an INPUT port "
                        "and writes it: a flux on a path driven by that "
                        "path is feedback by construction, and runs away "
                        "if the flux grows with the value.",
                    )
                )

        # 1. Feedback, per strongly-connected component. Enumerating simple
        # cycles is exponential in coupling density; an SCC is O(V+E).
        for scc in nx.strongly_connected_components(G):
            if len(scc) < 2:
                continue
            # An actual cycle through the component, not its membership in
            # alphabetical order: the arrows have to name edges that exist, or
            # whoever checks the loop goes looking for wiring that does not.
            try:
                edges = nx.find_cycle(G.subgraph(scc))
                path = " -> ".join([u for u, _ in edges] + [edges[0][0]])
            except nx.NetworkXNoCycle:  # pragma: no cover - SCC implies one
                path = "{" + ", ".join(sorted(scc)) + "}"
            results.append(
                ValidationResult(
                    Severity.WARNING,
                    "graph",
                    f"Feedback loop among {len(scc)} processes: {path}. "
                    f"Verify this is intentional and numerically stable.",
                )
            )

        # 2. Fan-in analysis
        spm = _store_port_map(processes, topology)
        for store_path, entries in spm.items():
            evolved = [e for e in entries if e.port.role == PortRole.EVOLVED]
            if len(evolved) >= 3:
                names = ", ".join(
                    f"{e.proc_name}.{e.port_name}" for e in evolved
                )
                results.append(
                    ValidationResult(
                        Severity.WARNING,
                        "graph",
                        f"High fan-in at {store_path!r}: {len(evolved)} EVOLVED "
                        f"writers ({names}). Review for potential double-counting.",
                    )
                )

        # 3. Coupling density
        n = len(processes)
        if n > 1:
            max_edges = n * (n - 1)
            actual_edges = G.number_of_edges()
            density = actual_edges / max_edges
            if density > 0.5:
                results.append(
                    ValidationResult(
                        Severity.WARNING,
                        "graph",
                        f"High coupling density: {density:.0%} "
                        f"({actual_edges}/{max_edges} possible edges). "
                        f"Consider decomposing into sub-composites.",
                    )
                )

        # 4. Unfed inputs
        all_written: set[str] = set()
        for proc_name, proc in processes.items():
            topo = topology.get(proc_name, {})
            for port_name, port in proc.ports_schema().items():
                if port.role in (
                    PortRole.EVOLVED,
                    PortRole.EXCLUSIVE,
                    PortRole.LATCHED,
                    PortRole.ASSIGNED,
                ):
                    all_written.update(as_paths(topo[port_name]))

        for proc_name, proc in processes.items():
            topo = topology.get(proc_name, {})
            for port_name, port in proc.ports_schema().items():
                if port.role == PortRole.INPUT:
                    if port_name not in topo:
                        continue
                    for sp in as_paths(topo[port_name]):
                        if sp in all_written:
                            continue
                        results.append(
                            ValidationResult(
                                Severity.WARNING,
                                "graph",
                                f"Unfed input: {proc_name}.{port_name} reads "
                                f"from {sp!r} but no process writes there. "
                                f"Will use default value only.",
                            )
                        )

        return results

    def to_dict(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> dict:
        """Export graph as JSON-serializable dict."""
        G = self.build_graph(processes, topology)
        return nx.node_link_data(G)


# ═══════════════════════════════════════════════════════════════════════════
# Subsystem 5: Coupling Auditor
# ═══════════════════════════════════════════════════════════════════════════

_STOP_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "in",
        "to",
        "for",
        "and",
        "or",
        "by",
        "from",
        "with",
        "is",
        "are",
        "at",
        "on",
        "this",
        "that",
    }
)


class CouplingAuditor:
    """Detects potential reaction duplication via description overlap.

    Heuristic: if two EVOLVED writers at the same store path have
    descriptions sharing many keywords, they may model the same
    biological mechanism.

    - WARNING: high keyword overlap between descriptions.
    """

    min_shared_words: int = 3

    def check(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> list[ValidationResult]:
        results: list[ValidationResult] = []
        spm = _store_port_map(processes, topology)

        for store_path, entries in spm.items():
            writers = _writers(entries)
            if len(writers) < 2:
                continue

            for i, e1 in enumerate(writers):
                for e2 in writers[i + 1 :]:
                    desc1 = (e1.port.description or "").lower()
                    desc2 = (e2.port.description or "").lower()
                    if not desc1 or not desc2:
                        continue

                    words1 = set(desc1.split()) - _STOP_WORDS
                    words2 = set(desc2.split()) - _STOP_WORDS
                    overlap = words1 & words2

                    if len(overlap) >= self.min_shared_words:
                        results.append(
                            ValidationResult(
                                Severity.WARNING,
                                "coupling",
                                f"Potential duplication at {store_path!r}: "
                                f"{e1.proc_name}.{e1.port_name} and "
                                f"{e2.proc_name}.{e2.port_name} share description "
                                f"terms: {overlap}. Verify derivatives are "
                                f"complementary, not duplicating.",
                            )
                        )

        return results


# ═══════════════════════════════════════════════════════════════════════════
# Subsystem 6: Driver-semantics Checker
# ═══════════════════════════════════════════════════════════════════════════


class DriverSemanticChecker:
    """Flags a coupling-edge driver that targets a parameter the model already
    modulates through a rule — i.e. driving a rate constant when the model
    routes that influence through its own variable (a semantic bypass). The
    coupling-layer sibling of the reporter-wiring check; see
    :mod:`hallsim.coupling_wiring`.
    """

    def check(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> list[ValidationResult]:
        from hallsim.coupling_wiring import (
            classify_driver_target,
            topology_writer_verdicts,
        )

        verdicts = [
            classify_driver_target(proc, d.param_name)
            for proc in processes.values()
            for d in getattr(proc, "_param_drivers", ())
        ]
        verdicts += topology_writer_verdicts(processes, topology)
        return [
            ValidationResult(Severity.WARNING, "coupling", v.message)
            for v in verdicts
            if v.is_warning
        ]


# ═══════════════════════════════════════════════════════════════════════════
# Orchestrator
# ═══════════════════════════════════════════════════════════════════════════


class ClockChecker:
    """Flags members that disagree about how long one unit of ``t`` is.

    An imported process carries the clock its source declared, and
    ``reconciled_to`` rescales its rate laws onto a shared one. A member's
    effective clock is ``native_time_seconds * time_scale``: equal across the
    composite once reconciled, and equal to each source's own unit before.
    Composing unreconciled members leaves them running at different speeds on
    one shared ``t``, which produces a finite, plausible, meaningless
    trajectory.
    """

    def check(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> list[ValidationResult]:
        clocks: dict[float, list[str]] = {}
        assumed: list[str] = []
        for name, proc in processes.items():
            native = getattr(proc, "native_time_seconds", None)
            if native is None:
                continue
            scale = float(getattr(proc, "time_scale", 1.0) or 1.0)
            effective = float(native) * scale
            clocks.setdefault(effective, []).append(name)
            if getattr(proc, "native_time_source", "declared") != "declared":
                assumed.append(name)

        if len(clocks) < 2:
            return []

        shown = "; ".join(
            f"{seconds:g} s/unit: {', '.join(sorted(names))}"
            for seconds, names in sorted(clocks.items())
        )
        note = (
            f" {len(assumed)} of these did not declare a time unit and were "
            f"assumed to be in seconds "
            f"({', '.join(sorted(assumed))}), so the mismatch may be an "
            f"undeclared unit rather than a real difference."
            if assumed
            else ""
        )
        return [
            ValidationResult(
                Severity.ERROR,
                "units",
                f"Members disagree about how long one unit of t is, so they "
                f"advance at different real-world rates on a shared clock -- "
                f"{shown}. Put them on one clock with "
                f"proc.reconciled_to(canonical_seconds).{note}",
            )
        ]


class TimescaleAdvisor:
    """Offers a timescale for imported members that declare none.

    The Scheduler separates continuous processes into groups by
    ``timescale`` and solves members that declare none together, however
    many states they carry. Where their sources are written in different
    time units, each unit is offered as a first estimate of how fast its
    model moves, for the caller to declare or to replace with a measured
    rate. A unit the importer assumed is not offered.
    """

    def check(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> list[ValidationResult]:
        units = {
            name: float(proc.native_time_seconds)
            for name, proc in processes.items()
            if proc.kind is ProcessKind.CONTINUOUS
            and proc.timescale is None
            and getattr(proc, "native_time_seconds", None) is not None
            and getattr(proc, "native_time_source", "declared") != "assumed"
        }
        if len(set(units.values())) < 2:
            return []
        shown = ", ".join(
            f"{name} timescale={seconds:g}"
            for name, seconds in sorted(units.items(), key=lambda kv: kv[1])
        )
        return [
            ValidationResult(
                Severity.WARNING,
                "scheduling",
                f"{len(units)} imported members declare no timescale, so "
                f"the Scheduler does not separate them by rate and solves "
                f"them in one group. Their sources are written in different "
                f"time units, a first estimate in seconds of how fast each "
                f"moves -- {shown}. Declare a timescale on each at import, "
                f"these or measured ones, and members further apart than "
                f"the grouping ratio are solved in groups of their own.",
            )
        ]


class CompositeValidator:
    """Orchestrates all validation subsystems.

    Parameters
    ----------
    check_units:
        Run pint-based unit analysis.
    check_semantics:
        Run ontology-based semantic analysis.
    check_redundancy:
        Run cross-model entity-redundancy analysis (ortholog-normalized).
    check_graph:
        Run interaction graph analysis (feedback, fan-in, density).
    check_coupling:
        Run description-overlap coupling auditor.
    strict:
        If ``True``, promote all warnings to errors.
    """

    def __init__(
        self,
        check_units: bool = True,
        check_semantics: bool = True,
        check_redundancy: bool = True,
        check_graph: bool = True,
        check_coupling: bool = True,
        strict: bool = False,
    ) -> None:
        self.checkers: list[Any] = []
        if check_units:
            self.checkers.append(UnitChecker())
            self.checkers.append(ClockChecker())
            self.checkers.append(TimescaleAdvisor())
        if check_semantics:
            self.checkers.append(SemanticChecker())
        if check_redundancy:
            self.checkers.append(RedundancyChecker())
        self._graph_analyzer: GraphAnalyzer | None = None
        if check_graph:
            self._graph_analyzer = GraphAnalyzer()
            self.checkers.append(self._graph_analyzer)
        if check_coupling:
            self.checkers.append(CouplingAuditor())
            self.checkers.append(DriverSemanticChecker())
        self.strict = strict

    def validate(
        self,
        processes: dict[str, Process],
        topology: dict[str, dict[str, str]],
    ) -> ValidationReport:
        """Run all enabled checks and return a :class:`ValidationReport`."""
        # Structural validation first
        structural_errors = validate_topology(processes, topology)
        results = [
            ValidationResult(Severity.ERROR, "structure", e)
            for e in structural_errors
        ]

        # Run each subsystem
        for checker in self.checkers:
            if hasattr(checker, "check"):
                results.extend(checker.check(processes, topology))
            elif hasattr(checker, "analyze"):
                results.extend(checker.analyze(processes, topology))

        # Strict mode: promote warnings to errors
        if self.strict:
            results = [
                (
                    ValidationResult(Severity.ERROR, r.category, r.message)
                    if r.level == Severity.WARNING
                    else r
                )
                for r in results
            ]

        # Build interaction graph if available
        graph_data = None
        if self._graph_analyzer is not None:
            graph_data = self._graph_analyzer.to_dict(processes, topology)

        return ValidationReport(results=results, interaction_graph=graph_data)


# ═══════════════════════════════════════════════════════════════════════════
# Cross-composite overlap discovery
# ═══════════════════════════════════════════════════════════════════════════


#: First item of an :attr:`OverlapMatch.conflict` between port roles.
ROLE_CONFLICT = "role"


@dataclass(frozen=True)
class OverlapMatch:
    """Two store paths, one in each composite, whose ports carry the same
    ontology identifier.

    ``path_a`` and ``path_b`` are the *flat* store paths each variable
    would occupy after merging — i.e., already prefixed with each
    composite's kwarg name. ``namespace`` and ``identifier`` are the
    annotation the two ports share. ``conflict`` says why merging them is
    refused at construction, so the pair is listed and never in the
    suggested rewire: ``(namespace, id_a, id_b)`` where the two carry
    different entries of one namespace, or ``("role", role_a, role_b)``
    where one side owns its path outright (a species set by a rule) and
    the other writes it too.
    """

    composite_a: str
    path_a: str
    composite_b: str
    path_b: str
    namespace: str
    identifier: str
    conflict: tuple[str, str, str] | None = None


@dataclass(frozen=True)
class RelatedIdentifier:
    """One identifier two composites both carry, where at least one side
    is not annotated as *being* it.

    ``paths_a`` and ``paths_b`` are ``(flat path, qualifier)`` for every
    path carrying the identifier, so the relation on each side is stated.
    """

    namespace: str
    identifier: str
    composite_a: str
    paths_a: tuple[tuple[str, str], ...]
    composite_b: str
    paths_b: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ComposabilityReport:
    """Output of :func:`analyze_composability`.

    ``suggested_rewire`` is ready to pass directly to ``Composite(...)``'s
    ``rewire`` kwarg. The convention is: the first composite (by kwarg
    order) wins as canonical; non-canonical paths get remapped onto it.
    Only a one-to-one match is in it: where one identifier sits on several
    paths of a composite (a molecule in two compartments), which of them
    to merge is the caller's decision, and the matches are listed without
    a rewire. A match whose ports disagree in another namespace, or one
    that would put a second writer on a path with a sole owner, is listed
    with its ``conflict`` and left out too, so the suggested rewire passes
    the semantic check and the topology's ownership rule, for any number
    of composites. Override freely — the report is advisory.

    ``related`` lists the identifiers two composites share under a weaker
    relation on either side (a version of the entry, a complex holding it,
    the gene encoding it). They say the two models are about the same
    biology and never that two paths are one pool, so none of them is in
    ``suggested_rewire``. ``identified`` is ``{composite: (paths annotated
    as being an entry, paths)}``: a composite with none cannot match.
    """

    matches: tuple[OverlapMatch, ...]
    suggested_rewire: dict[str, str]
    related: tuple[RelatedIdentifier, ...] = ()
    identified: dict[str, tuple[int, int]] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = []
        if self.matches:
            lines += [
                f"Composability: {len(self.matches)} shared identifier(s).",
                f"  {'identifier':<28}  source  ->  target",
            ]
            for m in sorted(self.matches, key=lambda x: (x.path_a, x.path_b)):
                lines.append(
                    f"  {m.namespace + ':' + m.identifier:<28}  "
                    f"{m.path_a!r:<32} ->  {m.path_b!r}"
                )
                if m.conflict and m.conflict[0] == ROLE_CONFLICT:
                    _, role_a, role_b = m.conflict
                    lines.append(
                        f"  {'':<28}  not merged: {role_a} in "
                        f"{m.composite_a}, {role_b} in {m.composite_b}; a "
                        "path with a sole owner takes no other writer"
                    )
                elif m.conflict:
                    ns, id_a, id_b = m.conflict
                    lines.append(
                        f"  {'':<28}  not merged: they differ on {ns} "
                        f"({id_a} against {id_b})"
                    )
        else:
            coverage = ", ".join(
                f"{name} {n} of {total}"
                for name, (n, total) in self.identified.items()
            )
            lines.append(
                "No store paths annotated as the same entity across composites"
                + (
                    f" (paths with an `is` annotation: {coverage})."
                    if coverage
                    else "."
                )
            )
        if self.suggested_rewire:
            lines.append("")
            lines.append("Suggested rewire:")
            for k, v in self.suggested_rewire.items():
                lines.append(f"  {k!r:<32} ->  {v!r}")
        if self.related:
            lines.append("")
            lines.append(
                f"Related, not the same entity: {len(self.related)} "
                "identifier(s) shared under another qualifier."
            )
            for r in self.related:
                lines.append(
                    f"  {r.namespace + ':' + r.identifier:<28}  "
                    f"{r.composite_a}: {_qualified(r.paths_a)}  |  "
                    f"{r.composite_b}: {_qualified(r.paths_b)}"
                )
        return "\n".join(lines)


def _qualified(paths: tuple[tuple[str, str], ...]) -> str:
    return ", ".join(f"{path} ({qualifier})" for path, qualifier in paths)


def _paths_by_identifier(name: str, composite) -> tuple[
    dict[tuple[str, str], list[tuple[str, str]]],
    dict[str, dict[str, str]],
    dict[str, frozenset],
    tuple[int, int],
]:
    """``{(namespace, identifier): [(flat path, qualifier)]}`` over every
    annotation on a composite's store paths, ``{flat path: identity}`` as
    the semantic check reads it, ``{flat path: roles of its ports}``, and
    ``(paths annotated as being an entry, paths)``.

    Paths are prefixed as ``<name>/`` to match what merging through
    ``Composite(...)`` would produce. The annotation is the first port's
    at each path; validation surfaces a conflict among several ports at
    one path.
    """
    prefix = f"{name}/"
    spm = _store_port_map(composite.processes, composite.topology)
    index: dict[tuple[str, str], list[tuple[str, str]]] = {}
    identity: dict[str, dict[str, str]] = {}
    roles: dict[str, frozenset] = {}
    n_identified = 0
    for path, port_entries in spm.items():
        flat = path if path.startswith(prefix) else prefix + path
        port = port_entries[0].port
        identity[flat] = port.ontology
        roles[flat] = frozenset(e.port.role for e in port_entries)
        is_entry = False
        for qualifier, namespace, identifier in port.annotations:
            if not identifier:
                continue
            index.setdefault((namespace, identifier), []).append(
                (flat, qualifier)
            )
            is_entry = is_entry or qualifier == IDENTITY
        n_identified += is_entry
    return index, identity, roles, (n_identified, len(spm))


def _identity_conflict(a: dict, b: dict) -> tuple[str, str, str] | None:
    """The first namespace two identities both carry and disagree in, the
    condition :class:`SemanticChecker` refuses a shared path on."""
    for namespace in sorted(set(a) & set(b)):
        if a[namespace] != b[namespace]:
            return namespace, a[namespace], b[namespace]
    return None


def analyze_composability(**composites) -> ComposabilityReport:
    """Find the store paths two or more composites annotate as the same
    entity.

    Pass composites as kwargs — the kwarg name becomes the namespace
    prefix that :class:`hallsim.composite.Composite` will apply when
    merging::

        report = analyze_composability(eriq=eriq_comp, dp14=dp14_comp)
        merged = Composite(
            processes={"eriq": eriq_comp, "dp14": dp14_comp},
            rewire=report.suggested_rewire,
        )

    A match is an ontology identifier both ports are annotated as
    *being* (``is``) and nothing else. A name is not evidence of identity:
    an exported model calls its species ``species_1``, and so does every
    other one. An identifier shared under a weaker qualifier — a version
    of the entry, a complex holding it — is listed in ``related`` and
    never merged. Two composites with no shared identifier are joined by
    a coupling edge, which is a claim about mechanism and is not looked
    for here.

    Any number of composites is compared, every pair of them. The first
    composite (by kwarg order) wins as canonical in ``suggested_rewire``;
    later composites' paths are remapped onto it, and a path joins only if
    it can share with every path already merged there.
    """
    names = list(composites)
    index = {}
    identity = {}
    roles = {}
    identified = {}
    for name in names:
        (
            index[name],
            identity[name],
            roles[name],
            identified[name],
        ) = _paths_by_identifier(name, composites[name])
    # What stands at each canonical path once the merges so far are made.
    merged_identity: dict[str, dict[str, str]] = {}
    merged_roles: dict[str, frozenset] = {}

    matches: list[OverlapMatch] = []
    related: list[RelatedIdentifier] = []
    suggested_rewire: dict[str, str] = {}
    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            shared: dict[tuple[str, str], tuple[str, str]] = {}
            for key, paths_a in index[name_a].items():
                paths_b = index[name_b].get(key)
                if not paths_b:
                    continue
                is_a = [p for p, q in paths_a if q == IDENTITY]
                is_b = [p for p, q in paths_b if q == IDENTITY]
                for path_b in is_b:
                    for path_a in is_a:
                        shared.setdefault((path_a, path_b), key)
                if len(is_a) < len(paths_a) or len(is_b) < len(paths_b):
                    related.append(
                        RelatedIdentifier(
                            namespace=key[0],
                            identifier=key[1],
                            composite_a=name_a,
                            paths_a=tuple(paths_a),
                            composite_b=name_b,
                            paths_b=tuple(paths_b),
                        )
                    )
            n_a = Counter(path_a for path_a, _ in shared)
            n_b = Counter(path_b for _, path_b in shared)
            for (path_a, path_b), (namespace, identifier) in shared.items():
                root = suggested_rewire.get(path_a, path_a)
                stands = merged_identity.get(root, identity[name_a][path_a])
                writes = merged_roles.get(root, roles[name_a][path_a])
                conflict = _identity_conflict(stands, identity[name_b][path_b])
                clash = ownership_conflict(writes, roles[name_b][path_b])
                if conflict is None and clash is not None:
                    conflict = (ROLE_CONFLICT, clash[0].value, clash[1].value)
                matches.append(
                    OverlapMatch(
                        composite_a=name_a,
                        path_a=path_a,
                        composite_b=name_b,
                        path_b=path_b,
                        namespace=namespace,
                        identifier=identifier,
                        conflict=conflict,
                    )
                )
                if (
                    conflict is None
                    and n_a[path_a] == 1
                    and n_b[path_b] == 1
                    and path_b not in suggested_rewire
                ):
                    suggested_rewire[path_b] = root
                    merged_identity[root] = {
                        **stands,
                        **identity[name_b][path_b],
                    }
                    merged_roles[root] = writes | roles[name_b][path_b]

    return ComposabilityReport(
        matches=tuple(matches),
        suggested_rewire=suggested_rewire,
        related=tuple(related),
        identified=identified,
    )


def check_composition(
    **composites,
) -> tuple[ComposabilityReport, ValidationReport]:
    """What composites about to be joined hold in common, and what the
    validation layer finds on them merged as suggested: unit, time-unit and
    ontology conflicts as errors, feedback loops, duplicated mechanisms and
    unfed inputs as warnings. Nothing is raised, so a pair that cannot be
    composed as it stands comes back with the reason.
    """
    from hallsim.composite import Composite

    overlap = analyze_composability(**composites)
    merged = Composite(
        processes=composites,
        rewire=overlap.suggested_rewire,
        validate=False,
        semantic_validation=False,
    )
    return overlap, CompositeValidator().validate(
        merged.processes, merged.topology
    )
