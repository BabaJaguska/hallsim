"""Tests for the semantic validation layer.

Covers all four subsystems:
- UnitChecker: dimension conflicts, scale mismatches, unspecified units
- SemanticChecker: ontology conflicts, partial annotation, bare ports
- GraphAnalyzer: feedback loops, fan-in, coupling density, unfed inputs
- CouplingAuditor: description overlap detection
- CompositeValidator: orchestration + strict mode
- Composite integration: semantic_validation parameter
"""

from __future__ import annotations

import logging

import jax.numpy as jnp
import pytest

from hallsim.composite import Composite
from hallsim.process import Port, PortRole, Process
from hallsim.validation import (
    ComposabilityReport,
    CompositeValidator,
    CouplingAuditor,
    GraphAnalyzer,
    RedundancyChecker,
    SemanticChecker,
    Severity,
    TimescaleAdvisor,
    UnitChecker,
    analyze_composability,
)

# ═══════════════════════════════════════════════════════════════════════════
# Toy processes with rich port metadata
# ═══════════════════════════════════════════════════════════════════════════


class ROSProducerMicromolar(Process):
    """Produces ROS in micromolar."""

    rate: float = 0.1

    def ports_schema(self):
        return {
            "ros": Port(
                role=PortRole.EVOLVED,
                default=0.0,
                units="uM",
                description="ROS production from mitochondrial electron transport chain",
                ontology={"chebi": "CHEBI:26523"},
            ),
        }

    def derivative(self, t, state):
        return {"ros": jnp.asarray(self.rate)}


class ROSProducerNanomolar(Process):
    """Produces ROS in nanomolar — same dimension, different scale."""

    rate: float = 100.0

    def ports_schema(self):
        return {
            "ros": Port(
                role=PortRole.EVOLVED,
                default=0.0,
                units="nM",
                description="ROS production from mitochondrial complex III leakage",
                ontology={"chebi": "CHEBI:26523"},
            ),
        }

    def derivative(self, t, state):
        return {"ros": jnp.asarray(self.rate)}


class ROSProducerKilograms(Process):
    """Produces 'ROS' but in kilograms — incompatible dimension with concentration."""

    rate: float = 1.0

    def ports_schema(self):
        return {
            "ros": Port(
                role=PortRole.EVOLVED,
                default=0.0,
                units="kg",
                description="Mass of ROS produced",
            ),
        }

    def derivative(self, t, state):
        return {"ros": jnp.asarray(self.rate)}


class SuperoxideProducer(Process):
    """Produces superoxide specifically (different ChEBI from generic ROS)."""

    rate: float = 0.05

    def ports_schema(self):
        return {
            "ros": Port(
                role=PortRole.EVOLVED,
                default=0.0,
                units="uM",
                description="Superoxide anion production",
                ontology={
                    "chebi": "CHEBI:18421"
                },  # superoxide, not generic ROS
            ),
        }

    def derivative(self, t, state):
        return {"ros": jnp.asarray(self.rate)}


class BareProducer(Process):
    """Produces something with no units or ontology."""

    rate: float = 0.1

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=0.0)}

    def derivative(self, t, state):
        return {"x": jnp.asarray(self.rate)}


class BareProducer2(Process):
    """Another bare producer."""

    rate: float = 0.2

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=0.0)}

    def derivative(self, t, state):
        return {"x": jnp.asarray(self.rate)}


class ReaderProcess(Process):
    """Reads from an input port, writes to an output."""

    coupling: float = 1.0

    def ports_schema(self):
        return {
            "input_val": Port(role=PortRole.INPUT, default=0.0),
            "output_val": Port(role=PortRole.EVOLVED, default=0.0),
        }

    def derivative(self, t, state):
        return {"output_val": self.coupling * state["input_val"]}


class FeedbackA(Process):
    """Part of a feedback loop: reads y, writes x."""

    k: float = 0.1

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EVOLVED, default=1.0, units="uM"),
            "y": Port(role=PortRole.INPUT, default=0.0, units="uM"),
        }

    def derivative(self, t, state):
        return {"x": self.k * state["y"]}


class FeedbackB(Process):
    """Part of a feedback loop: reads x, writes y."""

    k: float = 0.2

    def ports_schema(self):
        return {
            "y": Port(role=PortRole.EVOLVED, default=1.0, units="uM"),
            "x": Port(role=PortRole.INPUT, default=0.0, units="uM"),
        }

    def derivative(self, t, state):
        return {"y": -self.k * state["x"]}


# ═══════════════════════════════════════════════════════════════════════════
# Unit Checker
# ═══════════════════════════════════════════════════════════════════════════


class TestUnitChecker:

    def test_compatible_same_units(self):
        """Two processes with identical units → no findings."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerMicromolar()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        results = UnitChecker().check(procs, topo)
        unit_results = [r for r in results if r.category == "units"]
        assert len(unit_results) == 0

    def test_compatible_different_scale(self):
        """uM vs nM → INFO (compatible; auto-reconciled to canonical unit)."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerNanomolar()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        results = UnitChecker().check(procs, topo)
        infos = [r for r in results if r.level == Severity.INFO]
        assert len(infos) == 1
        assert (
            "reconciled" in infos[0].message.lower()
            or "factor" in infos[0].message.lower()
        )

    def test_incompatible_dimensions(self):
        """uM vs cell → ERROR (incompatible dimensions)."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerKilograms()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        results = UnitChecker().check(procs, topo)
        errors = [r for r in results if r.level == Severity.ERROR]
        assert len(errors) == 1
        assert "incompatible" in errors[0].message.lower()

    def test_unspecified_units_warning(self):
        """One port has units, another doesn't → WARNING."""
        procs = {"a": ROSProducerMicromolar(), "b": BareProducer()}
        topo = {"a": {"ros": "pool/x"}, "b": {"x": "pool/x"}}
        results = UnitChecker().check(procs, topo)
        warnings = [r for r in results if r.level == Severity.WARNING]
        assert any("unspecified" in w.message.lower() for w in warnings)

    def test_single_writer_no_check(self):
        """Only one writer → no unit checks needed."""
        procs = {"a": ROSProducerMicromolar()}
        topo = {"a": {"ros": "pool/ros"}}
        results = UnitChecker().check(procs, topo)
        assert len(results) == 0


# ═══════════════════════════════════════════════════════════════════════════
# Semantic Checker
# ═══════════════════════════════════════════════════════════════════════════


class TestSemanticChecker:

    def test_matching_ontology(self):
        """Same chebi ID → no error."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerNanomolar()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        results = SemanticChecker().check(procs, topo)
        errors = [r for r in results if r.level == Severity.ERROR]
        assert len(errors) == 0

    def test_conflicting_ontology(self):
        """Different chebi IDs → ERROR."""
        procs = {"a": ROSProducerMicromolar(), "b": SuperoxideProducer()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        results = SemanticChecker().check(procs, topo)
        errors = [r for r in results if r.level == Severity.ERROR]
        assert len(errors) == 1
        assert "CHEBI:26523" in errors[0].message
        assert "CHEBI:18421" in errors[0].message

    def test_partial_annotation(self):
        """One annotated, one bare → WARNING."""
        procs = {"a": ROSProducerMicromolar(), "b": BareProducer()}
        topo = {"a": {"ros": "pool/x"}, "b": {"x": "pool/x"}}
        results = SemanticChecker().check(procs, topo)
        warnings = [r for r in results if r.level == Severity.WARNING]
        assert any("partial" in w.message.lower() for w in warnings)

    def test_both_bare(self):
        """Neither annotated → INFO (unverifiable)."""
        procs = {"a": BareProducer(), "b": BareProducer2()}
        topo = {"a": {"x": "pool/x"}, "b": {"x": "pool/x"}}
        results = SemanticChecker().check(procs, topo)
        infos = [r for r in results if r.level == Severity.INFO]
        assert any("no ontology" in i.message.lower() for i in infos)

    def test_pure_source_inherits_target_ontology(self):
        """An unannotated coupling edge (EVOLVED, reads_value=False) takes
        the path's annotation — no partial-annotation warning."""

        class Edge(Process):
            k: float = 0.1

            def ports_schema(self):
                return {
                    "target": Port(
                        role=PortRole.EVOLVED,
                        default=0.0,
                        units="uM",
                        reads_value=False,
                    )
                }

            def derivative(self, t, state):
                return {"target": jnp.asarray(self.k)}

        procs = {"a": ROSProducerMicromolar(), "edge": Edge()}
        topo = {"a": {"ros": "pool/ros"}, "edge": {"target": "pool/ros"}}
        results = SemanticChecker().check(procs, topo)
        assert not [r for r in results if r.level != Severity.INFO]

    def test_pure_source_does_not_mask_conflict(self):
        """Inheritance is per-namespace and only over agreeing writers —
        a real conflict between two annotated writers still errors."""

        class Edge(Process):
            k: float = 0.1

            def ports_schema(self):
                return {
                    "target": Port(
                        role=PortRole.EVOLVED,
                        default=0.0,
                        units="uM",
                        reads_value=False,
                    )
                }

            def derivative(self, t, state):
                return {"target": jnp.asarray(self.k)}

        procs = {
            "a": ROSProducerMicromolar(),
            "b": SuperoxideProducer(),
            "edge": Edge(),
        }
        topo = {
            "a": {"ros": "pool/ros"},
            "b": {"ros": "pool/ros"},
            "edge": {"target": "pool/ros"},
        }
        results = SemanticChecker().check(procs, topo)
        assert [r for r in results if r.level == Severity.ERROR]

    def test_reading_writer_still_warns(self):
        """A plain (value-reading) unannotated writer is a distinct entity
        claim — it keeps warning."""
        procs = {"a": ROSProducerMicromolar(), "b": BareProducer()}
        topo = {"a": {"ros": "pool/x"}, "b": {"x": "pool/x"}}
        results = SemanticChecker().check(procs, topo)
        assert any(
            "partial" in r.message.lower()
            for r in results
            if r.level == Severity.WARNING
        )

    def test_noncomparable_namespaces(self):
        """Both annotated but in disjoint namespaces (chebi vs go) → INFO,
        not a false 'partial / has none' warning."""

        class GoProducer(Process):
            rate: float = 0.05

            def ports_schema(self):
                return {
                    "ros": Port(
                        role=PortRole.EVOLVED,
                        default=0.0,
                        units="uM",
                        ontology={"go": "GO:0006979"},
                    )
                }

            def derivative(self, t, state):
                return {"ros": jnp.asarray(self.rate)}

        procs = {"a": ROSProducerMicromolar(), "b": GoProducer()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        results = SemanticChecker().check(procs, topo)
        assert not [r for r in results if r.level == Severity.ERROR]
        assert not [r for r in results if r.level == Severity.WARNING]
        assert any(
            "non-comparable" in r.message.lower()
            for r in results
            if r.level == Severity.INFO
        )


# ═══════════════════════════════════════════════════════════════════════════
# Redundancy Checker
# ═══════════════════════════════════════════════════════════════════════════


class _UniprotProducer(Process):
    """Writes an EVOLVED port annotated with a given UniProt ID."""

    uid: str = "P00001"

    def ports_schema(self):
        return {
            "x": Port(
                role=PortRole.EVOLVED,
                default=0.0,
                ontology={"uniprot": self.uid},
            )
        }

    def derivative(self, t, state):
        return {"x": jnp.asarray(0.0)}


class TestRedundancyChecker:
    """Cross-model entity duplication — invisible to store-path-keyed checks."""

    def test_cross_namespace_entity_flagged(self):
        # Same UniProt ID, two namespaces, never wired together.
        procs = {"a": _UniprotProducer(), "b": _UniprotProducer()}
        topo = {"a": {"x": "modelA/IKK"}, "b": {"x": "modelB/IKK"}}
        results = RedundancyChecker().check(procs, topo)
        warns = [r for r in results if r.level == Severity.WARNING]
        assert len(warns) == 1
        assert "uniprot:P00001" in warns[0].message
        assert "modelA/IKK" in warns[0].message
        assert "modelB/IKK" in warns[0].message

    def test_within_namespace_complexes_silent(self):
        # One protein appearing as free species + a complex, same namespace:
        # legitimate, must not fire.
        procs = {"free": _UniprotProducer(), "cplx": _UniprotProducer()}
        topo = {"free": {"x": "nfkb/IKK"}, "cplx": {"x": "nfkb/IKKIkBa"}}
        results = RedundancyChecker().check(procs, topo)
        assert not [r for r in results if r.level == Severity.WARNING]

    def test_distinct_entities_silent(self):
        procs = {
            "a": _UniprotProducer(uid="P1"),
            "b": _UniprotProducer(uid="P2"),
        }
        topo = {"a": {"x": "modelA/p"}, "b": {"x": "modelB/q"}}
        assert not RedundancyChecker().check(procs, topo)

    def test_wired_pools_not_flagged(self):
        # Same entity in two namespaces, but a coupling edge reads one pool
        # and writes the other → wired, not redundant.
        class _Edge(Process):
            def ports_schema(self):
                return {
                    "src": Port(role=PortRole.INPUT, default=0.0),
                    "dst": Port(role=PortRole.EVOLVED, default=0.0),
                }

            def derivative(self, t, state):
                return {"dst": state["src"]}

        procs = {
            "a": _UniprotProducer(),
            "b": _UniprotProducer(),
            "edge": _Edge(),
        }
        topo = {
            "a": {"x": "modelA/IKK"},
            "b": {"x": "modelB/IKK"},
            "edge": {"src": "modelA/IKK", "dst": "modelB/IKK"},
        }
        assert not [
            r
            for r in RedundancyChecker().check(procs, topo)
            if r.level == Severity.WARNING
        ]


# ═══════════════════════════════════════════════════════════════════════════
# Graph Analyzer
# ═══════════════════════════════════════════════════════════════════════════


class TestGraphAnalyzer:

    def test_feedback_loop_detected(self):
        """A→B→A cycle → WARNING."""
        procs = {"a": FeedbackA(), "b": FeedbackB()}
        topo = {
            "a": {"x": "pool/x", "y": "pool/y"},
            "b": {"y": "pool/y", "x": "pool/x"},
        }
        results = GraphAnalyzer().analyze(procs, topo)
        loop_warnings = [
            r
            for r in results
            if "feedback" in r.message.lower() or "loop" in r.message.lower()
        ]
        assert len(loop_warnings) >= 1

    def test_high_fan_in(self):
        """4 EVOLVED writers at same path → WARNING."""

        class Writer(Process):
            rate: float = 0.1

            def ports_schema(self):
                return {"x": Port(role=PortRole.EVOLVED, default=0.0)}

            def derivative(self, t, state):
                return {"x": jnp.asarray(self.rate)}

        procs = {f"w{i}": Writer(rate=0.1 * i) for i in range(4)}
        topo = {f"w{i}": {"x": "shared/x"} for i in range(4)}
        results = GraphAnalyzer().analyze(procs, topo)
        fan_in = [r for r in results if "fan-in" in r.message.lower()]
        assert len(fan_in) == 1
        assert "4" in fan_in[0].message

    def test_unfed_input(self):
        """INPUT port with no writer → WARNING."""
        procs = {"reader": ReaderProcess()}
        topo = {"reader": {"input_val": "nowhere", "output_val": "out"}}
        results = GraphAnalyzer().analyze(procs, topo)
        unfed = [r for r in results if "unfed" in r.message.lower()]
        assert len(unfed) == 1
        assert "nowhere" in unfed[0].message

    def test_no_cycle_in_linear_chain(self):
        """A→B with no feedback → no cycle warning."""
        procs = {"prod": BareProducer(), "reader": ReaderProcess()}
        topo = {
            "prod": {"x": "pool/x"},
            "reader": {"input_val": "pool/x", "output_val": "pool/y"},
        }
        results = GraphAnalyzer().analyze(procs, topo)
        loops = [
            r
            for r in results
            if "loop" in r.message.lower() or "feedback" in r.message.lower()
        ]
        assert len(loops) == 0

    def test_graph_export(self):
        """to_dict returns serializable graph."""
        procs = {"a": BareProducer(), "b": BareProducer2()}
        topo = {"a": {"x": "pool/x"}, "b": {"x": "pool/x"}}
        data = GraphAnalyzer().to_dict(procs, topo)
        assert "nodes" in data or "links" in data


# ═══════════════════════════════════════════════════════════════════════════
# Coupling Auditor
# ═══════════════════════════════════════════════════════════════════════════


class TestCouplingAuditor:

    def test_description_overlap(self):
        """Two processes with overlapping descriptions → WARNING."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerNanomolar()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        results = CouplingAuditor().check(procs, topo)
        warnings = [r for r in results if r.level == Severity.WARNING]
        assert len(warnings) >= 1
        assert "duplication" in warnings[0].message.lower()

    def test_no_overlap_different_descriptions(self):
        """Processes with unrelated descriptions → no warning."""

        class ATPProducer(Process):
            rate: float = 0.1

            def ports_schema(self):
                return {
                    "x": Port(
                        role=PortRole.EVOLVED,
                        default=0.0,
                        description="ATP synthesis via oxidative phosphorylation",
                    )
                }

            def derivative(self, t, state):
                return {"x": jnp.asarray(self.rate)}

        class GlucoseConsumer(Process):
            rate: float = 0.05

            def ports_schema(self):
                return {
                    "x": Port(
                        role=PortRole.EVOLVED,
                        default=0.0,
                        description="Hexokinase catalyzed glucose phosphorylation",
                    )
                }

            def derivative(self, t, state):
                return {"x": jnp.asarray(-self.rate)}

        procs = {"atp": ATPProducer(), "glc": GlucoseConsumer()}
        topo = {"atp": {"x": "pool/energy"}, "glc": {"x": "pool/energy"}}
        results = CouplingAuditor().check(procs, topo)
        warnings = [r for r in results if r.level == Severity.WARNING]
        assert len(warnings) == 0


# ═══════════════════════════════════════════════════════════════════════════
# CompositeValidator (orchestrator)
# ═══════════════════════════════════════════════════════════════════════════


class TestCompositeValidator:

    def test_full_pipeline_catches_all(self):
        """Dimension conflict + semantic conflict detected together."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerKilograms()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        report = CompositeValidator().validate(procs, topo)
        assert not report.is_valid
        assert any(r.category == "units" for r in report.errors)

    def test_valid_composition(self):
        """Compatible processes pass validation."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerMicromolar()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        report = CompositeValidator().validate(procs, topo)
        assert report.is_valid

    def test_strict_mode_promotes_warnings(self):
        """strict=True turns warnings into errors."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerNanomolar()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        report = CompositeValidator(strict=True).validate(procs, topo)
        assert not report.is_valid  # warnings promoted to errors

    def test_selective_checks(self):
        """Can disable specific subsystems."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerKilograms()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        report = CompositeValidator(check_units=False).validate(procs, topo)
        unit_errors = [r for r in report.errors if r.category == "units"]
        assert len(unit_errors) == 0

    def test_interaction_graph_in_report(self):
        procs = {"a": BareProducer(), "b": BareProducer2()}
        topo = {"a": {"x": "pool/x"}, "b": {"x": "pool/x"}}
        report = CompositeValidator().validate(procs, topo)
        assert report.interaction_graph is not None


# ═══════════════════════════════════════════════════════════════════════════
# Composite integration
# ═══════════════════════════════════════════════════════════════════════════


class TestCompositeIntegration:

    def test_semantic_validation_on_by_default(self):
        """Default: semantic validation runs and surfaces errors."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerKilograms()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        with pytest.raises(ValueError, match="Semantic validation failed"):
            Composite(procs, topo)

    def test_semantic_validation_can_be_disabled(self):
        """Pass semantic_validation=False to skip the layer entirely."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerKilograms()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        composite = Composite(procs, topo, semantic_validation=False)
        assert composite is not None

    def test_semantic_validation_dict_config(self):
        """Can pass config dict to CompositeValidator."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerKilograms()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        # Disable unit checking → should not raise
        composite = Composite(
            procs, topo, semantic_validation={"check_units": False}
        )
        assert composite is not None

    def test_semantic_validation_warns_on_warnings(self, caplog):
        """Warnings are emitted via logging, not raised as errors."""
        procs = {"a": ROSProducerMicromolar(), "b": ROSProducerNanomolar()}
        topo = {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}}
        with caplog.at_level(logging.WARNING, logger="hallsim.composite"):
            Composite(procs, topo, semantic_validation=True)
        assert any(
            "Semantic validation" in r.getMessage() for r in caplog.records
        )


# ═══════════════════════════════════════════════════════════════════════════
# Composite-of-composites: merging sub-composites via the constructor
# ═══════════════════════════════════════════════════════════════════════════


class TestSubCompositeFlattening:
    """Composite.__init__ accepts other Composites as values inside its
    processes dict and flattens them with namespace prefixes."""

    def _inner_uM(self) -> Composite:
        return Composite(
            processes={"prod": ROSProducerMicromolar()},
            topology={"prod": {"ros": "pool/ros"}},
            semantic_validation=False,
        )

    def _inner_nM(self) -> Composite:
        return Composite(
            processes={"prod": ROSProducerNanomolar()},
            topology={"prod": {"ros": "pool/ros"}},
            semantic_validation=False,
        )

    def test_two_disjoint_subcomposites_merge_cleanly(self):
        merged = Composite(
            processes={"a": self._inner_uM(), "b": self._inner_nM()},
            semantic_validation=False,
        )
        assert set(merged.processes) == {"a.prod", "b.prod"}
        assert merged.topology["a.prod"] == {"ros": ("a/pool/ros",)}
        assert merged.topology["b.prod"] == {"ros": ("b/pool/ros",)}
        assert set(merged.store_paths()) == {"a/pool/ros", "b/pool/ros"}

    def test_rewire_merges_overlapping_paths(self):
        merged = Composite(
            processes={"a": self._inner_uM(), "b": self._inner_nM()},
            rewire={"b/pool/ros": "a/pool/ros"},
            semantic_validation=False,
        )
        # Both inner processes now write to the same canonical path.
        assert merged.topology["a.prod"]["ros"] == ("a/pool/ros",)
        assert merged.topology["b.prod"]["ros"] == ("a/pool/ros",)
        assert merged.store_paths() == {"a/pool/ros"}
        # and the inner starts followed their paths there
        assert set(merged.initial_state()) == {"a/pool/ros"}

    def test_rewire_onto_a_path_that_starts_elsewhere_says_so(self, caplog):
        def inner(start):
            return Composite(
                processes={"prod": ROSProducerMicromolar()},
                topology={"prod": {"ros": "pool/ros"}},
                initial={"pool/ros": start},
                semantic_validation=False,
            )

        def merged(b_start, **kw):
            caplog.clear()
            with caplog.at_level("WARNING", logger="hallsim.composite"):
                composite = Composite(
                    processes={"a": inner(1.0), "b": inner(b_start)},
                    rewire={"b/pool/ros": "a/pool/ros"},
                    semantic_validation=False,
                    **kw,
                )
            return composite, caplog.text

        composite, text = merged(5.0)
        assert float(composite.initial_state()["a/pool/ros"]) == 1.0
        assert "a/pool/ros starts at 1.0; b/pool/ros had 5.0" in text
        assert "starts at" not in merged(1.0)[1]
        composite, text = merged(5.0, initial={"a/pool/ros": 5.0})
        assert float(composite.initial_state()["a/pool/ros"]) == 5.0
        assert "starts at" not in text

    def test_subcomposite_with_incompatible_units_raises_on_merge(self):
        """Inner composites validate fine individually; merging onto one
        canonical path surfaces the unit conflict at merge time."""
        kg_inner = Composite(
            processes={"prod": ROSProducerKilograms()},
            topology={"prod": {"ros": "pool/ros"}},
            semantic_validation=False,
        )
        with pytest.raises(ValueError, match="Semantic validation failed"):
            Composite(
                processes={"a": self._inner_uM(), "b": kg_inner},
                rewire={"b/pool/ros": "a/pool/ros"},
            )

    def test_path_already_prefixed_is_not_double_prefixed(self):
        """Idempotence: a sub-composite that already prefixes its paths
        with its outer key is not prefixed twice."""
        pre_namespaced = Composite(
            processes={"prod": ROSProducerMicromolar()},
            topology={"prod": {"ros": "a/pool/ros"}},
            semantic_validation=False,
        )
        merged = Composite(
            processes={"a": pre_namespaced},
            semantic_validation=False,
        )
        assert merged.topology["a.prod"]["ros"] == ("a/pool/ros",)

    def test_mixed_process_and_composite_values(self):
        """A raw Process can sit alongside a Composite; the Process uses
        the caller-supplied topology arg."""
        merged = Composite(
            processes={
                "a": self._inner_uM(),
                "extra": ROSProducerMicromolar(),
            },
            topology={"extra": {"ros": "a/pool/ros"}},
            semantic_validation=False,
        )
        assert set(merged.processes) == {"a.prod", "extra"}
        assert merged.topology["extra"]["ros"] == ("a/pool/ros",)

    def test_unknown_value_type_raises_typeerror(self):
        with pytest.raises(TypeError, match="must be a Process or Composite"):
            Composite(processes={"bogus": 42})  # type: ignore[dict-item]

    def test_process_name_collision_raises(self):
        """Two raw Processes can't share the same outer name."""
        with pytest.raises(ValueError, match="name collision"):
            Composite(
                processes={
                    "x": ROSProducerMicromolar(),
                    # Same outer key reused — dict literal can't, but
                    # we simulate by using a sub-composite that produces
                    # the same merged name as a Process.
                },
                topology={"x": {"ros": "pool/ros"}},
            ) and Composite(
                processes={
                    "x": Composite(
                        processes={"x": ROSProducerMicromolar()},
                        topology={"x": {"ros": "pool/ros"}},
                        semantic_validation=False,
                    ),
                    "x.x": ROSProducerMicromolar(),
                },
                topology={"x.x": {"ros": "pool/ros"}},
                semantic_validation=False,
            )


# ═══════════════════════════════════════════════════════════════════════════
# analyze_composability — cross-composite overlap discovery
# ═══════════════════════════════════════════════════════════════════════════


class TestAnalyzeComposability:
    """Surfacing candidate overlaps across composites before merging."""

    def _ros_with_ontology(self) -> Composite:
        return Composite(
            processes={"prod": ROSProducerMicromolar()},  # has chebi ontology
            topology={"prod": {"ros": "pool/ros"}},
            semantic_validation=False,
        )

    def _ros_named_only(self) -> Composite:
        return Composite(
            processes={"prod": BareProducer()},  # no ontology on port
            topology={"prod": {"x": "pool/ros"}},
            semantic_validation=False,
        )

    def test_no_composites_returns_empty_report(self):
        report = analyze_composability()
        assert isinstance(report, ComposabilityReport)
        assert report.matches == ()
        assert report.suggested_rewire == {}

    def test_single_composite_returns_empty_report(self):
        report = analyze_composability(only=self._ros_with_ontology())
        assert report.matches == ()
        assert report.suggested_rewire == {}

    def test_shared_identifier_is_a_match_and_is_named(self):
        report = analyze_composability(
            eriq=self._ros_with_ontology(),
            dp14=self._ros_with_ontology(),
        )
        assert len(report.matches) == 1
        match = report.matches[0]
        assert (match.namespace, match.identifier) == ("chebi", "CHEBI:26523")
        assert match.path_a == "eriq/pool/ros"
        assert match.path_b == "dp14/pool/ros"

    def test_a_shared_name_is_not_a_match(self):
        report = analyze_composability(
            eriq=self._ros_named_only(),
            dp14=self._ros_named_only(),
        )
        assert report.matches == ()
        assert report.suggested_rewire == {}

    def test_a_complex_holding_the_molecule_is_not_the_molecule(self):
        class Bound(Process):
            def ports_schema(self):
                return {
                    "ros": Port(
                        role=PortRole.EVOLVED,
                        default=0.0,
                        annotations=(("hasPart", "chebi", "CHEBI:26523"),),
                    )
                }

            def derivative(self, t, state):
                return {"ros": jnp.asarray(0.0)}

        bound = Composite(
            processes={"prod": Bound()},
            topology={"prod": {"ros": "pool/ros"}},
            semantic_validation=False,
        )
        report = analyze_composability(
            eriq=self._ros_with_ontology(), dp14=bound
        )
        assert report.matches == ()
        assert report.suggested_rewire == {}
        (related,) = report.related
        assert (related.namespace, related.identifier) == (
            "chebi",
            "CHEBI:26523",
        )
        assert related.paths_a == (("eriq/pool/ros", "is"),)
        assert related.paths_b == (("dp14/pool/ros", "hasPart"),)
        assert report.identified == {"eriq": (1, 1), "dp14": (0, 1)}
        assert "eriq 1 of 1, dp14 0 of 1" in str(report)
        assert "dp14/pool/ros (hasPart)" in str(report)

    def test_a_match_the_semantic_check_refuses_is_not_a_rewire(self):
        """Two ports sharing one identifier and differing in another
        namespace: listed with the conflict, and left out of the rewire."""

        def sugar(chebi):
            class Sugar(Process):
                def ports_schema(self):
                    return {
                        "x": Port(
                            role=PortRole.EVOLVED,
                            default=0.0,
                            ontology={
                                "kegg.compound": "C00085",
                                "chebi": chebi,
                            },
                        )
                    }

                def derivative(self, t, state):
                    return {"x": jnp.asarray(0.0)}

            return Composite(
                processes={"p": Sugar()},
                topology={"p": {"x": "pool/f6p"}},
                semantic_validation=False,
            )

        report = analyze_composability(
            a=sugar("CHEBI:20935"), b=sugar("CHEBI:16084")
        )
        (match,) = report.matches
        assert match.conflict == ("chebi", "CHEBI:20935", "CHEBI:16084")
        assert report.suggested_rewire == {}
        assert "not merged: they differ on chebi" in str(report)
        agreeing = analyze_composability(
            a=sugar("CHEBI:20935"), b=sugar("CHEBI:20935")
        )
        assert agreeing.suggested_rewire == {"b/pool/f6p": "a/pool/f6p"}

    @staticmethod
    def _pool(role) -> Process:
        class Pool(Process):
            def ports_schema(self):
                return {
                    "x": Port(
                        role=role,
                        default=1.0,
                        ontology={"chebi": "CHEBI:15422"},
                    )
                }

            def derivative(self, t, state):
                writes = role in (PortRole.EVOLVED, PortRole.EXCLUSIVE)
                return {"x": jnp.asarray(0.0)} if writes else {}

            def assign(self, t, state):
                return {"x": jnp.asarray(1.0)}

        return Pool()

    def _atp(self, role) -> Composite:
        return Composite(
            processes={"p": self._pool(role)},
            topology={"p": {"x": "pool/atp"}},
            semantic_validation=False,
        )

    def test_a_path_set_by_a_rule_is_not_merged_onto_an_integrated_one(self):
        """One model computes the species by a rule, the other integrates
        it: the same entity, listed with the reason, and not a rewire."""
        report = analyze_composability(
            a=self._atp(PortRole.EVOLVED), b=self._atp(PortRole.ASSIGNED)
        )
        (match,) = report.matches
        assert match.conflict == ("role", "evolved", "assigned")
        assert report.suggested_rewire == {}
        assert "not merged: evolved in a, assigned in b" in str(report)
        reader = analyze_composability(
            a=self._atp(PortRole.ASSIGNED), b=self._atp(PortRole.INPUT)
        )
        assert reader.suggested_rewire == {"b/pool/atp": "a/pool/atp"}

    @pytest.mark.parametrize("role_a", list(PortRole))
    @pytest.mark.parametrize("role_b", list(PortRole))
    def test_the_ownership_rule_is_the_topology_check(self, role_a, role_b):
        """What the analyzer declines to merge is what construction
        refuses, for every pair of roles."""
        from hallsim.store import ownership_conflict, validate_topology

        procs = {"a": self._pool(role_a), "b": self._pool(role_b)}
        errors = validate_topology(
            procs, {"a": {"x": "pool/atp"}, "b": {"x": "pool/atp"}}
        )
        refused = any("conflict" in e for e in errors)
        assert (ownership_conflict({role_a}, {role_b}) is not None) == refused

    def test_three_composites_give_a_rewire_that_builds(self):
        """The third joins the first two only where it can share with
        both, and every redirect points at the canonical path itself."""
        parts = {
            "a": self._atp(PortRole.INPUT),
            "b": self._atp(PortRole.ASSIGNED),
            "c": self._atp(PortRole.EVOLVED),
            "d": self._atp(PortRole.INPUT),
        }
        report = analyze_composability(**parts)
        assert report.suggested_rewire == {
            "b/pool/atp": "a/pool/atp",
            "d/pool/atp": "a/pool/atp",
        }
        refused = {
            (m.composite_a, m.composite_b)
            for m in report.matches
            if m.conflict
        }
        assert refused == {("a", "c"), ("b", "c")}
        Composite(processes=parts, rewire=report.suggested_rewire)

    def test_the_merged_models_are_checked_without_raising(self):
        """The same entity in units that do not convert: the merge is
        suggested on the annotation, and the unit conflict comes back as
        an error of the report."""
        from hallsim.validation import check_composition

        class ROSByMass(Process):
            def ports_schema(self):
                return {
                    "ros": Port(
                        role=PortRole.EVOLVED,
                        default=0.0,
                        units="kg",
                        ontology={"chebi": "CHEBI:26523"},
                    )
                }

            def derivative(self, t, state):
                return {"ros": jnp.asarray(1.0)}

        by_mass = Composite(
            processes={"prod": ROSByMass()},
            topology={"prod": {"ros": "pool/ros"}},
            semantic_validation=False,
        )
        overlap, validation = check_composition(
            a=self._ros_with_ontology(), b=by_mass
        )
        assert overlap.suggested_rewire == {"b/pool/ros": "a/pool/ros"}
        (error,) = validation.errors
        assert error.category == "units" and "a/pool/ros" in error.message
        _, agreeing = check_composition(
            a=self._ros_with_ontology(), b=self._ros_with_ontology()
        )
        assert agreeing.is_valid

    def test_generic_species_ids_do_not_match_across_models(self):
        """Exported models all call their species ``species_N``."""

        def exported(n):
            names = [f"species_{i}" for i in range(n)]
            return Composite(
                processes={s: BareProducer() for s in names},
                topology={s: {"x": f"m/{s}"} for s in names},
                semantic_validation=False,
            )

        report = analyze_composability(m=exported(3), other=exported(12))
        assert report.matches == ()
        assert report.suggested_rewire == {}

    def test_one_identifier_on_two_paths_is_listed_without_a_rewire(self):
        """A molecule in two compartments: which pool to merge is not the
        analyzer's call."""
        two_pools = Composite(
            processes={
                "inside": ROSProducerMicromolar(),
                "outside": ROSProducerMicromolar(),
            },
            topology={
                "inside": {"ros": "cell/ros"},
                "outside": {"ros": "medium/ros"},
            },
            semantic_validation=False,
        )
        report = analyze_composability(
            eriq=self._ros_with_ontology(), dp14=two_pools
        )
        assert {m.path_b for m in report.matches} == {
            "dp14/cell/ros",
            "dp14/medium/ros",
        }
        assert report.suggested_rewire == {}

    def test_suggested_rewire_picks_first_kwarg_as_canonical(self):
        report = analyze_composability(
            eriq=self._ros_with_ontology(),
            dp14=self._ros_with_ontology(),
        )
        # eriq comes first → canonical
        assert report.suggested_rewire == {"dp14/pool/ros": "eriq/pool/ros"}

    def test_suggested_rewire_directly_usable_in_composite_merge(self):
        """End-to-end: analyzer suggestion → Composite rewire kwarg."""
        eriq = self._ros_with_ontology()
        dp14 = self._ros_with_ontology()
        report = analyze_composability(eriq=eriq, dp14=dp14)
        merged = Composite(
            processes={"eriq": eriq, "dp14": dp14},
            rewire=report.suggested_rewire,
            semantic_validation=False,
        )
        # Both writers now collapsed onto the canonical path
        assert merged.topology["eriq.prod"]["ros"] == ("eriq/pool/ros",)
        assert merged.topology["dp14.prod"]["ros"] == ("eriq/pool/ros",)
        assert merged.store_paths() == {"eriq/pool/ros"}


class TestEmptyValidationConfig:
    """``{}`` is the documented dict form with no overrides, so it has to
    mean defaults. Treating it as falsy turned the whole layer off in the one
    call that reads as asking for it."""

    @staticmethod
    def _conflicting():
        return (
            {"a": ROSProducerMicromolar(), "b": ROSProducerKilograms()},
            {"a": {"ros": "pool/ros"}, "b": {"ros": "pool/ros"}},
        )

    def test_empty_dict_still_validates(self):
        procs, topo = self._conflicting()
        with pytest.raises(ValueError, match="Semantic validation failed"):
            Composite(procs, topo, semantic_validation={})

    @pytest.mark.parametrize("opt_out", [False, None])
    def test_only_false_and_none_opt_out(self, opt_out):
        procs, topo = self._conflicting()
        assert Composite(procs, topo, semantic_validation=opt_out) is not None


class TestAffineUnitsAreRejected:
    """``conversion_factor`` returns a multiplier, and an affine unit has
    none: ``f(x) = ax + b`` returns ``a + b`` at 1, which is a scale for no
    value at all. The RHS applies it per port on every call."""

    @pytest.mark.parametrize(
        "pair", [("degC", "kelvin"), ("degF", "degC"), ("kelvin", "degC")]
    )
    def test_an_affine_pair_raises(self, pair):
        from hallsim.units import conversion_factor

        with pytest.raises(ValueError, match="affine"):
            conversion_factor(*pair)

    @pytest.mark.parametrize(
        "pair,expected",
        [
            (("uM", "mol/L"), 1e-6),
            (("day", "second"), 86400.0),
            (("kelvin", "kelvin"), 1.0),
            (("mm", "m"), 1e-3),
        ],
    )
    def test_ratio_scale_pairs_are_unaffected(self, pair, expected):
        from hallsim.units import conversion_factor

        assert conversion_factor(*pair) == pytest.approx(expected)

    def test_incompatible_dimensions_still_raise_as_such(self):
        from hallsim.units import conversion_factor

        with pytest.raises(ValueError, match="incompatible"):
            conversion_factor("uM", "second")


def test_an_edge_that_reads_the_path_it_drives_is_flagged():
    """A flux on a path driven by that same path is feedback by
    construction; the graph analyzer names it before a run does."""
    from hallsim.process import Port, PortRole, Process
    from hallsim.validation import GraphAnalyzer

    class SelfFlux(Process):
        def ports_schema(self):
            return {
                "source": Port(role=PortRole.INPUT, default=0.0),
                "target": Port(role=PortRole.EVOLVED, default=0.0),
            }

        def derivative(self, t, state):
            return {"target": 0.1 * state["source"]}

    results = GraphAnalyzer().analyze(
        {"edge": SelfFlux()},
        {"edge": {"source": "cell/x", "target": "cell/x"}},
    )
    assert any("feedback by construction" in r.message for r in results)
    clean = GraphAnalyzer().analyze(
        {"edge": SelfFlux()},
        {"edge": {"source": "cell/u", "target": "cell/x"}},
    )
    assert not any("feedback by construction" in r.message for r in clean)


class _Imported(Process):
    """A continuous member carrying the clock an importer would record."""

    native_time_seconds: float = 1.0
    native_time_source: str = "declared"

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

    def derivative(self, t, state):
        return {"x": -state["x"]}


def _advice(**members):
    return TimescaleAdvisor().check(members, {})


def test_undeclared_timescales_are_offered_from_the_source_units():
    """Members with no timescale solve as one group; the units their sources
    are written in are offered as the values to declare."""
    (found,) = _advice(
        hours=_Imported(native_time_seconds=3600.0),
        days=_Imported(native_time_seconds=86400.0),
    )
    assert found.level is Severity.WARNING
    assert found.category == "scheduling"
    assert "hours timescale=3600, days timescale=86400" in found.message
    report = CompositeValidator().validate(
        {
            "hours": _Imported(native_time_seconds=3600.0),
            "days": _Imported(native_time_seconds=86400.0),
        },
        {"hours": {"x": "hours/x"}, "days": {"x": "days/x"}},
    )
    assert found in report.warnings


def test_no_timescale_is_offered_where_the_units_say_nothing():
    """One shared unit separates nothing, a declared timescale needs no
    offer, and a unit the importer assumed is not evidence."""
    assert not _advice(
        a=_Imported(native_time_seconds=60.0),
        b=_Imported(native_time_seconds=60.0),
    )
    assert not _advice(
        a=_Imported(native_time_seconds=3600.0, timescale=3600.0),
        b=_Imported(native_time_seconds=86400.0, timescale=86400.0),
    )
    assert not _advice(
        a=_Imported(native_time_seconds=3600.0),
        b=_Imported(native_time_seconds=1.0, native_time_source="assumed"),
    )
