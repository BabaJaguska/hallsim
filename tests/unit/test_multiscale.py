"""Tests for multi-timescale / hybrid discrete-continuous composites.

Covers:
- ProcessKind enum and kind field
- Timescale declaration
- LATCHED port role
- DISCRETE process with update()
- EVENT process with condition() / handler()
- Topology validation: kind/role checks
- CONTINUOUS-only composites (the simplest case)
"""

from __future__ import annotations

import logging

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallsim.composite import Composite
from hallsim.process import Port, PortRole, Process, ProcessKind
from hallsim.store import validate_topology

# ═══════════════════════════════════════════════════════════════════════════
# Toy processes for testing
# ═══════════════════════════════════════════════════════════════════════════


class ContinuousDecay(Process):
    """Plain continuous process — first-order decay."""

    rate: float = 0.1

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=1.0, units="uM")}

    def derivative(self, t, state):
        return {"x": -self.rate * state["x"]}


class FastKinetics(Process):
    """Continuous process with explicit timescale."""

    kind: ProcessKind = ProcessKind.CONTINUOUS
    timescale: float = eqx.field(static=True, default=1.0)
    rate: float = 0.1

    def ports_schema(self):
        return {"ros": Port(role=PortRole.EVOLVED, default=0.0, units="uM")}

    def derivative(self, t, state):
        return {"ros": jnp.asarray(self.rate)}


class SlowDrift(Process):
    """Continuous process with slow timescale."""

    kind: ProcessKind = ProcessKind.CONTINUOUS
    timescale: float = eqx.field(static=True, default=86400.0 * 30)  # ~month
    rate: float = 1e-7

    def ports_schema(self):
        return {
            "methylation": Port(
                role=PortRole.EVOLVED, default=0.0, units="dimensionless"
            ),
            "ros": Port(role=PortRole.INPUT, default=0.0, units="uM"),
        }

    def derivative(self, t, state):
        return {"methylation": self.rate * (1.0 + state["ros"])}


class DivisionCheck(Process):
    """Discrete process: checks if cell should divide."""

    kind: ProcessKind = ProcessKind.DISCRETE
    dt_step: float = eqx.field(static=True, default=86400.0)  # once per day

    def ports_schema(self):
        return {
            "cell_count": Port(
                role=PortRole.LATCHED, default=1.0, units="cells"
            ),
            "damage": Port(
                role=PortRole.INPUT, default=0.0, units="dimensionless"
            ),
        }

    def update(self, t, state):
        can_divide = state["damage"] < 0.8
        return {"cell_count": jnp.where(can_divide, state["cell_count"], 0.0)}


class SenescenceEntry(Process):
    """Event process: triggers senescence on high p53."""

    kind: ProcessKind = ProcessKind.EVENT

    def ports_schema(self):
        return {
            "p53": Port(role=PortRole.INPUT, default=0.0, units="uM"),
            "senescent": Port(
                role=PortRole.LATCHED, default=0.0, units="dimensionless"
            ),
        }

    def condition(self, t, state):
        return state["p53"] > 0.9

    def handler(self, t, state):
        return {"senescent": 1.0 - state["senescent"]}


# ═══════════════════════════════════════════════════════════════════════════
# Bad processes for validation testing
# ═══════════════════════════════════════════════════════════════════════════


class BadContinuousWithLatched(Process):
    """Invalid: continuous process trying to write a LATCHED port."""

    kind: ProcessKind = ProcessKind.CONTINUOUS

    def ports_schema(self):
        return {"x": Port(role=PortRole.LATCHED, default=0.0)}

    def derivative(self, t, state):
        return {"x": jnp.asarray(0.1)}


class BadDiscreteWithEvolved(Process):
    """Invalid: discrete process trying to write an EVOLVED port."""

    kind: ProcessKind = ProcessKind.DISCRETE
    dt_step: float = eqx.field(static=True, default=100.0)

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=0.0)}

    def update(self, t, state):
        return {"x": jnp.asarray(1.0)}


class BadEventWithExclusive(Process):
    """Invalid: event process trying to write an EXCLUSIVE port."""

    kind: ProcessKind = ProcessKind.EVENT

    def ports_schema(self):
        return {"x": Port(role=PortRole.EXCLUSIVE, default=0.0)}

    def condition(self, t, state):
        return True

    def handler(self, t, state):
        return {"x": jnp.asarray(1.0)}


class BadDiscreteNoDtStep(Process):
    """Invalid: discrete process without dt_step."""

    kind: ProcessKind = ProcessKind.DISCRETE

    def ports_schema(self):
        return {"x": Port(role=PortRole.LATCHED, default=0.0)}

    def update(self, t, state):
        return {"x": jnp.asarray(1.0)}


class LatchedEvolvedConflict(Process):
    """A continuous process that writes EVOLVED to a path that another
    process has as LATCHED — used to test cross-process conflicts."""

    kind: ProcessKind = ProcessKind.CONTINUOUS

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=0.0)}

    def derivative(self, t, state):
        return {"x": jnp.asarray(0.1)}


# ═══════════════════════════════════════════════════════════════════════════
# Tests: ProcessKind and basic properties
# ═══════════════════════════════════════════════════════════════════════════


class TestProcessKind:
    def test_default_kind_is_continuous(self):
        proc = ContinuousDecay()
        assert proc.kind == ProcessKind.CONTINUOUS

    def test_discrete_kind(self):
        proc = DivisionCheck()
        assert proc.kind == ProcessKind.DISCRETE

    def test_event_kind(self):
        proc = SenescenceEntry()
        assert proc.kind == ProcessKind.EVENT

    def test_timescale_default_none(self):
        proc = ContinuousDecay()
        assert proc.timescale is None

    def test_timescale_declared(self):
        proc = FastKinetics()
        assert proc.timescale == 1.0

    def test_dt_step_default_none(self):
        proc = ContinuousDecay()
        assert proc.dt_step is None

    def test_dt_step_declared(self):
        proc = DivisionCheck()
        assert proc.dt_step == 86400.0


# ═══════════════════════════════════════════════════════════════════════════
# Tests: LATCHED port role
# ═══════════════════════════════════════════════════════════════════════════


class TestLatchedPort:
    def test_latched_port_exists(self):
        proc = DivisionCheck()
        schema = proc.ports_schema()
        assert schema["cell_count"].role == PortRole.LATCHED

    def test_latched_ports_helper(self):
        proc = DivisionCheck()
        latched = proc.ports_with_role(PortRole.LATCHED)
        assert "cell_count" in latched
        assert "damage" not in latched

    def test_latched_in_output_port_names(self):
        proc = DivisionCheck()
        output = proc.output_port_names()
        assert "cell_count" in output
        assert "damage" not in output


# ═══════════════════════════════════════════════════════════════════════════
# Tests: Process interface methods
# ═══════════════════════════════════════════════════════════════════════════


class TestProcessInterfaces:
    def test_continuous_derivative(self):
        proc = ContinuousDecay()
        result = proc.derivative(0.0, {"x": jnp.array(2.0)})
        assert jnp.isclose(result["x"], -0.2)

    def test_discrete_update(self):
        proc = DivisionCheck()
        result = proc.update(
            0.0,
            {
                "cell_count": jnp.array(1.0),
                "damage": jnp.array(0.5),
            },
        )
        assert "cell_count" in result
        # damage < 0.8 so can_divide = True, delta = cell_count = 1.0
        assert jnp.isclose(result["cell_count"], 1.0)

    def test_discrete_update_high_damage(self):
        proc = DivisionCheck()
        result = proc.update(
            0.0,
            {
                "cell_count": jnp.array(1.0),
                "damage": jnp.array(0.9),
            },
        )
        # damage >= 0.8 so can_divide = False, delta = 0.0
        assert jnp.isclose(result["cell_count"], 0.0)

    def test_event_condition_false(self):
        proc = SenescenceEntry()
        assert not proc.condition(
            0.0,
            {
                "p53": jnp.array(0.5),
                "senescent": jnp.array(0.0),
            },
        )

    def test_event_condition_true(self):
        proc = SenescenceEntry()
        assert proc.condition(
            0.0,
            {
                "p53": jnp.array(0.95),
                "senescent": jnp.array(0.0),
            },
        )

    def test_event_handler(self):
        proc = SenescenceEntry()
        result = proc.handler(
            0.0,
            {
                "p53": jnp.array(0.95),
                "senescent": jnp.array(0.0),
            },
        )
        assert jnp.isclose(result["senescent"], 1.0)

    def test_continuous_raises_on_update(self):
        proc = ContinuousDecay()
        with pytest.raises(NotImplementedError):
            proc.update(0.0, {"x": jnp.array(1.0)})

    def test_continuous_raises_on_condition(self):
        proc = ContinuousDecay()
        with pytest.raises(NotImplementedError):
            proc.condition(0.0, {"x": jnp.array(1.0)})

    def test_discrete_raises_on_derivative(self):
        proc = DivisionCheck()
        with pytest.raises(NotImplementedError):
            proc.derivative(
                0.0, {"cell_count": jnp.array(1.0), "damage": jnp.array(0.0)}
            )


# ═══════════════════════════════════════════════════════════════════════════
# Tests: Metadata
# ═══════════════════════════════════════════════════════════════════════════


class TestMetadata:
    def test_metadata_contract(self):
        div_meta = DivisionCheck().metadata()
        assert div_meta["kind"] == "discrete"
        assert div_meta["dt_step"] == 86400.0
        assert FastKinetics().metadata()["timescale"] == 1.0
        assert ContinuousDecay().metadata()["kind"] == "continuous"

    def test_metadata_omits_none_timescale(self):
        proc = ContinuousDecay()
        meta = proc.metadata()
        assert "timescale" not in meta


# ═══════════════════════════════════════════════════════════════════════════
# Tests: Topology validation — kind/role compatibility
# ═══════════════════════════════════════════════════════════════════════════


class TestKindRoleValidation:
    def test_continuous_with_latched_is_error(self):
        errors = validate_topology(
            {"bad": BadContinuousWithLatched()},
            {"bad": {"x": "pool/x"}},
        )
        assert any("CONTINUOUS" in e and "LATCHED" in e for e in errors)

    def test_discrete_with_evolved_is_error(self):
        errors = validate_topology(
            {"bad": BadDiscreteWithEvolved()},
            {"bad": {"x": "pool/x"}},
        )
        assert any("DISCRETE" in e and "EVOLVED" in e for e in errors)

    def test_event_with_exclusive_is_error(self):
        errors = validate_topology(
            {"bad": BadEventWithExclusive()},
            {"bad": {"x": "pool/x"}},
        )
        assert any("EVENT" in e and "EXCLUSIVE" in e for e in errors)

    def test_discrete_without_dt_step_is_error(self):
        errors = validate_topology(
            {"bad": BadDiscreteNoDtStep()},
            {"bad": {"x": "pool/x"}},
        )
        assert any("dt_step" in e for e in errors)

    def test_latched_evolved_coexist_on_same_path(self):
        """LATCHED + EVOLVED on the same store path is *allowed*: the
        CONTINUOUS process owns the derivative, the EVENT/DISCRETE
        process applies a one-shot scatter-add delta when fired (e.g.
        a kick at t=10). EXCLUSIVE constrains derivative ownership, not
        state mutation by an event. See ``KickEvent`` for the canonical
        use case and store.py's ``validate_topology`` for the rationale."""
        errors = validate_topology(
            {
                "discrete": DivisionCheck(),
                "continuous": LatchedEvolvedConflict(),
            },
            {
                "discrete": {"cell_count": "pool/x", "damage": "pool/damage"},
                "continuous": {"x": "pool/x"},
            },
        )
        # Should validate without coexistence errors; any errors that
        # remain must be unrelated to the LATCHED ↔ EVOLVED pairing.
        assert not any(
            "LATCHED" in e and "EVOLVED" in e for e in errors
        ), errors

    def test_mixed_valid_composition(self):
        """A valid mix of continuous + discrete + event processes."""
        errors = validate_topology(
            {
                "fast": FastKinetics(),
                "slow": SlowDrift(),
                "div": DivisionCheck(),
                "sen": SenescenceEntry(),
            },
            {
                "fast": {"ros": "cell/ROS"},
                "slow": {"methylation": "cell/methylation", "ros": "cell/ROS"},
                "div": {
                    "cell_count": "pop/count",
                    "damage": "cell/methylation",
                },
                "sen": {"p53": "cell/p53", "senescent": "cell/senescent"},
            },
        )
        assert len(errors) == 0


# ═══════════════════════════════════════════════════════════════════════════
# Tests: Composite with mixed process kinds
# ═══════════════════════════════════════════════════════════════════════════


class TestCompositeWithMixedKinds:
    def test_composite_builds_with_mixed_kinds(self):
        """Composite should accept a mix of kinds without raising."""
        composite = Composite(
            processes={
                "fast": FastKinetics(),
                "div": DivisionCheck(),
                "sen": SenescenceEntry(),
            },
            topology={
                "fast": {"ros": "cell/ROS"},
                "div": {"cell_count": "pop/count", "damage": "cell/damage"},
                "sen": {"p53": "cell/p53", "senescent": "cell/senescent"},
            },
        )
        assert "fast" in composite.processes
        assert "div" in composite.processes
        assert "sen" in composite.processes

    def test_composite_initial_state_includes_latched(self):
        """LATCHED ports should appear in the initial state."""
        composite = Composite(
            processes={
                "div": DivisionCheck(),
                "sen": SenescenceEntry(),
            },
            topology={
                "div": {"cell_count": "pop/count", "damage": "cell/damage"},
                "sen": {"p53": "cell/p53", "senescent": "cell/senescent"},
            },
        )
        state = composite.initial_state()
        assert "pop/count" in state
        assert "cell/senescent" in state
        assert jnp.isclose(state["pop/count"], 1.0)
        assert jnp.isclose(state["cell/senescent"], 0.0)

    def test_composite_rejects_invalid_kind_role(self):
        """Composite should reject continuous process with LATCHED port."""
        with pytest.raises(ValueError, match="LATCHED"):
            Composite(
                processes={"bad": BadContinuousWithLatched()},
                topology={"bad": {"x": "pool/x"}},
            )


# ═══════════════════════════════════════════════════════════════════════════
# Tests: continuous-only composites (the simplest case)
# ═══════════════════════════════════════════════════════════════════════════


class TestContinuousOnly:
    def test_rhs_solves_continuous_only(self):
        """build_rhs() on a CONTINUOUS-only composite."""
        composite = Composite(
            processes={"decay": ContinuousDecay()},
            topology={"decay": {"x": "pool/x"}},
        )
        rhs, keys = composite.build_rhs()
        y_vec = composite.flatten(composite.initial_state(), keys)
        dy = composite.unflatten(rhs(0.0, y_vec), keys)
        assert "pool/x" in dy
        assert jnp.isclose(dy["pool/x"], -0.1)  # -rate * x = -0.1 * 1.0

    def test_evolved_ports_helper(self):
        proc = ContinuousDecay()
        assert "x" in proc.ports_with_role(PortRole.EVOLVED)

    def test_output_port_names_for_continuous(self):
        proc = ContinuousDecay()
        assert proc.output_port_names() == {"x"}


# ═══════════════════════════════════════════════════════════════════════════
# Additional toy processes for Scheduler testing
# ═══════════════════════════════════════════════════════════════════════════


class ConstantProduction(Process):
    """Constant production: dx/dt = +rate. Abstains on the pool's value."""

    kind: ProcessKind = ProcessKind.CONTINUOUS
    timescale: float = eqx.field(static=True, default=1.0)
    rate: float = 1.0

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=None, units="uM")}

    def derivative(self, t, state):
        return {"x": jnp.asarray(self.rate)}


class SimpleDecay(Process):
    """First-order decay: dx/dt = -rate * x."""

    kind: ProcessKind = ProcessKind.CONTINUOUS
    timescale: float = eqx.field(static=True, default=1.0)
    rate: float = 0.1

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=10.0, units="uM")}

    def derivative(self, t, state):
        return {"x": -self.rate * state["x"]}


class SlowGrowth(Process):
    """Slow linear growth on a different variable."""

    kind: ProcessKind = ProcessKind.CONTINUOUS
    timescale: float = eqx.field(static=True, default=1000.0)
    rate: float = 0.001

    def ports_schema(self):
        return {
            "y": Port(
                role=PortRole.EVOLVED, default=0.0, units="dimensionless"
            )
        }

    def derivative(self, t, state):
        return {"y": jnp.asarray(self.rate)}


class ThresholdLatch(Process):
    """Event: sets flag when x exceeds threshold."""

    kind: ProcessKind = ProcessKind.EVENT
    threshold: float = 5.0

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.INPUT, default=0.0, units="uM"),
            "flag": Port(
                role=PortRole.LATCHED, default=0.0, units="dimensionless"
            ),
        }

    def condition(self, t, state):
        return state["x"] > self.threshold

    def handler(self, t, state):
        return {"flag": 1.0 - state["flag"]}


class PeriodicCounter(Process):
    """Discrete: increments counter every dt_step."""

    kind: ProcessKind = ProcessKind.DISCRETE
    dt_step: float = eqx.field(static=True, default=10.0)

    def ports_schema(self):
        return {
            "count": Port(
                role=PortRole.LATCHED, default=0.0, units="dimensionless"
            ),
        }

    def update(self, t, state):
        return {"count": jnp.asarray(1.0)}


class ThresholdGate(Process):
    """Discrete: flag <- (x > threshold), written as a delta."""

    kind: ProcessKind = ProcessKind.DISCRETE
    dt_step: float = eqx.field(static=True, default=1.0)
    threshold: float = 5.0

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.INPUT, default=0.0, units="uM"),
            "flag": Port(
                role=PortRole.LATCHED, default=0.0, units="dimensionless"
            ),
        }

    def update(self, t, state):
        return {
            "flag": jnp.where(state["x"] > self.threshold, 1.0, 0.0)
            - state["flag"]
        }


class FlagDrivenProduction(Process):
    """Continuous: dy/dt = flag, reading a LATCHED path as input."""

    kind: ProcessKind = ProcessKind.CONTINUOUS
    timescale: float = eqx.field(static=True, default=1.0)

    def ports_schema(self):
        return {
            "flag": Port(
                role=PortRole.INPUT, default=0.0, units="dimensionless"
            ),
            "y": Port(role=PortRole.EVOLVED, default=0.0, units="uM"),
        }

    def derivative(self, t, state):
        return {"y": state["flag"]}


# ═══════════════════════════════════════════════════════════════════════════
# Tests: Composite extensions (Phase 2)
# ═══════════════════════════════════════════════════════════════════════════


class TestCompositeFiltering:
    def test_continuous_processes(self):
        composite = Composite(
            processes={
                "fast": FastKinetics(),
                "div": DivisionCheck(),
                "sen": SenescenceEntry(),
            },
            topology={
                "fast": {"ros": "cell/ROS"},
                "div": {"cell_count": "pop/count", "damage": "cell/damage"},
                "sen": {"p53": "cell/p53", "senescent": "cell/senescent"},
            },
        )
        cont = composite.continuous_processes()
        assert set(cont.keys()) == {"fast"}

    def test_discrete_processes(self):
        composite = Composite(
            processes={
                "fast": FastKinetics(),
                "div": DivisionCheck(),
            },
            topology={
                "fast": {"ros": "cell/ROS"},
                "div": {"cell_count": "pop/count", "damage": "cell/damage"},
            },
        )
        disc = composite.discrete_processes()
        assert set(disc.keys()) == {"div"}

    def test_event_processes(self):
        composite = Composite(
            processes={
                "fast": FastKinetics(),
                "sen": SenescenceEntry(),
            },
            topology={
                "fast": {"ros": "cell/ROS"},
                "sen": {"p53": "cell/p53", "senescent": "cell/senescent"},
            },
        )
        evts = composite.event_processes()
        assert set(evts.keys()) == {"sen"}


class TestAutoGroups:
    def test_single_timescale_one_group(self):
        composite = Composite(
            processes={
                "a": FastKinetics(timescale=1.0),
                "b": FastKinetics(timescale=10.0),
            },
            topology={"a": {"ros": "cell/ROS_a"}, "b": {"ros": "cell/ROS_b"}},
        )
        groups = composite.auto_groups()
        # Within 100x → same group
        assert len(groups) == 1
        group_members = list(groups.values())[0]
        assert set(group_members) == {"a", "b"}

    def test_two_timescales_two_groups(self):
        composite = Composite(
            processes={
                "fast": FastKinetics(timescale=1.0),
                "slow": SlowDrift(timescale=86400.0 * 30),
            },
            topology={
                "fast": {"ros": "cell/ROS"},
                "slow": {"methylation": "cell/meth", "ros": "cell/ROS"},
            },
        )
        groups = composite.auto_groups()
        assert len(groups) == 2
        # Verify processes are in different groups
        all_members = [set(v) for v in groups.values()]
        assert {"fast"} in all_members
        assert {"slow"} in all_members

    def test_pure_source_drives_without_being_driven(self):
        """A ``reads_value=False`` port writes without reading, so it drives
        the group it feeds and is driven by none.

        Counting it as a reader makes it appear driven by anything writing the
        same path — here a mutual dependency, which the cycle branch resolves
        by falling back to timescale order. The source is deliberately the
        *slower* process so that fallback gives the wrong answer: driver last.
        """

        class PureSource(Process):
            timescale: float = eqx.field(static=True, default=1.0e7)
            rate: float = 0.5

            def ports_schema(self):
                return {
                    "out": Port(
                        role=PortRole.EVOLVED,
                        default=1.0,
                        reads_value=False,
                    )
                }

            def derivative(self, t, state):
                return {"out": self.rate}

        class DrivenPool(Process):
            timescale: float = eqx.field(static=True, default=1.0)
            k: float = 0.1

            def ports_schema(self):
                return {
                    "shared": Port(role=PortRole.EVOLVED, default=1.0),
                    "own": Port(role=PortRole.EVOLVED, default=1.0),
                }

            def derivative(self, t, state):
                return {
                    "shared": -self.k * state["shared"],
                    "own": self.k * state["shared"],
                }

        composite = Composite(
            processes={"src": PureSource(), "sink": DrivenPool()},
            topology={
                "src": {"out": "cell/signal"},
                "sink": {"shared": "cell/signal", "own": "cell/own"},
            },
        )
        groups = composite.auto_groups()
        assert len(groups) == 2
        order = [
            next(iter(procs)) for procs in groups.values() if len(procs) == 1
        ]
        assert order.index("src") < order.index("sink")

    def test_no_timescale_default_group(self):
        composite = Composite(
            processes={"a": ContinuousDecay(), "b": ContinuousDecay()},
            topology={"a": {"x": "pool/a"}, "b": {"x": "pool/b"}},
        )
        groups = composite.auto_groups()
        assert "default" in groups
        assert set(groups["default"]) == {"a", "b"}

    def test_mixed_declared_undeclared(self):
        composite = Composite(
            processes={
                "fast": FastKinetics(timescale=1.0),
                "plain": ContinuousDecay(),  # no timescale
            },
            topology={
                "fast": {"ros": "cell/ROS"},
                "plain": {"x": "pool/x"},
            },
        )
        groups = composite.auto_groups()
        # fast → group_0, plain → default
        all_members = []
        for v in groups.values():
            all_members.extend(v)
        assert "fast" in all_members
        assert "plain" in all_members

    def test_no_continuous_empty_groups(self):
        composite = Composite(
            processes={"div": DivisionCheck()},
            topology={
                "div": {"cell_count": "pop/count", "damage": "cell/damage"}
            },
        )
        groups = composite.auto_groups()
        assert groups == {}


class TestBuildGroupRHS:
    def test_group_rhs_only_includes_named_processes(self):
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=1.0),
                "decay": SimpleDecay(rate=0.1),
            },
            topology={
                "prod": {"x": "pool/x"},
                "decay": {"x": "pool/x"},
            },
        )
        # Build RHS for only production
        rhs, keys = composite.build_rhs(["prod"])
        y_vec = composite.flatten({"pool/x": jnp.array(10.0)}, keys)
        dy = composite.unflatten(rhs(0.0, y_vec), keys)
        # Only production contributes, not decay
        assert jnp.isclose(dy["pool/x"], 1.0)

    def test_group_rhs_matches_full_rhs_for_all(self):
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=1.0),
                "decay": SimpleDecay(rate=0.1),
            },
            topology={
                "prod": {"x": "pool/x"},
                "decay": {"x": "pool/x"},
            },
        )
        full_rhs, keys = composite.build_rhs()
        group_rhs, _ = composite.build_rhs(["prod", "decay"])
        y_vec = composite.flatten({"pool/x": jnp.array(5.0)}, keys)
        dy_full = composite.unflatten(full_rhs(0.0, y_vec), keys)
        dy_group = composite.unflatten(group_rhs(0.0, y_vec), keys)
        assert jnp.isclose(dy_full["pool/x"], dy_group["pool/x"])


# ═══════════════════════════════════════════════════════════════════════════
# Tests: Scheduler (Phase 3)
# ═══════════════════════════════════════════════════════════════════════════

from hallsim.config import DEFAULT_NEWTON_ATOL
from hallsim.scheduler import Scheduler, SchedulerResult


class TestSchedulerBasic:
    def test_single_continuous_process(self):
        """Scheduler degrades to one Diffrax solve for a single continuous group."""
        composite = Composite(
            processes={"decay": SimpleDecay(rate=0.1)},
            topology={"decay": {"x": "pool/x"}},
        )
        scheduler = Scheduler()
        result = scheduler.run(composite, t_span=(0.0, 10.0), macro_dt=1.0)
        assert result.ts[0] == 0.0
        assert result.ts[-1] == 10.0
        # Exponential decay: x(t) = 10 * exp(-0.1t)
        # At t=10: x ≈ 10 * exp(-1) ≈ 3.68
        final_x = result.get("pool/x")[-1]
        expected = 10.0 * jnp.exp(-0.1 * 10.0)
        assert jnp.allclose(final_x, expected, atol=0.05)

    def test_two_continuous_additive(self):
        """Two continuous processes writing to same path (additive)."""
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=1.0),
                "decay": SimpleDecay(rate=0.1),
            },
            topology={
                "prod": {"x": "pool/x"},
                "decay": {"x": "pool/x"},
            },
        )
        scheduler = Scheduler()
        result = scheduler.run(composite, t_span=(0.0, 50.0), macro_dt=1.0)
        # Steady state: dx/dt = rate - decay*x = 0 → x = rate/decay = 10
        final_x = result.get("pool/x")[-1]
        assert jnp.allclose(final_x, 10.0, atol=0.5)

    def test_result_structure(self):
        composite = Composite(
            processes={"decay": SimpleDecay()},
            topology={"decay": {"x": "pool/x"}},
        )
        scheduler = Scheduler()
        result = scheduler.run(composite, t_span=(0.0, 5.0), macro_dt=1.0)
        assert isinstance(result, SchedulerResult)
        assert isinstance(result.ts, jnp.ndarray)
        assert isinstance(result.ys, jnp.ndarray)
        assert isinstance(result.keys, list)
        assert isinstance(result.events, list)
        assert "pool/x" in result
        assert len(result.ts) == len(result.get("pool/x"))


class TestAdjointSelection:
    """Forward-mode differentiation through Scheduler.run must work with the
    default Scheduler — diffrax's default adjoint is a custom_vjp and cannot
    be jvp'd, so the Scheduler picks ForwardMode when it sees a JVP trace."""

    def _loss(self, sched, rate):
        comp = Composite(
            processes={"prod": ConstantProduction(), "decay": SimpleDecay()},
            topology={"prod": {"x": "pool/x"}, "decay": {"x": "pool/x"}},
        )
        c = eqx.tree_at(lambda c: c.processes["prod"].rate, comp, rate)
        return sched.run(c, t_span=(0.0, 10.0), macro_dt=10.0).get("pool/x")[
            -1
        ]

    def test_jvp_works_with_default_scheduler(self):
        sched = Scheduler()
        value, tangent = jax.jvp(
            lambda r: self._loss(sched, r), (1.0,), (1.0,)
        )
        assert jnp.isfinite(value) and jnp.isfinite(tangent)
        assert abs(float(tangent)) > 0.0

    def test_forward_and_reverse_agree(self):
        sched = Scheduler()
        _, tangent = jax.jvp(lambda r: self._loss(sched, r), (1.0,), (1.0,))
        grad = jax.grad(lambda r: self._loss(sched, r))(1.0)
        assert jnp.allclose(tangent, grad, rtol=1e-6)

    def test_explicit_adjoint_is_not_overridden(self):
        """Asking for an adjoint means getting it, including its limits."""
        sched = Scheduler(adjoint=dfx.RecursiveCheckpointAdjoint())
        with pytest.raises(TypeError, match="custom_vjp"):
            jax.jvp(lambda r: self._loss(sched, r), (1.0,), (1.0,))

    def test_a_long_solve_sizes_its_checkpoints_from_an_eager_run(
        self, monkeypatch
    ):
        """An error-controlled group stores ``ADAPTIVE_CHECKPOINTS`` until an
        eager solve of it has taken more steps than that; the gradient that
        follows stores a multiple of the steps taken, so its reverse pass
        does not recompute the forward one between a few checkpoints. A
        short solve keeps the default, and the gradient is the same either
        way."""
        import hallsim.scheduler as scheduler_module
        from hallsim.config import (
            ADAPTIVE_CHECKPOINTS,
            CHECKPOINT_STEP_HEADROOM,
        )

        class _Spin(Process):
            rate: float = 1.0

            def ports_schema(self):
                return {
                    "x": Port(role=PortRole.EVOLVED, default=1.0),
                    "y": Port(role=PortRole.EVOLVED, default=0.0),
                }

            def derivative(self, t, state):
                return {
                    "x": -self.rate * state["y"],
                    "y": self.rate * state["x"],
                }

        comp = Composite(
            processes={"s": _Spin()},
            topology={"s": {"x": "s/x", "y": "s/y"}},
            semantic_validation=False,
        )
        seen = []
        real = scheduler_module.dfx.diffeqsolve

        def spy(*args, **kwargs):
            seen.append(kwargs["adjoint"].checkpoints)
            return real(*args, **kwargs)

        monkeypatch.setattr(scheduler_module.dfx, "diffeqsolve", spy)

        def end(sched, rate, t1):
            c = comp.with_params({"s.rate": rate})
            return sched.run(c, t_span=(0.0, t1), macro_dt=t1).get("s/x")[-1]

        # Routed like the measured one below, but never run eagerly.
        unmeasured = Scheduler()
        unmeasured.warm_up(comp, (0.0, 200.0), macro_dt=200.0)
        cold = jax.grad(lambda r: end(unmeasured, r, 200.0))(1.0)
        assert seen[-1] == ADAPTIVE_CHECKPOINTS

        sched = Scheduler()
        res = sched.run(comp, t_span=(0.0, 200.0), macro_dt=200.0)
        steps = int(res.stats["default"]["num_solver_steps"])
        assert steps > ADAPTIVE_CHECKPOINTS
        warm = jax.grad(lambda r: end(sched, r, 200.0))(1.0)
        assert seen[-1] == CHECKPOINT_STEP_HEADROOM * steps
        assert jnp.allclose(warm, cold, rtol=1e-9)

        # A longer solve within what is stored leaves the count, and so the
        # compiled gradient, as it is.
        longer = sched.run(
            comp.with_params({"s.rate": 1.5}),
            t_span=(0.0, 200.0),
            macro_dt=200.0,
        )
        assert steps < int(longer.stats["default"]["num_solver_steps"])
        jax.grad(lambda r: end(sched, r, 200.0))(1.0)
        assert seen[-1] == CHECKPOINT_STEP_HEADROOM * steps

        sched.run(comp, t_span=(0.0, 1.0), macro_dt=1.0)
        jax.grad(lambda r: end(sched, r, 1.0))(1.0)
        assert seen[-1] == ADAPTIVE_CHECKPOINTS


class TestSolveStatus:
    """``result.ok`` and the SOLVE FAILED report, scalar and batched."""

    def _composite(self):
        return Composite(
            processes={"decay": SimpleDecay(rate=0.1)},
            topology={"decay": {"x": "pool/x"}},
        )

    def test_ok_true_on_success(self):
        result = Scheduler().run(
            self._composite(), t_span=(0.0, 10.0), macro_dt=1.0
        )
        assert bool(result.ok)

    def test_ok_false_on_failure(self):
        result = Scheduler(max_steps=4, throw=False).run(
            self._composite(), t_span=(0.0, 10.0), macro_dt=10.0
        )
        assert not bool(result.ok)

    def test_ok_is_per_member_under_vmap(self):
        """A batch where one member fails: ok carries the batch axis."""
        comp = self._composite()
        sched = Scheduler(max_steps=64, throw=False)

        def run(rate):
            c = eqx.tree_at(lambda c: c.processes["decay"].rate, comp, rate)
            return sched.run(c, t_span=(0.0, 10.0), macro_dt=10.0).ok

        ok = jax.jit(jax.vmap(run))(jnp.array([0.1, jnp.nan, 0.1]))
        assert [bool(v) for v in ok] == [True, False, True]

    def test_successful_batch_reports_nothing(self, caplog):
        """Under vmap the lax.cond degrades to a select and both branches run —
        a batch that solved must not log SOLVE FAILED."""
        comp = self._composite()
        sched = Scheduler()

        def run(rate):
            c = eqx.tree_at(lambda c: c.processes["decay"].rate, comp, rate)
            return sched.run(c, t_span=(0.0, 10.0), macro_dt=1.0).get("pool/x")

        with caplog.at_level(logging.ERROR, logger="hallsim.scheduler"):
            ys = jax.jit(jax.vmap(run))(jnp.array([0.1, 0.2, 0.3]))
        assert jnp.isfinite(ys).all()
        assert "SOLVE FAILED" not in caplog.text

    def test_diagnosis_is_carried_as_data(self):
        """The worst-state summary survives jit/vmap, where an in-graph debug
        callback's output would be dropped."""
        comp = self._composite()
        sched = Scheduler(max_steps=64, throw=False)

        def run(rate):
            c = eqx.tree_at(lambda c: c.processes["decay"].rate, comp, rate)
            out = sched.run(c, t_span=(0.0, 10.0), macro_dt=10.0)
            d = out.stats["diagnosis"]
            return d["worst_state_index"], d["any_nonfinite"], out.ok

        idx, nonfinite, ok = jax.jit(jax.vmap(run))(
            jnp.array([0.1, jnp.nan, 0.1])
        )
        result = sched.run(comp, t_span=(0.0, 10.0), macro_dt=10.0)
        assert result.keys[int(idx[0])] == "pool/x"
        assert [bool(v) for v in nonfinite] == [False, True, False]
        assert [bool(v) for v in ok] == [True, False, True]

    @pytest.mark.xfail(
        strict=True,
        reason="Known failure, in the defect worklist. A "
        "batched run traces, so stiffness cannot be measured and the fallback "
        "takes the implicit solver; a solo run measures and takes the "
        "explicit one. Same problem, two solvers, 1.1e-4 apart. Closing it "
        "means recording the verdict where concrete parameters still exist — "
        "composite construction. Remove this marker when that lands.",
    )
    def test_batched_matches_solo(self):
        comp = self._composite()
        sched = Scheduler()

        def run(rate):
            c = eqx.tree_at(lambda c: c.processes["decay"].rate, comp, rate)
            return sched.run(c, t_span=(0.0, 10.0), macro_dt=1.0).get("pool/x")

        rates = jnp.array([0.1, 0.2, 0.3])
        batched = jax.jit(jax.vmap(run))(rates)
        solo = jnp.stack([run(r) for r in rates])
        assert jnp.allclose(batched, solo, atol=1e-10)


class TestSchedulerInitValidation:
    def test_strang_plus_interpolated_rejected(self):
        """Strang's reverse pass can't consume yet-to-be-produced interpolants."""
        with pytest.raises(ValueError, match="incompatible"):
            Scheduler(splitting="strang", coupling_mode="interpolated")

    def test_strang_plus_frozen_ok(self):
        Scheduler(splitting="strang", coupling_mode="frozen")

    def test_lie_plus_interpolated_ok(self):
        Scheduler(splitting="lie", coupling_mode="interpolated")


class TestStrangSaves:
    """A Strang run saves on the grid a Lie run saves on: each group's two
    half-window solves supply the points that fall inside them."""

    @staticmethod
    def _coupled():
        class Decay(Process):
            rate: float = 1.0

            def ports_schema(self):
                return {"A": Port(role=PortRole.EVOLVED, default=1.0)}

            def derivative(self, t, state):
                return {"A": -self.rate * state["A"]}

        class Integrate(Process):
            def ports_schema(self):
                return {
                    "A": Port(role=PortRole.INPUT, default=1.0),
                    "B": Port(role=PortRole.EVOLVED, default=0.0),
                }

            def derivative(self, t, state):
                return {"B": state["A"]}

        comp = Composite(
            processes={"decay": Decay(), "integ": Integrate()},
            topology={
                "decay": {"A": "p/A"},
                "integ": {"A": "p/A", "B": "p/B"},
            },
        )
        return comp, {"fast": ["decay"], "slow": ["integ"]}

    @pytest.mark.parametrize("per_window", [1, 2, 3, 4, 7])
    def test_saves_fall_inside_the_window(self, per_window):
        """Even and odd counts, so a save lands on the half-window boundary
        in one and to either side of it in the other."""
        comp, groups = self._coupled()
        kw = dict(t_span=(0.0, 4.0), macro_dt=1.0, save_dt=1.0 / per_window)
        strang = Scheduler(splitting="strang", groups=groups).run(comp, **kw)
        lie = Scheduler(coupling_mode="frozen", groups=groups).run(comp, **kw)
        assert strang.ts.shape == (4 * per_window + 1,)
        assert jnp.allclose(strang.ts, lie.ts)
        # The decay group reads nothing, so its saves are the exact solution
        # wherever in a window they fall.
        assert jnp.allclose(strang.get("p/A"), jnp.exp(-strang.ts), atol=1e-5)
        # The window ends are what a run saved at them alone returns.
        ends = Scheduler(splitting="strang", groups=groups).run(
            comp, t_span=(0.0, 4.0), macro_dt=1.0, save_dt=1.0
        )
        assert jnp.allclose(strang.ys[::per_window], ends.ys, atol=1e-9)
        # Inside a window the integrator sees the decay held at the
        # half-window boundaries, so its saves rise monotonically between
        # the ends rather than repeating one of them.
        assert bool(jnp.all(jnp.diff(strang.get("p/B")) > 0))

    def test_the_gradient_does_not_depend_on_the_save_grid(self):
        comp, groups = self._coupled()

        def end(rate, save_dt):
            c = comp.with_params({"decay.rate": rate})
            sched = Scheduler(splitting="strang", groups=groups)
            return sched.run(
                c, t_span=(0.0, 4.0), macro_dt=1.0, save_dt=save_dt
            ).get("p/B")[-1]

        dense = jax.grad(lambda r: end(r, 0.25))(1.0)
        ends = jax.grad(lambda r: end(r, 1.0))(1.0)
        assert jnp.isfinite(dense)
        assert jnp.allclose(dense, ends, rtol=1e-8)


class TestInterpolatedCouplingAccuracy:
    """Interpolated coupling feeds a fixed-size sample of the previous
    group's trajectory to the next group, so a downstream integrator sees
    the upstream variable *evolving* across the macro step instead of frozen.
    On a genuine cross-group coupling this is far more accurate than frozen
    and compiles through the scan fast path."""

    def _coupled(self):
        class Decay(Process):
            def ports_schema(self):
                return {"A": Port(role=PortRole.EVOLVED, default=1.0)}

            def derivative(self, t, state):
                return {"A": -state["A"]}

        class Integrate(Process):
            def ports_schema(self):
                return {
                    "A": Port(role=PortRole.INPUT, default=1.0),
                    "B": Port(role=PortRole.EVOLVED, default=0.0),
                }

            def derivative(self, t, state):
                return {"B": state["A"]}

        comp = Composite(
            processes={"decay": Decay(), "integ": Integrate()},
            topology={
                "decay": {"A": "p/A"},
                "integ": {"A": "p/A", "B": "p/B"},
            },
        )
        return comp, {"fast": ["decay"], "slow": ["integ"]}

    def test_interpolated_beats_frozen_on_cross_group_coupling(self):
        # dA/dt=-A, A0=1 -> A=exp(-t); dB/dt=A, B0=0 -> B(T)=1-exp(-T).
        comp, groups = self._coupled()
        T = 4.0
        exact = 1.0 - float(jnp.exp(-jnp.asarray(T)))
        bi = comp.store_keys().index("p/B")

        def run_B(mode, mdt):
            s = Scheduler(coupling_mode=mode, groups=groups)
            return float(s.run(comp, (0.0, T), macro_dt=mdt).ys[-1, bi])

        frozen_err = abs(run_B("frozen", 1.0) - exact)
        interp_err = abs(run_B("interpolated", 1.0) - exact)
        # Frozen (left-rectangle) is badly off at this step; interpolated
        # (trapezoid over the sample) matches the analytic value.
        assert frozen_err > 0.3
        assert interp_err < 1e-2
        assert interp_err < frozen_err / 100

    def test_auto_routes_interpolated_on_forward_edge(self):
        # A forward cross-group edge (fast group writes A, slow group reads
        # it) is exactly the case interpolated helps, so auto must pick it.
        comp, groups = self._coupled()
        s = Scheduler(coupling_mode="auto", groups=groups)
        assert s._effective_coupling(comp, groups, comp.store_keys()) == (
            "interpolated"
        )
        bi = comp.store_keys().index("p/B")
        auto_B = float(s.run(comp, (0.0, 4.0), macro_dt=1.0).ys[-1, bi])
        exact = 1.0 - float(jnp.exp(-jnp.asarray(4.0)))
        assert abs(auto_B - exact) < 1e-2

    def test_auto_routes_frozen_without_forward_edge(self):
        # No cross-group coupling -> interpolated would only add cost, so
        # auto stays frozen.
        comp, groups = self._coupled()
        # Swap the solve order so the reader group runs first: the A->B edge
        # is now backward, which interpolated cannot help.
        rev = {"slow": groups["slow"], "fast": groups["fast"]}
        s = Scheduler(coupling_mode="auto", groups=rev)
        assert s._effective_coupling(comp, rev, comp.store_keys()) == "frozen"

    def test_auto_coupling_traces_under_jit_vmap(self):
        # Auto-detection must use only static structure: population runs wrap
        # run() in jax.jit(jax.vmap(...)) with a traced composite, so any
        # concrete int()/set op on a jnp array would raise ConcretizationError.
        _, groups = self._coupled()

        class DecayR(Process):
            rate: float = 1.0

            def ports_schema(self):
                return {"A": Port(role=PortRole.EVOLVED, default=1.0)}

            def derivative(self, t, state):
                return {"A": -self.rate * state["A"]}

        class Integrate(Process):
            def ports_schema(self):
                return {
                    "A": Port(role=PortRole.INPUT, default=1.0),
                    "B": Port(role=PortRole.EVOLVED, default=0.0),
                }

            def derivative(self, t, state):
                return {"B": state["A"]}

        def run(rate):
            comp = Composite(
                processes={"decay": DecayR(rate=rate), "integ": Integrate()},
                topology={
                    "decay": {"A": "p/A"},
                    "integ": {"A": "p/A", "B": "p/B"},
                },
            )
            return (
                Scheduler(groups=groups)
                .run(comp, (0.0, 4.0), macro_dt=1.0)
                .ys[-1]
            )

        out = jax.jit(jax.vmap(run))(jnp.array([1.0, 1.3, 0.8]))
        assert out.shape == (3, 2)
        assert bool(jnp.isfinite(out).all())


class TestSchedulerDiscrete:
    def test_discrete_counter(self):
        """Discrete process increments counter at fixed intervals."""
        composite = Composite(
            processes={"counter": PeriodicCounter(dt_step=10.0)},
            topology={"counter": {"count": "state/count"}},
        )
        scheduler = Scheduler()
        result = scheduler.run(composite, t_span=(0.0, 50.0), macro_dt=5.0)
        # dt_step=10, t_span=50 → fires at t=10,20,30,40,50 → count=5
        final_count = result.get("state/count")[-1]
        assert jnp.isclose(final_count, 5.0)

    def test_discrete_with_continuous(self):
        """Mixed continuous + discrete processes."""
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=1.0),
                "counter": PeriodicCounter(dt_step=10.0),
            },
            topology={
                "prod": {"x": "pool/x"},
                "counter": {"count": "state/count"},
            },
        )
        scheduler = Scheduler()
        result = scheduler.run(composite, t_span=(0.0, 30.0), macro_dt=5.0)
        # x grows linearly: x(30) ≈ 30
        assert jnp.allclose(result.get("pool/x")[-1], 30.0, atol=0.5)
        # counter fires at t=10,20,30 → count=3
        assert jnp.isclose(result.get("state/count")[-1], 3.0)


class TestSchedulerEvent:
    def test_plan_shape_change_preserves_event_and_discrete_handlers(self):
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=1.0),
                "latch": ThresholdLatch(threshold=2.0),
                "counter": PeriodicCounter(dt_step=2.0),
            },
            topology={
                "prod": {"x": "pool/x"},
                "latch": {"x": "pool/x", "flag": "state/flag"},
                "counter": {"count": "state/count"},
            },
        )
        scheduler = Scheduler()
        y0 = composite.initial_state_vec()
        population = jnp.stack([y0, y0])
        plan = scheduler.plan(composite, (0.0, 6.0), macro_dt=1.0)
        result = scheduler.run(
            plan, params_from=composite.with_initial(population)
        )
        assert jnp.allclose(result.get("pool/x")[-1], 6.0)
        assert jnp.allclose(result.get("state/flag")[-1], 1.0)
        assert jnp.allclose(result.get("state/count")[-1], 3.0)
        assert result.events

    def test_event_fires_on_threshold(self):
        """Event process fires when condition becomes True."""
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=1.0),
                "latch": ThresholdLatch(threshold=5.0),
            },
            topology={
                "prod": {"x": "pool/x"},
                "latch": {"x": "pool/x", "flag": "state/flag"},
            },
        )
        scheduler = Scheduler()
        result = scheduler.run(composite, t_span=(0.0, 10.0), macro_dt=1.0)
        # x grows at rate 1.0, crosses 5.0 around t=5
        # flag should be 1.0 after that
        final_flag = result.get("state/flag")[-1]
        assert jnp.isclose(final_flag, 1.0)
        # Event should be logged
        assert len(result.events) >= 1
        assert result.events[0].process == "latch"

    def test_event_fires_only_once(self):
        """Event fires on False→True transition, not repeatedly."""
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=1.0),
                "latch": ThresholdLatch(threshold=2.0),
            },
            topology={
                "prod": {"x": "pool/x"},
                "latch": {"x": "pool/x", "flag": "state/flag"},
            },
        )
        scheduler = Scheduler()
        result = scheduler.run(composite, t_span=(0.0, 10.0), macro_dt=1.0)
        # Should fire once when x crosses 2.0
        latch_events = [e for e in result.events if e.process == "latch"]
        assert len(latch_events) == 1

    def test_no_event_when_condition_never_met(self):
        """Event doesn't fire if condition is never True."""
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=0.1),
                "latch": ThresholdLatch(threshold=100.0),
            },
            topology={
                "prod": {"x": "pool/x"},
                "latch": {"x": "pool/x", "flag": "state/flag"},
            },
        )
        scheduler = Scheduler()
        result = scheduler.run(composite, t_span=(0.0, 10.0), macro_dt=1.0)
        assert len(result.events) == 0
        assert jnp.isclose(result.get("state/flag")[-1], 0.0)


class TestSchedulerMultiRate:
    def test_manual_groups(self):
        """Manual group assignment works."""
        composite = Composite(
            processes={
                "fast": ConstantProduction(rate=1.0, timescale=1.0),
                "slow": SlowGrowth(timescale=1000.0),
            },
            topology={
                "fast": {"x": "pool/x"},
                "slow": {"y": "pool/y"},
            },
        )
        scheduler = Scheduler(
            groups={"fast": ["fast"], "slow": ["slow"]},
        )
        result = scheduler.run(composite, t_span=(0.0, 100.0), macro_dt=10.0)
        # x ≈ 100 (linear growth at rate 1.0)
        assert jnp.allclose(result.get("pool/x")[-1], 100.0, atol=1.0)
        # y ≈ 0.1 (linear growth at rate 0.001 for 100s)
        assert jnp.allclose(result.get("pool/y")[-1], 0.1, atol=0.01)

    def test_auto_groups_used_by_default(self):
        """Scheduler uses auto_groups when no manual groups given."""
        composite = Composite(
            processes={
                "fast": ConstantProduction(rate=1.0, timescale=1.0),
                "slow": SlowGrowth(timescale=1e6),
            },
            topology={
                "fast": {"x": "pool/x"},
                "slow": {"y": "pool/y"},
            },
        )
        scheduler = Scheduler()
        result = scheduler.run(composite, t_span=(0.0, 10.0), macro_dt=1.0)
        # Both should evolve correctly
        assert result.get("pool/x")[-1] > 5.0
        assert result.get("pool/y")[-1] > 0.0


class TestSpanIsCoveredWhenMacroDtDoesNotDivideIt:
    """A span that is not a whole number of macro steps must still be run to
    its end. The multi-group scan is fixed-length, so the window count has to
    reach t1 rather than land on the nearest multiple."""

    def _composite(self):
        return Composite(
            processes={
                "fast": ConstantProduction(rate=1.0, timescale=1.0),
                "slow": SlowGrowth(timescale=1000.0),
            },
            topology={"fast": {"x": "pool/x"}, "slow": {"y": "pool/y"}},
        )

    @pytest.mark.parametrize(
        "t_span,macro_dt",
        [
            ((-1.0, 14.0), 3.5),  # the multi-hallmark demo's own configuration
            ((0.0, 15.0), 3.5),
            ((0.0, 10.0), 3.0),
            ((0.0, 10.0), 2.0),  # divides exactly: must not gain a window
        ],
    )
    def test_reaches_the_requested_end(self, t_span, macro_dt):
        res = Scheduler().run(
            self._composite(), t_span=t_span, macro_dt=macro_dt
        )
        assert float(res.ts[-1]) == pytest.approx(t_span[1], abs=1e-9)

    def test_the_value_is_integrated_not_just_labelled(self):
        """x grows at rate 1, so x(t1) reports the span actually integrated —
        a truncated run lands short even if its last timestamp says t1."""
        t_span, macro_dt = (-1.0, 14.0), 3.5
        res = Scheduler().run(
            self._composite(), t_span=t_span, macro_dt=macro_dt
        )
        span = t_span[1] - t_span[0]
        assert float(res.get("pool/x")[-1]) == pytest.approx(span, abs=1e-6)


class TestSchedulerFullIntegration:
    def test_continuous_discrete_event_together(self):
        """Full integration: continuous + discrete + event in one composite."""
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=1.0),
                "counter": PeriodicCounter(dt_step=10.0),
                "latch": ThresholdLatch(threshold=15.0),
            },
            topology={
                "prod": {"x": "pool/x"},
                "counter": {"count": "state/count"},
                "latch": {"x": "pool/x", "flag": "state/flag"},
            },
        )
        scheduler = Scheduler()
        result = scheduler.run(composite, t_span=(0.0, 30.0), macro_dt=5.0)

        # x grows linearly: x(30) ≈ 30
        assert jnp.allclose(result.get("pool/x")[-1], 30.0, atol=1.0)

        # counter: fires at t=10,20,30 → count=3
        assert jnp.isclose(result.get("state/count")[-1], 3.0)

        # latch: x crosses 15 around t=15, flag should be 1.0
        assert jnp.isclose(result.get("state/flag")[-1], 1.0)

        # Event logged
        assert any(e.process == "latch" for e in result.events)

    def test_save_dt_larger_than_macro_dt(self):
        """save_dt controls output frequency independently of macro_dt."""
        composite = Composite(
            processes={"decay": SimpleDecay()},
            topology={"decay": {"x": "pool/x"}},
        )
        scheduler = Scheduler()
        result = scheduler.run(
            composite,
            t_span=(0.0, 100.0),
            macro_dt=1.0,
            save_dt=10.0,
        )
        # Should have ~11 time points (0, 10, 20, ..., 100)
        assert len(result.ts) <= 12
        assert len(result.ts) >= 10


class TestSchedulerBatchedGuards:
    """Scheduler.run rejects batched y0 against features that rely on
    Python-side branching. The error has to be loud and actionable —
    silent batch-axis collapse on these paths is what the guards prevent.
    """

    def test_batched_y0_with_event_matches_solo(self):
        """An EVENT fires per member on that member's own False→True edge:
        a latch crossed at different times across the batch reproduces the
        per-member solo runs, fires once per member, and the record names
        the members it fired for."""
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=1.0),
                "latch": ThresholdLatch(threshold=5.0),
            },
            topology={
                "prod": {"x": "pool/x"},
                "latch": {"x": "pool/x", "flag": "state/flag"},
            },
        )
        keys = composite.store_keys()
        x0 = jnp.array([0.0, 2.0, 4.0, 9.0])
        y0 = (
            jnp.broadcast_to(composite.initial_state_vec(keys), (4, len(keys)))
            .at[:, keys.index("pool/x")]
            .set(x0)
        )
        run = lambda y: Scheduler().run(  # noqa: E731
            composite.with_initial(y),
            t_span=(0.0, 10.0),
            macro_dt=1.0,
            save_dt=1.0,
        )
        batched = run(y0)
        for m in range(4):
            solo = run(y0[m])
            for path in ("pool/x", "state/flag"):
                assert jnp.allclose(
                    batched.get(path)[:, m], solo.get(path), atol=1e-6
                ), (path, m)
        assert jnp.array_equal(batched.get("state/flag")[-1], jnp.ones(4))
        fired = [e for e in batched.events if e.process == "latch"]
        assert sum(int(e.members.sum()) for e in fired) == 4
        assert fired[0].members.tolist() == [False, False, False, True]

    def test_batched_y0_with_discrete_matches_solo(self):
        """A DISCRETE process sees one state per member and writes one delta
        per member: a gate that trips at different times across the batch,
        feeding a continuous consumer, reproduces the per-member solo runs.
        A scalar delta (the counter) broadcasts to every member."""
        composite = Composite(
            processes={
                "prod": ConstantProduction(rate=1.0),
                "gate": ThresholdGate(threshold=5.0),
                "drive": FlagDrivenProduction(),
                "counter": PeriodicCounter(dt_step=2.0),
            },
            topology={
                "prod": {"x": "pool/x"},
                "gate": {"x": "pool/x", "flag": "state/flag"},
                "drive": {"flag": "state/flag", "y": "pool/y"},
                "counter": {"count": "stats/count"},
            },
        )
        keys = composite.store_keys()
        x0 = jnp.array([0.0, 2.0, 4.0, 9.0])
        y0 = (
            jnp.broadcast_to(composite.initial_state_vec(keys), (4, len(keys)))
            .at[:, keys.index("pool/x")]
            .set(x0)
        )
        run = lambda y: Scheduler().run(  # noqa: E731
            composite.with_initial(y),
            t_span=(0.0, 10.0),
            macro_dt=1.0,
            save_dt=1.0,
        )
        batched = run(y0)
        for path in ("pool/x", "state/flag", "pool/y", "stats/count"):
            got = batched.get(path)
            assert got.shape == (11, 4), path
            for m in range(4):
                want = run(y0[m]).get(path)
                assert jnp.allclose(got[:, m], want, atol=1e-6), (path, m)
        # The gate trips when x crosses 5: member 3 starts above it.
        assert jnp.array_equal(
            batched.get("state/flag")[1], jnp.array([0.0, 0.0, 0.0, 1.0])
        )
        assert jnp.array_equal(batched.get("state/flag")[-1], jnp.ones(4))


class TestSchedulerIsDue:
    def test_is_due_fires(self):
        assert Scheduler._is_due(0.0, 10.0, 10.0)  # exact multiple
        assert Scheduler._is_due(8.0, 12.0, 10.0)  # crossing a multiple

    def test_not_due_within_interval(self):
        assert not Scheduler._is_due(1.0, 5.0, 10.0)

    def test_zero_dt_step_never_due(self):
        assert not Scheduler._is_due(0.0, 10.0, 0.0)


_OMEGA = 20.0  # rad/time → oscillation period 2π/20 ≈ 0.314


class DampedOscillator(Process):
    """2-state damped oscillator ``dx=ω y − ε x, dy=−ω x − ε y`` — Jacobian
    eigenvalues ``−ε ± iω``, so ``max|Im λ| = ω`` (period ``2π/ω``) and a small
    ``ε`` decay keeps an explicit solver from anti-damping. Fixture for the
    Nyquist save-grid guardrail, which keys off the imaginary spectrum."""

    timescale: float = eqx.field(static=True, default=1.0)
    omega: float = _OMEGA
    damp: float = 1.0

    def ports_schema(self):
        return {
            "x": Port(
                role=PortRole.EVOLVED, default=1.0, units="dimensionless"
            ),
            "y": Port(
                role=PortRole.EVOLVED, default=0.0, units="dimensionless"
            ),
        }

    def derivative(self, t, state):
        x, y = state["x"], state["y"]
        return {
            "x": self.omega * y - self.damp * x,
            "y": -self.omega * x - self.damp * y,
        }


def _osc_composite(damp=1.0):
    return Composite(
        processes={"osc": DampedOscillator(damp=damp)},
        topology={},
        validate=False,
        semantic_validation={"check_semantics": False},
    )


def test_nyquist_guardrail_reduces_on_coarse_grid(caplog):
    """save_dt above period/2 (Nyquist) is auto-reduced (once, logged) so a raw
    oscillating state read off the grid does not alias — no accumulator added.
    """
    import logging

    comp = _osc_composite()
    s = Scheduler(auto_stiffness=True)
    with caplog.at_level(logging.INFO, logger="hallsim.scheduler"):
        res = s.run(
            comp,
            t_span=(0.0, 1.0),
            macro_dt=0.5,
            save_dt=0.2,  # > period/2 (≈0.157) → below Nyquist; divides t_span
        )
    (said,) = _save_grid_log(caplog, logging.WARNING)
    assert "refined from the 6 rows asked for to 33 rows" in said
    assert "group [osc] has a mode of period 0.3142" in said
    # grid is actually finer than requested (more than the ~5 points 0.2 gives)
    assert len(res.ts) > int(1.0 / 0.2) + 1


def _save_grid_log(caplog, level):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == level and r.getMessage().startswith("save grid")
    ]


def test_nyquist_guardrail_silent_on_fine_grid(caplog):
    """A grid already at ~10 samples/period (save_dt < period/10) is left as-is —
    no reduction. period ≈ 0.314, so period/10 ≈ 0.0314."""
    import logging

    comp = _osc_composite()
    s = Scheduler(auto_stiffness=True)
    with caplog.at_level(logging.INFO, logger="hallsim.scheduler"):
        res = s.run(
            comp,
            t_span=(0.0, 1.0),
            macro_dt=0.5,
            save_dt=0.02,  # < period/10 → fine for a raw amplitude readout
        )
    assert len(res.ts) == 51
    assert not _save_grid_log(caplog, logging.WARNING)
    (said,) = _save_grid_log(caplog, logging.INFO)
    assert "kept at the 51 rows asked for" in said


def test_nyquist_guardrail_opt_out(caplog):
    """antialias=False takes the requested grid verbatim (no reduction)."""
    import logging

    comp = _osc_composite()
    s = Scheduler(auto_stiffness=True)
    with caplog.at_level(logging.INFO, logger="hallsim.scheduler"):
        res = s.run(
            comp,
            t_span=(0.0, 1.0),
            macro_dt=0.5,
            save_dt=0.2,
            antialias=False,
        )
    assert not _save_grid_log(caplog, logging.INFO)
    assert not _save_grid_log(caplog, logging.WARNING)
    # grid left as requested (~1.0/0.2 points), not refined
    assert len(res.ts) <= int(1.0 / 0.2) + 2


def test_a_mode_gone_within_its_period_leaves_the_grid_alone(caplog):
    """Eigenvalues -10 ± 20i: the amplitude falls by e^-3.14 each period, so
    there is no cycle to sample and the grid stays as asked, with the reason
    logged."""
    import logging

    s = Scheduler(auto_stiffness=True)
    with caplog.at_level(logging.INFO, logger="hallsim.scheduler"):
        res = s.run(
            _osc_composite(damp=10.0),
            t_span=(0.0, 1.0),
            macro_dt=0.5,
            save_dt=0.2,
        )
    assert len(res.ts) == 6
    (said,) = _save_grid_log(caplog, logging.WARNING)
    assert "kept at the 6 rows asked for" in said
    assert "factor 0.0432" in said


def test_the_refinement_stops_at_the_value_budget(caplog):
    """Ten samples per period would take 33 rows of 2 values; a 40-value
    budget saves 20 rows and says the oscillation is under-sampled."""
    import logging

    s = Scheduler(auto_stiffness=True)
    s._ANTIALIAS_MAX_VALUES = 40
    with caplog.at_level(logging.INFO, logger="hallsim.scheduler"):
        res = s.run(
            _osc_composite(),
            t_span=(0.0, 1.0),
            macro_dt=0.5,
            save_dt=0.2,
        )
    assert len(res.ts) == 20
    (said,) = _save_grid_log(caplog, logging.WARNING)
    assert "to 20 rows" in said and "would take 33 rows" in said


def test_a_defaulted_grid_names_itself(caplog):
    """With no ``save_dt`` the Scheduler picks the density, and says so."""
    import logging

    s = Scheduler(auto_stiffness=True)
    with caplog.at_level(logging.INFO, logger="hallsim.scheduler"):
        s.run(_osc_composite(damp=10.0), t_span=(0.0, 1.0), macro_dt=0.5)
    (said,) = _save_grid_log(caplog, logging.WARNING)
    assert "kept at the default 201 rows" in said


def test_save_grid_never_overshoots_t1():
    """_save_grid pins both endpoints on [t0, t1] and never places a point past
    t1, for save_step values that do NOT divide the span. linspace fits the
    count to the span."""
    for t0, t1, step in [(0.0, 1.0, 0.06), (0.0, 14.0, 0.5), (2.0, 5.0, 0.7)]:
        ts = Scheduler._save_grid(t0, t1, step)
        assert float(ts[0]) == t0
        assert float(ts[-1]) == pytest.approx(t1)
        assert float(jnp.max(ts)) <= t1 + 1e-9


class AlgebraicDouble(Process):
    """ASSIGNED (algebraic) port z := 2*x — no integration; materialized
    post-solve. Present to lock the algebraic-port path of the full-state
    guarantee (the historical stale-ASSIGNED footgun)."""

    kind: ProcessKind = ProcessKind.CONTINUOUS
    timescale: float | None = eqx.field(static=True, default=None)

    def ports_schema(self):
        return {
            "z": Port(role=PortRole.ASSIGNED, default=0.0, units="uM"),
            "x": Port(role=PortRole.INPUT, default=0.0, units="uM"),
        }

    def assign(self, t, state):
        return {"z": 2.0 * state["x"]}


@pytest.mark.parametrize(
    "name,processes,topology",
    [
        # fast path — single continuous group
        (
            "fast",
            {"prod": ConstantProduction(), "alg": AlgebraicDouble()},
            {"prod": {"x": "pool/x"}, "alg": {"x": "pool/x", "z": "pool/z"}},
        ),
        # scan-continuous path — two groups, timescales 1000x apart
        (
            "multiscale",
            {
                "decay": SimpleDecay(),
                "grow": SlowGrowth(),
                "alg": AlgebraicDouble(),
            },
            {
                "decay": {"x": "a/x"},
                "grow": {"y": "b/y"},
                "alg": {"x": "a/x", "z": "a/z"},
            },
        ),
        # macro path — a DISCRETE process forces per-macro-step stepping
        (
            "with_discrete",
            {
                "prod": ConstantProduction(),
                "div": DivisionCheck(),
                "alg": AlgebraicDouble(),
            },
            {
                "prod": {"x": "pool/x"},
                "div": {"cell_count": "pool/n", "damage": "pool/x"},
                "alg": {"x": "pool/x", "z": "pool/z"},
            },
        ),
    ],
)
def test_result_carries_full_state(name, processes, topology):
    """SchedulerResult.ys/keys carry EVERY store path — including the
    materialized ASSIGNED port — from every run path. No return site emits a
    subset; if one ever does, this fails. This is the framework-level
    enforcement of the full-state guarantee (see SchedulerResult docstring)."""
    comp = Composite(processes=processes, topology=topology)
    res = Scheduler().run(comp, t_span=(0.0, 3.0), macro_dt=1.0, save_dt=0.5)

    assert set(res.keys) == comp.store_paths()
    assert res.ys.shape[-1] == len(comp.store_paths())
    # algebraic port present and correctly materialized (z == 2*x), not stale 0
    zpath = "pool/z" if "pool/z" in res else "a/z"
    xpath = "pool/x" if "pool/z" in res else "a/x"
    assert zpath in res
    assert jnp.allclose(res.get(zpath), 2.0 * res.get(xpath), atol=1e-4)


def test_newton_atol_decoupled_from_integration_atol():
    """The implicit stage's algebraic tolerance is not the integration atol.

    Reusing ``atol`` for the stage Newton asks every stage to converge orders
    below the smallest state; on a model spanning 1e2 to 1e-3 that exhausts
    the step budget and returns non-finite.
    """
    sched = Scheduler(atol=1e-9)
    assert sched.implicit_solver.root_finder.atol == DEFAULT_NEWTON_ATOL
    assert sched.implicit_solver.root_finder.atol != sched.atol


def test_newton_tolerances_are_overridable():
    sched = Scheduler(rtol=1e-8, newton_rtol=1e-3, newton_atol=1e-4)
    assert sched.implicit_solver.root_finder.rtol == 1e-3
    assert sched.implicit_solver.root_finder.atol == 1e-4


def test_newton_rtol_defaults_to_rtol():
    sched = Scheduler(rtol=1e-8)
    assert sched.implicit_solver.root_finder.rtol == 1e-8


class TestBatchedAssignedPaths:
    """A batched y0 that differs between members *only* on ASSIGNED paths is
    refused: those values are recomputed before anything reads them, so the
    population would be identical members returning a plausible null. A real
    population — one that also differs on an integrated state — runs, and its
    assigned values are overwritten exactly as they are unbatched."""

    class _Setpoint(Process):
        level: float = 0.5

        def ports_schema(self):
            return {"s": Port(role=PortRole.ASSIGNED, default=0.5)}

        def assign(self, t, state):
            return {"s": jnp.asarray(self.level)}

        def derivative(self, t, state):
            return {}

    class _Driven(Process):
        def ports_schema(self):
            return {
                "x": Port(role=PortRole.EVOLVED, default=0.0),
                "s": Port(role=PortRole.INPUT, default=0.5),
            }

        def derivative(self, t, state):
            return {"x": state["s"]}

    def _composite(self):
        return Composite(
            processes={"sp": self._Setpoint(), "dr": self._Driven()},
            topology={"sp": {"s": "c/s"}, "dr": {"x": "c/x", "s": "c/s"}},
            semantic_validation=False,
        )

    def test_varying_an_assigned_path_per_member_raises(self):
        """Without this the run succeeds and every member is identical — a
        population study returning a plausible null."""
        comp = self._composite()
        keys = comp.store_keys()
        y0 = jnp.stack([comp.initial_state_vec()] * 4)
        y0 = y0.at[:, keys.index("c/s")].set(jnp.array([0.1, 0.4, 0.7, 1.0]))
        with pytest.raises(ValueError, match="only on ASSIGNED"):
            Scheduler().run(comp.with_initial(y0), (0.0, 1.0), macro_dt=1.0)

    def test_a_real_population_runs_and_its_assigned_values_are_overwritten(
        self,
    ):
        """Jittering every path of a real population is the natural thing to
        do, and it must not need the caller to know which paths are assigned.
        """
        comp = self._composite()
        keys = comp.store_keys()
        base = jnp.stack([comp.initial_state_vec()] * 4)
        xs = jnp.array([0.0, 1.0, 2.0, 3.0])
        real = base.at[:, keys.index("c/x")].set(xs)
        messy = real.at[:, keys.index("c/s")].set(
            jnp.array([0.1, 0.4, 0.7, 1.0])
        )
        run = lambda y: Scheduler().run(  # noqa: E731
            comp.with_initial(y), (0.0, 1.0), macro_dt=1.0
        )
        clean, overwritten = run(real), run(messy)
        assert jnp.allclose(overwritten.get("c/x"), clean.get("c/x"))
        # Every member integrates the setpoint's own value, not the one it
        # was handed: x(1) = x(0) + 0.5.
        assert jnp.allclose(overwritten.get("c/x")[-1], xs + 0.5, atol=1e-6)

    def test_identical_assigned_values_are_fine(self):
        """Only a *varying* assigned column is a mistake; a uniform one is
        just the default and blocks nothing."""
        comp = self._composite()
        y0 = jnp.stack([comp.initial_state_vec()] * 4)
        res = Scheduler().run(comp.with_initial(y0), (0.0, 1.0), macro_dt=1.0)
        assert res.ys[-1].shape[0] == 4


class TestFixedStep:
    """``fixed_dt`` is lockstep mode: no error control, so every member of a
    batch takes the same number of steps, and the result must still agree
    with the adaptive solve on a smooth problem."""

    class _Decay(Process):
        rate: float = 1.3

        def ports_schema(self):
            return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

        def derivative(self, t, state):
            return {"x": -self.rate * state["x"]}

    def _composite(self):
        return Composite(
            processes={"d": self._Decay()},
            topology={"d": {"x": "p/x"}},
            semantic_validation=False,
        )

    def test_matches_the_adaptive_solve(self):
        comp = self._composite()
        kw = dict(t_span=(0.0, 2.0), macro_dt=0.5, save_dt=0.25)
        ref = Scheduler().run(comp, **kw).get("p/x")
        fixed = Scheduler(fixed_dt=0.01).run(comp, **kw).get("p/x")
        assert jnp.allclose(fixed, ref, atol=1e-5)
        assert jnp.allclose(fixed[-1], jnp.exp(-1.3 * 2.0), atol=1e-5)

    def test_every_member_of_a_batch_takes_the_same_steps(self):
        comp = self._composite()
        keys = comp.store_keys()
        y0 = jnp.stack([comp.initial_state_vec()] * 4)
        y0 = y0.at[:, keys.index("p/x")].set(
            jnp.array([0.1, 1.0, 10.0, 100.0])
        )
        res = Scheduler(fixed_dt=0.01).run(
            comp.with_initial(y0), t_span=(0.0, 1.0), macro_dt=0.5, save_dt=0.5
        )
        groups = [
            d
            for d in res.stats.values()
            if isinstance(d, dict) and "num_solver_steps" in d
        ]
        assert groups
        for d in groups:
            steps = jnp.asarray(d["num_solver_steps"])
            assert steps.shape == (4,)
            assert int(steps.min()) == int(steps.max()) > 0

    def test_stiff_groups_keep_adaptive_control_in_lockstep_mode(self):
        class _StiffDecay(Process):
            rate: float = 1000.0

            def ports_schema(self):
                return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

            def derivative(self, t, state):
                return {"x": -self.rate * state["x"]}

        comp = Composite(
            processes={"d": _StiffDecay()},
            topology={"d": {"x": "p/x"}},
            semantic_validation=False,
        )
        res = Scheduler(fixed_dt=0.1).run(
            comp, t_span=(0.0, 1.0), macro_dt=0.5, save_dt=0.5
        )
        assert bool(jnp.all(res.ok))
        assert bool(jnp.all(jnp.isfinite(res.get("p/x"))))

    def test_member_parameters_run_each_member_on_its_own_row(self):
        """A per-member parameter leaf reaches each member's derivative as
        its own row, the same as running that member alone; the declaration
        is structural, must match the start, and needs a compiled lane."""
        from hallsim.composite import single_process_composite

        class Decay(Process):
            rate: jnp.ndarray = eqx.field(
                default_factory=lambda: jnp.asarray(1.0)
            )

            def ports_schema(self):
                return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

            def derivative(self, t, state):
                return {"x": -self.rate * state["x"]}

        comp = single_process_composite(Decay(), "p")
        rates = jnp.array([0.1, 1.0, 3.0])
        pop = comp.with_initial(
            jnp.broadcast_to(comp.initial_state_vec(), (3, 1))
        ).with_member_params({"p.rate": rates})
        run = lambda c: Scheduler().run(  # noqa: E731
            c, t_span=(0.0, 2.0), macro_dt=2.0, save_dt=0.5
        )
        res = run(pop)
        for i, rate in enumerate(rates):
            alone = run(comp.with_params({"p.rate": rate}))
            assert jnp.allclose(
                res.get("p/x")[:, i], alone.get("p/x"), atol=1e-10
            )
        assert pop.structural_fingerprint() != comp.structural_fingerprint()
        assert pop.with_params({"p.rate": rates * 2}).member_params == (
            "p.rate",
        )

        with pytest.raises(ValueError, match="batched"):
            run(comp.with_member_params({"p.rate": rates}))

        two = Composite(
            processes={"p": Decay(), "q": Decay()},
            topology={"p": {"x": "p/x"}, "q": {"x": "q/x"}},
            semantic_validation=False,
        )
        two = two.with_initial(
            jnp.broadcast_to(two.initial_state_vec(), (3, 2))
        ).with_member_params({"p.rate": rates})
        eager = Scheduler(groups={"a": ["p"], "b": ["q"]}, debug=True)
        with pytest.raises(ValueError, match="compiled lanes"):
            eager.run(two, t_span=(0.0, 2.0), macro_dt=1.0, save_dt=0.5)

    def test_lockstep_sets_its_step_bound_and_checkpoints_every_step(
        self, monkeypatch
    ):
        """A fixed step over a known window takes a known number of steps,
        so that count is the solve's step bound and the default adjoint
        stores every step instead of recomputing between a few checkpoints;
        a caller's adjoint is left alone."""
        import hallsim.scheduler as scheduler_module

        class _LockstepDecay(Process):
            def ports_schema(self):
                return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

            def derivative(self, t, state):
                return {"x": -state["x"]}

        comp = Composite(
            processes={"d": _LockstepDecay()},
            topology={"d": {"x": "p/x"}},
            semantic_validation=False,
        )
        seen = []
        real = scheduler_module.dfx.diffeqsolve

        def spy(*args, **kwargs):
            seen.append((kwargs["max_steps"], kwargs["adjoint"]))
            return real(*args, **kwargs)

        monkeypatch.setattr(scheduler_module.dfx, "diffeqsolve", spy)
        Scheduler(fixed_dt=0.1).run(
            comp, t_span=(0.0, 1.0), macro_dt=1.0, save_dt=0.5
        )
        max_steps, adjoint = seen[-1]
        assert max_steps == 11
        assert isinstance(adjoint, dfx.RecursiveCheckpointAdjoint)
        assert adjoint.checkpoints == 11

        mine = dfx.RecursiveCheckpointAdjoint(checkpoints=3)
        Scheduler(fixed_dt=0.1, adjoint=mine).run(
            comp, t_span=(0.0, 1.0), macro_dt=1.0, save_dt=0.5
        )
        assert seen[-1][1] is mine

    def test_a_jump_on_the_step_grid_runs_and_one_off_it_refuses(self):
        """A fixed step is never clipped onto a discontinuity, so every jump
        must lie on the step grid, inside a macro step or not; the plan says
        so instead of the solver stepping across it."""
        from hallsim.models.forcing import StepSource

        class _Fed(Process):
            def ports_schema(self):
                return {
                    "x": Port(role=PortRole.EVOLVED, default=0.0),
                    "u": Port(role=PortRole.INPUT, default=0.0),
                }

            def derivative(self, t, state):
                return {"x": state["u"]}

        def composite(t_step):
            return Composite(
                processes={
                    "fed": _Fed(),
                    "src": StepSource(t_step=t_step, before=0.0, after=1.0),
                },
                topology={
                    "fed": {"x": "p/x", "u": "p/u"},
                    "src": {"signal": "p/u"},
                },
                semantic_validation=False,
            )

        on_grid = Scheduler(fixed_dt=0.01).run(
            composite(1.0), t_span=(0.0, 2.0), macro_dt=0.5, save_dt=0.5
        )
        # x integrates u: zero until the step at t=1, then slope 1. The
        # stage that lands exactly on the jump samples the post-jump value,
        # so the last pre-jump step carries a fraction of it; a few percent.
        assert abs(float(on_grid.get("p/x")[-1]) - 1.0) < 0.05
        inside = Scheduler(fixed_dt=0.01).run(
            composite(0.7), t_span=(0.0, 2.0), macro_dt=0.5, save_dt=0.5
        )
        assert abs(float(inside.get("p/x")[-1]) - 1.3) < 0.05
        with pytest.raises(ValueError, match="whole number of steps"):
            Scheduler(fixed_dt=0.01).run(
                composite(0.705), t_span=(0.0, 2.0), macro_dt=0.5
            )

    def test_a_per_group_dict_must_name_every_group(self):
        comp = self._composite()
        with pytest.raises(KeyError, match="no step"):
            Scheduler(fixed_dt={"nope": 0.01}).run(
                comp, t_span=(0.0, 1.0), macro_dt=0.5
            )


# ═══════════════════════════════════════════════════════════════════════════
# Scheduler reuse across composites
#
# A Scheduler is a stateless runner: the composite is an argument to run(),
# not to __init__, so one instance may be reused across composites. Its three
# caches make that contract load-bearing — every test elsewhere in this file
# builds a fresh Scheduler per assertion, so nothing exercised the contract
# and a cache key that did not identify the composite went unnoticed.
# ═══════════════════════════════════════════════════════════════════════════


class _EvolveFirst(Process):
    """Evolves ``x``, reads ``y``."""

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EVOLVED, default=1.0, units=""),
            "y": Port(role=PortRole.INPUT, default=1.0, units=""),
        }

    def derivative(self, t, state):
        return {"x": -state["x"]}


class _EvolveSecond(Process):
    """Evolves ``y``, reads ``x`` — same width and port names as
    :class:`_EvolveFirst`, opposite wiring."""

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.INPUT, default=1.0, units=""),
            "y": Port(role=PortRole.EVOLVED, default=1.0, units=""),
        }

    def derivative(self, t, state):
        return {"y": -state["y"]}


def _two_path_composite(proc):
    return Composite(
        processes={"p": proc},
        topology={"p": {"x": "a/x", "y": "a/y"}},
        semantic_validation=False,
    )


def test_reused_scheduler_does_not_leak_wiring_between_composites():
    """Two composites of the same width whose processes share a name must not
    share a cached core.

    The cached core closes over the *first* composite's evolved-column
    indices, so without composite identity in the cache key the second
    composite's state silently never moves — a flat, plausible trajectory with
    no warning.
    """
    from hallsim.scheduler import Scheduler

    a = _two_path_composite(_EvolveFirst())
    b = _two_path_composite(_EvolveSecond())

    def endpoint(sched, comp):
        return sched.run(comp, (0.0, 1.0), macro_dt=1.0, save_dt=1.0).ys[-1]

    fresh_b = endpoint(Scheduler(), b)

    shared = Scheduler()
    endpoint(shared, a)
    shared_b = endpoint(shared, b)

    assert jnp.array_equal(shared_b, fresh_b), (
        f"reused Scheduler gave {shared_b} for composite b, "
        f"fresh Scheduler gave {fresh_b}"
    )


class _Relax(Process):
    """Relaxes toward a setpoint at rate ``k``; stiff for large ``k``."""

    k: float = 1.0

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EVOLVED, default=1.0, units=""),
            "d": Port(role=PortRole.EVOLVED, default=1.0, units=""),
        }

    def derivative(self, t, state):
        return {"x": -self.k * (state["x"] - 0.5), "d": -0.3 * state["d"]}


def test_reused_scheduler_does_not_inherit_a_stiffness_verdict():
    """A parameter sweep on one Scheduler must re-measure per arm.

    The two arms are structurally identical and differ only in a rate
    constant, so no structural key separates them: the stiffness verdict is a
    function of parameter *values*. Inheriting the soft arm's explicit solver
    for the stiff arm returns a finite, plausible, wrong-signed gradient.

    Discrimination: with the parameter digest neutralised this differs by
    1.6e26 relative and flips sign on three of the four arms.
    """
    from hallsim.scheduler import Scheduler

    def build(k):
        return Composite(
            processes={"p": _Relax(k=k)},
            topology={"p": {"x": "a/x", "d": "a/d"}},
            semantic_validation=False,
        )

    def grad_at(sched, k):
        def loss(kv):
            comp = build(1.0).with_params({"p.k": kv})
            return jnp.sum(sched.run(comp, (0.0, 1.0), macro_dt=1.0).ys[-1])

        return jax.grad(loss)(jnp.asarray(k))

    ks = [1e0, 1e3, 1e6]
    fresh = []
    for k in ks:
        s = Scheduler()
        s.warm_up(build(k), (0.0, 1.0), macro_dt=1.0)
        fresh.append(grad_at(s, k))

    shared = Scheduler()
    for k, want in zip(ks, fresh):
        shared.warm_up(build(k), (0.0, 1.0), macro_dt=1.0)
        got = grad_at(shared, k)
        assert jnp.array_equal(
            got, want
        ), f"k={k:g}: reused Scheduler gave {got}, fresh gave {want}"


# ═══════════════════════════════════════════════════════════════════════════
# RunPlan
# ═══════════════════════════════════════════════════════════════════════════


def test_plan_and_run_agree_with_the_plan_free_call():
    """A plan is a factoring of run(), not a second implementation."""
    from hallsim.scheduler import RunPlan, Scheduler

    comp = _two_path_composite(_EvolveFirst())
    sched = Scheduler()

    plan = sched.plan(comp, (0.0, 2.0), macro_dt=1.0, save_dt=0.5)
    assert isinstance(plan, RunPlan)
    assert plan.composite is comp

    started = comp.with_initial(jnp.array([3.0, 1.0]))
    direct = sched.run(started, (0.0, 2.0), macro_dt=1.0, save_dt=0.5)
    via = sched.run(plan, params_from=started)
    assert jnp.array_equal(direct.ys, via.ys)
    assert jnp.array_equal(direct.ts, via.ts)


def test_a_plan_refuses_resolution_arguments():
    """``t_span``/``save_dt``/``adjoint`` are what a plan resolved. Accepting
    them silently would let a caller believe a plan had been re-resolved when
    it had not."""
    from hallsim.scheduler import Scheduler

    sched = Scheduler()
    plan = sched.plan(_two_path_composite(_EvolveFirst()), (0.0, 1.0))
    with pytest.raises(TypeError, match="alongside a RunPlan"):
        sched.run(plan, (0.0, 99.0))


def test_run_requires_a_span_without_a_plan():
    from hallsim.scheduler import Scheduler

    with pytest.raises(TypeError, match="requires t_span"):
        Scheduler().run(_two_path_composite(_EvolveFirst()))


def test_scheduler_carries_no_per_run_state():
    """A Scheduler is policy plus one plan memo. Per-run scratch on a shared
    object makes it non-reentrant and can key a cached core with another run's
    values — ``_jump_ts`` was exactly that, and now rides on the plan.
    """
    from hallsim.scheduler import Scheduler

    sched = Scheduler()
    assert not hasattr(sched, "_jump_ts")

    comp = _two_path_composite(_EvolveFirst())
    plan = sched.plan(comp, (0.0, 1.0), macro_dt=1.0)
    assert hasattr(plan, "jump_ts")


def test_plan_memo_holds_one_entry():
    """The memo is deliberately size-1: its key only has to be conservative,
    where a growing cache's key has to be complete or it hands one composite's
    resolution to another."""
    from hallsim.scheduler import Scheduler

    sched = Scheduler()
    a = _two_path_composite(_EvolveFirst())
    b = _two_path_composite(_EvolveSecond())
    for comp in (a, b, a, b):
        sched.run(comp, (0.0, 1.0), macro_dt=1.0)
    assert sched._last_plan is not None
    assert sched._last_plan[1].composite is b


def test_plan_reuse_matches_a_fresh_run_per_parameter_value():
    """A plan resolved once, then fed new parameter values, must agree
    exactly with resolving each value from scratch.

    This is the sweep case: resolution is a function of (policy, composite,
    span), and a sweep changes only values. Reusing the resolution asserts the
    stiffness verdict holds across them; the answer must not otherwise move.
    """
    from hallsim.scheduler import Scheduler

    def build(rate):
        return Composite(
            processes={"d": ContinuousDecay(rate=rate)},
            topology={"d": {"x": "c/x"}},
            semantic_validation=False,
        )

    rates = [0.1, 0.25, 0.4]
    sched = Scheduler()
    fresh = [
        sched.run(build(r), (0.0, 2.0), macro_dt=1.0, save_dt=0.5).ys
        for r in rates
    ]

    reused = Scheduler()
    plan = reused.plan(build(rates[0]), (0.0, 2.0), macro_dt=1.0, save_dt=0.5)
    for r, want in zip(rates, fresh):
        got = reused.run(plan, params_from=build(r)).ys
        assert jnp.array_equal(got, want), f"rate={r} diverged under reuse"


def test_plan_reuse_refuses_a_different_structure():
    """Only values may differ. A different wiring reuses column indices and a
    traced core that belong to another composite — the failure the structural
    fingerprint exists to make unreachable."""
    from hallsim.scheduler import Scheduler

    sched = Scheduler()
    plan = sched.plan(_two_path_composite(_EvolveFirst()), (0.0, 1.0))
    with pytest.raises(ValueError, match="must match the plan's structure"):
        sched.run(plan, params_from=_two_path_composite(_EvolveSecond()))


def test_params_from_without_a_plan_is_refused():
    from hallsim.scheduler import Scheduler

    comp = _two_path_composite(_EvolveFirst())
    with pytest.raises(TypeError, match="without a RunPlan"):
        Scheduler().run(comp, (0.0, 1.0), params_from=comp)


def test_verify_plan_reports_a_moved_verdict():
    """Reuse assumes the routing verdict is stable over the values swept.
    ``verify_plan`` turns that assumption into a measurement — empty when the
    verdict held, and naming the group when it did not."""
    from hallsim.scheduler import Scheduler

    def build(k):
        return Composite(
            processes={"p": _Relax(k=k)},
            topology={"p": {"x": "a/x", "d": "a/d"}},
            semantic_validation=False,
        )

    sched = Scheduler()
    plan = sched.plan(build(1.0), (0.0, 1.0), macro_dt=1.0)
    assert sched.verify_plan(plan, build(1.0)) == {}

    moved = sched.verify_plan(plan, build(1e6))
    assert moved, "a 1e6x rate change left the verdict unchanged"
    for planned, actual in moved.values():
        assert planned != actual


# ═══════════════════════════════════════════════════════════════════════════
# Interpolated coupling reaches every solved group, not just the previous one
# ═══════════════════════════════════════════════════════════════════════════


class _Osc2(Process):
    """Fast driver."""

    timescale: float = eqx.field(static=True, default=1.0)
    w: float = 6.0

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EVOLVED, default=1.0),
            "v": Port(role=PortRole.EVOLVED, default=0.0),
        }

    def derivative(self, t, state):
        return {"x": state["v"], "v": -self.w**2 * state["x"]}


class _Inert2(Process):
    """Coupled to nothing — its only job is to sit between two groups."""

    timescale: float = eqx.field(static=True, default=10.0)

    def ports_schema(self):
        return {"z": Port(role=PortRole.EVOLVED, default=1.0)}

    def derivative(self, t, state):
        return {"z": -0.2 * state["z"]}


class _Driven2(Process):
    """Reads the driver, two group positions away."""

    timescale: float = eqx.field(static=True, default=100.0)

    def ports_schema(self):
        return {
            "y": Port(role=PortRole.EVOLVED, default=0.0),
            "u": Port(role=PortRole.INPUT, default=1.0),
        }

    def derivative(self, t, state):
        return {"y": 0.1 * state["u"] - 0.05 * state["y"]}


def _spaced_composite(extra=None, extra_topo=None):
    procs = {"drv": _Osc2(), "mid": _Inert2(), "dvn": _Driven2()}
    topo = {
        "drv": {"x": "s/x", "v": "s/v"},
        "mid": {"z": "s/z"},
        "dvn": {"y": "s/y", "u": "s/x"},
    }
    if extra:
        procs.update(extra)
        topo.update(extra_topo or {})
    return Composite(processes=procs, topology=topo, semantic_validation=False)


@pytest.mark.parametrize("eager", [False, True])
def test_interpolated_coupling_survives_an_inert_group_between(eager):
    """Inserting an unrelated group between a driver and its consumer must not
    change the interpolated answer.

    The interpolant used to carry only the immediately preceding group, so a
    non-adjacent edge silently fell back to frozen — and the mode still
    reported itself as interpolated. Structurally irrelevant perturbations are
    exactly what a splitting scheme must be invariant to.
    """
    from hallsim.scheduler import Scheduler

    extra, extra_topo = None, None
    if eager:  # a DISCRETE process forces the eager loop, a separate code path
        extra = {"tick": _Ticker2()}
        extra_topo = {"tick": {"c": "s/c"}}

    def endpoint(groups):
        comp = _spaced_composite(extra, extra_topo)
        res = Scheduler(groups=groups, coupling_mode="interpolated").run(
            comp, (0.0, 10.0), macro_dt=2.0, save_dt=2.0
        )
        return res.ys[-1][comp.store_keys().index("s/y")]

    adjacent = endpoint({"gA": ["drv"], "gC": ["dvn"]})
    spaced = endpoint({"gA": ["drv"], "gB": ["mid"], "gC": ["dvn"]})
    assert jnp.allclose(adjacent, spaced, rtol=1e-9, atol=1e-12), (
        f"inert group changed the answer: adjacent {adjacent} vs "
        f"spaced {spaced}"
    )


def test_interpolated_beats_frozen_on_a_non_adjacent_edge():
    """And it must actually interpolate. Bit-identical to frozen is the
    signature of the edge being dropped."""
    from hallsim.scheduler import Scheduler

    groups = {"gA": ["drv"], "gB": ["mid"], "gC": ["dvn"]}

    def endpoint(mode):
        comp = _spaced_composite()
        res = Scheduler(groups=groups, coupling_mode=mode).run(
            comp, (0.0, 10.0), macro_dt=2.0, save_dt=2.0
        )
        return float(res.ys[-1][comp.store_keys().index("s/y")])

    comp = _spaced_composite()
    ref = float(
        Scheduler()
        .run(comp, (0.0, 10.0), macro_dt=10.0 / 512, save_dt=10.0)
        .ys[-1][comp.store_keys().index("s/y")]
    )
    frozen, interp = endpoint("frozen"), endpoint("interpolated")
    assert frozen != interp, "interpolated is bit-identical to frozen"
    assert abs(interp - ref) < abs(
        frozen - ref
    ), f"interpolated {interp} is no closer to {ref} than frozen {frozen}"


class _Ticker2(Process):
    kind: ProcessKind = ProcessKind.DISCRETE
    dt_step: float = eqx.field(static=True, default=1.0)

    def ports_schema(self):
        return {"c": Port(role=PortRole.LATCHED, default=0.0)}

    def update(self, t, state):
        return {"c": state["c"] + 1.0}


# ═══════════════════════════════════════════════════════════════════════════
# Waveform relaxation: iterate the Lie sweep until the coupling converges
# ═══════════════════════════════════════════════════════════════════════════


class _CycleOsc(Process):
    """Oscillator pushed by the slow group — the loop's backward edge."""

    timescale: float = eqx.field(static=True, default=1.0)
    w: float = 6.0
    fb: float = 0.4

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EVOLVED, default=1.0),
            "v": Port(role=PortRole.EVOLVED, default=0.0),
            "back": Port(role=PortRole.INPUT, default=0.0),
        }

    def derivative(self, t, s):
        return {
            "x": s["v"],
            "v": -self.w**2 * s["x"] - 0.1 * s["v"] + self.fb * s["back"],
        }


class _CycleDriven(Process):
    timescale: float = eqx.field(static=True, default=100.0)

    def ports_schema(self):
        return {
            "y": Port(role=PortRole.EVOLVED, default=0.5),
            "u": Port(role=PortRole.INPUT, default=0.0),
        }

    def derivative(self, t, s):
        return {"y": 0.15 * s["u"] - 0.05 * s["y"]}


def _cycle_composite():
    return Composite(
        processes={"drv": _CycleOsc(), "dvn": _CycleDriven()},
        topology={
            "drv": {"x": "c/x", "v": "c/v", "back": "c/y"},
            "dvn": {"y": "c/y", "u": "c/x"},
        },
        semantic_validation=False,
    )


_CYCLE_GROUPS = {"gA": ["drv"], "gB": ["dvn"]}


def _cycle_error(sweeps, macro_dt, ref):
    from hallsim.scheduler import Scheduler

    ys = (
        Scheduler(
            groups=_CYCLE_GROUPS,
            coupling_mode="interpolated",
            waveform_sweeps=sweeps,
        )
        .run(
            _cycle_composite(),
            (0.0, 10.0),
            macro_dt=macro_dt,
            save_dt=macro_dt,
        )
        .ys[-1]
    )
    return float(jnp.max(jnp.abs(ys - ref)))


def test_waveform_relaxation_recovers_second_order_on_a_cycle():
    """A cycle holds one-pass splitting at first order however good the
    interpolant: the backward edge always reads the previous macro step.
    Iterating the sweep lets each group see the others *within* the window,
    which cancels the leading error term.

    Asserts the order from successive halvings, not a single error — a lone
    ratio can be a sign cancellation rather than a convergence rate.
    """
    from hallsim.scheduler import Scheduler

    comp = _cycle_composite()
    ref = (
        Scheduler()
        .run(comp, (0.0, 10.0), macro_dt=10.0 / 2048, save_dt=10.0)
        .ys[-1]
    )

    dts = [1.0, 0.5, 0.25]
    one = [_cycle_error(1, dt, ref) for dt in dts]
    many = [_cycle_error(2, dt, ref) for dt in dts]

    def order(errs):
        return float(jnp.log2(jnp.asarray(errs[-2]) / jnp.asarray(errs[-1])))

    assert order(one) < 1.5, f"one-pass already above first order: {one}"
    assert order(many) > 1.6, f"sweeps did not reach second order: {many}"
    assert (
        many[-1] < one[-1] / 10
    ), f"sweeps bought less than 10x at the finest step: {many} vs {one}"


def test_one_sweep_is_the_default_and_unchanged():
    """``waveform_sweeps=1`` must be exactly today's one-pass Lie split."""
    from hallsim.scheduler import Scheduler

    def run(**kw):
        return (
            Scheduler(groups=_CYCLE_GROUPS, coupling_mode="interpolated", **kw)
            .run(_cycle_composite(), (0.0, 10.0), macro_dt=1.0, save_dt=1.0)
            .ys
        )

    assert jnp.array_equal(run(), run(waveform_sweeps=1))


def test_sweeps_with_frozen_coupling_is_refused():
    """A frozen fill is the same constant on every sweep, so extra passes
    would cost k x and change nothing — the silent no-op this guards."""
    from hallsim.scheduler import Scheduler

    with pytest.raises(ValueError, match="does nothing"):
        Scheduler(
            groups=_CYCLE_GROUPS,
            coupling_mode="frozen",
            waveform_sweeps=3,
        ).run(_cycle_composite(), (0.0, 10.0), macro_dt=1.0)


def test_sweeps_must_be_at_least_one():
    from hallsim.scheduler import Scheduler

    with pytest.raises(ValueError, match="must be >= 1"):
        Scheduler(waveform_sweeps=0)


def test_an_event_composite_runs_inside_a_trace():
    """A jitted loss over a composite with an EVENT process must not read
    the compiled lane's event record eagerly; the deltas land inside the
    scan and the trajectory is what the loss sees."""
    import equinox as eqx

    from hallsim.models.kick_event import KickEvent

    class Decay(Process):
        rate: float = 0.1

        def ports_schema(self):
            return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

        def derivative(self, t, state):
            return {"x": -self.rate * state["x"]}

    comp = Composite(
        processes={
            "d": Decay(),
            "kick": KickEvent(kick_time=5.0, deltas={"x": 3.0}),
        },
        topology={"d": {"x": "pool/x"}, "kick": {"x": "pool/x"}},
        semantic_validation=False,
    )

    def final_x(comp):
        res = Scheduler().run(
            comp, t_span=(0.0, 10.0), macro_dt=1.0, save_dt=1.0
        )
        return res.get("pool/x")[-1]

    eager = float(final_x(comp))
    traced = float(eqx.filter_jit(final_x)(comp))
    assert traced == pytest.approx(eager, rel=1e-6)
    # the kick landed: more than a pure decay would leave at t = 10
    assert eager > float(jnp.exp(-0.1 * 10.0)) + 0.5


def test_an_event_composite_with_two_groups_runs_inside_a_trace():
    """Two timescale groups plus an EVENT process route through the eager
    macro-step loop; under a trace the loop cannot ask whether the event
    fired, so the masked delta lands unconditionally and the trajectory is
    what the loss sees."""
    import equinox as eqx

    from hallsim.models.kick_event import KickEvent

    class Decay(Process):
        rate: float = 0.1
        timescale: float | None = eqx.field(static=True, default=None)

        def ports_schema(self):
            return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

        def derivative(self, t, state):
            return {"x": -self.rate * state["x"]}

    comp = Composite(
        processes={
            "fast": Decay(timescale=1.0),
            "slow": Decay(rate=0.01, timescale=1000.0),
            "kick": KickEvent(kick_time=5.0, deltas={"x": 3.0}),
        },
        topology={
            "fast": {"x": "pool/x"},
            "slow": {"x": "pool/y"},
            "kick": {"x": "pool/x"},
        },
        semantic_validation=False,
    )
    assert len(comp.auto_groups()) == 2

    def final_x(comp):
        # Interpolated coupling with an event is the eager loop, not a scan.
        res = Scheduler(coupling_mode="interpolated").run(
            comp, t_span=(0.0, 10.0), macro_dt=1.0, save_dt=1.0
        )
        return res.get("pool/x")[-1]

    eager = float(final_x(comp))
    traced = float(eqx.filter_jit(final_x)(comp))
    assert traced == pytest.approx(eager, rel=1e-6)
    assert eager > float(jnp.exp(-0.1 * 10.0)) + 0.5


def test_a_non_finite_jacobian_at_y0_routes_explicit_and_runs():
    """``d/dx sqrt(x)`` is infinite at x = 0, so the stiffness analysis has
    no eigenvalues to read and Newton no Jacobian to use; the explicit solver
    integrates away from the singular point (Koo 2013, Ferreira 2003 and
    others in the BioModels census)."""
    import jax.numpy as jnp
    import numpy as np

    from hallsim.composite import Composite
    from hallsim.process import Port, PortRole, Process
    from hallsim.scheduler import Scheduler

    class Root(Process):
        def ports_schema(self):
            return {"x": Port(role=PortRole.EVOLVED, default=0.0)}

        def derivative(self, t, state):
            return {"x": jnp.sqrt(state["x"]) + 1.0}

    comp = Composite({"r": Root()}, {"r": {"x": "p/x"}}, validate=False)
    res = Scheduler().run(comp, t_span=(0.0, 2.0), macro_dt=2.0, save_dt=0.5)
    x = np.asarray(res.get("p/x"))
    assert np.isfinite(x).all() and x[-1] > 2.0


def test_a_model_that_turns_stiff_is_rerouted_to_the_implicit_solver(caplog):
    """Non-stiff at y0, so the verdict routes it explicit; the relaxation
    rate then climbs to 1e6 and the explicit solver runs out of steps. The
    Scheduler re-runs the group implicitly, keeps that verdict, and the
    trajectory follows the exact solution cos t."""
    import jax.numpy as jnp
    import numpy as np

    from hallsim.composite import Composite
    from hallsim.process import Port, PortRole, Process
    from hallsim.scheduler import Scheduler

    T = 20.0

    class Stiffening(Process):
        def ports_schema(self):
            return {"y": Port(role=PortRole.EVOLVED, default=1.0)}

        def derivative(self, t, state):
            k = 1.0 + 1e6 * (t / T) ** 4
            y = state["y"]
            return {"y": -k * (y - jnp.cos(t)) - jnp.sin(t)}

    comp = Composite({"s": Stiffening()}, {"s": {"y": "p/y"}}, validate=False)
    sched = Scheduler(max_steps=20_000)
    with caplog.at_level("WARNING"):
        res = sched.run(comp, t_span=(0.0, T), macro_dt=T, save_dt=1.0)
    y = np.asarray(res.get("p/y"))
    assert np.isfinite(y).all()
    assert abs(y[-1] - np.cos(T)) < 1e-3
    assert "did not solve on the explicit solver" in caplog.text
    # The verdict is remembered: a second run goes implicit at once.
    caplog.clear()
    with caplog.at_level("WARNING"):
        res2 = sched.run(comp, t_span=(0.0, T), macro_dt=T, save_dt=1.0)
    assert "did not solve" not in caplog.text
    assert abs(float(np.asarray(res2.get("p/y"))[-1]) - np.cos(T)) < 1e-3


def _pole_composite():
    """``x`` decays at ``h / (1 - h)`` while ``h`` climbs through 1: the rate
    has a pole at t = 10, the shape of a saturating fraction written as
    ``f / (1 - f)`` once a perturbation pushes ``f`` past 1."""
    from hallsim.composite import Composite
    from hallsim.process import Port, PortRole, Process

    class Pole(Process):
        def ports_schema(self):
            return {
                "x": Port(role=PortRole.EVOLVED, default=1.0),
                "h": Port(role=PortRole.EVOLVED, default=0.0),
            }

        def derivative(self, t, state):
            h = state["h"]
            return {"x": -state["x"] * h / (1.0 - h), "h": 0.1 + 0.0 * h}

    return Composite(
        {"s": Pole()}, {"s": {"x": "p/x", "h": "p/h"}}, validate=False
    )


def test_a_finite_time_singularity_is_not_rerouted_as_stiffness(caplog):
    """The explicit solver cannot pass a pole and spends its budget on
    rejected steps. That is not stiffness: an implicit solver steps across
    the pole and returns a finite, meaningless trajectory, so the Scheduler
    reports the failure instead of re-running."""
    from hallsim.scheduler import Scheduler

    comp = _pole_composite()
    sched = Scheduler(max_steps=20_000, throw=False)
    with caplog.at_level("WARNING"):
        res = sched.run(comp, t_span=(0.0, 20.0), macro_dt=20.0, save_dt=1.0)
    assert not bool(res.ok)
    assert res.stats["default"]["solver"] == "UnrolledTsit5"
    assert "step size collapsed" in caplog.text
    assert "did not solve on the explicit solver" not in caplog.text


def test_a_finite_time_singularity_raises_under_its_own_name():
    """Eagerly and inside a trace, the raised error says the step size
    collapsed, so the reader looks for a singularity and not a solver knob."""
    import equinox as eqx

    from hallsim.scheduler import Scheduler

    comp = _pole_composite()

    def final_x(comp):
        res = Scheduler(max_steps=20_000).run(
            comp, t_span=(0.0, 20.0), macro_dt=20.0, save_dt=1.0
        )
        return res.get("p/x")[-1]

    with pytest.raises(Exception, match="step size collapsed"):
        final_x(comp)
    with pytest.raises(Exception, match="step size collapsed"):
        eqx.filter_jit(final_x)(comp)


def _burst_composite():
    """Two uncoupled members. ``a`` is forced at a frequency its step budget
    cannot follow until t = 1, so its first window runs out of steps."""
    from hallsim.composite import Composite
    from hallsim.process import Port, PortRole, Process

    class Burst(Process):
        def ports_schema(self):
            return {"y": Port(role=PortRole.EVOLVED, default=0.0)}

        def derivative(self, t, state):
            w = jnp.where(t < 1.0, 2000.0, 1.0)
            return {"y": w * jnp.cos(w * t) + 0.0 * state["y"]}

    class Slow(Process):
        def ports_schema(self):
            return {"y": Port(role=PortRole.EVOLVED, default=1.0)}

        def derivative(self, t, state):
            return {"y": -0.1 * state["y"]}

    return Composite(
        {"a": Burst(), "b": Slow()},
        {"a": {"y": "p/a"}, "b": {"y": "p/b"}},
        validate=False,
    )


def _burst_scheduler(**kwargs):
    from hallsim.scheduler import Scheduler

    return Scheduler(
        solver=dfx.Tsit5(),
        groups={"a": ["a"], "b": ["b"]},
        max_steps=200,
        **kwargs,
    )


def test_a_failed_solve_names_its_group_on_the_error():
    from hallsim.scheduler import Scheduler, SolveFailed

    with pytest.raises(SolveFailed, match="group 'a' did not solve") as err:
        _burst_scheduler().run(
            _burst_composite(), t_span=(0.0, 5.0), macro_dt=1.0
        )
    assert err.value.group == "a" and not err.value.collapsed
    with pytest.raises(SolveFailed) as err:
        Scheduler(max_steps=20_000).run(
            _pole_composite(), t_span=(0.0, 20.0), macro_dt=20.0
        )
    assert err.value.group == "default" and err.value.collapsed


def test_a_run_that_raises_stops_solving_at_the_first_failure():
    """Nothing after a failed solve is kept when the run raises, so the
    windows after it are not solved; with ``throw=False`` they are, since
    the trajectory is what the caller reads."""
    comp = _burst_composite()
    steps = {}
    for throw in (True, False):
        plan = _burst_scheduler(throw=throw).plan(
            comp, t_span=(0.0, 5.0), macro_dt=1.0
        )
        ts, ys, stats = plan.core(comp, comp.initial_state_vec(), None)
        steps[throw] = {g: int(stats[g]["num_solver_steps"]) for g in "ab"}
        assert stats["a"]["result"] == dfx.RESULTS.max_steps_reached
        if throw:
            after = ys[ts >= 1.0]
            assert bool(jnp.all(after == after[0]))
    assert steps[True]["a"] == 200 < steps[False]["a"]
    assert steps[True]["b"] < steps[False]["b"]


def test_each_composite_runs_from_its_own_initial_state():
    """Two composites of one structure that differ only in their start,
    through one Scheduler, start where each says: the plan memo is shared
    across starts, so execution must read the handed composite's."""
    from hallsim.handles import with_handles
    from hallsim.scheduler import Scheduler

    def build(x0):
        return Composite(
            processes={"a": ContinuousDecay()},
            topology={"a": {"x": "cell/x"}},
            initial={"cell/x": x0},
            semantic_validation=False,
        )

    scheduler = Scheduler()
    first = scheduler.run(build(1.0), t_span=(0.0, 4.0))
    second = scheduler.run(build(3.0), t_span=(0.0, 4.0))
    assert float(jnp.asarray(first.ys)[0, 0]) == pytest.approx(1.0)
    assert float(jnp.asarray(second.ys)[0, 0]) == pytest.approx(3.0)
    # A handle-applied variant keeps the base composite's initial state.
    kept = with_handles(build(3.0), {}, registry={}).initial_state()
    assert float(kept["cell/x"]) == 3.0


def test_a_time_triggered_event_fires_at_its_time_not_the_next_macro_step():
    """A process that names its trigger time as a discontinuity makes it a
    sync point, so an event due 3 s into a 10 s macro step fires at 3 s,
    and a pair of events inside one macro step are both seen."""
    from hallsim.scheduler import Scheduler

    class Kick(Process):
        kind: ProcessKind = ProcessKind.EVENT

        def ports_schema(self):
            return {"flag": Port(role=PortRole.LATCHED, default=0.0)}

        def condition(self, t, state):
            return t > 3.0

        def handler(self, t, state):
            return {"flag": 1.0}

        def discontinuity_times(self):
            return (3.0 + 1e-9,)

    comp = Composite(
        processes={"a": ContinuousDecay(), "k": Kick()},
        topology={"a": {"x": "cell/x"}, "k": {"flag": "cell/flag"}},
        semantic_validation=False,
    )
    result = Scheduler().run(comp, t_span=(0.0, 20.0), macro_dt=10.0)
    assert result.events, "the event never fired"
    ev = result.events[0]
    fired_at = float(
        next(v for k, v in vars(ev).items() if k in ("time", "t", "t_fired"))
    )
    assert fired_at == pytest.approx(3.0, abs=1e-6), vars(ev)


class TestBatchChunking:
    """One vmapped `while_loop` has a single trip count, so a wide batch makes
    every member step as often as its slowest. Chunking bounds that."""

    def _population(self, n):
        from hallsim.composite import single_process_composite

        class Relax(Process):
            def ports_schema(self):
                return {
                    "x": Port(role=PortRole.EVOLVED, default=1.0),
                    "k": Port(role=PortRole.EVOLVED, default=1.0),
                }

            def derivative(self, t, state):
                return {"x": -state["k"] * state["x"] ** 3, "k": 0.0}

        comp = single_process_composite(Relax(), "p")
        keys = comp.store_keys()
        rates = jnp.exp(
            jnp.linspace(-3.0, 3.0, n)
        )  # spread, so trip counts differ
        y0 = (
            jnp.broadcast_to(comp.initial_state_vec(keys), (n, len(keys)))
            .at[:, keys.index("p/k")]
            .set(rates)
        )
        return comp.with_initial(y0)

    def _run(self, pop, chunk):
        return Scheduler(batch_chunk=chunk).run(
            pop, t_span=(0.0, 50.0), macro_dt=50.0, save_dt=10.0
        )

    def test_chunks_see_their_own_member_parameters(self):
        from hallsim.composite import single_process_composite

        class Decay(Process):
            rate: jnp.ndarray = eqx.field(
                default_factory=lambda: jnp.asarray(1.0)
            )

            def ports_schema(self):
                return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

            def derivative(self, t, state):
                return {"x": -self.rate * state["x"]}

        comp = single_process_composite(Decay(), "p")
        rates = jnp.linspace(0.1, 2.0, 40)
        pop = comp.with_initial(
            jnp.broadcast_to(comp.initial_state_vec(), (40, 1))
        ).with_member_params({"p.rate": rates})
        whole = self._run(pop, 0)
        chunked = self._run(pop, 16)
        assert jnp.allclose(whole.ys, chunked.ys, rtol=0.0, atol=1e-12)
        expected = jnp.exp(-rates[None, :] * whole.ts[:, None])
        assert jnp.allclose(whole.get("p/x"), expected, atol=1e-6)

    def test_chunking_changes_no_member(self):
        """Members are independent, so the split changes nothing but the
        last bits: XLA generates each batch width its own code, and an
        unrolled stage sum may contract its multiply-adds differently."""
        pop = self._population(80)
        whole = self._run(pop, 0)
        chunked = self._run(pop, 16)
        assert jnp.allclose(whole.ys, chunked.ys, rtol=0.0, atol=1e-12)
        assert jnp.array_equal(whole.ts, chunked.ts)

    def test_every_chunk_width_agrees(self):
        pop = self._population(72)
        ref = self._run(pop, 0).ys
        for width in (8, 16, 32, 64, 128):
            assert jnp.allclose(
                self._run(pop, width).ys, ref, rtol=0.0, atol=1e-12
            ), width

    def test_stats_come_back_per_member_in_order(self):
        pop = self._population(48)
        whole = self._run(pop, 0).stats["default"]["num_solver_steps"]
        chunked = self._run(pop, 16).stats["default"]["num_solver_steps"]
        assert whole.shape == (48,)
        assert jnp.array_equal(whole, chunked)

    def test_zero_disables_and_none_chunks_a_cpu_batch(self):
        from hallsim.config import DEFAULT_BATCH_CHUNK

        y0 = jnp.ones((8, 3))
        assert Scheduler(batch_chunk=0)._chunk_width(y0) is None
        assert Scheduler(batch_chunk=8)._chunk_width(y0) == 8
        assert (
            Scheduler()._chunk_width(y0) == DEFAULT_BATCH_CHUNK
            if Scheduler._platform(y0) == "cpu"
            else Scheduler()._chunk_width(y0) is None
        )

    def test_a_traced_batch_is_never_chunked(self):
        """Chunking is a Python-side split; under a trace there is one program
        and the width is not known here."""
        seen = []

        def f(y):
            seen.append(Scheduler()._chunk_width(y))
            return y.sum()

        jax.jit(f)(jnp.ones((8, 3)))
        assert seen == [None]

    def test_a_negative_width_is_refused(self):
        with pytest.raises(ValueError, match="batch_chunk"):
            Scheduler(batch_chunk=-1)


class TestGridSaves:
    """A lockstep solve whose saves all lie on its step grid carries only the
    step endpoints as dense output, and saves what the dense solver saves."""

    def _comp(self, two_groups=False):
        from hallsim.composite import single_process_composite

        class Osc(Process):
            timescale: float = eqx.field(static=True, default=1.0)

            def ports_schema(self):
                return {
                    "x": Port(role=PortRole.EVOLVED, default=1.0),
                    "v": Port(role=PortRole.EVOLVED, default=0.0),
                }

            def derivative(self, t, state):
                return {
                    "x": state["v"],
                    "v": -jnp.sin(state["x"])
                    - 0.2 * state["v"]
                    + 0.5 * jnp.cos(0.7 * t),
                }

        class Follower(Process):
            timescale: float = eqx.field(static=True, default=100.0)

            def ports_schema(self):
                return {
                    "y": Port(role=PortRole.EVOLVED, default=0.0),
                    "x": Port(role=PortRole.INPUT, default=0.0),
                }

            def derivative(self, t, state):
                return {"y": 0.1 * (state["x"] - state["y"])}

        if not two_groups:
            return single_process_composite(Osc(), "p")
        return Composite(
            processes={"p": Osc(), "f": Follower()},
            topology={"p": {"x": "x", "v": "v"}, "f": {"y": "y", "x": "x"}},
            validate=False,
            semantic_validation=False,
        )

    def _dense_only(self, monkeypatch):
        """Record every endpoint request and grant none of it."""
        import hallsim.scheduler as mod
        import hallsim.solvers as solvers

        asked = []

        def keep_dense(solver, dense=True):
            asked.append(dense)
            return solvers.unrolled(solver, dense=True)

        monkeypatch.setattr(mod, "unrolled", keep_dense)
        return asked

    def test_saves_on_the_step_grid_are_recognised(self):
        on = np.linspace(0.0, 10.0, 11)
        off = np.linspace(0.0, 10.0, 7)
        assert Scheduler._saves_on_grid(on, 0.0, 10.0, 0.5)
        assert not Scheduler._saves_on_grid(off, 0.0, 10.0, 0.5)
        assert not Scheduler._saves_on_grid(None, 0.0, 10.0, 0.5)
        seen = {}

        def probe(ts):
            seen["grid"] = Scheduler._saves_on_grid(ts, 0.0, 10.0, 0.5)
            return ts

        jax.make_jaxpr(probe)(jnp.linspace(0.0, 10.0, 11))
        assert seen["grid"] is False

    @pytest.mark.parametrize("two_groups", [False, True], ids=["fast", "scan"])
    def test_on_grid_saves_match_the_dense_solver(
        self, monkeypatch, two_groups
    ):
        comp = self._comp(two_groups)
        kw = dict(t_span=(0.0, 30.0), macro_dt=10.0, save_dt=0.5)
        groups = {"a": ["p"], "b": ["f"]} if two_groups else None
        asked = self._dense_only(monkeypatch)
        dense = Scheduler(fixed_dt=0.05, groups=groups).run(comp, **kw)
        assert False in asked
        monkeypatch.undo()
        ends = Scheduler(fixed_dt=0.05, groups=groups).run(comp, **kw)
        assert jnp.array_equal(dense.ts, ends.ts)
        assert float(jnp.max(jnp.abs(dense.ys - ends.ys))) < 1e-12

    def test_off_grid_saves_keep_the_dense_output(self, monkeypatch):
        comp = self._comp()
        asked = self._dense_only(monkeypatch)
        Scheduler(fixed_dt=0.05).run(
            comp, t_span=(0.0, 30.0), macro_dt=30.0, save_dt=0.07
        )
        assert False not in asked


class TestUnrollWidth:
    """The unrolled stages serve a narrow group; a wide one keeps diffrax's
    stage loop, which compiles several times faster at the same speed."""

    @pytest.mark.parametrize("cap, unrolled_used", [(1, False), (64, True)])
    def test_the_width_cap_picks_the_stage_form(
        self, monkeypatch, cap, unrolled_used
    ):
        import hallsim.scheduler as mod
        from hallsim.composite import single_process_composite

        class Pair(Process):
            def ports_schema(self):
                return {
                    "x": Port(role=PortRole.EVOLVED, default=1.0),
                    "y": Port(role=PortRole.EVOLVED, default=0.0),
                }

            def derivative(self, t, state):
                return {"x": -state["x"], "y": state["x"] - state["y"]}

        used = []
        real = dfx.diffeqsolve

        def spy(terms, solver, *args, **kwargs):
            used.append(type(solver).__name__)
            return real(terms, solver, *args, **kwargs)

        monkeypatch.setattr(dfx, "diffeqsolve", spy)
        monkeypatch.setattr(mod, "UNROLL_MAX_STATES", cap)
        comp = single_process_composite(Pair(), "p")
        res = Scheduler(fixed_dt=0.1).run(
            comp, t_span=(0.0, 5.0), macro_dt=5.0, save_dt=1.0
        )
        assert used
        assert all(n.startswith("Unrolled") == unrolled_used for n in used)
        expected = jnp.exp(-res.ts)
        assert jnp.allclose(res.get("p/x"), expected, atol=1e-6)


class TestReducedRHS:
    """The group's own columns spliced by slices give the index form."""

    def test_slice_form_matches_the_index_form(self):
        from hallsim.scheduler import _FrozenFill, _ReducedRHS, _reduced

        def base(t, y, args=None):
            return jnp.cumsum(y) * (1.0 + jnp.arange(y.shape[-1]))

        full = jnp.arange(10.0) + 1.0
        for own in ([0, 1, 2], [3, 4, 7, 8], [9], list(range(10))):
            own = jnp.asarray(own)
            index = _ReducedRHS(base=base, own=own, fill=_FrozenFill(full))
            sliced = _reduced(base, own, _FrozenFill(full), 10)
            y = full[own] * 2.0
            assert jnp.array_equal(index(0.0, y), sliced(0.0, y)), own
        whole = _reduced(base, jnp.arange(10), _FrozenFill(full), 10)
        assert whole.runs == ((0, 10),)
        seen = {}

        def probe(own):
            seen["runs"] = _reduced(base, own, _FrozenFill(full), 10).runs
            return own

        jax.make_jaxpr(probe)(jnp.asarray([1, 2]))
        assert seen["runs"] == ()

    def test_interpolated_fill_slice_form_matches_the_index_form(self):
        from hallsim.scheduler import _InterpFill, _interp_fill

        full = jnp.arange(8.0)
        ys = jnp.stack([jnp.arange(3.0), jnp.arange(3.0) + 10.0])
        for idx in ([1, 2, 3], [5, 1, 6], [0, 7, 4]):
            idx = np.asarray(idx)
            index = _InterpFill(
                full=full, t0=0.0, t1=1.0, ys=ys, idx=jnp.asarray(idx)
            )
            sliced = _interp_fill(full, 0.0, 1.0, ys, idx)
            for t in (0.0, 0.25, 1.0):
                assert jnp.allclose(index(t), sliced(t)), (idx, t)
        scattered = _interp_fill(full, 0.0, 1.0, ys, np.asarray([5, 1, 6]))
        assert scattered.runs == ((1, 2), (5, 7))

    def test_a_traced_composite_is_never_chunked(self):
        """A fit traces the parameters and not the start, and each chunk
        would be inlined into the caller's trace."""
        from hallsim.composite import single_process_composite

        class Decay(Process):
            rate: jnp.ndarray = eqx.field(
                default_factory=lambda: jnp.asarray(1.0)
            )

            def ports_schema(self):
                return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

            def derivative(self, t, state):
                return {"x": -self.rate * state["x"]}

        comp = single_process_composite(Decay(), "p")
        y0 = jnp.ones((8, 1))
        seen = {}

        def probe(rate):
            traced = eqx.tree_at(lambda c: c.processes["p"].rate, comp, rate)
            seen["width"] = Scheduler()._chunk_width(y0, False, traced)
            return rate

        jax.make_jaxpr(probe)(jnp.asarray(0.5))
        assert seen["width"] is None
        assert Scheduler()._chunk_width(y0, False, comp) == (
            Scheduler()._chunk_width(y0)
        )
