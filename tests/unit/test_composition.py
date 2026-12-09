"""Tests for the composable architecture (Process, Composite, Scheduler).

Covers:
- Port schema declaration and roles
- Store construction from port defaults
- Topology validation (exclusive conflicts, missing mappings)
- Additive composition (two processes writing to the same store path)
- Exclusive composition (one process owns a variable)
- Mixed additive + exclusive in the same composite
- Full ODE solve via Scheduler + Diffrax
- Perturbation (kick) mid-simulation
- Differentiability through the full simulation
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from hallsim.composite import Composite
from hallsim.process import Port, PortRole, Process
from hallsim.scheduler import Scheduler, SchedulerResult
from hallsim.store import build_initial_store, validate_topology

# ═══════════════════════════════════════════════════════════════════════════
# Toy processes for testing
# ═══════════════════════════════════════════════════════════════════════════


class Production(Process):
    """Constant production: dx/dt = +rate. Abstains on the pool's value."""

    rate: float = 0.1

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=None, units="uM")}

    def derivative(self, t, state):
        return {"x": jnp.asarray(self.rate)}


class Decay(Process):
    """First-order decay: dx/dt = -rate * x."""

    rate: float = 0.05

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=1.0, units="uM")}

    def derivative(self, t, state):
        return {"x": -self.rate * state["x"]}


class ExclusiveGrowth(Process):
    """Logistic growth — exclusively owns x."""

    rate: float = 0.1
    capacity: float = 10.0

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EXCLUSIVE, default=1.0, units="cells"),
        }

    def derivative(self, t, state):
        x = state["x"]
        return {"x": self.rate * x * (1.0 - x / self.capacity)}


class TwoPort(Process):
    """Reads y (input), writes derivative to x (evolved)."""

    coupling: float = 0.5

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EVOLVED, default=0.0),
            "y": Port(role=PortRole.INPUT, default=1.0),
        }

    def derivative(self, t, state):
        return {"x": self.coupling * state["y"]}


class Oscillator(Process):
    """Simple harmonic oscillator: dx/dt = v, dv/dt = -k*x."""

    k: float = 1.0

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EVOLVED, default=1.0, units="m"),
            "v": Port(role=PortRole.EVOLVED, default=0.0, units="m/s"),
        }

    def derivative(self, t, state):
        return {
            "x": state["v"],
            "v": -self.k * state["x"],
        }


# ═══════════════════════════════════════════════════════════════════════════
# Port and Process basics
# ═══════════════════════════════════════════════════════════════════════════


class TestPortSchema:

    def test_port_roles(self):
        p = Production()
        assert set(p.ports_with_role(PortRole.EVOLVED).keys()) == {"x"}
        assert (
            p.ports_with_role(PortRole.EVOLVED)["x"].role == PortRole.EVOLVED
        )
        assert p.ports_with_role(PortRole.EXCLUSIVE) == {}
        assert p.ports_with_role(PortRole.INPUT) == {}

    def test_exclusive_role(self):
        g = ExclusiveGrowth()
        assert g.ports_with_role(PortRole.EXCLUSIVE).keys() == {"x"}
        assert g.ports_with_role(PortRole.EVOLVED) == {}

    def test_input_role(self):
        tp = TwoPort()
        assert tp.ports_with_role(PortRole.INPUT).keys() == {"y"}
        assert tp.ports_with_role(PortRole.EVOLVED).keys() == {"x"}

    def test_output_port_names(self):
        tp = TwoPort()
        assert tp.output_port_names() == {"x"}

    def test_metadata(self):
        d = Decay()
        meta = d.metadata()
        assert meta["name"] == "Decay"
        assert "x" in meta["ports"]
        assert meta["ports"]["x"]["role"] == "evolved"


# ═══════════════════════════════════════════════════════════════════════════
# Store utilities
# ═══════════════════════════════════════════════════════════════════════════


class TestStore:

    def test_build_initial_store(self):
        procs = {"prod": Production(), "decay": Decay()}
        topo = {
            "prod": {"x": "pool/x"},
            "decay": {"x": "pool/x"},
        }
        store = build_initial_store(procs, topo)
        # Both are EVOLVED writers with differing defaults, so the choice is
        # ambiguous and warned about; 'decay' wins the name tie-break.
        assert "pool/x" in store
        assert store["pool/x"].shape == ()
        assert float(store["pool/x"]) == 1.0

    def test_build_store_separate_paths(self):
        procs = {"prod": Production(), "decay": Decay()}
        topo = {
            "prod": {"x": "pool/a"},
            "decay": {"x": "pool/b"},
        }
        store = build_initial_store(procs, topo)
        assert "pool/a" in store
        assert "pool/b" in store

    def test_writer_default_outranks_reader(self):
        """An INPUT default says what a reader expects, not what the path
        holds; a writer on the same path seeds it."""

        class Reader(Process):
            def ports_schema(self):
                return {"x": Port(role=PortRole.INPUT, default=99.0)}

            def derivative(self, t, state):
                return {}

        procs = {"a_reader": Reader(), "z_writer": Decay()}
        topo = {"a_reader": {"x": "pool/x"}, "z_writer": {"x": "pool/x"}}
        store = build_initial_store(procs, topo)
        assert float(store["pool/x"]) == 1.0

    def test_initial_store_independent_of_insertion_order(self):
        topo = {"prod": {"x": "pool/x"}, "decay": {"x": "pool/x"}}
        forward = build_initial_store(
            {"prod": Production(), "decay": Decay()}, topo
        )
        reverse = build_initial_store(
            {"decay": Decay(), "prod": Production()}, topo
        )
        assert float(forward["pool/x"]) == float(reverse["pool/x"])

    def test_initial_state_survives_pytree_roundtrip(self):
        """JAX sorts dict keys when flattening, so ``processes`` comes back
        reordered from any jit/vmap/tree_at over the Composite. The initial
        state must not depend on that order."""

        class Reader(Process):
            def ports_schema(self):
                return {"x": Port(role=PortRole.INPUT, default=99.0)}

            def derivative(self, t, state):
                return {}

        comp = Composite(
            processes={"z_writer": Production(), "a_reader": Reader()},
            topology={
                "z_writer": {"x": "pool/x"},
                "a_reader": {"x": "pool/x"},
            },
            semantic_validation=False,
        )
        roundtripped = jax.tree_util.tree_map(lambda v: v, comp)
        assert (
            comp.initial_state().keys() == roundtripped.initial_state().keys()
        )
        assert float(comp.initial_state()["pool/x"]) == float(
            roundtripped.initial_state()["pool/x"]
        )


# ═══════════════════════════════════════════════════════════════════════════
# Topology validation
# ═══════════════════════════════════════════════════════════════════════════


class TestValidation:

    def test_valid_topology(self):
        procs = {"prod": Production(), "decay": Decay()}
        topo = {"prod": {"x": "pool/x"}, "decay": {"x": "pool/x"}}
        assert validate_topology(procs, topo) == []

    def test_missing_port_mapping(self):
        procs = {"tp": TwoPort()}
        topo = {"tp": {"x": "pool/x"}}  # missing "y"
        errors = validate_topology(procs, topo)
        assert any("y" in e for e in errors)

    def test_extra_topology_entry(self):
        procs = {"prod": Production()}
        topo = {"prod": {"x": "pool/x", "z": "pool/z"}}  # z not in schema
        errors = validate_topology(procs, topo)
        assert any("z" in e for e in errors)

    def test_exclusive_conflict(self):
        """Two processes both claim EXCLUSIVE on the same store path."""
        procs = {"a": ExclusiveGrowth(), "b": ExclusiveGrowth()}
        topo = {"a": {"x": "pool/x"}, "b": {"x": "pool/x"}}
        errors = validate_topology(procs, topo)
        assert any("Sole-owner conflict" in e for e in errors)

    def test_exclusive_vs_evolved_conflict(self):
        """One process EXCLUSIVE, another EVOLVED on same path."""
        procs = {"excl": ExclusiveGrowth(), "prod": Production()}
        topo = {"excl": {"x": "pool/x"}, "prod": {"x": "pool/x"}}
        errors = validate_topology(procs, topo)
        assert any("Exclusive conflict" in e for e in errors)


# ═══════════════════════════════════════════════════════════════════════════
# Composite construction
# ═══════════════════════════════════════════════════════════════════════════


class TestComposite:

    def test_build_composite(self):
        composite = Composite(
            processes={"prod": Production(), "decay": Decay()},
            topology={"prod": {"x": "pool/x"}, "decay": {"x": "pool/x"}},
        )
        assert "pool/x" in composite.store_paths()

    def test_initial_state(self):
        composite = Composite(
            processes={"prod": Production(), "decay": Decay()},
            topology={"prod": {"x": "pool/x"}, "decay": {"x": "pool/x"}},
        )
        y0 = composite.initial_state()
        assert "pool/x" in y0

    def test_store_keys_order_is_numeric_not_lexical(self):
        """Generated port names keep their numbering: node2 before node10.

        Discriminates against a plain string sort, under which a caller
        building a node-indexed array in generator order misaligns with the
        flat state and produces wrong numbers rather than an error.
        """
        n = 12
        composite = Composite(
            processes={f"p{i}": Production() for i in range(n)},
            topology={f"p{i}": {"x": f"net/node{i}"} for i in range(n)},
        )
        assert composite.store_keys() == [f"net/node{i}" for i in range(n)]

    def test_store_index_matches_flat_layout(self):
        n = 12
        composite = Composite(
            processes={f"p{i}": Production() for i in range(n)},
            topology={f"p{i}": {"x": f"net/node{i}"} for i in range(n)},
        )
        index = composite.store_index()
        keys = composite.store_keys()
        vec = composite.flatten(
            {k: jnp.asarray(float(i)) for i, k in enumerate(keys)}
        )
        for path, col in index.items():
            assert vec[col] == pytest.approx(float(keys.index(path)))

    def test_rhs_additive(self):
        """Two processes with EVOLVED ports on the same path → additive."""
        prod = Production(rate=0.1)
        decay = Decay(rate=0.05)
        composite = Composite(
            processes={"prod": prod, "decay": decay},
            topology={"prod": {"x": "pool/x"}, "decay": {"x": "pool/x"}},
        )
        rhs, keys = composite.build_rhs()
        y_vec = composite.flatten({"pool/x": jnp.array(2.0)}, keys)
        dydt = composite.unflatten(rhs(0.0, y_vec), keys)
        # Production: +0.1, Decay: -0.05 * 2.0 = -0.1 → net = 0.0
        assert jnp.allclose(dydt["pool/x"], jnp.array(0.0), atol=1e-6)

    def test_rhs_exclusive(self):
        """Single process with EXCLUSIVE port."""
        growth = ExclusiveGrowth(rate=0.1, capacity=10.0)
        composite = Composite(
            processes={"growth": growth},
            topology={"growth": {"x": "pop/cells"}},
        )
        rhs, keys = composite.build_rhs()
        y_vec = composite.flatten({"pop/cells": jnp.array(5.0)}, keys)
        dydt = composite.unflatten(rhs(0.0, y_vec), keys)
        expected = 0.1 * 5.0 * (1.0 - 5.0 / 10.0)
        assert jnp.allclose(dydt["pop/cells"], jnp.array(expected), atol=1e-6)

    def test_validation_raises(self):
        """Invalid topology raises ValueError."""
        with pytest.raises(ValueError, match="Topology validation failed"):
            Composite(
                processes={"a": ExclusiveGrowth(), "b": ExclusiveGrowth()},
                topology={"a": {"x": "pool/x"}, "b": {"x": "pool/x"}},
            )

    def test_composite_metadata(self):
        composite = Composite(
            processes={"prod": Production()},
            topology={"prod": {"x": "pool/x"}},
        )
        meta = composite.metadata()
        assert "prod" in meta
        assert meta["prod"]["name"] == "Production"

    def test_input_port_wiring(self):
        """A process with an INPUT port reads from another process's output."""
        prod = Production(rate=0.5)
        tp = TwoPort(coupling=2.0)
        composite = Composite(
            processes={"prod": prod, "tp": tp},
            topology={
                "prod": {"x": "pool/a"},
                "tp": {"x": "pool/b", "y": "pool/a"},
            },
        )
        rhs, keys = composite.build_rhs()
        y_vec = composite.flatten(
            {"pool/a": jnp.array(3.0), "pool/b": jnp.array(0.0)}, keys
        )
        dydt = composite.unflatten(rhs(0.0, y_vec), keys)
        # prod: d(pool/a)/dt = 0.5
        # tp: d(pool/b)/dt = 2.0 * pool/a = 2.0 * 3.0 = 6.0
        assert jnp.allclose(dydt["pool/a"], jnp.array(0.5), atol=1e-6)
        assert jnp.allclose(dydt["pool/b"], jnp.array(6.0), atol=1e-6)


class TestCalibrationTargets:
    """Composite.calibration_targets() returns mechanism candidates and
    subtracts hallmark-controlled knobs."""

    def _composite_with_hallmark_target(self):
        """Two processes; one has an attribute that's a hallmark target,
        plus a non-target attribute that should remain calibratable."""
        from hallsim.handles import Handle, ParameterMapping
        from hallsim.calibration import CalibratableParam

        class Knob(Process):
            knob: float = 1.0
            mech: float = 2.0

            def ports_schema(self):
                return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

            def derivative(self, t, state):
                return {"x": -self.knob * state["x"]}

            def calibratable_params(self):
                return [
                    CalibratableParam(
                        process_name="",
                        field="knob",
                        default=1.0,
                        clamp=(0.0, 10.0),
                    ),
                    CalibratableParam(
                        process_name="",
                        field="mech",
                        default=2.0,
                        clamp=(0.0, 10.0),
                    ),
                ]

        comp = Composite(
            processes={"k": Knob()},
            topology={"k": {"x": "pool/x"}},
            validate=False,
            semantic_validation=False,
        )
        registry = {
            "Test": Handle(
                name="Test",
                mappings=[
                    ParameterMapping(
                        process_name="k",
                        param_name="knob",
                        floor=0.0,
                        slope=1.0,
                    )
                ],
            ),
        }
        return comp, registry

    def test_subtracts_hallmark_targets_by_default(self):
        comp, registry = self._composite_with_hallmark_target()
        targets = comp.calibration_targets(registry=registry)
        fields = {t.field for t in targets}
        assert (
            "mech" in fields
        ), "non-hallmark mechanism param should be present"
        assert "knob" not in fields, "hallmark target should be subtracted"

    def test_include_handle_targets_kwarg(self):
        comp, registry = self._composite_with_hallmark_target()
        targets = comp.calibration_targets(
            registry=registry, include_handle_targets=True
        )
        fields = {t.field for t in targets}
        assert "knob" in fields, "include_handle_targets should re-expose"
        assert "mech" in fields

    def test_process_name_filled_in_by_aggregator(self):
        comp, registry = self._composite_with_hallmark_target()
        targets = comp.calibration_targets(registry=registry)
        for t in targets:
            assert t.process_name == "k"


# ═══════════════════════════════════════════════════════════════════════════
# Scheduler (full ODE solve)
# ═══════════════════════════════════════════════════════════════════════════


class TestScheduler:

    def test_simple_decay(self):
        """Exponential decay: x(t) = x0 * exp(-rate * t)."""
        decay = Decay(rate=0.1)
        composite = Composite(
            processes={"decay": decay},
            topology={"decay": {"x": "x"}},
        )
        sched = Scheduler()
        result = sched.run(
            composite, t_span=(0.0, 10.0), macro_dt=0.1, save_dt=0.1
        )

        assert isinstance(result, SchedulerResult)
        assert result.ts.shape[0] > 1
        # Check exponential decay at t=10
        x_final = float(result.get("x")[-1])
        x_expected = 1.0 * jnp.exp(-0.1 * 10.0)
        assert abs(x_final - float(x_expected)) < 0.01

    def test_production_plus_decay_steady_state(self):
        """Production + decay reaches steady state at rate_prod / rate_decay."""
        prod = Production(rate=0.5)
        decay = Decay(rate=0.1)
        composite = Composite(
            processes={"prod": prod, "decay": decay},
            topology={"prod": {"x": "x"}, "decay": {"x": "x"}},
        )
        sched = Scheduler()
        result = sched.run(
            composite.with_initial({"x": 0.0}),
            t_span=(0.0, 200.0),
            macro_dt=1.0,
            save_dt=1.0,
        )
        x_final = float(result.get("x")[-1])
        # Steady state: production / decay = 0.5 / 0.1 = 5.0
        assert abs(x_final - 5.0) < 0.1

    def test_oscillator(self):
        """Simple harmonic oscillator conserves energy."""
        osc = Oscillator(k=1.0)
        composite = Composite(
            processes={"osc": osc},
            topology={"osc": {"x": "pos", "v": "vel"}},
        )
        sched = Scheduler(rtol=1e-6, atol=1e-8)
        result = sched.run(
            composite, t_span=(0.0, 20.0), macro_dt=0.1, save_dt=0.1
        )
        x = result.get("pos")
        v = result.get("vel")
        # Energy = 0.5*k*x^2 + 0.5*v^2 should be ~constant
        energy = 0.5 * 1.0 * x**2 + 0.5 * v**2
        assert jnp.allclose(energy, energy[0], atol=1e-3)

    def test_save_final_only(self):
        """save_dt covering the full t_span saves only start + end."""
        decay = Decay(rate=0.1)
        composite = Composite(
            processes={"decay": decay},
            topology={"decay": {"x": "x"}},
        )
        sched = Scheduler()
        # macro_dt = save_dt = full span → 2 save points (start + end).
        result = sched.run(
            composite, t_span=(0.0, 10.0), macro_dt=10.0, save_dt=10.0
        )
        assert result.ts.shape[0] == 2

    def test_perturbation(self):
        """Mid-simulation kick changes trajectory — kick is a KickEvent
        Process composed via topology, dispatched by the Scheduler."""
        from hallsim.models.kick_event import KickEvent
        from hallsim.scheduler import Scheduler

        decay = Decay(rate=0.1)
        kick = KickEvent(kick_time=10.0, deltas={"x": 5.0}, units={"x": "uM"})
        composite = Composite(
            processes={"decay": decay, "kick": kick},
            topology={"decay": {"x": "x"}, "kick": {"x": "x"}},
        )
        result = Scheduler().run(
            composite,
            t_span=(0.0, 20.0),
            macro_dt=1.0,
            save_dt=1.0,
        )
        # At t=10, x should have been boosted
        x = result.get("x")
        t10_idx = int(jnp.argmin(jnp.abs(result.ts - 10.0)))
        t11_idx = t10_idx + 1
        # After kick, x should be higher than exponential decay alone
        x_no_kick = 1.0 * jnp.exp(-0.1 * 11.0)
        assert float(x[t11_idx]) > float(x_no_kick)
        # The kick fired exactly once.
        assert len(result.events) == 1
        assert result.events[0].process == "kick"

    def test_multi_process_simulation(self):
        """Run a composite with input ports through the Scheduler."""
        prod = Production(rate=1.0)
        tp = TwoPort(coupling=0.5)
        composite = Composite(
            processes={"prod": prod, "tp": tp},
            topology={
                "prod": {"x": "source"},
                "tp": {"x": "sink", "y": "source"},
            },
        )
        result = Scheduler().run(
            composite, t_span=(0.0, 10.0), macro_dt=0.5, save_dt=0.5
        )
        # Source grows linearly: source(t) ≈ t
        # Sink grows quadratically: sink(t) ≈ 0.5 * 0.5 * t^2 = 0.25*t^2
        source_final = float(result.get("source")[-1])
        assert source_final > 9.0  # should be ~10
        sink_final = float(result.get("sink")[-1])
        assert sink_final > 20.0  # should be ~25


# ═══════════════════════════════════════════════════════════════════════════
# Differentiability
# ═══════════════════════════════════════════════════════════════════════════


class TestDifferentiability:

    def test_grad_through_simulation(self):
        """jax.grad through a full ODE solve w.r.t. a process parameter."""

        def loss_fn(rate):
            decay = Decay(rate=rate)
            composite = Composite(
                processes={"decay": decay},
                topology={"decay": {"x": "x"}},
                validate=False,  # skip validation for speed in grad
            )
            result = Scheduler(max_steps=10_000).run(
                composite,
                t_span=(0.0, 5.0),
                macro_dt=5.0,
                save_dt=5.0,
            )
            return jnp.squeeze(result.get("x")[-1])

        grad_fn = jax.grad(loss_fn)
        g = grad_fn(jnp.array(0.1))
        # Gradient should be negative: higher decay rate → lower final x
        assert float(g) < 0.0

    def test_grad_through_severity_to_smooth_event_proxy(self):
        """Gradients flow through a severity-like parameter to a smooth
        sigmoid surrogate for an event indicator.

        Hard events (``ProcessKind.EVENT``) cast a boolean condition and are
        therefore non-differentiable. The standard engineering workaround is
        a sigmoid surrogate ``σ((q - θ) / τ)`` for "event has fired by T",
        where ``q`` is a continuous quantity, ``θ`` a threshold, ``τ`` a
        temperature. This test pins down the contract: gradients of such a
        surrogate w.r.t. an upstream continuous parameter (here played by a
        hallmark-severity-style ``rate``) are well-defined and correctly
        signed — the differentiability claim used in lieu of (or as a
        stepping stone to) IFT-based event-time gradients.
        """
        threshold = 0.5
        temperature = 0.05
        T = 1.0

        def event_proxy(severity):
            # Severity drives a linear accumulator: dx/dt = severity
            # so x(T) = severity * T (clean analytic case).
            prod = Production(rate=severity)
            composite = Composite(
                processes={"damage": prod},
                topology={"damage": {"x": "x"}},
                validate=False,
            )
            result = Scheduler(max_steps=10_000).run(
                composite,
                t_span=(0.0, T),
                macro_dt=T,
                save_dt=T,
            )
            x_T = jnp.squeeze(result.get("x")[-1])
            # Smooth surrogate for "event fired by T".
            return jax.nn.sigmoid((x_T - threshold) / temperature)

        # severity*T == threshold puts us at the sigmoid inflection,
        # where the surrogate is most sensitive — gradient should be large
        # and unambiguously positive.
        severity_0 = jnp.array(threshold / T)
        g = jax.grad(event_proxy)(severity_0)
        assert float(g) > 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Edge cases
# ═══════════════════════════════════════════════════════════════════════════


class TestEdgeCases:

    def test_single_process_no_topology_sugar(self):
        """A process with identity topology (port name = store path)."""
        decay = Decay(rate=0.1)
        composite = Composite(
            processes={"decay": decay},
            topology={"decay": {"x": "x"}},
        )
        y0 = composite.initial_state()
        assert "x" in y0

    def test_empty_derivative(self):
        """A process that returns no derivatives (input-only) is valid."""

        class Observer(Process):
            def ports_schema(self):
                return {"x": Port(role=PortRole.INPUT, default=0.0)}

            def derivative(self, t, state):
                return {}

        composite = Composite(
            processes={"obs": Observer(), "prod": Production()},
            topology={
                "obs": {"x": "val"},
                "prod": {"x": "val"},
            },
        )
        rhs, keys = composite.build_rhs()
        y_vec = composite.flatten({"val": jnp.array(1.0)}, keys)
        dydt = composite.unflatten(rhs(0.0, y_vec), keys)
        assert jnp.allclose(dydt["val"], jnp.array(0.1), atol=1e-6)


# ═══════════════════════════════════════════════════════════════════════════
# ASSIGNED algebraic paths (cross-process assignment rules / DAE-style)
# ═══════════════════════════════════════════════════════════════════════════


class _Ramp(Process):
    """dx/dt = 1, so x(t) = t."""

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EVOLVED, default=0.0, reads_value=False)
        }

    def derivative(self, t, state):
        return {"x": jnp.asarray(1.0)}


class _Scale(Process):
    """ASSIGNED: out = gain * src (algebraic, not integrated)."""

    gain: float = 2.0

    def ports_schema(self):
        return {
            "out": Port(role=PortRole.ASSIGNED, default=0.0),
            "src": Port(role=PortRole.INPUT, default=0.0),
        }

    def assign(self, t, state):
        return {"out": self.gain * state["src"]}


class _IntegrateInput(Process):
    """dy/dt = z (integrates whatever drives the z INPUT)."""

    def ports_schema(self):
        return {
            "y": Port(role=PortRole.EVOLVED, default=0.0, reads_value=False),
            "z": Port(role=PortRole.INPUT, default=0.0),
        }

    def derivative(self, t, state):
        return {"y": state["z"]}


class TestAssignedPaths:
    def test_assigned_value_seen_by_derivative(self):
        # x=t, d := 2x, dy/dt = d → y = ∫2t = t². Proves the algebraic path is
        # recomputed each RHS step and read live by the integrator.
        comp = Composite(
            processes={"r": _Ramp(), "s": _Scale(), "i": _IntegrateInput()},
            topology={
                "r": {"x": "x"},
                "s": {"out": "d", "src": "x"},
                "i": {"y": "y", "z": "d"},
            },
            validate=True,
            semantic_validation=False,
        )
        res = Scheduler().run(
            comp,
            t_span=(0.0, 2.0),
            macro_dt=2.0,
            save_dt=0.5,
        )
        ts = jnp.asarray(res.ts)
        assert jnp.allclose(jnp.asarray(res.get("y")), ts**2, atol=1e-4)

    def test_dependency_ordering(self):
        # a := 2x, then b := 2a → b = 4x. b's assignment reads a's output, so
        # the topo-sort must evaluate a before b within one RHS step.
        comp = Composite(
            processes={
                "r": _Ramp(),
                "a": _Scale(gain=2.0),
                "b": _Scale(gain=2.0),
                "i": _IntegrateInput(),
            },
            topology={
                "r": {"x": "x"},
                "a": {"out": "a", "src": "x"},
                "b": {"out": "b", "src": "a"},
                "i": {"y": "y", "z": "b"},
            },
            validate=True,
            semantic_validation=False,
        )
        res = Scheduler().run(
            comp,
            t_span=(0.0, 2.0),
            macro_dt=2.0,
            save_dt=0.5,
        )
        ts = jnp.asarray(res.ts)
        # dy/dt = 4x = 4t → y = 2t².
        assert jnp.allclose(jnp.asarray(res.get("y")), 2.0 * ts**2, atol=1e-4)

    def test_algebraic_cycle_rejected(self):
        # a := 2b and b := 2a is an algebraic loop → build_rhs must raise.
        comp = Composite(
            processes={"a": _Scale(), "b": _Scale()},
            topology={
                "a": {"out": "a", "src": "b"},
                "b": {"out": "b", "src": "a"},
            },
            validate=False,
            semantic_validation=False,
        )
        with pytest.raises(ValueError, match="[Aa]lgebraic cycle"):
            comp.build_rhs()


class TestParameterOverrides:
    """One implementation of "change a parameter", reachable from whichever
    object is in hand — the gap that had users inventing `replace_param`."""

    def test_process_with_param(self):
        proc = Production(rate=0.1)
        assert float(proc.with_param("rate", 0.5).rate) == 0.5
        assert float(proc.rate) == 0.1  # original untouched

    def test_composite_with_params(self):
        comp = Composite(
            processes={"prod": Production(), "decay": Decay()},
            topology={"prod": {"x": "pool/x"}, "decay": {"x": "pool/x"}},
            semantic_validation=False,
        )
        out = comp.with_params({"prod.rate": 0.9, "decay.rate": 0.2})
        assert float(out.processes["prod"].rate) == 0.9
        assert float(out.processes["decay"].rate) == 0.2
        assert float(comp.processes["prod"].rate) == 0.1

    def test_with_params_reaches_a_parameters_entry(self):
        """An imported model keeps its constants in a ``parameters`` dict, so
        the address has two dots: ``<process>.parameters.<key>``."""

        class Tabled(Process):
            parameters: dict = eqx.field(
                default_factory=lambda: {"k": jnp.asarray(0.1)}
            )

            def ports_schema(self):
                return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

            def derivative(self, t, state):
                return {"x": -self.parameters["k"] * state["x"]}

        comp = Composite(
            processes={"dp": Tabled()},
            topology={"dp": {"x": "pool/x"}},
            semantic_validation=False,
        )
        out = comp.with_params({"dp.parameters.k": 0.5})
        assert float(out.processes["dp"].parameters["k"]) == 0.5
        assert float(comp.processes["dp"].parameters["k"]) == 0.1

    def test_unknown_process_named_with_alternatives(self):
        comp = Composite(
            processes={"prod": Production()},
            topology={"prod": {"x": "pool/x"}},
            semantic_validation=False,
        )
        with pytest.raises(KeyError, match="available"):
            comp.with_params({"nope.rate": 1.0})

    def test_unknown_field_lists_settable_ones(self):
        with pytest.raises(AttributeError, match="settable fields"):
            Production().with_param("nosuch", 1.0)

    def test_address_without_a_field_is_rejected(self):
        comp = Composite(
            processes={"prod": Production()},
            topology={"prod": {"x": "pool/x"}},
            semantic_validation=False,
        )
        with pytest.raises(ValueError, match="<process>.<field>"):
            comp.with_params({"prod": 1.0})

    def test_override_reaches_the_solver(self):
        """An ablation has to change the trajectory, or it is the silent no-op
        this API exists to prevent."""
        comp = Composite(
            processes={"prod": Production(), "decay": Decay()},
            topology={"prod": {"x": "pool/x"}, "decay": {"x": "pool/x"}},
            semantic_validation=False,
        )
        sched = Scheduler()
        base = sched.run(comp, t_span=(0.0, 5.0), macro_dt=1.0).get("pool/x")
        off = sched.run(
            comp.with_params({"prod.rate": 0.0}),
            t_span=(0.0, 5.0),
            macro_dt=1.0,
        ).get("pool/x")
        assert abs(float(base[-1]) - float(off[-1])) > 1e-6


class TestInitialOverrides:
    """``Composite.with_initial``: the initial-state analogue of
    ``with_params``."""

    def _comp(self):
        return Composite(
            processes={"prod": Production(), "decay": Decay()},
            topology={"prod": {"x": "pool/x"}, "decay": {"x": "pool/x"}},
            semantic_validation=False,
        )

    def test_absolute_set_leaves_the_original_alone(self):
        comp = self._comp()
        out = comp.with_initial({"pool/x": 10.0})
        assert float(out.initial_state()["pool/x"]) == 10.0
        assert float(comp.initial_state()["pool/x"]) == 1.0

    def test_callable_scales_the_resolved_default(self):
        """The dosage idiom: the caller never resolves port defaults."""
        comp = self._comp()
        out = comp.with_initial({"pool/x": lambda v: 1.5 * v})
        assert float(out.initial_state()["pool/x"]) == pytest.approx(1.5)

    def test_unknown_path_is_refused_with_the_real_ones(self):
        with pytest.raises(KeyError, match="no store path named"):
            self._comp().with_initial({"nope/x": 1.0})

    def test_a_traced_start_differentiates_through_the_run(self):
        """A declared start is a value, not structure, so an initial
        condition is fitted or differentiated through it directly."""
        comp = self._comp()

        def end(s):
            res = Scheduler().run(
                comp.with_initial({"pool/x": s}),
                t_span=(0.0, 1.0),
                macro_dt=0.5,
            )
            return res.get("pool/x")[-1]

        assert 0.0 < float(jax.grad(end)(2.0)) < 1.0

    def test_a_batched_start_runs_a_population(self):
        res = Scheduler().run(
            self._comp().with_initial({"pool/x": jnp.array([1.0, 2.0, 4.0])}),
            t_span=(0.0, 1.0),
            macro_dt=0.5,
        )
        end = res.get("pool/x")[-1]
        assert end.shape == (3,)
        assert float(end[2]) > float(end[1]) > float(end[0])

    def test_a_start_does_not_fragment_the_plan_cache(self):
        """The plan memo keys on parameter values; a start is not one, so a
        sweep over starting states shares one resolved plan."""
        from hallsim.scheduler import _param_digest

        comp = self._comp()
        assert _param_digest(comp) == _param_digest(
            comp.with_initial({"pool/x": 99.0})
        )

    def test_a_declared_start_is_not_a_parameter(self):
        """Steady-state search perturbs fitted parameters and begins from
        the declared start, so the start itself must not move."""
        from hallsim.steady_state import _perturbed

        comp = self._comp().with_initial({"pool/x": 7.0})
        out = _perturbed(comp, jax.random.PRNGKey(0), 1.0)
        assert float(out.initial_state()["pool/x"]) == 7.0
        assert float(out.processes["prod"].rate) != pytest.approx(0.1)

    def test_override_reaches_the_solver(self):
        comp = self._comp()
        sched = Scheduler()
        moved = sched.run(
            comp.with_initial({"pool/x": 10.0}),
            t_span=(0.0, 5.0),
            macro_dt=1.0,
        ).get("pool/x")
        assert float(moved[0]) == pytest.approx(10.0)

    def test_turnover_washes_out_an_initial_dosage(self):
        """Why the docstring sends a dosage to ``with_params``: where a
        species turns over, its rates set the steady state and a scaled
        starting amount decays back to the unscaled one, while the same
        factor on the production rate holds."""
        comp = self._comp()
        sched = Scheduler()

        def settled(c):
            run = sched.run(c, t_span=(0.0, 400.0), macro_dt=10.0)
            return float(run.get("pool/x")[-1])

        base = settled(comp)
        dosed_start = settled(comp.with_initial({"pool/x": lambda v: 1.5 * v}))
        dosed_rate = settled(
            comp.with_params({"prod.rate": 1.5 * Production().rate})
        )
        assert dosed_start == pytest.approx(base, rel=1e-3)
        assert dosed_rate == pytest.approx(1.5 * base, rel=1e-3)


class TestStartResolution:
    """A composite's start is one array, resolved at construction and
    changed only through ``with_initial``; every consumer reads it."""

    def _comp(self):
        return Composite(
            processes={"prod": Production(), "decay": Decay()},
            topology={"prod": {"x": "pool/x"}, "decay": {"x": "pool/x"}},
            semantic_validation=False,
        )

    def test_the_start_is_one_leaf_however_it_was_set(self):
        comp = self._comp()
        n = len(jax.tree_util.tree_leaves(comp))
        by_name = comp.with_initial({"pool/x": 9.0})
        by_vector = comp.with_initial(jnp.array([9.0]))
        assert len(jax.tree_util.tree_leaves(by_name)) == n
        assert len(jax.tree_util.tree_leaves(by_vector)) == n

    def test_a_dict_overrides_only_the_named_path(self):
        class Two(Process):
            def ports_schema(self):
                return {
                    "a": Port(role=PortRole.EVOLVED, default=1.0),
                    "b": Port(role=PortRole.EVOLVED, default=2.0),
                }

            def derivative(self, t, state):
                return {"a": 0.0, "b": 0.0}

        comp = Composite(
            processes={"t": Two()},
            topology={"t": {"a": "s/a", "b": "s/b"}},
            semantic_validation=False,
        )
        assert comp.with_initial({"s/a": 9.0}).initial.tolist() == [9.0, 2.0]

    def test_a_batched_value_broadcasts_the_rest(self):
        start = {"pool/x": jnp.array([1.0, 2.0, 3.0])}
        assert self._comp().with_initial(start).initial.shape == (3, 1)

    def test_a_full_vector_is_used_as_given(self):
        started = self._comp().with_initial(jnp.array([42.0]))
        assert float(started.initial[0]) == 42.0

    def test_a_wrong_width_vector_is_refused(self):
        with pytest.raises(ValueError, match="store_keys"):
            self._comp().with_initial(jnp.array([1.0, 2.0]))

    def test_a_reused_plan_starts_from_the_substituted_composite(self):
        comp = self._comp()
        sched = Scheduler()
        plan = sched.plan(comp, (0.0, 1.0), macro_dt=0.5)
        moved = sched.run(
            plan, params_from=comp.with_initial({"pool/x": 10.0})
        ).get("pool/x")
        assert float(moved[0]) == pytest.approx(10.0)

    def test_a_nested_composite_hands_its_start_up(self):
        inner = self._comp().with_initial({"pool/x": 10.0})
        outer = Composite(
            processes={"sub": inner}, topology={}, semantic_validation=False
        )
        assert float(outer.initial_state()["sub/pool/x"]) == 10.0


# ═══════════════════════════════════════════════════════════════════════════
# Block ports — one port binding several store paths
# ═══════════════════════════════════════════════════════════════════════════


class _Block(Process):
    """N paths through one port, as ``-k * value`` on each."""

    n: int = 3
    k: float = 0.3

    def ports_schema(self):
        return {
            "b": Port(
                role=PortRole.EVOLVED,
                default=1.0,
                elements=tuple(f"e{i}" for i in range(self.n)),
            )
        }

    def derivative(self, t, state):
        return {"b": -self.k * state["b"]}


class _Scalars(Process):
    """The same maths spelled as N one-path ports."""

    n: int = 3
    k: float = 0.3

    def ports_schema(self):
        return {
            f"g{i}": Port(role=PortRole.EVOLVED, default=1.0)
            for i in range(self.n)
        }

    def derivative(self, t, state):
        return {f"g{i}": -self.k * state[f"g{i}"] for i in range(self.n)}


class TestBlockPorts:
    """A block is a view over paths, not a new kind of state."""

    @pytest.mark.parametrize("n", [1, 2, 3, 17])
    def test_block_matches_scalar_spelling_exactly(self, n):
        paths = tuple(f"c/g{i}" for i in range(n))
        blk = Composite(
            processes={"f": _Block(n=n)},
            topology={"f": {"b": paths}},
            semantic_validation=False,
        )
        sca = Composite(
            processes={"f": _Scalars(n=n)},
            topology={"f": {f"g{i}": paths[i] for i in range(n)}},
            semantic_validation=False,
        )
        assert blk.store_keys() == sca.store_keys()
        yb, ys = blk.initial_state_vec(), sca.initial_state_vec()
        assert float(jnp.max(jnp.abs(yb - ys))) == 0.0
        rb, _ = blk.build_rhs()
        rs, _ = sca.build_rhs()
        diff = jnp.max(jnp.abs(rb(0.0, yb) - rs(0.0, ys)))
        assert float(diff) == 0.0

    def test_rhs_size_is_independent_of_block_width(self):
        """The point of the feature: the graph stops growing with N."""

        def eqns(n):
            comp = Composite(
                processes={"f": _Block(n=n)},
                topology={"f": {"b": tuple(f"c/g{i}" for i in range(n))}},
                semantic_validation=False,
            )
            rhs, _ = comp.build_rhs()
            y = comp.initial_state_vec()
            return len(jax.make_jaxpr(lambda v: rhs(0.0, v))(y).jaxpr.eqns)

        assert eqns(4) == eqns(64)

    def test_duplicate_path_inside_a_block_sums(self):
        """EVOLVED is additive, and a block naming one path twice is two
        contributions to it — the scatter accumulates rather than overwrites.
        """
        comp = Composite(
            processes={"f": _Block(n=2)},
            topology={"f": {"b": ("c/x", "c/x")}},
            semantic_validation=False,
        )
        rhs, keys = comp.build_rhs()
        y = comp.initial_state_vec()
        dy = rhs(0.0, y)
        col = keys.index("c/x")
        assert float(dy[col]) == pytest.approx(2 * -0.3 * float(y[col]))

    def test_overlapping_blocks_sum_on_the_shared_path(self):
        comp = Composite(
            processes={"a": _Block(n=2), "b": _Block(n=2)},
            topology={
                "a": {"b": ("c/x", "c/y")},
                "b": {"b": ("c/y", "c/z")},
            },
            semantic_validation=False,
        )
        rhs, keys = comp.build_rhs()
        y = comp.initial_state_vec()
        dy = rhs(0.0, y)
        shared, alone = keys.index("c/y"), keys.index("c/x")
        assert float(dy[shared]) == pytest.approx(2 * float(dy[alone]))

    def test_block_and_scalar_overlap_sums(self):
        comp = Composite(
            processes={"a": _Block(n=2), "s": Production()},
            topology={"a": {"b": ("c/x", "c/y")}, "s": {"x": "c/y"}},
            semantic_validation=False,
        )
        rhs, keys = comp.build_rhs()
        y = comp.initial_state_vec()
        dy = rhs(0.0, y)
        # The block contributes -k*value to both paths; Production adds its
        # rate to the shared one only.
        blk_only = float(dy[keys.index("c/x")])
        both = float(dy[keys.index("c/y")])
        assert both == pytest.approx(blk_only + Production().rate)

    def test_width_mismatch_between_elements_and_paths_raises(self):
        with pytest.raises(ValueError, match="elements"):
            Composite(
                processes={"f": _Block(n=3)},
                topology={"f": {"b": ("c/x", "c/y")}},
                semantic_validation=False,
            ).initial_state()

    def test_per_element_defaults_seed_each_path(self):
        class Seeded(Process):
            def ports_schema(self):
                return {
                    "b": Port(
                        role=PortRole.EVOLVED,
                        default=(1.0, 2.0, 3.0),
                        elements=("p", "q", "r"),
                    )
                }

            def derivative(self, t, state):
                return {"b": jnp.zeros_like(state["b"])}

        comp = Composite(
            processes={"f": Seeded()},
            topology={"f": {"b": ("c/a", "c/b", "c/c")}},
            semantic_validation=False,
        )
        store = comp.initial_state()
        assert float(store["c/a"]) == 1.0
        assert float(store["c/b"]) == 2.0
        assert float(store["c/c"]) == 3.0


def test_event_and_discrete_order_survives_a_pytree_round_trip():
    """Firing order is semantic — the Scheduler applies each delta immediately,
    so a later process reads what an earlier one wrote. JAX sorts dict keys on
    any flatten/unflatten, so insertion order would differ between a solo run
    and a jitted or batched one."""
    import equinox as eqx
    import jax

    from hallsim.composite import Composite
    from hallsim.process import Port, PortRole, Process, ProcessKind

    class Ev(Process):
        kind: ProcessKind = ProcessKind.EVENT

        def ports_schema(self):
            return {"x": Port(role=PortRole.LATCHED, default=0.0)}

        def condition(self, t, state):
            return t > 1.0

        def handler(self, t, state):
            return {"x": 1.0}

    # inserted deliberately out of alphabetical order
    comp = Composite(
        processes={"z_evt": Ev(), "a_evt": Ev()},
        topology={"z_evt": {"x": "s/x"}, "a_evt": {"x": "s/x"}},
        validate=False,
        semantic_validation=False,
    )
    expected = ["a_evt", "z_evt"]
    assert list(comp.event_processes()) == expected

    leaves, treedef = jax.tree_util.tree_flatten(comp)
    round_tripped = jax.tree_util.tree_unflatten(treedef, leaves)
    assert list(round_tripped.event_processes()) == expected
    assert (
        list(
            eqx.tree_at(
                lambda c: c.initial, comp, comp.initial
            ).event_processes()
        )
        == expected
    )


class TypoDerivative(Process):
    """Declares ``x``, returns ``x`` plus a port that does not exist."""

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

    def derivative(self, t, state):
        return {"x": -state["x"], "typo_port": 99.0}


class TypoAssign(Process):
    """Declares ASSIGNED ``a``, assigns ``a`` plus a port that does not
    exist."""

    def ports_schema(self):
        return {
            "a": Port(role=PortRole.ASSIGNED, default=1.0),
            "src": Port(role=PortRole.INPUT, default=0.0),
        }

    def assign(self, t, state):
        return {"a": 2.0 * state["src"], "typo_port": 99.0}


class TestUndeclaredPortsRaise:
    """A returned port with no column in the scatter is dropped, and a
    dropped term is indistinguishable downstream from one never modelled."""

    def test_derivative_naming_an_undeclared_port_raises(self):
        comp = Composite(
            processes={"p": TypoDerivative()},
            topology={"p": {"x": "x"}},
            validate=False,
        )
        rhs, keys = comp.build_rhs()
        with pytest.raises(ValueError, match=r"typo_port"):
            rhs(0.0, comp.initial_state_vec(keys))

    def test_assign_naming_an_undeclared_port_raises(self):
        comp = Composite(
            processes={"p": TypoAssign()},
            topology={"p": {"a": "a", "src": "s"}},
            validate=False,
        )
        with pytest.raises(ValueError, match=r"typo_port"):
            comp.build_rhs()

    def test_the_message_names_the_process_and_what_is_declared(self):
        comp = Composite(
            processes={"decayer": TypoDerivative()},
            topology={"decayer": {"x": "x"}},
            validate=False,
        )
        rhs, keys = comp.build_rhs()
        with pytest.raises(ValueError) as excinfo:
            rhs(0.0, comp.initial_state_vec(keys))
        msg = str(excinfo.value)
        assert "decayer.derivative()" in msg
        assert "['x']" in msg

    def test_omitting_a_declared_port_is_still_allowed(self):
        """A process may contribute conditionally, so a *missing* declared
        port freezes that state rather than raising — the converse case."""

        class Partial(Process):
            def ports_schema(self):
                return {
                    "x": Port(role=PortRole.EVOLVED, default=1.0),
                    "z": Port(role=PortRole.EVOLVED, default=1.0),
                }

            def derivative(self, t, state):
                return {"x": -state["x"]}

        comp = Composite(
            processes={"p": Partial()},
            topology={"p": {"x": "x", "z": "z"}},
            validate=False,
        )
        rhs, keys = comp.build_rhs()
        dy = rhs(0.0, comp.initial_state_vec(keys))
        assert jnp.allclose(dy, jnp.array([-1.0, 0.0]))


class TestHallmarkWithNoTarget:
    """A dial whose every target is absent turns nothing. Severity 0 and
    severity 1 then give the identical trajectory, which reads as "this
    hallmark does not matter here" rather than "it was never wired"."""

    @staticmethod
    def _handle():
        from hallsim.handles import Handle, ParameterMapping

        return Handle(
            name="Test Dial",
            mappings=[
                ParameterMapping(
                    process_name="absent",
                    param_name="rate",
                    floor=1.0,
                    slope=1.0,
                )
            ],
        )

    def test_applying_it_raises_and_names_what_is_missing(self):
        with pytest.raises(KeyError, match="no target in this composite"):
            self._handle().apply({"present": Production()}, 1.0)

    def test_it_raises_at_severity_zero_too(self):
        """The composite is misconfigured either way; a dial that cannot
        turn is not made acceptable by being left at its centre."""
        with pytest.raises(KeyError):
            self._handle().apply({"present": Production()}, 0.0)

    def test_one_reachable_mapping_is_enough(self):
        """A hallmark may span composites that hold different subsets, so a
        partial hit stays legal — only a total miss is the defect."""
        from hallsim.handles import Handle, ParameterMapping

        handle = Handle(
            name="Test Dial",
            mappings=[
                ParameterMapping(
                    process_name="absent",
                    param_name="rate",
                    floor=1.0,
                    slope=1.0,
                ),
                ParameterMapping(
                    process_name="present",
                    param_name="rate",
                    floor=1.0,
                    slope=1.0,
                ),
            ],
        )
        out = handle.apply({"present": Production(rate=1.0)}, 1.0)
        assert float(out["present"].rate) == pytest.approx(2.0)


def test_a_pytree_round_trip_leaves_the_rhs_bit_identical():
    """JAX sorts dict keys on any flatten/unflatten, so a composite built in
    another order would scatter-add in a different order after one
    `filter_jit` — and `with_params` round-trips every sweep arm while the
    baseline does not. The constructor sorting makes the two the same object
    order, which this pins."""
    import equinox as eqx

    names = ["zeta", "alpha", "mu", "beta", "omega", "gamma"]
    composite = Composite(
        processes={n: Decay(rate=0.1 * (i + 1)) for i, n in enumerate(names)},
        topology={n: {"x": "pool/x"} for n in names},
        validate=False,
        semantic_validation=False,
    )
    assert list(composite.processes) == sorted(names)
    round_tripped = eqx.filter_jit(lambda c: c)(composite)
    assert list(round_tripped.processes) == list(composite.processes)

    keys = composite.store_keys()
    y0 = composite.initial_state_vec(keys)
    before = composite.build_rhs()[0](0.0, y0)
    after = round_tripped.build_rhs()[0](0.0, y0)
    assert jnp.array_equal(before, after)


def test_grouping_fields_are_structure_not_pytree_leaves():
    """``timescale`` and ``dt_step`` decide grouping in plain Python, so a
    pytree transform over a process must leave them alone: only the rate is
    a leaf, and a mapped process still groups."""
    import jax

    proc = Decay(rate=0.05, timescale=3.0)
    numeric = [
        float(x)
        for x in jax.tree_util.tree_leaves(proc)
        if hasattr(x, "shape")
    ]
    assert numeric == [pytest.approx(0.05)]
    # Doubles every numeric leaf; before the fix the grouping field was a
    # Python-float leaf and came out as 6.0.
    doubled = jax.tree_util.tree_map(
        lambda x: (
            x * 2.0 if isinstance(x, float) or hasattr(x, "shape") else x
        ),
        proc,
    )
    assert float(doubled.rate) == pytest.approx(0.1)
    assert doubled.timescale == 3.0 and isinstance(doubled.timescale, float)
    comp = Composite(
        processes={"d": doubled},
        topology={"d": {"x": "pool/x"}},
        semantic_validation=False,
    )
    assert ["d"] in [list(g) for g in comp.auto_groups().values()]


def test_a_port_keeps_every_annotation_and_reads_identity_from_is():
    """A complex lists each component under ``hasPart``; none of them is
    what the complex *is*, and none is dropped."""
    port = Port(
        annotations=(
            ("is", "chebi", "CHEBI:1"),
            ("hasPart", "uniprot", "P1"),
            ("hasPart", "uniprot", "P2"),
        )
    )
    assert port.ontology == {"chebi": "CHEBI:1"}
    assert [a[2] for a in port.annotations] == ["CHEBI:1", "P1", "P2"]
    assert Port(ontology={"go": "GO:1"}).annotations == (("is", "go", "GO:1"),)
    with pytest.raises(ValueError, match="not both"):
        Port(ontology={"go": "GO:1"}, annotations=(("is", "go", "GO:1"),))
