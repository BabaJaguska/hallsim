"""Tests for composable models: SaturatingRemoval, NeuralODE, Hallmarks."""

import jax
import jax.numpy as jnp
import pytest

from hallsim.composite import Composite
from demos.models.eriq import ERiQOxidativeStress
from hallsim.process import PortRole
from hallsim.scheduler import Scheduler

# ── SaturatingRemoval ───────────────────────────────────────────────────


@pytest.mark.demo
class TestSaturatingRemoval:
    def test_ports(self):
        from hallsim.models.saturating_removal import SaturatingRemoval

        proc = SaturatingRemoval()
        schema = proc.ports_schema()
        assert "damage" in schema
        assert schema["damage"].role == PortRole.EXCLUSIVE

    def test_derivative_at_zero(self):
        from hallsim.models.saturating_removal import SaturatingRemoval

        proc = SaturatingRemoval(eta=0.5, beta=1.0, K=0.1)
        dy = proc.derivative(0.0, {"damage": jnp.array(0.0)})
        # At t=0, tau=0, so production=0, repair=0 → dD=0
        assert float(dy["damage"]) == pytest.approx(0.0, abs=1e-6)

    def test_damage_accumulates(self):
        from hallsim.models.saturating_removal import SaturatingRemoval

        proc = SaturatingRemoval(eta=0.5, beta=1.0, K=0.1, tau_scale=0.01)
        comp = Composite(
            processes={"damage": proc},
            topology={"damage": {"damage": "cell/damage"}},
            validate=False,
        )
        sched = Scheduler()
        result = sched.run(
            comp, t_span=(0.0, 100.0), macro_dt=1.0, save_dt=1.0
        )
        damage = result.get("cell/damage")
        assert float(damage[-1]) > float(damage[0])

    def test_differentiable(self):
        from hallsim.models.saturating_removal import SaturatingRemoval

        def loss(eta):
            proc = SaturatingRemoval(eta=eta)
            comp = Composite(
                processes={"d": proc},
                topology={"d": {"damage": "pool/d"}},
                validate=False,
            )
            rhs, keys = comp.build_rhs()
            y0_vec = comp.flatten(comp.initial_state(), keys)
            dy_vec = rhs(100.0, y0_vec)
            return dy_vec[keys.index("pool/d")] ** 2

        grad = jax.grad(loss)(0.5)
        assert jnp.isfinite(grad)


# ── NeuralODE Process ───────────────────────────────────────────────────


class TestNeuralODEProcess:
    def test_construction(self):
        from hallsim.models.neuralode import NeuralODEProcess

        from hallsim.models.neuralode import STATE_PORT

        proc = NeuralODEProcess(fields=["a", "b", "c"], width=16, depth=1)
        schema = proc.ports_schema()
        # One block port over the three fields, not three ports.
        assert set(schema) == {STATE_PORT}
        assert schema[STATE_PORT].role == PortRole.EVOLVED
        assert schema[STATE_PORT].elements == ("a", "b", "c")
        assert schema[STATE_PORT].width == 3

    def test_derivative_shape(self):
        from hallsim.models.neuralode import NeuralODEProcess

        from hallsim.models.neuralode import STATE_PORT

        proc = NeuralODEProcess(fields=["x", "y"], width=16, depth=1)
        state = {STATE_PORT: jnp.array([0.5, -0.3])}
        dy = proc.derivative(0.0, state)
        assert dy[STATE_PORT].shape == (2,)
        assert jnp.all(jnp.isfinite(dy[STATE_PORT]))

    def test_in_composite(self):
        from hallsim.models.neuralode import NeuralODEProcess

        from hallsim.models.neuralode import STATE_PORT

        proc = NeuralODEProcess(fields=["x", "y"], width=16, depth=1)
        comp = Composite(
            processes={"neural": proc},
            topology={"neural": {STATE_PORT: ("pool/x", "pool/y")}},
            validate=False,
        )
        sched = Scheduler()
        result = sched.run(comp, t_span=(0.0, 5.0), macro_dt=0.5, save_dt=0.5)
        assert jnp.all(jnp.isfinite(result.get("pool/x")))

    def test_differentiable(self):
        import equinox as eqx
        from hallsim.models.neuralode import NeuralODEProcess

        proc = NeuralODEProcess(fields=["x"], width=8, depth=1)

        from hallsim.models.neuralode import STATE_PORT

        @eqx.filter_grad
        def grad_fn(proc):
            state = {STATE_PORT: jnp.array([1.0])}
            dy = proc.derivative(0.0, state)
            return dy[STATE_PORT][0] ** 2

        grad = grad_fn(proc)
        # Should return gradient w.r.t. MLP weights
        assert grad is not None

    def test_input_driver_and_control_param_ports(self):
        """A Hill-driven input reads a wired port; a control param reads no
        port. Both stay differentiable via ``parameters``."""
        import equinox as eqx
        from hallsim.models.neuralode import NeuralODEProcess

        proc = NeuralODEProcess(
            fields=("x", "y0", "y"),
            input_fields=("psi", "alpha_y"),
            field_defaults=(0.0, 0.1, 0.8),
            width=16,
            depth=1,
        )
        proc = proc.with_input_driver(
            "psi",
            port="psi_source",
            basal_param="psi_basal",
            hi=1.0,
            K=19.0,
            n=2.0,
            basal=0.3,
        ).with_control_param("alpha_y", 1.0)
        schema = proc.ports_schema()
        from hallsim.models.neuralode import STATE_PORT

        # The evolved fields collapse to one block; INPUT ports stay named.
        assert set(schema) == {STATE_PORT, "psi_source"}  # no psi/alpha_y
        assert schema["psi_source"].role == PortRole.INPUT

        state = {
            STATE_PORT: jnp.array([0.5, 0.1, 0.8]),
            "psi_source": jnp.array(30.0),
        }
        g = eqx.filter_grad(lambda p: p.derivative(0.0, state)[STATE_PORT][0])(
            proc
        )
        assert jnp.isfinite(g.parameters["psi_basal"])
        assert jnp.isfinite(g.parameters["alpha_y"])


@pytest.mark.slow
def test_shooting_stabilizer_knobs_run_and_stay_finite():
    """Multiple shooting, curriculum, collocation and soft-DTW each run and
    combine, producing a finite field. Guards the wiring of each stage into
    the calibrator (windows as batched conditions, the physics term, the
    DTW likelihood). The anti-collapse behavior itself is a property of
    delicate oscillators (verified on GZ06 in the hybrid demo)."""
    import jax
    from hallsim.models.neuralode import (
        simulate_conditioned,
        fit_neuralode_shooting,
    )

    def osc(t, y, args=None):
        return jnp.stack([y[1], -y[0]])

    ts = jnp.linspace(0.0, 8.0, 120)
    _, ys, _ = simulate_conditioned(
        lambda u: osc,
        ts,
        jnp.zeros((1, 1)),
        n_ics=8,
        y0_range=(0.5, 1.5),
        key=jax.random.PRNGKey(0),
    )
    combos = [
        dict(segments=1),
        dict(segments=6),
        dict(segments=6, curriculum=3),
        dict(segments=6, physics_weight=10.0),
        dict(segments=6, dtw_weight=0.5),
        dict(segments=6, curriculum=3, physics_weight=10.0),
    ]
    for kw in combos:
        proc = fit_neuralode_shooting(
            ts,
            ys,
            fields=("x", "y"),
            width=32,
            depth=1,
            steps=6,
            **kw,
        )
        d = proc.derivative(0.0, {"state": jnp.array([0.5, 0.5])})["state"]
        assert jnp.all(jnp.isfinite(d)), kw


def test_neuralode_fitters_take_one_trajectory_without_a_batch_axis():
    from hallsim.models.neuralode import (
        fit_neuralode_derivative,
        fit_neuralode_shooting,
    )

    ts = jnp.linspace(0.0, 4.0, 60)
    ys = jnp.stack([jnp.cos(ts), -jnp.sin(ts)], axis=-1)
    kw = dict(fields=("x", "y"), width=8, depth=1, steps=3)
    for fit in (fit_neuralode_derivative, fit_neuralode_shooting):
        one = fit(ts, ys, **kw)
        batched = fit(ts, ys[None], **kw)
        state = {"state": jnp.array([0.5, 0.5])}
        assert jnp.allclose(
            one.derivative(0.0, state)["state"],
            batched.derivative(0.0, state)["state"],
        )


# ── Hallmark Handles ────────────────────────────────────────────────────


# Machinery (apply_handles) but exercised through the ERiQ demo model; demo
# until decoupled onto a toy process.
@pytest.mark.demo
class TestHandles:
    def test_apply_modifies_parameter(self):
        from demos.models.hallmarks import HALLMARK_REGISTRY
        from demos.models.eriq import ERiQOxidativeStress

        handle = HALLMARK_REGISTRY["Mitochondrial Dysfunction"]
        procs = {"oxidative_stress": ERiQOxidativeStress(MDAMAGE_SA=1.0)}

        modified = handle.apply(procs, severity=0.5)
        # MDAMAGE_SA should be 1.0 + 0.5 * 2.0 = 2.0
        assert float(modified["oxidative_stress"].MDAMAGE_SA) == pytest.approx(
            2.0
        )

    def test_severity_zero_no_change(self):
        from demos.models.hallmarks import HALLMARK_REGISTRY
        from demos.models.eriq import ERiQOxidativeStress

        handle = HALLMARK_REGISTRY["Mitochondrial Dysfunction"]
        procs = {"oxidative_stress": ERiQOxidativeStress(MDAMAGE_SA=1.0)}

        modified = handle.apply(procs, severity=0.0)
        assert float(modified["oxidative_stress"].MDAMAGE_SA) == pytest.approx(
            1.0
        )

    def test_apply_handles_multiple(self):
        from demos.models.hallmarks import HALLMARK_REGISTRY
        from hallsim.handles import apply_handles
        from demos.models.eriq import (
            ERiQEnergyMetabolism,
            ERiQOxidativeStress,
        )

        procs = {
            "oxidative_stress": ERiQOxidativeStress(MDAMAGE_SA=1.0),
            "energy": ERiQEnergyMetabolism(GLYCOL_SA=1.0),
        }

        modified = apply_handles(
            procs,
            {
                "Mitochondrial Dysfunction": 0.8,
                "Deregulated Nutrient Sensing": 0.5,
            },
            HALLMARK_REGISTRY,
        )

        assert float(modified["oxidative_stress"].MDAMAGE_SA) == pytest.approx(
            1.0 + 0.8 * 2.0
        )
        assert float(modified["energy"].GLYCOL_SA) == pytest.approx(
            1.0 + 0.5 * 0.5
        )

    def test_a_hallmark_with_no_target_at_all_raises(self):
        """Applying it would change nothing, so every arm of the sweep would
        run identically and the dial would read as inert biology."""
        from demos.models.hallmarks import HALLMARK_REGISTRY

        handle = HALLMARK_REGISTRY["Genomic Instability"]
        procs = {"something_else": ERiQOxidativeStress()}
        with pytest.raises(KeyError, match="no target in this composite"):
            handle.apply(procs, severity=0.5)

    def test_summary(self):
        from demos.models.hallmarks import HALLMARK_REGISTRY

        handle = HALLMARK_REGISTRY["Mitochondrial Dysfunction"]
        summary = handle.summary(severity=0.5)
        assert "oxidative_stress.MDAMAGE_SA" in summary
        assert summary["oxidative_stress.MDAMAGE_SA"] == pytest.approx(2.0)

    def test_transform_reads_calibrated_base_not_hardcoded_constant(self):
        """Core invariant: if you change the base value, the transform's
        output scales with it.
        """
        from demos.models.hallmarks import HALLMARK_REGISTRY
        from demos.models.eriq import ERiQOxidativeStress

        handle = HALLMARK_REGISTRY["Mitochondrial Dysfunction"]
        # base=1 → severity=1 → 3
        out1 = handle.apply(
            {"oxidative_stress": ERiQOxidativeStress(MDAMAGE_SA=1.0)},
            severity=1.0,
        )
        # base=5 → severity=1 → 15 (5x scaling preserved)
        out5 = handle.apply(
            {"oxidative_stress": ERiQOxidativeStress(MDAMAGE_SA=5.0)},
            severity=1.0,
        )
        assert float(out1["oxidative_stress"].MDAMAGE_SA) == pytest.approx(3.0)
        assert float(out5["oxidative_stress"].MDAMAGE_SA) == pytest.approx(
            15.0
        )

    def test_grad_through_severity(self):
        """Severity-differentiability claim — pass a jnp.ndarray severity
        and confirm jax.grad through apply_handles returns finite.
        """
        import jax
        import jax.numpy as jnp
        from demos.models.hallmarks import HALLMARK_REGISTRY
        from demos.models.eriq import ERiQOxidativeStress

        handle = HALLMARK_REGISTRY["Mitochondrial Dysfunction"]
        procs = {"oxidative_stress": ERiQOxidativeStress(MDAMAGE_SA=1.0)}

        def loss(sev):
            modified = handle.apply(procs, severity=sev)
            return modified["oxidative_stress"].MDAMAGE_SA ** 2

        g = jax.grad(loss)(jnp.asarray(0.5))
        assert jnp.isfinite(g)
        # d/dh ((1 + 2h)^2) at h=0.5 = 2 * 2 * 2 = 8 → check magnitude
        assert float(g) == pytest.approx(8.0)


@pytest.mark.demo
def test_proteostasis_handle_scales_composite_activity_without_mutation():
    import equinox as eqx
    from demos.models.hallmarks import HALLMARK_REGISTRY
    from demos.models.multi_hallmark import build_multi_hallmark_composite
    from hallsim.handles import apply_handles

    composite = build_multi_hallmark_composite(validate=False)
    original = composite.processes
    assert float(original["p07"].parameters["k69"]) == pytest.approx(1e-3)
    for severity, expected in [(0.0, 1e-3), (0.5, 5e-4), (1.0, 0.0)]:
        modified = apply_handles(
            original, {"Loss of Proteostasis": severity}, HALLMARK_REGISTRY
        )
        assert float(modified["p07"].parameters["k69"]) == pytest.approx(
            expected
        )
        assert modified["dp14"] is original["dp14"]
    assert float(original["p07"].parameters["k69"]) == pytest.approx(1e-3)

    fitted = dict(original)
    fitted["p07"] = eqx.tree_at(
        lambda p: p.parameters["k69"], original["p07"], jnp.asarray(2e-3)
    )

    def activity(severity):
        return apply_handles(
            fitted, {"Loss of Proteostasis": severity}, HALLMARK_REGISTRY
        )["p07"].parameters["k69"]

    assert float(activity(0.5)) == pytest.approx(1e-3)
    assert float(jax.grad(activity)(0.5)) == pytest.approx(-2e-3)
    with pytest.raises(KeyError, match="no target"):
        apply_handles(
            {"dp14": original["dp14"]},
            {"Loss of Proteostasis": 1},
            HALLMARK_REGISTRY,
        )


@pytest.mark.demo
def test_every_hallmark_names_a_real_parameter_of_a_demo_composite():
    """Each registry mapping resolves on the composite it targets, so a
    placeholder handle cannot point at a rate that does not exist."""
    from demos.models.multi_hallmark import build_multi_hallmark_composite
    from demos.models.hallmarks import HALLMARK_REGISTRY
    from hallsim.process import read_param

    comp = build_multi_hallmark_composite(validate=False)
    reached = set()
    for name, handle in HALLMARK_REGISTRY.items():
        assert handle.mappings, name
        assert handle.references, name
        for m in handle.mappings:
            if m.process_name in comp.processes:
                read_param(comp.processes[m.process_name], m.param_name)
                reached.add(name)
    # Every hallmark lands somewhere on the composite the demos build.
    assert reached == set(HALLMARK_REGISTRY) - {"Stem Cell Exhaustion"}


@pytest.mark.demo
def test_the_composite_carries_no_damage_until_a_handle_sets_it():
    from demos.models.multi_hallmark import build_multi_hallmark_composite
    from demos.models.hallmarks import HALLMARK_REGISTRY
    from hallsim.handles import with_handles
    from hallsim.process import read_param
    from hallsim.scheduler import Scheduler

    base = build_multi_hallmark_composite(validate=False)
    assert (
        float(read_param(base.processes["irradiation_pulse"], "amplitude"))
        == 0.0
    )
    treated = with_handles(
        base, {"Genomic Instability": 1.0}, registry=HALLMARK_REGISTRY
    )

    def damage(comp):
        res = Scheduler().run(
            comp, t_span=(0.0, 2.0), macro_dt=0.5, save_dt=0.5
        )
        return float(res.get("dp14/DNA_damage")[-1])

    # DP14 makes some damage from its own ROS; the pulse adds a multiple.
    assert damage(treated) > 3 * damage(base)


@pytest.mark.demo
def test_hallmark_intents_suggest_the_hand_placed_mappings():
    """On the multi-hallmark composite the intents must land on the rates
    the reviewed registry names, driven ones included; anything extra is
    review material, anything missing is a wrong intent or a missing
    annotation."""
    from demos.models.multi_hallmark import (
        DP14_MTOR_PHOS_RATE_NAME,
        build_multi_hallmark_composite,
    )
    from hallsim.handles import suggest_registry
    from hallsim.hallmarks import HALLMARK_INTENTS

    comp = build_multi_hallmark_composite(validate=False)
    suggested = suggest_registry(HALLMARK_INTENTS, comp)
    expected = {
        "Genomic Instability": {
            ("dp14", "parameters.DNA_damaged_by_irradiation"),
            ("dp14", "parameters.DNA_damaged_by_ROS"),
        },
        "Loss of Proteostasis": {("p07", "parameters.k69")},
        "Deregulated Nutrient Sensing": {
            ("dp14", f"parameters.{DP14_MTOR_PHOS_RATE_NAME}")
        },
        "Mitochondrial Dysfunction": {("dp14", "parameters.mito_dysfunction")},
        "Cellular Senescence": {
            ("p53_cdkn1a", "hi"),
            ("dp14", "parameters.sen_ass_beta_gal_inc_by_ROS"),
        },
        "Epigenetic Alterations": {
            ("dp14", "parameters.CDKN1B_transcr_by_FoxO3a_n_DNA_damage")
        },
        "Chronic Inflammation": {
            ("dp14", "parameters.IKKbeta_activ_by_ROS"),
            ("dp14", "parameters.JNK_activ_by_ROS"),
        },
        "Altered Intercellular Communication": {
            ("dp14", "parameters.Insulin")
        },
    }
    for name, must in expected.items():
        got = {
            (m.process_name, m.param_name) for m in suggested[name].mappings
        }
        assert must <= got, (name, must - got, got)
    # The driven rate is reported as driven, not as a bare constant.
    dns = suggested["Deregulated Nutrient Sensing"].mappings
    driven = [m for m in dns if DP14_MTOR_PHOS_RATE_NAME in m.param_name]
    assert driven and "driven through port" in driven[0].description
    assert suggested["Stem Cell Exhaustion"].mappings == []


def test_a_transcript_pool_trails_its_driver():
    """The leaky integral composed on an observable is an mRNA pool: it
    rises while its driver is up, peaks after the driver does, and decays
    with its own time constant."""
    import jax.numpy as jnp

    from hallsim.composite import Composite
    from hallsim.models.running_integral import transcript_pool
    from hallsim.process import Port, PortRole, Process
    from hallsim.scheduler import Scheduler

    class Decay(Process):
        rate: float = 0.5

        def ports_schema(self):
            return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

        def derivative(self, t, state):
            return {"x": -self.rate * state["x"]}

    base = Composite(
        processes={"a": Decay()},
        topology={"a": {"x": "cell/x"}},
        initial={"cell/x": 1.0},
        semantic_validation=False,
    )
    comp = transcript_pool(base, "cell/x", tau=2.0)
    assert "mrna/integral" in comp.store_keys()
    res = Scheduler().run(comp, t_span=(0.0, 12.0))
    keys = list(res.keys)
    x = jnp.asarray(res.ys)[:, keys.index("cell/x")]
    m = jnp.asarray(res.ys)[:, keys.index("mrna/integral")]
    assert float(m[0]) == 0.0 and float(m.max()) > 0.0
    assert int(jnp.argmax(m)) > int(jnp.argmax(x))
    assert float(m[-1]) < 0.2 * float(m.max())
