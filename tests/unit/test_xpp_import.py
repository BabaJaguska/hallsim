"""Tests for the XPPAUT .ode importer (hallsim.xpp_import)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from hallsim.composite import Composite
from hallsim.scheduler import Scheduler
from hallsim.xpp_import import (
    _XPP_MATH,
    UnsupportedXPPFeatureError,
    XPPParseError,
    XPPProcess,
    _xpp_expr_to_python,
    process_from_xpp,
)


def _ev(expr, **vars):
    """Translate an XPP expression and evaluate it over the JAX namespace."""
    ns = dict(_XPP_MATH)
    ns.update({k.lower(): jnp.asarray(float(v)) for k, v in vars.items()})
    return float(eval(_xpp_expr_to_python(expr), ns))


def _write(tmp_path, text, name="model.ode"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def _run(proc, t_span, macro_dt, y0=None):
    """Run a standalone XPPProcess: map every state to its own store path."""
    topo = {proc._name: {s: s for s in proc._state_names}}
    comp = Composite(processes={proc._name: proc}, topology=topo)
    if y0 is not None:
        comp = comp.with_initial(y0)
    return Scheduler().run(
        comp, t_span=t_span, macro_dt=macro_dt, save_dt=macro_dt
    )


# --- expression translation -------------------------------------------------


def test_power_operator():
    assert _ev("a^2 + b^n", a=3, b=2, n=3) == pytest.approx(9 + 8)


def test_power_is_right_associative():
    # 2^(3^2) = 2^9 = 512, not (2^3)^2 = 64
    assert _ev("2^3^2") == pytest.approx(512)


def test_case_insensitive():
    # Heav and SIN resolve despite the casing; heav(1)*sin(0) = 0
    assert _ev("Heav(X) * SIN(t)", X=1, t=0) == pytest.approx(0.0)


def test_unary_minus_binds_below_power():
    # -x^2 = -(x^2) = -4, not (-x)^2 = 4
    assert _ev("-x^2", x=2) == pytest.approx(-4.0)


def test_if_then_else():
    assert _ev("if(x>0)then(a)else(b)", x=1, a=5, b=9) == pytest.approx(5)
    assert _ev("if(x>0)then(a)else(b)", x=-1, a=5, b=9) == pytest.approx(9)


def test_logical_and_precedence():
    # The reason a real parser is needed: '&' must not bind tighter than '>'.
    assert _ev("if(x>0 & y>0)then(1)else(0)", x=1, y=1) == pytest.approx(1)
    assert _ev("if(x>0 & y>0)then(1)else(0)", x=1, y=-1) == pytest.approx(0)


def test_logical_or():
    assert _ev("if(x>0 | y>0)then(1)else(0)", x=-1, y=2) == pytest.approx(1)
    assert _ev("if(x>0 | y>0)then(1)else(0)", x=-1, y=-1) == pytest.approx(0)


def test_nested_if_then_else():
    assert _ev("if(x>0)then(if(y>0)then(1)else(2))else(3)", x=1, y=1) == 1
    assert _ev("if(x>0)then(if(y>0)then(1)else(2))else(3)", x=1, y=-1) == 2
    assert _ev("if(x>0)then(if(y>0)then(1)else(2))else(3)", x=-1, y=0) == 3


def test_log_with_a_stated_base():
    assert _ev("log(10, x)", x=1000.0) == pytest.approx(3.0)
    assert _ev("log(x)", x=math.e) == pytest.approx(1.0)


def test_bad_expression_raises():
    with pytest.raises(XPPParseError):
        _xpp_expr_to_python("a +* b")


# --- parsing edge cases -----------------------------------------------------


def test_no_odes_is_error(tmp_path):
    with pytest.raises(XPPParseError):
        process_from_xpp(_write(tmp_path, "par a=1\ndone\n"))


def test_wiener_rejected(tmp_path):
    src = "x'=w\nwiener w\ndone\n"
    with pytest.raises(UnsupportedXPPFeatureError):
        process_from_xpp(_write(tmp_path, src))


def test_dae_rejected(tmp_path):
    src = "x'=-x\n0=y-x\ndone\n"
    with pytest.raises(UnsupportedXPPFeatureError):
        process_from_xpp(_write(tmp_path, src))


def test_unknown_param_override(tmp_path):
    src = "par k=1\nx'=-k*x\ndone\n"
    with pytest.raises(XPPParseError):
        process_from_xpp(_write(tmp_path, src), parameters={"nope": 3.0})


# --- numeric round-trips ----------------------------------------------------


def test_decay_matches_analytic(tmp_path):
    src = "# linear decay\npar k=0.5\ninit x=2\nx' = -k*x\ndone\n"
    proc = process_from_xpp(_write(tmp_path, src))
    assert isinstance(proc, XPPProcess)
    res = _run(proc, t_span=(0.0, 4.0), macro_dt=0.01)
    x_final = float(res.get("x")[-1])
    assert x_final == pytest.approx(2.0 * math.exp(-0.5 * 4.0), abs=1e-3)


def test_parameter_keyword_is_read_by_its_leading_letters(tmp_path):
    src = "parm k=0.5, a=2\npartial=3\ninit x=2\nx' = -k*x + 0*partial\ndone\n"
    proc = process_from_xpp(_write(tmp_path, src))
    fields = {p.field for p in proc.calibratable_params()}
    assert fields == {"parameters.k", "parameters.a"}


def test_harmonic_oscillator_conserves_energy(tmp_path):
    # dx/dt = y ; dy/dt = -x   →   x^2 + y^2 conserved
    src = "init x=1, y=0\nx' = y\ndy/dt = -x\ndone\n"
    proc = process_from_xpp(_write(tmp_path, src))
    res = _run(proc, t_span=(0.0, 10.0), macro_dt=0.01)
    energy = res.get("x") ** 2 + res.get("y") ** 2
    assert float(jnp.max(jnp.abs(energy - 1.0))) < 1e-2


def test_dx_dt_and_prime_forms_agree(tmp_path):
    a = process_from_xpp(_write(tmp_path, "par k=0.3\nx'=-k*x\n", "a.ode"))
    b = process_from_xpp(_write(tmp_path, "par k=0.3\ndx/dt=-k*x\n", "b.ode"))
    assert a._ode_py == b._ode_py


def test_user_function_and_fixed_var(tmp_path):
    # fixed variable + user function + ^ all in the RHS
    src = (
        "par k=1.0\n"
        "init x=2\n"
        "f(u) = u^2 / (1 + u^2)\n"
        "gain = k * f(x)\n"
        "x' = -gain\n"
        "done\n"
    )
    proc = process_from_xpp(_write(tmp_path, src))
    res = _run(proc, t_span=(0.0, 1.0), macro_dt=0.01)
    x = res.get("x")
    assert jnp.all(jnp.isfinite(x))
    assert float(x[-1]) < 2.0  # gain is positive → x decays


# --- calibration surface & batching ----------------------------------------


def test_parameters_surface_and_override(tmp_path):
    src = "par k=0.5, b=1.0\nx'=-k*x + b\ndone\n"
    proc = process_from_xpp(_write(tmp_path, src), parameters={"k": 0.9})
    assert proc.parameters["k"] == 0.9
    assert proc.parameters["b"] == 1.0
    fields = {p.field for p in proc.calibratable_params()}
    assert "parameters.k" in fields
    assert "parameters.b" in fields


def test_derivative_is_batched_and_differentiable(tmp_path):
    src = "par k=0.5\nx'=-k*x\ndone\n"
    proc = process_from_xpp(_write(tmp_path, src))

    # shape-polymorphic: a batched port value yields a batched derivative
    batched = proc.derivative(0.0, {"x": jnp.array([1.0, 2.0, 3.0])})
    assert batched["x"].shape == (3,)
    assert jnp.allclose(batched["x"], -0.5 * jnp.array([1.0, 2.0, 3.0]))

    # differentiable w.r.t. state
    g = jax.grad(lambda x: proc.derivative(0.0, {"x": x})["x"])(2.0)
    assert float(g) == pytest.approx(-0.5)


def test_reconciled_to_rescales_rate(tmp_path):
    # native unit = hours; canonical = seconds → rate scales by 1/3600
    src = "par k=1.0\nx'=-k*x\ndone\n"
    proc = process_from_xpp(_write(tmp_path, src), native_time_seconds=3600.0)
    rec = proc.reconciled_to(1.0)
    d_native = proc.derivative(0.0, {"x": 1.0})["x"]
    d_canonical = rec.derivative(0.0, {"x": 1.0})["x"]
    assert float(d_canonical) == pytest.approx(float(d_native) / 3600.0)


class TestWithParamInput:
    """with_param_input (inherited from ImportedODEProcess) on an XPP model:
    the driven constant is overridden by name in the eval namespace."""

    def _proc(self, tmp_path):
        src = "par k=1.0\ninit x=0\nx' = k\ndone\n"
        return process_from_xpp(
            _write(tmp_path, src), name="m"
        ).with_param_input("k", "k_in")

    def test_exposes_input_port(self, tmp_path):
        from hallsim.process import PortRole

        schema = self._proc(tmp_path).ports_schema()
        assert "k_in" in schema
        assert schema["k_in"].role is PortRole.INPUT

    def test_derivative_uses_driven_value(self, tmp_path):
        # k defaults to 1; the driven INPUT overrides it to 5 → dx/dt = 5.
        dy = self._proc(tmp_path).derivative(
            0.0, {"x": jnp.asarray(0.0), "k_in": jnp.asarray(5.0)}
        )
        assert float(dy["x"]) == pytest.approx(5.0)

    def test_rejects_unknown_param(self, tmp_path):
        proc = process_from_xpp(_write(tmp_path, "par k=1.0\nx'=-k*x\ndone\n"))
        with pytest.raises(KeyError, match="not a constant"):
            proc.with_param_input("nope", "p_in")


def test_a_name_that_is_a_python_keyword_still_evaluates(tmp_path):
    # `Is`, the injected current in ModelDB's neuron files, lower-cases to
    # the keyword `is`; the public parameter keeps that name.
    src = "par Is=2\nf(Is)=2*Is\nx'=Is-x+f(Is)\ndone\n"
    proc = process_from_xpp(_write(tmp_path, src))
    assert "is" in proc.parameters
    d = proc.derivative(0.0, {"x": jnp.asarray(0.5)})
    assert float(d["x"]) == 5.5


# --- global events ----------------------------------------------------------


def _composed(tmp_path, text, t_end, macro_dt, **kwargs):
    proc = process_from_xpp(_write(tmp_path, text, "m.ode"), **kwargs)
    comp = Composite(processes={"m": proc}, semantic_validation=False)
    result = Scheduler().run(
        comp, t_span=(0.0, t_end), macro_dt=macro_dt, save_dt=macro_dt
    )
    return proc, comp, result


def test_a_timed_global_resets_a_variable_at_its_time(tmp_path):
    """The reset lands at t = tr whatever the macro step, and the file's
    protocol reports it as a timed event."""
    src = "par k=0.1, tr=7.3\nx'=-k*x\ninit x=1\nglobal 1 {t-tr} {x=2}\ndone\n"
    proc, comp, result = _composed(tmp_path, src, 12.0, 5.0)
    assert proc.protocol() == [
        {"event": "m__global1", "time": 7.3, "assigns": {"x": 2.0}}
    ]
    assert [e.time for e in result.events] == pytest.approx([7.3])
    assert float(result.get("m/x")[-1]) == pytest.approx(
        2.0 * math.exp(-0.1 * (12.0 - 7.3)), rel=1e-6
    )


def test_a_global_sets_a_parameter_and_assigns_in_order(tmp_path):
    """A parameter target reaches the rate law, the condition needs no
    braces, and a formula sees the variables set before it in the same
    event, as XPPAUT evaluates them."""
    src = (
        "par k=0.1, tr=4\nx'=-k*x\ny'=0\ninit x=1,y=0\n"
        "global 1 t-tr {k=1;y=x;x=x+1;y=y+x}\ndone\n"
    )
    _, comp, result = _composed(tmp_path, src, 6.0, 1.0)
    x4 = math.exp(-0.4)
    assert "m/k" in comp.store_keys()
    assert float(result.get("m/k")[0]) == pytest.approx(0.1)
    assert float(result.get("m/x")[-1]) == pytest.approx(
        (x4 + 1.0) * math.exp(-2.0), rel=1e-5
    )
    assert float(result.get("m/y")[-1]) == pytest.approx(2 * x4 + 1, rel=1e-6)


def test_an_overridden_parameter_moves_the_event(tmp_path):
    src = "par k=0.1, tr=7.3\nx'=-k*x\ninit x=1\nglobal 1 {t-tr} {x=2}\ndone\n"
    proc, _, result = _composed(
        tmp_path, src, 12.0, 5.0, parameters={"tr": 3.0}
    )
    assert proc.protocol()[0]["time"] == 3.0
    assert [e.time for e in result.events] == pytest.approx([3.0])


def test_a_state_triggered_global_fires_on_each_crossing(tmp_path):
    """A rising threshold resets at the sync point after each crossing and
    re-arms; a falling one fires on the way down."""
    src = "x'=1\ninit x=0\nglobal 1 {x-1} {x=0}\ndone\n"
    _, _, result = _composed(tmp_path, src, 3.5, 0.25)
    assert len(result.events) == 2
    assert float(jnp.max(result.get("m/x"))) == pytest.approx(1.0, abs=1e-6)

    src = "x'=-1\ninit x=2\nglobal -1 {x-1} {x=5}\ndone\n"
    _, _, result = _composed(tmp_path, src, 2.0, 0.25)
    assert [e.time for e in result.events] == pytest.approx([1.25])
    assert float(result.get("m/x")[-1]) == pytest.approx(4.25, abs=1e-6)


def test_a_condition_met_from_the_start_does_not_fire(tmp_path):
    """XPPAUT fires on the crossing, and a condition that starts positive
    never crosses."""
    src = "x'=0\ninit x=2\nglobal 1 {x-1} {x=0}\ndone\n"
    _, _, result = _composed(tmp_path, src, 2.0, 0.5)
    assert result.events == []
    assert float(result.get("m/x")[-1]) == pytest.approx(2.0)


def test_a_reconciled_model_fires_on_the_composite_clock(tmp_path):
    src = "par tr=120\nx'=0\ninit x=1\nglobal 1 {t-tr} {x=2}\ndone\n"
    proc = process_from_xpp(_write(tmp_path, src, "m.ode")).reconciled_to(60.0)
    comp = Composite(processes={"m": proc}, semantic_validation=False)
    result = Scheduler().run(comp, t_span=(0.0, 4.0), macro_dt=4.0)
    assert [e.time for e in result.events] == pytest.approx([2.0])


def test_global_math_reads_functions_and_fixed_formulas(tmp_path):
    src = (
        "par a=2\nf(u)=a*u\nx'=0\ninit x=1\nhalf=x/2\n"
        "global 1 {t-1} {x=f(x)+half+if(x>0)then(10)else(20)}\ndone\n"
    )
    _, _, result = _composed(tmp_path, src, 2.0, 2.0)
    assert float(result.get("m/x")[-1]) == pytest.approx(2.0 + 0.5 + 10.0)


def test_without_events_drops_the_globals(tmp_path):
    src = "x'=0\ninit x=1\nglobal 1 {t-1} {x=2}\ndone\n"
    proc = process_from_xpp(_write(tmp_path, src, "m.ode")).without_events()
    comp = Composite(processes={"m": proc}, semantic_validation=False)
    assert list(comp.processes) == ["m"]


def test_a_gradient_passes_through_a_global(tmp_path):
    """The reset value scales with a fitted parameter of the rate law."""
    src = "par k=0.1\nx'=-k*x\ninit x=1\nglobal 1 {t-2} {x=x+1}\ndone\n"
    proc = process_from_xpp(_write(tmp_path, src, "m.ode"))

    def end(k):
        comp = Composite(processes={"m": proc}, semantic_validation=False)
        comp = comp.with_params({"m.parameters.k": k})
        return (
            Scheduler()
            .run(comp, t_span=(0.0, 4.0), macro_dt=4.0)
            .get("m/x")[-1]
        )

    def exact(k):
        return (jnp.exp(-2 * k) + 1.0) * jnp.exp(-2 * k)

    assert float(end(0.1)) == pytest.approx(float(exact(0.1)), rel=1e-6)
    assert float(jax.grad(end)(0.1)) == pytest.approx(
        float(jax.grad(exact)(0.1)), rel=1e-4
    )


@pytest.mark.parametrize(
    "line, error",
    [
        ("global 0 {x-1} {x=0}", UnsupportedXPPFeatureError),
        ("global 1 {x-1} {arret=1}", UnsupportedXPPFeatureError),
        ("global 1 {x-1} {nope=0}", XPPParseError),
        ("global 1 {x-1}", XPPParseError),
        ("global 1 {x-1} {x}", XPPParseError),
    ],
)
def test_a_global_that_cannot_be_honoured_is_refused(tmp_path, line, error):
    with pytest.raises(error):
        process_from_xpp(_write(tmp_path, f"x'=1\ninit x=0\n{line}\ndone\n"))


def test_a_global_that_only_asks_for_output_is_no_event(tmp_path):
    src = "x'=1\ninit x=0\nglobal 1 {x-1} {out_put=1}\ndone\n"
    assert process_from_xpp(_write(tmp_path, src))._events == ()


def test_event_math_names_match_the_rate_law_names():
    from hallsim.xpp_import import _XPP_SYMPY

    assert set(_XPP_SYMPY) == set(_XPP_MATH)
