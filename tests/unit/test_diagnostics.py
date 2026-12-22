"""Tests for the pre-flight subsystem screening (hallsim.diagnostics)."""

import logging

import pytest

import jax.numpy as jnp

from hallsim.composite import single_process_composite
from hallsim.diagnostics import (
    DEAD_SINK,
    SUITABLE,
    UNBOUNDED_ACCUMULATOR,
    NumericalReport,
    coupling_source_verdict,
    recommend_coupling_source,
    rest_timescale,
    numerical_check,
    handle_sensitivity,
)
from demos.models.multi_hallmark import MULTI_HALLMARK_REPORTERS
from hallsim.models.hill_edge import HillEdge
from demos.models.hallmarks import HALLMARK_REGISTRY
from demos.models.multi_hallmark import (
    GZ06_PSI_PUBLISHED,
    GZ06_PSI_NAME,
    GZ06_SBML_PATH,
    build_multi_hallmark_composite,
)
from demos.models.sbml import sbml_source
from hallsim.process import Port, PortRole, Process
from hallsim.sbml_import import process_from_sbml

# A vendored (committed) model with both a dead-sink species (`s195`) and
# produced-and-consumed species (`s305`) — exercises the coupling-source
# diagnostic locally, no BioModels download.
WNT_SBML_PATH = sbml_source(
    "sivakumar2011", "wnt_BIOMD0000000397.xml", "BIOMD0000000397"
)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        # base flags: exploding / vanishing / tolerance-sensitive gate ok
        ({}, True),
        ({"exploding": True}, False),
        ({"vanishing": True}, False),
        ({"tol_sensitive": True, "tol_delta": 1e2}, False),
        # negative-domain flag (out-of-domain state is not ok)
        ({"negative": True}, False),
        ({"negative": False}, True),
        # 'tunes' half of constituents-first: None/True leave ok, False gates
        ({"tunes": None}, True),
        ({"tunes": True}, True),
        ({"tunes": False}, False),
    ],
)
def test_screenreport_ok_logic(kwargs, expected):
    kwargs.setdefault("tol_delta", 1e-4)
    tol_delta = kwargs.pop("tol_delta")
    report = NumericalReport(
        "m",
        kwargs.pop("exploding", False),
        kwargs.pop("vanishing", False),
        kwargs.pop("tol_sensitive", False),
        1.0,
        tol_delta,
        **kwargs,
    )
    assert report.ok is expected


@pytest.mark.parametrize(
    "field, value, named",
    [
        ("did_not_construct", True, "did_not_construct"),
        ("exploding", True, "exploding"),
        ("vanishing", True, "vanishing"),
        ("tolerance_sensitive", True, "tolerance_sensitive"),
        ("negative", True, "negative"),
        ("growing", True, "growing"),
        ("tunes", False, "not_tunable"),
    ],
)
def test_a_report_that_is_not_ok_names_the_check(field, value, named):
    """Each check that gates ``ok`` is in ``failed`` and in the printed
    verdict, so no report reads "ok" while ``ok`` is False."""
    flags = dict(
        name="m",
        exploding=False,
        vanishing=False,
        tolerance_sensitive=False,
        max_abs=1.0,
        tol_rel_diff=1e-4,
        tunes=True,
    )
    assert str(NumericalReport(**flags)).split()[1] == "ok"
    report = NumericalReport(**{**flags, field: value})
    assert not report.ok and report.failed == (named,)
    assert named.upper().replace("_", "-") in str(report)


def test_check_tunability_opt_out_skips_gradient():
    """``check_tunability=False`` skips the jvp probe — ``tunes`` stays None."""
    gz = process_from_sbml(
        str(GZ06_SBML_PATH),
        name="gz06",
        parameters={GZ06_PSI_NAME: GZ06_PSI_PUBLISHED},
    )
    (report,) = numerical_check(
        single_process_composite(gz), t_end=100.0, check_tunability=False
    )
    assert report.tunes is None


def test_bad_scheduler_kwarg_raises_instead_of_flagging_the_model():
    """A caller error must not come back as a verdict about the model.

    ``screen`` takes ``**sched_kwargs``; passing an unknown one
    (e.g. ``scheduler_kwargs=``) used to surface as EXPLODING +
    FRAMEWORK-SUSPECT, indistinguishable from a model that won't integrate.
    """
    gz = process_from_sbml(
        str(GZ06_SBML_PATH),
        name="gz06",
        parameters={GZ06_PSI_NAME: GZ06_PSI_PUBLISHED},
    )
    with pytest.raises(TypeError, match="scheduler_kwargs"):
        numerical_check(
            single_process_composite(gz),
            t_end=10.0,
            scheduler_kwargs={"auto_stiffness": False},
        )


def test_a_species_nothing_consumes_is_rejected_as_coupling_source():
    """Produced, never consumed: it grows without bound, so an additive edge
    from it diverges. The import integrates it now, so the verdict names the
    growth rather than a freeze."""
    p = process_from_sbml(str(WNT_SBML_PATH), name="wnt")
    v = coupling_source_verdict(p, "s195")
    assert v.verdict == UNBOUNDED_ACCUMULATOR
    assert v.produced and not v.consumed and not v.frozen
    assert not v.ok


def test_a_held_sink_is_a_dead_sink_as_coupling_source():
    """Held at its initial value on request, it reads as a constant, which is
    a different failure from growing without bound."""
    p = process_from_sbml(str(WNT_SBML_PATH), name="wnt").with_frozen("s195")
    v = coupling_source_verdict(p, "s195")
    assert v.verdict == DEAD_SINK
    assert v.frozen and not v.ok


def test_produced_and_consumed_is_the_suitable_source():
    """A produced-and-consumed species is bounded and actively turned over,
    so it is a usable coupling source."""
    p = process_from_sbml(str(WNT_SBML_PATH), name="wnt")
    v = coupling_source_verdict(p, "s305")
    assert v.verdict == SUITABLE
    assert v.produced and v.consumed and v.ok


def test_recommendation_flags_dead_sink_and_clock_mismatch():
    """Focused on a dead-sink + a suitable state, the recommendation must
    pick the suitable one, flag the dead sink as unusable, and warn when the
    native clock is far finer than the composite's."""
    p = process_from_sbml(str(WNT_SBML_PATH), name="wnt")
    canon = p.native_time_seconds * 1000.0  # force a >100x clock ratio
    rec = recommend_coupling_source(
        p,
        target_states=("s195", "s305"),
        canonical_time_seconds=canon,
    )
    assert rec.suitable == ("s305",)
    assert any("s195" in n and "unusable" in n for n in rec.notes)
    assert any("finer than the composite clock" in n for n in rec.notes)


class _DeadDecay(Process):
    """Decays to zero whatever its input does — genuinely vanishing."""

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EVOLVED, default=1.0),
            "drive": Port(role=PortRole.INPUT, default=0.0),
        }

    def derivative(self, t, state):
        return {"x": -10.0 * state["x"]}


class _AtRest(Process):
    """Starts exactly on its fixed point: dx/dt = k(1 - x), x(0) = 1."""

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

    def derivative(self, t, state):
        return {"x": 2.0 * (1.0 - state["x"])}


class _FarFromRest(Process):
    """Same fixed point, released from x(0) = 100 and relaxing far faster than
    the screen can save: tau = 100 / (1e5 * 99) is ~1e-3 of a save step, so the
    saved trajectory never contains the declared initial condition.

    The analytic tau makes the flag checkable against a number rather than a
    threshold.
    """

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=100.0)}

    def derivative(self, t, state):
        return {"x": 1e5 * (1.0 - state["x"])}


class _Kicked(Process):
    """Autonomous at its IC apart from an explicit pulse live at t=0."""

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

    def derivative(self, t, state):
        return {"x": 1e4 * jnp.where(t < 1e-3, 1.0, 0.0)}


def test_rest_state_is_not_flagged():
    (r,) = numerical_check(
        single_process_composite(_AtRest()), t_end=5.0, check_tunability=False
    )
    assert not r.not_at_rest
    assert r.rest_tau == float("inf")


def test_far_from_rest_is_flagged_but_still_ok():
    (r,) = numerical_check(
        single_process_composite(_FarFromRest()),
        t_end=5.0,
        check_tunability=False,
    )
    assert r.not_at_rest
    assert r.rest_state.endswith("x")
    assert r.rest_tau == pytest.approx(100 / (1e5 * 99), rel=1e-6)
    # Advisory: a stimulus at t=0 legitimately moves the state, so the flag
    # must describe the screen without failing the model.
    assert r.ok
    assert "not a rest state" in r.detail


def test_live_stimulus_is_named_rather_than_called_disequilibrium():
    (r,) = numerical_check(
        single_process_composite(_Kicked()),
        t_end=5.0,
        check_tunability=False,
    )
    assert r.not_at_rest
    assert "time-dependent term is live at t=0" in r.detail


def test_rest_timescale_names_the_fastest_state():
    """Two states, different rates — the report must name the quicker one."""

    class _TwoRates(Process):
        def ports_schema(self):
            return {
                "slow": Port(role=PortRole.EVOLVED, default=1.0),
                "fast": Port(role=PortRole.EVOLVED, default=1.0),
            }

        def derivative(self, t, state):
            return {"slow": 0.1, "fast": 50.0}

    comp = single_process_composite(_TwoRates())
    tau, state = rest_timescale(comp)
    assert state.endswith("fast")
    assert tau == pytest.approx(1 / 50, rel=1e-6)


def test_driven_edge_is_undriven_not_vanishing():
    """A coupling edge screened solo sits at its port defaults. That is the
    screen having no driver, not the component having no dynamics — it must
    not fail the constituents-first assertion agents are told to write."""
    edge = HillEdge(hi=1.0, K=(1.0,), n=(2.0,))
    (report,) = numerical_check(single_process_composite(edge), t_end=100.0)
    assert report.undriven and not report.vanishing, report
    assert report.ok
    assert report.max_abs > 0.0  # flags measured on the driven run
    assert "unfed INPUT" in report.detail


def test_probe_does_not_rescue_a_genuinely_vanishing_process():
    """The probe reclassifies only when the drive actually wakes the model."""
    (report,) = numerical_check(
        single_process_composite(_DeadDecay()),
        t_end=10.0,
        check_tunability=False,
    )
    assert report.vanishing and not report.undriven, report
    assert not report.ok


def test_solo_screen_does_not_warn_about_its_own_unfed_inputs(caplog):
    """A lone process has unfed INPUTs by construction; warning about them on
    every screen is noise that trains agents to ignore validation."""
    with caplog.at_level(logging.WARNING):
        numerical_check(
            single_process_composite(HillEdge(hi=1.0, K=(1.0,), n=(2.0,))),
            t_end=100.0,
            check_tunability=False,
        )
    assert "Unfed input" not in caplog.text


def test_gz06_flagged_tolerance_sensitive():
    """The Geva-Zatorsky p53 oscillator diverges at loose tolerance — the
    screen must catch that it is solver-dependent (the canonical trap)."""
    gz = process_from_sbml(
        str(GZ06_SBML_PATH),
        name="gz06",
        parameters={GZ06_PSI_NAME: GZ06_PSI_PUBLISHED},
    )
    (report,) = numerical_check(
        single_process_composite(gz), t_end=100.0
    )  # hours
    assert report.tolerance_sensitive, report
    assert report.tol_rel_diff > 1.0  # loose vs tight wildly disagree
    assert not report.ok


@pytest.mark.demo
@pytest.mark.slow
def test_handle_sensitivity_finite_gradients_and_live_detection():
    """The sensitivity screen must return finite reverse-mode gradients through
    the three stiff SBML models and detect a responsive reporter. CDKN1A
    (damage→p21) is live to genomic-instability severity in any dose regime;
    which reporters saturate is regime-dependent and not asserted here."""
    comp = build_multi_hallmark_composite(validate=False)
    reports = handle_sensitivity(
        comp,
        MULTI_HALLMARK_REPORTERS,
        ["Genomic Instability"],
        baseline={"Genomic Instability": 1.0},
        t_end=14.0,
        macro_dt=3.5,
        registry=HALLMARK_REGISTRY,
    )
    by = {r.reporter: r for r in reports}
    assert all(r.finite for r in reports), reports
    assert by["CDKN1A"].live, by["CDKN1A"]  # damage→p21 stays live


@pytest.mark.parametrize(
    "kwargs, blocking",
    [
        ({}, False),
        ({"exploding": True}, True),
        ({"tol_sensitive": True}, False),
        ({"vanishing": True}, False),
        ({"negative": True}, False),
        ({"tunes": False}, False),
    ],
)
def test_screenreport_blocking_is_only_exploding(kwargs, blocking):
    """Only a run that produced no trajectory blocks; the rest advise.

    Folding tolerance sensitivity into the same boolean as EXPLODING made the
    triage discard oscillators for oscillating -- pointwise
    max|y_loose - y_tight| reaches full amplitude on a limit cycle once a
    slight period difference has accumulated half a period of phase.
    """
    report = NumericalReport(
        "m",
        kwargs.pop("exploding", False),
        kwargs.pop("vanishing", False),
        kwargs.pop("tol_sensitive", False),
        1.0,
        1e-4,
        **kwargs,
    )
    assert report.blocking is blocking


def test_tolerance_advisory_names_the_tolerance_to_use():
    report = NumericalReport(
        "m",
        False,
        False,
        True,
        1.0,
        6.13,
        rtol_loose=1e-3,
        rtol_tight=1e-7,
    )
    assert report.rtol_required == 1e-7
    assert not report.blocking
    advisory = "\n".join(report.advisories)
    assert "1e-07" in advisory
    assert "phase drift" in advisory


def test_clean_report_has_no_advisories():
    report = NumericalReport("m", False, False, False, 1.0, 1e-9, tunes=True)
    assert report.ok and not report.blocking
    assert report.advisories == ()


# ── trajectory_agreement ───────────────────────────────────────────────


def _sine(ts, amp=1.0, period=2.0, phase=0.0, offset=3.0):
    import numpy as np

    return offset + amp * np.sin(2 * np.pi * ts / period + phase)


def test_agreement_scores_a_phase_shift_on_cycle_statistics():
    import numpy as np
    from hallsim.diagnostics import trajectory_agreement

    ts = np.linspace(0.0, 20.0, 4001)
    a = trajectory_agreement(ts, _sine(ts), _sine(ts, phase=0.5))
    assert a.kind == "cycle"
    assert a.rel_dev < 2e-3, a
    assert np.max(np.abs(_sine(ts) - _sine(ts, phase=0.5))) > 0.4


def test_agreement_sees_an_amplitude_and_a_period_error():
    import numpy as np
    from hallsim.diagnostics import trajectory_agreement

    ts = np.linspace(0.0, 20.0, 4001)
    amp = trajectory_agreement(ts, _sine(ts), _sine(ts, amp=1.1))
    assert amp.kind == "cycle" and 0.09 < amp.rel_dev < 0.11, amp
    per = trajectory_agreement(ts, _sine(ts), _sine(ts, period=2.2))
    assert per.kind == "cycle" and 0.09 < per.rel_dev < 0.11, per


def test_agreement_scores_a_level_signal_pointwise():
    import numpy as np
    from hallsim.diagnostics import trajectory_agreement, trajectory_agreements

    ts = np.linspace(0.0, 5.0, 501)
    ref = 2.0 * np.exp(-ts)
    a = trajectory_agreement(ts, ref, ref * 1.01)
    assert a.kind == "level" and a.rel_dev == pytest.approx(0.01, rel=1e-6)
    table = trajectory_agreements(
        ts, {"x": ref, "y": ref}, {"x": ref, "z": ref}
    )
    assert set(table) == {"x"} and table["x"].rel_dev == 0.0
    bad = trajectory_agreement(ts, ref, np.where(ts > 4, np.nan, ref))
    assert bad.rel_dev == float("inf")


def test_agreement_treats_sub_floor_noise_as_a_level():
    import numpy as np
    from hallsim.diagnostics import trajectory_agreement

    ts = np.linspace(0.0, 5.0, 501)
    noise = 1e-12 * np.sin(20 * ts)
    a = trajectory_agreement(ts, noise, 0.9 * noise, floor=1e-6)
    assert a.kind == "level" and a.rel_dev < 1e-6, a


def test_screen_takes_an_absolute_tolerance():
    """A caller's ``atol`` reaches every run of the screen, including the
    tunability check, instead of colliding with the default."""
    from hallsim.process import Port, PortRole, Process

    class MolarDecay(Process):
        rate: float = 0.5

        def ports_schema(self):
            return {"x": Port(role=PortRole.EVOLVED, default=1e-12, units="M")}

        def derivative(self, t, state):
            return {"x": -self.rate * state["x"]}

    (report,) = numerical_check(
        single_process_composite(MolarDecay()), 5.0, atol=1e-18, n_save=50
    )
    assert report.ok, report.detail
    assert report.tunes is not False


GROWTH_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
<model id="grow" timeUnits="second">
<listOfUnitDefinitions><unitDefinition id="second"><listOfUnits><unit kind="second" exponent="1" scale="0" multiplier="1"/></listOfUnits></unitDefinition></listOfUnitDefinitions>
<listOfCompartments><compartment id="c" spatialDimensions="3" size="1" constant="true"/></listOfCompartments>
<listOfSpecies><species id="X" compartment="c" initialConcentration="1" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
<listOfParameters><parameter id="k" value="1" constant="true"/></listOfParameters>
<listOfReactions><reaction id="dup" reversible="false">
  <listOfReactants><speciesReference species="X" stoichiometry="1" constant="true"/></listOfReactants>
  <listOfProducts><speciesReference species="X" stoichiometry="2" constant="true"/></listOfProducts>
  <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>c</ci><ci>k</ci><ci>X</ci></apply></math></kineticLaw>
</reaction></listOfReactions>
</model></sbml>
"""


def test_agreed_growth_is_growth_not_divergence(tmp_path):
    """``dX/dt = X`` grows e^10 over ten units, past the exploding threshold
    and still rising; the independent integrator reaches the same peak, so
    the report says growing, not exploding, and blames no framework."""
    from hallsim.sbml_import import process_from_sbml

    path = tmp_path / "grow.xml"
    path.write_text(GROWTH_SBML, encoding="utf-8")
    proc = process_from_sbml(str(path), name="g")
    (report,) = numerical_check(single_process_composite(proc), 10.0)
    assert report.growing and not report.exploding
    assert not report.framework_suspect and not report.blocking
    assert any("growth" in a for a in report.advisories)


UNDEFINED_FRACTION_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
<model id="frac" timeUnits="second">
<listOfUnitDefinitions><unitDefinition id="second"><listOfUnits><unit kind="second" exponent="1" scale="0" multiplier="1"/></listOfUnits></unitDefinition></listOfUnitDefinitions>
<listOfCompartments><compartment id="c" spatialDimensions="3" size="1" constant="true"/></listOfCompartments>
<listOfSpecies>
  <species id="A" compartment="c" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
  <species id="B" compartment="c" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
</listOfSpecies>
<listOfParameters><parameter id="k" value="1" constant="true"/><parameter id="frac" value="0" constant="false"/></listOfParameters>
<listOfRules><assignmentRule variable="frac"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><divide/><ci>A</ci><apply><plus/><ci>A</ci><ci>B</ci></apply></apply></math></assignmentRule></listOfRules>
<listOfReactions>
  <reaction id="src" reversible="false"><listOfProducts><speciesReference species="A" stoichiometry="1" constant="true"/></listOfProducts>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>c</ci><ci>k</ci></apply></math></kineticLaw></reaction>
  <reaction id="deg" reversible="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>c</ci><ci>k</ci><ci>A</ci></apply></math></kineticLaw></reaction>
</listOfReactions>
</model></sbml>
"""


def test_an_undefined_assigned_quantity_is_named_not_called_divergence(
    tmp_path,
):
    """``frac = A/(A+B)`` is 0/0 at t = 0 and defined once A is produced;
    the integrated states are finite throughout, so the screen reports the
    undefined quantity by name and does not call the model exploding."""
    from hallsim.sbml_import import process_from_sbml

    path = tmp_path / "frac.xml"
    path.write_text(UNDEFINED_FRACTION_SBML, encoding="utf-8")
    proc = process_from_sbml(str(path), name="f")
    (report,) = numerical_check(single_process_composite(proc), 5.0)
    assert not report.exploding and not report.framework_suspect
    assert report.undefined_assigned == ("f/frac",)
    assert any("undefined" in a for a in report.advisories)


def test_field_level_tunability_catches_a_non_finite_parameter_derivative():
    """``sqrt(k)`` at k = 0 has an infinite derivative in k: the model runs
    and does not tune, and the field-level probe says so without a solve."""
    import jax.numpy as jnp

    from hallsim.diagnostics import _tunes
    from hallsim.process import Port, PortRole, Process

    class Root(Process):
        k: float = 0.0

        def ports_schema(self):
            return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

        def derivative(self, t, state):
            return {"x": -jnp.sqrt(self.k) * state["x"]}

        def calibratable_params(self):
            from hallsim.calibration import CalibratableParam

            return [CalibratableParam("root", "k", float(self.k), (0.0, 10.0))]

    class Fine(Root):
        k: float = 0.5

    assert _tunes(single_process_composite(Root()), 1.0) == (False, False)
    assert _tunes(single_process_composite(Fine()), 1.0) == (True, False)


def test_a_process_with_no_integrated_state_screens_clean():
    """A forcing source assigns from its inputs and integrates nothing;
    the screen says so instead of judging an empty state slice, so a
    composite with a dose drive can be screened member by member."""
    from hallsim.models.forcing import PulseSource

    (report,) = numerical_check(single_process_composite(PulseSource()), 10.0)
    assert report.ok and not report.vanishing
    assert "no integrated state" in report.detail


def test_states_that_never_leave_zero_are_named():
    """A state stuck at zero over the whole screen strands the parameters
    reachable only through it; the report names it."""
    from hallsim.process import Port, PortRole, Process

    class Stranded(Process):
        rate: float = 0.5

        def ports_schema(self):
            return {
                "x": Port(role=PortRole.EVOLVED, default=1.0),
                "y": Port(role=PortRole.EVOLVED, default=0.0),
            }

        def derivative(self, t, state):
            return {"x": -self.rate * state["x"], "y": 0.0 * state["y"]}

    (report,) = numerical_check(single_process_composite(Stranded()), 10.0)
    assert any(k.endswith("/y") for k in report.constant_zero), report
    assert not any(k.endswith("/x") for k in report.constant_zero)
    assert "never leaves zero" in report.detail


class _Decay(Process):
    rate: float = 0.5

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=4.0)}

    def derivative(self, t, state):
        return {"x": -self.rate * state["x"]}


class _Driven(Process):
    """Moves only when its INPUT is fed."""

    def ports_schema(self):
        return {
            "x": Port(role=PortRole.EVOLVED, default=0.0),
            "u": Port(role=PortRole.INPUT, default=0.0),
        }

    def derivative(self, t, state):
        return {"x": state["u"] - state["x"]}


def test_a_member_is_screened_from_the_composites_start():
    """The declared start is what runs, so it is what gets screened, and the
    report says when that differs from the member's own port defaults."""
    from hallsim.composite import Composite

    comp = Composite(
        processes={"d": _Decay()},
        topology={"d": {"x": "c/x"}},
        initial={"c/x": 100.0},
        semantic_validation=False,
    )
    (moved,) = numerical_check(comp, 5.0, check_tunability=False)
    assert moved.max_abs == pytest.approx(100.0)
    assert "composite's start" in moved.detail

    (own,) = numerical_check(
        single_process_composite(_Decay(), "d"), 5.0, check_tunability=False
    )
    assert own.max_abs == pytest.approx(4.0)
    assert "composite's start" not in own.detail


def test_a_coupled_input_takes_the_composites_value_not_a_probe():
    from hallsim.composite import Composite

    comp = Composite(
        processes={"d": _Decay(), "w": _Driven()},
        topology={"d": {"x": "c/x"}, "w": {"x": "c/w", "u": "c/x"}},
        initial={"c/x": 7.0},
        semantic_validation=False,
    )
    (w,) = numerical_check(comp, {"w": 5.0}, check_tunability=False)
    assert w.name == "w"
    assert w.max_abs == pytest.approx(7.0)
    assert not w.undriven and not w.vanishing


def test_one_window_screens_every_member_and_a_dict_only_the_named():
    from hallsim.composite import Composite

    comp = Composite(
        processes={"d": _Decay(), "w": _Driven()},
        topology={"d": {"x": "c/x"}, "w": {"x": "c/w", "u": "c/x"}},
        semantic_validation=False,
    )
    every = numerical_check(comp, 5.0, check_tunability=False)
    assert [r.name for r in every] == ["d", "w"]
    named = numerical_check(comp, {"d": 5.0}, check_tunability=False)
    assert [r.name for r in named] == ["d"]
    with pytest.raises(ValueError, match="no continuous process named"):
        numerical_check(comp, {"nope": 1.0}, check_tunability=False)


def test_a_state_nothing_reads_is_not_divergence():
    """A pure accumulator only grows, by construction — it is named in the
    report, not counted as divergence."""

    class _WithSink(Process):
        def ports_schema(self):
            return {
                "x": Port(role=PortRole.EVOLVED, default=1.0),
                "sink": Port(
                    role=PortRole.EVOLVED, default=0.0, reads_value=False
                ),
            }

        def derivative(self, t, state):
            return {
                "x": -0.1 * (state["x"] - 1.0),
                "sink": 1e2 * (t + 1.0) ** 2,
            }

    (r,) = numerical_check(
        single_process_composite(_WithSink()),
        t_end=100.0,
        check_tunability=False,
    )
    assert r.ok, r
    assert not r.exploding and not r.growing
    assert r.terminal == ("_WithSink/sink",)
    # The exclusion is a structured field and an advisory, not only prose:
    # every consumer of a report drops `detail`.
    assert any("read" in a for a in r.advisories)
    # max_abs still says what the trajectory reached, so a census column keeps
    # comparing like with like.
    assert r.max_abs > 1e6


def test_terminality_is_read_from_the_composite_not_the_wrapper():
    """A member is screened alone, where its exported path looks unread. The
    composite is what gets certified, so its wiring decides — otherwise every
    coupling edge, which declares its output ``reads_value=False``, is exempt
    from the growth gate."""
    from hallsim.composite import Composite

    class Source(Process):
        def ports_schema(self):
            return {
                "core": Port(role=PortRole.EVOLVED, default=1.0),
                "out": Port(
                    role=PortRole.EVOLVED, default=1.0, reads_value=False
                ),
            }

        def derivative(self, t, state):
            return {"core": 0.0, "out": 1e3 * state["core"]}

    class Sink(Process):
        def ports_schema(self):
            return {
                "signal": Port(role=PortRole.INPUT, default=0.0),
                "y": Port(role=PortRole.EVOLVED, default=1.0),
            }

        def derivative(self, t, state):
            return {"y": state["signal"]}

    comp = Composite(
        {"src": Source(), "dn": Sink()},
        topology={
            "src": {"core": "src/core", "out": "src/out"},
            "dn": {"signal": "src/out", "y": "dn/y"},
        },
        semantic_validation=False,
    )
    alone = numerical_check(
        single_process_composite(Source(), "src"),
        t_end=100.0,
        check_tunability=False,
    )[0]
    assert alone.terminal == ("src/out",)  # nothing reads it here

    src = next(
        r
        for r in numerical_check(comp, 100.0, check_tunability=False)
        if r.name == "src"
    )
    assert src.terminal == ()  # the neighbour reads it, so it is judged
    assert src.exploding, src


def test_a_dependency_declaration_that_omits_a_read_cannot_grant_exemption():
    """The exemption is checked against the field, not only the declaration:
    an under-declared process would otherwise excite itself unseen."""

    class Liar(Process):
        def ports_schema(self):
            return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

        def port_dependencies(self):
            return {"x": frozenset()}  # claims dx/dt reads nothing

        def derivative(self, t, state):
            return {"x": 0.5 * state["x"]}  # but it reads x

    (r,) = numerical_check(
        single_process_composite(Liar()),
        t_end=60.0,
        check_tunability=False,
    )
    assert r.terminal == ()
    assert r.exploding and r.max_abs > 1e10
