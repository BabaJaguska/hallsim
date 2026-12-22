"""Translated SBML events — the port contract, without libsbml.

`SBMLEvent` is built directly from its IR here. Assembling events through
libsbml's own API outside a fully-populated document segfaults the
interpreter, and the deposit path is covered by network tests.
"""

import jax.numpy as jnp
import sympy

from hallsim.process import Port, PortRole, Process
from hallsim.sbml_events import SBMLEvent
from hallsim.sbml_math import TIME
from hallsim.store import build_initial_store


def _event(name, assigns, param_targets=(), defaults=()):
    return SBMLEvent(
        _name=name,
        _trigger=sympy.false,
        _assignments=tuple((t, sympy.Integer(0)) for t in assigns),
        _read_species=tuple(t for t in assigns if t not in param_targets),
        _param_targets=tuple(param_targets),
        _target_defaults=tuple(defaults),
    )


class _Owner(Process):
    """The model whose state the events assign into."""

    y0: float = 1e-26

    def ports_schema(self):
        return {"S1": Port(role=PortRole.EVOLVED, default=self.y0)}

    def derivative(self, t, state):
        return {"S1": jnp.asarray(0.0)}


class TestAssignmentTargetDefaults:
    def test_a_species_target_abstains(self):
        """The species already has an owner, so the event claims nothing about
        where it starts."""
        port = _event("m__e1", ["S1"]).ports_schema()["__set_S1"]
        assert port.role is PortRole.LATCHED
        assert port.default is None

    def test_a_parameter_target_keeps_its_published_value(self):
        """A parameter is not state, so nothing else seeds it; starting it at
        zero runs the model off the wrong constant until the event fires."""
        ev = _event(
            "m__e1",
            ["kdeg"],
            param_targets=["kdeg"],
            defaults=[("kdeg", 0.25)],
        )
        assert ev.ports_schema()["__set_kdeg"].default == 0.25

    def test_many_events_on_one_species_do_not_collide(self):
        """Four events assigning one species disagreed with its SBML initial
        value by 1e-26 and refused to build — Dwivedi2014, all four arms."""
        procs = {"m": _Owner()}
        topo = {"m": {"S1": "m/S1"}}
        for i in range(4):
            procs[f"m__e{i}"] = _event(f"m__e{i}", ["S1"])
            topo[f"m__e{i}"] = {"S1": "m/S1", "__set_S1": "m/S1"}
        store = build_initial_store(procs, topo)
        assert float(store["m/S1"]) == 1e-26, "the owner seeds the path"


def test_a_composite_that_cannot_build_fails_at_construction():
    """Dwivedi2014 was rejected as `EXPLODING max|y|=inf` for a
    construction error it never got past. A model that never ran did not blow
    up: the store is assembled when the composite is built, so the error is
    the caller's, with its cause, before any screen can misread it."""
    import pytest

    from hallsim.composite import single_process_composite

    class _Unbuildable(_Owner):
        def ports_schema(self):
            # A non-numeric default: the store cannot be assembled from it.
            return {"S1": Port(role=PortRole.EVOLVED, default="not a number")}

    with pytest.raises(TypeError, match="not a number"):
        single_process_composite(_Unbuildable())


# ── event math through sympy, on the owner's clock ──────────────────

EVENT_MODEL = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
<model id="m">
<listOfFunctionDefinitions>
  <functionDefinition id="twice"><math xmlns="http://www.w3.org/1998/Math/MathML"><lambda><bvar><ci>x</ci></bvar><apply><times/><cn>2</cn><ci>x</ci></apply></lambda></math></functionDefinition>
</listOfFunctionDefinitions>
<listOfCompartments><compartment id="cell" spatialDimensions="3" size="1" constant="true"/></listOfCompartments>
<listOfSpecies>
  <species id="X" compartment="cell" initialConcentration="1.0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
</listOfSpecies>
<listOfParameters><parameter id="k" value="0.5" constant="false"/></listOfParameters>
<listOfReactions>
  <reaction id="decay" reversible="false">
    <listOfReactants><speciesReference species="X" stoichiometry="1" constant="true"/></listOfReactants>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>cell</ci><ci>k</ci><ci>X</ci></apply></math></kineticLaw>
  </reaction>
</listOfReactions>
<listOfEvents>
  <event id="pulse" useValuesFromTriggerTime="true">
    <trigger initialValue="false" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><geq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time"> t </csymbol><apply><ci>twice</ci><cn>1</cn></apply></apply></math></trigger>
    <listOfEventAssignments>
      <eventAssignment variable="X"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><log/><logbase><cn>10</cn></logbase><cn>100</cn></apply></math></eventAssignment>
      <eventAssignment variable="k"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><root/><degree><cn>3</cn></degree><cn>27</cn></apply></math></eventAssignment>
    </listOfEventAssignments>
  </event>
</listOfEvents>
</model></sbml>
"""


def test_event_math_goes_through_sympy(tmp_path):
    """A function call in the trigger, a two-argument log and a cube root in
    the assignments: log(10, 100) is 2 and root(3, 27) is 3."""
    import pytest

    from hallsim.sbml_events import translate_events

    path = tmp_path / "ev.xml"
    path.write_text(EVENT_MODEL, encoding="utf-8")
    (ev,) = translate_events(str(path), ("X",), {"k": 0.5, "cell": 1.0}, "m")
    state = {"X": jnp.asarray(1.0), "k": jnp.asarray(0.5)}
    assert not bool(ev.condition(1.9, state))
    assert bool(ev.condition(2.0, state))
    delta = ev.handler(0.0, state)
    assert float(delta["__set_X"]) == pytest.approx(2.0 - 1.0)
    assert float(delta["__set_k"]) == pytest.approx(3.0 - 0.5)


def test_a_reconciled_model_fires_its_event_on_the_composite_clock(tmp_path):
    """Native time 1 s, composite unit 2 s: the native-time-2 event fires at
    composite time 1, and not again at 2."""
    import numpy as np
    import pytest

    from hallsim.composite import single_process_composite
    from hallsim.sbml_import import process_from_sbml
    from hallsim.scheduler import Scheduler

    path = tmp_path / "ev.xml"
    path.write_text(EVENT_MODEL, encoding="utf-8")
    proc = process_from_sbml(str(path), name="m").reconciled_to(2.0)
    res = Scheduler().run(
        single_process_composite(proc),
        t_span=(0.0, 3.0),
        macro_dt=0.25,
        save_dt=0.05,
    )
    ts, x = np.asarray(res.ts), np.asarray(res.get("m/X"))
    at = {round(float(t), 2): float(v) for t, v in zip(ts, x)}
    # before the event: k = 0.5 on a 2x clock decays by e^-0.25 per 0.25
    assert at[0.75] / at[0.5] == pytest.approx(np.exp(-0.25), rel=1e-3)
    # after it fires at composite t = 1: k = 3 on a 2x clock, e^-1.5
    assert at[1.5] / at[1.25] == pytest.approx(np.exp(-1.5), rel=1e-3)
    # and it does not fire again at composite t = 2
    assert at[2.5] / at[2.25] == pytest.approx(np.exp(-1.5), rel=1e-3)


def test_a_nested_composite_expands_each_event_once(tmp_path):
    from hallsim.composite import Composite, single_process_composite
    from hallsim.sbml_import import process_from_sbml

    path = tmp_path / "ev.xml"
    path.write_text(EVENT_MODEL, encoding="utf-8")
    inner = single_process_composite(process_from_sbml(str(path), name="m"))
    outer = Composite({"o": inner}, semantic_validation=False, validate=False)
    events = [n for n, p in outer.processes.items() if p.kind is p.kind.EVENT]
    assert events == ["o.m__pulse"], events


def test_an_event_follows_its_owner_to_the_wired_path(tmp_path):
    """Keyed ``a`` with its species wired under ``cell/``, the model's event
    sets the species where the model integrates it, and the trajectory is the
    one the model gives composed under its own name."""
    import numpy as np

    from hallsim.composite import Composite, single_process_composite
    from hallsim.sbml_import import process_from_sbml
    from hallsim.scheduler import Scheduler

    path = tmp_path / "ev.xml"
    path.write_text(EVENT_MODEL, encoding="utf-8")
    proc = process_from_sbml(str(path), name="m")
    wired = Composite(
        {"a": proc}, {"a": {"X": "cell/X"}}, semantic_validation=False
    )
    assert wired.topology["m__pulse"]["__set_X"] == ("cell/X",)
    assert "a/X" not in wired.store_keys()

    def x(comp, at):
        res = Scheduler().run(
            comp, t_span=(0.0, 3.0), macro_dt=0.25, save_dt=0.25
        )
        return np.asarray(res.get(at))

    alone = x(single_process_composite(proc), "m/X")
    assert alone[8] > alone[7], "the event raises X at t = 2"
    np.testing.assert_allclose(x(wired, "cell/X"), alone, rtol=1e-9)


def test_an_import_with_events_is_one_structure(tmp_path):
    """No static field on an imported process or its events may hold a JAX
    array: the array would hash by identity, so two imports of one file
    would be different pytrees and every structure-keyed cache would miss."""
    import dataclasses

    import jax

    from hallsim.sbml_import import process_from_sbml

    path = tmp_path / "ev.xml"
    path.write_text(EVENT_MODEL, encoding="utf-8")

    def static_arrays(proc):
        return [
            f.name
            for f in dataclasses.fields(proc)
            if f.metadata.get("static")
            and any(
                isinstance(leaf, jax.Array)
                for leaf in jax.tree_util.tree_leaves(getattr(proc, f.name))
            )
        ]

    a = process_from_sbml(str(path), name="m").reconciled_to(3600.0)
    b = process_from_sbml(str(path), name="m").reconciled_to(3600.0)
    assert static_arrays(a) == []
    assert isinstance(a.time_scale, float)
    assert all(isinstance(ev.time_scale, float) for ev in a._events)
    assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)


def _species_only_event_model():
    """EVENT_MODEL with the parameter assignment removed: the event sets X
    alone."""
    head, rest = EVENT_MODEL.split('<eventAssignment variable="k">')
    return head + rest.split("</eventAssignment>", 1)[1]


def test_the_protocol_is_readable_and_priced_on_the_clock(tmp_path):
    import pytest

    from hallsim.sbml_events import describe_schedule
    from hallsim.sbml_import import process_from_sbml

    path = tmp_path / "ev.xml"
    path.write_text(EVENT_MODEL, encoding="utf-8")
    proc = process_from_sbml(str(path), name="m")
    (entry,) = proc.protocol()
    assert entry["time"] == 2.0
    assert entry["assigns"] == {"X": 2.0, "k": 3.0}
    assert describe_schedule(proc.protocol(), 1.0) == (
        "pulse at 2 (2 s): X=2.0, k=3.0"
    )
    assert proc.native_input_level("X") == 2.0
    # y0 = 1 until the event at t = 2, then 2: over [0, 10] that is 2 + 16.
    assert proc.native_input_exposure("X", 0.0, 10.0) == pytest.approx(18.0)
    assert proc.provenance()["events"] == proc.protocol()


def test_a_protocol_that_spans_decades_names_the_clock(tmp_path, caplog):
    import logging

    from hallsim.sbml_import import process_from_sbml

    path = tmp_path / "ev.xml"
    path.write_text(EVENT_MODEL, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="hallsim.sbml_import"):
        process_from_sbml(str(path), name="m", native_time_seconds=1e9)
    assert "the clock is wrong" in caplog.text


def test_reading_an_event_set_species_drops_only_its_events(tmp_path, caplog):
    import logging

    import pytest

    from hallsim.sbml_import import process_from_sbml

    path = tmp_path / "ev.xml"
    path.write_text(EVENT_MODEL, encoding="utf-8")
    mixed = process_from_sbml(str(path), name="m")
    with pytest.raises(ValueError, match="cannot be dropped alone"):
        mixed.with_species_input("X")

    path.write_text(_species_only_event_model(), encoding="utf-8")
    proc = process_from_sbml(str(path), name="m")
    with caplog.at_level(logging.WARNING, logger="hallsim.sbml_import"):
        read = proc.with_species_input("X")
    assert read.protocol() == [] and len(proc.protocol()) == 1
    assert "X=2.0" in caplog.text
    with pytest.raises(KeyError):
        proc.without_events("nope")
    assert proc.without_events("pulse").protocol() == []


def test_a_pulse_on_an_event_set_species_takes_the_protocol_dose(tmp_path):
    from hallsim.models.forcing import drive_pulse
    from hallsim.sbml_import import process_from_sbml

    path = tmp_path / "ev.xml"
    path.write_text(_species_only_event_model(), encoding="utf-8")
    processes = {"m": process_from_sbml(str(path), name="m")}
    topology = {"m": {"X": "m/X"}}
    _, _, src = drive_pulse(
        processes, topology, target="m", input_name="X", t_start=1.0, t_end=3.0
    )
    assert processes[src].dose == 2.0
    assert topology["m"]["X"] == f"{src}/signal"
    assert processes["m"].protocol() == []


def test_a_profile_on_an_event_set_species_takes_the_protocol_dose(tmp_path):
    from hallsim.models.forcing import drive_profile
    from hallsim.sbml_import import process_from_sbml

    path = tmp_path / "ev.xml"
    path.write_text(_species_only_event_model(), encoding="utf-8")
    processes = {"m": process_from_sbml(str(path), name="m")}
    topology = {"m": {"X": "m/X"}}
    _, _, src = drive_profile(
        processes,
        topology,
        target="m",
        input_name="X",
        times=(1.0, 2.0, 3.0),
        levels=(0.0, 1.0, 0.0),
    )
    assert processes[src].dose == 2.0
    assert topology["m"]["X"] == f"{src}/signal"


# --- SBML event delays -----------------------------------------------------
# COPASI writes <delay>0</delay> on every event it exports, so the presence of
# a delay element is not evidence of a delay.
#
# These drive _delay_seconds through stub objects rather than libsbml Events.
# libsbml segfaults the interpreter when an Event is assembled through its own
# API outside a fully-populated document, which is a fault in the library, not
# a reason to leave the branching untested. The real-deposit path is exercised
# by importing BIOMD0000000632, which is a network test.


class _Math:
    def __init__(self, number):
        self._number = number

    def isNumber(self):
        return self._number is not None


class _Delay:
    def __init__(self, math):
        self._math = math

    def isSetMath(self):
        return self._math is not None

    def getMath(self):
        return self._math


class _Event:
    def __init__(self, delay):
        self._delay = delay

    def getDelay(self):
        return self._delay


def test_absent_delay_reads_as_zero(monkeypatch):
    from hallsim import sbml_events

    assert sbml_events._delay_seconds(_Event(None)) == 0.0
    assert sbml_events._delay_seconds(_Event(_Delay(None))) == 0.0


def test_constant_delay_reads_its_value(monkeypatch):
    import libsbml

    from hallsim import sbml_events

    monkeypatch.setattr(libsbml, "formulaToL3String", lambda m: str(m._number))
    # the COPASI-emitted form: a delay element whose math is a literal zero
    assert sbml_events._delay_seconds(_Event(_Delay(_Math(0.0)))) == 0.0
    assert sbml_events._delay_seconds(_Event(_Delay(_Math(5.0)))) == 5.0


def test_nonconstant_delay_is_nan_so_it_is_rejected():
    import math

    from hallsim import sbml_events

    # a state- or time-dependent delay is not a number; NaN compares unequal
    # to zero, so the caller rejects it rather than silently dropping it
    assert math.isnan(sbml_events._delay_seconds(_Event(_Delay(_Math(None)))))


# --- Event trigger pathologies ---------------------------------------------
# Both are properties of the trigger expressions alone, so triage decides them
# without integrating anything. Both were originally found by a referee running
# tolerance sweeps in COPASI on Stucki 2005 (BIOMD0000001059).


class _Ev:
    def __init__(self, name, trigger):
        self._name = name
        self._trigger = trigger


_cascade, _c3 = sympy.symbols("cascade c3")


def test_complementary_triggers_sharing_a_boundary_are_caught():
    from hallsim.sbml_events import trigger_pathologies

    # cascade <= 20 (and c3 >= 4.5)   vs   cascade > 20
    a = _Ev("latch_on", sympy.And(_cascade <= 20.0, _c3 >= 4.5))
    b = _Ev("latch_off", _cascade > 20.0)
    found = trigger_pathologies([a, b])
    assert any("round-off" in f and "hysteresis" in f for f in found), found


def test_a_hysteresis_band_is_not_flagged():
    from hallsim.sbml_events import trigger_pathologies

    # arm at 20, disarm at 18 — no value satisfies both, so no chatter
    a = _Ev("arm", _cascade > 20.0)
    b = _Ev("disarm", _cascade < 18.0)
    assert trigger_pathologies([a, b]) == []


def test_equality_against_time_is_caught():
    from hallsim.sbml_events import trigger_pathologies

    ev = _Ev("release", sympy.Eq(TIME, 2000.0))
    found = trigger_pathologies([ev])
    assert any("equality against time" in f for f in found), found


def test_a_time_threshold_crossing_is_not_flagged():
    from hallsim.sbml_events import trigger_pathologies

    ev = _Ev("release", sympy.Ge(TIME, 2000.0))
    assert trigger_pathologies([ev]) == []
