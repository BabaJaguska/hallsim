"""The units an SBML file states reach the ports, and act on a merge."""

from __future__ import annotations

import pytest

from hallsim.composite import Composite, single_process_composite
from hallsim.models.gain_edge import GainEdge
from hallsim.sbml_import import process_from_sbml
from hallsim.units import conversion_factor


def _sbml(substance: str = "", species_attrs: str = "", level: int = 2):
    """One species ``S`` produced at rate ``k``; ``substance`` is the scale
    of a stated mole (``-3`` for millimole), ``""`` to state none."""
    header = (
        '<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" '
        'level="3" version="1">'
        if level == 3
        else '<sbml xmlns="http://www.sbml.org/sbml/level2/version4" '
        'level="2" version="4">'
    )
    unit_id = "amount" if level == 3 else "substance"
    model_attr = f' substanceUnits="{unit_id}"' if level == 3 else ""
    units = (
        f"""<listOfUnitDefinitions>
      <unitDefinition id="{unit_id}">
        <listOfUnits>
          <unit kind="mole" scale="{substance}" exponent="1" multiplier="1"/>
        </listOfUnits>
      </unitDefinition>
    </listOfUnitDefinitions>"""
        if substance
        else ""
    )
    size = ' size="1"' + (
        ' spatialDimensions="3" constant="true"' if level == 3 else ""
    )
    extra = (
        ' hasOnlySubstanceUnits="false" boundaryCondition="false" '
        'constant="false"'
        if level == 3 and "hasOnlySubstanceUnits" not in species_attrs
        else (
            ' boundaryCondition="false" constant="false"' if level == 3 else ""
        )
    )
    reaction_attrs = ' reversible="false"' + (
        ' fast="false"' if level == 3 else ""
    )
    product = '<speciesReference species="S"' + (
        ' stoichiometry="1" constant="true"/>' if level == 3 else "/>"
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
{header}
  <model id="m"{model_attr if substance else ""}>
    {units}
    <listOfCompartments><compartment id="c"{size}/></listOfCompartments>
    <listOfSpecies>
      <species id="S" compartment="c" initialConcentration="2"{extra}
        {species_attrs}/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="3" constant="true" units="second"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="make"{reaction_attrs}>
        <listOfProducts>{product}</listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML"><ci>k</ci></math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""


def _process(tmp_path, name, **kw):
    path = tmp_path / f"{name}.xml"
    path.write_text(_sbml(**kw), encoding="utf-8")
    return process_from_sbml(str(path), name=name)


def test_a_stated_substance_unit_reaches_the_species_port(tmp_path):
    millimolar = _process(tmp_path, "mm", substance="-3")
    assert millimolar.ports_schema()["S"].units == "millimole / liter"
    assert millimolar.units_of("S") == "millimole / liter"
    assert millimolar.units_of("k") == "second"


def test_a_file_that_states_no_substance_unit_leaves_the_port_without_one(
    tmp_path,
):
    """Level 2 falls back on moles; a fallback is not a statement."""
    silent = _process(tmp_path, "silent")
    assert silent.ports_schema()["S"].units == ""


def test_an_amount_species_is_in_the_substance_unit_alone(tmp_path):
    amount = _process(
        tmp_path,
        "amt",
        substance="-9",
        species_attrs='hasOnlySubstanceUnits="true"',
    )
    assert amount.ports_schema()["S"].units == "nanomole"


def test_level_three_needs_the_compartment_unit_for_a_concentration(tmp_path):
    """Level 3 has no built-in litre, so substance alone is half a unit."""
    half = _process(tmp_path, "l3", substance="-3", level=3)
    assert half.ports_schema()["S"].units == ""


def test_a_merge_rescales_the_second_model_into_the_first_ones_unit(tmp_path):
    millimolar = _process(tmp_path, "mm", substance="-3")
    micromolar = _process(tmp_path, "um", substance="-6")
    merged = Composite(
        processes={
            "a": single_process_composite(millimolar),
            "b": single_process_composite(micromolar),
        },
        rewire={"b/um/S": "a/mm/S"},
        initial={"a/mm/S": 2.0},
    )
    rhs, keys = merged.build_rhs()
    rate = rhs(0.0, merged.initial_state_vec())[keys.index("a/mm/S")]
    # 3 mM per unit time from the first, 3 uM = 0.003 mM from the second.
    assert float(rate) == pytest.approx(3.003)


def test_a_concentration_does_not_merge_with_an_amount(tmp_path):
    concentration = _process(tmp_path, "mm", substance="-3")
    amount = _process(
        tmp_path,
        "amt",
        substance="-3",
        species_attrs='hasOnlySubstanceUnits="true"',
    )
    with pytest.raises(ValueError, match="[Ii]ncompatible"):
        Composite(
            processes={
                "a": single_process_composite(concentration),
                "b": single_process_composite(amount),
            },
            rewire={"b/amt/S": "a/mm/S"},
            initial={"a/mm/S": 2.0},
        )


def test_an_edge_takes_the_unit_of_the_species_it_feeds(tmp_path, caplog):
    source = _process(tmp_path, "src", substance="-3")
    target = _process(tmp_path, "tgt", substance="-6")
    with caplog.at_level("WARNING", logger="hallsim.composite"):
        composite = Composite(
            processes={
                "src": source,
                "tgt": target,
                "edge": GainEdge(mode="flux", gain=2.0),
            },
            topology={
                "src": {"S": "src/S"},
                "tgt": {"S": "tgt/S"},
                "edge": {"source": "src/S", "target": "tgt/S"},
            },
        )
    assert "units" not in caplog.text
    rhs, keys = composite.build_rhs()
    rate = rhs(0.0, composite.initial_state_vec())[keys.index("tgt/S")]
    assert float(rate) == pytest.approx(3.0 + 2.0 * 2.0)


@pytest.mark.parametrize(
    "pair, expected",
    [
        (("mole", "2 * mole"), 0.5),
        (("2 * mole", "mole"), 2.0),
        (("60 * second", "minute"), 1.0),
        (("particle", "mole"), 1 / 6.02214076e23),
    ],
)
def test_a_unit_that_carries_a_number_converts_by_it(pair, expected):
    assert conversion_factor(*pair) == pytest.approx(expected)


def test_event_ports_state_the_unit_of_what_they_touch():
    from hallsim.sbml_events import SBMLEvent

    event = SBMLEvent(
        _name="e",
        _trigger=None,
        _assignments=(("S", None),),
        _read_species=("S",),
        _units=(("S", "millimole / liter"),),
    )
    ports = event.ports_schema()
    assert ports["S"].units == "millimole / liter"
    assert ports["__set_S"].units == "millimole / liter"
