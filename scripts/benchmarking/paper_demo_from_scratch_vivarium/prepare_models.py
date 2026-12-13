"""Edit the downloaded SBML where the composite needs something roadrunner
cannot be told at run time.

Dalle Pezze 2014 defines `Irradiation` as a boundary species set by a
time-piecewise assignment rule (a five-minute pulse). roadrunner refuses to
set a rule-defined quantity, and viva-tellurium's `parameters_in` port takes
global parameters only, so the species is rewritten as a plain global
parameter that another process can drive.
"""

import sys
from pathlib import Path

import libsbml


def irradiation_as_parameter(src, dst):
    doc = libsbml.readSBML(str(src))
    model = doc.getModel()
    sid = "Irradiation"
    assert model.getRule(sid) is not None
    model.removeRule(sid)
    removed = 0
    for reaction in model.getListOfReactions():
        while reaction.getModifier(sid) is not None:
            reaction.removeModifier(sid)
            removed += 1
        assert reaction.getReactant(sid) is None
        assert reaction.getProduct(sid) is None
    model.removeSpecies(sid)
    par = model.createParameter()
    par.setId(sid)
    par.setValue(0.0)
    par.setConstant(False)
    assert libsbml.writeSBMLToFile(doc, str(dst))
    return removed


if __name__ == "__main__":
    src_dir, dst_dir = Path(sys.argv[1]), Path(sys.argv[2])
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = irradiation_as_parameter(
        src_dir / "BIOMD0000000582.xml", dst_dir / "dp14.xml"
    )
    print(
        f"dp14: Irradiation rule removed, {n} modifier references removed, "
        "species rewritten as a global parameter"
    )
    for name, bm in (("gz06", "BIOMD0000000157"), ("p07", "BIOMD0000000105")):
        (dst_dir / f"{name}.xml").write_bytes(
            (src_dir / f"{bm}.xml").read_bytes()
        )
        print(f"{name}: copied unchanged")
