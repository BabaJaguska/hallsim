"""Five wiring mistakes a first build could make, and what hallsim says.

python probes.py
"""

import logging
import sys

logging.basicConfig(level=logging.WARNING, stream=sys.stdout)

import build as B  # noqa: E402
from hallsim.composite import Composite  # noqa: E402
from hallsim.models.hill_edge import HillEdge  # noqa: E402
from hallsim.models.gain_edge import GainEdge  # noqa: E402
from hallsim.sbml_import import process_from_sbml  # noqa: E402

spec = B.spec
log = logging.getLogger("probes")
log.setLevel(logging.INFO)


def attempt(label, fn):
    log.info("=== %s", label)
    try:
        out = fn()
        log.info("--- %s: no exception; returned %s", label, out)
    except Exception as exc:  # noqa: BLE001 - the probe reports it
        log.info(
            "--- %s: raised %s: %s", label, type(exc).__name__, str(exc)[:700]
        )


def bridge():
    return HillEdge(
        mode="level",
        basal=spec.ALPHA_X_CONTROL,
        hi=spec.ALPHA_X_DAMAGED,
        K=(spec.DAMAGE_K,),
        n=(spec.DAMAGE_N,),
    )


def unreconciled():
    procs = {
        name: process_from_sbml(m["biomodels"], name=name)
        for name, m in spec.MODELS.items()
    }
    Composite(procs, {})
    return "a composite on three clocks"


def bad_override():
    process_from_sbml(157, name="gz06", parameters={"alpha_X": 1.0})
    return "a process"


def unwired_driver():
    procs = B.import_models()
    procs["damage_bridge"] = bridge()
    procs["gz06"] = procs["gz06"].with_param_input("alpha_x", "alpha_x_in")
    topo = {
        "damage_bridge": {
            "source": "dp14/DNA_damage",
            "signal": "damage_bridge/signal",
        }
    }
    comp = Composite(procs, topo)
    return f"gz06/alpha_x_in starts at {float(comp.initial_state()['gz06/alpha_x_in'])}"


def misspelt_source():
    procs = B.import_models()
    procs["damage_bridge"] = bridge()
    procs["gz06"] = procs["gz06"].with_param_input("alpha_x", "alpha_x_in")
    topo = {
        "damage_bridge": {
            "source": "dp14/DNA_damge",
            "signal": "damage_bridge/signal",
        },
        "gz06": {"alpha_x_in": "damage_bridge/signal"},
    }
    comp = Composite(procs, topo)
    return f"dp14/DNA_damge is a store path: {'dp14/DNA_damge' in comp.store_keys()}"


def two_owners():
    procs = B.import_models()
    procs["ros_identity"] = GainEdge(mode="level", gain=spec.ROS_GAIN)
    topo = {"ros_identity": {"source": "dp14/ROS", "signal": "p07/ROS"}}
    Composite(procs, topo)
    return "a composite in which the edge and p07 both own p07/ROS"


attempt("1. three clocks, no reconciled_to", unreconciled)
attempt("2. misspelt parameter in an override", bad_override)
attempt("3. constant promoted to a port, port left unwired", unwired_driver)
attempt("4. misspelt source path on an edge", misspelt_source)
attempt("5. level edge onto a species the model still integrates", two_owners)
