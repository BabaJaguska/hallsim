"""The three-model composite written against hallsim's public API from the
framework-neutral specification (../paper_demo_from_scratch_vivarium/spec.py).

    dp14 = BIOMD0000000582 (days), gz06 = BIOMD0000000157 (hours),
    p07  = BIOMD0000000105 (no declared unit; seconds per the specification)

Four coupling edges, an etoposide pulse over the dose window and a
rapamycin step, all on a day clock.
"""

import logging
import sys
from pathlib import Path

from hallsim.composite import Composite
from hallsim.handles import Handle, ParameterMapping
from hallsim.models.forcing import drive_pulse, drive_step
from hallsim.models.gain_edge import GainEdge
from hallsim.models.hill_edge import HillEdge
from hallsim.sbml_import import process_from_sbml

sys.path.append(
    str(
        Path(__file__).resolve().parents[1]
        / "paper_demo_from_scratch_vivarium"
    )
)
import spec  # noqa: E402

log = logging.getLogger(__name__)

DAY_SECONDS = 86400.0
ETOPOSIDE = "etoposide"
RAPAMYCIN = "rapamycin"


def import_models():
    """The three deposits with the specification's overrides, on a day
    clock."""
    native = {"p07": DAY_SECONDS / spec.MODELS["p07"]["per_day"]}
    procs = {}
    for name, m in spec.MODELS.items():
        procs[name] = process_from_sbml(
            m["biomodels"],
            name=name,
            parameters=spec.OVERRIDES[name],
            native_time_seconds=native.get(name),
        ).reconciled_to(DAY_SECONDS)
    return procs


def build(validate=True):
    """The composite at zero exposure and no rapamycin; the two handles in
    :func:`registry` set the arm."""
    processes = import_models()
    topology = {}

    # 1. DNA damage (dp14) -| p53 degradation alpha_x (gz06)
    processes["damage_bridge"] = HillEdge(
        mode="level",
        basal=spec.ALPHA_X_CONTROL,
        hi=spec.ALPHA_X_DAMAGED,
        K=(spec.DAMAGE_K,),
        n=(spec.DAMAGE_N,),
    )
    topology["damage_bridge"] = {
        "source": "dp14/DNA_damage",
        "signal": "damage_bridge/signal",
    }
    processes["gz06"] = processes["gz06"].with_param_input(
        "alpha_x", "alpha_x_in"
    )
    topology["gz06"] = {"alpha_x_in": "damage_bridge/signal"}

    # 2. p53 (gz06 x) -> CDKN1A (dp14), a flux per day
    processes["p53_cdkn1a"] = HillEdge(
        mode="flux",
        basal=spec.P21_BASAL,
        hi=spec.P21_HI,
        K=(spec.P21_K,),
        n=(spec.P21_N,),
    )
    topology["p53_cdkn1a"] = {"source": "gz06/x", "target": "dp14/CDKN1A"}

    # 3. ROS (dp14) -> ROS (p07), one entity on two scales
    processes["ros_identity"] = GainEdge(mode="level", gain=spec.ROS_GAIN)
    topology["ros_identity"] = {"source": "dp14/ROS", "signal": "p07/ROS"}
    processes["p07"] = processes["p07"].with_species_input("ROS")

    # 4. phospho-mTORC1 (dp14) -> synthesis rate k1 (p07)
    processes["mtor_synthesis"] = GainEdge(
        mode="level", offset=spec.K1_OFFSET, gain=spec.K1_GAIN
    )
    topology["mtor_synthesis"] = {
        "source": "dp14/mTORC1_pS2448",
        "signal": "mtor_synthesis/signal",
    }
    processes["p07"] = processes["p07"].with_param_input("k1", "k1_in")
    topology["p07"] = {"k1_in": "mtor_synthesis/signal"}

    # Etoposide: the irradiation input held on over the dose window.
    drive_pulse(
        processes,
        topology,
        target="dp14",
        input_name="Irradiation",
        t_start=spec.DOSE_WINDOW[0],
        t_end=spec.DOSE_WINDOW[1],
        amplitude=0.0,
        dose=1.0,
        source_name="irradiation_pulse",
        driven_rate=(
            "DNA_damaged_by_irradiation",
            spec.DP14_SBML_IRRADIATION_RATE,
        ),
    )
    # Rapamycin: the mTORC1 phosphorylation rate steps down on RAPA_DAY.
    drive_step(
        processes,
        topology,
        target="dp14",
        input_name=spec.DP14_MTOR_PHOS_RATE_NAME,
        t_step=spec.RAPA_DAY,
        before=spec.DP14_MTOR_PHOS_RATE,
        after=spec.DP14_MTOR_PHOS_RATE,
        source_name="rapamycin_step",
    )
    return Composite(processes, topology, validate=validate)


def registry():
    return {
        ETOPOSIDE: Handle(
            name=ETOPOSIDE,
            description="exposure fraction of the etoposide pulse",
            mappings=[
                ParameterMapping(
                    "irradiation_pulse", "amplitude", floor=0.0, slope=1.0
                )
            ],
        ),
        RAPAMYCIN: Handle(
            name=RAPAMYCIN,
            description="mTORC1 phosphorylation rate after the step",
            mappings=[
                ParameterMapping(
                    "rapamycin_step",
                    "after",
                    floor=1.0,
                    slope=-spec.RAPA_INTENSITY,
                )
            ],
        ),
    }


def handles_for(condition):
    c = spec.CONDITIONS[condition]
    return {ETOPOSIDE: c["exposure"], RAPAMYCIN: 1.0 if c["rapa"] else 0.0}
