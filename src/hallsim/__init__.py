"""hallsim — composable, multi-scale simulator for aging biology.

Public API. Most users only need a handful of names:

>>> from hallsim import Process, Port, PortRole, ProcessKind
>>> from hallsim import Composite, Scheduler

The ``Process`` / ``Port`` / ``PortRole`` triple is the building-block
contract: declare ports with roles, implement ``derivative`` (or
``update`` / ``condition`` + ``handler``). ``Composite`` wires processes
via topology; ``Scheduler`` is the runner.

Hallmark handles, validation, plotting, and SBML import are imported on
demand from their respective submodules — they aren't surfaced here to
keep the top-level namespace small.

Validation against measured data is via :mod:`hallsim.gene_reporters` — one
mechanistic observable to one measured quantity, derived from the species'
annotations or stated by the caller, evaluated by sign agreement and Spearman
concordance.
"""

# SBML-derived ODEs are integrated in float64. In float32 the RHS noise
# floor (~1e-7 relative) masquerades as stiffness — it inflates adaptive
# step counts by an order of magnitude and can flip the stiffness verdict.
# Enabling x64 at import keeps screening, tests, scripts, and the CLI all
# at the same production precision.
import jax as _jax

_jax.config.update("jax_enable_x64", True)

from hallsim.config import (
    enable_compilation_cache as _enable_compilation_cache,
)

_enable_compilation_cache()

from hallsim.calibration import (
    CalibrationProblem,
    Calibrator,
    Condition,
    FitParam,
)
from hallsim.composite import Composite
from hallsim.handles import Handle, ParameterMapping, apply_handles
from hallsim.process import Port, PortRole, Process, ProcessKind
from hallsim.scheduler import EventRecord, Scheduler, SchedulerResult
from hallsim.sweep import SweepResult, grid, points_from_variants
from hallsim.validation import (
    ComposabilityReport,
    CompositeValidator,
    OverlapMatch,
    analyze_composability,
)

__all__ = [
    "CalibrationProblem",
    "Calibrator",
    "ComposabilityReport",
    "Composite",
    "CompositeValidator",
    "Condition",
    "EventRecord",
    "Handle",
    "OverlapMatch",
    "ParameterMapping",
    "FitParam",
    "Port",
    "PortRole",
    "Process",
    "ProcessKind",
    "Scheduler",
    "SchedulerResult",
    "SweepResult",
    "analyze_composability",
    "apply_handles",
    "grid",
    "points_from_variants",
]
