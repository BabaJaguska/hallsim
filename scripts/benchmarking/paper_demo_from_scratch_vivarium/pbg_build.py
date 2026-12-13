"""The three-model composite in Vivarium 2.0 (process-bigraph), with the
SBML models run by viva-tellurium's roadrunner process.

Hand-written here, because neither the engine nor viva-tellurium supplies
it: the time-unit conversion per model, the four coupling edges, the dose
pulse and the drug step, and chunked running to read values at set times.
"""

from pathlib import Path

import numpy as np
from process_bigraph import Composite, Process, Step, allocate_core
from process_bigraph.emitter import emitter_from_wires, gather_emitter_results
from viva_tellurium import TelluriumProcess

import spec
from edges import hill_value, on_window, step_level

FLOAT0 = {"_type": "float", "_default": 0.0}
# The composite clock counts whole ticks, 1440 a day (minutes) unless a run
# asks otherwise, so that every exchange step is an exactly representable
# number and the clock lands on the times the protocol and the saves need.
CLOCK_PER_DAY = 1440.0


class ScaledTellurium(TelluriumProcess):
    """TelluriumProcess whose interval is converted from composite time
    (days) to the model's own time unit before roadrunner sees it."""

    config_schema = {
        **TelluriumProcess.config_schema,
        "time_per_interval_unit": {"_type": "float", "_default": 1.0},
    }

    def update(self, state, interval):
        return super().update(
            state, interval * self.config["time_per_interval_unit"]
        )


class HillLevel(Step):
    """signal = basal + (hi - basal) * hill(source)."""

    config_schema = {"basal": FLOAT0, "hi": FLOAT0, "K": FLOAT0, "n": FLOAT0}

    def inputs(self):
        return {"source": "float"}

    def outputs(self):
        return {"signal": "overwrite[float]"}

    def update(self, state):
        c = self.config
        return {
            "signal": hill_value(
                state["source"], c["basal"], c["hi"], c["K"], c["n"]
            )
        }


class HillFlux(Process):
    """Adds interval * (basal + (hi - basal) * hill(source)) to the target."""

    config_schema = {
        "basal": FLOAT0,
        "hi": FLOAT0,
        "K": FLOAT0,
        "n": FLOAT0,
        "clock_per_day": FLOAT0,
    }

    def inputs(self):
        return {"source": "float"}

    def outputs(self):
        return {"target": "float"}

    def update(self, state, interval):
        c = self.config
        return {
            "target": interval
            / c["clock_per_day"]
            * hill_value(state["source"], c["basal"], c["hi"], c["K"], c["n"])
        }


class GainLevel(Step):
    """signal = offset + gain * source."""

    config_schema = {"offset": FLOAT0, "gain": FLOAT0}

    def inputs(self):
        return {"source": "float"}

    def outputs(self):
        return {"signal": "overwrite[float]"}

    def update(self, state):
        c = self.config
        return {"signal": c["offset"] + c["gain"] * state["source"]}


class GainTrack(Step):
    """Moves a shared (additive) species to gain * source by writing the
    difference, since the species store only accepts increments."""

    config_schema = {"gain": FLOAT0}

    def inputs(self):
        return {"source": "float", "current": "float"}

    def outputs(self):
        return {"target": "float"}

    def update(self, state):
        return {
            "target": self.config["gain"] * state["source"] - state["current"]
        }


class Pulse(Step):
    """signal = level on [t_start, t_end), else 0, on the composite clock."""

    config_schema = {
        "level": FLOAT0,
        "t_start": FLOAT0,
        "t_end": FLOAT0,
        "t_origin": FLOAT0,
        "clock_per_day": FLOAT0,
    }

    def inputs(self):
        return {"time": "float"}

    def outputs(self):
        return {"signal": "overwrite[float]"}

    def update(self, state):
        c = self.config
        t = state["time"] / c["clock_per_day"] + c["t_origin"]
        return {"signal": c["level"] * on_window(t, c["t_start"], c["t_end"])}


class TwoLevel(Step):
    """signal = before while t < t_step, after from t_step on."""

    config_schema = {
        "before": FLOAT0,
        "after": FLOAT0,
        "t_step": FLOAT0,
        "t_origin": FLOAT0,
        "clock_per_day": FLOAT0,
    }

    def inputs(self):
        return {"time": "float"}

    def outputs(self):
        return {"signal": "overwrite[float]"}

    def update(self, state):
        c = self.config
        t = state["time"] / c["clock_per_day"] + c["t_origin"]
        return {"signal": step_level(t, c["t_step"], c["before"], c["after"])}


def make_core():
    core = allocate_core()
    for cls in (
        ScaledTellurium,
        HillLevel,
        HillFlux,
        GainLevel,
        GainTrack,
        Pulse,
        TwoLevel,
    ):
        core.register_link(cls.__name__, cls)
    return core


def document(
    model_dir,
    h,
    *,
    exposure=1.0,
    rapa=False,
    params=None,
    t_origin=0.0,
    rtol=1e-6,
    atol=1e-9,
    emit=True,
    clock_per_day=CLOCK_PER_DAY,
):
    """The composite document. ``h`` is the exchange step in clock ticks
    (minutes by default); ``params`` maps (model, SBML parameter) to a
    value; ``t_origin`` is the day at which the clock reads zero."""
    model_dir = Path(model_dir)
    overrides = {m: dict(v) for m, v in spec.OVERRIDES.items()}
    for (model, name), value in (params or {}).items():
        overrides[model][name] = float(value)

    def sbml(name):
        return {
            "_type": "process",
            "address": "local:ScaledTellurium",
            "config": {
                "model_file": str(model_dir / f"{name}.xml"),
                "bulk_species": False,
                "coupled_species": True,
                "relative_tolerance": rtol,
                "absolute_tolerance": atol,
                "parameter_overrides": overrides[name],
                "time_per_interval_unit": spec.MODELS[name]["per_day"]
                / clock_per_day,
            },
            "interval": h,
            "inputs": {
                "species": [f"{name}_species"],
                "parameters_in": [f"{name}_drive"],
            },
            "outputs": {"species": [f"{name}_species"]},
        }

    def step(cls, config, inputs, outputs):
        return {
            "_type": "step",
            "address": f"local:{cls}",
            "config": config,
            "inputs": inputs,
            "outputs": outputs,
        }

    mtor_after = spec.DP14_MTOR_PHOS_RATE * (
        (1.0 - spec.RAPA_INTENSITY) if rapa else 1.0
    )
    state = {
        "dp14": sbml("dp14"),
        "gz06": sbml("gz06"),
        "p07": sbml("p07"),
        "damage_bridge": step(
            "HillLevel",
            dict(
                basal=spec.ALPHA_X_CONTROL,
                hi=spec.ALPHA_X_DAMAGED,
                K=spec.DAMAGE_K,
                n=spec.DAMAGE_N,
            ),
            {"source": ["dp14_species", "DNA_damage"]},
            {"signal": ["gz06_drive", "alpha_x"]},
        ),
        "p53_cdkn1a": {
            "_type": "process",
            "address": "local:HillFlux",
            "config": dict(
                basal=spec.P21_BASAL,
                hi=spec.P21_HI,
                K=spec.P21_K,
                n=spec.P21_N,
                clock_per_day=clock_per_day,
            ),
            "interval": h,
            "inputs": {"source": ["gz06_species", "x"]},
            "outputs": {"target": ["dp14_species", "CDKN1A"]},
        },
        "ros_identity": step(
            "GainTrack",
            dict(gain=spec.ROS_GAIN),
            {
                "source": ["dp14_species", "ROS"],
                "current": ["p07_species", "ROS"],
            },
            {"target": ["p07_species", "ROS"]},
        ),
        "mtor_synthesis": step(
            "GainLevel",
            dict(offset=spec.K1_OFFSET, gain=spec.K1_GAIN),
            {"source": ["dp14_species", "mTORC1_pS2448"]},
            {"signal": ["p07_drive", "k1"]},
        ),
        "irradiation_pulse": step(
            "Pulse",
            dict(
                level=float(exposure),
                t_start=spec.DOSE_WINDOW[0],
                t_end=spec.DOSE_WINDOW[1],
                t_origin=t_origin,
                clock_per_day=clock_per_day,
            ),
            {"time": ["global_time"]},
            {"signal": ["dp14_drive", "Irradiation"]},
        ),
        "rapamycin_drive": step(
            "TwoLevel",
            dict(
                before=spec.DP14_MTOR_PHOS_RATE,
                after=mtor_after,
                t_step=spec.RAPA_DAY,
                t_origin=t_origin,
                clock_per_day=clock_per_day,
            ),
            {"time": ["global_time"]},
            {"signal": ["dp14_drive", spec.DP14_MTOR_PHOS_RATE_NAME]},
        ),
    }
    # A write to a key the map store does not already hold is dropped
    # without an error, so every driven parameter is seeded here.
    state["gz06_drive"] = {"alpha_x": spec.ALPHA_X_CONTROL}
    state["dp14_drive"] = {
        "Irradiation": 0.0,
        spec.DP14_MTOR_PHOS_RATE_NAME: spec.DP14_MTOR_PHOS_RATE,
    }
    state["p07_drive"] = {"k1": spec.K1_PUBLISHED}
    if emit:
        state["emitter"] = emitter_from_wires(
            {
                "dp14": ["dp14_species"],
                "gz06": ["gz06_species"],
                "p07": ["p07_species"],
                "time": ["global_time"],
            }
        )
    return state


def run(
    model_dir,
    h,
    t_start,
    t_end,
    *,
    save_times=None,
    core=None,
    clock_per_day=CLOCK_PER_DAY,
    **kw,
):
    """Run the composite from ``t_start`` to ``t_end`` (days) at exchange
    step ``h`` (clock ticks). Returns ``(ts, {"dp14/CDKN1A": array, ...})`` at every
    exchange step, or at ``save_times`` when given. The engine exposes
    values only where a step ends, so ``clock_per_day`` and ``h`` must be
    chosen so that every save time, and every time the protocol changes,
    is a whole number of steps from the start; this is checked."""
    core = core or make_core()
    sim = Composite(
        {
            "state": document(
                model_dir,
                h,
                t_origin=t_start,
                clock_per_day=clock_per_day,
                **kw,
            )
        },
        core=core,
    )
    for edge in (spec.DOSE_WINDOW if save_times is not None else ()):
        steps = (edge - t_start) * clock_per_day / h
        assert abs(steps - round(steps)) < 1e-6, (edge, steps)
    if save_times is not None:
        steps = (np.asarray(save_times) - t_start) * clock_per_day / h
        assert np.allclose(steps, np.round(steps), atol=1e-6), steps[:4]
    sim.run(round((t_end - t_start) * clock_per_day))
    rows = gather_emitter_results(sim)[("emitter",)]
    ts = np.array([r["time"] for r in rows]) / clock_per_day + t_start
    out = {}
    for model in ("dp14", "gz06", "p07"):
        for sid in rows[0][model]:
            out[f"{model}/{sid}"] = np.array([r[model][sid] for r in rows])
    if save_times is not None:
        keep = np.isin(np.round(ts, 7), np.round(np.asarray(save_times), 7))
        ts, out = ts[keep], {k: v[keep] for k, v in out.items()}
    return ts, out, sim
