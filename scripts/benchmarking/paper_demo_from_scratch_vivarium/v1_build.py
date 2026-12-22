"""The same composite on Vivarium 1.0 (vivarium-core 1.6.5).

No installable SBML process exists for this engine (vivarium-tellurium and
vivarium-biosimulators are archived repositories, not on PyPI), so the
roadrunner process is written by hand here, with the edges and the drives.

    python v1_build.py MODEL_DIR CONDITION.json OUT_DIR REPEATS MIN [MIN ...]
"""

import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import tellurium as te
from vivarium.core.engine import Engine
from vivarium.core.process import Process, Step
from vivarium.processes.clock import Clock

import spec
from edges import hill_value, on_window, step_level

CLOCK_PER_DAY = 1440.0  # the engine clock counts minutes


class RoadRunnerProcess(Process):
    defaults = {
        "model_file": "",
        "time_per_tick": 1.0,
        "overrides": {},
        "driven": {},
        "rtol": 1e-6,
        "atol": 1e-9,
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)
        p = self.parameters
        self.rr = te.loadSBMLModel(p["model_file"])
        self.rr.integrator.relative_tolerance = p["rtol"]
        self.rr.integrator.absolute_tolerance = p["atol"]
        for pid, value in p["overrides"].items():
            self.rr[pid] = float(value)
        self.ids = list(self.rr.getFloatingSpeciesIds())
        self.start = np.asarray(
            self.rr.getFloatingSpeciesConcentrations(), dtype=float
        )

    def ports_schema(self):
        return {
            "species": {
                sid: {
                    "_default": float(v),
                    "_updater": "accumulate",
                    "_emit": True,
                }
                for sid, v in zip(self.ids, self.start)
            },
            "drive": {
                pid: {"_default": float(v), "_updater": "set"}
                for pid, v in self.parameters["driven"].items()
            },
        }

    def next_update(self, timestep, states):
        rr = self.rr
        for pid, value in states["drive"].items():
            rr[pid] = float(value)
        base = np.array([states["species"][s] for s in self.ids])
        rr.model.setFloatingSpeciesConcentrations(base)
        t0 = rr.getCurrentTime()
        rr.simulate(t0, t0 + timestep * self.parameters["time_per_tick"], 2)
        after = np.asarray(rr.getFloatingSpeciesConcentrations(), dtype=float)
        return {"species": dict(zip(self.ids, (after - base).tolist()))}


class HillFlux(Process):
    defaults = {
        "source": "",
        "target": "",
        "basal": 0.0,
        "hi": 1.0,
        "K": 1.0,
        "n": 1.0,
    }

    def ports_schema(self):
        p = self.parameters
        return {
            "source": {p["source"]: {"_default": 0.0}},
            "target": {
                p["target"]: {"_default": 0.0, "_updater": "accumulate"}
            },
        }

    def next_update(self, timestep, states):
        p = self.parameters
        value = hill_value(
            states["source"][p["source"]], p["basal"], p["hi"], p["K"], p["n"]
        )
        return {"target": {p["target"]: timestep / CLOCK_PER_DAY * value}}


class Level(Step):
    """signal = f(source); f is a Hill or a line, by the parameters."""

    defaults = {
        "source": "",
        "signal": "",
        "kind": "hill",
        "basal": 0.0,
        "hi": 1.0,
        "K": 1.0,
        "n": 1.0,
        "offset": 0.0,
        "gain": 1.0,
        "initial": 0.0,
    }

    def ports_schema(self):
        p = self.parameters
        return {
            "source": {p["source"]: {"_default": 0.0}},
            "signal": {
                p["signal"]: {"_default": p["initial"], "_updater": "set"}
            },
        }

    def next_update(self, timestep, states):
        p = self.parameters
        x = states["source"][p["source"]]
        if p["kind"] == "hill":
            value = hill_value(x, p["basal"], p["hi"], p["K"], p["n"])
        else:
            value = p["offset"] + p["gain"] * x
        return {"signal": {p["signal"]: value}}


class Track(Step):
    """Moves a shared, accumulating species to gain * source."""

    defaults = {"source": "", "target": "", "gain": 1.0}

    def ports_schema(self):
        p = self.parameters
        return {
            "source": {p["source"]: {"_default": 0.0}},
            "target": {
                p["target"]: {"_default": 0.0, "_updater": "accumulate"}
            },
        }

    def next_update(self, timestep, states):
        p = self.parameters
        return {
            "target": {
                p["target"]: p["gain"] * states["source"][p["source"]]
                - states["target"][p["target"]]
            }
        }


class Protocol(Step):
    """The dose pulse and the drug step, read off the engine clock."""

    defaults = {
        "exposure": 1.0,
        "mtor_before": 0.0,
        "mtor_after": 0.0,
        "t_origin": 0.0,
    }

    def ports_schema(self):
        p = self.parameters
        return {
            "clock": {"global_time": {"_default": 0.0}},
            "drive": {
                "Irradiation": {"_default": 0.0, "_updater": "set"},
                spec.DP14_MTOR_PHOS_RATE_NAME: {
                    "_default": p["mtor_before"],
                    "_updater": "set",
                },
            },
        }

    def next_update(self, timestep, states):
        p = self.parameters
        t = states["clock"]["global_time"] / CLOCK_PER_DAY + p["t_origin"]
        return {
            "drive": {
                "Irradiation": p["exposure"] * on_window(t, *spec.DOSE_WINDOW),
                spec.DP14_MTOR_PHOS_RATE_NAME: step_level(
                    t, spec.RAPA_DAY, p["mtor_before"], p["mtor_after"]
                ),
            }
        }


def engine(
    model_dir,
    h,
    *,
    exposure=1.0,
    rapa=False,
    params=None,
    rtol=1e-6,
    atol=1e-9,
    emitter="timeseries",
):
    overrides = {m: dict(v) for m, v in spec.OVERRIDES.items()}
    for (model, name), value in (params or {}).items():
        overrides[model][name] = float(value)
    driven = {
        "dp14": {
            "Irradiation": 0.0,
            spec.DP14_MTOR_PHOS_RATE_NAME: spec.DP14_MTOR_PHOS_RATE,
        },
        "gz06": {"alpha_x": spec.ALPHA_X_CONTROL},
        "p07": {"k1": spec.K1_PUBLISHED},
    }
    processes = {"clock": Clock({"time_step": h})}
    topology = {"clock": {"global_time": ("global_time",)}}
    for name in ("dp14", "gz06", "p07"):
        processes[name] = RoadRunnerProcess(
            {
                "model_file": str(Path(model_dir) / f"{name}.xml"),
                "time_per_tick": spec.MODELS[name]["per_day"] / CLOCK_PER_DAY,
                "overrides": overrides[name],
                "driven": driven[name],
                "rtol": rtol,
                "atol": atol,
                "timestep": h,
            }
        )
        topology[name] = {
            "species": (f"{name}_species",),
            "drive": (f"{name}_drive",),
        }
    processes["p53_cdkn1a"] = HillFlux(
        {
            "source": "x",
            "target": "CDKN1A",
            "basal": spec.P21_BASAL,
            "hi": spec.P21_HI,
            "K": spec.P21_K,
            "n": spec.P21_N,
            "timestep": h,
        }
    )
    topology["p53_cdkn1a"] = {
        "source": ("gz06_species",),
        "target": ("dp14_species",),
    }
    mtor_after = spec.DP14_MTOR_PHOS_RATE * (
        (1.0 - spec.RAPA_INTENSITY) if rapa else 1.0
    )
    steps = {
        "damage_bridge": Level(
            {
                "source": "DNA_damage",
                "signal": "alpha_x",
                "kind": "hill",
                "basal": spec.ALPHA_X_CONTROL,
                "hi": spec.ALPHA_X_DAMAGED,
                "K": spec.DAMAGE_K,
                "n": spec.DAMAGE_N,
                "initial": spec.ALPHA_X_CONTROL,
            }
        ),
        "mtor_synthesis": Level(
            {
                "source": "mTORC1_pS2448",
                "signal": "k1",
                "kind": "line",
                "offset": spec.K1_OFFSET,
                "gain": spec.K1_GAIN,
                "initial": spec.K1_PUBLISHED,
            }
        ),
        "ros_identity": Track(
            {"source": "ROS", "target": "ROS", "gain": spec.ROS_GAIN}
        ),
        "protocol": Protocol(
            {
                "exposure": float(exposure),
                "mtor_before": spec.DP14_MTOR_PHOS_RATE,
                "mtor_after": mtor_after,
            }
        ),
    }
    topology.update(
        {
            "damage_bridge": {
                "source": ("dp14_species",),
                "signal": ("gz06_drive",),
            },
            "mtor_synthesis": {
                "source": ("dp14_species",),
                "signal": ("p07_drive",),
            },
            "ros_identity": {
                "source": ("dp14_species",),
                "target": ("p07_species",),
            },
            "protocol": {"clock": (), "drive": ("dp14_drive",)},
        }
    )
    # A species that an edge also declares took the edge's default of 0.0
    # with no warning, so the models' declared starts are set explicitly.
    initial = {
        f"{name}_species": dict(
            zip(processes[name].ids, processes[name].start.tolist())
        )
        for name in ("dp14", "gz06", "p07")
    }
    return Engine(
        processes=processes,
        steps=steps,
        topology=topology,
        flow={name: [] for name in steps},
        emitter=emitter,
        initial_state=initial,
        progress_bar=False,
        display_info=False,
    )


def power():
    out = subprocess.run(
        ["pmset", "-g", "batt"], capture_output=True, text=True
    ).stdout
    return out.splitlines()[0].strip() if out else "unknown"


def main(model_dir, condition, out_dir, repeats, minutes):
    cond = json.loads(Path(condition).read_text(encoding="utf-8"))
    params = {tuple(k.split(".", 1)): v for k, v in cond["params"].items()}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print("power at start:", power(), flush=True)
    for m in minutes:
        walls, builds = [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            eng = engine(
                model_dir,
                m,
                exposure=cond["exposure"],
                rapa=cond["rapa"],
                params=params,
            )
            builds.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            eng.update(14.0 * CLOCK_PER_DAY)
            walls.append(time.perf_counter() - t0)
        series = eng.emitter.get_timeseries()
        ts = np.array(series["time"]) / CLOCK_PER_DAY
        every = max(1, int(round(6.0 / m)))
        names, cols = [], []
        for model in ("dp14", "gz06", "p07"):
            for sid, values in series[f"{model}_species"].items():
                names.append(f"{model}/{sid}")
                cols.append(np.array(values)[::every])
        np.savez(
            out_dir / f"step_{m:g}min_v1.npz",
            ts=ts[::every],
            names=np.array(names),
            ys=np.array(cols).T,
        )
        row = dict(
            step_min=m,
            ticks=len(ts) - 1,
            repeats=repeats,
            run_s=statistics.median(walls),
            build_s=statistics.median(builds),
        )
        rows.append(row)
        print(row, flush=True)
    print("power at end:", power(), flush=True)
    with open(
        out_dir / "timings_v1.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]), [float(x) for x in a[5:]])
