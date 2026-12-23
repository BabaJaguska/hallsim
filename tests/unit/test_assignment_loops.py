"""A loop closed through a derivative is not an algebraic cycle, and a steady
state carries its algebraic values."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from hallsim.calibration import CalibrationProblem, Condition, FitParam
from hallsim.composite import Composite
from hallsim.gene_reporters import Readout
from hallsim.process import Port, PortRole, Process
from hallsim.scheduler import Scheduler
from hallsim.steady_state import steady_state


class Meal(Process):
    """Glucose under a secretion that scales with capacity and glucose."""

    supply: float = 6.0

    def ports_schema(self):
        return {
            "g": Port(role=PortRole.EVOLVED, default=5.0),
            "cap": Port(role=PortRole.INPUT, default=1.0),
            "sec": Port(role=PortRole.ASSIGNED, default=0.0),
        }

    def assign(self, t, state):
        return {"sec": state["cap"] * state["g"]}

    def derivative(self, t, state):
        return {"g": self.supply - state["sec"]}


class Capacity(Process):
    """Log capacity adapts to secretion; capacity is read off it."""

    def ports_schema(self):
        return {
            "logc": Port(role=PortRole.EVOLVED, default=0.0),
            "sec": Port(role=PortRole.INPUT, default=0.0),
            "cap": Port(role=PortRole.ASSIGNED, default=1.0),
        }

    def assign(self, t, state):
        return {"cap": jnp.exp(state["logc"])}

    def derivative(self, t, state):
        return {"logc": 0.1 * (state["sec"] - 3.0) - state["logc"]}


class Circular(Capacity):
    """Capacity computed from secretion directly: a real cycle."""

    def assign(self, t, state):
        return {"cap": jnp.exp(state["logc"]) + state["sec"]}


class Iterating(Capacity):
    """Reads its state by iteration, so nothing can be ruled out."""

    def assign(self, t, state):
        return {"cap": jnp.exp(dict(state.items())["logc"])}


def _loop(slow, order=("meal", "slow"), supply=6.0):
    procs = {"meal": Meal(supply=supply), "slow": slow}
    topo = {
        "meal": {"g": "g", "cap": "cap", "sec": "sec"},
        "slow": {"logc": "logc", "sec": "sec", "cap": "cap"},
    }
    return Composite(
        processes={k: procs[k] for k in order},
        topology=topo,
        semantic_validation=False,
    )


def test_assignment_reads_leaves_out_what_only_the_derivative_reads():
    assert Capacity().assignment_reads() == {"logc"}
    assert Capacity().port_dependencies()["cap"] == {"logc"}
    assert Iterating().assignment_reads() == {"logc", "sec", "cap"}


@pytest.mark.parametrize(
    "take",
    [
        dict,
        lambda s: s.copy(),
        lambda s: s | {},
        lambda s: {} | s,
        lambda s: {**s},
    ],
)
def test_taking_the_whole_state_counts_as_reading_every_port(take):
    class Whole(Capacity):
        def assign(self, t, state):
            return {"cap": jnp.exp(take(state)["logc"])}

    assert Whole().assignment_reads() == {"logc", "sec", "cap"}


@pytest.mark.parametrize("order", [("meal", "slow"), ("slow", "meal")])
def test_a_loop_through_a_derivative_composes_and_runs(order):
    comp = _loop(Capacity(), order)
    rhs, keys = comp.build_rhs()
    at = {k: i for i, k in enumerate(keys)}
    y = jnp.zeros(len(keys)).at[at["g"]].set(5.0).at[at["logc"]].set(0.2)
    dy = rhs(0.0, y)
    sec = 5.0 * np.exp(0.2)
    assert float(dy[at["g"]]) == pytest.approx(6.0 - sec)
    assert float(dy[at["logc"]]) == pytest.approx(0.1 * (sec - 3.0) - 0.2)

    end = Scheduler().run(comp, t_span=(0.0, 60.0), macro_dt=60.0).ys[-1]
    np.testing.assert_allclose(end, steady_state(comp), rtol=1e-4)


@pytest.mark.parametrize("slow", [Circular(), Iterating()])
def test_a_cycle_that_cannot_be_ruled_out_is_refused_by_name(slow):
    with pytest.raises(ValueError, match="Algebraic cycle.*meal.*slow"):
        _loop(slow).build_rhs()


def test_steady_state_carries_assigned_values_and_their_gradient():
    from hallsim.steady_state import conservation_laws

    comp = _loop(Capacity())
    keys = comp.store_keys()
    laws = conservation_laws(comp, comp.initial_state_vec())
    # At rest: sec = supply, logc = 0.1 (supply - 3), cap = exp(logc).
    y = dict(zip(keys, np.asarray(steady_state(comp))))
    assert y["sec"] == pytest.approx(6.0)
    assert y["cap"] == pytest.approx(np.exp(0.3))

    def rest(supply):
        return steady_state(_loop(Capacity(), supply=supply), laws=laws)

    slope = dict(zip(keys, np.asarray(jax.jacfwd(rest)(6.0))))
    assert slope["sec"] == pytest.approx(1.0)
    assert slope["cap"] == pytest.approx(0.1 * np.exp(0.3))


def test_an_equilibrated_reference_reads_an_assigned_path():
    """The baseline an arm is divided by is the assigned value at rest, not
    the port's default."""
    problem = CalibrationProblem(
        composite=_loop(Capacity()),
        readouts=[Readout(path="sec", key="SEC", sign=+1)],
        conditions={
            "ctrl": Condition("ctrl", {}),
            "arm": Condition("arm", {}),
        },
        data={"arm_vs_ctrl": pd.Series({"SEC": 0.0})},
        arms={"arm_vs_ctrl": "arm"},
        params={"supply": FitParam(process_name="meal", field="supply")},
        fit_arms=["arm_vs_ctrl"],
        equilibrate=True,
        equilibration_condition="ctrl",
        t_end=10.0,
        macro_dt=5.0,
    )
    init = {"supply": jnp.asarray(6.0)}
    problem.warm_up(init)
    procs = problem._substitute(problem.composite.processes, init)
    _, reference = problem._equilibrate(procs)
    assert float(np.ravel(reference)[0]) == pytest.approx(6.0)
