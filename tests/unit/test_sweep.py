"""A parameter sweep is one batched run, one member per point."""

import equinox as eqx
import numpy as np
import pytest

from hallsim.composite import Composite
from hallsim.process import Port, PortRole, Process
from hallsim.scheduler import Scheduler
from hallsim.sweep import grid, points_from_variants


class Decay(Process):
    rate: float = 0.5
    timescale: float = eqx.field(static=True, default=1.0)

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

    def derivative(self, t, state):
        return {"x": -self.rate * state["x"]}


def _composite():
    return Composite(
        processes={"d": Decay()},
        topology={"d": {"x": "d/x"}},
        validate=False,
        semantic_validation=False,
    )


RUN = dict(t_span=(0.0, 4.0), macro_dt=4.0, save_dt=1.0)


def test_a_sweep_reproduces_a_loop_over_the_same_parameter_values():
    comp, sched = _composite(), Scheduler()
    rates = np.linspace(0.2, 1.0, 5)
    swept = sched.sweep(comp, {"d.rate": rates}, **RUN)
    loop = np.stack(
        [
            np.asarray(
                sched.run(comp.with_params({"d.rate": float(r)}), **RUN).get(
                    "d/x"
                )
            )
            for r in rates
        ]
    )
    assert swept.n_points == 5
    assert bool(swept.ok.all())
    assert swept.path("d/x").shape == loop.shape
    np.testing.assert_allclose(swept.path("d/x"), loop, rtol=1e-9, atol=1e-11)


def test_a_grid_is_the_product_with_the_first_axis_slowest():
    points = grid(a=[1.0, 2.0, 3.0], b=[10.0, 20.0])
    np.testing.assert_array_equal(points["a"], [1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(points["b"], [10, 20, 10, 20, 10, 20])


def test_a_second_stretch_starts_from_each_point_s_own_end_state():
    comp, sched = _composite(), Scheduler()
    rates = np.array([0.2, 0.7])
    first = sched.sweep(comp, {"d.rate": rates}, **RUN)
    second = sched.sweep(comp, {"d.rate": rates}, start=first.final, **RUN)
    np.testing.assert_allclose(
        second.path("d/x")[:, 0], first.path("d/x")[:, -1], rtol=1e-12
    )
    # continuing is the same as one long run at the same rates
    whole = sched.sweep(
        comp, {"d.rate": rates}, t_span=(0.0, 8.0), macro_dt=4.0, save_dt=1.0
    )
    np.testing.assert_allclose(
        second.path("d/x")[:, -1],
        whole.path("d/x")[:, -1],
        rtol=1e-6,
        atol=1e-9,
    )


def test_every_swept_parameter_needs_one_value_per_point():
    with pytest.raises(ValueError, match="one value per point"):
        Scheduler().sweep(
            _composite(), {"d.rate": [0.2, 0.5], "d.timescale": [1.0]}, **RUN
        )


def test_a_sweep_needs_a_swept_parameter():
    with pytest.raises(ValueError, match="at least one swept parameter"):
        Scheduler().sweep(_composite(), {}, **RUN)


def test_variants_contribute_only_the_values_that_moved():
    base = _composite()
    points = points_from_variants(
        base,
        [
            base,
            base.with_params({"d.rate": 0.9}),
            base.with_params({"d.rate": 1.4}),
        ],
    )
    assert set(points) == {"d.rate"}
    np.testing.assert_allclose(points["d.rate"], [0.5, 0.9, 1.4])


def test_a_point_is_found_by_its_values():
    comp = _composite()
    points = grid(**{"d.rate": [0.2, 0.6, 1.0]})
    swept = Scheduler().sweep(comp, points, **RUN)
    assert swept.at(**{"d.rate": 0.55}) == 1
    with pytest.raises(KeyError, match="not swept"):
        swept.at(nonsense=1.0)
