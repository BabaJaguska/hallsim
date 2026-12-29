"""A port binds exactly the paths it declares."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallsim.composite import Composite, _natural_key
from hallsim.process import Port, PortRole, Process
from hallsim.scheduler import Scheduler


class Decay(Process):
    timescale: float = eqx.field(static=True, default=1.0)

    def ports_schema(self):
        return {"x": Port(role=PortRole.EVOLVED, default=1.0)}

    def derivative(self, t, state):
        return {"x": -state["x"]}


class Block(Process):
    timescale: float = eqx.field(static=True, default=1.0)

    def ports_schema(self):
        return {
            "b": Port(role=PortRole.EVOLVED, default=1.0, elements=("p", "q"))
        }

    def derivative(self, t, state):
        return {"b": -state["b"]}


def test_a_plain_port_bound_to_several_paths_is_refused():
    # Refused when the start is laid out, before anything runs.
    with pytest.raises(ValueError, match=r"d\.x binds 3 paths"):
        Composite(
            processes={"d": Decay()},
            topology={"d": {"x": ("a", "b", "c")}},
            validate=False,
            semantic_validation=False,
        )


def test_a_block_port_bound_to_the_wrong_count_is_refused():
    with pytest.raises(ValueError, match=r"k\.b declares 2 elements"):
        Composite(
            processes={"k": Block()},
            topology={"k": {"b": ("p", "q", "r")}},
            validate=False,
            semantic_validation=False,
        )


def test_a_block_port_bound_to_its_width_runs():
    comp = Composite(
        processes={"k": Block()},
        topology={"k": {"b": ("p", "q")}},
        validate=False,
        semantic_validation=False,
    )
    rhs, keys = comp.build_rhs()
    assert set(keys) == {"p", "q"}


class Rated(Process):
    """A block whose element order is not its sorted order."""

    timescale: float = eqx.field(static=True, default=1.0)
    k: jnp.ndarray = 0.5

    def ports_schema(self):
        return {
            "b": Port(
                role=PortRole.EVOLVED,
                default=1.0,
                elements=("n10", "n2", "n1"),
            ),
            "x": Port(role=PortRole.EVOLVED, default=1.0),
        }

    def derivative(self, t, state):
        return {"b": -self.k * state["b"], "x": -self.k * state["x"]}


def _rated(**kwargs):
    return Composite(
        processes={"r": Rated()},
        initial={"r/b/n10": 10.0, "r/b/n2": 2.0, "r/b/n1": 1.0, "r/x": 7.0},
        semantic_validation=False,
        **kwargs,
    )


def _order_from_wiring(comp):
    paths = {
        p for topo in comp.topology.values() for e in topo.values() for p in e
    }
    return sorted(paths, key=lambda p: (_natural_key(p), p))


def test_port_columns_reads_a_block_in_element_order():
    comp = _rated()
    cols = comp.port_columns("r", "b")
    # The flat state is natural-sorted, the block is in element order.
    assert comp.store_keys() == ["r/b/n1", "r/b/n2", "r/b/n10", "r/x"]
    np.testing.assert_array_equal(cols, [2, 1, 0])
    np.testing.assert_allclose(
        comp.initial_state_vec()[cols], [10.0, 2.0, 1.0]
    )

    result = Scheduler().run(comp, (0.0, 1.0), save_dt=0.5)
    block = result.ys[..., cols]
    assert block.shape == (result.ts.shape[0], 3)
    for j, element in enumerate(("n10", "n2", "n1")):
        np.testing.assert_allclose(block[:, j], result.get(f"r/b/{element}"))
    np.testing.assert_allclose(
        block[-1], np.array([10.0, 2.0, 1.0]) * np.exp(-0.5), rtol=1e-5
    )


def test_port_columns_of_a_plain_port_is_one_column():
    comp = _rated()
    cols = comp.port_columns("r", "x")
    assert cols.shape == (1,)
    assert comp.store_keys()[int(cols[0])] == "r/x"


def test_port_columns_names_what_exists():
    comp = _rated()
    with pytest.raises(KeyError, match=r"no process named 'q'.*\['r'\]"):
        comp.port_columns("q", "b")
    with pytest.raises(KeyError, match=r"no port 'c'.*\['b', 'x'\]"):
        comp.port_columns("r", "c")


def test_the_path_order_is_the_wirings_on_every_variant():
    comp = _rated()
    leaves, treedef = jax.tree_util.tree_flatten(comp)
    nested = Composite(
        processes={"inner": comp, "d": Decay()},
        topology={"d": {"x": "d/x"}},
        rewire={"d/x": "inner/r/x"},
        semantic_validation=False,
    )
    variants = {
        "built": comp,
        "with_params": comp.with_params({"r.k": 0.1}),
        "with_initial": comp.with_initial({"r/x": 3.0}),
        "with_member_params": comp.with_member_params(
            {"r.k": jnp.array([0.1, 0.2])}
        ),
        "member": comp.with_member_params(
            {"r.k": jnp.array([0.1, 0.2])}
        ).member(1),
        "tree round trip": jax.tree_util.tree_unflatten(treedef, leaves),
        "nested and rewired": nested,
    }
    for name, variant in variants.items():
        assert variant.store_keys() == _order_from_wiring(variant), name
        assert variant.store_paths() == set(variant.store_keys()), name
        assert list(variant.store_index()) == variant.store_keys(), name
    assert "d/x" not in nested.store_keys()


def test_store_keys_hands_back_its_own_list():
    comp = _rated()
    comp.store_keys().append("extra")
    comp.store_keys().reverse()
    assert comp.store_keys() == ["r/b/n1", "r/b/n2", "r/b/n10", "r/x"]


def test_with_initial_writes_only_the_named_paths():
    comp = _rated()
    moved = comp.with_initial({"r/b/n2": 5.0, "r/x": lambda x: 2 * x})
    assert moved.store_keys() == comp.store_keys()
    np.testing.assert_allclose(moved.initial, [1.0, 5.0, 10.0, 14.0])
    np.testing.assert_allclose(comp.initial, [1.0, 2.0, 10.0, 7.0])
    assert moved.initial.dtype == comp.initial.dtype
    assert comp.with_initial({}) is comp


def test_with_initial_makes_a_population_of_one_batched_value():
    comp = _rated().with_initial({"r/x": jnp.array([1.0, 2.0, 3.0])})
    assert comp.initial.shape == (3, 4)
    np.testing.assert_allclose(comp.initial[:, 3], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(comp.initial[:, :3], [[1.0, 2.0, 10.0]] * 3)
    again = comp.with_initial({"r/b/n1": 0.5, "r/b/n2": lambda v: v + 1})
    assert again.initial.shape == (3, 4)
    np.testing.assert_allclose(again.initial[:, 0], 0.5)
    np.testing.assert_allclose(again.initial[:, 1], 3.0)
    np.testing.assert_allclose(again.initial[:, 3], [1.0, 2.0, 3.0])


def test_with_initial_keeps_a_fractional_value_on_an_integer_start():
    class Counted(Process):
        def ports_schema(self):
            return {
                "a": Port(role=PortRole.EVOLVED, default=1),
                "b": Port(role=PortRole.EVOLVED, default=2),
            }

        def derivative(self, t, state):
            return {"a": 0 * state["a"], "b": 0 * state["b"]}

    comp = Composite({"c": Counted()}, semantic_validation=False)
    moved = comp.with_initial({"c/a": 0.5})
    np.testing.assert_allclose(moved.initial, [0.5, 2.0])


def test_with_initial_is_differentiable_in_the_value():
    comp = _rated()

    def end(x0):
        result = Scheduler().run(
            comp.with_initial({"r/x": x0}), (0.0, 1.0), save_dt=1.0
        )
        return result.get("r/x")[-1]

    np.testing.assert_allclose(jax.grad(end)(7.0), np.exp(-0.5), rtol=1e-5)


def test_a_start_built_from_defaults_matches_the_declared_one():
    """Port defaults, a per-element default, a declared value and a batched
    one land in their columns at the dtype JAX gives a float."""

    class Mixed(Process):
        def ports_schema(self):
            return {
                "b": Port(
                    role=PortRole.EVOLVED,
                    default=(3.0, 4.0),
                    elements=("p", "q"),
                ),
                "x": Port(role=PortRole.EVOLVED, default=1),
                "y": Port(role=PortRole.EVOLVED, default=jnp.asarray(6.0)),
            }

        def derivative(self, t, state):
            return {k: 0 * v for k, v in state.items()}

    comp = Composite({"m": Mixed()}, semantic_validation=False)
    assert comp.store_keys() == ["m/b/p", "m/b/q", "m/x", "m/y"]
    np.testing.assert_array_equal(comp.initial, [3.0, 4.0, 1.0, 6.0])
    assert comp.initial.dtype == jnp.asarray(1.0).dtype
    assert isinstance(comp.initial, jax.Array)

    batched = Composite(
        {"m": Mixed()},
        initial={"m/x": np.array([1.0, 2.0])},
        semantic_validation=False,
    )
    assert batched.initial.shape == (2, 4)
    np.testing.assert_array_equal(batched.initial[:, 2], [1.0, 2.0])
    np.testing.assert_array_equal(batched.initial[:, 0], [3.0, 3.0])


def test_a_start_takes_the_float_width_jax_is_set_to():
    wide = _rated()
    with jax.enable_x64(False):
        narrow = _rated()
        moved = narrow.with_initial({"r/x": 3.5})
        assert narrow.initial.dtype == jnp.asarray(1.0).dtype == jnp.float32
        assert moved.initial.dtype == jnp.float32
        np.testing.assert_allclose(moved.initial, [1.0, 2.0, 10.0, 3.5])
    assert wide.initial.dtype == jnp.float64
    assert narrow.store_keys() == wide.store_keys()
    np.testing.assert_allclose(narrow.initial, wide.initial)


def test_the_same_processes_wired_differently_keep_their_own_order():
    def wired(paths):
        return Composite(
            {"r": Rated()},
            {"r": {"b": paths, "x": "r/x"}},
            semantic_validation=False,
        )

    one = wired(("s/n1", "s/n02", "s/n2"))
    other = wired(("s/n3", "s/n1", "s/n2"))
    # Zero-padded spellings of one number tie on the number and are
    # ordered by spelling.
    assert one.store_keys() == ["r/x", "s/n1", "s/n02", "s/n2"]
    assert other.store_keys() == ["r/x", "s/n1", "s/n2", "s/n3"]
    np.testing.assert_array_equal(one.port_columns("r", "b"), [1, 2, 3])
    np.testing.assert_array_equal(other.port_columns("r", "b"), [3, 1, 2])
    for comp in (one, other):
        assert comp.store_keys() == _order_from_wiring(comp)
        assert comp.with_params({"r.k": 2.0}).store_keys() == comp.store_keys()


def test_a_start_declared_at_construction_is_differentiable():
    def end(x0):
        comp = Composite(
            {"r": Rated()}, initial={"r/x": x0}, semantic_validation=False
        )
        return Scheduler().run(comp, (0.0, 1.0), save_dt=1.0).get("r/x")[-1]

    np.testing.assert_allclose(jax.grad(end)(7.0), np.exp(-0.5), rtol=1e-5)


def test_a_shared_path_starts_from_its_writer_not_its_reader():
    class Reads(Process):
        def ports_schema(self):
            return {
                "seen": Port(role=PortRole.INPUT, default=99.0),
                "y": Port(role=PortRole.EVOLVED, default=0.0),
            }

        def derivative(self, t, state):
            return {"y": state["seen"]}

    comp = Composite(
        {"a": Reads(), "d": Decay()},
        {"a": {"seen": "d/x", "y": "a/y"}, "d": {"x": "d/x"}},
        semantic_validation=False,
    )
    assert comp.store_keys() == ["a/y", "d/x"]
    np.testing.assert_array_equal(comp.initial, [0.0, 1.0])
