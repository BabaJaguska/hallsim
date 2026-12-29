"""A block port's element-to-element dependencies: the pattern they give,
and the stiffness bound formed from it."""

import logging

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallsim import stiffness
from hallsim.composite import Composite
from hallsim.process import Port, PortRole, Process
from hallsim.structure import (
    JacobianPatternTooLarge,
    StructureError,
    check_pattern,
    jacobian_entries,
    jacobian_pattern,
)


def _neighbours(side):
    """Each face-sharing pair of a ``side``-cubed lattice, both ways."""
    grid = np.arange(side**3).reshape(side, side, side)
    here, there = [], []
    for axis in range(3):
        lo = np.take(grid, np.arange(side - 1), axis=axis).ravel()
        hi = np.take(grid, np.arange(1, side), axis=axis).ravel()
        here += [lo, hi]
        there += [hi, lo]
    return np.concatenate(here), np.concatenate(there)


class Tissue(Process):
    """Two fields a cell, diffusion on one, and a bath every cell feeds."""

    side: int = eqx.field(static=True, default=3)
    declared: str = eqx.field(static=True, default="full")
    g: jnp.ndarray = 0.05
    k: jnp.ndarray = 0.2

    def ports_schema(self):
        cells = tuple(str(i) for i in range(self.side**3))
        return {
            "V": Port(role=PortRole.EVOLVED, default=1.0, elements=cells),
            "n": Port(role=PortRole.EVOLVED, default=0.5, elements=cells),
            "bath": Port(role=PortRole.EVOLVED, default=5.0),
        }

    def derivative(self, t, state):
        V, n, bath = state["V"], state["n"], state["bath"]
        here, there = _neighbours(self.side)
        flux = jnp.zeros_like(V).at[here].add(self.g * (V[there] - V[here]))
        return {
            "V": flux - self.k * V * n + 0.01 * bath,
            "n": self.k * (V - n),
            "bath": 1e-3 * (jnp.sum(n) - bath),
        }

    def element_dependencies(self):
        if self.declared == "none":
            return {}
        cells = np.arange(self.side**3)
        same = (cells, cells)
        here, there = _neighbours(self.side)
        own = same
        if self.declared != "no neighbours":
            own = (
                np.concatenate([cells, here]),
                np.concatenate([cells, there]),
            )
        return {
            ("V", "V"): own,
            ("V", "n"): same,
            ("n", "V"): same,
            ("n", "n"): same,
        }


def _tissue(side, declared="full"):
    return Composite(
        {"t": Tissue(side=side, declared=declared)}, semantic_validation=False
    )


def _dense_bound(comp):
    rhs, _ = comp.build_rhs()
    jac = np.asarray(jax.jacfwd(lambda y: rhs(0.0, y))(comp.initial))
    diag = np.diag(jac)
    return float(np.max(np.abs(jac).sum(axis=1) - np.abs(diag) - diag))


def _bound(comp):
    rhs, _ = comp.build_rhs()
    idxs = np.asarray(comp.evolved_indices())
    return stiffness._gershgorin_abscissa(comp, rhs, comp.initial, idxs, 0.0)


def test_declared_elements_give_the_derivatives_own_pattern():
    comp = _tissue(3)
    rhs, keys = comp.build_rhs()
    pattern = jacobian_pattern(comp)
    jac = check_pattern(lambda y: rhs(0.0, y), comp.initial, pattern, keys)
    held = set(zip(pattern.rows.tolist(), pattern.cols.tolist()))
    nonzero = set(zip(*(a.tolist() for a in np.nonzero(np.asarray(jac)))))
    assert nonzero <= held
    undeclared = jacobian_pattern(_tissue(3, "none"))
    assert held < set(zip(undeclared.rows.tolist(), undeclared.cols.tolist()))
    # A pair left out stays every element against every element.
    assert undeclared.nnz == (2 * 27 + 1) ** 2
    assert pattern.nnz < undeclared.nnz / 9


def test_entries_come_once_and_uncoloured():
    rows, cols = jacobian_entries(_tissue(3))
    pairs = np.stack([rows, cols], axis=1)
    assert len(np.unique(pairs, axis=0)) == len(pairs)


def test_a_declared_pair_must_be_a_dependency_and_in_range():
    class Stray(Tissue):
        def element_dependencies(self):
            return {("V", "missing"): (np.arange(2), np.arange(2))}

    class Outside(Tissue):
        def element_dependencies(self):
            return {("V", "n"): (np.array([0]), np.array([10**6]))}

    class Ragged(Tissue):
        def element_dependencies(self):
            return {("V", "n"): (np.arange(3), np.arange(2))}

    for cls, message in (
        (Stray, "does not list as a dependency"),
        (Outside, "outside its ports"),
        (Ragged, "3 rows with 2 columns"),
    ):
        comp = Composite({"t": cls(side=3)}, semantic_validation=False)
        with pytest.raises(StructureError, match=message):
            jacobian_entries(comp)


@pytest.mark.parametrize("side", [3, 5])
def test_the_bound_from_declared_elements_is_the_dense_one(side):
    # At side 5 the bath's row holds 125 entries and is read by a reverse
    # pass; at side 3 it shares the forward passes.
    comp = _tissue(side)
    np.testing.assert_allclose(_bound(comp), _dense_bound(comp), rtol=1e-10)
    np.testing.assert_allclose(
        _bound(_tissue(side, "none")), _dense_bound(comp), rtol=1e-10
    )


def test_the_bound_takes_passes_by_colour_not_by_state(monkeypatch):
    passes = []
    concrete = stiffness._concrete

    def recording(value):
        out = concrete(value)
        passes.append(out.shape[0])
        return out

    monkeypatch.setattr(stiffness, "_concrete", recording)
    _bound(_tissue(5))
    declared = sum(passes)
    passes.clear()
    _bound(_tissue(5, "none"))
    assert declared <= stiffness.GERSHGORIN_MAX_COLOURS + 1
    assert sum(passes) >= 2 * 125 + 1 > declared


def test_a_declaration_that_misses_an_entry_is_reported_and_not_used(caplog):
    comp = _tissue(5, "no neighbours")
    with caplog.at_level(logging.WARNING, logger="hallsim.stiffness"):
        bound = _bound(comp)
    assert "disagrees with the derivative" in caplog.text
    assert "t/V/" in caplog.text
    np.testing.assert_allclose(bound, _dense_bound(comp), rtol=1e-10)


def test_a_group_of_some_processes_reads_only_its_own_entries():
    class Reader(Process):
        def ports_schema(self):
            return {
                "x": Port(role=PortRole.EVOLVED, default=1.0),
                "bath": Port(role=PortRole.INPUT, default=0.0),
            }

        def derivative(self, t, state):
            return {"x": state["bath"] - 3.0 * state["x"]}

    comp = Composite(
        {"t": Tissue(side=3), "r": Reader()},
        {"r": {"x": "r/x", "bath": "t/bath"}},
        semantic_validation=False,
    )
    rhs, _ = comp.build_rhs(["t"])
    idxs = np.asarray(comp.evolved_indices(["t"]))
    bound = stiffness._gershgorin_abscissa(comp, rhs, comp.initial, idxs, 0.0)
    np.testing.assert_allclose(bound, _dense_bound(_tissue(3)), rtol=1e-10)


class AssignedChain(Process):
    width: int = eqx.field(static=True, default=100)

    def ports_schema(self):
        elements = tuple(map(str, range(self.width)))
        return {
            p: Port(role=role, default=1.0, elements=elements)
            for p, role in (
                ("x", PortRole.EVOLVED),
                ("z", PortRole.ASSIGNED),
                ("w", PortRole.ASSIGNED),
            )
        }

    def assign(self, t, state):
        return {"z": jnp.roll(state["x"], 1), "w": jnp.roll(state["x"], 2)}

    def derivative(self, t, state):
        return {"x": -state["w"]}

    def port_dependencies(self):
        return {"x": {"w"}, "w": {"z"}, "z": {"x"}}

    def element_dependencies(self):
        cells = np.arange(self.width)
        previous = (cells - 1) % self.width
        return {
            ("x", "w"): (cells, cells),
            ("w", "z"): (cells, previous),
            ("z", "x"): (cells, previous),
        }


def test_assigned_chains_preserve_element_positions():
    comp = Composite({"p": AssignedChain()}, semantic_validation=False)
    columns = np.asarray(comp.port_columns("p", "x"))
    rows, cols = jacobian_entries(comp)
    assert set(zip(rows, cols)) == set(zip(columns, np.roll(columns, 2)))
    rhs, keys = comp.build_rhs()
    pattern = jacobian_pattern(comp)
    assert pattern.nnz == 100
    jac = check_pattern(lambda y: rhs(0.0, y), comp.initial, pattern, keys)
    np.testing.assert_allclose(
        jac, jax.jacfwd(lambda y: rhs(0.0, y))(comp.initial)
    )
    np.testing.assert_allclose(_bound(comp), _dense_bound(comp))


@pytest.mark.parametrize("port_pair", [("x", "w"), ("z", "x")])
@pytest.mark.parametrize("index", [0.9, np.nan, np.inf, "0", True])
def test_element_positions_reject_non_integer_values(port_pair, index):
    class Invalid(AssignedChain):
        def element_dependencies(self):
            pairs = super().element_dependencies()
            pairs[port_pair] = ([index], [0])
            return pairs

    comp = Composite({"p": Invalid()}, semantic_validation=False)
    with pytest.raises(StructureError, match="integer element positions"):
        jacobian_entries(comp)


def test_assignment_expansion_obeys_the_allocation_budget(monkeypatch):
    class SharedPool(AssignedChain):
        def ports_schema(self):
            schema = super().ports_schema()
            schema.pop("w")
            schema["z"] = Port(role=PortRole.ASSIGNED, default=0.0)
            return schema

        def assign(self, t, state):
            return {"z": jnp.sum(state["x"])}

        def derivative(self, t, state):
            return {"x": -state["x"] - state["z"]}

        def port_dependencies(self):
            return {"x": {"x", "z"}, "z": {"x"}}

        def element_dependencies(self):
            cells = np.arange(self.width)
            return {("x", "x"): (cells, cells)}

    comp = Composite({"p": SharedPool(width=20)}, semantic_validation=False)
    # Local declarations total 60 entries, but substitution gives 400.
    with pytest.raises(JacobianPatternTooLarge):
        jacobian_entries(comp, max_entries=100)
    monkeypatch.setattr(stiffness, "GERSHGORIN_MAX_ENTRIES", 100)
    np.testing.assert_allclose(_bound(comp), _dense_bound(comp))


def test_dense_pairs_are_rejected_before_allocation(monkeypatch):
    class Dense(Process):
        def ports_schema(self):
            return {
                "x": Port(
                    role=PortRole.EVOLVED,
                    default=1.0,
                    elements=tuple(map(str, range(100))),
                )
            }

        def derivative(self, t, state):
            return {"x": -state["x"]}

    comp = Composite({"p": Dense()}, semantic_validation=False)

    def oversized(*args, **kwargs):
        pytest.fail("oversized dense pair was allocated")

    monkeypatch.setattr(np, "repeat", oversized)
    with pytest.raises(JacobianPatternTooLarge):
        jacobian_entries(comp, max_entries=10)
