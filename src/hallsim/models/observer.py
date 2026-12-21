"""Algebraic readouts over several store paths.

    SumObserver:   total = Σ parts
    ShareObserver: share = Σ numerator / Σ parts

A readout that spans species — the aggregates a model keeps as three
pools, a family of conjugates, a bound and a free form — becomes one path
that a reporter, a figure or a coupling edge can read like any species.
A *share* is the other half of that: what a measurement usually reports is
one pool's fraction of a total, not either count, and the fraction is the
quantity a fit should be scored on. The output is ASSIGNED: algebraic,
materialised at every save point, never integrated. Reading a species
lifts the import-time freeze on it, so a model's terminal products count
here even when nothing else reads them.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import sympy

from hallsim.process import Port, PortRole, Process


class SumObserver(Process):
    """``total`` = the sum over the ``parts`` block; ``elements`` names the
    parts, and the topology binds one store path to each."""

    description = "Sum of several store paths as one algebraic path."

    timescale: float | None = eqx.field(static=True, default=None)
    elements: tuple = eqx.field(static=True, default=())
    units: str = eqx.field(static=True, default="")
    what: str = eqx.field(static=True, default="")

    def ports_schema(self):
        return {
            "parts": Port(
                role=PortRole.INPUT,
                default=0.0,
                units=self.units,
                elements=tuple(self.elements),
                description=f"Summands of {self.what or 'the total'}",
            ),
            "total": Port(
                role=PortRole.ASSIGNED,
                default=0.0,
                units=self.units,
                description=self.what or "Sum of the parts",
            ),
        }

    def assign(self, t, state):
        return {"total": state["parts"].sum(axis=-1)}

    def assignment_rules(self):
        """``total = parts_0 + parts_1 + ...``, one symbol per element of the
        block, which the SBML exporter binds to the block's paths in order."""
        terms = [sympy.Symbol(f"parts_{i}") for i in range(len(self.elements))]
        return (("total", sympy.Add(*terms) if terms else sympy.Integer(0)),)

    def derivative(self, t, state):
        return {}


class ShareObserver(Process):
    """``share`` = the ``numerator`` elements' sum over the ``parts`` sum.

    ``elements`` names the parts and the topology binds one store path to
    each; ``numerator`` names the subset on top. A total of zero gives a
    share of zero rather than a division, so an empty compartment stays
    differentiable.
    """

    description = "One group's share of a total, as one algebraic path."

    timescale: float | None = eqx.field(static=True, default=None)
    elements: tuple = eqx.field(static=True, default=())
    numerator: tuple = eqx.field(static=True, default=())
    units: str = eqx.field(static=True, default="dimensionless")
    what: str = eqx.field(static=True, default="")

    def __check_init__(self):
        missing = set(self.numerator) - set(self.elements)
        if missing:
            raise ValueError(
                f"numerator names {sorted(missing)}, which are not among "
                f"the parts {list(self.elements)}: a share is taken over "
                "paths this observer reads."
            )
        if not self.numerator:
            raise ValueError(
                "numerator is empty: name the parts whose share this is."
            )

    @property
    def _rows(self) -> tuple[int, ...]:
        return tuple(self.elements.index(e) for e in self.numerator)

    def ports_schema(self):
        return {
            "parts": Port(
                role=PortRole.INPUT,
                default=0.0,
                units=self.units,
                elements=tuple(self.elements),
                description=f"Parts of {self.what or 'the total'}",
            ),
            "share": Port(
                role=PortRole.ASSIGNED,
                default=0.0,
                units="dimensionless",
                description=self.what or "Share of the total",
            ),
        }

    def assign(self, t, state):
        parts = state["parts"]
        total = parts.sum(axis=-1)
        top = parts[..., list(self._rows)].sum(axis=-1)
        safe = jnp.where(total == 0, 1.0, total)
        return {"share": jnp.where(total == 0, 0.0, top / safe)}

    def assignment_rules(self):
        """``share = (parts_i + ...) / (parts_0 + ...)``, one symbol per
        element, which the SBML exporter binds to the block's paths in
        order. The zero-total case is not expressible in SBML and is left
        to the solver there."""
        terms = [sympy.Symbol(f"parts_{i}") for i in range(len(self.elements))]
        if not terms:
            return (("share", sympy.Integer(0)),)
        top = sympy.Add(*[terms[i] for i in self._rows])
        return (("share", top / sympy.Add(*terms)),)

    def derivative(self, t, state):
        return {}
