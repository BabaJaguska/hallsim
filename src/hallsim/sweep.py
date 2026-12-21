"""A parameter sweep is one batched run: every point of the sweep is a
member of the batch.

`grid` lays out the points, :meth:`hallsim.Scheduler.sweep` runs them in one
call, and :class:`SweepResult` indexes the trajectories by point. Where the
points are not parameter values but whole composite variants — handle
severities, a recoded ratio — `points_from_variants` reads the member rows
off the variants themselves.

    points = grid(ry=np.linspace(1e-3, 3e-3, 24), cyx=np.linspace(...))
    r = Scheduler().sweep(comp, points, t_span=(0.0, 50.0), macro_dt=5.0)
    r.path("marrow/y0")        # (n_points, n_time)
    r.at(ry=2e-3, cyx=...)     # the nearest point's index

A second stretch of an interrupted schedule starts from `r.final`, which
carries each point's own end state.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np


def grid(**axes: Any) -> dict[str, np.ndarray]:
    """The cartesian product of the named axes, as one row per point.

    Each value is a sequence of values for that parameter; the result maps
    the same keys to equal-length arrays over every combination, the first
    axis varying slowest. Keys are addressed as
    :meth:`Composite.with_params` addresses them.
    """
    if not axes:
        raise ValueError("grid() needs at least one axis")
    cols = [np.atleast_1d(np.asarray(v, dtype=float)) for v in axes.values()]
    for name, col in zip(axes, cols):
        if col.ndim != 1:
            raise ValueError(
                f"axis {name!r} has shape {col.shape}: an axis is a sequence "
                f"of values for one parameter."
            )
    points = np.array(list(itertools.product(*cols)), dtype=float)
    return {name: points[:, j] for j, name in enumerate(axes)}


def points_from_variants(base, variants) -> dict[str, np.ndarray]:
    """Member rows for composites that differ from `base` only in values.

    `variants` is a sequence of composites built from `base` — by
    :func:`hallsim.handles.with_handles`, by `with_params`, by any recode —
    and the result is every parameter that differs in any of them, as one
    row per variant. Use it when a point of the sweep is a setting rather
    than a parameter value; a parameter that is unchanged throughout is
    left out, so `base` supplies it once.
    """
    variants = list(variants)
    if not variants:
        raise ValueError("points_from_variants() needs at least one variant")

    ref = _scalar_params(base)
    rows = [_scalar_params(v) for v in variants]
    for n, row in enumerate(rows):
        if set(row) != set(ref):
            differs = sorted(set(ref) ^ set(row))[:3]
            raise ValueError(
                f"variant {n} does not hold the same parameters as the base "
                f"({differs}): a variant may differ in values, not in "
                f"structure."
            )
    moved = [
        k for k in ref if any(not np.allclose(row[k], ref[k]) for row in rows)
    ]
    return {k: np.array([float(row[k]) for row in rows]) for k in moved}


def _scalar_params(composite) -> dict[str, np.ndarray]:
    """Every scalar parameter of every process, keyed as `with_params` keys
    it. The tree path is the address: a field is an attribute, an imported
    model's constants a dict under ``parameters``."""
    import jax

    out = {}
    for path, leaf in jax.tree_util.tree_leaves_with_path(composite.processes):
        if np.ndim(leaf) != 0 or isinstance(leaf, (bool, np.bool_)):
            continue
        try:
            value = float(leaf)
        except (TypeError, ValueError):
            continue
        parts = []
        for k in path:
            name = getattr(k, "key", getattr(k, "name", None))
            if name is None:
                break
            parts.append(str(name))
        else:
            out[".".join(parts)] = np.asarray(value)
    return out


@dataclass(frozen=True)
class SweepResult:
    """One batched run, indexed by sweep point.

    `result` is the run itself; `points` the rows it was run at. Trajectories
    come back point-first, which is the opposite of the batched run's own
    time-first layout.
    """

    result: Any
    points: dict[str, np.ndarray]

    @property
    def n_points(self) -> int:
        return len(next(iter(self.points.values())))

    @property
    def ts(self) -> np.ndarray:
        return np.asarray(self.result.ts)

    @property
    def ok(self) -> np.ndarray:
        """Per-point success."""
        return np.atleast_1d(np.asarray(self.result.ok))

    @property
    def keys(self) -> tuple[str, ...]:
        """Store paths, in the order :attr:`ys` holds them."""
        return tuple(self.result.keys)

    @property
    def ys(self) -> np.ndarray:
        """Every state, ``(n_points, n_time, n_state)``."""
        return np.asarray(self.result.ys).transpose(1, 0, 2)

    def path(self, key: str) -> np.ndarray:
        """One store path's trajectory, ``(n_points, n_time)``."""
        return np.asarray(self.result.get(key)).T

    @property
    def final(self) -> dict[str, np.ndarray]:
        """Each point's end state, ready as the `start` of a next stretch."""
        ys = np.asarray(self.result.ys)
        return {k: ys[-1, :, j] for j, k in enumerate(self.result.keys)}

    def at(self, **values: float) -> int:
        """The index of the point nearest the named values.

        Distances are relative to each axis's own spread, so axes on
        different scales weigh the same.
        """
        unknown = set(values) - set(self.points)
        if unknown:
            raise KeyError(
                f"{sorted(unknown)} are not swept; the axes are "
                f"{sorted(self.points)}."
            )
        d = np.zeros(self.n_points)
        for k, v in values.items():
            col = self.points[k]
            spread = np.ptp(col) or (abs(float(v)) or 1.0)
            d += ((col - v) / spread) ** 2
        return int(np.argmin(d))
