"""Fisher-information identifiability analysis for a ``CalibrationProblem``.

Because hallsim composites are differentiable end-to-end, the local
identifiability of a fit is one Jacobian away: the sensitivity of every
reporter prediction to every fitted parameter. The matrix is the one
sloppy-model analysis reads (Gutenkunst et al. 2007): its stiff
eigenvectors are the parameter combinations the data determine. It is a
local analysis at one parameter point, where an ensemble method such as the
MOTA analysis in Dalle Pezze 2014 reads the same question off many fits.

For each fitted parameter it reports one of:

* **structural** — the parameter moves no reporter (its Jacobian column is
  ~0). No data of this kind can ever constrain it; a parameter with no
  downstream observable (e.g. a ROS rate when nothing reads ROS) lands here.
* **practical** — the parameter is confounded with another (|correlation|
  near 1) or lies in a sloppy near-null eigenmode of the Fisher information,
  so only some combination of parameters is determined, not it alone.
* **identifiable** — determined by the data, with a finite log-space
  uncertainty (reported in decades).

An infinite uncertainty is a statement about the measurements alone, in the
linear approximation at this parameter point. A clamp or a prior can still
hold such a parameter; that information does not come from the data.

Uncertainties need a noise scale: declared through ``sigma``, or estimated
from the fit's residuals when they leave degrees of freedom to do it. With
neither, the report is *uncalibrated*: it says which parameters the data
determine and gives no uncertainty for them (verdict **determined**).

The recommended action is to fix the non-identifiable
parameters at their literature values and refit only the identifiable set.

Sensitivities are taken in ``log10`` parameter space (matching the loss's
log-normal prior and the optimizer's log treatment), so a rate constant and
an O(1) coefficient are compared on equal footing. Run under
``jax_enable_x64`` — the Fisher spectrum spans many orders of magnitude and
the eigendecomposition needs float64 to resolve the sloppy tail.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np

#: A singular direction is seen when its singular value exceeds this fraction
#: of the largest: the cut on how weakly a combination may move the readouts.
_SEEN_RCOND = 1e-8
#: A parameter is undetermined when its squared projection onto the unseen
#: directions exceeds this (a norm of about 1e-6). It absorbs rounding in the
#: orthonormal basis and is no judgement of biological identifiability.
_UNSEEN_PROJECTION_TOL = 1e-12


def _measured(problem):
    """``(keys, mask, data, weight)`` over the fit arms, in the row order of
    :func:`sensitivity_jacobian`. ``mask`` marks, among every readout and
    timepoint, the entries the loss reads; the other three hold only those:
    the readout key, the value and the relative precision of each."""
    keys, data, weight = [], [], []
    for arm in problem.fit_arms:
        d, w = (np.asarray(x, dtype=float) for x in problem.observed(arm))
        names = np.array([r.key for r in problem.readouts], dtype=object)
        shape = (-1,) + (1,) * (d.ndim - 1)
        keys.append(np.broadcast_to(names.reshape(shape), d.shape).ravel())
        data.append(d.ravel())
        weight.append(np.broadcast_to(w, d.shape).ravel())
    keys, data, weight = map(np.concatenate, (keys, data, weight))
    mask = np.isfinite(data) & (weight > 0)
    return keys[mask], mask, data[mask], weight[mask]


def _whiten(jac: np.ndarray, problem, sigma) -> np.ndarray:
    """``jac`` with each row in units of its measurement's noise. ``sigma``
    is as in :func:`identifiability_report`; ``None`` applies the problem's
    relative weights alone."""
    if sigma is None or np.ndim(sigma) == 0 and not isinstance(sigma, Mapping):
        scale = 1.0 if sigma is None else float(sigma)
        if not (np.isfinite(scale) and scale > 0):
            raise ValueError(f"sigma must be positive and finite, got {sigma}")
        weight = _measured(problem)[3]
        return jac * np.sqrt(weight)[:, None] / scale
    if isinstance(sigma, Mapping):
        keys = _measured(problem)[0]
        missing = sorted(set(keys) - set(sigma))
        if missing:
            raise KeyError(f"sigma gives no noise scale for {missing}")
        sd = np.array([float(sigma[k]) for k in keys])
        if not np.all(np.isfinite(sd) & (sd > 0)):
            raise ValueError("every sigma must be positive and finite")
        return jac / sd[:, None]
    cov = np.asarray(sigma, dtype=float)
    if cov.shape != (len(jac), len(jac)):
        raise ValueError(
            f"a measurement covariance must be {len(jac)} x {len(jac)}, one "
            f"row per measured value, got shape {cov.shape}"
        )
    if not np.allclose(cov, cov.T):
        raise ValueError("a measurement covariance must be symmetric")
    return np.linalg.solve(np.linalg.cholesky(cov), jac)


def loss_weighs_like(problem, sigma) -> bool:
    """Whether the problem's loss weighs its measurements as ``sigma`` says
    they deserve, up to one common factor. Raises where ``sigma`` does not
    fit the measurements."""
    weight = _measured(problem)[3]
    if np.ndim(sigma) == 0:
        rows = _whiten(np.ones((len(weight), 1)), problem, sigma)[:, 0]
        precision = rows**2
    else:
        rows = _whiten(np.eye(len(weight)), problem, sigma)
        full = rows.T @ rows
        precision = np.diag(full)
        if not np.allclose(full, np.diag(precision), atol=1e-6 * full.max()):
            return False
    ratio = precision / weight
    return bool(np.allclose(ratio, ratio[0]))


def _sigma_text(sigma) -> str:
    if isinstance(sigma, Mapping):
        each = ", ".join(f"{k} {v:.3g}" for k, v in sigma.items())
        return f"σ per readout: {each}"
    if np.ndim(sigma):
        return "σ from a measurement covariance"
    return f"σ = {sigma:.3g} in reporter units"


def _require_nonempty(jac: np.ndarray, names: list[str]) -> None:
    if jac.ndim != 2 or jac.shape[1] != len(names):
        raise ValueError(
            f"the Jacobian must be (measurements, {len(names)}), got shape "
            f"{jac.shape}"
        )
    if 0 in jac.shape:
        raise ValueError(
            f"identifiability needs at least one measurement and one "
            f"parameter, got {jac.shape[0]} and {jac.shape[1]}"
        )


def _prediction_fn(problem, base_params: dict, names: list[str]):
    """Map a log10-parameter vector (in ``names`` order) to the concatenated
    reporter predictions over every fit arm — the residual vector the loss
    squares, built from the same :meth:`CalibrationProblem.predicted`."""
    arms = list(problem.fit_arms)
    qts = {a: jnp.asarray(sorted(problem.data[a]), dtype=float) for a in arms}

    def preds(theta_log):
        p = dict(base_params)
        for i, n in enumerate(names):
            p[n] = 10.0 ** theta_log[i]
        return jnp.concatenate(
            [problem.predicted(p, a, qts[a]).reshape(-1) for a in arms]
        )

    return preds


def sensitivity_jacobian(problem, params: dict | None = None):
    """Jacobian ``∂(reporter predictions)/∂(log10 params)`` at ``params``
    (default: the problem's initial params), plus the parameter-name order.

    Shape ``(n_measured, n_params)``: one row per value the loss reads, over
    fit arms, then readouts, then timepoints. A readout absent at a timepoint
    has no row. Forward-mode (``jacfwd``): parameters are
    few, residuals many."""
    params = dict(params if params is not None else problem.initial_params())
    names = list(problem.scalar_fittables)
    theta0 = jnp.asarray(
        [jnp.log10(jnp.asarray(float(params[n]))) for n in names]
    )
    fn = _prediction_fn(problem, params, names)
    # Eager warm-up: the first prediction populates the problem's cached
    # conservation laws (a concrete-only equilibration diagnostic that traces
    # badly), so jacfwd reuses them instead of re-deriving.
    fn(theta0)
    jac = jax.jacfwd(fn)(theta0)
    return np.asarray(jac, dtype=float)[_measured(problem)[1]], names


def residual_scale(
    problem, params: dict, rank: int | None = None
) -> float | None:
    """The size of a miss, in the reporters' own units, estimated from the
    fit's own leftovers: ``sqrt(SSR / (n_measured - rank))``, or ``None``
    when they leave no degrees of freedom or are exactly zero, and so carry
    no estimate of the noise.

    The Fisher information is ``JᵀJ / σ²``, so every uncertainty it yields
    scales with this number and a report that omits it has silently asserted
    ``σ = 1``. On a log2 fold-change readout that claims each measurement is
    good to a factor of two, which is far looser than a replicated assay, and
    it makes parameters the data does constrain look unconstrained. Estimated
    rather than declared so the verdicts need no input: this is the residual
    standard error every regression reports, and on a misspecified model it
    measures the model's own error, which is the honest scale to judge a
    parameter against.

    Residuals are weighted by the problem's ``weights``, so with those set
    the result multiplies the noise they declare. One number for every
    readout is meaningful only when they share a unit or are weighted.

    ``rank`` is how many parameter combinations the fit spent on the data. It
    defaults to the rank of the sensitivity Jacobian at ``params``; pass 0
    for a point that was not fitted to this data.
    """
    _, mask, data, weight = _measured(problem)
    if rank is None:
        jac, _ = sensitivity_jacobian(problem, params)
        rank = _covariance(jac * np.sqrt(weight)[:, None])[2]
    dof = data.size - int(rank)
    if dof <= 0:
        return None
    sim = np.concatenate(
        [
            np.asarray(
                problem.predicted(
                    params,
                    arm,
                    jnp.asarray(sorted(problem.data[arm]), dtype=float),
                )
            ).ravel()
            for arm in problem.fit_arms
        ]
    )
    ssr = float(np.sum(weight * (sim[mask] - data) ** 2))
    return float(np.sqrt(ssr / dof)) if ssr > 0 else None


@dataclasses.dataclass
class ConfoundedGroup:
    """Parameters the data cannot tell apart, and what it sees of them.

    ``combination`` is the leading direction of the group's Fisher block, as
    ``{name: coefficient}`` scaled so the largest is 1. In log10 coordinates
    the coefficients are exponents: all 1 mean the data sees the product,
    ``1`` and ``-1`` a ratio; in linear ones a sum and a difference. ``seen`` is how many such directions the block resolves; with
    ``len(names) - seen`` degrees of freedom unseen, only that many
    combinations can be fitted."""

    names: list[str]
    combination: dict[str, float]
    seen: int
    coordinates: str = "log10"

    @property
    def combination_text(self) -> str:
        return _combination_text(self.combination, self.coordinates)


def _combination_text(
    combination: dict[str, float], coordinates: str, cut: float = 0.0
) -> str:
    """``{a: 1, b: -1}`` as ``a*b^-1`` in log10 coordinates and ``a - b`` in
    linear ones. Coefficients below ``cut`` are counted rather than written."""
    parts = []
    for name, c in combination.items():
        if abs(c) < cut:
            continue
        if coordinates == "linear":
            size = abs(c)
            term = name if abs(size - 1.0) < 0.05 else f"{size:.2g}*{name}"
            sign = "-" if c < 0 else "+"
            parts.append(f" {sign} {term}")
        elif abs(c - 1.0) < 0.05:
            parts.append(name)
        elif abs(c + 1.0) < 0.05:
            parts.append(f"{name}^-1")
        else:
            parts.append(f"{name}^{c:.2g}")
    small = len(combination) - len(parts)
    if coordinates == "linear":
        text = "".join(parts)
        text = f"-{text[3:]}" if text.startswith(" - ") else text[3:]
    else:
        text = "*".join(parts)
    return text + (f" (+{small} minor)" if small else "")


def _decades(owner, std):
    """``std`` where its unit is decades, refused where it is not."""
    if owner.coordinates != "log10":
        raise AttributeError(
            f"the uncertainties are in {owner.coordinates} coordinates, not "
            "decades; read .std"
        )
    return std


@dataclasses.dataclass
class Direction:
    """A parameter combination the data see: an eigenvector of the Fisher
    information, independent of the others.

    ``combination`` is ``{name: coefficient}``, largest first and scaled to
    1: the exponents of a product in log10 coordinates, the terms of a sum in
    linear ones. ``std`` is the 1σ of that sum of coordinates (for a product,
    of its log10, also read as ``std_decades``), ``nan`` on an uncalibrated
    report; ``weak`` says it exceeds the report's tolerance."""

    combination: dict[str, float]
    std: float
    weak: bool
    coordinates: str = "log10"

    @property
    def std_decades(self) -> float:
        return _decades(self, self.std)

    def __str__(self) -> str:
        return _combination_text(self.combination, self.coordinates, cut=0.1)


@dataclasses.dataclass
class Tradeoff:
    """A change of parameters no measurement sees, to first order.

    Moving ``parameter`` by 1 while the others move by the amounts in
    ``offset`` (decades in log10 coordinates, the parameters' own units in
    linear ones) leaves every reporter where it was. An empty ``offset``
    means ``parameter`` moves no reporter by itself. The tradeoffs of a
    report together span everything the data leave open, so fixing each
    one's ``parameter`` leaves a set the data determine."""

    parameter: str
    offset: dict[str, float]

    def __str__(self) -> str:
        if not self.offset:
            return f"{self.parameter} alone"
        by = ", ".join(f"{n} {c:+.2g}" for n, c in self.offset.items())
        return f"{self.parameter} +1 offset by {by}"


def _directions(
    columns: np.ndarray,
    names: list[str],
    std_tol: float,
    calibrated: bool,
    coordinates: str,
) -> tuple[list[Direction], list[Tradeoff]]:
    """Every combination the scaled sensitivity ``columns`` see, best
    determined first, and a basis for the rest. The parameters are split by
    pivoted QR into as many independent ones as there are seen directions,
    most sensitive first, and the remainder, each written in terms of them."""
    from scipy.linalg import qr

    sv, vt = _seen_directions(columns)

    def by_size(values, index):
        order = np.argsort(-np.abs(values), kind="stable")
        return {
            names[index[i]]: float(values[i])
            for i in order
            if abs(values[i]) > 1e-6
        }

    seen = []
    for s, v in zip(sv, vt):
        lead = v[np.argmax(np.abs(v))]
        std = 1.0 / (s * abs(lead)) if calibrated else float("nan")
        seen.append(
            Direction(
                by_size(v / lead, range(len(v))),
                std,
                bool(std > std_tol),
                coordinates,
            )
        )
    if len(sv) == 0:
        return seen, [Tradeoff(n, {}) for n in names]
    pivots = qr(sv[:, None] * vt, mode="r", pivoting=True)[1]
    base, free = pivots[: len(sv)], np.sort(pivots[len(sv) :])
    offsets = -np.linalg.solve(vt[:, base], vt[:, free])
    return seen, [
        Tradeoff(names[p], by_size(offsets[:, j], base))
        for j, p in enumerate(free)
    ]


@dataclasses.dataclass
class IdentifiabilityReport:
    """Local identifiability of a fit, from the Fisher information ``JᵀJ``.

    ``coordinates`` is what the parameters were differentiated in: ``"log10"``
    or ``"linear"``. Every width, combination and tradeoff is in it, ``std``
    included: decades for log10 (also ``std_decades``), the parameter's own
    unit for linear.

    ``fisher_diag`` is ``diag(JᵀJ)`` per parameter — the precision the data carries about it, and the scale a prior must reach to do anything.

    ``sigma`` is ``None`` on an uncalibrated report: no noise scale was
    declared or could be estimated, so ``std`` is ``nan`` for a
    parameter the data determine and ``fisher_diag`` is empty. The spectrum
    is then in the reporters' units, where only its spread means anything.
    """

    names: list[str]
    verdict: dict[
        str, str
    ]  # name -> "identifiable" | "determined" | "practical" | "structural"
    rel_sensitivity: dict[str, float]  # column norm, normalized to the max
    std: dict[str, float]  # 1σ in the report's coordinates (inf if unbounded)
    eigenvalues: np.ndarray  # Fisher spectrum, ascending
    correlation: np.ndarray  # parameter correlation matrix (n × n)
    confounded: list[tuple[str, str, float]]  # (a, b, corr) with |corr|≥tol
    recommended_freeze: list[str]
    fisher_diag: dict[str, float] = dataclasses.field(default_factory=dict)
    #: noise the uncertainties are in: one scale, one per readout key, or a
    #: measurement covariance; None when uncalibrated
    sigma: float | Mapping | np.ndarray | None = 1.0
    #: every combination the data see, best determined first
    directions: list[Direction] = dataclasses.field(default_factory=list)
    #: a basis for the combinations they do not
    tradeoffs: list[Tradeoff] = dataclasses.field(default_factory=list)
    rank: int = 0  # independent parameter combinations the data see
    n_measured: int = 0
    coordinates: str = "log10"

    @property
    def std_decades(self) -> dict[str, float]:
        return _decades(self, self.std)

    groups: list[ConfoundedGroup] = dataclasses.field(default_factory=list)
    #: name -> the clamp bound its value sits on. There the bound holds the
    #: value, and the verdict says only how hard the data pull at that point.
    on_bound: dict[str, float] = dataclasses.field(default_factory=dict)

    @property
    def calibrated(self) -> bool:
        """Whether the uncertainties rest on a noise scale."""
        return self.sigma is not None

    @property
    def condition_number(self) -> float:
        """Fisher spectrum spread, infinite when some combination of the
        parameters moves no reporter."""
        if self.eigenvalues[0] <= 0:
            return float("inf")
        return float(self.eigenvalues[-1] / self.eigenvalues[0])

    def __str__(self) -> str:
        order = {
            "structural": 0,
            "practical": 1,
            "determined": 2,
            "identifiable": 3,
        }
        rows = sorted(self.names, key=lambda n: (order[self.verdict[n]], n))
        w = max(len(n) for n in self.names)
        width = "σ (dec)" if self.coordinates == "log10" else "σ"
        lines = [
            (
                "Identifiability (Fisher information J^T J/σ^2, "
                f"{self.coordinates} parameters, {_sigma_text(self.sigma)})"
                if self.calibrated
                else "Identifiability, UNCALIBRATED (rank of the "
                f"sensitivities, {self.coordinates} parameters): no noise "
                "scale was "
                "given and the residuals leave none to estimate, so no "
                "uncertainty is reported. Pass sigma= to fit or "
                "identifiability_report for one."
            ),
            f"{self.n_measured} measurement(s) constrain {self.rank} of "
            f"{len(self.names)} parameter combination(s)",
            f"{'parameter':<{w}}  {'verdict':<12}{'rel.sens':>10}"
            f"{width:>10}",
            "-" * (w + 34),
        ]
        for n in rows:
            s = self.std[n]
            s_str = "-" if np.isnan(s) else "  inf  "
            if np.isfinite(s):
                s_str = f"{s:.2f}"
            lines.append(
                f"{n:<{w}}  {self.verdict[n]:<12}"
                f"{self.rel_sensitivity[n]:>10.2e}{s_str:>10}"
                + ("  on its bound" if n in self.on_bound else "")
            )
        cond = self.condition_number
        spread = f"{cond:.1e}" if np.isfinite(cond) else "infinite"
        lines.append("")
        lines.append(
            f"Fisher spectrum: λ in [{self.eigenvalues[0]:.2e}, "
            f"{self.eigenvalues[-1]:.2e}], condition number {spread}"
        )
        lines.extend(self._direction_lines())
        for g in self.groups:
            unseen = len(g.names) - g.seen
            lines.append(
                f"Confounded {{{', '.join(g.names)}}}: the data sees "
                f"{g.combination_text}"
                + (
                    f" and {g.seen - 1} more combination(s)"
                    if g.seen > 1
                    else ""
                )
                + f", {unseen} degree(s) of freedom unseen. Fit it as one "
                "quantity (free one member and freeze the rest, or a handle "
                "coefficient), or add a condition that separates them."
            )
        structural = [n for n in self.names if self.verdict[n] == "structural"]
        if structural:
            lines.append(
                f"Structural ({', '.join(structural)}): no reporter moves. "
                "hallsim.attenuation.trace_path(composite, <parameter>, "
                "<reporter path>, t_end=...) names the node where the "
                "signal dies."
            )
        practical = [n for n in self.names if self.verdict[n] == "practical"]
        if self.on_bound:
            lines.append(
                "On a clamp bound ("
                + ", ".join(f"{n} = {v:.4g}" for n, v in self.on_bound.items())
                + "): the bound holds the value, so the fit did not settle "
                "it; widen the clamp or fix the parameter."
            )
        if self.recommended_freeze:
            lines.append(
                "Recommended freeze (fix at literature value, refit rest): "
                + ", ".join(self.recommended_freeze)
            )
        elif practical:
            lines.append(
                f"No structural/confounded params; {len(practical)} weakly "
                "constrained (prior-dominated): " + ", ".join(practical)
            )
        elif not self.calibrated:
            lines.append(
                "The data determine every fitted parameter locally; how "
                "tightly is not known without a noise scale."
            )
        elif self.on_bound:
            lines.append(
                "The fitted parameters away from a bound are locally "
                "identifiable."
            )
        else:
            lines.append("All fitted parameters are locally identifiable.")
        return "\n".join(lines)

    def _direction_lines(self, most: int = 12) -> list[str]:
        """The seen combinations and the tradeoffs, ``most`` of each."""
        unit = "decades"
        if self.coordinates == "linear":
            unit = "the parameters' own units"
        lines = ["", f"Combinations the data see (σ in {unit}):"]
        for d in self.directions[:most]:
            s = "-" if np.isnan(d.std) else f"{d.std:.2f}"
            lines.append(f"{s:>8}  {d}" + ("  [weak]" if d.weak else ""))
        if len(self.directions) > most:
            lines.append(
                f"          ... {len(self.directions) - most} more in "
                "report.directions"
            )
        if self.tradeoffs:
            lines.append(
                f"Changes the data do not see ({unit}, near this point):"
            )
            lines.extend(f"          {t}" for t in self.tradeoffs[:most])
            if len(self.tradeoffs) > most:
                lines.append(
                    f"          ... {len(self.tradeoffs) - most} more in "
                    "report.tradeoffs"
                )
        lines.append("")
        return lines


def values_on_a_bound(
    problem, params: dict, names: list[str], rtol: float = 1e-6
) -> dict[str, float]:
    """``{name: bound}`` for each of ``names`` whose value in ``params``
    equals one end of its clamp."""
    out: dict[str, float] = {}
    for name in names:
        clamp = getattr(problem.scalar_fittables[name], "clamp", None)
        if clamp is None:
            continue
        value = float(params[name])
        for bound in clamp:
            if abs(value - bound) <= rtol * abs(bound):
                out[name] = float(bound)
    return out


def identifiability_report(
    problem,
    params: dict | None = None,
    *,
    struct_tol: float = 1e-6,
    corr_tol: float = 0.95,
    std_tol: float = 1.0,
    sigma: float | Mapping | np.ndarray | None = None,
) -> IdentifiabilityReport:
    """Fisher-information identifiability of ``problem`` at ``params``.

    A parameter is **structural**-non-identifiable when its relative
    sensitivity (Jacobian column norm / the largest column norm) is below
    ``struct_tol`` — it moves no reporter. Otherwise it is **practical**-non-
    identifiable when its 1σ log-space uncertainty exceeds ``std_tol`` decades
    (from the covariance over the directions the data see) or it is confounded
    with another parameter at ``|correlation| ≥ corr_tol``. Everything else is
    **identifiable**.

    ``recommended_freeze`` lists the structural parameters, the one each
    tradeoff turns on, and all but the most sensitive member of any group
    still confounded — the set to fix before refitting (the Dalle Pezze 2014
    reduction step). ``directions`` and ``tradeoffs`` list every combination
    the data see and a basis for those they do not.

    ``sigma`` is the measurement noise, which every uncertainty scales with:

    * ``{readout key: standard deviation}``, each in its readout's own unit.
      Readouts in different units (glucose, insulin) need this, a covariance
      or ``weights`` on the problem;
    * a covariance matrix over the measured values, in the row order of
      :func:`sensitivity_jacobian`, for errors that are correlated;
    * one number for every readout. It multiplies the noise the problem's
      ``weights`` declare, so with weights of 1/variance, ``sigma=1`` takes
      them at face value. The first two forms replace the weights.

    Unset, it is :func:`residual_scale`, measured from this fit's own
    leftovers. When those leave no degrees of freedom the report is
    uncalibrated and carries no uncertainties."""
    params = dict(params if params is not None else problem.initial_params())
    jac, names = sensitivity_jacobian(problem, params)
    _require_nonempty(jac, names)
    if sigma is None:
        rank = _covariance(_whiten(jac, problem, None))[2]
        sigma = residual_scale(problem, params, rank=rank)
    report = report_from_jacobian(
        _whiten(jac, problem, sigma),
        names,
        struct_tol=struct_tol,
        corr_tol=corr_tol,
        std_tol=std_tol,
        sigma=None if sigma is None else 1.0,
    )
    report.sigma = sigma
    report.on_bound = values_on_a_bound(problem, params, names)
    return report


def report_from_jacobian(
    jac: np.ndarray,
    names: list[str],
    *,
    struct_tol: float = 1e-6,
    corr_tol: float = 0.95,
    std_tol: float = 1.0,
    sigma: float | None = 1.0,
    coordinates: str = "log10",
) -> IdentifiabilityReport:
    """Identifiability verdicts from a sensitivity Jacobian ``∂preds/∂θ``
    (shape ``(n_residuals, n_params)``) and its parameter names — the pure
    linear-algebra core of :func:`identifiability_report`, separated so it can
    be exercised on a synthetic Jacobian without a model solve. ``sigma`` is
    the noise of every row, ``None`` for an uncalibrated report. An empty
    Jacobian raises.

    ``coordinates`` says what the columns were differentiated with respect
    to: ``"log10"``, as :func:`sensitivity_jacobian` does, or ``"linear"``
    for the parameters themselves, such as an additive severity that may be
    zero or negative. It labels the report and is the unit of ``std_tol``;
    the algebra is the same."""
    if coordinates not in ("log10", "linear"):
        raise ValueError(
            f"coordinates must be 'log10' or 'linear', got {coordinates!r}"
        )
    jac = np.asarray(jac, dtype=float)
    _require_nonempty(jac, names)
    calibrated = sigma is not None
    scale = float(sigma) if calibrated else 1.0
    col = np.linalg.norm(jac, axis=0)
    rel = col / max(col.max(), 1e-300)
    columns = jac / scale

    # Uncertainty over the directions the data see; a parameter loading on
    # a direction they do not has no finite uncertainty.
    cov, undetermined, rank = _covariance(columns)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    std = np.where(
        (rel < struct_tol) | undetermined, np.inf, sd if calibrated else np.nan
    )
    # Within the seen directions a collinear pair correlates at ±1 even
    # though neither member has a finite uncertainty.
    denom = np.outer(sd, sd)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(denom > 0, cov / denom, 0.0)
    np.fill_diagonal(corr, 1.0)

    moves = rel >= struct_tol
    pairs = np.triu(np.abs(corr) >= corr_tol, k=1) & np.outer(moves, moves)
    confounded = [
        (names[i], names[j], float(corr[i, j])) for i, j in np.argwhere(pairs)
    ]

    confounded_names = {a for a, _, _ in confounded} | {
        b for _, b, _ in confounded
    }
    verdict: dict[str, str] = {}
    for i, name in enumerate(names):
        if rel[i] < struct_tol:
            verdict[name] = "structural"
        elif std[i] > std_tol or name in confounded_names:
            verdict[name] = "practical"
        else:
            verdict[name] = "identifiable" if calibrated else "determined"

    groups = _confounded_groups(names, confounded, columns, coordinates)
    directions, tradeoffs = _directions(
        columns, names, std_tol, calibrated, coordinates
    )
    sensitivity = dict(zip(names, rel.tolist()))
    freeze = dict.fromkeys(nm for nm in names if verdict[nm] == "structural")
    freeze.update(dict.fromkeys(t.parameter for t in tradeoffs))
    for g in groups:
        # Keep the most sensitive member; the rest are the same information.
        left = [nm for nm in g.names if nm not in freeze]
        if left:
            keep = max(left, key=sensitivity.get)
            freeze.update(dict.fromkeys(nm for nm in left if nm != keep))

    return IdentifiabilityReport(
        names=names,
        verdict=verdict,
        rel_sensitivity=sensitivity,
        std=dict(zip(names, std.tolist())),
        eigenvalues=_fisher_spectrum(columns),
        correlation=corr,
        confounded=confounded,
        recommended_freeze=list(freeze),
        fisher_diag=(
            dict(zip(names, np.sum(columns**2, axis=0).tolist()))
            if calibrated
            else {}
        ),
        sigma=scale if calibrated else None,
        directions=directions,
        tradeoffs=tradeoffs,
        rank=rank,
        n_measured=len(jac),
        coordinates=coordinates,
        groups=groups,
    )


def _confounded_groups(
    names, confounded, columns, coordinates
) -> list[ConfoundedGroup]:
    """Connected components of the confounded pairs, each with the leading
    direction of its Fisher block: the combination the data sees."""
    import networkx as nx

    g = nx.Graph()
    g.add_edges_from((a, b) for a, b, _ in confounded)
    out = []
    index = {nm: i for i, nm in enumerate(names)}
    for component in nx.connected_components(g):
        members = sorted(component, key=index.get)
        idx = [index[nm] for nm in members]
        _, sv, vt = np.linalg.svd(columns[:, idx], full_matrices=False)
        seen = int(np.sum(sv > 1e-4 * sv[0]))
        lead = vt[0]
        lead = lead / lead[np.argmax(np.abs(lead))]
        out.append(
            ConfoundedGroup(
                names=members,
                combination={
                    nm: float(round(c, 2)) for nm, c in zip(members, lead)
                },
                seen=max(seen, 1),
                coordinates=coordinates,
            )
        )
    return sorted(out, key=lambda grp: index[grp.names[0]])


@dataclasses.dataclass
class FitSetChoice:
    """The largest subset of a candidate pool that can be fitted together,
    from :func:`choose_fit_set`.

    ``keep`` is the chosen set in the order it was admitted; ``drop`` maps
    each rejected candidate to the reason, naming the parameter it
    duplicates where that is the reason. ``std_decades`` is each kept
    parameter's 1σ *within the kept set*, which is the number that will hold
    after the refit — a parameter's uncertainty depends on what else is
    being fitted, so a per-parameter screen cannot report it.
    """

    keep: list[str]
    drop: dict[str, str]
    std_decades: dict[str, float]
    rel_sensitivity: dict[str, float]
    sigma: float | Mapping | np.ndarray

    def __str__(self) -> str:
        w = max((len(n) for n in list(self.keep) + list(self.drop)), default=1)
        lines = [
            f"Fit set: {len(self.keep)} of {len(self.keep) + len(self.drop)} "
            f"candidates ({_sigma_text(self.sigma)})",
            f"{'parameter':<{w}}  {'σ (dec)':>9}  reason",
            "-" * (w + 30),
        ]
        for n in self.keep:
            lines.append(f"{n:<{w}}  {self.std_decades[n]:>9.2f}  keep")
        for n, why in self.drop.items():
            lines.append(f"{n:<{w}}  {'-':>9}  drop: {why}")
        return "\n".join(lines)


def _seen_directions(columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Singular values and unit directions (rows) of the parameter
    combinations the scaled sensitivity ``columns`` see."""
    _, sv, vt = np.linalg.svd(columns, full_matrices=False)
    keep = sv > _SEEN_RCOND * sv.max()
    return sv[keep], vt[keep]


def _fisher_spectrum(columns: np.ndarray) -> np.ndarray:
    """Eigenvalues of ``columnsᵀ·columns``, ascending, one per parameter. A
    direction no measurement reaches, or one at the rounding error of the
    decomposition, is exactly 0."""
    sv = np.linalg.svd(columns, compute_uv=False)
    sv[sv <= max(columns.shape) * np.finfo(float).eps * sv.max()] = 0.0
    out = np.zeros(columns.shape[1])
    out[len(out) - len(sv) :] = sv[::-1] ** 2
    return out


def _covariance(columns: np.ndarray):
    """``(cov, undetermined, rank)`` from scaled, non-empty sensitivity
    columns: the parameter covariance over the directions the data see,
    which parameters do not lie wholly within those directions, and how many
    directions there are. An undetermined parameter has no finite variance.

    A parameter's squared loadings over all directions sum to 1, so what the
    seen ones leave over is its unseen share. That needs no basis for the
    unseen directions, which a thin SVD omits when parameters outnumber
    measurements."""
    sv, vt = _seen_directions(columns)
    cov = (vt.T / sv**2) @ vt
    undetermined = 1.0 - np.sum(vt**2, axis=0) > _UNSEEN_PROJECTION_TOL
    return cov, undetermined, len(sv)


def choose_fit_set(
    problem,
    params: dict | None = None,
    *,
    struct_tol: float = 1e-6,
    corr_tol: float = 0.95,
    std_tol: float = 1.0,
    sigma: float | Mapping | np.ndarray | None = None,
    must_keep: tuple = (),
) -> FitSetChoice:
    """The largest subset of the candidate pool the data can fit together.

    Answers "which parameters should I fit?", which a list of per-parameter
    verdicts cannot: whether a parameter is identifiable depends on what else
    is in the fit, so the verdicts have to be recomputed as the set grows.
    Candidates are admitted in order of how much they move the reporters, and
    one is rejected when it moves no reporter, when it duplicates a parameter
    already admitted (``|correlation| ≥ corr_tol`` *within the admitted set*),
    or when admitting it would leave its own 1σ above ``std_tol`` decades.

    The pool is the problem's own fitted references, so a wider screen is a
    problem built with the wider pool (``build_problem(parameters=...)``).
    ``sigma`` is as in :func:`identifiability_report`, except that the choice
    rests on uncertainties, so it raises when the noise is neither given nor
    estimable from the residuals. ``must_keep`` names
    candidates admitted first and never removed — a fit set chosen on other
    grounds, extended by whatever the data can still determine beside it;
    their own 1σ within the final set is reported like the others'.
    """
    params = dict(params if params is not None else problem.initial_params())
    jac, names = sensitivity_jacobian(problem, params)
    jac = np.asarray(jac, dtype=float)
    _require_nonempty(jac, names)
    if sigma is None:
        rank = _covariance(_whiten(jac, problem, None))[2]
        sigma = residual_scale(problem, params, rank=rank)
        if sigma is None:
            raise ValueError(
                f"choosing a fit set needs a noise scale, and {len(jac)} "
                f"measurement(s) against {rank} constrained combination(s) "
                f"leave none to estimate. Pass sigma=: a standard deviation, "
                f"one per readout key, or a measurement covariance."
            )
    jac = _whiten(jac, problem, sigma)

    col = np.linalg.norm(jac, axis=0)
    rel = col / max(col.max(), 1e-300)
    forced = [names.index(n) for n in must_keep if n in names]
    missing = sorted(set(must_keep) - set(names))
    if missing:
        raise KeyError(f"must_keep names not in the pool: {missing}")
    order = forced + sorted(
        (i for i in range(len(names)) if i not in forced),
        key=lambda i: -col[i],
    )

    keep: list[int] = []
    drop: dict[str, str] = {}
    std: dict[str, float] = {}
    for i in order:
        if i in forced:
            keep = keep + [i]
            continue
        if rel[i] < struct_tol:
            drop[names[i]] = "moves no reporter"
            continue
        trial = keep + [i]
        sub = jac[:, trial]
        cov, undetermined, _ = _covariance(sub)
        if undetermined[-1]:
            drop[names[i]] = "undetermined: no finite 1σ within the set"
            continue
        sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        sd[undetermined] = np.inf
        denom = np.outer(sd, sd)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.where(denom > 0, cov / denom, 0.0)
        worst_j, worst_c = None, 0.0
        for k in range(len(keep)):
            c = abs(float(corr[-1, k]))
            if c > worst_c:
                worst_j, worst_c = keep[k], c
        if worst_c >= corr_tol:
            signed = float(corr[-1, keep.index(worst_j)])
            drop[names[i]] = (
                f"duplicates {names[worst_j]} (corr {signed:+.2f})"
            )
            continue
        if sd[-1] > std_tol:
            drop[names[i]] = f"1σ = {sd[-1]:.2f} decades, above {std_tol:g}"
            continue
        keep = trial
    # A later admission widens an earlier member's uncertainty, so the set
    # the forward pass ends with can violate its own rule. Remove the widest
    # member until every kept 1σ is within the tolerance.
    while keep:
        sub = jac[:, keep]
        cov, undetermined, _ = _covariance(sub)
        sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        sd[undetermined] = np.inf
        removable = np.array([idx not in forced for idx in keep])
        if not removable.any():
            break
        widest = int(np.argmax(np.where(removable, sd, -np.inf)))
        if sd[widest] <= std_tol:
            break
        drop[names[keep[widest]]] = (
            f"1σ = {sd[widest]:.2f} decades within the set, above {std_tol:g}"
        )
        keep.pop(widest)
    for k, idx in enumerate(keep):
        std[names[idx]] = float(sd[k]) if keep else 0.0
    return FitSetChoice(
        keep=[names[i] for i in keep],
        drop=drop,
        std_decades=std,
        rel_sensitivity={names[i]: float(rel[i]) for i in range(len(names))},
        sigma=sigma,
    )


def choose_fittable(
    problem,
    candidates=None,
    *,
    sigma: float | Mapping | np.ndarray | None = None,
    struct_tol: float = 1e-6,
    corr_tol: float = 0.95,
    std_tol: float = 1.0,
    must_keep: tuple = (),
) -> FitSetChoice:
    """Which parameters of the whole composite should this problem fit?

    The pool defaults to the composite's own fittable surface,
    :meth:`~hallsim.composite.Composite.calibration_targets` — every
    parameter a process declares fittable, compartment sizes and hallmark
    targets excluded — and can be narrowed by passing ``candidates`` (that
    list, filtered). The problem is rebuilt over the pool and
    :func:`choose_fit_set` picks the largest subset the fit arms constrain
    together. ``sigma`` is the noise scale in reporter units; unset, it is
    measured from this problem's residuals at its starting point, which
    overstates it before any fit — pass the residual scale of a fit when one
    exists. ``must_keep`` names pool members (``process.key``) admitted
    first and never removed, so a set chosen on other grounds is extended
    by what the data can still determine beside it. The result names the
    kept set with each member's 1σ in decades and the reason every other
    candidate was dropped.
    """
    from hallsim.calibration import FitParam

    pool = (
        problem.composite.calibration_targets()
        if candidates is None
        else list(candidates)
    )
    refs = {
        f"{item.process_name}.{item.field.partition('.')[2] or item.field}": (
            FitParam(item.process_name, item.field)
        )
        for item in pool
    }
    wide = problem.with_params(refs)
    if sigma is None:
        sigma = residual_scale(wide, wide.initial_params(), rank=0)
    return choose_fit_set(
        wide,
        struct_tol=struct_tol,
        corr_tol=corr_tol,
        std_tol=std_tol,
        sigma=sigma,
        must_keep=must_keep,
    )


def log_summary(report: IdentifiabilityReport, logger) -> None:
    """Emit a one-line identifiability summary, escalating to a warning only
    when a parameter is *structurally* non-identifiable (moves no reporter — a
    warning-worthy sign it should be fixed, not fit). Sloppy / prior-dominated
    parameters are expected in systems-biology fits, so they stay at INFO."""
    structural = [n for n in report.names if report.verdict[n] == "structural"]
    n_ident = sum(
        1 for n in report.names if report.verdict[n] == "identifiable"
    )
    if structural:
        logger.warning(
            "identifiability: %d parameter(s) move no reporter and cannot be "
            "fit - %s; fix at literature values (see history.identifiability).",
            len(structural),
            ", ".join(structural),
        )
    if report.tradeoffs:
        logger.info(
            "identifiability: %d change(s) of parameters no reporter sees "
            "(%s): %s%s",
            len(report.tradeoffs),
            "decades" if report.coordinates == "log10" else "own units",
            "; ".join(str(t) for t in report.tradeoffs[:5]),
            "; ..." if len(report.tradeoffs) > 5 else "",
        )
    if report.on_bound:
        logger.warning(
            "identifiability: %s ended on a clamp bound, which holds the "
            "value in place of the data; widen the clamp or fix the "
            "parameter.",
            ", ".join(f"{n} = {v:.4g}" for n, v in report.on_bound.items()),
        )
    if not report.calibrated:
        logger.warning(
            "identifiability: uncalibrated - %d measurement(s) constrain %d "
            "of %d parameter combination(s) and the residuals give no "
            "estimate of the noise, so no uncertainty is reported; pass "
            "sigma= to fit or identifiability_report.",
            report.n_measured,
            report.rank,
            len(report.names),
        )
        return
    logger.info(
        "identifiability: %d/%d parameters data-identifiable, %d confounded "
        "pair(s); see history.identifiability for the full report.",
        n_ident,
        len(report.names),
        len(report.confounded),
    )


# ── structural redundancy, from the symbolic forms alone ─────────────────


@dataclasses.dataclass(frozen=True)
class RedundancyGroup:
    """Parameters the dynamics cannot separate.

    Each member's field sensitivity ``∂f/∂θ`` is the first member's times
    the matching entry of ``ratios``, a factor free of state and time — so
    only one combination of them enters the dynamics, no data of any kind
    can resolve the split, and a fit places it arbitrarily. A ratio of ``1``
    means the sum is what is identifiable.
    """

    parameters: tuple
    ratios: tuple

    def describe(self) -> str:
        first = self.parameters[0]
        parts = [
            f"df/d{p} = {r} * df/d{first}"
            for p, r in zip(self.parameters[1:], self.ratios[1:])
        ]
        return "; ".join(parts)


@dataclasses.dataclass(frozen=True)
class StructuralReport:
    """What :func:`structural_redundancy` found: ``groups`` of redundant
    parameters, ``inert`` ones the field never reads, and ``unassessed``
    ones whose effect passes through a process with no symbolic form."""

    groups: tuple
    inert: tuple
    unassessed: tuple
    assessed: tuple

    def __str__(self) -> str:
        lines = ["Structural redundancy (from declared symbolic forms)"]
        for g in self.groups:
            lines.append(
                "  redundant: "
                + ", ".join(g.parameters)
                + "  ("
                + g.describe()
                + ")"
            )
        if self.inert:
            lines.append(
                "  inert (never read by the dynamics): "
                + ", ".join(self.inert)
            )
        if self.unassessed:
            lines.append(
                "  unassessed (reach a process with no symbolic form): "
                + ", ".join(self.unassessed)
            )
        if not self.groups and not self.inert:
            lines.append(
                "  no structural redundancy among the assessed parameters"
            )
        return "\n".join(lines)


def _address(param) -> str:
    if isinstance(param, str):
        return param
    return f"{param.process_name}.{param.field}"


def _proportional(sa: dict, sb: dict, forbidden: set):
    """``ρ`` with ``sb = ρ·sa`` on their shared support and ``ρ`` free of
    ``forbidden`` symbols, else ``None``."""
    import sympy

    support = sorted(sa)
    first = support[0]
    ratio = sympy.nsimplify(sympy.cancel(sb[first] / sa[first]), rational=True)
    if ratio.free_symbols & forbidden:
        return None
    for path in support:
        diff = sympy.cancel(sb[path] - ratio * sa[path])
        if diff != 0 and sympy.simplify(diff) != 0:
            return None
    return ratio


def structural_redundancy(composite, params=None) -> StructuralReport:
    """Parameters that are redundant *structurally* — from the declared
    rate laws and stoichiometry, before any data or fit.

    For each parameter ``θ`` the field sensitivity ``∂f/∂θ`` is formed
    symbolically over the composite's store paths
    (:func:`hallsim.structure.symbolic_field`). Two parameters with
    sensitivities proportional by a factor free of state and time enter the
    dynamics only as one combination; such parameters are grouped. A
    parameter with zero sensitivity is inert. One whose symbol reaches a
    process with no symbolic form is unassessed, since that process may do
    anything with it — as is one no form reads while such a process exists.

    ``params`` restricts the analysis to those parameters, each a
    ``"<process>.<field>"`` address or a
    :class:`~hallsim.calibration.FitParam`; by default every parameter
    some symbolic form reads is assessed. Distinct from
    :func:`identifiability_report`, which needs a fit and finds *practical*
    confounding in the data.
    """
    import sympy
    from sympy.core.function import AppliedUndef

    from hallsim.structure import symbolic_field

    field = symbolic_field(composite)
    if params is None:
        names = sorted(field.parameters)
    else:
        names = [_address(p) for p in params]
    symbols = {n: sympy.Symbol(n) for n in names}
    from hallsim.sbml_math import TIME

    forbidden = (
        {sympy.Symbol(p) for p in field.derivatives}
        | {sympy.Symbol(p) for p in field.assigned}
        | {TIME}
    )

    opaque_args: set = set()
    for expr in list(field.derivatives.values()) + list(
        field.assigned.values()
    ):
        for applied in sympy.sympify(expr).atoms(AppliedUndef):
            for arg in applied.args:
                opaque_args |= arg.free_symbols
    unassessed = [
        n
        for n in names
        if symbols[n] in opaque_args
        or (n not in field.parameters and field.opaque)
    ]

    sens: dict[str, dict] = {}
    for n in names:
        if n in unassessed:
            continue
        s = {}
        for path, expr in field.derivatives.items():
            expr = sympy.sympify(expr)
            if symbols[n] in expr.free_symbols:
                d = sympy.diff(expr, symbols[n])
                if d != 0:
                    s[path] = d
        sens[n] = s
    inert = [n for n, s in sens.items() if not s]

    buckets: dict = {}
    for n, s in sens.items():
        if s:
            buckets.setdefault(frozenset(s), []).append(n)
    parent = {n: n for n in sens}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for members in buckets.values():
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if find(a) == find(b):
                    continue
                if _proportional(sens[a], sens[b], forbidden) is not None:
                    parent[find(b)] = find(a)
    grouped: dict = {}
    for n in sens:
        if sens[n]:
            grouped.setdefault(find(n), []).append(n)
    groups = []
    for members in grouped.values():
        if len(members) < 2:
            continue
        members = sorted(members)
        first = members[0]
        ratios = [sympy.Integer(1)] + [
            _proportional(sens[first], sens[m], forbidden) for m in members[1:]
        ]
        groups.append(
            RedundancyGroup(tuple(members), tuple(str(r) for r in ratios))
        )
    groups.sort(key=lambda g: g.parameters)
    return StructuralReport(
        groups=tuple(groups),
        inert=tuple(inert),
        unassessed=tuple(unassessed),
        assessed=tuple(n for n in names if n not in unassessed),
    )
