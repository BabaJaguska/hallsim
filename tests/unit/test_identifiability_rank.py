"""What a report may claim when the measurements do not determine every
parameter, and which noise scale its uncertainties rest on."""

import logging

import numpy as np
import pandas as pd
import pytest

from hallsim.identifiability import (
    _covariance,
    choose_fit_set,
    identifiability_report,
    log_summary,
    loss_weighs_like,
    report_from_jacobian,
    residual_scale,
    sensitivity_jacobian,
)


class TestUnseenDirections:
    @pytest.mark.parametrize("m, n", [(1, 2), (2, 3), (4, 7)])
    def test_fewer_measurements_than_parameters(self, m, n):
        jac = np.random.default_rng(0).normal(size=(m, n))
        if m == 1:
            jac = np.array([[1.0, 1.0]])
        rep = report_from_jacobian(jac, list("abcdefg")[:n], sigma=0.1)
        assert rep.rank == m and rep.n_measured == m
        assert set(rep.verdict.values()) == {"practical"}
        assert all(np.isinf(s) for s in rep.std_decades.values())
        assert f"{m} of {n} parameter combination" in str(rep)

    def test_a_parameter_measured_alone_stays_identifiable(self):
        # one readout sees a, the other sees b + c
        jac = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
        rep = report_from_jacobian(jac, ["a", "b", "c"], sigma=0.1)
        assert rep.verdict == {
            "a": "identifiable",
            "b": "practical",
            "c": "practical",
        }
        assert rep.std_decades["a"] == pytest.approx(0.1)
        assert np.isinf(rep.std_decades["b"])
        assert np.isinf(rep.std_decades["c"])

    def test_full_column_rank_matches_least_squares(self):
        jac = np.random.default_rng(1).normal(size=(9, 4))
        cov, undetermined, rank = _covariance(jac)
        assert rank == 4 and not undetermined.any()
        np.testing.assert_allclose(cov, np.linalg.inv(jac.T @ jac))

    def test_a_discarded_singular_direction_is_unseen(self):
        # two measurements, but the second is below the singular-value cut
        jac = np.array([[1.0, 0.0], [0.0, 1e-10]])
        _, undetermined, rank = _covariance(jac)
        assert rank == 1
        assert undetermined.tolist() == [False, True]

    def test_a_zero_matrix_determines_nothing(self):
        rep = report_from_jacobian(np.zeros((3, 2)), ["a", "b"])
        assert rep.rank == 0
        assert set(rep.verdict.values()) == {"structural"}
        assert all(np.isinf(s) for s in rep.std_decades.values())
        assert np.isinf(rep.condition_number)

    @pytest.mark.parametrize("shape", [(0, 2), (3, 0)])
    def test_an_empty_jacobian_is_refused(self, shape):
        with pytest.raises(ValueError, match="at least one measurement"):
            report_from_jacobian(np.zeros(shape), ["a", "b"][: shape[1]])


class TestSpectrum:
    @pytest.mark.parametrize("m, n", [(9, 4), (4, 7)])
    def test_it_is_the_fisher_spectrum_with_exact_zeros(self, m, n):
        jac = np.random.default_rng(5).normal(size=(m, n))
        rep = report_from_jacobian(jac, list("abcdefg")[:n], sigma=0.5)
        want = np.linalg.eigvalsh(jac.T @ jac / 0.25)
        np.testing.assert_allclose(rep.eigenvalues, want, atol=1e-10)
        assert np.sum(rep.eigenvalues == 0) == max(n - m, 0)
        assert np.isinf(rep.condition_number) == (n > m)

    def test_an_unseen_combination_makes_the_spread_infinite(self):
        # more rows than parameters, two of which enter only as a product
        a, b = np.random.default_rng(6).normal(size=(2, 8))
        rep = report_from_jacobian(np.stack([a, b, a], axis=1), list("abc"))
        assert rep.eigenvalues[0] == 0
        assert "condition number infinite" in str(rep)

    def test_cost_follows_the_measurements(self, monkeypatch):
        """No square decomposition in the number of parameters."""

        def refuse(*args, **kwargs):
            raise AssertionError("decomposed a parameters-square matrix")

        for name in ("eigh", "eigvalsh", "pinv", "inv"):
            monkeypatch.setattr(np.linalg, name, refuse)
        jac = np.random.default_rng(7).normal(size=(5, 300))
        rep = report_from_jacobian(jac, [f"p{i}" for i in range(300)])
        assert rep.rank == 5 and len(rep.tradeoffs) == 295


class TestDirections:
    def test_one_sum_is_seen_and_its_tradeoff_is_listed(self):
        jac = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
        rep = report_from_jacobian(jac, ["a", "b", "c"], sigma=0.1)
        assert [d.combination for d in rep.directions] == [
            pytest.approx({"b": 1.0, "c": 1.0}),
            pytest.approx({"a": 1.0}),
        ]
        # log b + log c is read directly, with the noise of its row
        assert rep.directions[0].std_decades == pytest.approx(0.1)
        (t,) = rep.tradeoffs
        assert {t.parameter, *t.offset} == {"b", "c"}
        assert list(t.offset.values()) == pytest.approx([-1.0])
        assert rep.recommended_freeze == [t.parameter]
        assert str(t) in str(rep)

    @pytest.mark.parametrize("m, n", [(1, 2), (2, 3), (4, 7), (9, 4)])
    def test_seen_and_unseen_account_for_every_parameter(self, m, n):
        names = list("abcdefg")[:n]
        jac = np.random.default_rng(3).normal(size=(m, n))
        rep = report_from_jacobian(jac, names, sigma=0.1)
        assert len(rep.directions) + len(rep.tradeoffs) == n
        for t in rep.tradeoffs:
            move = np.array(
                [t.offset.get(k, 0.0) + (k == t.parameter) for k in names]
            )
            np.testing.assert_allclose(jac @ move, 0.0, atol=1e-5)
        fitted = [
            i for i, k in enumerate(names) if k not in rep.recommended_freeze
        ]
        rest = report_from_jacobian(
            jac[:, fitted], [names[i] for i in fitted], sigma=0.1
        )
        assert rest.tradeoffs == []

    def test_a_direction_s_uncertainty_is_that_of_its_product(self):
        names = ["a", "b", "c"]
        jac = np.random.default_rng(4).normal(size=(8, 3))
        cov = 0.04 * np.linalg.inv(jac.T @ jac)
        for d in report_from_jacobian(jac, names, sigma=0.2).directions:
            w = np.array([d.combination.get(k, 0.0) for k in names])
            assert d.std_decades == pytest.approx(np.sqrt(w @ cov @ w))

    def test_a_parameter_that_moves_nothing_stands_alone(self):
        jac = np.array([[1.0, 0.0], [2.0, 0.0]])
        rep = report_from_jacobian(jac, ["a", "dead"])
        assert [str(t) for t in rep.tradeoffs] == ["dead alone"]
        nothing = report_from_jacobian(np.zeros((2, 2)), ["a", "b"])
        assert nothing.directions == [] and len(nothing.tradeoffs) == 2


class TestCoordinates:
    JAC = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -0.5]])

    def _report(self, **kw):
        return report_from_jacobian(self.JAC, ["a", "b", "c"], sigma=0.1, **kw)

    def test_a_linear_report_reads_as_sums_in_the_parameters_units(self):
        rep = self._report(coordinates="linear")
        text = str(rep)
        assert "linear parameters" in text
        assert "decades" not in text and "log10" not in text
        assert "(dec)" not in text and "^-" not in text
        assert "b - 0.5*c" in [str(d) for d in rep.directions]
        assert rep.std["a"] == pytest.approx(0.1)
        for owner in (rep, rep.directions[0]):
            with pytest.raises(AttributeError, match="not decades"):
                owner.std_decades

    def test_only_the_labels_differ(self):
        log, linear = self._report(), self._report(coordinates="linear")
        assert log.std_decades == log.std == linear.std
        assert log.verdict == linear.verdict
        assert log.recommended_freeze == linear.recommended_freeze
        assert "b*c^-0.5" in [str(d) for d in log.directions]

    def test_a_confounded_group_is_named_in_its_coordinates(self):
        col = np.array([1.0, 2.0, 3.0])
        jac = np.stack([col, -col], axis=1)
        (group,) = report_from_jacobian(
            jac, ["a", "b"], coordinates="linear"
        ).groups
        assert group.combination_text in ("a - b", "-a + b")

    def test_an_unknown_coordinate_is_refused(self):
        with pytest.raises(ValueError, match="log10"):
            self._report(coordinates="ln")


def _problem(data, params=("rate",), weights=None):
    """Two decaying pools with a readout each; ``data`` maps a time to
    ``{readout: value}``."""
    from hallsim.calibration import CalibrationProblem, Condition, FitParam
    from hallsim.composite import Composite
    from hallsim.gene_reporters import Readout
    from hallsim.process import Port, PortRole, Process

    class Decay(Process):
        rate: float = 0.2
        other: float = 0.3

        def ports_schema(self):
            return {
                k: Port(role=PortRole.EVOLVED, default=2.0) for k in ("x", "y")
            }

        def derivative(self, t, state):
            return {
                "x": -self.rate * state["x"],
                "y": -self.other * state["y"],
            }

    return CalibrationProblem(
        composite=Composite(
            processes={"d": Decay()},
            topology={"d": {"x": "pool/x", "y": "pool/y"}},
            validate=False,
            semantic_validation=False,
        ),
        readouts=[Readout(path="pool/x", key="X"), Readout("pool/y", key="Y")],
        conditions={"a": Condition("a", {}), "b": Condition("b", {})},
        data={"arm": {t: pd.Series(v) for t, v in data.items()}},
        arms={"arm": "a"},
        params={p: FitParam("d", p) for p in params},
        fit_arms=["arm"],
        weights=weights and {"arm": {t: pd.Series(w) for t, w in weights}},
        t_end=3.0,
        n_save=4,
    )


BOTH = ("rate", "other")


class TestNoiseScale:
    def test_no_residual_degrees_of_freedom_is_uncalibrated(self, caplog):
        problem = _problem({3.0: {"X": -0.5, "Y": -0.4}}, BOTH)
        assert residual_scale(problem, problem.initial_params()) is None
        rep = identifiability_report(problem)
        assert not rep.calibrated and rep.rank == 2
        assert set(rep.verdict.values()) == {"determined"}
        assert all(np.isnan(s) for s in rep.std_decades.values())
        assert rep.fisher_diag == {}
        assert "UNCALIBRATED" in str(rep)
        with caplog.at_level(logging.WARNING, logger="hallsim.test_unc"):
            log_summary(rep, logging.getLogger("hallsim.test_unc"))
        assert "uncalibrated" in caplog.text

    def test_a_fit_set_needs_a_noise_scale(self):
        problem = _problem({3.0: {"X": -0.5, "Y": -0.4}}, BOTH)
        with pytest.raises(ValueError, match="needs a noise scale"):
            choose_fit_set(problem)
        assert set(choose_fit_set(problem, sigma=0.1).keep) == set(BOTH)

    def test_degrees_of_freedom_count_rank_not_parameters(self):
        # X alone is measured: two parameters, one constrained combination
        problem = _problem({1.0: {"X": -0.5}, 3.0: {"X": -0.4}}, BOTH)
        params = problem.initial_params()
        residuals = np.asarray(problem.predicted(params, "arm", [1.0, 3.0]))[
            0
        ] - np.array([-0.5, -0.4])
        rep = identifiability_report(problem)
        assert rep.n_measured == 2 and rep.rank == 1 and rep.calibrated
        assert rep.sigma == pytest.approx(np.sqrt(residuals @ residuals))
        assert rep.verdict["other"] == "structural"

    def test_an_absent_readout_is_not_a_measurement(self):
        problem = _problem({1.0: {"X": -0.5}, 3.0: {"X": -0.4, "Y": -0.3}})
        jac, _ = sensitivity_jacobian(problem)
        assert jac.shape == (3, 1)
        assert np.isfinite(residual_scale(problem, problem.initial_params()))

    def test_each_readout_has_its_own_noise(self):
        problem = _problem({3.0: {"X": -0.5, "Y": -0.4}}, BOTH)
        base = identifiability_report(problem, sigma=1.0).std_decades
        rep = identifiability_report(problem, sigma={"X": 0.1, "Y": 5.0})
        assert rep.std_decades["rate"] == pytest.approx(0.1 * base["rate"])
        assert rep.std_decades["other"] == pytest.approx(5 * base["other"])
        assert "X 0.1, Y 5" in str(rep)
        with pytest.raises(KeyError, match="Y"):
            identifiability_report(problem, sigma={"X": 0.1})

    def test_covariance_and_weights_state_the_same_noise(self):
        data = {3.0: {"X": -0.5, "Y": -0.4}}
        sd = {"X": 0.1, "Y": 0.5}
        problem = _problem(data, BOTH)
        want = identifiability_report(problem, sigma=sd).std_decades
        cov = np.diag([0.01, 0.25])
        assert identifiability_report(
            problem, sigma=cov
        ).std_decades == pytest.approx(want)
        weighted = _problem(
            data, BOTH, weights=[(3.0, {k: v**-2 for k, v in sd.items()})]
        )
        assert identifiability_report(
            weighted, sigma=1.0
        ).std_decades == pytest.approx(want)

    def test_correlated_errors_follow_generalised_least_squares(self):
        problem = _problem(
            {1.0: {"X": -0.5, "Y": -0.4}, 3.0: {"X": -0.6, "Y": -0.7}}, BOTH
        )
        jac, names = sensitivity_jacobian(problem)
        cov = 0.04 * (0.6 * np.ones((4, 4)) + 0.4 * np.eye(4))
        want = np.sqrt(
            np.diag(np.linalg.inv(jac.T @ np.linalg.inv(cov) @ jac))
        )
        got = identifiability_report(problem, sigma=cov).std_decades
        np.testing.assert_allclose([got[n] for n in names], want)
        with pytest.raises(ValueError, match="4 x 4"):
            identifiability_report(problem, sigma=np.eye(2))


class TestFitSigma:
    DATA = {3.0: {"X": -0.5, "Y": -0.4}}
    SD = {"X": 0.1, "Y": 0.5}
    WEIGHTS = [(3.0, {"X": 100.0, "Y": 4.0})]

    def _fit(self, problem, **kw):
        return problem.fit(steps=2, verbose=False, **kw)

    def test_the_attached_report_uses_it(self, caplog):
        problem = _problem(self.DATA, BOTH, weights=self.WEIGHTS)
        with caplog.at_level(logging.WARNING, logger="hallsim"):
            history = self._fit(problem, sigma=self.SD)
        assert "different precision" not in caplog.text
        want = identifiability_report(
            problem, history.best_params, sigma=self.SD
        )
        got = history.identifiability
        assert got.calibrated
        assert got.std_decades == pytest.approx(want.std_decades)
        assert history.settings["sigma"] == self.SD
        assert not self._fit(problem).identifiability.calibrated

    def test_noise_the_loss_does_not_use_is_warned_about(self, caplog):
        problem = _problem(self.DATA, BOTH)
        with caplog.at_level(logging.WARNING, logger="hallsim"):
            plain = self._fit(problem, sigma=0.1)
            assert "different precision" not in caplog.text
            noisy = self._fit(problem, sigma=self.SD)
        assert "different precision" in caplog.text
        assert plain.losses == noisy.losses  # sigma leaves the loss alone

    def test_a_sigma_that_does_not_fit_the_data_stops_the_fit(self):
        problem = _problem(self.DATA, BOTH)
        for bad, error in (({"X": 0.1}, KeyError), (np.eye(3), ValueError)):
            with pytest.raises(error):
                self._fit(problem, sigma=bad, allow_unidentifiable=True)

    def test_correlated_noise_is_not_what_the_loss_assumes(self):
        problem = _problem(self.DATA, BOTH)
        assert loss_weighs_like(problem, 0.3 * np.eye(2))
        assert not loss_weighs_like(problem, np.array([[1, 0.5], [0.5, 1]]))
