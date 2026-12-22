"""The ``simulate`` CLI surface stays wired to what it dispatches into.

``simulate calibrate`` once imported a demo function that had been renamed away,
so the command raised ImportError for anyone who ran it — nothing here caught
it. These tests are cheap: they check the wiring, not the science.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import click
from click.testing import CliRunner

from hallsim.cli import simulate, supply

DEMOS = Path(__file__).resolve().parents[2] / "demos"

ENTRY_POINTS = {"simulate": simulate, "supply": supply}


def _paths(group):
    """Every leaf command under ``group``, nested groups included."""
    for name in sorted(group.commands):
        command = group.commands[name]
        if isinstance(command, click.Group):
            for tail in _paths(command):
                yield [name, *tail]
        else:
            yield [name]


COMMANDS = [
    (entry, path)
    for entry, group in ENTRY_POINTS.items()
    for path in _paths(group)
]


@pytest.mark.parametrize(
    "entry,path",
    COMMANDS,
    ids=lambda value: value if isinstance(value, str) else " ".join(value),
)
def test_command_help_works(entry, path):
    """Every registered command exposes help without blowing up."""
    result = CliRunner().invoke(ENTRY_POINTS[entry], [*path, "--help"])
    assert result.exit_code == 0, result.output


def test_multi_hallmark_dispatch_targets_exist():
    """The subcommands the CLI offers resolve to handlers the demo defines.

    The CLI reaches into ``demos/`` at call time, so a rename there breaks the
    command silently until someone runs it.
    """
    sys.path.insert(0, str(DEMOS))
    try:
        from multi_hallmark_calibrate import _COMMANDS
    finally:
        sys.path.remove(str(DEMOS))

    offered = (
        simulate.commands["demo"]
        .commands["multi-hallmark"]
        .params[0]
        .type.choices
    )
    # "calibrate" is "run" with args.calibrate set, not its own handler.
    assert {c for c in offered if c != "calibrate"} <= set(_COMMANDS)
    assert "run" in _COMMANDS


def test_clamp_options_name_real_config_keys():
    """``simulate demo clamp`` forwards its options as config overrides, so an
    option whose name drifts from the demo's config key silently stops
    applying."""
    sys.path.insert(0, str(DEMOS))
    try:
        from clamp_setpoint import DEFAULTS
    finally:
        sys.path.remove(str(DEMOS))

    offered = {
        p.name for p in simulate.commands["demo"].commands["clamp"].params
    } - {"help"}
    assert offered and offered <= set(DEFAULTS)


class TestVerbosity:
    """The CLI is the documented entry point, and it configured no logging at
    all: every `log.info` was dropped and every `log.warning` arrived through
    `logging.lastResort` as bare stderr with no level or logger name."""

    @staticmethod
    def _levels(argv):
        import logging

        CliRunner().invoke(simulate, argv + ["info"])
        return (
            logging.getLogger().level,
            logging.getLogger("hallsim").getEffectiveLevel(),
        )

    def test_default_is_warnings(self):
        import logging

        root, hallsim = self._levels([])
        assert root == logging.WARNING
        assert hallsim == logging.WARNING

    def test_verbose_lifts_hallsim_only(self):
        """-v means "what hallsim decided", not JAX's backend probing, so the
        root stays where it was."""
        import logging

        root, hallsim = self._levels(["-v"])
        assert hallsim == logging.INFO
        assert root == logging.WARNING

    def test_vv_reaches_debug(self):
        import logging

        assert self._levels(["-vv"])[1] == logging.DEBUG

    def test_quiet_silences_both(self):
        import logging

        root, hallsim = self._levels(["-q"])
        assert root == logging.ERROR
        assert hallsim == logging.ERROR

    def test_a_handler_is_installed_and_names_level_and_logger(self):
        """Without one, records reached stderr via `logging.lastResort` as
        bare text: no level, no logger name, nothing to filter on."""
        import logging

        CliRunner().invoke(simulate, ["info"])
        handlers = logging.getLogger().handlers
        assert handlers, "no handler installed; records fall to lastResort"
        fmt = handlers[0].formatter._fmt
        assert "%(levelname)s" in fmt and "%(name)s" in fmt


class TestTheFittedSetIsOneList:
    """``fitted`` names exactly the set a fit uses; a saved fit is scored
    with the set it had. There is no second list describing the set by
    subtraction — that produced a checkpoint indexed by names it lacked."""

    def _build(self, **kw):
        sys.path.insert(0, str(DEMOS))
        try:
            from multi_hallmark_calibrate import build_problem
        finally:
            sys.path.remove(str(DEMOS))
        return build_problem(**kw)

    def test_fitted_names_exactly_the_set(self):
        full = set(self._build().fittables)
        chosen = ("CDKN1A_transcr", "alpha_x_control")
        assert set(chosen) < full
        assert set(self._build(fitted=chosen).fittables) == set(chosen)

    def test_a_name_outside_the_default_set_is_refused(self):
        with pytest.raises(KeyError, match="not in the fitted set"):
            self._build(fitted=("not_a_parameter",))


def test_unscored_run_receives_the_equilibrate_option(monkeypatch, tmp_path):
    from demos import multi_hallmark_calibrate as demo

    monkeypatch.setattr(demo, "SERIES_MATRIX", tmp_path / "missing.txt")
    monkeypatch.setattr(demo, "make_run_dir", lambda name: tmp_path)

    def offline():
        raise OSError("no network")

    monkeypatch.setattr(demo, "fetch_dataset", offline)
    received = {}

    def unscored(equilibrate, out_dir):
        received.update(equilibrate=equilibrate)

    monkeypatch.setattr(demo, "run_unscored", unscored)
    result = CliRunner().invoke(simulate, ["demo", "multi-hallmark", "run"])
    assert result.exit_code == 0, result.output
    assert received == {"equilibrate": False}


def test_screen_runs_the_triage_on_a_bundled_model():
    from demos.models.multi_hallmark import GZ06_SBML_PATH

    result = CliRunner().invoke(
        simulate, ["screen", str(GZ06_SBML_PATH), "--t-end", "5"]
    )
    assert result.exit_code == 0, result.output
    assert result.output.startswith(("[PASS]", "[FLAG]", "[REJECT]"))
    assert "species" in result.output


def test_module_runs_as_a_script():
    import subprocess

    result = subprocess.run(
        [sys.executable, "-m", "hallsim.cli", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "Usage" in result.stdout


def test_handles_lists_where_the_hallmarks_land():
    from demos.models.multi_hallmark import GZ06_SBML_PATH

    result = CliRunner().invoke(simulate, ["handles", str(GZ06_SBML_PATH)])
    assert result.exit_code == 0, result.output
    assert "Telomere Attrition" in result.output
    assert "parameters.alpha_k" in result.output  # Mdm2-mediated p53 loss
    assert "no annotated species matches" in result.output  # e.g. dysbiosis


def test_the_problem_builds_without_the_dataset(monkeypatch, tmp_path):
    # A fresh checkout has no series matrix: the arms carry no observations
    # yet, and the problem still constructs with its fitted set.
    sys.path.insert(0, str(DEMOS))
    try:
        import multi_hallmark_calibrate as demo
    finally:
        sys.path.remove(str(DEMOS))
    monkeypatch.setattr(demo, "SERIES_MATRIX", tmp_path / "missing.txt")
    monkeypatch.setattr(demo, "PLATFORM", tmp_path / "missing_platform.txt")
    chosen = ("CDKN1A_transcr", "alpha_x_control")
    problem = demo.build_problem(fitted=chosen)
    assert set(problem.fittables) == set(chosen)
    assert all(m.shape[1] == 0 for m in problem._arm_data_matrix.values())


@pytest.mark.parametrize("seed", ["17111212x", "PMID17111212"])
def test_a_malformed_seed_is_a_usage_error(seed):
    result = CliRunner().invoke(supply, ["find-papers", "--seed", seed])
    assert result.exit_code == 2
    assert "not a PMID" in result.output


def _expansion_of_two(monkeypatch):
    """One seed whose expansion reaches two papers, and a screen that
    finds a repository in the first; returns the screen's call count."""
    from hallsim.search import citations
    from hallsim.search.literature import Paper
    from hallsim.search.models import ModelCandidate

    def paper(pmid, title, cited_by):
        return Paper(pmid, None, 2020, "J", title, "A", cited_by, None, False)

    reached = tuple(
        citations.Neighbour(
            paper(pmid, title, cited),
            (("PMID:1", "cited-by"),),
            ("europepmc",),
        )
        for pmid, title, cited in (("2", "with code", 3), ("3", "claim", 90))
    )
    repo = ModelCandidate(
        source="github",
        id="a/b",
        name="a/b",
        format="unknown",
        url="https://github.com/a/b",
        curated=False,
        kind="source:matlab",
    )
    screens = []

    def screen(neighbours, **kwargs):
        screens.append(len(list(neighbours)))
        return [dataclasses.replace(reached[0], repositories=(repo,))]

    monkeypatch.setattr(
        citations,
        "expand",
        lambda seeds, **kw: citations.Expansion(
            (paper("1", "seed", 0),),
            {("PMID:1", "cited-by", "europepmc"): 2},
            reached,
        ),
    )
    monkeypatch.setattr(citations, "inspect_neighbours", screen)
    return screens


def test_a_seed_lists_every_paper_reached_without_reading_any(monkeypatch):
    screens = _expansion_of_two(monkeypatch)
    result = CliRunner().invoke(supply, ["find-papers", "--seed", "1"])
    assert result.exit_code == 0, result.output
    assert not screens
    rows = [r for r in result.output.splitlines() if " cites " in r]
    assert ["claim" in r for r in rows] == [True, False]
    assert "with code" in rows[1]


def test_a_seed_keeps_only_reusable_artefacts_when_asked(monkeypatch):
    screens = _expansion_of_two(monkeypatch)
    result = CliRunner().invoke(
        supply, ["find-papers", "--seed", "1", "--neighbours", "artefacts"]
    )
    assert result.exit_code == 0, result.output
    assert screens == [2]
    assert "with code" in result.output and "claim" not in result.output
    assert "https://github.com/a/b" in result.output


def test_composability_reports_on_two_local_models(tmp_path):
    ode = "par k=1\nA'=k*(1-A)\nB'=A-B\ndone\n"
    for name in ("first", "second"):
        (tmp_path / f"{name}.ode").write_text(ode, encoding="utf-8")
    paths = [str(tmp_path / f"{name}.ode") for name in ("first", "second")]
    runner = CliRunner()
    result = runner.invoke(simulate, ["composability", *paths])
    assert result.exit_code == 0, result.output
    assert "first 0 of 2, second 0 of 2" in result.output
    assert "Validation: 0 error(s)" in result.output
    alone = runner.invoke(simulate, ["composability", paths[0]])
    assert alone.exit_code != 0 and "two or more" in alone.output


def test_the_server_starts_from_the_command_named_after_the_project():
    from hallsim.cli import hallsim_cli

    assert set(hallsim_cli.commands) == {"mcp", "simulate", "supply"}
    assert "mcp" not in supply.commands
    result = CliRunner().invoke(hallsim_cli, ["mcp", "--help"])
    assert result.exit_code == 0, result.output
    assert "hallsim mcp" in result.output
