"""The intake gate on a deposit from any repository (hallsim.intake)."""

from hallsim import intake
from hallsim.search import models as search_models

# Two states relaxing to 1; nothing to initialise, nothing that grows.
ODE = "par k=1\nA'=k*(1-A)\nB'=A-B\ndone\n"


def test_a_modeldb_ode_is_triaged_through_the_xpp_importer(
    tmp_path, monkeypatch
):
    ode = tmp_path / "toy.ode"
    ode.write_text(ODE, encoding="utf-8")
    asked = []
    monkeypatch.setattr(
        search_models,
        "model_files",
        lambda mid, src, timeout: asked.append((mid, src)) or [ode],
    )
    v = intake.screen_model("266", "modeldb")
    assert asked == [("266", "modeldb")]
    assert v.name == "modeldb:266"
    assert v.status in ("pass", "flag") and v.escalate
    assert v.n_species == 2 and v.n_parameters == 1
    # XPP carries no unit metadata, so the clock is the caller's guess.
    assert any("time unit" in f for f in v.flags)


def test_a_local_ode_file_takes_the_same_route(tmp_path):
    ode = tmp_path / "toy.ode"
    ode.write_text(ODE, encoding="utf-8")
    v = intake.screen_model(str(ode))
    assert v.name == str(ode) and v.n_species == 2


def test_a_rehosted_biomodels_deposit_is_triaged_as_the_original(
    monkeypatch,
):
    seen = []
    monkeypatch.setattr(
        intake,
        "screen_sbml",
        lambda mid, **kw: seen.append(mid)
        or intake.ScreenVerdict(name=str(mid), status="pass"),
    )
    v = intake.screen_model("BIOMD0000000582_tellurium_x", "biosimulations")
    assert seen == ["BIOMD0000000582"] and v.escalate
    assert search_models.canonical_deposit(157, "biomodels") == (
        157,
        "biomodels",
    )


def test_a_repository_without_a_fetcher_is_unscreenable_not_an_error():
    v = intake.screen_model("a-project", "biosimulations")
    assert v.status == "unscreenable" and not v.escalate
    assert "biosimulations" in v.blockers[0]


def test_a_fetched_sbml_goes_through_the_sbml_gate_under_its_hit_name(
    tmp_path, monkeypatch
):
    sbml = tmp_path / "m.xml"
    sbml.write_text("<sbml/>", encoding="utf-8")
    monkeypatch.setattr(search_models, "model_files", lambda *a: [sbml])
    given = {}
    monkeypatch.setattr(
        intake,
        "screen_sbml",
        lambda mid, **kw: given.update(mid=mid, **kw)
        or intake.ScreenVerdict(name=str(mid), status="flag"),
    )
    v = intake.screen_model("glycolysis1", "jws", t_end=5.0, produces="ATP")
    assert v.name == "jws:glycolysis1" and v.status == "flag"
    assert given["mid"] == str(sbml) and given["t_end"] == 5.0
    assert given["produces"] == "ATP"


def test_a_deposit_with_no_model_file_is_unscreenable(tmp_path, monkeypatch):
    monkeypatch.setattr(
        search_models,
        "model_files",
        lambda *a: [tmp_path / "readme.txt", tmp_path / "run.m"],
    )
    v = intake.screen_model("1", "modeldb")
    assert v.status == "unscreenable"
    assert "readme.txt, run.m" in v.blockers[0]


def test_a_fetch_that_fails_is_unscreenable(monkeypatch):
    def refuse(*a):
        raise OSError("connection refused")

    monkeypatch.setattr(search_models, "model_files", refuse)
    v = intake.screen_model("e/1", "physiome")
    assert v.status == "unscreenable"
    assert v.blockers == ("fetch failed: OSError: connection refused",)


def test_a_deposit_is_written_as_a_path_an_id_or_a_repository_hit(tmp_path):
    ode = tmp_path / "toy.ode"
    ode.write_text(ODE, encoding="utf-8")
    assert intake.parse_deposit("42") == (42, "biomodels")
    assert intake.parse_deposit("BIOMD0000000042") == (
        "BIOMD0000000042",
        "biomodels",
    )
    assert intake.parse_deposit("jws:teusink") == ("teusink", "jws")
    assert intake.parse_deposit(str(ode)) == (str(ode), "biomodels")


def test_models_are_imported_under_names_that_stay_apart(tmp_path):
    """The name is the namespace the model takes when composed, so two
    files with one stem cannot share it."""
    from hallsim.validation import check_composition

    paths = []
    for folder in ("first", "second", "third"):
        (tmp_path / folder).mkdir()
        paths.append(tmp_path / folder / "toy.ode")
        paths[-1].write_text(ODE, encoding="utf-8")
    composites = intake.import_models([str(p) for p in paths])
    assert list(composites) == ["toy", "toy_2", "toy_3"]
    overlap, validation = check_composition(**composites)
    assert overlap.matches == () and overlap.suggested_rewire == {}
    assert overlap.identified == {name: (0, 2) for name in composites}
    assert not validation.errors


def test_a_repository_hit_is_imported_through_its_fetcher(
    tmp_path, monkeypatch
):
    ode = tmp_path / "toy.ode"
    ode.write_text(ODE, encoding="utf-8")
    asked = []
    monkeypatch.setattr(
        search_models,
        "model_files",
        lambda mid, src, timeout: asked.append((mid, src)) or [ode],
    )
    (name,) = intake.import_models(["modeldb:266"])
    assert asked == [("266", "modeldb")] and name == "modeldb_266"
