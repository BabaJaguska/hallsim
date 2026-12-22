"""The data census screens a candidate through nested gates and reports.

Offline: candidates and models are built here; the repositories are
tested in test_datasets.
"""

import json

from hallsim import dataset_census as dc
from hallsim.search.datasets import (
    DatasetCandidate,
    Design,
    Measured,
    original_of,
)

TITLES = [
    "WI38_ETOPOSIDE_D00_REP1",
    "WI38_ETOPOSIDE_D07_REP1",
    "WI38_ETOPOSIDE_D14_REP1",
    "WI38_ETOPOSIDE_RAPAMYCIN_D07_REP1",
    "WI38_ETOPOSIDE_RAPAMYCIN_D14_REP1",
]


def _models():
    return [
        dc.ModelIds(
            "BIOMD1",
            "p53 and ATP",
            frozenset({"P04637"}),
            frozenset({"chebi:15422"}),
            frozenset({"P04637"}),
        ),
        dc.ModelIds(
            "BIOMD2",
            "a metabolite",
            frozenset(),
            frozenset({"chebi:16761"}),
            frozenset(),
        ),
    ]


def _cand(source, measured, **kw):
    base = dict(
        accession="X1",
        title="",
        kind="",
        organism="Homo sapiens",
        n_samples=0,
        platform="",
        url="",
    )
    base.update(kw)
    return DatasetCandidate(source=source, measured=measured, **base)


def test_an_array_time_course_clears_every_gate():
    cand = _cand(
        "geo",
        Measured("expression", True),
        accession="GSE1",
        kind="Expression profiling by array",
        samples=tuple(TITLES),
        n_samples=5,
    )
    row = dc.gate_dataset(cand, _models(), route="geo")
    assert row["timed_evidence"] == "titles" and row["n_timepoints"] == 3
    # every sample is etoposide-treated, so that is the study, not an arm
    assert row["n_arms"] == 2 and row["perturbations"] == ["RAPAMYCIN"]
    assert (row["via"], row["n_models"]) == ("regulon", 1)
    assert row["top_models"][0]["model"] == "BIOMD1"
    assert row["loader"] == "series-matrix" and row["stage"] == "pass"
    assert dc.reason_of(row) == ""


def test_listed_metabolites_pair_directly_and_are_readable():
    cand = _cand(
        "metabolights",
        Measured("metabolomics", False, ("chebi:15422", "chebi:99")),
        accession="MTBLS1",
        factors=("Timepoint", "Treatment:Rapamycin"),
    )
    row = dc.gate_dataset(cand, _models(), route="ebi")
    assert row["timed_evidence"] == "factors"
    assert row["perturbations"] == ["Rapamycin"]
    assert row["via"] == "direct" and row["n_models"] == 1
    assert row["direct_pairs"] == [
        {"model": "BIOMD1", "n_shared": 1, "shared": ["chebi:15422"]}
    ]
    assert row["loader"] == "maf" and row["stage"] == "pass"
    assert dc.reason_of(row) == ""


def test_a_proteome_reads_its_time_course_from_the_text():
    cand = _cand(
        "pride",
        Measured("proteomics", True),
        accession="PXD1",
        summary="Lysates at 0, 6 and 24 h after rapamycin",
    )
    row = dc.gate_dataset(cand, _models(), route="ebi")
    assert row["timed_evidence"] == "text"
    assert (row["via"], row["n_models"]) == ("complete", 1)


def test_timepoints_named_late_in_an_abstract_still_count():
    """An EBI abstract names its sampling times where it gets to them,
    often past the 400th character; the text route reads all of it."""
    prose = "Lysates were prepared from cultured fibroblasts. " * 10
    assert len(prose) > 400
    cand = _cand(
        "pride",
        Measured("proteomics", True),
        accession="PXD2",
        summary=prose + "Cells were harvested 0, 6 and 24 h after rapamycin.",
    )
    row = dc.gate_dataset(cand, _models(), route="ebi")
    assert row["timed_evidence"] == "text"
    assert row["raw"]["summary"] == cand.summary
    # Whether PRIDE deposited a quantification file is not in the
    # enumeration metadata, so the loader is not asserted from the modality.
    assert row["stage"] == "loadable" and row["loader"] == "unchecked"


def test_the_earlier_gates_name_their_reason():
    genotype = dc.gate_dataset(
        _cand("geo", Measured("genotype", True), summary="0, 5, 10 min"),
        _models(),
        route="geo",
    )
    assert genotype["stage"] == "measured"
    assert "genotype" in dc.reason_of(genotype)
    # Two timepoints and two arms is not a time course, but it is a
    # contrast, so it is kept and labelled rather than discarded.
    short = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            samples=(
                "ctrl 0h r1",
                "ctrl 0h r2",
                "ctrl 24h r1",
                "ctrl 24h r2",
                "TNF 0h r1",
                "TNF 0h r2",
                "TNF 24h r1",
                "TNF 24h r2",
            ),
            n_samples=8,
        ),
        _models(),
        route="geo",
    )
    assert not short["dynamics"]
    assert short["contrast"] and short["contrast_kind"] == "course"
    # Kept through matching; it stops at the loader, not at the gate.
    assert short["stage"] == "loadable"
    assert short["perturbed"] and short["control"] == "ctrl"
    lone = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            samples=("one sample",),
            n_samples=1,
        ),
        _models(),
        route="geo",
    )
    assert lone["stage"] == "contrast"
    assert "nothing to divide by" in dc.reason_of(lone)
    unmatched = dc.gate_dataset(
        _cand(
            "metabolights",
            Measured("metabolomics", False, ("chebi:1",)),
            factors=("time",),
        ),
        _models(),
        route="ebi",
    )
    assert unmatched["stage"] == "matched"


def test_a_counts_file_is_a_loader_route():
    seq = dict(kind="Expression profiling by high throughput sequencing")
    named = _cand(
        "geo",
        Measured("expression", True),
        files=("GSE1_raw_counts.txt.gz", "GSE1_RAW.tar"),
        **seq,
    )
    assert dc.loader_of(named) == "counts-file"
    assert dc.loader_of(_cand("geo", Measured("expression", True))) == "none"


def test_a_series_known_only_by_file_types_waits_on_the_names():
    """E-utilities lists a series' supplementary files as type tokens, so a
    counts table and a differential-expression table both read ``TXT``;
    only GEO's own ``COUNTS`` token decides without the names."""
    seq = dict(kind="Expression profiling by high throughput sequencing")
    tokens = _cand(
        "geo", Measured("expression", True), files=("TXT", "XLSX"), **seq
    )
    assert dc.loader_of(tokens) == "unchecked"
    ncbi = _cand(
        "geo", Measured("expression", True), files=("TXT", "COUNTS"), **seq
    )
    assert dc.loader_of(ncbi) == "counts-file"
    # A sparse matrix is called a matrix and is not a table the reader opens.
    sparse = _cand(
        "geo",
        Measured("expression", True),
        files=("GSE1_matrix.mtx.gz", "GSE1_barcodes.tsv.gz"),
        **seq,
    )
    assert dc.loader_of(sparse) == "none"
    pcr = _cand(
        "geo",
        Measured("expression", True),
        files=("TXT",),
        kind="Expression profiling by RT-PCR",
    )
    assert dc.loader_of(pcr) == "none"


def test_the_report_reproduces_from_the_rows(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    rows = [
        dc.gate_dataset(
            _cand(
                "geo",
                Measured("expression", True),
                accession="GSE1",
                kind="Expression profiling by array",
                samples=tuple(TITLES),
                n_samples=5,
            ),
            _models(),
            route="geo",
        ),
        dc.gate_dataset(
            _cand(
                "metabolights",
                Measured("metabolomics", False, ("chebi:15422",)),
                accession="MTBLS1",
                factors=("Timepoint",),
            ),
            _models(),
            route="ebi",
        ),
        dc.gate_dataset(
            _cand("bioimages", Measured("imaging"), accession="S-BIAD1"),
            _models(),
            route="bioimages",
        ),
    ]
    (run / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    (run / "config.json").write_text(
        json.dumps({"routes": ["geo", "ebi"], "n_models": 2}), encoding="utf-8"
    )
    (run / "papers.jsonl").write_text(
        json.dumps(
            {
                "pubmed": "1",
                "models": ["BIOMD1"],
                "pmcid": "PMC1",
                "has_data": True,
                "has_supplement": True,
                "datasets": [
                    {
                        "source": "supplement",
                        "accession": "S-EPMC1",
                        "files": ["a.pdf", "b.xlsx"],
                    }
                ],
                "chemicals": [["chebi:15422", "ATP"]],
                "biomodels": ["BIOMD1"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = dc.write_report(run)
    text = report.read_text(encoding="utf-8")
    assert (
        "## Funnel" in text
        and "route: geo" in text
        and "modality: imaging" in text
    )
    assert "The models' own papers" in text and ".xlsx 1" in text
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["funnel"] == [
        ["listed", 3],
        ["contrast", 2],
        ["measured", 2],
        ["matched", 2],
        ["loadable", 2],
    ]
    assert summary["arms"]["two"] == 1 and summary["timed_unperturbed"] == 1
    pairs = (run / "pairs.csv").read_text(encoding="utf-8").splitlines()
    assert len(pairs) == 2 and "MTBLS1" in pairs[1] and "BIOMD1" in pairs[1]
    assert (run / "funnel.png").exists()
    # Every matched row here has a reader, so there is no gap to draw.
    assert [k for k, _ in summary["narrowing"]] == [
        "a control and a time course",
        "model, data and mapping shipped",
    ]
    assert summary["reader_gap"] == []
    assert not (run / "reader_gap.png").exists()
    failures = (run / "failures.csv").read_text(encoding="utf-8")
    assert "S-BIAD1" in failures and "GSE1" not in failures


def test_rows_screen_again_from_their_raw_part(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    cand = _cand(
        "metabolights",
        Measured("metabolomics", False, ("chebi:15422",)),
        accession="MTBLS1",
        factors=("Timepoint", "Treatment:Rapamycin"),
        summary="a metabolite time course",
    )
    row = dc.gate_dataset(cand, _models(), route="ebi")
    assert dc.candidate_of(row) == cand
    (run / "rows.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    # a model set without the metabolite: the same row no longer matches
    other = [
        dc.ModelIds(
            "BIOMD9", "", frozenset(), frozenset({"chebi:1"}), frozenset()
        )
    ]
    assert dc.regate(run, other) == 1
    again = json.loads((run / "rows.jsonl").read_text(encoding="utf-8"))
    assert again["stage"] == "matched" and again["perturbations"] == [
        "Rapamycin"
    ]
    assert dc.regate(run, _models()) == 1
    assert (
        json.loads((run / "rows.jsonl").read_text(encoding="utf-8"))["stage"]
        == "pass"
    )


def test_a_panel_is_nameable_even_though_it_is_not_a_proteome():
    """A reporter reads one species, so a chosen panel is as nameable as a
    whole proteome; only the route it matches by differs."""
    row = dc.gate_dataset(
        _cand(
            "geo",
            Measured("proteomics", False),
            samples=("ctrl 0h", "ctrl 24h", "ctrl 48h"),
            n_samples=3,
        ),
        _models(),
        route="geo",
    )
    assert row["measured"] and row["matched"]
    assert row["via"] == "panel"


def test_a_binding_assay_reads_a_factor_nearer_than_a_transcript_does():
    row = dc.gate_dataset(
        _cand(
            "geo",
            Measured("binding", True),
            samples=("ctrl 0h", "ctrl 24h", "ctrl 48h"),
            n_samples=3,
        ),
        _models(),
        route="geo",
    )
    assert row["via"] == "occupancy"


def test_an_arrayexpress_mirror_collapses_onto_its_geo_original(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    mirror = dc.gate_dataset(
        _cand(
            "biostudies-arrayexpress",
            Measured("expression", True),
            accession="E-GEOD-777",
            factors=("time",),
        ),
        _models(),
        route="ebi",
    )
    original = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            accession="GSE777",
            factors=("time",),
        ),
        _models(),
        route="geo",
    )
    (run / "rows.jsonl").write_text(
        json.dumps(mirror) + "\n" + json.dumps(original) + "\n",
        encoding="utf-8",
    )
    df = dc.load_rows(run)
    assert len(df) == 1
    # The GEO row survives, because that is the one a reader can open.
    assert df.iloc[0]["source"] == "geo"
    assert original_of("biostudies-arrayexpress", "E-GEOD-777") == (
        "geo",
        "GSE777",
    )
    assert original_of("geo", "GSE777") == ("geo", "GSE777")


def test_the_file_list_decides_the_loader_where_a_modality_cannot():
    """ArrayExpress labels deposits processed while mostly shipping raw
    per-sample arrays, and a third ship no data at all, so the modality
    cannot name a reader."""
    raw = _cand(
        "biostudies-arrayexpress",
        Measured("expression", True),
        files=("E-MEXP-1-raw-data-1.txt", "sample1.cel"),
    )
    processed = _cand(
        "biostudies-arrayexpress",
        Measured("expression", True),
        files=("arrayexpress_counts.txt",),
    )
    sparse = _cand(
        "biostudies-arrayexpress",
        Measured("expression", True),
        files=("E-MTAB-1.matrix.mtx.gz",),
    )
    unknown = _cand("biostudies-arrayexpress", Measured("expression", True))
    assert dc.loader_of(raw) == "none"
    assert dc.loader_of(processed) == "counts-file"
    assert dc.loader_of(sparse) == "none"
    assert dc.loader_of(unknown) == "unchecked"

    with_mztab = _cand(
        "pride", Measured("proteomics", True), files=("study.mzTab",)
    )
    ids_only = _cand(
        "pride", Measured("proteomics", True), files=("run.mzid", "run.mgf")
    )
    assert dc.loader_of(with_mztab) == "mztab"
    assert dc.loader_of(ids_only) == "none"
    assert "mztab" in dc.READABLE
    assert "unchecked" not in dc.READABLE


def test_a_perturbation_at_one_timepoint_is_a_contrast():
    """Every reader returns a fold change between two groups, so a
    perturbed arm beside a control is usable even with no time axis. Gating
    on three timepoints discarded nine such deposits for every one kept."""
    row = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            samples=("ctrl rep1", "ctrl rep2", "TNF rep1", "TNF rep2"),
            n_samples=4,
        ),
        _models(),
        route="geo",
    )
    assert row["contrast_kind"] == "arms"
    assert row["contrast"] and not row["dynamics"]
    assert row["measured"] and row["matched"]


def test_dynamics_is_recorded_beside_the_contrast():
    row = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            samples=tuple(TITLES),
            n_samples=5,
        ),
        _models(),
        route="geo",
    )
    assert row["contrast_kind"] == "dynamics" and row["dynamics"]


def test_an_arm_per_sample_is_not_a_contrast():
    """Labels that give nearly one arm per sample are parsed tokens, not
    conditions, and an arm holding one sample cannot be contrasted."""
    row = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            samples=("P01 A1", "P02 B2", "P03 C3", "P04 D4"),
            n_samples=4,
        ),
        _models(),
        route="geo",
    )
    assert row["n_arms"] == 4 and row["n_samples"] == 4
    assert row["contrast_kind"] == "" and not row["contrast"]


def test_replication_is_counted_in_subjects_not_samples():
    """Three brain regions from ten mice is ten independent units, not
    thirty: scoring it as thirty is how an effect appears that is not
    there."""
    from hallsim.search.datasets import Design

    thirty_samples_ten_mice = Design(
        arms=("flight", "ground"),
        per_arm=(("flight", ()), ("ground", ())),
        n_titles=30,
        n_subjects=10,
    )
    assert dc._replicated(thirty_samples_ten_mice)

    six_arms_ten_mice = Design(
        arms=tuple(f"arm{i}" for i in range(6)),
        per_arm=tuple((f"arm{i}", ()) for i in range(6)),
        n_titles=30,
        n_subjects=10,
    )
    # Six arms over ten animals cannot hold two subjects each.
    assert not dc._replicated(six_arms_ten_mice)
    # Counting the thirty samples instead would have let it through.
    assert dc._replicated(
        Design(
            arms=six_arms_ten_mice.arms,
            per_arm=six_arms_ten_mice.per_arm,
            n_titles=30,
        )
    )


def test_deposits_sharing_subjects_are_one_experiment():
    """One mission's animals, assayed per tissue, arrive as one accession
    each; counting them separately multiplies the apparent evidence."""
    groups = dc.shared_subjects(
        {
            "OSD-563": ("RR-10_FL-01", "RR-10_FL-03"),
            "OSD-564": ("RR-10_FL-01", "RR-10_FL-03"),
            "OSD-612": ("RR-10_FL-01", "RR-10_FL-03"),
            "OSD-613": ("RRRM2_A", "RRRM2_B"),
            "GSE1": (),
        }
    )
    assert groups == [("OSD-563", "OSD-564", "OSD-612")]


def test_a_cross_species_match_is_named_not_hidden():
    """A mouse series matched to a human-annotated model goes through an
    ortholog step that the identifiers do not show, so the route says so."""
    human = dc.ModelIds(
        "BIOMD1",
        "",
        frozenset({"P04637"}),
        frozenset(),
        frozenset({"P04637"}),
        "Homo sapiens",
    )
    mouse_data = _cand(
        "geo",
        Measured("expression", True),
        samples=("ctrl 0h", "ctrl 24h", "ctrl 48h"),
        n_samples=3,
        organism="Mus musculus",
    )
    row = dc.gate_dataset(mouse_data, [human], route="geo")
    assert row["via"] == "regulon" and row["species"] == "ortholog"

    human_data = _cand(
        "geo",
        Measured("expression", True),
        samples=("ctrl 0h", "ctrl 24h", "ctrl 48h"),
        n_samples=3,
        organism="Homo sapiens",
    )
    assert (
        dc.gate_dataset(human_data, [human], route="geo")["species"] == "same"
    )


def test_a_metabolite_identity_carries_no_species_step():
    """ATP is ATP in every organism, so a ChEBI match needs no ortholog."""
    model = dc.ModelIds(
        "BIOMD1",
        "",
        frozenset(),
        frozenset({"chebi:15422"}),
        frozenset(),
        "Homo sapiens",
    )
    row = dc.gate_dataset(
        _cand(
            "metabolights",
            Measured("metabolomics", False, ("chebi:15422",)),
            factors=("Timepoint",),
            organism="Mus musculus",
        ),
        [model],
        route="ebi",
    )
    assert row["via"] == "direct" and row["species"] == "n/a"


def test_the_same_species_count_is_what_informs_not_the_best_case():
    """A row matching many deposits of which few share its organism has not
    been matched within species; reporting the best case would say it had."""
    models = [
        dc.ModelIds(
            "H1",
            "",
            frozenset({"P04637"}),
            frozenset(),
            frozenset({"P04637"}),
            "Homo sapiens",
        ),
        dc.ModelIds(
            "H2",
            "",
            frozenset({"P04637"}),
            frozenset(),
            frozenset({"P04637"}),
            "Homo sapiens",
        ),
        dc.ModelIds(
            "M1",
            "",
            frozenset({"P04637"}),
            frozenset(),
            frozenset({"P04637"}),
            "Mus musculus",
        ),
    ]
    row = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            samples=("ctrl 0h", "ctrl 24h", "ctrl 48h"),
            n_samples=3,
            organism="Mus musculus",
        ),
        models,
        route="geo",
    )
    assert row["n_models"] == 3
    assert row["n_same_species"] == 1


def test_a_course_with_one_sample_per_cell_is_not_replicated():
    """Two timepoints and two arms is four cells; four samples fill them
    with one each, and one sample per cell is no replicate."""
    row = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            samples=("ctrl 0h", "ctrl 24h", "TNF 0h", "TNF 24h"),
            n_samples=4,
        ),
        _models(),
        route="geo",
    )
    assert row["n_arms"] == 2 and row["n_timepoints"] == 2
    assert row["contrast_kind"] == "" and not row["contrast"]


def test_a_listed_protein_matches_by_accession():
    """A deposit naming UniProt accessions pairs with a model carrying
    them, in one spelling on both sides."""
    row = dc.gate_dataset(
        _cand(
            "pride",
            Measured("proteomics", False, ("uniprot:P04637",)),
            factors=("time",),
        ),
        _models(),
        route="ebi",
    )
    assert row["via"] == "direct"
    assert row["direct_pairs"][0]["shared"] == ["uniprot:p04637"]


def test_imaging_is_measured_but_matches_nothing():
    row = dc.gate_dataset(
        _cand("bioimages", Measured("imaging"), summary="0, 5, 10 min"),
        _models(),
        route="bioimages",
    )
    assert row["measured"] and not row["matched"]
    assert row["via"] == "none"


def test_a_mirror_survives_a_regate(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    row = dc.gate_dataset(
        _cand(
            "osdr",
            Measured("expression", True),
            accession="OSD-115",
            mirrors="E-GEOD-12647",
            factors=("time",),
        ),
        _models(),
        route="osdr",
    )
    assert row["mirrors"] == "E-GEOD-12647"
    assert dc.candidate_of(row).mirrors == "E-GEOD-12647"
    (run / "rows.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert dc.regate(run, _models()) == 1
    again = json.loads((run / "rows.jsonl").read_text(encoding="utf-8"))
    assert again["mirrors"] == "E-GEOD-12647"
    assert original_of("osdr", "OSD-115", "E-GEOD-12647") == (
        "geo",
        "GSE12647",
    )
    assert original_of("osdr", "OSD-9", "E-MTAB-77") == (
        "biostudies-arrayexpress",
        "E-MTAB-77",
    )


def test_osdr_reads_only_genelab_counts():
    """GeneLab's differential-expression table matches the generic
    counts-file pattern and would be read as counts; only the pipeline's
    counts files are a known layout."""
    assert (
        dc._osdr_loader(
            ("GLDS-1_rna_seq_STAR_Unnormalized_Counts_GLbulkRNAseq.csv",)
        )
        == "glbulkrnaseq"
    )
    assert (
        dc._osdr_loader(
            ("GLDS-1_rna_seq_differential_expression_GLbulkRNAseq.csv",)
        )
        == "none"
    )
    assert dc._osdr_loader(()) == "none"


def test_rows_from_earlier_gates_are_refused_not_misread():
    import pandas as pd
    import pytest

    old = pd.DataFrame(
        [{"timed": True, "measured": True, "matched": True, "loadable": True}]
    )
    with pytest.raises(ValueError, match="regate"):
        dc.funnel(old)


def test_a_same_species_deposit_outranks_a_richer_foreign_one():
    """The ortholog step is a cost; the ranking pays it only when no
    deposit of the dataset's own organism is there."""
    human = dc.ModelIds(
        "H1",
        "",
        frozenset({"P04637", "P42345"}),
        frozenset(),
        frozenset({"P04637", "P42345"}),
        "Homo sapiens",
    )
    mouse = dc.ModelIds(
        "M1",
        "",
        frozenset({"P04637"}),
        frozenset(),
        frozenset({"P04637"}),
        "Mus musculus",
    )
    row = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            samples=("ctrl 0h", "ctrl 24h", "ctrl 48h"),
            n_samples=3,
            organism="Mus musculus",
        ),
        [human, mouse],
        route="geo",
    )
    assert row["top_models"][0]["model"] == "M1"
    assert row["species"] == "same" and row["n_same_species"] == 1
    # With no mouse deposit at all, the pairing crosses species and says so.
    alone = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            samples=("ctrl 0h", "ctrl 24h", "ctrl 48h"),
            n_samples=3,
            organism="Mus musculus",
        ),
        [human],
        route="geo",
    )
    assert alone["species"] == "ortholog"


def test_a_regate_can_settle_an_unchecked_loader(tmp_path, monkeypatch):
    """The file list decides the loader for these sources and enumeration
    carries none, so one request per deposit settles it — and the list is
    kept, so it is fetched once."""
    run = tmp_path / "run"
    run.mkdir()
    row = dc.gate_dataset(
        _cand(
            "pride",
            Measured("proteomics", True),
            accession="PXD1",
            summary="Lysates at 0, 6 and 24 h after rapamycin",
        ),
        _models(),
        route="ebi",
    )
    assert row["loader"] == "unchecked"
    (run / "rows.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    calls = []

    def fake(cand, *, timeout=60.0):
        calls.append(cand.accession)
        return ("results.mzTab", "run.raw")

    monkeypatch.setattr(dc, "study_files", fake)
    assert dc.regate(run, _models(), with_files=True) == 1
    again = json.loads((run / "rows.jsonl").read_text(encoding="utf-8"))
    assert again["loader"] == "mztab" and again["stage"] == "pass"
    assert again["raw"]["files"] == ["results.mzTab", "run.raw"]
    # Fetched once: the second pass finds the list already in the row.
    dc.regate(run, _models(), with_files=True)
    assert calls == ["PXD1"]


def test_file_lists_are_fetched_only_where_a_loader_waits_on_them(
    tmp_path, monkeypatch
):
    """A row that failed an earlier gate would not use its file list, and a
    mirror's original is the row that is kept."""
    run = tmp_path / "run"
    run.mkdir()
    waiting = dc.gate_dataset(
        _cand(
            "pride",
            Measured("proteomics", True),
            accession="PXD1",
            summary="Lysates at 0, 6 and 24 h after rapamycin",
        ),
        _models(),
        route="ebi",
    )
    untimed = dc.gate_dataset(
        _cand("pride", Measured("proteomics", True), accession="PXD2"),
        _models(),
        route="ebi",
    )
    mirror = dc.gate_dataset(
        _cand(
            "biostudies-arrayexpress",
            Measured("expression", True),
            accession="E-GEOD-5",
            factors=("time",),
        ),
        _models(),
        route="ebi",
    )
    original = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            accession="GSE5",
            samples=tuple(TITLES),
            n_samples=5,
        ),
        _models(),
        route="geo",
    )
    assert waiting["loader"] == "unchecked"
    assert untimed["stage"] == "contrast"
    asked = []
    monkeypatch.setattr(
        dc,
        "study_files",
        lambda c, *, timeout=15.0: asked.append(c.accession) or (),
    )
    # With its GEO original listed, the mirror is skipped.
    (run / "rows.jsonl").write_text(
        "".join(
            json.dumps(r) + "\n" for r in (waiting, untimed, mirror, original)
        ),
        encoding="utf-8",
    )
    dc.regate(run, _models(), with_files=True)
    assert asked == ["PXD1"]
    # Without it, the mirror is the only copy there is, and is fetched.
    asked.clear()
    (run / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in (untimed, mirror)),
        encoding="utf-8",
    )
    dc.regate(run, _models(), with_files=True)
    assert asked == ["E-GEOD-5"]


def test_a_row_screened_under_an_older_loader_rule_is_still_fetched(
    tmp_path, monkeypatch
):
    """The row stores the verdict of the rule that screened it last; the
    selector applies today's rule, so a series that read ``none`` when
    tokens were taken as names is fetched once the rule says it waits."""
    run = tmp_path / "run"
    run.mkdir()
    row = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            accession="GSE9",
            kind="Expression profiling by high throughput sequencing",
            files=("TXT", "XLSX"),
            samples=tuple(TITLES),
            n_samples=5,
        ),
        _models(),
        route="geo",
    )
    assert row["stage"] == "loadable" and row["loader"] == "unchecked"
    # The older rule took the ``RPKM`` token for a counts file and passed
    # the row; the stored stage and loader are that rule's, not today's.
    row["stage"], row["loader"] = "pass", "counts-file"
    (run / "rows.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    def fake(cand, *, timeout=60.0):
        return ("GSE9_gene_counts.txt.gz", "GSE9_RAW.tar")

    monkeypatch.setattr(dc, "study_files", fake)
    dc.regate(run, _models(), with_files=True)
    again = json.loads((run / "rows.jsonl").read_text(encoding="utf-8"))
    assert again["loader"] == "counts-file" and again["stage"] == "pass"


# --- a source that states its design, and the rows of one deposit ---------


def test_a_stated_design_reaches_the_row_and_survives_a_regate():
    stated = Design(
        arms=("condition1",),
        per_arm=(("condition1", (0.0, 2.5, 5.0, 10.0)),),
        n_titles=48,
    )
    cand = _cand(
        "petab",
        Measured("targeted", False, ("uniprot:P04637",)),
        accession="Boehm_JProteomeRes2014",
        organism="Homo sapiens",
        stated=stated,
    )
    row = dc.gate_dataset(cand, _models(), route="petab")
    assert row["timed_evidence"] == "stated"
    assert row["contrast_kind"] == "dynamics" and row["n_timepoints"] == 4
    assert row["measured"] and row["n_models"] >= 1
    # `PetabDataset` reads a measurement table, so the deposit clears the
    # reader gate too; before it existed the row stopped at `loadable`.
    assert row["loader"] == "petab" and row["stage"] == "pass"
    assert row["loadable"]
    again = dc.candidate_of(row)
    assert again.stated == stated and again.design.time_course


def test_the_report_keeps_the_row_of_a_deposit_that_saw_the_most(tmp_path):
    import json

    plain = _cand(
        "geo",
        Measured("expression", True),
        accession="GSE66597",
        kind="Expression profiling by array",
    )
    curated = _cand(
        "geo",
        Measured("expression", True),
        accession="GSE66597",
        kind="Expression profiling by array",
        curated="GDS6010",
        factors=("time", "infection"),
        stated=Design(
            arms=("H5N1", "control"),
            control="control",
            per_arm=(
                ("H5N1", (6.0, 12.0, 24.0)),
                ("control", (6.0, 12.0, 24.0)),
            ),
            time_unit="h",
            n_titles=18,
        ),
    )
    rows = [
        dc.gate_dataset(plain, _models(), route="geo"),
        dc.gate_dataset(curated, _models(), route="gds"),
    ]
    assert (
        rows[0]["contrast_kind"] == ""
        and rows[1]["contrast_kind"] == "dynamics"
    )
    (tmp_path / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    df = dc.load_rows(tmp_path)
    assert len(df) == 1
    assert (
        df.iloc[0]["route"] == "gds"
        and df.iloc[0]["contrast_kind"] == "dynamics"
    )


def test_a_route_writes_what_it_saw(tmp_path):
    sink = dc._Sink(tmp_path)
    cand = _cand("geo", Measured("expression", True), accession="GSE1")
    sink.write({"route": "geo", "source": "geo", "accession": "GSE1"})
    assert sink.has("geo", cand) and not sink.has("gds", cand)
    assert dc._Sink(tmp_path).has("geo", cand)


def test_the_cli_offers_every_route():
    from hallsim.cli import census_data_run

    (routes,) = [p for p in census_data_run.params if p.name == "routes"]
    assert list(routes.type.choices) == list(dc.ROUTES)


def test_a_targeted_panel_is_nameable():
    assert dc.nameable(Measured("targeted", False, ("uniprot:P04637",)))
    assert (
        dc.loader_of(
            _cand("biomodels", Measured("targeted", False), accession="BIOMD1")
        )
        == "table"
    )


def test_a_geo_copy_of_an_encode_experiment_collapses_onto_it(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    encode = dc.gate_dataset(
        _cand(
            "encode",
            Measured("expression", True),
            accession="ENCSR134JRE",
            stated=Design(
                arms=("TARDBP", "control"), control="control", n_titles=4
            ),
            copies=("GSE80859",),
        ),
        _models(),
        route="encode",
    )
    geo = dc.gate_dataset(
        _cand(
            "geo",
            Measured("expression", True),
            accession="GSE80859",
            samples=("shRNA RNA-seq rep1", "shRNA RNA-seq rep2"),
        ),
        _models(),
        route="geo",
    )
    assert encode["copies"] == ["GSE80859"]
    assert dc.candidate_of(encode).copies == ("GSE80859",)
    # Listed after its copy, so it is the rule and not the order that wins.
    (run / "rows.jsonl").write_text(
        json.dumps(geo) + "\n" + json.dumps(encode) + "\n", encoding="utf-8"
    )
    df = dc.load_rows(run)
    assert list(df["accession"]) == ["ENCSR134JRE"]


def test_the_encode_route_streams_each_experiment_once(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    cand = _cand(
        "encode",
        Measured("expression", True),
        accession="ENCSR134JRE",
        stated=Design(
            arms=("TARDBP", "control"), control="control", n_titles=4
        ),
        copies=("GSE80859",),
    )
    monkeypatch.setattr(
        dc, "iter_encode", lambda organisms: iter([cand, cand])
    )
    sink = dc._Sink(run)
    dc._run_stream(
        run,
        _models(),
        sink,
        route="encode",
        cands=dc.STREAMS["encode"](None, ("Homo sapiens",)),
    )
    rows = [
        json.loads(line)
        for line in (run / "rows.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [(r["route"], r["accession"]) for r in rows] == [
        ("encode", "ENCSR134JRE")
    ]
    assert rows[0]["control"] == "control" and rows[0]["n_arms"] == 2
    assert (run / "route.encode.done").exists()
    # Listed before GEO, which copies these experiments without their design.
    assert dc.ROUTES.index("encode") < dc.ROUTES.index("geo")
