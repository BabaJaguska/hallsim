"""The search served as MCP tools."""

import asyncio

import pytest

from hallsim.search import fetch, server
from hallsim.search.datasets import DatasetCandidate, Design
from hallsim.search.models import ModelCandidate

fastmcp = pytest.importorskip("fastmcp")


def _call(mcp, tool, **args):
    async def go():
        async with fastmcp.Client(mcp) as client:
            return (await client.call_tool(tool, args)).data

    return asyncio.run(go())


def test_the_tools_are_thin_calls_into_the_search(monkeypatch):
    stated = Design(
        arms=("ctrl", "drug"),
        control="ctrl",
        per_arm=(("ctrl", (0.0, 6.0)), ("drug", (0.0, 6.0, 24.0))),
        time_unit="h",
        n_titles=6,
    )
    hit = DatasetCandidate(
        source="geo",
        accession="GSE1",
        title="a time course",
        kind="Expression profiling by array",
        organism="Homo sapiens",
        n_samples=6,
        platform="GPL1",
        url="u",
        stated=stated,
        curated="GDS1",
    )
    asked = {}

    def find(query, limit=25, sources=None, organism=None):
        asked.update(
            query=query, limit=limit, sources=sources, organism=organism
        )
        return [hit]

    monkeypatch.setattr(server, "search_for_dataset", find)
    monkeypatch.setattr(
        server,
        "search_for_model",
        lambda query, limit=25, sources=None: [
            ModelCandidate("biomodels", "BIOMD1", "p53", "SBML", "u", True)
        ],
    )
    monkeypatch.setattr(
        server,
        "index_notice",
        lambda name: "the jws index is from 2026-10-10" * (name == "jws"),
    )
    mcp = server.build_server()
    names = (
        {t.name for t in asyncio.run(mcp.get_tools()).values()}
        if hasattr(mcp, "get_tools")
        else set()
    )
    data = _call(
        mcp, "find_data", query="p53", limit=3, organism="Homo sapiens"
    )
    assert asked == {
        "query": "p53",
        "limit": 3,
        "sources": None,
        "organism": "Homo sapiens",
    }
    (row,) = data["hits"]
    assert data["notices"] == []
    assert row["accession"] == "GSE1" and row["curated"] == "GDS1"
    assert row["design"]["arms"] == ["ctrl", "drug"]
    assert row["design_summary"] == "2 arms (control: ctrl), 3 timepoints h"
    _call(mcp, "find_data", query="p53", sources=["all"])
    assert set(asked["sources"]) == set(server.SOURCES)
    found = _call(mcp, "find_models", query="p53")
    (model,) = found["hits"]
    assert (model["source"], model["id"]) == ("biomodels", "BIOMD1")
    assert found["notices"] == []
    wide = _call(mcp, "find_models", query="p53", sources=["all"])
    assert wide["notices"] == ["the jws index is from 2026-10-10"]
    monkeypatch.setattr(
        server,
        "search_for_model",
        lambda query, limit=25, sources=None: fetch.Hits(
            [], {"biomodels": "HTTP Error 502"}
        ),
    )
    assert _call(mcp, "find_models", query="p53") == {
        "hits": [],
        "notices": [
            "biomodels gave no answer for 'p53' (HTTP Error 502), which is "
            "not zero hits: ask it again"
        ],
    }
    listed = _call(mcp, "sources")
    assert (
        listed["data_default"][0] == "omicsdi"
        and "geo" in listed["data_default"]
        and listed["models_default"] == ["biomodels"]
        and "biomodels" in listed["models"]
    )
    assert (
        not names
        or {
            "find_data",
            "find_models",
            "dataset_design",
            "paper_datasets",
            "sources",
        }
        <= names
    )


def test_a_dataset_design_is_read_by_accession_kind(monkeypatch):
    monkeypatch.setattr(
        server,
        "gds_subsets",
        lambda acc, timeout=60.0: [
            ("time", "hour 6", ("s1",)),
            ("time", "hour 24", ("s2",)),
            ("agent", "drug", ("s1", "s2")),
        ],
    )
    monkeypatch.setattr(
        server, "geo_by_accession", lambda acc, timeout=30.0: None
    )
    mcp = server.build_server()
    d = _call(mcp, "dataset_design", accession="gds6010")
    assert d["accession"] == "GDS6010" and d["arms"] == ["drug"]
    assert d["per_arm"] == [["drug", [6.0, 24.0]]]
    assert "error" in _call(mcp, "dataset_design", accession="GSE0")


def test_the_framework_tools_open_a_deposit(monkeypatch):
    import pandas as pd

    from hallsim import census_snapshots, intake

    asked = {}

    def triage(model_id, source="biomodels", **kw):
        asked.update(model_id=model_id, source=source, **kw)
        return intake.ScreenVerdict(
            name=f"{source}:{model_id}",
            status="unscreenable",
            blockers=("no fetcher",),
        )

    monkeypatch.setattr(intake, "screen_model", triage)
    table = pd.DataFrame(
        [
            {
                "accession": "BIOMD1",
                "name": "p53 oscillator",
                "stage": "pass",
                "how": "",
                "taxon": "Homo sapiens",
                "kind": "ode",
            },
            {
                "accession": "BIOMD2",
                "name": "p53 Mdm2",
                "stage": "clock",
                "how": "declare the time unit",
                "taxon": "Mus musculus",
                "kind": "ode",
            },
            {
                "accession": "BIOMD3",
                "name": "glycolysis",
                "stage": "clock",
                "how": "declare the time unit",
                "taxon": "Homo sapiens",
                "kind": "ode",
            },
        ]
    )
    table.attrs["snapshot"] = "2026-09-28"
    monkeypatch.setattr(census_snapshots, "shipped_table", lambda p: table)

    from hallsim.agent_tools import framework_tools

    mcp = framework_tools(server.build_server())
    v = _call(
        mcp, "screen_model", model_id="x", source="biosimulations", t_end=3
    )
    assert asked == {
        "model_id": "x",
        "source": "biosimulations",
        "t_end": 3,
        "produces": None,
    }
    assert v["status"] == "unscreenable" and v["escalate"] is False
    # NaN is not JSON; the unset numbers arrive as null.
    assert v["rest_residual"] is None and v["screen"] is None

    import jax.numpy as jnp

    from hallsim.composite import Composite
    from hallsim.process import Port, Process

    class Pool(Process):
        def ports_schema(self):
            return {"x": Port(default=1.0, ontology={"chebi": "CHEBI:15422"})}

        def derivative(self, t, state):
            return {"x": jnp.asarray(0.0)}

    def imported(tokens, **kw):
        return {
            f"biomodel_{t}": Composite(
                processes={"m": Pool()},
                topology={"m": {"x": "m/ATP"}},
                semantic_validation=False,
            )
            for t in tokens
        }

    monkeypatch.setattr(intake, "import_models", imported)
    shared = _call(mcp, "analyze_composability", models=["1", "2", "3"])
    assert shared["models"] == {f"biomodel_{t}": t for t in "123"}
    assert shared["suggested_rewire"] == {
        "biomodel_2/m/ATP": "biomodel_1/m/ATP",
        "biomodel_3/m/ATP": "biomodel_1/m/ATP",
    }
    assert len(shared["matches"]) == 3 and shared["errors"] == []
    assert shared["identified"]["biomodel_1"] == [1, 1]

    found = _call(mcp, "census_models", pattern="p53")
    assert found["snapshot"] == "2026-09-28" and found["n_matching"] == 2
    gated = _call(mcp, "census_models", pattern="p53", stage="clock")
    assert [r["accession"] for r in gated["rows"]] == ["BIOMD2"]
    by_taxon = _call(mcp, "census_models", pattern=".", taxon="mus")
    assert [r["accession"] for r in by_taxon["rows"]] == ["BIOMD2"]
