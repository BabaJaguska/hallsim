"""The tools that open a search hit, for an agent: what role a species plays
in a deposit, the intake screen, what deposits share before they are
composed, and the shipped census tables.

:func:`framework_tools` registers them on a server from
:func:`hallsim.search.server.build_server`, which stays free of the
framework so the search package can be lifted out whole. Composing and
simulating need a live Python object and stay in code.
"""

from __future__ import annotations


def _number(x) -> float | None:
    """A float for JSON: NaN and the infinities become ``None``."""
    x = float(x)
    return x if x == x and abs(x) != float("inf") else None


def verdict_record(verdict) -> dict:
    """A screen verdict as a dictionary, its numerical part as text."""
    return {
        "name": verdict.name,
        "status": verdict.status,
        "escalate": verdict.escalate,
        "blockers": list(verdict.blockers),
        "flags": list(verdict.flags),
        "n_species": verdict.n_species,
        "n_parameters": verdict.n_parameters,
        "time_unit_declared": verdict.time_unit_declared,
        "annotation_coverage": _number(verdict.annotation_coverage),
        "rest_residual": _number(verdict.rest_residual),
        "screen": None if verdict.screen is None else str(verdict.screen),
    }


def composition_record(models: dict, overlap, validation) -> dict:
    """A composability report and the validation of its merge as a
    dictionary; ``models`` is ``{namespace: deposit}``."""
    return {
        "models": models,
        "identified": {k: list(v) for k, v in overlap.identified.items()},
        "matches": [
            {
                "identifier": f"{m.namespace}:{m.identifier}",
                "path_a": m.path_a,
                "path_b": m.path_b,
                "conflict": None if m.conflict is None else list(m.conflict),
            }
            for m in overlap.matches
        ],
        "suggested_rewire": dict(overlap.suggested_rewire),
        "related": [
            {
                "identifier": f"{r.namespace}:{r.identifier}",
                "paths_a": [list(p) for p in r.paths_a],
                "paths_b": [list(p) for p in r.paths_b],
            }
            for r in overlap.related
        ],
        "errors": [r.message for r in validation.errors],
        "warnings": [r.message for r in validation.warnings],
    }


def framework_tools(mcp):
    """Register ``species_roles``, ``screen_model``,
    ``analyze_composability``, ``census_models`` and ``census_datasets`` on
    ``mcp`` and return it. The names follow the workflow's stages:
    ``screen_model`` is what ``simulate screen`` runs and
    ``analyze_composability`` what ``simulate composability`` runs."""
    from hallsim.census_snapshots import (
        find_shipped_datasets,
        find_shipped_models,
    )

    @mcp.tool
    def species_roles(
        model_ids: list[str], pattern: str, roles: list[str] | None = None
    ) -> list[dict]:
        """What role each species matching ``pattern`` (a regex against
        species ids and names) plays in each deposit (BioModels accessions,
        ``jws:`` slugs or ``PMC`` ids from find_models): produces, consumes,
        reads (a modifier or rate-law symbol) or input (boundary or
        constant). ``status`` is ``match`` where one plays any of ``roles``
        (default all). A consumer or reader is the downstream half of a
        composite; the producer is an edge to attach."""
        from dataclasses import asdict

        from hallsim import candidates

        return [
            asdict(r)
            for r in candidates.species_roles(
                model_ids, pattern, roles=tuple(roles or candidates.ROLES)
            )
        ]

    @mcp.tool
    def screen_model(
        model_id: str,
        source: str = "biomodels",
        t_end: float | None = None,
        produces: str | None = None,
    ) -> dict:
        """Screen one deposit on its own before it joins a composite:
        import it and run the intake gate on it, from any
        repository find_models lists: ``source`` is the hit's source
        (biomodels, jws, modeldb, physiome, biosimulations, europepmc) and
        ``model_id`` its id. ``status`` is ``pass``; ``flag`` (it runs, and
        each flag says what to do); ``reject`` (it will not import, or
        produced no usable trajectory); or ``unscreenable`` (it could not be
        fetched, or holds no readable model file, so nothing is known about
        the model). ``t_end`` is the solo solve window in the model's own
        time unit, by default the deposit's authored SED-ML horizon or 10;
        ``produces`` is a regex for a quantity the deposit must emit.
        Imports and solves the model, so a call takes seconds to minutes."""
        from hallsim import intake

        return verdict_record(
            intake.screen_model(
                model_id, source, t_end=t_end, produces=produces
            )
        )

    @mcp.tool
    def analyze_composability(models: list[str]) -> dict:
        """What two or more deposits share, and whether they compose as
        they are. ``models`` are BioModels ids, or ``source:id`` for a hit
        from another repository (``jws:teusink``).
        ``matches`` are species every pair annotates as the same entity;
        ``suggested_rewire`` merges them, first model canonical, and is
        what ``Composite(rewire=...)`` takes when the models are composed
        under the names in ``models``. A match with a ``conflict`` cannot
        share one path and says why. ``related`` identifiers are shared
        under a weaker relation and are never merged. ``errors`` and
        ``warnings`` are what validation finds on the models merged as
        suggested: units, time units and ontology that disagree; feedback
        loops, duplicated mechanisms, inputs nothing writes. Models with
        nothing in common need a coupling edge, which is a claim about
        mechanism and is not looked for here."""
        from hallsim import intake
        from hallsim.validation import check_composition

        composites = intake.import_models(models)
        overlap, validation = check_composition(**composites)
        return composition_record(
            dict(zip(composites, models)), overlap, validation
        )

    mcp.tool(find_shipped_models, name="census_models")
    mcp.tool(find_shipped_datasets, name="census_datasets")
    return mcp
