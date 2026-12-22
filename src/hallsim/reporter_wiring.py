"""Reporter wiring validation — is a transcript reporter faithful to the
mechanistic node it reads?

A bulk-transcript measurement can faithfully track only a quantity that is
itself transcriptionally coupled: a transcription factor's activity read
off one of its target genes, or a modeled transcript. A metabolite, a
physical structure (organelle mass, protein complex), or a non-TF
protein/kinase activity mapped onto a gene is a category error — a
transcript cannot follow a phospho-level or a mitochondrial mass.

Classification is objective, from data the framework already retains plus
vendored reference tables — not a hand-maintained keyword list:

- molecular *kind* from each species' SBML MIRIAM annotation
  (:attr:`hallsim.process.Port.ontology`: ChEBI ⇒ metabolite, UniProt ⇒
  protein, GO aspect ⇒ physical vs process) via ``data/ontology/``,
- TF identity, target membership and sign from a vendored CollecTRI
  snapshot (``data/collectri/``), crosswalked UniProt→symbol.

The residual the annotations cannot resolve — a phospho/active *form*
distinction (``mTORC1_pS2448`` annotates as the TORC1 complex, not its
active state) — is flagged low-confidence, never silently asserted.
"""

from __future__ import annotations

import os
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path

import pandas as pd

from hallsim.store import as_paths
from hallsim.process import IDENTITY, PortRole

log = logging.getLogger(__name__)


def _data_dir() -> Path:
    """Vendored reference-table root, or ``HALLSIM_DATA_DIR`` when set."""
    env = os.environ.get("HALLSIM_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parent / "reference"


def _read_table(*parts: str, **kwargs):
    """A vendored reference table, or ``None`` if absent — reporter wiring
    warns by default, so a stripped install loses the cross-check, not the
    run."""
    path = _data_dir().joinpath(*parts)
    try:
        return pd.read_csv(path, **kwargs)
    except (FileNotFoundError, NotADirectoryError):
        log.warning(
            "reference table %s not found; the checks that need it are "
            "skipped. Regenerate with scripts/build_reference_tables.py or "
            "point HALLSIM_DATA_DIR at a copy.",
            path,
        )
        return None


_PHOSPHO = re.compile(r"_p[STY]\d")


class ObservableKind(Enum):
    TRANSCRIPT = "transcript"
    PROTEIN = "protein"
    METABOLITE = "metabolite"
    PHYSICAL = "physical"  # GO cellular_component: complex / organelle / mass
    PROCESS = "process"  # GO biological_process / molecular_function
    UNKNOWN = "unknown"


# ── Vendored reference tables ──────────────────────────────────────


@lru_cache(maxsize=1)
def _go_aspect() -> dict[str, str]:
    df = _read_table("ontology", "go_aspect.tsv", sep="\t")
    return {} if df is None else dict(zip(df.go_id, df.aspect))


@lru_cache(maxsize=1)
def _uniprot_symbol() -> dict[str, tuple[str, str]]:
    """UniProt accession → (gene symbol, NCBI taxon id)."""
    df = _read_table("ontology", "uniprot_symbol.tsv", sep="\t", dtype=str)
    if df is None:
        return {}
    return {
        a: (s, t)
        for a, s, t in zip(df.uniprot, df.symbol, df.taxon)
        if pd.notna(s)
    }


@lru_cache(maxsize=1)
def _orthologs() -> dict[str, str]:
    """Mouse gene symbol → human ortholog symbol (MGI), one-to-one only.

    MGI lists a mouse gene once per human ortholog, so a family like the MHC
    class I locus has several rows. Keeping the last silently resolved every
    one of them to whichever sorted last — a pseudogene, in that case — so an
    ambiguous symbol is dropped instead and reported as unresolved.
    """
    df = _read_table(
        "ontology", "ortholog_mouse_human.tsv", sep="\t", dtype=str
    )
    if df is None:
        return {}
    counts = df.mouse_symbol.value_counts()
    one_to_one = df[df.mouse_symbol.map(counts).eq(1)]
    dropped = int(len(counts) - len(one_to_one))
    if dropped:
        log.info(
            "%d of %d mouse symbols map to more than one human ortholog and "
            "are left unresolved rather than collapsed.",
            dropped,
            len(counts),
        )
    return dict(zip(one_to_one.mouse_symbol, one_to_one.human_symbol))


@lru_cache(maxsize=1)
def _collectri() -> tuple[frozenset, dict, dict]:
    """(TF symbols, {(tf, target): sign}, {target: {tf: sign}})."""
    df = _read_table("collectri", "collectri_human.tsv", sep="\t")
    if df is None:
        return frozenset(), {}, {}
    edges = {
        (t, g): int(w) for t, g, w in zip(df.source, df.target, df.weight)
    }
    regulators: dict[str, dict[str, int]] = {}
    for (tf, g), w in edges.items():
        regulators.setdefault(g, {})[tf] = w
    return frozenset(df.source.unique()), edges, regulators


def _human_symbol(uniprot: str) -> tuple[str | None, str | None]:
    """Human gene symbol for a UniProt accession, plus a miss flag.

    Human accessions map directly; mouse accessions map through the MGI
    ortholog table. Returns ``(symbol, None)`` when resolved, or
    ``(None, "uniprot-missing")`` / ``(symbol, "ortholog-missing")`` so a
    stale snapshot surfaces instead of degrading silently.
    """
    rec = _uniprot_symbol().get(uniprot)
    if rec is None:
        return None, "uniprot-missing"
    sym, taxon = rec
    if taxon == "9606":
        return sym.upper(), None
    human = _orthologs().get(sym)
    if human:
        return human.upper(), None
    return sym.upper(), "ortholog-missing"


# ── Ontology resolution over a composite ───────────────────────────


def store_annotation_map(composite) -> dict[str, tuple]:
    """``store_path → annotations`` for every annotated path: each
    ``(qualifier, namespace, identifier)`` any port at the path carries, in
    the order met."""
    found: dict[str, tuple] = {}
    for pname, proc in composite.processes.items():
        topo = composite.topology[pname]
        for port_name, port in proc.ports_schema().items():
            notes = port.annotations
            if not notes:
                continue
            entry = topo.get(port_name, f"{pname}/{port_name}")
            for path in as_paths(entry):
                seen = found.get(path)
                # One annotated port per path is the usual case, and it
                # keeps its tuple as it is.
                found[path] = (
                    notes
                    if seen is None or seen == notes
                    else tuple(dict.fromkeys(seen + tuple(notes)))
                )
    return found


def ontology_under(annotations, qualifiers=(IDENTITY,)) -> dict[str, str]:
    """``{namespace: identifier}`` over the annotations held under one of
    ``qualifiers`` (``None``: any), an identity before a weaker relation
    and otherwise the first per namespace. Namespaces are lower-cased so
    ``GO``/``go`` collapse."""
    out: dict[str, str] = {}
    if qualifiers is None or IDENTITY in qualifiers:
        for qualifier, namespace, identifier in annotations:
            if qualifier == IDENTITY:
                out.setdefault(namespace.lower(), identifier)
    if qualifiers is None or qualifiers != (IDENTITY,):
        for qualifier, namespace, identifier in annotations:
            if qualifier != IDENTITY and (
                qualifiers is None or qualifier in qualifiers
            ):
                out.setdefault(namespace.lower(), identifier)
    return out


def store_ontology_map(composite, qualifiers=(IDENTITY,)) -> dict[str, dict]:
    """``store_path → {namespace: identifier}`` for every path annotated
    under one of ``qualifiers``.

    The default is what each path *is*, which is all an identity join may
    read. ``qualifiers=None`` takes every relation the source states — a
    form of the entry, a complex holding it, the gene encoding it — for a
    search or a recommendation that a person then reviews.
    """
    return {
        path: ont
        for path, notes in store_annotation_map(composite).items()
        if (ont := ontology_under(notes, qualifiers))
    }


def resolve_ontology(
    path: str, composite, ontmap: dict[str, dict] | None = None
) -> tuple[dict, str]:
    """Annotation for ``path``, following one observer hop if needed.

    A reporter often reads a derived path — a running integral, a filtered
    copy — whose annotation lives on the source species. When ``path``
    itself is unannotated, an observer process writing ``path`` from a
    single INPUT source resolves to that source's annotation. Returns
    ``(annotation, resolved_path)``.
    """
    if ontmap is None:
        ontmap = store_ontology_map(composite, qualifiers=None)
    if ontmap.get(path):
        return ontmap[path], path
    for pname, proc in composite.processes.items():
        topo = composite.topology[pname]
        schema = proc.ports_schema()
        writes = any(
            p.role in (PortRole.EVOLVED, PortRole.EXCLUSIVE, PortRole.LATCHED)
            and path in as_paths(topo.get(pn, f"{pname}/{pn}"))
            for pn, p in schema.items()
        )
        inputs = [
            q
            for pn, p in schema.items()
            if p.role is PortRole.INPUT
            for q in as_paths(topo.get(pn, f"{pname}/{pn}"))
        ]
        if writes and len(inputs) == 1 and ontmap.get(inputs[0]):
            return ontmap[inputs[0]], inputs[0]
    return {}, path


@lru_cache(maxsize=1)
def _chebi_skeletons() -> dict[str, str]:
    """ChEBI id → the first block of its InChIKey, which is connectivity
    alone: one skeleton covers a compound's stereoisomers and protonation
    states, and a ChEBI class has no structure and so no skeleton."""
    df = _read_table("ontology", "chebi_skeleton.tsv.gz", sep="\t", dtype=str)
    if df is None:
        return {}
    return dict(zip(df.chebi_id, df.skeleton))


def _skeleton(namespace: str, identifier: str) -> str | None:
    if namespace != "chebi":
        return None
    bare = str(identifier).strip().lower()
    if bare.startswith("chebi:"):
        bare = bare[len("chebi:") :]
    return _chebi_skeletons().get(bare)


def paths_measuring(ontmap, namespace: str, measured) -> dict[str, str]:
    """``store path → the measured identifier as given``, for the paths
    annotated in ``namespace`` that ``measured`` carries.

    Both sides are spelled as one curie before comparing, because a deposit
    writes ``CHEBI:15422``, a reader indexes ``chebi:15422`` and another
    indexes a bare ``P04637``. The value is the caller's own spelling, which
    is what indexes their table.

    A ChEBI id that matches nothing exactly is then matched on its structural
    skeleton, so a deposit's ``CHEBI:16811`` (methionine) meets a panel's
    ``chebi:16643`` (L-methionine) and ``chebi:57844`` (its zwitterion).
    """
    from hallsim.search.datasets import curie

    want, by_skeleton = {}, {}
    for ident in measured:
        want.setdefault(curie(namespace, ident).lower(), str(ident))
        skel = _skeleton(namespace, ident)
        if skel:
            by_skeleton.setdefault(skel, str(ident))
    out = {}
    for path, ont in ontmap.items():
        ident = ont.get(namespace)
        if not ident:
            continue
        hit = want.get(curie(namespace, ident).lower())
        if hit is None:
            skel = _skeleton(namespace, ident)
            hit = by_skeleton.get(skel) if skel else None
        if hit is not None:
            out[path] = hit
    return out


def classify_ontology(ont: dict) -> ObservableKind:
    """Molecular kind from a MIRIAM annotation dict (lower-cased keys)."""
    if not ont:
        return ObservableKind.UNKNOWN
    if "chebi" in ont:
        return ObservableKind.METABOLITE
    if "uniprot" in ont:
        return ObservableKind.PROTEIN
    if "go" in ont:
        aspect = _go_aspect().get(ont["go"])
        if aspect == "cellular_component":
            return ObservableKind.PHYSICAL
        if aspect in ("biological_process", "molecular_function"):
            return ObservableKind.PROCESS
    return ObservableKind.UNKNOWN


# ── Verdict + report ───────────────────────────────────────────────


@dataclass(frozen=True)
class ReporterVerdict:
    gene: str
    path: str
    resolved_path: str
    kind: ObservableKind
    status: str  # ok | category-error | self-map | sign-conflict | proxy |
    #              tf-target-absent | unannotated
    message: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_warning(self) -> bool:
        return self.status != "ok"


def _branch_hint(gene: str) -> str:
    regs = _collectri()[2].get(gene, {})
    if not regs:
        return f"No CollecTRI regulator of {gene} - annotate the intended TF."
    top = ", ".join(
        f"{tf}({'+' if s > 0 else '-'})" for tf, s in list(regs.items())[:4]
    )
    return (
        f"Model {gene} as transcribed by its regulator via a "
        f"TranscriptionBranch; CollecTRI TFs for {gene}: {top}."
    )


def classify_reporter(reporter, composite, ontmap=None) -> ReporterVerdict:
    """Objective verdict for one reporter against a composite + CollecTRI."""
    tf_set, edges, _ = _collectri()
    obs, gene = reporter.path, reporter.key
    ont, resolved = resolve_ontology(obs, composite, ontmap)
    kind = classify_ontology(ont)
    notes: list[str] = []
    if _PHOSPHO.search(obs.split("/")[-1]):
        notes.append(
            "active/phospho-form inferred from the species name, not the "
            "annotation - confirm or add a PSI-MOD term."
        )

    def verdict(status, msg):
        return ReporterVerdict(
            gene, obs, resolved, kind, status, msg, tuple(notes)
        )

    gene_u = gene.upper()
    if (
        "go" in ont
        and ont["go"] not in _go_aspect()
        and kind is (ObservableKind.UNKNOWN)
    ):
        return verdict(
            "reference-stale",
            f"{gene} <- {resolved}: GO term {ont['go']} is not in the local GO "
            "table - re-run scripts/build_reference_tables.py.",
        )

    if kind in (ObservableKind.METABOLITE, ObservableKind.PHYSICAL):
        what = {
            ObservableKind.METABOLITE: "a metabolite",
            ObservableKind.PHYSICAL: "a physical entity "
            f"({ont.get('go', '')})",
        }[kind]
        return verdict(
            "category-error",
            f"{gene} <- {resolved} is {what}; a transcript cannot track it. "
            + _branch_hint(gene),
        )

    if kind is ObservableKind.PROTEIN:
        sym, miss = _human_symbol(ont["uniprot"])
        if miss == "uniprot-missing":
            return verdict(
                "reference-stale",
                f"{gene} <- {resolved}: UniProt {ont['uniprot']} is annotated "
                "but absent from the local crosswalk - re-run "
                "scripts/build_reference_tables.py.",
            )
        if miss == "ortholog-missing":
            notes.append(
                f"no mouse->human ortholog for {sym}; matched by uppercase - "
                "verify."
            )
        if sym and sym in tf_set:
            if sym == gene_u:
                return verdict(
                    "self-map",
                    f"{gene} <- {resolved}: transcription factor mapped to its "
                    "own gene. Autoregulation is delayed - read a delayed "
                    "TranscriptionBranch, not the bare activity.",
                )
            if (sym, gene_u) in edges:
                want = reporter.sign
                got = edges[(sym, gene_u)]
                if want and want != got:
                    return verdict(
                        "sign-conflict",
                        f"{gene} <- {resolved}: {sym}->{gene} is "
                        f"{'activation' if got > 0 else 'repression'} in "
                        f"CollecTRI (sign {got:+d}), but the reporter asserts "
                        f"{want:+d}.",
                    )
                return verdict(
                    "ok",
                    f"{gene} <- {resolved}: {sym} (TF) -> {gene} is a signed "
                    f"CollecTRI target ({got:+d}).",
                )
            return verdict(
                "tf-target-absent",
                f"{gene} <- {resolved}: {sym} is a TF but {gene} is not one of "
                "its CollecTRI targets - mapping unsupported by the regulon.",
            )
        if sym == gene_u:
            return verdict(
                "proxy",
                f"{gene} <- {resolved}: reads the {gene} protein as its own "
                "transcript. Faithful only where the gene is transcriptionally "
                "controlled; a TranscriptionBranch makes it explicit.",
            )
        return verdict(
            "category-error",
            f"{gene} <- {resolved}: a non-TF protein ({sym or ont['uniprot']}) "
            f"mapped to an unrelated transcript {gene}. " + _branch_hint(gene),
        )

    if kind is ObservableKind.PROCESS:
        return verdict(
            "category-error",
            f"{gene} <- {resolved} is a GO process/activity ({ont.get('go')}); "
            "not transcriptionally coupled. " + _branch_hint(gene),
        )

    return verdict(
        "unannotated",
        f"{gene} <- {resolved}: no MIRIAM annotation on the node, so its "
        "molecular kind can't be verified. Annotate the species to enable "
        "the check.",
    )


def validate_reporter_mappings(reporters, composite):
    """Report reporters a transcript cannot faithfully track.

    Returns a :class:`~hallsim.validation.ValidationReport`; every non-``ok``
    verdict is a WARNING. Category errors, self-maps, sign conflicts and
    unannotated nodes each surface with the objective evidence and a
    TranscriptionBranch recommendation where one applies.
    """
    from hallsim.validation import (
        Severity,
        ValidationReport,
        ValidationResult,
    )

    ontmap = store_ontology_map(composite, qualifiers=None)
    results = []
    for rep in reporters:
        # No gene_symbol means no transcript is being claimed — an
        # ActivityBinding names a regulator, not a readout gene.
        if not getattr(rep, "key", None):
            continue
        v = classify_reporter(rep, composite, ontmap)
        msg = v.message + (" [" + "; ".join(v.notes) + "]" if v.notes else "")
        results.append(
            ValidationResult(
                Severity.WARNING if v.is_warning else Severity.INFO,
                f"reporter-{v.status}",
                msg,
            )
        )
    return ValidationReport(results=results)


def tf_observables(composite, ontmap=None) -> dict[str, str]:
    """``store_path → TF symbol`` for every annotated path whose protein is
    a transcription factor with regulon targets: the observables a
    transcriptome can report on, before any particular gene is chosen."""
    tf_set, _, _ = _collectri()
    if ontmap is None:
        ontmap = store_ontology_map(composite, qualifiers=None)
    out = {}
    for path, ont in ontmap.items():
        uni = ont.get("uniprot")
        sym = _human_symbol(uni)[0] if uni else None
        if sym and sym in tf_set:
            out[path] = sym
    return out


def recommend_reporters(composite, measured_genes) -> list[dict]:
    """Candidate reporters: TF nodes in the composite × their CollecTRI
    targets that are actually measured, sign from the regulon.

    Each candidate is ``{observable, tf, gene, sign, uniprot}`` — the
    objective form of the reporter table, for the user to accept or refine.
    """
    tf_set, edges, _ = _collectri()
    measured = {g.upper() for g in measured_genes}
    ontmap = store_ontology_map(composite, qualifiers=None)
    seen, out = set(), []
    for path, ont in ontmap.items():
        uni = ont.get("uniprot")
        sym = _human_symbol(uni)[0] if uni else None
        if not sym or sym not in tf_set:
            continue
        for (tf, gene), w in edges.items():
            if tf == sym and gene in measured and (path, gene) not in seen:
                seen.add((path, gene))
                out.append(
                    {
                        "observable": path,
                        "tf": sym,
                        "gene": gene,
                        "sign": w,
                        "uniprot": uni,
                    }
                )
    return sorted(out, key=lambda d: (d["observable"], d["gene"]))
