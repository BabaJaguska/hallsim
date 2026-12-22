"""Europe PMC as a model source — the papers whose models were never deposited.

Deduplicated across repositories, the curated kinetic-ODE corpus is a few
thousand models. Far more exist only as a file attached to a paper: a COPASI
``.cps``, an SBML export, a MATLAB script. Those are complete, parameterised
models that no repository indexes, and this reaches them.

Two stages, and only the first is implemented here because only the first is
mechanical:

1. **Harvest** — find open-access papers, pull their supplementary archives,
   and recover any model file inside. No inference: a ``.cps`` or an SBML file
   in a supplement *is* the model, and :mod:`hallsim.cps_import` already reads
   the former.
2. **Extraction** — recovering a model from the equations when no file was
   deposited. Not done here. It produces plausible-looking SBML, and plausible
   is the failure mode that matters, so it needs the triage gate in front of it
   before it is worth anything.

    from hallsim.search.literature import search_europepmc
    from hallsim.candidates import species_roles
    hits = search_europepmc("senescence SASP kinetic model")
    species_roles(hits, r"IL6|CXCL8|MMP1")
"""

from __future__ import annotations

import io
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hallsim.search.fetch import (
    cache_dir,
    cached_json,
    get_json,
    is_junk_archive_entry,
    retrying,
)
from hallsim.search.models import ModelCandidate

log = logging.getLogger(__name__)

EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"

#: Extensions worth opening. SBML is also detected by content, because a
#: supplement names it anything at all.
MODEL_SUFFIXES = (".cps", ".xml", ".sbml", ".m", ".ode", ".cellml")
#: Archives to descend into. A publisher wraps the real supplement in one.
ARCHIVE_SUFFIXES = (".zip",)
#: Depth limit on that descent — an archive containing itself is not a model.
MAX_DEPTH = 3


@dataclass(frozen=True)
class Paper:
    """One Europe PMC record, identified well enough to cite."""

    pmid: str | None
    pmcid: str | None
    year: int | None
    journal: str
    title: str
    authors: str
    cited_by: int
    doi: str | None
    open_access: bool

    @property
    def label(self) -> str:
        """The identifier to cite it by: PMID, else PMC id, else DOI."""
        if self.pmid:
            return f"PMID:{self.pmid}"
        if self.pmcid:
            return self.pmcid
        return f"DOI:{self.doi}" if self.doi else self.title[:60]

    @property
    def url(self) -> str:
        if self.pmcid:
            return f"https://europepmc.org/article/PMC/{self.pmcid}"
        if self.pmid:
            return f"https://europepmc.org/article/MED/{self.pmid}"
        return f"https://doi.org/{self.doi}" if self.doi else ""


@dataclass(frozen=True)
class PaperSearch:
    """A query's total and the most-cited papers under it.

    ``hit_count`` is what a premise turns on and the reason this returns it
    rather than only a list: four papers behind a claim and four hundred are
    different claims, and zero is the most informative answer of the three.
    """

    query: str
    hit_count: int
    papers: tuple[Paper, ...]


def _year(raw) -> int | None:
    text = str(raw or "")
    return int(text) if text.isdigit() else None


def paper_from_record(rec: dict) -> Paper:
    """A :class:`Paper` from one Europe PMC ``lite`` search record."""
    return Paper(
        pmid=rec.get("pmid"),
        pmcid=rec.get("pmcid"),
        year=_year(rec.get("pubYear")),
        journal=(
            rec.get("journalTitle") or rec.get("journalAbbreviation") or ""
        ).strip(),
        title=(rec.get("title") or "").strip().rstrip("."),
        authors=(rec.get("authorString") or "")[:120],
        cited_by=int(rec.get("citedByCount") or 0),
        doi=rec.get("doi"),
        open_access=rec.get("isOpenAccess") == "Y",
    )


def paper_candidate(paper: Paper, description: str = "") -> ModelCandidate:
    """``paper`` as a model candidate: a paper in PMC whose supplement or
    linked code may hold a model."""
    return ModelCandidate(
        source="europepmc",
        id=paper.pmcid,
        name=paper.title,
        format="paper",
        url=paper.url,
        curated=False,
        submitter=paper.authors or None,
        description=description[:2000],
        publication=paper.journal,
    )


def search_papers(
    query: str | Sequence[str],
    limit: int = 10,
    *,
    field: str = "TITLE_ABS",
    sort: str = "CITED desc",
    timeout: float = 45.0,
) -> PaperSearch:
    """Europe PMC ranked by citation count — the check on a premise.

    Pass a sequence of terms and every one is required in the title or
    abstract, which is what separates a paper *about* a claim from one that
    mentions it in passing; pass a string and it reaches Europe PMC verbatim,
    so its own query syntax works.

        search_papers(["EZH2", "senescence"]).hit_count

    Records with no retrievable full text are kept, unlike
    :func:`search_europepmc`, which drops them because it is looking for a
    supplement to open. Here the paper that settles a claim is often the
    paywalled one, and its abstract and citation count settle it anyway.
    """
    if isinstance(query, str):
        text = query
    else:
        text = " AND ".join(
            f'{field}:"{term}"' if field else f'"{term}"' for term in query
        )
    payload = get_json(
        f"{EUROPEPMC}/search",
        {
            "query": text,
            "format": "json",
            "pageSize": min(max(limit, 1), 100),
            "sort": sort,
            "resultType": "lite",
        },
        timeout,
    )
    records = payload.get("resultList", {}).get("result", []) or []
    papers = tuple(paper_from_record(rec) for rec in records)
    hits = int(payload.get("hitCount") or 0)
    log.info("europepmc '%s': %d hits", text, hits)
    return PaperSearch(query=text, hit_count=hits, papers=papers[:limit])


def term_counts(
    terms: Sequence[str],
    *,
    field: str = "TITLE_ABS",
    timeout: float = 45.0,
) -> dict[str, int]:
    """Each term's own hit count — why a conjunction of them came back empty.

    One zero carries two different answers: nobody has connected these terms,
    or one of them occurs nowhere. A premise check turns on which, so a bare
    zero cannot be reported as an unexamined claim. A term that is itself zero
    is the reason, and a multi-word term is the usual cause, since it is
    searched as an exact phrase.
    """
    return {
        term: search_papers(
            [term], limit=1, field=field, timeout=timeout
        ).hit_count
        for term in terms
    }


def search_europepmc(
    query: str,
    limit: int = 25,
    *,
    open_access_only: bool = True,
    timeout: float = 45.0,
    **_,
) -> list[ModelCandidate]:
    """Europe PMC full-text search, restricted to articles we can actually open.

    ``OPEN_ACCESS:y AND HAS_FT:y`` is what makes this useful: it keeps only
    papers whose full text and supplementary files are retrievable, which is
    the difference between a citation and a model.

    Precision is poor by construction — a text search cannot tell a review of
    IL-6 models from an IL-6 model. That is what a produced-species screen
    and triage are for, and why the harvest is worth running wide.
    """
    q = query
    if open_access_only:
        q = f"({query}) AND OPEN_ACCESS:y AND HAS_FT:y"
    payload = get_json(
        f"{EUROPEPMC}/search",
        {
            "query": q,
            "format": "json",
            "pageSize": min(limit, 100),
            "resultType": "core",
        },
        timeout,
    )
    out = []
    for rec in payload.get("resultList", {}).get("result", []):
        pmcid = rec.get("pmcid")
        if not pmcid:
            continue  # no PMC id means no retrievable supplement
        out.append(
            paper_candidate(
                paper_from_record(rec), rec.get("abstractText") or ""
            )
        )
    log.info(
        "europepmc '%s': %d hits, %d with a retrievable PMC id",
        query,
        payload.get("hitCount", 0),
        len(out),
    )
    return out[:limit]


def _looks_like_sbml(blob: bytes) -> bool:
    return b"<sbml" in blob[:8000]


def _harvest(blob: bytes, dest: Path, stem: str, depth: int) -> list[Path]:
    """Recover model files from one archive, descending into nested ones."""
    found: list[Path] = []
    try:
        archive = zipfile.ZipFile(io.BytesIO(blob))
    except zipfile.BadZipFile:
        return found
    for info in archive.infolist():
        if info.is_dir() or info.file_size > 64 * 1024 * 1024:
            continue
        if is_junk_archive_entry(info.filename):
            continue
        name = Path(info.filename).name
        low = name.lower()
        if low.endswith(ARCHIVE_SUFFIXES) and depth < MAX_DEPTH:
            found += _harvest(
                archive.read(info), dest, f"{stem}_{Path(low).stem}", depth + 1
            )
            continue
        if not low.endswith(MODEL_SUFFIXES):
            continue
        data = archive.read(info)
        # An .xml in a supplement is usually not SBML; check before keeping it.
        if low.endswith((".xml", ".sbml")) and not _looks_like_sbml(data):
            continue
        out = dest / f"{stem}__{name}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        found.append(out)
    return found


#: Where a paper's model actually lives when it is not an attachment. Measured
#: on a 12-paper sample: 0 shipped a model file, 4 linked GitHub, 2 Zenodo.
POINTER_PATTERNS = {
    # An owner alone is kept: a code-availability statement often names the
    # lab's organisation and leaves the repository to the reader.
    "github": re.compile(
        r"github\.com/([\w.\-]+(?:/[\w.\-]+)?)(?=[^\w.\-]|$)", re.I
    ),
    "bitbucket": re.compile(
        r"bitbucket\.org/([\w.\-]+(?:/[\w.\-]+)?)(?=[^\w.\-]|$)", re.I
    ),
    "gitlab": re.compile(
        r"gitlab\.com/([\w.\-]+(?:/[\w.\-]+)?)(?=[^\w.\-]|$)", re.I
    ),
    "zenodo": re.compile(
        r"(?:zenodo\.org/records?/|10\.5281/zenodo\.)(\d+)", re.I
    ),
    "biomodels": re.compile(r"\b((?:BIOMD|MODEL)\d{10})\b"),
    "figshare": re.compile(r"figshare\.com/[\w/.\-]+", re.I),
    "modeldb": re.compile(
        r"modeldb\.(?:science|yale\.edu)[\w/.\-]*?(\d{4,7})", re.I
    ),
}


def full_text(pmcid: str, *, timeout: float = 60.0) -> str:
    """The article's full text as XML, cached on disk. Empty when absent."""
    if not re.fullmatch(r"PMC\d+", pmcid):
        raise ValueError(f"not a PMC id: {pmcid!r}")
    path = cache_dir("europepmc") / pmcid / "fulltext.xml"
    if path.exists():
        return path.read_text(errors="replace", encoding="utf-8")
    try:
        with urllib.request.urlopen(
            f"{EUROPEPMC}/{pmcid}/fullTextXML", timeout=timeout
        ) as fh:
            text = fh.read().decode("utf-8", "replace")
    except Exception as exc:
        log.info("europepmc %s: no full text (%s)", pmcid, exc)
        return ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def model_pointers(pmcid: str, *, timeout: float = 60.0) -> dict:
    """``{kind: [identifier, ...]}`` — where the paper says its model lives.

    A modern paper rarely attaches its model; it cites a repository in the
    data- or code-availability statement. Measured on the first 12 papers of a
    senescence/autophagy sweep: **none** shipped a model file, a third linked
    GitHub and a sixth linked Zenodo. Reading only the attachment therefore
    misses most of what is actually available, which is the gap between "the
    paper deposited nothing" and "the model cannot be obtained".
    """
    text = full_text(pmcid, timeout=timeout)
    return pointers_in(text) if text else {}


def pointers_in(text: str) -> dict:
    """``{kind: [identifier, ...]}`` for every repository, archive or
    accession ``text`` names, in order of first mention."""
    text = re.sub(r"(?<=\S)(?=https?://)", "\n", text)
    out = {}
    for kind, pattern in POINTER_PATTERNS.items():
        seen = []
        for m in pattern.finditer(text):
            value = m.group(1) if m.groups() else m.group(0)
            if kind in FORGE_URL:
                value = value.rstrip(".").removesuffix(".git")
            if value not in seen:
                seen.append(value)
        if seen:
            out[kind] = seen
    return out


def supplementary_model_files(
    pmcid: str, *, timeout: float = 120.0, refresh: bool = False
) -> list[Path]:
    """Model files inside a paper's supplementary archive, cached on disk.

    Returns SBML and COPASI files ready to import, plus MATLAB/XPP sources,
    which are kept because they are the model even though nothing here reads
    them yet. An empty list means the paper deposited no model file — the
    common case, and the reason stage 2 exists.
    """
    if not re.fullmatch(r"PMC\d+", pmcid):
        raise ValueError(f"not a PMC id: {pmcid!r}")
    dest = cache_dir("europepmc") / pmcid
    marker = dest / ".harvested"
    if marker.exists() and not refresh:
        # The directory also holds the cached full text; harvested files
        # carry the paper's id as their prefix.
        return sorted(dest.glob(f"{pmcid}*__*"))

    url = f"{EUROPEPMC}/{pmcid}/supplementaryFiles"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as fh:
            blob = fh.read()
    except Exception as exc:
        log.info("europepmc %s: no supplement (%s)", pmcid, exc)
        # Only a stated absence is kept; a timeout is retried next run.
        if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
            dest.mkdir(parents=True, exist_ok=True)
            marker.touch()
        return []
    dest.mkdir(parents=True, exist_ok=True)
    found = _harvest(blob, dest, pmcid, depth=0)
    marker.touch()
    log.info(
        "europepmc %s: %.1f MB supplement -> %d model file(s)",
        pmcid,
        len(blob) / 1e6,
        len(found),
    )
    return sorted(found)


# ── What a cited repository holds ───────────────────────────────────────

#: Files an importer reads, by suffix.
IMPORTABLE_SUFFIXES = {
    ".xml": "sbml",
    ".sbml": "sbml",
    ".cps": "copasi",
    ".ode": "xpp",
    ".cellml": "cellml",
}
#: Source a model would have to be translated from, by suffix.
SOURCE_SUFFIXES = {
    ".m": "matlab",
    ".py": "python",
    ".ipynb": "python",
    ".c": "c",
    ".cpp": "c++",
    ".h": "c",
    ".r": "r",
    ".jl": "julia",
}
FORGE_URL = {
    "github": "https://github.com/{}",
    "gitlab": "https://gitlab.com/{}",
    "bitbucket": "https://bitbucket.org/{}",
}
_TREE_PAGES = 5


def repository_files(
    pointer: str, forge: str = "github", *, timeout: float = 30.0
) -> list[str]:
    """Every path in a repository's default branch, read keyless from
    GitHub, GitLab or Bitbucket. An owner alone (an organisation) returns
    its repositories as ``owner/repo`` names instead."""
    import urllib.parse

    owner, _, repo = pointer.partition("/")
    if forge == "github":
        if not repo:
            rows = get_json(
                f"https://api.github.com/users/{owner}/repos",
                {"per_page": 100},
                timeout,
            )
            return [r["full_name"] for r in rows]
        meta = get_json(f"https://api.github.com/repos/{pointer}", {}, timeout)
        tree = get_json(
            f"https://api.github.com/repos/{pointer}/git/trees/"
            f"{meta['default_branch']}",
            {"recursive": 1},
            timeout,
        )
        return [t["path"] for t in tree.get("tree", []) if t["type"] == "blob"]
    if forge == "gitlab":
        if not repo:
            rows = get_json(
                f"https://gitlab.com/api/v4/groups/{owner}/projects",
                {"per_page": 100},
                timeout,
            )
            return [r["path_with_namespace"] for r in rows]
        project = urllib.parse.quote(pointer, safe="")
        out = []
        for page in range(1, _TREE_PAGES + 1):
            rows = get_json(
                f"https://gitlab.com/api/v4/projects/{project}/repository/tree",
                {"recursive": "true", "per_page": 100, "page": page},
                timeout,
            )
            out += [r["path"] for r in rows if r["type"] == "blob"]
            if len(rows) < 100:
                break
        return out
    if forge == "bitbucket":
        base = "https://api.bitbucket.org/2.0/repositories"
        if not repo:
            rows = get_json(f"{base}/{owner}", {"pagelen": 100}, timeout)
            return [r["full_name"] for r in rows.get("values", [])]
        meta = get_json(f"{base}/{pointer}", {}, timeout)
        branch = meta["mainbranch"]["name"]
        out, params = [], {"max_depth": 8, "pagelen": 100}
        for _ in range(_TREE_PAGES):
            page = get_json(f"{base}/{pointer}/src/{branch}/", params, timeout)
            out += [
                v["path"]
                for v in page.get("values", [])
                if v.get("type") == "commit_file"
            ]
            if not page.get("next"):
                break
            params = {"page": page["next"].rsplit("page=", 1)[-1], **params}
        return out
    raise ValueError(f"unknown forge {forge!r}; have {sorted(FORGE_URL)}")


def classify_repository(
    pointer: str, forge: str = "github", *, timeout: float = 30.0
) -> ModelCandidate:
    """What a cited repository holds, as a candidate ``supply find-models`` can
    list beside the deposits: ``importable:<format>`` when a file an
    importer reads is there (judged by suffix), ``source:<language>`` when
    the model exists only as code to translate, ``organisation`` for an
    owner-level link, ``unknown`` otherwise."""
    from collections import Counter
    from pathlib import Path

    # Cached for a month: keyless GitHub allows sixty listings an hour.
    files = cached_json(
        f"repository-files|{forge}|{pointer}|{time.strftime('%Y-%m')}",
        lambda: repository_files(pointer, forge, timeout=timeout),
    )
    url = FORGE_URL[forge].format(pointer)
    if "/" not in pointer:
        return ModelCandidate(
            source=forge,
            id=pointer,
            name=pointer,
            format="organisation",
            url=url,
            curated=False,
            kind="organisation",
            description=f"{len(files)} repositories: " + ", ".join(files[:20]),
        )
    suffix = {f: Path(f).suffix.lower() for f in files}
    importable = [f for f in files if suffix[f] in IMPORTABLE_SUFFIXES]
    languages = Counter(
        SOURCE_SUFFIXES[suffix[f]]
        for f in files
        if suffix[f] in SOURCE_SUFFIXES
    )
    if importable:
        fmt = IMPORTABLE_SUFFIXES[suffix[importable[0]]]
        kind, listed = f"importable:{fmt}", importable
    elif languages:
        fmt = languages.most_common(1)[0][0]
        kind = f"source:{fmt}"
        listed = [f for f in files if SOURCE_SUFFIXES.get(suffix[f]) == fmt]
    else:
        fmt, kind, listed = "unknown", "unknown", []
    return ModelCandidate(
        source=forge,
        id=pointer,
        name=pointer,
        format=fmt,
        url=url,
        curated=False,
        kind=kind,
        description=f"{len(files)} files; " + ", ".join(listed[:12]),
        files=tuple(listed),
    )


def repositories_cited(
    papers, *, limit: int = 10, timeout: float = 30.0
) -> list[tuple[ModelCandidate, list[str]]]:
    """The repositories the given Europe PMC candidates cite, classified,
    each with the PMC ids that cite it. Stops at ``limit`` repositories
    and records a forge it could not reach (rate limit, private, gone) as
    kind ``unreachable`` rather than dropping it."""
    cited: dict[tuple[str, str], list[str]] = {}
    for paper in papers:
        try:
            pointers = model_pointers(paper.id, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - one paper, not the run
            log.warning("full text of %s unavailable: %s", paper.id, exc)
            continue
        for forge in FORGE_URL:
            for pointer in pointers.get(forge, []):
                cited.setdefault((forge, pointer), []).append(paper.id)
    return classify_pointers(cited, limit=limit, timeout=timeout)


def classify_pointers(
    cited: dict[tuple[str, str], list[str]],
    *,
    limit: int = 10,
    timeout: float = 30.0,
) -> list[tuple[ModelCandidate, list[str]]]:
    """Classify each ``(forge, pointer)`` in ``cited`` with
    :func:`classify_repository`, keeping the papers that name it. Stops at
    ``limit`` repositories; one that cannot be read is kind
    ``unreachable``."""
    import urllib.error

    out = []
    for (forge, pointer), by_papers in list(cited.items())[:limit]:
        try:
            cand = classify_repository(pointer, forge, timeout=timeout)
        except (urllib.error.URLError, KeyError, ValueError) as exc:
            cand = ModelCandidate(
                source=forge,
                id=pointer,
                name=pointer,
                format="unknown",
                url=FORGE_URL[forge].format(pointer),
                curated=False,
                kind="unreachable",
                description=str(exc)[:120],
            )
        out.append((cand, by_papers))
    return out


#: Keyless GitHub search allows ten requests a minute.
_SEARCH_GAP = 6.5
#: GitHub search joins at most five boolean operators, so six phrases.
_SEARCH_TERMS = 6
_search_lock = threading.Lock()
_last_search = [0.0]


def _search_github(query: str, timeout: float) -> list[str]:
    with _search_lock:
        wait = _last_search[0] + _SEARCH_GAP - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            payload = retrying(
                lambda: get_json(
                    "https://api.github.com/search/repositories",
                    {"q": query, "per_page": 50},
                    timeout,
                ),
                tries=3,
                pause=20.0,
            )
        finally:
            _last_search[0] = time.monotonic()
    return [item["full_name"] for item in payload.get("items", [])]


def _readme(repo: str, timeout: float) -> str:
    """``repo``'s README, or ``""`` for a repository that has none."""
    import base64

    try:
        payload = retrying(
            lambda: get_json(
                f"https://api.github.com/repos/{repo}/readme", {}, timeout
            )
        )
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return ""
        raise
    return base64.b64decode(payload.get("content", "")).decode(
        "utf-8", "replace"
    )


def _names_doi(text: str, doi: str) -> bool:
    """Whether ``text`` cites ``doi`` itself, not a longer DOI it is a
    prefix of; a trailing full stop ends the DOI."""
    return (
        re.search(rf"(?<![\w.]){re.escape(doi)}(?![\w/-]|\.\w)", text)
        is not None
    )


def repositories_naming(
    dois: Sequence[str], *, timeout: float = 30.0
) -> dict[str, list[str]]:
    """``{doi: [owner/repo, ...]}`` for the GitHub repositories whose README
    names each DOI — where a paper's code lives when its own text cannot be
    read. A closed-access paper hides its code-availability statement, but
    the repository usually cites the paper back.

    DOIs are searched six to a query, spaced to the keyless search limit of
    ten a minute, and a hit is attributed by reading its README. Cached for
    a month. A batch that cannot be fetched is left out, so its DOIs are
    absent rather than listed with no repository."""
    month = time.strftime("%Y-%m")
    wanted = list(dict.fromkeys(d.lower() for d in dois))
    out: dict[str, list[str]] = {}
    for start in range(0, len(wanted), _SEARCH_TERMS):
        batch = wanted[start : start + _SEARCH_TERMS]
        query = " OR ".join(f'"{d}"' for d in batch) + " in:readme"

        def fetch(query=query, batch=batch):
            found: dict[str, list[str]] = {d: [] for d in batch}
            for repo in _search_github(query, timeout):
                text = _readme(repo, timeout).lower()
                for doi in batch:
                    if _names_doi(text, doi):
                        found[doi].append(repo)
            return found

        try:
            out.update(cached_json(f"github-readme|{query}|{month}", fetch))
        except Exception as exc:  # noqa: BLE001 - one batch, not the run
            log.warning("README search for %s failed: %s", batch, exc)
    return out
