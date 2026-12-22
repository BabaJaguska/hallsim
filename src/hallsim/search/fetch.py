"""Fetching and caching what the repositories serve.

Every source in :mod:`hallsim.search` reaches the network through here:
one JSON getter carrying the package's user agent, a retry with backoff
for the keyless services that answer 429 under load, a concurrent fetch
for the index builds that are thousands of small requests, and a disk
cache under :data:`CACHE_ROOT` for what is worth keeping — a repository's
index, a deposit's file list, an ontology lookup.

An index is answered from what this machine already holds: the cached
copy, or the snapshot shipped under :data:`SNAPSHOT_DIR`. One past its
time is rebuilt by a detached process while the search goes on.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import logging
import os
import random
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

log = logging.getLogger(__name__)

USER_AGENT = "hallsim-search"
#: Every cache lives under here, one directory per kind of thing kept.
CACHE_ROOT = Path.home() / ".cache" / "hallsim"

CACHE_TTL_DAYS = 30.0
#: Index snapshots shipped with the package, ``<name>_<date>.json.gz``: what
#: a search reads before this machine has built the index itself.
SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"
#: How long a background rebuild holds its lock, running or failed, before
#: another may start.
REFRESH_RETRY_SECONDS = 3600.0
INDEX_WORKERS = 16
#: Tries per URL during an index build, backing off between them.
INDEX_ATTEMPTS = 4
#: Gap between straggler refetches, once concurrency has been given up on.
SERIAL_RETRY_PAUSE = 0.5


def cache_dir(name: str) -> Path:
    """``CACHE_ROOT/name``, created."""
    path = CACHE_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_json(url: str, params: dict | list, timeout: float) -> dict:
    request = urllib.request.Request(
        f"{url}?{urllib.parse.urlencode(params)}",
        headers={"Accept": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


#: Client errors that can clear on their own: a timeout and the two ways a
#: service says it is rate limiting. Any other 4xx answers the same again.
RETRYABLE_CLIENT_ERRORS = (403, 408, 429)


def _settled(exc: Exception) -> bool:
    return (
        isinstance(exc, urllib.error.HTTPError)
        and 400 <= exc.code < 500
        and exc.code not in RETRYABLE_CLIENT_ERRORS
    )


def retrying(fetch, tries: int = 4, pause: float = 2.0, fatal=()):
    """Call ``fetch`` again after a transient failure, waiting longer each
    time; the keyless services answer 429 under load. An exception of a
    ``fatal`` type, or a client error such as 404 that a retry would only
    repeat, is raised at once."""
    for attempt in range(tries):
        try:
            return fetch()
        except Exception as exc:  # noqa: BLE001 - retried, then raised
            if isinstance(exc, fatal) or _settled(exc) or attempt == tries - 1:
                raise
            log.info("retrying after %s", str(exc)[:160])
            time.sleep(pause * (2**attempt))


class Hits(list):
    """A search's candidates, with the sources that gave no answer.

    ``unanswered`` maps each such source to the error it raised. A source
    that answered with nothing is absent from it: that repository holds no
    match. One listed here was not heard from, so the search says nothing
    about what it holds.
    """

    def __init__(self, items=(), unanswered: dict[str, str] | None = None):
        super().__init__(items)
        self.unanswered = dict(unanswered or {})


def unanswered_notices(query: str, hits) -> list[str]:
    """One sentence per source that gave ``query`` no answer, for whoever
    reads the search: a count of zero from it is not a finding."""
    return [
        f"{source} gave no answer for '{query}' ({reason}), which is not "
        f"zero hits: ask it again"
        for source, reason in getattr(hits, "unanswered", {}).items()
    ]


def cached_json(key: str, fetch):
    """``fetch()``'s answer, kept on disk under ``key`` for good: a file
    list, an ontology lookup, anything a repository states once. A fetch
    that raises writes nothing, so a timeout is never a stored miss."""
    path = cache_dir("datasets") / (
        hashlib.sha1(key.encode()).hexdigest() + ".json"
    )
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    value = fetch()
    atomic_write(path, json.dumps(value).encode())
    return value


def index_path(name: str) -> Path:
    """Where a repository's cached index lives."""
    return cache_dir("discovery") / f"{name}.json"


def shipped_index_path(name: str) -> Path | None:
    """The newest snapshot of index ``name`` shipped with the package."""
    day = "-".join(("[0-9]" * 4, "[0-9]" * 2, "[0-9]" * 2))
    snapshots = sorted(SNAPSHOT_DIR.glob(f"{name}_{day}.json.gz"))
    return snapshots[-1] if snapshots else None


def held_index(name: str) -> list[dict] | None:
    """Index ``name`` as this machine holds it: the cached copy, else the
    shipped snapshot, else ``None``."""
    path = index_path(name)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    shipped = shipped_index_path(name)
    if shipped is None:
        return None
    with gzip.open(shipped, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def builder_reference(build) -> str:
    """``module:function`` for an index builder, the form a detached
    process imports it by. A builder is therefore a module-level function."""
    module, name = build.__module__, getattr(build, "__qualname__", "")
    if getattr(sys.modules.get(module), name, None) is not build:
        raise TypeError(
            f"index builder {build!r} is not a module-level function, so "
            f"a background refresh could not import it"
        )
    return f"{module}:{name}"


def _built(build) -> list[dict]:
    records = build()
    if not records:
        raise RuntimeError("the build returned no records")
    return records


def _refresh_lock(path: Path) -> Path:
    return path.with_suffix(".refreshing")


def refresh_index(reference: str, path: str | Path) -> None:
    """Build the index ``reference`` names (``module:function``) and write
    it at ``path``: what :func:`start_refresh` runs in its own process. A
    failure leaves its reason in the lock file, which holds off the next
    attempt for :data:`REFRESH_RETRY_SECONDS`."""
    path = Path(path)
    lock = _refresh_lock(path)
    module, _, name = reference.partition(":")
    try:
        records = _built(getattr(importlib.import_module(module), name))
        atomic_write(path, json.dumps(records).encode())
    except Exception as exc:
        lock.write_text(f"{time.ctime()}: {exc!r}\n", encoding="utf-8")
        raise
    lock.unlink(missing_ok=True)


_REFRESH = (
    "import sys; from hallsim.search.fetch import refresh_index; "
    "refresh_index(sys.argv[1], sys.argv[2])"
)


def start_refresh(name: str, build) -> bool:
    """Rebuild index ``name`` in a detached process that outlives this
    one, unless a rebuild is running or failed within
    :data:`REFRESH_RETRY_SECONDS`. Returns whether one was started."""
    path = index_path(name)
    lock = _refresh_lock(path)
    try:
        if time.time() - lock.stat().st_mtime < REFRESH_RETRY_SECONDS:
            return False
        lock.unlink(missing_ok=True)
    except FileNotFoundError:
        pass
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
    except FileExistsError:
        return False
    subprocess.Popen(
        [sys.executable, "-c", _REFRESH, builder_reference(build), str(path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return True


def _is_fresh(path: Path, ttl_days: float) -> bool:
    return (
        path.exists()
        and (time.time() - path.stat().st_mtime) < ttl_days * 86400.0
    )


def index_notice(name: str, ttl_days: float = CACHE_TTL_DAYS) -> str | None:
    """What whoever reads a search should be told about index ``name``:
    how old the copy that answered is, and whether its rebuild is
    underway or failed. ``None`` for a fresh index and for a name no
    index has ever been asked under, which is every source searched
    live."""
    path = index_path(name)
    if _is_fresh(path, ttl_days):
        return None
    lock = _refresh_lock(path)
    try:
        waiting = time.time() - lock.stat().st_mtime < REFRESH_RETRY_SECONDS
        failure = lock.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        waiting, failure = False, ""
    shipped = shipped_index_path(name)
    if path.exists():
        made = time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime))
        held = f"the {name} index is from {made}"
    elif shipped is not None:
        made = shipped.name[len(name) + 1 : -len(".json.gz")]
        held = f"the {name} index is the {made} snapshot shipped with hallsim"
    elif waiting or failure:
        held = (
            f"no {name} index on this machine yet, so this search may be "
            f"missing hits from {name}"
        )
    else:
        return None
    if failure:
        return f"{held}; its last rebuild failed ({failure})"
    if waiting:
        return f"{held}; a new one is downloading in the background"
    return f"{held}; a rebuild starts with the next search"


def cached_index(
    name: str,
    build: "callable",
    ttl_days: float = CACHE_TTL_DAYS,
    refresh: bool = False,
    wait: bool = False,
) -> list[dict]:
    """Index ``name``, answered from what this machine holds.

    A search never downloads. The cached copy at :func:`index_path` is
    returned as it is, and so is the shipped snapshot where there is no
    cached copy; with neither, the answer is empty and the caller may
    fall back on the repository's own search. Anything but a copy
    younger than ``ttl_days`` sets off :func:`start_refresh` and logs
    :func:`index_notice`, which a front end also hands to its reader.

    ``build`` runs in this process only for a caller that cannot use a
    partial answer: ``wait`` when the copy held is past its time, as an
    enumeration of a whole repository needs, and ``refresh`` always. Its
    failure then falls back on what is held: a repository being down
    should degrade the search, not empty it. A build that returns nothing
    counts as a failure: an empty listing is what a repository serves
    while it is warming up, and cached it would read as the repository
    holding nothing for a month.
    """
    builder_reference(build)
    path = index_path(name)
    fresh = _is_fresh(path, ttl_days)
    if not refresh and (fresh or not wait):
        if not fresh:
            start_refresh(name, build)
            log.warning("%s", index_notice(name, ttl_days))
        return held_index(name) or []
    try:
        records = _built(build)
    except Exception as exc:
        held = held_index(name)
        if held is None:
            raise
        log.warning(
            "%s index rebuild failed (%s); using the copy held", name, exc
        )
        return held
    atomic_write(path, json.dumps(records).encode())
    _refresh_lock(path).unlink(missing_ok=True)
    log.info("%s index built: %d records -> %s", name, len(records), path)
    return records


def fetch_many(
    urls: list[str],
    timeout: float = 30.0,
    workers: int = INDEX_WORKERS,
    attempts: int = INDEX_ATTEMPTS,
) -> list[dict | None]:
    """Fetch JSON from many URLs concurrently, preserving order.

    Index builds are thousands of small requests against a public API; serial
    fetching makes the first search a coffee break. A failed record is None
    rather than an exception — one bad row must not lose the index.

    Overload is retried with backoff. A loaded repository answers a request it
    would otherwise serve with 429 *or* with 500 — JWS returns 500 — so a
    status-code allowlist would drop two thirds of that index on the floor and
    still look like a complete build. Callers must therefore check how many
    rows came back None; :func:`cached_index` writes whatever it is handed.
    A client error a retry would only repeat, a 404 above all, is taken as
    the answer at once.

    Stragglers get a final serial pass. Retrying in place keeps every worker
    hammering a source that is shedding load, and JWS's failures were measured
    to be transient rather than per-URL: the same 40 URLs that failed 29 times
    inside a concurrent batch all succeeded when spaced out. That pass asks
    each once: spaced out, overload has cleared, and a record still failing
    is one the repository cannot serve. JWS answers 500 for thirty such
    models, and backing off on each again was ten minutes of its build.
    """

    absent = set()

    def one(url, tries):
        for attempt in range(tries):
            try:
                return get_json(url, {}, timeout)
            except Exception as exc:
                if _settled(exc):
                    absent.add(url)
                    return None
                if attempt == tries - 1:
                    return None
                time.sleep(2.0**attempt * (0.5 + random.random()))
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(lambda u: one(u, attempts), urls))

    missing = [
        i for i, rec in enumerate(out) if rec is None and urls[i] not in absent
    ]
    if missing and len(missing) < len(urls):
        log.info("retrying %d straggler(s) serially", len(missing))
        for i in missing:
            time.sleep(SERIAL_RETRY_PAUSE)
            out[i] = one(urls[i], 1)
    return out


def atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` beside ``path`` and rename it into place, so a reader
    in another process sees the old file or the new one, never a
    half-written one."""
    fd, tmp = tempfile.mkstemp(
        dir=path.parent, prefix=".tmp-", suffix=path.suffix
    )
    os.close(fd)
    try:
        Path(tmp).write_bytes(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def is_junk_archive_entry(name: str) -> bool:
    """Whether a zip entry is packaging debris rather than content.

    A zip made on macOS carries an AppleDouble resource fork beside every file
    (`._model.ode`, under `__MACOSX/`). They have the right extension and none
    of the content, so an extractor that trusts the suffix hands the importer
    a binary metadata blob — which is where ModelDB 35358's
    `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xa2` came from.
    """
    parts = name.replace("\\", "/").split("/")
    return any(
        p == "__MACOSX" or p.startswith("._") or p == ".DS_Store"
        for p in parts
    )
