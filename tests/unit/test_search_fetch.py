"""The shared network and cache layer under every search source."""

import gzip
import json
import os
import time

import pytest

from hallsim.search import fetch


def _nothing():
    return []


def _one():
    return [{"id": 1}]


def _down():
    raise OSError("down")


@pytest.fixture
def started(tmp_path, monkeypatch):
    """The cache under ``tmp_path``, no snapshots shipped, and background
    rebuilds recorded instead of started."""
    calls = []
    monkeypatch.setattr(fetch, "CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(fetch, "SNAPSHOT_DIR", tmp_path / "snapshots")
    monkeypatch.setattr(
        fetch.subprocess, "Popen", lambda argv, **kw: calls.append(argv)
    )
    return calls


def _aged(path, days):
    old = time.time() - days * 86400
    os.utime(path, (old, old))


def test_an_empty_build_is_not_cached(started):
    """A repository serves an empty listing while warming up; cached, it
    would read as the repository holding nothing for a month."""
    with pytest.raises(RuntimeError, match="no records"):
        fetch.cached_index("x", _nothing, wait=True)
    assert not fetch.index_path("x").exists()
    assert fetch.cached_index("x", _one, wait=True) == [{"id": 1}]
    assert fetch.cached_index("x", _nothing, wait=True) == [{"id": 1}]
    assert fetch.index_notice("x") is None
    assert started == []


def test_a_search_never_builds(started):
    """With nothing held the answer is empty and says why; the download
    is another process's job."""
    assert fetch.index_notice("s") is None
    assert fetch.cached_index("s", _down) == []
    assert len(started) == 1
    notice = fetch.index_notice("s")
    assert "no s index on this machine yet" in notice
    assert "downloading in the background" in notice


def test_an_index_past_its_time_answers_without_building(started, caplog):
    """The copy held is the answer; the rebuild is started once however
    many searches ask in the meantime, and each is told."""
    path = fetch.index_path("y")
    path.write_text(json.dumps([{"id": 2}]), encoding="utf-8")
    _aged(path, 40)
    made = time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime))
    assert (
        fetch.index_notice("y")
        == f"the y index is from {made}; a rebuild starts with the next search"
    )
    with caplog.at_level("WARNING", logger=fetch.log.name):
        assert fetch.cached_index("y", _down) == [{"id": 2}]
        assert fetch.cached_index("y", _down) == [{"id": 2}]
    assert len(started) == 1
    reference, target = started[0][-2:]
    assert reference == fetch.builder_reference(_down)
    assert target == str(path)
    said = f"the y index is from {made}; a new one is downloading"
    assert [r.message.startswith(said) for r in caplog.records] == [True] * 2


def test_a_shipped_snapshot_answers_before_anything_is_cached(
    started, tmp_path
):
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    for date, ident in (("2026-01-01", 3), ("2026-06-01", 4)):
        with gzip.open(
            snapshots / f"z_{date}.json.gz", "wt", encoding="utf-8"
        ) as fh:
            json.dump([{"id": ident}], fh)
    assert fetch.cached_index("z", _down) == [{"id": 4}]
    assert len(started) == 1 and not fetch.index_path("z").exists()
    assert fetch.index_notice("z").startswith(
        "the z index is the 2026-06-01 snapshot shipped with hallsim"
    )


def test_a_background_rebuild_replaces_the_copy_and_frees_its_lock(started):
    path = fetch.index_path("w")
    path.write_text(json.dumps([{"id": 9}]), encoding="utf-8")
    _aged(path, 40)
    fetch.cached_index("w", _one)
    lock = path.with_suffix(".refreshing")
    assert lock.exists()
    fetch.refresh_index(*started[0][-2:])
    assert json.loads(path.read_text(encoding="utf-8")) == [{"id": 1}]
    assert not lock.exists()
    assert fetch.cached_index("w", _down) == [{"id": 1}]
    assert len(started) == 1


def test_a_failed_background_rebuild_holds_off_the_next(started):
    """The reason stays in the lock, and a repository that is down is not
    asked again by every search."""
    path = fetch.index_path("v")
    path.write_text(json.dumps([{"id": 5}]), encoding="utf-8")
    _aged(path, 40)
    fetch.cached_index("v", _down)
    with pytest.raises(OSError):
        fetch.refresh_index(*started[0][-2:])
    lock = path.with_suffix(".refreshing")
    assert "down" in lock.read_text(encoding="utf-8")
    assert fetch.cached_index("v", _down) == [{"id": 5}]
    assert len(started) == 1
    assert "its last rebuild failed" in fetch.index_notice("v")
    _aged(lock, 1)
    assert fetch.cached_index("v", _down) == [{"id": 5}]
    assert len(started) == 2


def test_a_forced_rebuild_that_fails_falls_back_on_the_copy_held(started):
    path = fetch.index_path("u")
    path.write_text(json.dumps([{"id": 6}]), encoding="utf-8")
    assert fetch.cached_index("u", _down, refresh=True) == [{"id": 6}]
    assert fetch.cached_index("u", _one, refresh=True) == [{"id": 1}]
    assert started == []


def test_a_builder_a_second_process_cannot_import_is_refused(started):
    with pytest.raises(TypeError, match="module-level"):
        fetch.cached_index("t", lambda: [{"id": 7}])


def test_a_failed_fetch_leaves_no_cached_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "CACHE_ROOT", tmp_path)

    def boom():
        raise OSError("down")

    with pytest.raises(OSError):
        fetch.cached_json("k", boom)
    assert list(tmp_path.rglob("*.json")) == []
    assert fetch.cached_json("k", lambda: {"a": 1}) == {"a": 1}
    assert fetch.cached_json("k", boom) == {"a": 1}


def test_a_missing_record_is_taken_as_the_answer_at_once(monkeypatch):
    """A 404 is not overload: it is asked once, never slept on, and not
    left for the serial pass."""
    import urllib.error

    asked = []

    def get_json(url, params, timeout):
        asked.append(url)
        if url.endswith("/absent"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return {"url": url}

    def no_sleep(seconds):
        raise AssertionError("slept on a settled answer")

    monkeypatch.setattr(fetch, "get_json", get_json)
    monkeypatch.setattr(fetch.time, "sleep", no_sleep)
    urls = ["u/a", "u/absent", "u/b", "u/absent"]
    assert fetch.fetch_many(urls, workers=2) == [
        {"url": "u/a"},
        None,
        {"url": "u/b"},
        None,
    ]
    assert sorted(asked) == sorted(urls)


def test_the_serial_pass_asks_a_straggler_once(monkeypatch):
    """Spaced out, overload has cleared; a record still failing is one the
    repository cannot serve, and is not backed off on a second time."""
    asked = []

    def get_json(url, params, timeout):
        asked.append(url)
        if url == "u/broken":
            raise OSError("500")
        return {"url": url}

    monkeypatch.setattr(fetch, "get_json", get_json)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)
    out = fetch.fetch_many(["u/a", "u/broken"], workers=2, attempts=4)
    assert out == [{"url": "u/a"}, None]
    assert asked.count("u/broken") == 4 + 1
