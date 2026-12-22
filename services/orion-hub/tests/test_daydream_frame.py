"""The daydream frame resolver. Stores are callables, so nothing here touches a network or a disk."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from orion.core.bus.bus_schemas import AttachmentRefV1

from scripts.daydream_frame import (
    SEEING_NOTE,
    FrameResolve,
    daydream_was_reposted,
    resolve_daydream_frame,
    sniff_mime,
)

SHA = "ab" * 32
OTHER = "cd" * 32
PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"
NOW = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc)
BASE = "http://store.example/percepts"


def _resolve(sha=SHA, *, age=1200.0, enabled=True, percept=None, load=None, posted=False,
             repost=None, base=BASE, now=NOW):
    calls = {"percept": 0, "load": 0, "posted_check": 0, "repost": 0}

    def percept_get(_sha):
        calls["percept"] += 1
        if isinstance(percept, Exception):
            raise percept
        return percept

    def load_bytes(_sha):
        calls["load"] += 1
        if isinstance(load, Exception):
            raise load
        return load

    def already(_sha):
        calls["posted_check"] += 1
        if posted == "boom":
            raise RuntimeError("log down")
        return bool(posted)

    def do_repost(data):
        calls["repost"] += 1
        calls["repost_bytes"] = data
        if isinstance(repost, Exception):
            raise repost
        return SHA if repost is None else repost

    frame = resolve_daydream_frame(
        sha256=sha, age_sec=age, enabled=enabled, now=now,
        percept_get=percept_get, load_bytes=load_bytes, already_reposted=already,
        repost=do_repost if repost is not False else None,
        base_url=base,
    )
    return frame, calls


def test_flag_off_does_not_touch_a_store() -> None:
    frame, calls = _resolve(enabled=False, percept=PNG)
    assert frame.state == "off" and frame.ref is None and frame.decision("c") is None
    assert calls == {"percept": 0, "load": 0, "posted_check": 0, "repost": 0}


def test_a_bad_sha_is_missing_and_unread() -> None:
    frame, calls = _resolve("not-a-sha", percept=PNG)
    assert frame.state == "missing" and frame.sha256 == "" and frame.ref is None
    assert calls["percept"] == 0


def test_an_empty_store_url_fails_closed() -> None:
    frame, calls = _resolve(percept=PNG, base="")
    assert frame.state == "missing" and frame.ref is None and calls["percept"] == 0
    assert frame.message() == {"sha256": SHA, "state": "missing"}


def test_a_live_frame_is_one_ref_and_does_not_repost() -> None:
    frame, calls = _resolve(percept=PNG, age=20 * 60)
    assert frame.state == "live" and calls["repost"] == 0 and calls["load"] == 0
    ref = frame.ref
    assert ref is not None and ref["origin"] == "daydream"
    AttachmentRefV1.model_validate({k: v for k, v in ref.items()
                                    if k not in {"origin", "frames_expire_at", "painted_at"}})
    assert ref["mime"] == "image/png" and ref["bytes"] == len(PNG)
    assert ref["source_url"] == f"{BASE}/{SHA}" and ref["kind"] == "percept"
    painted = datetime.fromisoformat(ref["painted_at"])
    expires = datetime.fromisoformat(ref["frames_expire_at"])
    assert painted == NOW - timedelta(minutes=20)
    assert expires == painted + timedelta(hours=1)
    assert expires > NOW
    assert "caption" not in ref
    assert frame.message() == {"sha256": SHA, "state": "live"}
    assert set(frame.decision("corr")) == {"sha256", "state", "by", "correlation_id"}


def test_a_faded_file_is_not_posted_until_the_caller_allows_it() -> None:
    held, calls = _resolve(percept=None, load=PNG, repost=False)
    assert held.state == "faded" and held.ref is None and held.decision("c") is None
    assert calls["repost"] == 0 and calls["load"] == 1

    posted, again = _resolve(percept=None, load=PNG, repost=None)
    assert posted.state == "reposted" and again["repost"] == 1
    assert again["repost_bytes"] == PNG
    assert posted.ref["origin"] == "daydream"
    expires = datetime.fromisoformat(posted.ref["frames_expire_at"])
    assert expires == NOW + timedelta(hours=1)
    row = posted.decision("corr-1")
    assert row["state"] == "reposted" and row["reposted_at"] == NOW.isoformat()
    assert row["by"] == "endogenous_outreach" and "caption" not in row


def test_a_sha_already_reposted_is_refused_without_another_post() -> None:
    frame, calls = _resolve(percept=None, load=PNG, posted=True)
    assert frame.state == "repost_refused" and frame.ref is None
    assert calls["repost"] == 0 and calls["load"] == 0
    assert frame.message()["state"] == "repost_refused"


def test_a_missing_file_stays_missing() -> None:
    frame, calls = _resolve(percept=None, load=None)
    assert frame.state == "missing" and frame.ref is None and calls["repost"] == 0


def test_a_repost_of_a_different_sha_is_not_attached() -> None:
    frame, calls = _resolve(percept=None, load=PNG, repost=OTHER)
    assert frame.state == "missing" and frame.ref is None and calls["repost"] == 1


def test_a_store_error_does_not_repost() -> None:
    frame, calls = _resolve(percept=OSError("down"), load=PNG)
    assert frame.state == "missing" and calls["repost"] == 0 and calls["load"] == 0

    dark, calls = _resolve(percept=None, load=PNG, posted="boom")
    assert dark.state == "missing" and calls["repost"] == 0

    failed, calls = _resolve(percept=None, load=PNG, repost=RuntimeError("post failed"))
    assert failed.state == "missing" and calls["repost"] == 1 and failed.ref is None


def test_a_live_get_wins_over_an_earlier_repost() -> None:
    frame, calls = _resolve(percept=PNG, posted=True)
    assert frame.state == "live" and calls["posted_check"] == 0 and calls["repost"] == 0


@pytest.mark.parametrize("data,mime", [
    (b"\x89PNG\r\n\x1a\nrest", "image/png"),
    (b"\xff\xd8\xffrest", "image/jpeg"),
    (b"RIFF0000WEBP", "image/webp"),
    (b"GIF89arest", "image/gif"),
    (b"not an image", "image/png"),
])
def test_mime_comes_from_the_bytes(data, mime) -> None:
    assert sniff_mime(data) == mime


def test_the_seeing_note_names_the_painting_and_a_blind_seat() -> None:
    assert "painting organ" in SEEING_NOTE
    assert "vision host" in SEEING_NOTE
    assert "could not see" in SEEING_NOTE
    assert "do not describe" in SEEING_NOTE


def test_the_repost_check_reads_only_the_reposted_state(monkeypatch) -> None:
    import scripts.pg_engine as pg

    seen = {}

    class _Result:
        def first(self):
            return ("1",)

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, stmt, params):
            seen["sql"] = str(stmt)
            seen["params"] = params
            return _Result()

    class _Engine:
        def connect(self):
            return _Conn()

    monkeypatch.setattr(pg, "get_engine", lambda: _Engine())
    assert daydream_was_reposted(SHA.upper()) is True
    assert "reposted" in seen["sql"] and "sha256" in seen["sql"]
    assert seen["params"] == {"sha": SHA}
    assert "context_text" not in seen["sql"]


def test_a_dark_decision_log_refuses_to_guess(monkeypatch) -> None:
    import scripts.pg_engine as pg

    monkeypatch.setattr(pg, "get_engine", lambda: None)
    with pytest.raises(RuntimeError):
        daydream_was_reposted(SHA)


def test_live_io_reads_the_percept_store_and_posts_the_same_bytes(monkeypatch) -> None:
    from types import SimpleNamespace

    import orion.harness.attachment_staging as staging
    import orion.reverie.visual_storage as storage
    import scripts.daydream_frame as frames
    import scripts.retro_watch as watch
    import scripts.settings as hub_settings

    monkeypatch.setattr(hub_settings, "settings", SimpleNamespace(
        PERCEPT_STORE_BASE_URL="http://store/percepts/",
        PERCEPT_STORE_TIMEOUT_SEC=3,
        PERCEPT_STORE_TOKEN="tok",
        REVERIE_VISUAL_STORAGE_DIR="/rev",
    ))
    monkeypatch.setattr(staging, "fetch_percept", lambda sha, *, base_url, timeout_sec: b"live")
    monkeypatch.setattr(storage, "load_visual_artifact", lambda sha, *, base_dir: PNG)
    posted = {}

    def fake_post(data, *, base_url, token, timeout_sec):
        posted["data"] = data
        posted["base"] = base_url
        posted["token"] = token
        return SHA

    monkeypatch.setattr(watch, "post_percept", fake_post)
    monkeypatch.setattr(frames, "daydream_was_reposted", lambda sha: False)
    io = frames.live_frame_io()
    assert io.percept_get(SHA) == b"live"
    assert io.load_bytes(SHA) == PNG
    assert io.repost(PNG) == SHA
    assert posted["base"] == "http://store/percepts/" and posted["token"] == "tok"
    assert io.base_url == "http://store/percepts/"


def test_decision_row_omits_a_faded_hold() -> None:
    assert FrameResolve(state="faded", sha256=SHA).decision("c") is None
    assert FrameResolve(state="faded", sha256=SHA).message() is None
