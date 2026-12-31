"""The car's pictures may stay up to 50 hours. Nothing else may, and never longer.

Design: docs/superpowers/specs/2026-12-29-body-house-map-design.md, parts 1 and 8.
Times are written out by hand: 50 h = 180000 s.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import pathlib
import sys
import time

import pytest

SERVICE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE))

from app.storage import PerceptStore, effective_keep_seconds  # noqa: E402

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
WAV = b"RIFF" + b"\x00\x00\x00\x00" + b"WAVE" + b"fmt " + b"\x00" * 60
MP4 = b"\x00\x00\x00\x18" + b"ftyp" + b"isom" + b"\x00" * 64
SHA = hashlib.sha256(JPEG).hexdigest()

HOUR = 3600
LONG = 180_000
T0 = 1_800_000_000.0
KEY = "the-planners-key"


@pytest.fixture()
def store(tmp_path) -> PerceptStore:
    return PerceptStore(tmp_path / "percepts")


def put_long(store, at, data=JPEG, mime="image/jpeg", keep=LONG):
    return store.put(data, mime=mime, keep_long_seconds=keep, retention_seconds=HOUR, now=at)


def there_after(store, at, keep=LONG) -> bool:
    store.sweep(max_age_seconds=HOUR, keep_long_seconds=keep, now=at)
    return store._blob(SHA).exists()


def files(store) -> list[str]:
    return sorted(p.name for p in store.root.iterdir())


# -- how long ---------------------------------------------------------------


def test_a_car_picture_is_there_after_49_hours_and_gone_after_51(store) -> None:
    put_long(store, T0)
    assert json.loads(store._keep(SHA).read_text()) == {"first_stored_at": T0, "until": T0 + 180_000}
    assert there_after(store, T0 + 49 * HOUR)
    assert not there_after(store, T0 + 51 * HOUR)
    assert files(store) == [], "a file was left beside the deleted picture"


def test_it_goes_exactly_at_its_end(store) -> None:
    put_long(store, T0)
    assert there_after(store, T0 + LONG - 1)
    assert not there_after(store, T0 + LONG)


@pytest.mark.parametrize("again", ["long", "plain"])
def test_storing_it_again_never_moves_the_end(store, again) -> None:
    put_long(store, T0)
    for hours in (1, 30, 49.9):
        if again == "long":
            put_long(store, T0 + hours * HOUR)
        else:
            store.put(JPEG, mime="image/jpeg", now=T0 + hours * HOUR)
        assert json.loads(store._keep(SHA).read_text())["until"] == T0 + LONG
    assert store.remaining_seconds(SHA, max_age_seconds=HOUR, keep_long_seconds=LONG, now=T0 + 49 * HOUR) == HOUR
    assert there_after(store, T0 + 49.95 * HOUR), "a second store shortened it"
    assert not there_after(store, T0 + 50 * HOUR), "a second store lengthened it"


def test_a_picture_that_was_there_already_counts_from_its_first_storing(store) -> None:
    """Plain stores refresh the picture's own mtime, so that is not when it was first stored."""
    store.put(JPEG, mime="image/jpeg", now=T0)
    store.put(JPEG, mime="image/jpeg", now=T0 + 0.9 * HOUR)
    put_long(store, T0 + 1.5 * HOUR)
    assert json.loads(store._keep(SHA).read_text()) == {"first_stored_at": T0, "until": T0 + 180_000}


def test_a_long_store_of_an_old_picture_gives_a_normal_hour_and_never_past_51(store) -> None:
    """Plain stores kept it alive for two days. A 50 h end now would be sooner than the normal hour."""
    for half_hours in range(99):  # up to 49 h
        store.put(JPEG, mime="image/jpeg", now=T0 + half_hours * HOUR / 2)
    put_long(store, T0 + 49.5 * HOUR)
    assert not store._keep(SHA).exists()
    assert there_after(store, T0 + 50.4 * HOUR)
    for minutes in (25, 35, 45, 55):  # asking again and again does not carry it on
        put_long(store, T0 + 50 * HOUR + minutes * 60)
        assert there_after(store, T0 + 50 * HOUR + minutes * 60)
    assert not there_after(store, T0 + 51 * HOUR + 1)


def test_an_unknown_first_storing_gets_the_normal_time(store) -> None:
    store.put(JPEG, mime="image/jpeg", now=T0)
    store._mime(SHA).unlink()
    put_long(store, T0 + 60)
    assert not store._keep(SHA).exists()
    assert not there_after(store, T0 + 2 * HOUR)


@pytest.mark.parametrize("data,mime", [(WAV, "audio/wav"), (MP4, "video/mp4")])
def test_sound_and_video_are_never_kept_long(store, data, mime) -> None:
    sha = put_long(store, T0, data=data, mime=mime)
    assert not store._keep(sha).exists()
    assert store.sweep(max_age_seconds=HOUR, keep_long_seconds=LONG, now=T0 + 2 * HOUR) == 1


def test_the_cap_is_in_the_code(store) -> None:
    assert effective_keep_seconds(KEY, 999_999, HOUR) == 180_000
    put_long(store, T0, keep=999_999)
    assert json.loads(store._keep(SHA).read_text())["until"] == T0 + 180_000
    assert not there_after(store, T0 + LONG, keep=999_999)


@pytest.mark.parametrize("token,seconds", [("", LONG), ("  ", LONG), (KEY, 0), (KEY, -5), (KEY, HOUR), (KEY, 60)])
def test_keeping_long_is_off(token, seconds) -> None:
    assert effective_keep_seconds(token, seconds, HOUR) == 0


# -- the setting changes later ----------------------------------------------


def test_turning_it_off_brings_a_kept_picture_back_to_one_hour(store) -> None:
    put_long(store, T0)
    assert there_after(store, T0 + 0.9 * HOUR, keep=0)
    assert not there_after(store, T0 + 2 * HOUR, keep=0)
    assert files(store) == []


def test_a_lower_setting_shortens_a_kept_picture(store) -> None:
    put_long(store, T0)
    assert there_after(store, T0 + 9 * HOUR, keep=10 * HOUR)
    assert not there_after(store, T0 + 11 * HOUR, keep=10 * HOUR)


# -- a sidecar that cannot be believed --------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        None,
        b"",
        b"not json",
        b"\xff\xfe\x00",
        b"[]",
        b"{}",
        b'{"first_stored_at": 1800000000}',
        b'{"first_stored_at": "1800000000", "until": "1800100000"}',
        b'{"first_stored_at": true, "until": 1800100000}',
        b'{"first_stored_at": NaN, "until": NaN}',
        b'{"first_stored_at": 1800000000, "until": Infinity}',
        b'{"first_stored_at": 1800000000, "until": 1800180002}',  # over the cap
        b'{"first_stored_at": 1800000000, "until": 1799999999}',  # ends before it starts
        b'{"first_stored_at": 1800100000, "until": 1800200000}',  # first stored in the future
    ],
)
def test_a_missing_or_absurd_end_time_means_one_hour(store, text) -> None:
    put_long(store, T0)
    if text is None:
        store._keep(SHA).unlink()
    else:
        store._keep(SHA).write_bytes(text)
    assert there_after(store, T0 + 0.9 * HOUR)
    assert not there_after(store, T0 + 2 * HOUR)
    assert files(store) == []


def test_a_failed_sidecar_write_still_stores_the_picture(store, monkeypatch) -> None:
    monkeypatch.setattr(store, "_keep", lambda sha: store.root / "no-such-dir" / f"{sha}.keep")
    put_long(store, T0)
    assert store.get(SHA)[0] == JPEG
    assert store.remaining_seconds(SHA, max_age_seconds=HOUR, keep_long_seconds=LONG, now=T0) == HOUR


def test_the_sweep_removes_leftovers_and_nothing_that_is_not_ours(store) -> None:
    other = "a" * 64
    put_long(store, T0)
    (store.root / f"{other}.keep").write_text("{}")
    (store.root / f"{other}.mime").write_text("image/jpeg")
    (store.root / f"{other}.7.part").write_bytes(JPEG)
    os.utime(store.root / f"{other}.7.part", (T0, T0))
    (store.root / "notes.keep").write_text("not mine")
    assert there_after(store, T0 + 2 * HOUR)
    assert files(store) == sorted([f"{SHA}.bin", f"{SHA}.keep", f"{SHA}.mime", "notes.keep"])


def test_an_old_end_time_does_not_end_a_new_picture(store) -> None:
    store._keep(SHA).write_text(json.dumps({"first_stored_at": T0 - LONG, "until": T0}))
    store.put(JPEG, mime="image/jpeg", now=T0 + 10)
    assert there_after(store, T0 + 20)
    assert not store._keep(SHA).exists()


# -- over HTTP --------------------------------------------------------------


@pytest.fixture()
def load(tmp_path, monkeypatch):
    """The real app on its own folder. Every key is set here, so no live .env can reach the test."""
    from fastapi.testclient import TestClient

    def _load(**env):
        values = {
            "PERCEPT_STORE_DIR": str(tmp_path / "http"),
            "PERCEPT_STORE_TOKEN": "",
            "PERCEPT_RETENTION_SECONDS": "3600",
            "PERCEPT_KEEP_LONG_TOKEN": KEY,
            "PERCEPT_KEEP_LONG_SECONDS": "180000",
            "PERCEPT_ALLOWED_MIMES": "image/jpeg,image/png,image/webp,audio/wav,video/mp4",
            **env,
        }
        for name, value in values.items():
            monkeypatch.setenv(name, value)
        for name in ("app.main", "app.settings"):
            sys.modules.pop(name, None)
        main = importlib.import_module("app.main")
        assert main.store.root == tmp_path / "http"
        return main, TestClient(main.app)

    yield _load
    for name in ("app.main", "app.settings"):
        sys.modules.pop(name, None)


ASK = {"X-Orion-Percept-Keep-Token": KEY}


def test_post_with_the_key_is_kept_50_hours_and_the_sweep_agrees(load) -> None:
    main, client = load()
    got = client.post("/percepts", content=JPEG, headers=ASK)
    assert got.status_code == 200
    assert got.json() == {"sha256": SHA, "mime": "image/jpeg", "bytes": 68, "keep_seconds": 180_000}
    keep = main.store._keep(SHA)
    first = json.loads(keep.read_text())["first_stored_at"]
    # 49 hours pass
    keep.write_text(json.dumps({"first_stored_at": first - 49 * HOUR, "until": first + HOUR}))
    os.utime(main.store._blob(SHA), (first - 49 * HOUR,) * 2)
    main._sweep()
    assert client.get(f"/percepts/{SHA}").content == JPEG
    again = client.post("/percepts", content=JPEG, headers=ASK).json()["keep_seconds"]
    assert HOUR - 30 <= again <= HOUR
    # and two more
    keep.write_text(json.dumps({"first_stored_at": first - 51 * HOUR, "until": first - HOUR}))
    main._sweep()
    assert client.get(f"/percepts/{SHA}").status_code == 404


@pytest.mark.parametrize(
    "env,headers",
    [
        ({}, {}),
        ({}, {"X-Orion-Percept-Keep-Token": "wrong"}),
        ({}, {"X-Orion-Percept-Keep-Token": ""}),
        ({}, {b"X-Orion-Percept-Keep-Token": b"caf\xe9"}),
        ({"PERCEPT_KEEP_LONG_TOKEN": ""}, {"X-Orion-Percept-Keep-Token": ""}),
        ({"PERCEPT_KEEP_LONG_TOKEN": ""}, ASK),
        ({"PERCEPT_KEEP_LONG_SECONDS": "0"}, ASK),
    ],
)
def test_without_the_right_key_a_picture_gets_an_hour_and_no_error(load, env, headers) -> None:
    main, client = load(**env)
    got = client.post("/percepts", content=JPEG, headers=headers)
    assert got.status_code == 200 and got.json()["keep_seconds"] == 3600
    assert not main.store._keep(SHA).exists()
    os.utime(main.store._blob(SHA), (time.time() - 2 * HOUR,) * 2)
    main._sweep()
    assert client.get(f"/percepts/{SHA}").status_code == 404


def test_the_key_does_not_help_sound_or_video(load) -> None:
    _, client = load()
    for data in (WAV, MP4):
        assert client.post("/percepts", content=data, headers=ASK).json()["keep_seconds"] == 3600


def test_the_shared_token_still_comes_first(load) -> None:
    _, client = load(PERCEPT_STORE_TOKEN="shared")
    assert client.post("/percepts", content=JPEG, headers=ASK).status_code == 401
    assert client.delete(f"/percepts/{SHA}", headers=ASK).status_code == 401
    both = {**ASK, "X-Orion-Percept-Token": "shared"}
    assert client.post("/percepts", content=JPEG, headers=both).json()["keep_seconds"] == 180_000
    assert client.delete(f"/percepts/{SHA}", headers={"X-Orion-Percept-Token": "shared"}).status_code == 403
    assert client.delete(f"/percepts/{SHA}", headers=both).json() == {"deleted": True}


def test_delete_removes_the_picture_and_everything_beside_it(load) -> None:
    main, client = load()
    client.post("/percepts", content=JPEG, headers=ASK)
    client.post("/percepts", content=PNG)
    (main.store.root / f"{SHA}.7.part").write_bytes(JPEG)
    got = client.delete(f"/percepts/{SHA}", headers=ASK)
    assert got.status_code == 200 and got.json() == {"deleted": True}
    assert not [name for name in files(main.store) if name.startswith(SHA)]
    assert len(files(main.store)) == 2, "another picture was touched"
    assert client.get(f"/percepts/{SHA}").status_code == 404
    assert client.delete(f"/percepts/{SHA}", headers=ASK).json() == {"deleted": False}


@pytest.mark.parametrize(
    "env,headers",
    [
        ({}, {}),
        ({}, {"X-Orion-Percept-Keep-Token": "wrong"}),
        ({"PERCEPT_KEEP_LONG_TOKEN": ""}, ASK),
        ({"PERCEPT_KEEP_LONG_TOKEN": ""}, {"X-Orion-Percept-Keep-Token": ""}),
    ],
)
def test_delete_without_the_key_is_refused(load, env, headers) -> None:
    main, client = load(**env)
    client.post("/percepts", content=JPEG)
    assert client.delete(f"/percepts/{SHA}", headers=headers).status_code == 403
    assert main.store._blob(SHA).exists()


def test_delete_of_a_bad_hash_is_400(load) -> None:
    _, client = load()
    assert client.delete("/percepts/not-a-hash", headers=ASK).status_code == 400


def test_the_access_log_of_a_delete_holds_only_the_short_hash(load) -> None:
    load()
    log = logging.getLogger("uvicorn.access")

    def said(method):
        args = ("1.2.3.4:5", method, f"/percepts/{SHA}", "1.1", 200)
        record = log.makeRecord(log.name, logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d', args, None)
        assert log.filter(record)
        return record.getMessage()

    assert SHA not in said("DELETE") and f"/percepts/{SHA[:12]} " in said("DELETE")
    assert SHA in said("GET")


def test_stats_counts_each_kind_apart(load) -> None:
    main, client = load()
    client.post("/percepts", content=JPEG, headers=ASK)
    client.post("/percepts", content=PNG)
    now = time.time()
    main.store._keep(SHA).write_text(json.dumps({"first_stored_at": now - 1000, "until": now + 1000}))
    s = client.get("/stats").json()
    assert (s["count"], s["bytes"], s["retention_seconds"], s["keep_long_seconds"]) == (2, 68 + 72, 3600, 180_000)
    assert (s["long_kept"]["count"], s["long_kept"]["bytes"]) == (1, 68)
    assert (s["normal"]["count"], s["normal"]["bytes"]) == (1, 72)
    assert 1000 <= s["long_kept"]["oldest_age_seconds"] < 1030 and s["normal"]["oldest_age_seconds"] < 30
    assert SHA not in json.dumps(s)


def test_a_setting_above_the_cap_is_cut_with_a_warning_at_start(load) -> None:
    from loguru import logger

    _, client = load(PERCEPT_KEEP_LONG_SECONDS="999999")
    said: list[str] = []
    sink = logger.add(lambda m: said.append(str(m)), level="INFO")
    try:
        with client:
            assert client.post("/percepts", content=JPEG, headers=ASK).json()["keep_seconds"] == 180_000
    finally:
        logger.remove(sink)
    assert any("above the cap" in line for line in said)
    assert KEY not in "".join(said) and SHA not in "".join(said)
