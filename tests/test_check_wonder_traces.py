"""What the wonder leak check reads: columns that exist, by an index, and one bounded lookup in the vector store."""
from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from orion.durable_runs.turn_identity import durable_turn_correlation_id, wonder_turn_correlation_id
from scripts import check_wonder_traces as check

MODELS = Path(__file__).resolve().parents[1] / "services/orion-sql-writer/app/models"


def _columns(table: str) -> set[str]:
    for path in MODELS.glob("*.py"):
        for part in path.read_text(encoding="utf-8").split("__tablename__ = ")[1:]:
            if part.startswith(f'"{table}"'):
                body = part.split("\nclass ")[0]
                return {named or attr for attr, named in re.findall(r'^    (\w+) = Column\((?:"(\w+)")?', body, re.M)}
    raise AssertionError(f"no model writes {table}")


@pytest.mark.parametrize("table", sorted(check.TRACE_SQL))
def test_a_trace_query_names_only_columns_the_table_has(table):
    sql = check.TRACE_SQL[table]
    named = set(re.findall(r"(\w+)::text", sql)) | set(re.findall(r"(\w+) (?:=|BETWEEN)", sql)) | set(re.findall(r"SELECT (?:coalesce\()?(\w+)", sql))
    assert len(named) >= 2 and named <= _columns(table) | {"coalesce"}, named - _columns(table)
    assert re.search(r"WHERE (correlation_id = ANY|run_id =|created_at BETWEEN)", sql), "every one reads by an index"
    assert "producer" not in sql, "leak reads key on turn ids, not on hub vs orion-hub"


@pytest.fixture
def store():
    """A stand-in for Chroma: it keeps what it was asked and answers with what it holds."""
    asked, held = [], set()

    class Handler(BaseHTTPRequestHandler):
        slow = 0.0

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            asked.append((self.path, body))
            time.sleep(Handler.slow)
            try:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"ids": [i for i in body["ids"] if i in held]}).encode())
            except OSError:
                pass

        def log_message(self, *_a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/c", asked, held, Handler
    server.shutdown()


def test_the_vector_store_is_asked_once_by_exact_id(store):
    url, asked, held, _ = store
    assert check.scan_main_store(url, ["a", "b"]) == {"rows": 2, "rows_with_a_word": 0, "scope": "id"}
    held.add("b")
    assert check.scan_main_store(url, ["a", "b"]) == {"rows": 2, "rows_with_a_word": 1, "scope": "id"}
    assert asked == [("/c/get", {"ids": ["a", "b"], "include": []})] * 2, "ids only: no text search, no paging, no count"


def test_a_slow_store_is_left_at_the_first_timeout_and_never_reads_as_clean(store, monkeypatch):
    url, asked, _, handler = store
    monkeypatch.setattr(check, "STORE_TIMEOUT_SEC", 0.1)
    handler.slow = 0.5
    assert check.scan_main_store(url, ["a"]) == check.FAILED and len(asked) == 1


def test_every_closing_is_checked_and_one_finding_fails_them_all(monkeypatch, capsys):
    monkeypatch.setattr(check, "closings", lambda _dsn: ["w1", "w2", "w3"])
    seen, bad = [], {"w1"}
    monkeypatch.setattr(check, "check_sitting", lambda sid, _args: seen.append(sid) or int(sid in bad))
    argv = ["--every-closing", "--dsn", "x"]
    assert check.main(argv) == 1 and seen == ["w1", "w2", "w3"] and '"clean": 2' in capsys.readouterr().out
    bad.clear()
    assert check.main(argv) == 0

    def hub_is_down(sid, _args):
        seen.append(sid)
        raise OSError("SECRETWORD")

    monkeypatch.setattr(check, "check_sitting", hub_is_down)
    seen.clear()
    assert check.main(argv) == 1 and seen == ["w1", "w2", "w3"] and "SECRETWORD" not in capsys.readouterr().out
    monkeypatch.setattr(check, "closings", lambda _dsn: [])
    assert check.main(argv) == 1, "nothing checked is not clean"


def test_a_kept_reply_of_a_sitting_fails_the_check(store, monkeypatch, capsys):
    url, asked, held, _ = store
    monkeypatch.setattr(check, "fetch_sitting_from_hub", lambda *_a: {"turns": [{"reply": "words that are long enough to look for"}]})
    turn_corr = durable_turn_correlation_id("wonder-1", "wonder-1", "lease-a", 1)
    real = wonder_turn_correlation_id(turn_corr, 2)
    monkeypatch.setattr(check, "scan_postgres", lambda *_a: ({"harness_turn_trace": {"rows": 1, "rows_with_a_word": 0}}, [real], 1))
    argv = ["--sitting-id", "wonder-1", "--dsn", "x", "--main-store", url]
    assert check.main(argv) == 0
    held.add(real)
    assert check.main(argv) == 1 and "long enough" not in capsys.readouterr().out
    held.clear()
    held.add(wonder_turn_correlation_id("wonder-1", 2))
    assert check.main(argv) == 0, "hashing the sitting id is the wrong turn id"


def test_live_turn_ids_hash_the_durable_run_turn_not_the_sitting_id():
    sitting = "wonder-20261231T212248"
    lease_id, generation = "lease-live", 3
    turn_corr = durable_turn_correlation_id(sitting, sitting, lease_id, generation)
    ids = check.turn_ids_from_run(sitting, sitting, [(lease_id, generation)])
    assert wonder_turn_correlation_id(turn_corr, 1) in ids
    assert wonder_turn_correlation_id(sitting, 1) not in ids
    assert turn_corr in ids


def test_lookup_turn_ids_reads_the_sittings_gpu_hold():
    sitting = "wonder-1"
    lease_id, generation = "lease-a", 2

    class _Conn:
        def execute(self, sql, params=None):
            class _R:
                def __init__(self, rows):
                    self._rows = rows

                def fetchall(self):
                    return self._rows

            if "substrate_durable_run_state" in sql and "correlation_id" in sql:
                return _R([("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",)])
            if "gpu_pool_leases" in sql:
                return _R([(lease_id, generation)])
            if "turn_fence" in sql:
                return _R([])
            if "llm_call_usage" in sql:
                return _R([])
            raise AssertionError(sql)

    ids = check.lookup_turn_ids(_Conn(), sitting)
    turn_corr = durable_turn_correlation_id(sitting, sitting, lease_id, generation)
    stored_uuid_turn = durable_turn_correlation_id(sitting, "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", lease_id, generation)
    assert wonder_turn_correlation_id(turn_corr, 2) in ids
    assert wonder_turn_correlation_id(sitting, 2) not in ids
    assert wonder_turn_correlation_id(stored_uuid_turn, 2) in ids, "stored UUID is tried too, sitting id is required"


def test_leak_sql_never_filters_on_producer_name():
    for sql in check.TRACE_SQL.values():
        assert "producer" not in sql
        assert "orion-hub" not in sql
        assert re.search(r"\bhub\b", sql) is None
    assert "producer" not in check.INTENDED_WANT_SQL
    assert check.SURFACE_SCOPE["grammar_events"] == "window"
    assert check.SURFACE_SCOPE["harness_turn_trace"] == "id"


def test_concern_hop_words_are_an_intended_road_not_a_leak():
    needle = "Finish the town before painting."
    fetched = [
        ('{"pointer": "wonder_turn"}', '{"source": "wonder"}'),
        ('{"user_message": "Concern from wonder: Finish the town before painting.", "source": "curiosity_wonder"}',
         '{"source": "curiosity_wonder"}'),
    ]
    leak_rows, intended_rows = check.split_cockpit_rows(fetched)
    assert check.count_hits(leak_rows, [needle]) == 0
    assert len(intended_rows) == 1
    assert check.count_hits(intended_rows, [needle]) == 1


def test_empty_surface_is_a_read_not_a_failure(store, monkeypatch, capsys):
    url, _, _, _ = store
    monkeypatch.setattr(check, "fetch_sitting_from_hub", lambda *_a: {"turns": [{"reply": "words that are long enough to look for"}]})
    monkeypatch.setattr(check, "scan_postgres", lambda *_a: ({
        "harness_turn_trace": {"rows": 1, "rows_with_a_word": 0, "scope": "id"},
        "cockpit_turn_sighting": {"rows": 0, "rows_with_a_word": 0, "scope": "id", "intended_concern_rows": 0},
        "grammar_events": {"rows": 12, "rows_with_a_word": 0, "scope": "window"},
        "intended_want_road": {"rows": 0, "rows_with_a_word": 0, "scope": "intended"},
    }, ["turn-1"], 1))
    argv = ["--sitting-id", "wonder-1", "--dsn", "x", "--main-store", url]
    assert check.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["empty_reads"] >= 1
    assert out["turn_ids_used"] == 1
    assert out["surfaces"]["cockpit_turn_sighting"]["rows"] == 0
    assert out["surfaces"]["grammar_events"]["scope"] == "window"
    assert out["total_rows_with_a_word"] == 0
    assert "intended" in out["claim"]


def test_a_miscounted_concern_road_fails_the_check(store, monkeypatch, capsys):
    url, _, _, _ = store
    monkeypatch.setattr(check, "fetch_sitting_from_hub", lambda *_a: {"turns": [{"reply": "words that are long enough to look for"}]})
    monkeypatch.setattr(check, "scan_postgres", lambda *_a: ({
        "harness_turn_trace": {"rows": 1, "rows_with_a_word": 0, "scope": "id"},
        "cockpit_turn_sighting": {"rows": 0, "rows_with_a_word": 0, "scope": "id", "intended_concern_rows": 1},
        "intended_want_road": {"rows": 0, "rows_with_a_word": 0, "scope": "intended"},
    }, ["turn-1"], 1))
    argv = ["--sitting-id", "wonder-1", "--dsn", "x", "--main-store", url]
    assert check.main(argv) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["surfaces"]["cockpit_turn_sighting"]["intended_concern_rows"] == 1
    assert out["surface_errors"] >= 1
