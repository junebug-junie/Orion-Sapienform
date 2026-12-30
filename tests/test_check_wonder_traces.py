"""What the wonder leak check reads: columns that exist, by an index, and one bounded lookup in the vector store."""
from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from orion.durable_runs.turn_identity import wonder_turn_correlation_id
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
    assert check.scan_main_store(url, ["a", "b"]) == {"rows": 2, "rows_with_a_word": 0}
    held.add("b")
    assert check.scan_main_store(url, ["a", "b"]) == {"rows": 2, "rows_with_a_word": 1}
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
    argv = ["--sitting-id", "wonder-1", "--dsn", "", "--main-store", url]
    assert check.main(argv) == 0
    held.add(wonder_turn_correlation_id("wonder-1", 2))
    assert check.main(argv) == 1 and "long enough" not in capsys.readouterr().out
