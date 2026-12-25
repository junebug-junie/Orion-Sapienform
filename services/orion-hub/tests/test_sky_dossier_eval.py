"""The dossier eval must not pass when it checked nothing (review of PR #5898, 2026-12-24)."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "evals" / "run_sky_dossier_eval.py"
_spec = importlib.util.spec_from_file_location("run_sky_dossier_eval", _PATH)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def _answers(monkeypatch, body):
    monkeypatch.setattr(ev.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(json.dumps(body).encode()))


def _dead(monkeypatch):
    def refuse(url, timeout):
        raise OSError("connection refused")
    monkeypatch.setattr(ev.urllib.request, "urlopen", refuse)


def test_a_dead_hub_fails_on_a_calm_day(monkeypatch):
    _dead(monkeypatch)
    _, fails = ev.ask_hub("http://hub", [], ["a:1"])
    assert len(fails) == 1 and "connection refused" in fails[0]


def test_a_refusal_never_reads_as_a_card_with_no_reason(monkeypatch):
    monkeypatch.setattr(ev.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"<html>log in</html>"))
    line, fails = ev.ask_hub("http://hub", ["a:1"], [])
    assert "0 opened with none; 1 could not be asked" in line and "could not be asked" in fails[0]
    _answers(monkeypatch, {"detail": "not signed in"})
    assert "1 could not be asked" in ev.ask_hub("http://hub", ["a:1"], [])[0]
    _answers(monkeypatch, {"status": {"severity": "red", "detail": ""}, "gaps": []})
    line, fails = ev.ask_hub("http://hub", ["a:1"], [])
    assert "1 opened with none; 0 could not be asked" in line and "no reason" in fails[0]


def test_nothing_to_ask_fails():
    assert ev.ask_hub("http://hub", [], [])[1]


def test_a_calm_card_needs_no_reason_and_a_red_one_does(monkeypatch):
    _answers(monkeypatch, {"status": {"severity": "normal", "detail": ""}, "gaps": []})
    assert ev.ask_hub("http://hub", [], ["a:1"])[1] == []
    assert ev.ask_hub("http://hub", ["a:1"], [])[1]


def test_a_kind_with_no_table_may_say_so():
    assert not ev.no_reason("", ["hub is not a stored table (this kind comes from a live snapshot)"])
    assert ev.no_reason("", ["no read grant on public.orion_metacog"])
    assert not ev.no_reason("timed out", [])
