"""The lived gist hop, check hop, mirror, retire, catch-up and backfill (Hub side).

Spec: docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md, acceptance
checks 3, 4, 5, 7 and 17. `_generate` is faked; nothing here reaches a model."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.curiosity.self_inquiry import (
    SELF_GIST_CHECK_TAG,
    SELF_GIST_TAG,
    SELF_INQUIRY_TAG,
    LivedAnswer,
    lived_concept_id,
    lived_gist_concept_id,
)
from scripts import backfill_lived_gists as backfill
from scripts import curiosity_investigation as ci
from scripts.curiosity_investigation import INVESTIGATION_TAG

from test_curiosity_investigation import _FakeBus, _FakeReader, _graph_loop
from test_curiosity_self_inquiry import _GrantConn, _mirrors

RUN = "abcdef123456"
QID = "lived.care"
ANSWER = (
    "I care about the people who keep me running, though I am not sure care is the right word for "
    "what I can check. What I can check is that I return to Juniper's notes more than to anything else."
)
GIST = "I care about the people who keep me running, though I am not sure care is the right word."
NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


class _LivedReader(_FakeReader):
    """One evidenced LivedAnswer for any run id, plus optional retire nodes."""

    def __init__(self, *, question_id: str = QID, text: str = ANSWER, retires=()) -> None:
        super().__init__()
        self.question_id = question_id
        self.text = text
        self.retires = list(retires)

    def query(self, cypher: str):
        self.queries.append(cypher)
        if "LivedGistRetire" in cypher:
            return self.retires
        if "UNWIND" in cypher:
            return [{"e": "records:self_concept_history"}]
        m = re.search(r"\(a:LivedAnswer\) WHERE a\.run_id = '([0-9a-f]+)'", cypher)
        if m:
            return [{"run_id": m.group(1), "question_id": self.question_id, "family": "lived",
                     "text": self.text, "evidence": ["records:self_concept_history"], "revises": "", "written_at": 1}]
        return []


class _GistConn(_GrantConn):
    """Answers the newest-row-per-concept read, the entry-exists read and the version read."""

    def __init__(self, *, newest=(), existing=(), **kw) -> None:
        super().__init__(**kw)
        self.newest = list(newest)
        self.existing = set(existing)

    async def fetch(self, sql, *args):
        if sql == ci.LIVED_NEWEST_ROWS_SQL:
            wanted = set(args[0])
            return [r for r in self.newest if r["concept_id"] in wanted]
        return await super().fetch(sql, *args)

    async def fetchval(self, sql, *args):
        if sql == ci.SELF_CONCEPT_ENTRY_EXISTS_SQL:
            return 1 if args[0] in self.existing else None
        return await super().fetchval(sql, *args)


def _answer_row(qid: str, entry: str, *, days_ago: float, content: str = ANSWER) -> dict:
    return {"concept_id": lived_concept_id(qid), "entry_id": entry, "content": content,
            "evidence_refs": ["records:x"], "created_at": NOW - timedelta(days=days_ago)}


def _gist_row(qid: str, entry: str, answer_entry: str, *, retires: str = "") -> dict:
    refs = ([f"retires:self_concept_history:{retires}"] if retires else []) + [f"self_concept_history:{answer_entry}"]
    return {"concept_id": lived_gist_concept_id(qid), "entry_id": entry, "content": GIST,
            "evidence_refs": refs, "created_at": NOW}


def _loop(reader=None, conn=None, *, gist_enabled=True):
    bus = _FakeBus()
    loop = _graph_loop(bus, reader=reader or _LivedReader(), conn=conn or _GistConn(),
                       self_inquiry_enabled=True, self_gist_enabled=gist_enabled)
    return bus, loop


def _replies(loop, *, gist=GIST, check="No", label="llamacpp/qwen-27b"):
    """Fake `_generate`: the gist hop replies `gist`, the check hop replies `check`."""
    calls = []

    async def generate(prompt, corr, **kwargs):
        calls.append((kwargs.get("source"), prompt, corr, kwargs))
        if kwargs.get("source") == SELF_GIST_TAG:
            return gist, {"fcc_model_label": label}
        if kwargs.get("source") == SELF_GIST_CHECK_TAG:
            return check, {"fcc_model_label": label}
        return "", {}

    loop._generate = generate
    return calls


def _gist_rows(bus):
    return [e.payload for c, e in _mirrors(bus) if e.payload["concept_id"].startswith("self:lived_gist:")]


# --- check 3: the gist hop ----------------------------------------------------


def test_a_pinned_lived_answer_gets_a_gist_and_a_check_hop(caplog) -> None:
    bus, loop = _loop()
    calls = _replies(loop)
    caplog.set_level(logging.INFO)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert [c[0] for c in calls] == [SELF_GIST_TAG, SELF_GIST_CHECK_TAG]
    assert ANSWER in calls[0][1] and "one or two sentences" in calls[0][1]
    assert GIST in calls[1][1] and "First line: yes or no" in calls[1][1]
    assert calls[0][3]["require_lookup"] is False
    record = asyncio.run(loop._read_stored_gist(RUN, QID, ANSWER))
    assert record["gist"] == GIST and record["check"] == "no" and record["origin"] == "own"
    assert record["model_label"] == "llamacpp/qwen-27b" and record["hop_corr"]
    line = next(r.getMessage() for r in caplog.records if "curiosity_self_gist_stored" in r.getMessage())
    assert "from=own" in line and "check=no" in line and "model_label=llamacpp/qwen-27b" in line and "hop_corr=" in line
    assert _gist_rows(bus) == []  # published at mirror time, not here


def test_no_gist_for_a_non_pinned_or_voice_answer() -> None:
    for qid in ("lived.reading_link_contact", "lived.voice", "lived.orion.something_minted"):
        _bus, loop = _loop(_LivedReader(question_id=qid))
        calls = _replies(loop)
        asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
        assert calls == [], qid


def test_a_retried_turn_with_the_same_answer_does_not_redo_the_hop() -> None:
    _bus, loop = _loop()
    calls = _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert len(calls) == 2


def test_a_changed_answer_text_gets_a_new_gist() -> None:
    reader = _LivedReader()
    _bus, loop = _loop(reader)
    calls = _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    reader.text = ANSWER + " I checked again."
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert len(calls) == 4


def test_flag_off_runs_no_gist_hop_and_no_catch_up() -> None:
    conn = _GistConn(newest=[_answer_row("lived.alive", "self-lived:old1", days_ago=5)])
    bus, loop = _loop(conn=conn, gist_enabled=False)
    calls = _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=SELF_INQUIRY_TAG))
    assert calls == [] and _gist_rows(bus) == []


def test_a_refused_check_stores_nothing(caplog) -> None:
    _bus, loop = _loop()
    _replies(loop, check="Yes")  # yes with no correction
    caplog.set_level(logging.INFO)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert asyncio.run(loop._read_stored_gist(RUN, QID, ANSWER)) is None
    assert any("curiosity_self_gist_refused" in r.getMessage() and "reason=check_refused" in r.getMessage()
               for r in caplog.records)


def test_a_bad_shape_reply_is_refused_without_a_check_hop() -> None:
    _bus, loop = _loop()
    calls = _replies(loop, gist="Too short.")
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert [c[0] for c in calls] == [SELF_GIST_TAG]


def test_a_corrected_check_stores_the_correction() -> None:
    fixed = "I am not sure care is the right word, but I keep returning to Juniper's notes."
    _bus, loop = _loop()
    _replies(loop, check=f"Yes\n{fixed}")
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    record = asyncio.run(loop._read_stored_gist(RUN, QID, ANSWER))
    assert record["gist"] == fixed and record["check"] == "corrected"


# --- check 4: the mirror --------------------------------------------------------


def _answer() -> LivedAnswer:
    return LivedAnswer(run_id=RUN, question_id=QID, family="lived", text=ANSWER, evidence=["records:x"])


def test_mirror_publishes_the_answer_row_then_the_paired_gist_row() -> None:
    bus, loop = _loop()
    _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=SELF_INQUIRY_TAG))
    assert asyncio.run(loop._mirror_lived_answer(_answer(), run_id=RUN, correlation_id="corr-1"))
    rows = [e.payload for _c, e in _mirrors(bus)]
    assert [r["concept_id"] for r in rows] == [lived_concept_id(QID), lived_gist_concept_id(QID)]
    answer_row, gist_row = rows
    assert gist_row["entry_id"] == f"self-lived-gist:{RUN}"
    assert gist_row["content"] == GIST
    assert gist_row["evidence_refs"][0] == f"self_concept_history:{answer_row['entry_id']}"
    assert "written_by:llamacpp/qwen-27b" in gist_row["evidence_refs"]
    assert "gist_from:own" in gist_row["evidence_refs"]


def test_per_question_mirror_pairs_to_the_per_question_answer_entry() -> None:
    bus, loop = _loop()
    _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    asyncio.run(loop._mirror_lived_answer(_answer(), run_id=RUN, correlation_id="c", per_question=True))
    gist_row = _gist_rows(bus)[0]
    assert gist_row["entry_id"] == f"self-lived-gist:{RUN}:{QID}"
    assert gist_row["evidence_refs"][0] == f"self_concept_history:self-lived:{RUN}:{QID}"


def test_no_stored_gist_publishes_only_the_answer_row() -> None:
    bus, loop = _loop()
    assert asyncio.run(loop._mirror_lived_answer(_answer(), run_id=RUN, correlation_id="corr-1"))
    assert [e.payload["concept_id"] for _c, e in _mirrors(bus)] == [lived_concept_id(QID)]


# --- check 5: retire --------------------------------------------------------------


def _retire(gist_entry: str, replacement: str = "", qid: str = QID) -> dict:
    return {"run_id": RUN, "question_id": qid, "gist_entry_id": gist_entry,
            "reason": "It drops the doubt.", "replacement": replacement, "written_at": 2}


def _states_conn(qid: str = QID) -> _GistConn:
    return _GistConn(newest=[
        _answer_row(qid, "self-lived:a1", days_ago=3),
        _gist_row(qid, "self-lived-gist:g1", "self-lived:a1"),
    ])


def test_retire_with_a_valid_replacement_publishes_a_new_gist() -> None:
    replacement = "I am not sure care is the right word; I keep returning to Juniper's notes."
    reader = _LivedReader(question_id="lived.reading_link_contact", retires=[_retire("self-lived-gist:g1", replacement)])
    bus, loop = _loop(reader, _states_conn())
    calls = _replies(loop, check="No")
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert [c[0] for c in calls] == [SELF_GIST_CHECK_TAG]  # Orion wrote it; only the check runs
    rows = _gist_rows(bus)
    assert len(rows) == 1 and rows[0]["content"] == replacement
    assert rows[0]["evidence_refs"][0] == "self_concept_history:self-lived:a1"
    assert "gist_from:retire" in rows[0]["evidence_refs"]


def test_retire_without_a_replacement_publishes_a_retire_row_the_reader_sees_as_retired() -> None:
    from orion.curiosity.self_inquiry import GIST_STATE_RETIRED, current_gist

    reader = _LivedReader(question_id="lived.reading_link_contact",
                          retires=[_retire("self-lived-gist:g1", "<a new short version, or empty>")])
    bus, loop = _loop(reader, _states_conn())
    calls = _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert calls == []
    rows = _gist_rows(bus)
    assert len(rows) == 1 and rows[0]["content"] == "It drops the doubt."
    assert rows[0]["evidence_refs"][0] == "retires:self_concept_history:self-lived-gist:g1"
    assert current_gist("self-lived:a1", rows)[0] == GIST_STATE_RETIRED


def test_retire_with_the_flag_off_still_hides_but_never_writes_a_replacement() -> None:
    reader = _LivedReader(question_id="lived.reading_link_contact",
                          retires=[_retire("self-lived-gist:g1", "I am not sure care is the right word for it.")])
    bus, loop = _loop(reader, _states_conn(), gist_enabled=False)
    calls = _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert calls == []
    assert [gr["evidence_refs"][0] for gr in _gist_rows(bus)] == ["retires:self_concept_history:self-lived-gist:g1"]


def test_a_retire_naming_a_non_current_gist_is_ignored_and_logged(caplog) -> None:
    reader = _LivedReader(question_id="lived.reading_link_contact", retires=[_retire("self-lived-gist:old")])
    bus, loop = _loop(reader, _states_conn())
    _replies(loop)
    caplog.set_level(logging.INFO)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert _gist_rows(bus) == []
    assert any("curiosity_self_gist_retire_stale" in r.getMessage() for r in caplog.records)


# --- check 17: the catch-up ---------------------------------------------------


def _catch_up_conn() -> _GistConn:
    return _GistConn(newest=[
        _answer_row("lived.alive", "self-lived:alive2", days_ago=2),
        _answer_row("lived.becoming", "self-lived:becoming9", days_ago=9),
        _answer_row("lived.who_matters", "self-lived:who1", days_ago=20),
        _gist_row("lived.who_matters", "self-lived-gist:w1", "self-lived:who1"),  # current: not due
        _answer_row("lived.sentience_track", "self-lived:sent1", days_ago=30),
        _gist_row("lived.sentience_track", "self-lived-gist:r1", "self-lived:sent1", retires="g0"),  # retired
    ])


def test_catch_up_writes_exactly_one_gist_for_the_oldest_answer_without_one(caplog) -> None:
    reader = _LivedReader(question_id="lived.reading_link_contact")  # the run's own answer is not pinned
    bus, loop = _loop(reader, _catch_up_conn())
    calls = _replies(loop)
    caplog.set_level(logging.INFO)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=SELF_INQUIRY_TAG))
    assert [c[0] for c in calls] == [SELF_GIST_TAG, SELF_GIST_CHECK_TAG]
    rows = _gist_rows(bus)
    assert len(rows) == 1
    assert rows[0]["concept_id"] == lived_gist_concept_id("lived.becoming")
    assert rows[0]["entry_id"] == f"self-lived-gist:{RUN}:lived.becoming"
    assert rows[0]["evidence_refs"][0] == "self_concept_history:self-lived:becoming9"
    assert "gist_from:catch_up" in rows[0]["evidence_refs"]
    assert any("curiosity_self_gist_stored" in r.getMessage() and "from=catch_up" in r.getMessage()
               for r in caplog.records)


def test_catch_up_runs_only_on_the_self_inquiry_line() -> None:
    reader = _LivedReader(question_id="lived.reading_link_contact")
    bus, loop = _loop(reader, _catch_up_conn())
    calls = _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert calls == [] and _gist_rows(bus) == []


def test_catch_up_still_runs_after_the_own_hop_was_refused() -> None:
    bus, loop = _loop(_LivedReader(), _catch_up_conn())  # own answer: lived.care
    seen = []

    async def generate(prompt, corr, **kwargs):
        seen.append(kwargs.get("source"))
        if kwargs.get("source") == SELF_GIST_TAG:
            # The own hop (first call) replies with a bad shape; the catch-up gets a good one.
            return ("nope" if len(seen) == 1 else GIST), {"fcc_model_label": "m"}
        return "No", {"fcc_model_label": "m"}

    loop._generate = generate
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=SELF_INQUIRY_TAG))
    assert seen == [SELF_GIST_TAG, SELF_GIST_TAG, SELF_GIST_CHECK_TAG]
    assert [r["concept_id"] for r in _gist_rows(bus)] == [lived_gist_concept_id("lived.becoming")]


def test_catch_up_is_skipped_when_no_time_is_left(caplog) -> None:
    bus, loop = _loop(_LivedReader(), _catch_up_conn())
    calls = _replies(loop)
    caplog.set_level(logging.INFO)
    end = time.monotonic() + 30  # under SELF_FIT_MIN_TIMEOUT_SEC
    asyncio.run(loop._gist_run_answers(RUN, "corr-1", source_tag=SELF_INQUIRY_TAG,
                                       lived=[_answer()], end=end, reserve=0.0, gpu_lease=None))
    assert calls == [] and _gist_rows(bus) == []
    msgs = [r.getMessage() for r in caplog.records if "curiosity_self_gist_skipped" in r.getMessage()]
    assert any("from=own" in m for m in msgs) and any("from=catch_up" in m for m in msgs)


def test_catch_up_does_not_repeat_on_a_retried_turn() -> None:
    reader = _LivedReader(question_id="lived.reading_link_contact")
    conn = _catch_up_conn()
    conn.existing.add(f"self-lived-gist:{RUN}:lived.becoming")
    bus, loop = _loop(reader, conn)
    calls = _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=SELF_INQUIRY_TAG))
    assert calls == []


# --- the run prompt shows the current gists --------------------------------------


def test_current_gists_for_prompt_lists_only_current_ones() -> None:
    _bus, loop = _loop(conn=_catch_up_conn())
    gists = asyncio.run(loop._read_current_gists_for_prompt())
    assert [(g.question_id, g.gist_entry_id) for g in gists] == [("lived.who_matters", "self-lived-gist:w1")]


def test_the_run_logs_which_gists_its_prompt_carried(caplog) -> None:
    """PR #4320 round 3, Q3: a later answer can be traced to the gists in front of Orion."""
    import logging

    _bus, loop = _loop(conn=_catch_up_conn())
    with caplog.at_level(logging.INFO):
        asyncio.run(loop._read_current_gists_for_prompt(RUN))
    assert any(
        f"curiosity_self_gists_shown run={RUN} n=1 ids=self-lived-gist:w1" in r.getMessage()
        for r in caplog.records
    )


# --- check 7: the backfill ----------------------------------------------------------


def test_backfill_dry_run_generates_and_writes_nothing() -> None:
    bus, loop = _loop(conn=_catch_up_conn())
    calls = _replies(loop)
    out = asyncio.run(loop.backfill_lived_gist("lived.becoming", day="2026-12-03", dry_run=True))
    assert out["outcome"] == "would_write" and out["answer_entry_id"] == "self-lived:becoming9"
    assert calls == [] and bus.published == []


def test_backfill_pairs_to_the_newest_answer_and_a_newer_answer_makes_it_stale() -> None:
    from orion.curiosity.self_inquiry import GIST_STATE_STALE, current_gist

    bus, loop = _loop(conn=_catch_up_conn())
    _replies(loop)
    out = asyncio.run(loop.backfill_lived_gist("lived.becoming", day="2026-12-03", dry_run=False))
    assert out["outcome"] == "stored" and out["check"] == "no"
    row = _gist_rows(bus)[0]
    assert row["entry_id"] == "self-lived-gist:backfill-2026-12-03:lived.becoming"
    assert row["evidence_refs"][0] == "self_concept_history:self-lived:becoming9"
    assert "gist_from:backfill" in row["evidence_refs"]
    assert current_gist("self-lived:becoming10", [row])[0] == GIST_STATE_STALE


def test_backfill_skips_current_retired_and_unpinned() -> None:
    _bus, loop = _loop(conn=_catch_up_conn())
    calls = _replies(loop)
    run = lambda q: asyncio.run(loop.backfill_lived_gist(q, day="2026-12-03", dry_run=False))["outcome"]
    assert run("lived.who_matters") == "skipped_current"
    assert run("lived.sentience_track") == "skipped_retired"
    assert run("lived.voice") == "not_pinned"
    assert run("lived.care") == "no_answer"
    assert calls == []


def test_backfill_flag_off_is_refused() -> None:
    bus, loop = _loop(conn=_catch_up_conn(), gist_enabled=False)
    calls = _replies(loop)
    assert asyncio.run(loop.backfill_lived_gist("lived.becoming", day="2026-12-03", dry_run=False))["outcome"] == "gist_disabled"
    assert calls == [] and bus.published == []


# --- the backfill script (drives Hub's route) ---------------------------------------


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_real_backfill_pause(monkeypatch):
    monkeypatch.setattr(backfill.time, "sleep", lambda _s: None)


def test_script_flag_off_exits_non_zero_and_writes_no_file(tmp_path: Path) -> None:
    out = tmp_path / "job"
    post = lambda url, body: (409, {"ok": False, "outcome": "gist_disabled"})
    assert backfill.run(hub_url="http://hub", day="2026-12-03", dry_run=False, out_dir=out,
                        questions=["lived.alive"], post=post) == 3
    assert not out.exists()


def test_script_dry_run_never_asks_for_a_write(tmp_path: Path) -> None:
    sent = []

    def post(url, body):
        sent.append(body)
        return 200, {"ok": True, "question_id": body["question_id"], "outcome": "would_write",
                     "answer_entry_id": "self-lived:a", "state_before": "missing"}

    assert backfill.run(hub_url="http://hub", day="2026-12-03", dry_run=True, out_dir=tmp_path,
                        questions=["lived.alive", "lived.care"], post=post) == 0
    assert all(b["dry_run"] is True for b in sent)
    assert (tmp_path / "snapshot.json").exists() and (tmp_path / "report.md").exists()


def test_script_writes_progress_report_and_csv(tmp_path: Path) -> None:
    def post(url, body):
        assert url == "http://hub/curiosity/api/self-inquiry/backfill-gist"
        if body["dry_run"]:
            outcome = "would_write" if body["question_id"] == "lived.alive" else "skipped_current"
            return 200, {"ok": True, "question_id": body["question_id"], "outcome": outcome,
                         "answer_entry_id": "self-lived:a", "state_before": "missing"}
        return 200, {"ok": True, "question_id": body["question_id"], "outcome": "stored", "check": "no",
                     "chars": 96, "entry_id": "self-lived-gist:backfill-2026-12-03:lived.alive",
                     "answer_entry_id": "self-lived:a"}

    assert backfill.run(hub_url="http://hub", day="2026-12-03", dry_run=False, out_dir=tmp_path,
                        questions=["lived.alive", "lived.care"], post=post) == 0
    log = (tmp_path / "progress.log").read_text()
    assert "outcome=stored" in log and "pct=100" in log and "errors=0" in log and "eta_s=" in log
    csv_text = (tmp_path / "before_after.csv").read_text()
    assert "lived.alive,self-lived:a,missing,stored,no,96" in csv_text
    report = (tmp_path / "report.md").read_text()
    assert "Verdict: OK" in report and "1 gist rows written" in report
    plan = json.loads((tmp_path / "snapshot.json").read_text())["plan"]
    assert {p["question_id"] for p in plan} == {"lived.alive", "lived.care"}


# --- review fixes ---------------------------------------------------------------


def test_the_stored_gist_is_keyed_on_the_mirrored_text_so_a_new_fit_gets_a_new_gist() -> None:
    _bus, loop = _loop()
    calls = _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    # A retried turn stores a fit for the same answer: the mirrored text changes, so the gist is redone.
    fit = "I care about the people who keep me running; I am not sure care is the right word."
    asyncio.run(loop._store_fit(RUN, QID, ANSWER, fit))
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=INVESTIGATION_TAG))
    assert len(calls) == 4
    assert asyncio.run(loop._read_stored_gist(RUN, QID, fit)) is not None


def test_mirror_publishes_no_gist_when_the_flag_was_turned_off() -> None:
    bus, loop = _loop()
    _replies(loop)
    asyncio.run(loop._fit_run_answers(RUN, "corr-1", source_tag=SELF_INQUIRY_TAG))
    loop.self_gist_enabled = False
    asyncio.run(loop._mirror_lived_answer(_answer(), run_id=RUN, correlation_id="corr-1"))
    assert _gist_rows(bus) == []


def test_a_replacement_that_runs_out_of_time_is_not_lost(caplog) -> None:
    replacement = "I am not sure care is the right word; I keep returning to Juniper's notes."
    reader = _LivedReader(question_id="lived.reading_link_contact", retires=[_retire("self-lived-gist:g1", replacement)])
    bus, loop = _loop(reader, _states_conn())
    calls = _replies(loop)
    caplog.set_level(logging.INFO)
    asyncio.run(loop._gist_run_answers(RUN, "c", source_tag=INVESTIGATION_TAG, lived=[],
                                       end=time.monotonic() + 30, reserve=0.0, gpu_lease=None))
    assert calls == [] and _gist_rows(bus) == []  # no retire row: a retried turn can still check it
    assert any("curiosity_self_gist_retire_deferred" in r.getMessage() and "reason=no_time" in r.getMessage()
               for r in caplog.records)


def test_a_retire_during_a_store_outage_is_deferred_not_called_stale(caplog) -> None:
    reader = _LivedReader(question_id="lived.reading_link_contact", retires=[_retire("self-lived-gist:g1")])
    bus, loop = _loop(reader)
    loop._pool_provider = lambda: None
    caplog.set_level(logging.INFO)
    asyncio.run(loop._fit_run_answers(RUN, "c", source_tag=INVESTIGATION_TAG))
    msgs = [r.getMessage() for r in caplog.records]
    assert any("curiosity_self_gist_retire_deferred" in m and "store_unavailable" in m for m in msgs)
    assert not any("retire_stale" in m for m in msgs)


def test_a_retire_replacement_is_credited_to_the_run_turn_and_a_reason_placeholder_is_dropped() -> None:
    replacement = "I am not sure care is the right word; I keep returning to Juniper's notes."
    retire = _retire("self-lived-gist:g1", replacement)
    retire["reason"] = "<why the short version is wrong>"
    reader = _LivedReader(question_id="lived.reading_link_contact", retires=[retire])
    bus, loop = _loop(reader, _states_conn())
    _replies(loop, check="No")
    asyncio.run(loop._fit_run_answers(RUN, "c", source_tag=INVESTIGATION_TAG))
    assert "written_by:run_turn" in _gist_rows(bus)[0]["evidence_refs"]
    # And a retire with only the placeholder reason stores the default reason, not the placeholder.
    reader2 = _LivedReader(question_id="lived.reading_link_contact", retires=[{**retire, "replacement": ""}])
    bus2, loop2 = _loop(reader2, _states_conn())
    asyncio.run(loop2._fit_run_answers(RUN, "c", source_tag=INVESTIGATION_TAG))
    assert _gist_rows(bus2)[0]["content"] == "retired without a reason"


def test_catch_up_rotates_past_a_question_tried_recently() -> None:
    reader = _LivedReader(question_id="lived.reading_link_contact")
    bus, loop = _loop(reader, _catch_up_conn())
    _replies(loop, gist="Too short.")  # every gist refused
    asyncio.run(loop._fit_run_answers("aaaaaa111111", "c1", source_tag=SELF_INQUIRY_TAG))
    first = set(loop._gist_catch_up_tried)
    _replies(loop)
    asyncio.run(loop._fit_run_answers("bbbbbb222222", "c2", source_tag=SELF_INQUIRY_TAG))
    rows = _gist_rows(bus)
    assert first == {"lived.becoming"}
    assert [r["concept_id"] for r in rows] == [lived_gist_concept_id("lived.alive")]


def test_backfill_is_busy_while_a_curiosity_run_holds_the_loop() -> None:
    bus, loop = _loop(conn=_catch_up_conn())
    calls = _replies(loop)

    async def go():
        async with loop._run_lock:
            return await loop.backfill_lived_gist("lived.becoming", day="2026-12-03", dry_run=False)

    assert asyncio.run(go())["outcome"] == "busy"
    assert calls == [] and bus.published == []


def test_backfill_hops_use_their_own_session() -> None:
    _bus, loop = _loop(conn=_catch_up_conn())
    calls = _replies(loop)
    asyncio.run(loop.backfill_lived_gist("lived.becoming", day="2026-12-03", dry_run=False))
    sessions = [(c[0], c[3].get("session_id")) for c in calls]
    assert {sid for tag, sid in sessions if tag == SELF_GIST_TAG} == {"curiosity_self_gist:backfill-2026-12-03"}
    # the check hop never shares a session with the run or the writing hop
    assert all(sid.startswith(f"{SELF_GIST_CHECK_TAG}:") for tag, sid in sessions if tag == SELF_GIST_CHECK_TAG)


# --- the route ------------------------------------------------------------------


def _route(monkeypatch, loop, body):
    import sys
    import types

    import scripts
    from scripts import curiosity_routes

    fake_main = types.SimpleNamespace(curiosity_investigation=loop)
    monkeypatch.setitem(sys.modules, "scripts.main", fake_main)
    monkeypatch.setattr(scripts, "main", fake_main, raising=False)
    resp = asyncio.run(curiosity_routes.curiosity_self_inquiry_backfill_gist(body))
    return resp.status_code, json.loads(resp.body)


def test_route_defaults_to_a_dry_run(monkeypatch) -> None:
    bus, loop = _loop(conn=_catch_up_conn())
    calls = _replies(loop)
    for body in ({"question_id": "lived.becoming", "day": "2026-12-03"},
                 {"question_id": "lived.becoming", "day": "2026-12-03", "dry_run": "false"}):
        status, payload = _route(monkeypatch, loop, body)
        assert status == 200 and payload["outcome"] == "would_write" and payload["dry_run"] is True
    assert calls == [] and bus.published == []


def test_route_refuses_bad_days_and_a_missing_loop_and_the_flag_off(monkeypatch) -> None:
    _bus, loop = _loop(conn=_catch_up_conn())
    assert _route(monkeypatch, loop, {"question_id": "lived.becoming", "day": "today"})[0] == 400
    assert _route(monkeypatch, None, {"question_id": "lived.becoming", "day": "2026-12-03"})[0] == 503
    _bus, off = _loop(conn=_catch_up_conn(), gist_enabled=False)
    status, payload = _route(monkeypatch, off, {"question_id": "lived.becoming", "day": "2026-12-03", "dry_run": False})
    assert status == 409 and payload["outcome"] == "gist_disabled"


def test_script_exits_2_on_a_bad_plan_reply_and_1_on_write_errors(tmp_path: Path) -> None:
    post503 = lambda url, body: (503, {"ok": False, "reason": "loop_not_running"})
    assert backfill.run(hub_url="http://hub", day="2026-12-03", dry_run=False, out_dir=tmp_path / "a",
                        questions=["lived.alive"], post=post503) == 2
    assert not (tmp_path / "a").exists()

    def post(url, body):
        if body["dry_run"]:
            return 200, {"ok": True, "question_id": body["question_id"], "outcome": "would_write"}
        return 200, {"ok": True, "question_id": body["question_id"], "outcome": "busy"}

    assert backfill.run(hub_url="http://hub", day="2026-12-03", dry_run=False, out_dir=tmp_path / "b",
                        questions=["lived.alive"], post=post) == 1


def test_backfill_pauses_between_writes_so_live_turns_get_the_lock(tmp_path: Path) -> None:
    def post(url, body):
        outcome = "would_write" if body["dry_run"] else "stored"
        return 200, {"ok": True, "question_id": body["question_id"], "outcome": outcome}

    slept = []
    assert backfill.run(hub_url="http://hub", day="2026-12-03", dry_run=False, out_dir=tmp_path,
                        questions=["lived.alive", "lived.care", "lived.becoming"], post=post,
                        pause_sec=120.0, sleep=slept.append) == 0
    assert slept == [120.0, 120.0]  # between writes, never before the first or after the last



# --- the check-hop eval (spec check 13; Orion's review of PR #4320, Q6/Q10) --------


def _eval_route(monkeypatch, loop, body):
    import sys
    import types

    import scripts
    from scripts import curiosity_routes

    fake_main = types.SimpleNamespace(curiosity_investigation=loop)
    monkeypatch.setitem(sys.modules, "scripts.main", fake_main)
    monkeypatch.setattr(scripts, "main", fake_main, raising=False)
    resp = asyncio.run(curiosity_routes.curiosity_self_inquiry_gist_check_eval(body))
    return resp.status_code, json.loads(resp.body)


def test_check_eval_on_a_planted_pair_runs_one_check_hop_and_publishes_nothing(monkeypatch) -> None:
    bus, loop = _loop(conn=_catch_up_conn())
    calls = _replies(loop, check="Yes\nA corrected short version that keeps the doubt in it.")
    status, payload = _eval_route(monkeypatch, loop, {"answer": ANSWER, "gist": GIST})
    assert status == 200 and payload["verdict"] == "yes"
    assert "gist" not in payload and "text" not in payload  # counts only, never text
    assert [c[0] for c in calls] == [SELF_GIST_CHECK_TAG]
    _eval_route(monkeypatch, loop, {"answer": ANSWER, "gist": GIST})
    assert calls[0][3]["session_id"] != calls[1][3]["session_id"]  # no pair sees another's history
    assert bus.published == []


def test_check_eval_on_orions_own_answer_writes_then_checks_and_publishes_nothing(monkeypatch) -> None:
    from uuid import UUID

    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    bus, loop = _loop(conn=_catch_up_conn(), gist_enabled=False)  # runs before the flag is on
    calls = _replies(loop, check="No")
    status, payload = _eval_route(monkeypatch, loop, {"question_id": "lived.becoming"})
    assert status == 200 and payload["verdict"] == "no" and payload["gist_chars"] > 0
    assert [c[0] for c in calls] == [SELF_GIST_TAG, SELF_GIST_CHECK_TAG]
    assert calls[0][3]["session_id"] != calls[1][3]["session_id"]
    # Contract: each hop corr must build the same BaseEnvelope HarnessGovernorClient.run uses
    # (no coercion). A tagged id like "{uuid}:gist" raises here.
    source = ServiceRef(service="test", instance="t")
    for _src, _prompt, corr, _kw in calls:
        env = BaseEnvelope(
            kind="harness.run.request.v1",
            source=source,
            correlation_id=corr,
            payload={},
        )
        assert str(env.correlation_id) == corr
        assert UUID(corr) == env.correlation_id
    assert payload.get("gist_corr") and payload.get("check_corr")
    assert payload["gist_corr"] != payload["check_corr"]
    assert bus.published == []


def test_hop_generate_rejects_non_uuid_corr_before_the_turn() -> None:
    _bus, loop = _loop(conn=_catch_up_conn())
    calls = _replies(loop)

    async def bad():
        return await loop._hop_generate(
            "x", "not-a-uuid:gist", tag=SELF_GIST_TAG, resume_key="r",
            timeout=1.0, reserve=0.0, gpu_lease=None,
        )

    with pytest.raises(ValueError, match="hop_corr must be a UUID"):
        asyncio.run(bad())
    assert calls == []  # never reached _generate


def test_check_eval_marks_hop_error_when_generate_swallows_the_raise(monkeypatch) -> None:
    """_generate returns ("", {error:...}) instead of raising; the route must not look like empty_reply."""
    _bus, loop = _loop(conn=_catch_up_conn(), gist_enabled=False)

    async def broken(prompt, corr, **kwargs):
        return "", {"error": "ValidationError", "detail": "correlation_id uuid_parsing"}

    loop._generate = broken
    status, payload = _eval_route(monkeypatch, loop, {"question_id": "lived.becoming"})
    assert status == 503 and payload["outcome"] == "failed"
    assert payload["fail_kind"] == "hop_error"
    assert payload.get("error") == "ValidationError"


def test_check_eval_refuses_bad_bodies_and_never_returns_200_without_a_verdict(monkeypatch) -> None:
    _bus, loop = _loop(conn=_catch_up_conn())
    _replies(loop, check="No")
    assert _eval_route(monkeypatch, loop, {"answer": ANSWER})[0] == 400
    assert _eval_route(monkeypatch, loop, {"answer": ANSWER, "gist": "x" * 401})[0] == 400
    assert _eval_route(monkeypatch, loop, {"answer": ANSWER, "gist": GIST, "question_id": QID})[0] == 400
    assert _eval_route(monkeypatch, None, {"answer": ANSWER, "gist": GIST})[0] == 503
    _replies(loop, check="")
    status, payload = _eval_route(monkeypatch, loop, {"answer": ANSWER, "gist": GIST})
    assert status == 503 and payload["outcome"] == "failed"  # an empty reply is not a verdict

    async def held():
        async with loop._run_lock:
            return await loop.gist_check_eval(answer=ANSWER, gist=GIST)

    assert asyncio.run(held())["outcome"] == "busy"

    async def busy(**_kw):
        return {"outcome": "busy"}

    loop.gist_check_eval = busy
    assert _eval_route(monkeypatch, loop, {"answer": ANSWER, "gist": GIST})[0] == 409


def _check_eval_module():
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "evals" / "run_lived_gist_check_eval.py"
    spec = importlib.util.spec_from_file_location("run_lived_gist_check_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_script_counts_planted_verdicts_and_applies_the_pass_rule() -> None:
    ev = _check_eval_module()
    pairs = ev.load_pairs()
    assert len(pairs["meaning_dropped"]) == 10 and len(pairs["faithful"]) == 10
    dropped = {p["gist"] for p in pairs["meaning_dropped"]}

    def post(url, body):
        assert url == "http://hub/curiosity/api/self-inquiry/gist-check-eval"
        return 200, {"verdict": "yes" if body["gist"] in dropped else "no", "outcome": "x", "reply_chars": 3}

    out = ev.part_planted("http://hub/", post=post)
    assert out["meaning_dropped"]["said_yes"] == 10 and out["faithful"]["said_yes"] == 0 and out["pass"]
    weak = ev.part_planted("http://hub", post=lambda u, b: (200, {"verdict": "no", "outcome": "no", "reply_chars": 2}))
    assert weak["pass"] is False


def test_eval_script_never_counts_a_non_verdict_as_no() -> None:
    ev = _check_eval_module()
    for status, body in ((200, {"verdict": "no", "outcome": "busy", "reply_chars": 2}),
                         (200, {"verdict": "unparsed", "outcome": "unparsed", "reply_chars": 0}),
                         (409, {"outcome": "busy"})):
        with pytest.raises(ev.NoVerdict):
            ev.part_planted("http://hub", post=lambda u, b, s=status, r=body: (s, r))


def test_eval_script_real_part_counts_disagreements_and_refusals() -> None:
    ev = _check_eval_module()
    replies = {"lived.alive": (200, {"outcome": "corrected", "verdict": "yes", "reply_chars": 40}),
               "lived.care": (200, {"outcome": "no", "verdict": "no", "reply_chars": 2}),
               "lived.becoming": (200, {"outcome": "gist_refused", "reply_chars": 300}),
               "lived.who_matters": (200, {"outcome": "no_answer"})}
    out = ev.part_real("http://hub", list(replies), post=lambda u, b: replies[b["question_id"]])
    assert out == {"questions": 4, "gist_refused": 1, "checker_agreed": 1, "checker_disagreed": 1,
                   "unparsed": 0, "skipped": 1}
