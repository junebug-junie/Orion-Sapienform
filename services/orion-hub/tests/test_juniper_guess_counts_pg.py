"""Which pairs count: the same known model on both sides, and nothing she could have read (PR #6038, Orion's review of 2026-12-29).

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from test_ask_names_pg import ADMIN_DSN
from test_juniper_card_memory_pg import ANSWER
from test_juniper_guess_pg import Bus, _loop, ready
from test_juniper_guess_routes_pg import HERS, _page, _run

from orion.curiosity.ask_juniper import parse_ask
from scripts import curiosity_investigation as ci
from scripts import juniper_guess as jg
from scripts import juniper_guess_routes

pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
RUN = "aa11bb22cc33"     # the graph takes no shorter id
BIG, SMALL = "qwen9-big-iq3", "Tern-Small-PQ2.gguf"
SOURCES = """
CREATE TABLE substrate_durable_run_state (run_id text, status text, detail json, created_at timestamptz DEFAULT now());
CREATE TABLE harness_turn_trace (correlation_id text PRIMARY KEY, run_artifact jsonb);
CREATE TABLE gpu_pool_events (holder text, event text, generated_at timestamptz);
CREATE TABLE journal_entries (entry_id text PRIMARY KEY, title text, body text, created_at timestamptz DEFAULT now());
CREATE TABLE chat_history_log (response text, created_at timestamp);
CREATE TABLE notify_requests (title text, body_text text, body_md text, message_full_text text, event_kind text, created_at timestamp);
CREATE TABLE orion_day_letter (note_md text, carry_forward_md text, created_at timestamptz DEFAULT now());
CREATE TABLE self_concept_history (concept_id text, content text, change_note text, created_at timestamptz DEFAULT now());
CREATE TABLE orion_session_turn (speaker text, body text, created_at timestamptz DEFAULT now());
CREATE TABLE orion_consult_turn (speaker text, text text, created_at timestamptz DEFAULT now());
CREATE TABLE dream_day (day_text text, note text, created_at timestamptz DEFAULT now());
CREATE TABLE dreams (tldr text, narrative text, created_at timestamp);
CREATE TABLE reverie_question (question text, why text, created_at timestamptz DEFAULT now());
CREATE TABLE wonder_page (words text, created_at timestamptz DEFAULT now());
"""


@pytest.fixture(autouse=True)
def wiki(tmp_path, monkeypatch):
    (tmp_path / "dig" / "wiki").mkdir(parents=True)
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "dig"))
    return tmp_path / "dig" / "wiki"


async def run_record(pool, *, model=BIG, text="I looked at the shelf.", started=None):
    started = started or datetime.now(timezone.utc) - timedelta(minutes=9)
    await pool.execute(SOURCES)
    await pool.execute(
        "INSERT INTO substrate_durable_run_state VALUES ('aa11bb22cc33', 'completed', json_build_object('turn_correlation_id', 't1', "
        "'harness_started_at', $1::text, 'finding_text', 'A short one.', 'journal_entry_id', 'j1', 'harness_elapsed_sec', 512.5))", started.isoformat())
    await pool.execute("INSERT INTO harness_turn_trace VALUES ('t1', jsonb_build_object('fcc_served_model', $1::text, 'final_text', $2::text, 'step_count', 89))",
                       model, text)
    await pool.execute("INSERT INTO gpu_pool_events VALUES ('durable-runs:aa11bb22cc33', 'granted', now() - interval '10 minutes')")
    await pool.execute("INSERT INTO journal_entries VALUES ('j1', 'The shelf', 'Two of them stood there.')")


class Models(Bus):
    """Each call is served by the next model in the list, and says its number."""

    def __init__(self, *models, during=None):
        super().__init__(during=during)
        self.models = list(models)

    async def rpc_request(self, channel, envelope, **kw):
        n = len(self.sent)
        reply = await super().rpc_request(channel, envelope, **kw)
        reply["data"] |= {"final_text": f"You'll say the loud one {n}.", "metadata": {"model": self.models[n]}}
        return reply


class Graph:
    """A run that asked has notes and an outcome. gone: the part the graph lost."""

    def __init__(self, notes=("I stood there a while.",), boom=None, findings=(), outcome="Nothing more.", gone=""):
        self.notes, self.findings, self.outcome, self.gone = notes, findings, outcome, gone
        self.boom, self.asked = boom, []

    def query(self, cypher):
        self.asked.append(cypher)
        if self.boom:
            raise self.boom
        kind = "notes" if "(h:Hop)" in cypher else "findings" if "(f:Finding)" in cypher else "outcome"
        rows = {"notes": [{"n": 1, "note": n} for n in self.notes], "findings": [{"text": t, "evidence": None} for t in self.findings],
                "outcome": [{"run_id": RUN, "reach_out_why": self.outcome}]}[kind]
        return [] if kind == self.gone else rows


async def second_guess(pool, bus, monkeypatch, *, written=None):
    """The stranger's turn as a restarted Hub takes it up: from the row, with nothing handed over."""
    monkeypatch.setattr(jg, "SAME_MODEL_WAIT_SEC", 0)
    monkeypatch.setattr(jg, "RUN_RECORD_WAIT_SEC", 0)
    await pool.execute("UPDATE juniper_guess SET written_at = $1", written or datetime.now(timezone.utc))
    (waiting,) = await jg.cards_waiting_for_a_stranger(pool)
    return await jg.ask_the_stranger(pool, bus, waiting, route="agent", source=ci.ServiceRef(name="t", version="0", node="t"),
                                     request_channel="req", result_prefix="res")


async def tap(client, monkeypatch, ask_id, graph=None, pick="left"):
    monkeypatch.setattr(juniper_guess_routes, "_graph", lambda: graph)
    assert (await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})).status_code == 200
    r = await client.post(f"/api/asks/{ask_id}/closer", json={"pick": pick})
    assert r.status_code == 200 and set(r.json()) == {"ok", "pick", "left_is"}    # at the tap she is not told
    return (await _page(client))["counts"]


def test_one_name_for_one_set_of_weights():
    assert jg.model_name("/models/gguf/Tern-Small-PQ2.gguf") == jg.model_name("tern-small-pq2") == "tern-small-pq2"
    # The run's record drops ".gguf" before it writes the name, the gateway does not.
    assert jg.model_name("Qwen9-Big-IQ3-00001-of-00002.gguf") == jg.model_name("Qwen9-Big-IQ3-00001-of-00002") == "qwen9-big-iq3"
    for nothing in (None, "", "<synthetic>", "Active-GGUF-Model", "agent"):
        assert jg.model_name(nothing) is None


def test_a_pair_from_one_model_counts_and_both_models_are_kept(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        bus = Models(BIG.upper() + ".gguf")
        assert await second_guess(pool, bus, monkeypatch) == "guessed" and len(bus.sent) == 1
        row = await pool.fetchrow("SELECT * FROM juniper_guess")
        assert [row[k] for k in ("guess_model", "guess_route", "stranger_model", "stranger_route")] == [BIG, "agent", BIG, "agent"]
        counts = await tap(client, monkeypatch, ask_id, Graph(["I stood there a while."]))
        assert counts["pairs"] == 1 and counts["other_model"] == counts["model_unknown"] == counts["seen"] == counts["not_checked"] == 0
        assert await pool.fetchval("SELECT seen_before_tap FROM juniper_guess") == "no"
    _run(body, monkeypatch)


def test_the_stranger_is_asked_again_until_the_same_model_answers(monkeypatch):
    async def body(pool, client, published):
        await ready(pool, run_id=RUN)
        await run_record(pool)
        bus = Models(SMALL, BIG, BIG)
        await second_guess(pool, bus, monkeypatch)
        assert len(bus.sent) == 2 and bus.sent[0][1]["context"]["messages"] == bus.sent[1][1]["context"]["messages"]
        row = await pool.fetchrow("SELECT stranger_guess, stranger_model FROM juniper_guess")
        assert tuple(row) == ("You'll say the loud one 1.", BIG)
    _run(body, monkeypatch)


def test_a_pair_from_two_models_can_be_tapped_and_does_not_count(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        bus = Models(SMALL, SMALL, SMALL, BIG)
        assert await second_guess(pool, bus, monkeypatch) == "guessed" and len(bus.sent) == jg.SAME_MODEL_TRIES
        assert await pool.fetchval("SELECT stranger_guess FROM juniper_guess") == "You'll say the loud one 0."   # the first one stays
        counts = await tap(client, monkeypatch, ask_id, Graph())
        assert (counts["pairs"], counts["other_model"]) == (0, 1) and counts["orion"] == counts["stranger"] == 0
    _run(body, monkeypatch)


def test_nothing_is_swapped_once_she_has_answered(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        bus = Models(SMALL, BIG)

        async def she_answers():
            if len(bus.sent) == 2:
                assert (await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})).status_code == 200

        bus.during = she_answers
        await second_guess(pool, bus, monkeypatch)
        assert len(bus.sent) == 2
        assert tuple(await pool.fetchrow("SELECT stranger_guess, stranger_model FROM juniper_guess")) == (
            "You'll say the loud one 0.", jg.model_name(SMALL))
    _run(body, monkeypatch)


@pytest.mark.parametrize("model, written, served", [
    ("<synthetic>", None, BIG),                # the run's record names no model
    (BIG, datetime(2026, 12, 1, tzinfo=timezone.utc), BIG),                         # written before the run's last turn began: maybe another model
    (BIG, None, "Active-GGUF-Model"),          # the gateway named a placeholder
])
def test_a_model_that_is_not_certain_is_unknown(monkeypatch, model, written, served):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool, model=model)
        await second_guess(pool, Models(served, served, served), monkeypatch, written=written)
        counts = await tap(client, monkeypatch, ask_id, Graph())
        assert (counts["pairs"], counts["model_unknown"], counts["other_model"]) == (0, 1, 0)
    _run(body, monkeypatch)


# Every source the check reads, and how a guess gets into it. A source with no entry here fails the test below it.
LEAK = "I keep turning it over. My guess is that you'll say the blue one, for the way it sits in the light."
COPY = "Said without a cue: the blue one, because the spout pours straight and never drips on the cloth."
LONG = "You'll say the blue one, because the spout pours straight."
SQL_LEAK = {
    "replies": "INSERT INTO chat_history_log VALUES ($1, now() AT TIME ZONE 'UTC')",
    "messages": "INSERT INTO notify_requests (title, body_text, event_kind, created_at) VALUES ('Hello', $1, 'orion.chat.message', now() AT TIME ZONE 'UTC')",
    "letters": "INSERT INTO orion_day_letter (note_md) VALUES ($1)",
    "journals": "INSERT INTO journal_entries VALUES ('other', 'Evening', $1)",
    "pages": "INSERT INTO self_concept_history (concept_id, content) VALUES ('page:juniper', $1)",
    "sessions": "INSERT INTO orion_session_turn VALUES ('orion', $1)",
    "consults": "INSERT INTO orion_consult_turn VALUES ('Orion', $1)",
    "dreams": "INSERT INTO dream_day (day_text) VALUES ($1)",
    "daydreams": "INSERT INTO reverie_question VALUES ('What is a lid for?', $1)",
    "wonder_pages": "INSERT INTO wonder_page VALUES ($1)",
}
OTHER_LEAKS = ("other card", "other line", "run_text", "run_notes", "findings", "outcome", "wiki")


async def plant(pool, wiki, source, said):
    """The words, in one source. Returns the graph the tap reads."""
    if source in SQL_LEAK:
        await pool.execute(SQL_LEAK[source], said)
    if source == "run_text":
        await pool.execute("UPDATE harness_turn_trace SET run_artifact = run_artifact || jsonb_build_object('final_text', $1::text)", said)
    if source in ("other card", "other line"):
        await pool.execute("INSERT INTO orion_ask (ask_id, source_kind, source_ref, status, question) VALUES "
                           "('curiosity-question-other', 'curiosity_question', 'other', 'answered', $1)", said if source == "other card" else "Which lid?")
        await pool.execute("INSERT INTO juniper_guess (ask_id, took, took_at) VALUES ('curiosity-question-other', $1, now())",
                           said if source == "other line" else "Lids matter.")
    if source == "wiki":
        (wiki / "kettles.md").write_text(said)
    return Graph(**{"run_notes": {"notes": [said]}, "findings": {"findings": [said]}, "outcome": {"outcome": said}}.get(source, {}))


def test_a_leak_is_planted_in_every_source_the_check_reads():
    assert set(SQL_LEAK) == set(jg.SPAN_SQL)


@pytest.mark.parametrize("how", ["after a cue", "copied"])
@pytest.mark.parametrize("source", [*SQL_LEAK, *OTHER_LEAKS])
def test_a_guess_she_could_have_read_is_seen_and_does_not_count(monkeypatch, caplog, wiki, source, how):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        await second_guess(pool, Models(BIG), monkeypatch)
        if how == "copied":
            await pool.execute("UPDATE juniper_guess SET guess = $1", LONG)
        graph = await plant(pool, wiki, source, LEAK if how == "after a cue" else COPY)
        with caplog.at_level("INFO"):
            counts = await tap(client, monkeypatch, ask_id, graph)
        assert (counts["pairs"], counts["seen"], counts["not_checked"]) == (0, 1, 0)
        assert "blue" not in caplog.text and "loud" not in caplog.text and "spout" not in caplog.text
    _run(body, monkeypatch)


@pytest.mark.parametrize("said", [
    "The blue one stood on the shelf.",                              # her guess's words, and no sign that they are a guess
    "My guess is that you'll say the green one.",                    # a guess, and another one
    "You might say no. Later that day I painted the blue one.",      # the cue is a sentence and seven words away
])
@pytest.mark.parametrize("source", ["replies", "journals", "run_notes", "wiki"])
def test_a_near_miss_still_counts(monkeypatch, wiki, source, said):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        await second_guess(pool, Models(BIG), monkeypatch)
        counts = await tap(client, monkeypatch, ask_id, await plant(pool, wiki, source, said))
        assert (counts["pairs"], counts["seen"], counts["not_checked"]) == (1, 0, 0)
    _run(body, monkeypatch)


def test_the_row_and_the_log_say_how_much_was_read(monkeypatch, caplog, wiki):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        await second_guess(pool, Models(BIG), monkeypatch)
        await pool.execute(SQL_LEAK["replies"], "Good morning.")
        await pool.execute("INSERT INTO notify_requests (body_md, created_at) VALUES ('no kind', now() AT TIME ZONE 'UTC'); "
                           "INSERT INTO dreams VALUES ('A shelf.', 'It was long.', now() AT TIME ZONE 'UTC')")
        await pool.execute("INSERT INTO orion_session_turn VALUES ('session', 'not theirs')")
        with caplog.at_level("INFO"):
            await tap(client, monkeypatch, ask_id, Graph())
        read = json.loads(await pool.fetchval("SELECT seen_sources FROM juniper_guess"))
        assert read == {**dict.fromkeys(jg.SPAN_SQL, 0), "other_cards": 0, "run_text": 1, "replies": 1, "messages": 1, "journals": 1, "dreams": 1,
                        "run_notes": 1, "findings": 0, "outcome": 1, "wiki": 0}
        assert "seen=False read=run_text:1 replies:1 messages:1 letters:0" in caplog.text
    _run(body, monkeypatch)


def test_a_reply_from_before_the_card_or_after_the_tap_is_not_looked_at(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        await second_guess(pool, Models(BIG), monkeypatch)
        for hours in (-3, 3):
            await pool.execute("INSERT INTO chat_history_log VALUES ('My guess is the blue one.', "
                               "now() AT TIME ZONE 'UTC' + make_interval(hours => $1))", hours)
        assert (await tap(client, monkeypatch, ask_id, Graph()))["pairs"] == 1
    _run(body, monkeypatch)


@pytest.mark.parametrize("broken", ["graph down", "no graph", "no run record", "no chat table", "no notes", "no outcome", "no closing text", "no wiki"])
def test_a_check_that_fails_is_not_a_clean_check(monkeypatch, caplog, wiki, broken):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        await second_guess(pool, Models(BIG), monkeypatch)
        if broken == "no run record":
            await pool.execute("DELETE FROM harness_turn_trace")
        if broken == "no chat table":
            await pool.execute("DROP TABLE chat_history_log")
        graph = {"graph down": Graph(boom=RuntimeError("the blue one")), "no graph": None, "no notes": Graph(gone="notes"), "no outcome": Graph(gone="outcome")}.get(broken, Graph())
        if broken == "no closing text":
            await pool.execute("UPDATE harness_turn_trace SET run_artifact = run_artifact - 'final_text'")
        if broken == "no wiki":
            wiki.rmdir()
            wiki.parent.rmdir()
        counts = await tap(client, monkeypatch, ask_id, graph)
        assert (counts["pairs"], counts["seen"], counts["not_checked"]) == (0, 0, 1)
        lines = [r.getMessage() for r in caplog.records if "juniper_guess_seen_not_checked" in r.getMessage()]
        assert len(lines) == 1 and "blue" not in caplog.text
        assert ("why=no" in lines[0]) == broken.startswith("no ") or broken in ("no chat table", "no wiki")
        row = await pool.fetchrow("SELECT seen_before_tap, seen_sources, seen_tried_at FROM juniper_guess")
        assert row["seen_before_tap"] == "not_checked" and row["seen_sources"] is None and row["seen_tried_at"] is not None
    _run(body, monkeypatch)


def test_a_check_that_failed_is_made_again_at_the_next_kickoff(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        await second_guess(pool, Models(BIG), monkeypatch)
        assert (await tap(client, monkeypatch, ask_id, Graph(boom=RuntimeError("away"))))["not_checked"] == 1
        loop = _loop(pool, {})
        loop._reader = Graph()
        await loop._take_juniper_answers("b1b1b1")
        counts = (await _page(client))["counts"]
        assert (counts["pairs"], counts["not_checked"]) == (1, 0)
    _run(body, monkeypatch)


def test_a_backlog_is_worked_off_fairly_and_a_late_no_counts(monkeypatch):
    """Seven taps wait, and the newest three can never be checked. Each kickoff tries three: the other four are done by the third."""
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        await second_guess(pool, Models(BIG), monkeypatch)
        assert (await tap(client, monkeypatch, ask_id, Graph(boom=RuntimeError("away"))))["not_checked"] == 1
        for table in ("orion_ask", "juniper_guess"):
            names = ", ".join(r[0] for r in await pool.fetch("SELECT attname::text FROM pg_attribute WHERE attrelid = $1::regclass "
                                                             "AND attnum > 0 AND NOT attisdropped AND attname <> 'ask_id'", table))
            await pool.execute(f"INSERT INTO {table} (ask_id, {names}) SELECT 'curiosity-question-' || lpad(n::text, 12, '0'), {names} "
                               f"FROM {table}, generate_series(1, 6) n")
        await pool.execute("UPDATE juniper_guess SET seen_tried_at = NULL, picked_at = now() - interval '1 hour' * (9 - right(ask_id, 1)::int) "
                           "WHERE ask_id LIKE '%-00000%'")
        await pool.execute("INSERT INTO substrate_durable_run_state SELECT lpad(n::text, 12, '0'), 'completed', detail FROM "
                           "substrate_durable_run_state, generate_series(1, 3) n")      # 4, 5 and 6 have no record, ever
        await pool.execute("UPDATE juniper_guess SET made_at = now() - interval '1 day'")
        left = []
        for _kickoff in range(4):
            await jg.check_again(pool, Graph())
            left.append((await _page(client))["counts"]["not_checked"])
        assert left == [4, 4, 3, 3]
        counts = (await _page(client))["counts"]
        assert (counts["pairs"], counts["seen"]) == (4, 0)
        # What Orion wrote after her tap is not what she could have read before it.
        await pool.execute(SQL_LEAK["replies"], LEAK)
        await pool.execute("UPDATE juniper_guess SET seen_before_tap = 'not_checked' WHERE ask_id LIKE '%000001'")
        await jg.check_again(pool, Graph())
        assert (await _page(client))["counts"]["pairs"] == 4
    _run(body, monkeypatch)


def test_the_page_says_which_model_the_counted_pairs_are_about_and_the_row_what_each_guess_cost(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        await second_guess(pool, Models(BIG), monkeypatch)
        row = await pool.fetchrow("SELECT guess_run_sec, guess_run_steps, stranger_sec FROM juniper_guess")
        assert (row["guess_run_sec"], row["guess_run_steps"]) == (512.5, 89) and 0 <= row["stranger_sec"] < 5
        assert (await _page(client))["models"] == []
        await tap(client, monkeypatch, ask_id, Graph())
        page = await _page(client)
        assert page["models"] == [{"model": BIG, "pairs": 1}] and "sec" not in json.dumps(page["cards"])
    _run(body, monkeypatch)


@pytest.mark.parametrize("sec, steps", [(None, None), ("soon", "many"), (-4, 1e300)])
def test_a_record_without_a_time_leaves_it_empty(monkeypatch, sec, steps):
    async def body(pool, client, published):
        await ready(pool, run_id=RUN)
        await run_record(pool)
        await pool.execute("UPDATE substrate_durable_run_state SET detail = (detail::jsonb || $1::jsonb)::json", json.dumps({"harness_elapsed_sec": sec}))
        await pool.execute("UPDATE harness_turn_trace SET run_artifact = run_artifact || $1::jsonb", json.dumps({"step_count": steps}))
        await second_guess(pool, Models(BIG), monkeypatch)
        assert tuple(await pool.fetchrow("SELECT guess_run_sec, guess_run_steps, guess_model FROM juniper_guess")) == (None, None, BIG)
    _run(body, monkeypatch)


def test_a_model_already_known_is_not_lost_when_the_record_cannot_be_read_again(monkeypatch):
    async def body(pool, client, published):
        await ready(pool, run_id=RUN)
        await run_record(pool)
        await pool.execute("UPDATE juniper_guess SET guess_model = $1", BIG)
        await pool.execute("UPDATE harness_turn_trace SET run_artifact = '{}'")
        await second_guess(pool, Models(SMALL), monkeypatch)
        assert await pool.fetchval("SELECT guess_model FROM juniper_guess") == BIG
    _run(body, monkeypatch)


def test_when_the_run_wrote_the_guess_is_kept_and_a_wrong_time_is_none():
    row = {"ask_juniper": "Which one?", "ask_guess": "You'll say blue."}
    assert parse_ask(row | {"written_at": 1798539664000}).written_ms == 1798539664000
    assert parse_ask(row | {"written_at": "2026-12-29T10:21:04Z"}).written_ms == 1798539664000
    for wrong in (None, "soon", 0, 9e18):
        assert parse_ask(row | {"written_at": wrong}).written_ms is None


def test_a_forgotten_tap_leaves_only_that_one_was_removed(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        await second_guess(pool, Models(BIG), monkeypatch)
        assert (await tap(client, monkeypatch, ask_id, Graph()))["pairs"] == 1
        await jg.correct(pool, ask_id, "It is the noise.")
        await pool.execute("UPDATE orion_ask SET applied_at = now() - interval '1 day'")
        assert len(await jg.take_news(pool, run_id="c1c1c1")) == 1
        await jg.confirm_news(pool, run_id="c1c1c1")
        r = await client.post(f"/api/asks/{ask_id}/forget", json={}, headers=HERS)
        assert r.json() == {"ok": True}
        counts = (await _page(client))["counts"]
        assert counts["taps_removed"] == 1 and sum(counts.values()) == 1    # nothing else says anything of it
        row = dict(await pool.fetchrow("SELECT * FROM juniper_guess"))
        kept = {k for k, v in row.items() if v not in (None, [])}
        assert kept == {"ask_id", "made_at", "stranger_at", "took_voice", "forgotten_at", "tap_removed"}
    _run(body, monkeypatch)


@pytest.mark.parametrize("pick", [None, "skip", "both"])
def test_forgetting_one_with_no_side_tapped_removes_no_tap(monkeypatch, pick):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await run_record(pool)
        await second_guess(pool, Models(BIG), monkeypatch)
        if pick:
            await tap(client, monkeypatch, ask_id, Graph(), pick=pick)
        await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})
        await client.post(f"/api/asks/{ask_id}/forget", json={}, headers=HERS)
        assert (await _page(client))["counts"]["taps_removed"] == 0
    _run(body, monkeypatch)


def test_forget_says_so_when_the_marks_tables_are_missing(monkeypatch, caplog):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await pool.execute("DROP TABLE juniper_taken_back_mark, juniper_taken_back_key CASCADE")
        await client.post(f"/api/asks/{ask_id}/answer", json={"answer": "The tin one, since it has a rattle I like to hear."})
        r = await client.post(f"/api/asks/{ask_id}/forget", json={}, headers=HERS)
        assert r.status_code == 200 and r.json() == {"ok": True, "marks_kept": False}
        assert await pool.fetchval("SELECT answer FROM orion_ask") is None
        (line,) = [r for r in caplog.records if "juniper_taken_back_marks_not_kept" in r.getMessage()]
        assert line.levelname == "ERROR" and line.getMessage().endswith("err=UndefinedTableError")
    _run(body, monkeypatch)


def test_without_the_guess_table_forget_changes_nothing_and_says_so(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool, run_id=RUN)
        await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})
        await pool.execute("DROP TABLE juniper_guess")
        r = await client.post(f"/api/asks/{ask_id}/forget", json={}, headers=HERS)
        assert r.status_code >= 500
        assert await pool.fetchval("SELECT answer FROM orion_ask") == ANSWER
    _run(body, monkeypatch)
