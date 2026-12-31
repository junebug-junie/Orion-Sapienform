"""The live check of a merged letter fix: its reference, its state from the stored rows, and what may count as proof."""

from __future__ import annotations

# Example text: the pet names in this file are made up.
from datetime import datetime, timedelta, timezone

import pytest

from orion.chores import letter_chore as lc
from orion.chores import letter_verify as lv
from orion.prime.intention_sources import letter_verify as adapter

DAY, PR = "2026-12-21", 5802
MERGED = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
DONE = {"verdict": "done", "merged_at": MERGED.isoformat(), "merge_commit_sha": "abc123", "pr_number": PR,
        "pr_url": f"https://github.com/o/r/pull/{PR}", "occurred_at": MERGED}


def row(verdict, attempt, hours, **more):
    return {"verdict": verdict, "attempt": attempt, "occurred_at": MERGED + hours * H, **more}


def test_a_reference_reads_back_and_anything_else_is_none():
    assert lv.parse_ref(lv.event_ref(DAY, PR, 3)) == (DAY, PR, 3)
    for bad in (None, "", f"letter_fix:{DAY}", "letter_verify:2026-13-40:pr1:a1", f"letter_verify:{DAY}:pr1:a6",
                f"letter_verify:{DAY}:pr0:a1", f"letter_verify:{DAY}:pr1:a1 "):
        assert lv.parse_ref(bad) is None
    assert lc.letter_day(lv.event_ref(DAY, PR, 1)) is None


def test_no_check_before_the_merge_and_one_at_once_after_it():
    assert lv.state_of([{"verdict": "review"}]) is None
    st = lv.state_of([DONE])
    assert (st["status"], st["attempt"], st["pr"]) == ("pending", 1, PR) and lv.due(st, MERGED)


def test_not_deployed_is_tried_three_times_then_waits_for_a_deploy():
    rows = [DONE, row("verify_offered", 1, 0), row("verify_taken", 1, 0), row("not_deployed", 1, 1)]
    st = lv.state_of(rows)
    assert (st["status"], st["attempt"]) == ("pending", 2)
    assert not lv.due(st, MERGED + 6.9 * H) and lv.due(st, MERGED + 7 * H)
    rows += [row("not_deployed", 2, 8), row("not_deployed", 3, 15)]
    st = lv.state_of(rows)
    assert (st["status"], st["attempt"]) == ("waiting_deploy", 3) and not lv.due(st, MERGED + 40 * H)


def test_a_retry_never_starts_later_than_two_days_after_the_merge():
    assert lv.state_of([DONE, row("not_deployed", 1, 41)])["status"] == "pending"
    assert lv.state_of([DONE, row("not_deployed", 1, 42)])["status"] == "waiting_deploy"


def test_a_deploy_allows_one_more_try_two_at_most():
    rows = [DONE, *(row("not_deployed", k, 7 * k) for k in (1, 2, 3))]
    for attempt in (4, 5):
        st = lv.state_of(rows)
        assert lv.rearmed(st, deployed=False, now=MERGED + 30 * H) is None
        assert lv.rearmed(st, deployed=True, now=MERGED + 30 * H) == attempt
        rows += [row("verify_offered", attempt, 10 * attempt), row("not_deployed", attempt, 10 * attempt + 1)]
    st = lv.state_of(rows)
    assert st["rearms"] == 2 and lv.rearmed(st, deployed=True, now=MERGED + 60 * H) is None


def test_fourteen_days_end_it_and_a_running_turn_gets_two_more():
    late = MERGED + timedelta(days=14)
    waiting = lv.state_of([DONE, row("not_deployed", 3, 20)])
    assert lv.is_over(waiting, late) and not lv.is_over(waiting, late - H) and lv.rearmed(waiting, deployed=True, now=late) is None
    running = lv.state_of([DONE, row("verify_taken", 1, 1)])
    assert not lv.is_over(running, late) and lv.is_over(running, late + timedelta(days=2))
    assert not lv.is_over(lv.state_of([DONE, row("still_broken", 1, 1)]), late)


def test_only_a_new_build_is_a_deploy_and_a_mounted_file_needs_a_new_container():
    def since(built, created, *services):
        return lv.running_since([("orion-hub", MERGED + built * H, MERGED + created * H)], services, pulled_at=MERGED)

    assert since(1, 2, "orion-hub") == MERGED + 2 * H
    assert since(-1, 2, "orion-hub") is None and since(-1, 2, "orion-hub:recreate") == MERGED + 2 * H
    assert since(-1, -1, "orion-hub:recreate") is None and since(1, 1, "orion-mind") is None  # stopped, or not here


def test_every_touched_service_must_be_new_and_the_last_one_counts():
    hub, old = ("orion-hub", MERGED + H, MERGED + H), ("orion-mind", MERGED - H, MERGED - H)
    wanted = ["orion-hub", "orion-mind"]
    assert lv.running_since([hub, old], wanted, pulled_at=MERGED) is None
    assert lv.running_since([hub, ("orion-mind", MERGED + 3 * H, MERGED + 4 * H)], wanted, pulled_at=MERGED) == MERGED + 4 * H
    # A second container of the same service (a stock Redis, say) keeps its old image.
    assert lv.running_since([hub, ("orion-hub", MERGED - 99 * H, MERGED - H)], ["orion-hub"], pulled_at=MERGED) == MERGED + H


def test_only_paths_that_reach_a_container_are_asked_about():
    assert lv.deploy_paths(["--exec", "docs/a.py", "services/a/README.md", "services/a/tests/t.py", "orion/x/evals/e.py",
                            "services/a/.env_example", "services/a/docker-compose.yml", "services/a/app/tests.py", "orion/x.py",
                            "orion/x.py"]) == (["services/a/app/tests.py", "orion/x.py"], ["services/a/docker-compose.yml"])


def test_a_deploy_from_the_turns_time_in_the_queue_is_one_it_saw():
    taken = row("verify_taken", 3, 14)
    assert lv.state_of([DONE, taken, row("not_deployed", 3, 20)])["tried_at"] == MERGED + 14 * H
    looked = row("not_deployed", 3, 20, looked_at=(MERGED + 19 * H).isoformat())
    assert lv.state_of([DONE, taken, looked])["tried_at"] == MERGED + 19 * H


@pytest.mark.parametrize("verdict", ["verify_refused", "verified_fixed", "still_broken", "verify_unclear", "verify_never_ran",
                                     "unverified_expired"])
def test_an_ended_check_is_not_offered_again(verdict):
    st = lv.state_of([DONE, row(verdict, 1, 1)])
    assert st["status"] == verdict and not lv.due(st, MERGED + 9 * H)
    assert lv.state_of([DONE, row(verdict, 1, 1), row("verify_offered", 1, 2)])["status"] == verdict


def test_only_the_last_line_is_the_verdict_and_the_evidence_sits_right_above_it():
    good = lv.read_reply("I looked.\nEVIDENCE: act:act_123456\nFIXED_CONFIRMED: the gate holds")
    assert good == {"kind": "verified_fixed", "reason": "the gate holds", "evidence": "act:act_123456"}
    assert lv.read_reply("EVIDENCE: act:act_123456\nmore\nFIXED_CONFIRMED: ok")["evidence"] == ""
    assert lv.read_reply("NOT_DEPLOYED: old image")["kind"] == "not_deployed"
    for text, cause in (("STILL_BROKEN: same error\nThanks", "reply_malformed"), (" \n", "reply_empty")):
        assert (lv.read_reply(text)["kind"], lv.read_reply(text)["cause"]) == ("verify_unclear", cause)


def receipt(url, chars=50, errors=0):
    return {"url": url, "result_chars": chars, "result_error_lines": errors}


def test_a_command_counts_only_as_it_was_run_alone_with_output():
    psql = "psql '$ORION_CURIOSITY_PG_DSN' -Atc 'SELECT count(*) FROM t WHERE a > 1;'"
    ref = "sql SELECT count(*)  FROM t WHERE a > 1"
    assert lv.command_receipt(ref, [receipt(psql)]) == 50
    assert lv.command_receipt("dig acts --last 5", [receipt("python -P -m orion.dig acts --last 5")]) == 50
    for bad in (receipt(psql, None), receipt(psql, 0), receipt(psql, 50, 1), receipt(psql.replace("a > 1", "a > 2"))):
        assert lv.command_receipt(ref, [bad]) is None
    for placeholder in ("sql <query>", "dig <arguments>", "14 rows", "sql", ""):
        assert lv.command_receipt(placeholder, [receipt(psql)]) is None


def test_an_id_must_be_newer_than_the_merge_looked_up_and_not_the_checks_own():
    ident, chain = "act_0123456789", lv.chain_ids(DAY, PR)
    seen = [receipt(f"python -P -m orion.dig act {ident}")]
    fresh = {"at": MERGED + H, "text": "prime make"}

    def refusal(stored=fresh, receipts=seen, since=MERGED):
        said = lv.id_refusal(ident, stored, merged_at=MERGED, since=since, receipts=receipts, chain=chain)
        assert said is None or said[0] in lc.CAUSES
        return said

    assert refusal() is None
    assert refusal(None)[0] == "evidence_not_stored"
    assert refusal({**fresh, "at": MERGED})[0] == "evidence_before_merge"
    assert refusal(since=MERGED + H) == lv.BEFORE_DEPLOY and refusal(since=MERGED + 0.9 * H) is None
    assert refusal(receipts=[receipt(f"python -P -m orion.dig act act:{ident}")]) is None
    assert refusal(receipts=[receipt(f"python -P -m orion.dig act {ident}9")])[0] == "evidence_not_looked_up"
    for attempt in (1, 5):
        own = lv.concern_id_for(DAY, PR, attempt)
        assert refusal({**fresh, "text": f"durable_run:intention-{own}"})[0] == "evidence_own_record"
    assert refusal({**fresh, "text": lc.concern_id_for(DAY)})[0] == "evidence_own_record"
    for notice in (lv.start_correlation_id, lv.end_correlation_id):  # Hub's own words in the chat
        assert refusal({**fresh, "text": notice(PR, 5)})[0] == "evidence_own_record"


def test_a_command_that_reads_the_checks_own_story_is_known():
    chain = lv.chain_ids(DAY, PR)
    for own in (f"dig act {lv.concern_id_for(DAY, PR, 2)}", "sql SELECT * FROM temporal_self_event WHERE source_kind='letter_chore'",
                f"dig days {lv.event_ref(DAY, PR, 1)}"):
        assert lv.own_record(own, chain)
    for letter in ("sql SELECT letter_date FROM orion_day_letter WHERE letter_date = '2026-12-20'", "dig day-letter 2026-12-20 1"):
        assert lv.own_record(letter, chain)  # what the fix came from is not proof that it works
    assert not lv.own_record("sql SELECT day FROM orion_day_page", chain)


@pytest.mark.parametrize("query, nothing", [
    ("SELECT 1", True), ("SELECT extract(epoch from now())", True), ("SELECT 'from t'", True), ("SELECT 1 IS DISTINCT FROM 2", True),
    ("SELECT 1 FROM generate_series(1,1)", True), ("SELECT 1 FROM pg_catalog.generate_series (1,1)", True),
    ("SELECT 'the gate holds' FROM (SELECT 1) t", True), ("SELECT to_regclass('x')", True),
    ("SELECT 1 FROM t", False), ("select count(*) from only public.t where a = 'b'", False), ('SELECT 1 FROM "T"', False),
    ("SELECT * FROM (SELECT x FROM t) q", False), ("SELECT extract(epoch from at) FROM t", False), ("TABLE t", False), ("\\d t", False)])
def test_a_query_counts_only_when_it_names_a_table(query, nothing):
    assert lv.reads_nothing(f"sql {query}") is nothing and not lv.reads_nothing(f"dig {query}")
    assert lv.opened_act("dig act act_0123456789") == lv.opened_act("dig --dig d1 act act:act_0123456789") == "act_0123456789"
    assert lv.opened_act("dig acts --last 5") is None and lv.opened_act("dig act a b") is None


def test_curiosity_is_told_how_thin_the_evidence_was():
    for record in ("act:act_0123456789", "corr:turn-123456", "dig act act_0123456789"):
        assert "is confirmed fixed" in lv.focus_question(PR, "ok", record) and "newer than the deploy" in lv.focus_why(DAY, record, 40)
    for command in ("sql SELECT x FROM t", "dig acts --last 5"):
        assert "confirmed" not in lv.focus_question(PR, "ok", command)
        why = lv.focus_why(DAY, command, 40)
        assert "only that the command ran" in why and "(40 characters of output)" in why
    assert "characters" not in lv.focus_why(DAY, "sql SELECT x FROM t")


def test_a_service_nothing_is_built_for_here_is_named_and_a_migration_is_not():
    paths = ["services/orion-hub/scripts/a.py", "services/orion-llamacpp-host/app/main.py", "services/orion-sql-db/m.sql",
             "orion/x.py", "services/README"]
    assert lv.deploy_paths(["services/orion-sql-db/.gitignore", "services/orion-x/a.py"]) == (["services/orion-x/a.py"], [])
    assert lv.unseen_services(paths, ["orion-hub"]) == ["orion-llamacpp-host:unseen"]


def test_how_primes_act_closes():
    for kind, produced in (("verified_fixed", True), ("still_broken", True), ("not_deployed", False), ("verify_unclear", False)):
        assert lv.close_from_detail(lv.delivery_detail(kind, "x", attempt=2))["produced"] is produced
    assert lv.delivery_detail("not_deployed", "old image", attempt=2) == "not deployed (attempt 2): old image"


def test_a_fix_and_its_check_share_one_slot_and_a_known_check_is_not_offered():
    ref = lv.event_ref(DAY, PR, 1)
    concern = lv.concern_for(ref, MERGED)

    class State:
        concerns, waiting = [concern], []

    assert lc.letter_is_open(State, None, MERGED)
    assert lv.decide({"verify": ref}, letter_open=False, known_ids=[]) == ref
    assert lv.decide({"verify": ref}, letter_open=True, known_ids=[]) is None
    assert lv.decide({"verify": ref}, letter_open=False, known_ids=[concern.concern_id]) is None
    assert lv.decide({"verify": None}, letter_open=False, known_ids=[]) is None


def test_the_order_asks_for_evidence_and_forbids_a_deploy():
    ref = lv.event_ref(DAY, PR, 1)
    src = adapter.adapt(ref, {"merged_at": MERGED, "pr_url": DONE["pr_url"], "title": "a gate", "sha": "abc", "route_target": "s1"},
                        why="I want to know", now=MERGED)
    assert (src.source, src.route, src.route_target) == ("letter_verify", "letter_verify_chat", "s1")
    assert "EVIDENCE:" in src.prompt and "no deploy" in src.prompt and src.horizon_at == MERGED + 24 * H
    assert isinstance(adapter.adapt(ref, None, why="x"), str)


def test_the_stored_rows_keep_attempts_apart_and_a_merge_is_never_taken_back():
    assert lc.event_id(DAY, "not_deployed", 1) != lc.event_id(DAY, "not_deployed", 2)
    assert lc.event_id(DAY, "review", 2) == f"letter_chore:{DAY}:review"
    progress = lc.note(lc.note(lc.empty_progress(), DAY, verdict="done"), DAY, verdict="review")
    assert lc.settled_kind(lc.card_of(progress, DAY)) == "review" and lc.card_of(progress, DAY)["state"] == "done"
    kept = lc.note(progress, DAY, verify={"route_target": "s1", "start_notified_attempt": 1, "junk": 1})
    assert lc.card_of(kept, DAY)["verify"] == {"route_target": "s1", "start_notified_attempt": 1}


def test_an_attempt_ends_once_and_prime_answers_only_for_the_open_one():
    rows = [DONE, *(row("not_deployed", k, 7 * k) for k in (1, 2, 3))]
    assert lv.attempt_end(rows, 2)["verdict"] == "not_deployed" and lv.attempt_end(rows, 4) is None
    assert lv.attempt_end([row("verify_taken", 1, 0)], 1) is None
    waiting = lv.state_of(rows)
    assert not lv.answerable(waiting, 4) and not lv.answerable(waiting, 3, rearm_attempt=4)
    assert lv.answerable(waiting, 4, rearm_attempt=4)
    open_ = lv.state_of(rows[:2])
    assert lv.answerable(open_, 2) and not lv.answerable(open_, 1)
    ended = lv.state_of([DONE, row("verified_fixed", 1, 1, reason="it works", evidence="act:x")])
    assert ended["ended_at"] == MERGED + H and not lv.answerable(ended, 1)


def test_the_real_receipt_of_a_query_can_carry_a_verdict():
    """The query goes through the harness's own record, so the two readings of one command cannot drift apart."""
    from orion.harness.reading_receipts import internal_bash_reads, is_sole_psql_command

    sql = "SELECT count(*) FROM grammar_acts WHERE verb = 'make' AND n > 1"
    for flag in (f'-Atc "{sql}"', f'--command="{sql}"'):
        command = f'psql "$ORION_CURIOSITY_PG_DSN" {flag}'
        [(kind, url)] = internal_bash_reads(command)
        assert is_sole_psql_command(command)
        assert lv.command_receipt(f"sql {sql};", [{"kind": kind, "url": url, "result_chars": 2, "result_error_lines": 0}]) == 2


def test_the_longest_query_the_order_allows_still_matches_its_receipt():
    """The record keeps 500 characters of a command. A longer one is cut there and can never carry a verdict."""
    from orion.harness.reading_receipts import internal_bash_reads

    def counts(sql):
        [(kind, url)] = internal_bash_reads(f'psql "$ORION_CURIOSITY_PG_DSN" -Atc "{sql}"')
        return lv.command_receipt(f"sql {sql}", [{"kind": kind, "url": url, "result_chars": 2, "result_error_lines": 0}]) == 2

    start = "SELECT x FROM t WHERE a IN (" + ", ".join(f"'{n}'" for n in range(15)) + ") AND b = "
    assert start.count("'") == 30
    assert counts(start + "9" * (lv.QUERY_CAP - len(start)))
    plain = "SELECT x FROM t WHERE b = "
    longest = 500 - len("psql '$ORION_CURIOSITY_PG_DSN' -Atc ''")
    assert counts(plain + "9" * (longest - len(plain))) and not counts(plain + "9" * (longest + 1 - len(plain)))


@pytest.mark.parametrize("verdict, attempt", [("not_deployed", 2), ("verified_fixed", 1), ("unverified_expired", None)])
def test_a_checks_row_is_read_back_by_the_chronicle_with_its_attempt(verdict, attempt):
    from orion.temporal_self.sources import letter_chore as adapter_

    body = lc.payload(day=DAY, verdict=verdict, facts={"attempt": attempt, "pr_number": PR, "evidence": "act:x"})
    stored = {"event_id": lc.event_id(DAY, verdict, attempt), "occurred_at": MERGED, "payload_json": body}
    event = adapter_(stored)
    assert event.event_id == stored["event_id"] and event.verdict == verdict
    assert adapter_({**stored, "event_id": lc.event_id(DAY, verdict, 5) + "x"}) is None


@pytest.mark.parametrize("tail, chars, cause", [
    ("", 2, None), (" 2>&1", None, "evidence_not_whole"), (" | head -40", None, "evidence_not_whole"),
    (" 2>&1 | head -40", None, "evidence_not_whole")])
def test_a_query_from_a_real_bash_call_counts_bare_and_says_why_when_it_was_piped(tail, chars, cause):
    """The call goes through the harness's tracker, the way a turn's steps do. A turn with one bare call has lengths, so a
    piped query is told apart from a service that stores none."""
    from orion.harness.reading_receipts import ReadingReceiptTracker

    def ran(tracker, use_id, command):
        for kind, block in (("assistant", {"type": "tool_use", "id": use_id, "name": "Bash", "input": {"command": command}}),
                            ("user", {"type": "tool_result", "tool_use_id": use_id, "is_error": False,
                                      "content": [{"type": "text", "text": "42"}]})):
            tracker.observe({"type": kind, "raw": {"type": kind, "message": {"content": [block]}}})

    sql, tracker = "SELECT count(*) FROM grammar_acts WHERE n > 1", ReadingReceiptTracker(None, record_internal_reads=True)
    ran(tracker, "a", "python -P -m orion.dig know ruperto")
    ran(tracker, "b", f'psql "$ORION_CURIOSITY_PG_DSN" -Atc "{sql}"{tail}')
    receipts = [r.model_dump(mode="json") for r in tracker.source_fetches()]
    assert lv.command_receipt(f"sql {sql}", receipts) == chars
    if cause:
        assert lv.refused_command(f"sql {sql}", receipts)[0] == cause


def test_the_order_names_the_forms_that_do_not_count():
    text = lv.carry_instructions(DAY, PR, 1, why="w", pr_url="u", title="t", sha="s", merged_at="m")
    assert "no | head" in text and "no 2>&1" in text


def test_only_shared_code_and_config_need_a_known_service():
    assert lv.unplaced(["scripts/x.py", "orion/bus/channels.yaml"]) and lv.unplaced(["config/x.yaml"])
    assert not lv.unplaced(["scripts/x.py", "services/orion-sql-db/x.sql", "Makefile"])


@pytest.mark.parametrize("cause", sorted(lv.SLIPS))
def test_an_answer_written_wrong_gets_one_more_try_and_a_second_one_ends_it(cause):
    rows = [DONE, row("verify_unclear", 1, 1, cause=cause, reason="it said fixed, but no pipe")]
    st = lv.state_of(rows)
    assert (st["status"], st["attempt"], st["slip"], st["ended_at"]) == ("pending", 2, "it said fixed, but no pipe", None)
    assert not lv.due(st, MERGED + 6 * H) and lv.due(st, MERGED + 7 * H)
    assert lv.answerable(st, 2) and not lv.answerable(st, 1)
    assert lv.state_of([*rows, row("verify_unclear", 2, 8, cause=cause)])["status"] == "verify_unclear"


@pytest.mark.parametrize("cause", ["no_known_service", "other_machine", "evidence_own_record", "evidence_before_merge", "run_failed",
                                   "reply_cut_short", None])
def test_any_other_unclear_end_is_final(cause):
    assert lv.SLIPS <= set(lc.CAUSES)
    assert lv.state_of([DONE, row("verify_unclear", 1, 1, cause=cause)])["status"] == "verify_unclear"


def test_a_slip_never_makes_a_sixth_try_or_one_past_the_fourteen_days():
    waited = [DONE, *(row("not_deployed", k, 7 * k) for k in (1, 2, 3))]
    slipped = [*waited, row("verify_offered", 4, 100), row("verify_unclear", 4, 101, cause="evidence_not_whole")]
    assert (lv.state_of(slipped)["status"], lv.state_of(slipped)["attempt"]) == ("pending", 5)
    last = lv.state_of([*slipped, row("not_deployed", 5, 110)])
    assert last["status"] == "waiting_deploy" and lv.rearmed(last, deployed=True, now=MERGED + 120 * H) is None
    assert lv.state_of([*waited, row("verify_unclear", 5, 101, cause="evidence_not_whole")])["status"] == "verify_unclear"
    assert lv.state_of([DONE, row("verify_unclear", 1, 14 * 24 - 5, cause="reply_empty")])["status"] == "verify_unclear"


def test_the_order_leaves_beliefs_alone_and_says_why_the_last_try_did_not_count():
    def text(**kw):
        return lv.carry_instructions(DAY, PR, 2, why="w", pr_url="u", title="t", sha="s", merged_at="m", **kw)

    assert "Do not close or change a :Prior" in text() and "ORION_CURIOSITY_GRAPH" not in text()
    assert "The last try could not be counted: no pipe." in text(slip="no pipe") and "last try" not in text()
