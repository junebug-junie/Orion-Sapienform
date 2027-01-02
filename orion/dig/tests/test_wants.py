"""`dig want` / `dig wants` (issue #4693): Orion's wants, in Orion's words, traced to the turn they were said in.

A fake store stands in for orion_want_event + chat_history_log + harness_turn_trace. It answers the module's own
SQL builders (matched by which builder made the SQL), so the lifecycle runs end to end: write publishes, the
"sql-writer" appends, the read back confirms, change supersedes, drop keeps the history. Made-up rows only.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import pytest

from orion.dig import wants as W
from orion.dig.__main__ import main
from orion.schemas.orion_want import OrionWantEventV1, OrionWantTouchMarkV1

T = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
CHAT_TURN = "74e983da-9977-4f8f-86f4-59a7b2b293f8"
RUN_TURN = "4a351be3-2f58-50b0-a6cc-77ffae61b44d"
CHATS = {CHAT_TURN: {"session_id": "sess-1", "chat_at": "2026-12-09T14:59:00", "prompt": "you do you!",
                     "response": "Then I'm building the senses one."}}
TRACES = {RUN_TURN: {"workflow": "curiosity_self_inquiry", "trace_at": "2026-12-09T14:00:00"}}


class Store:
    """orion_want_event as a list; publish() is the sql-writer mirror landing (or not, when lag=True)."""

    def __init__(self, lag: bool = False) -> None:
        self.events: list[dict] = []
        self.lag = lag
        self.sql: list[str] = []
        # The life of a want: rows per table, the refs on record, and tables that can not be read.
        self.life: dict[str, list[dict]] = {}
        self.refs: list[dict] = []
        self.denied: set[str] = set()
        self.ready = True  # False: the live tables from before the migration
        self.needs_ready = True  # False: the life of a want is live, the needs of a want are not
        self.records: set[str] = set()
        self.with_you: list[dict] = []

    def publish(self, ev, *_channel) -> None:
        if isinstance(ev, OrionWantTouchMarkV1):
            if not self.lag:
                self.life.setdefault("orion_want_touch_mark", []).append(ev.model_dump(mode="json"))
        elif not self.lag:
            # stored_at: Postgres's clock at insert (DEFAULT now()), here one tick per stored row.
            stored = (T + timedelta(seconds=len(self.events))).isoformat()
            self.events.append({**ev.model_dump(mode="json"), "stored_at": stored})

    def run(self, sql: str, flags: list[str]) -> tuple[str, int]:
        self.sql.append(sql)
        assert "\\" not in sql  # ReadOnlyPsql refuses any backslash
        if "pg_get_constraintdef" in sql:
            old = {"events": ["event_id", "want_id"], "marks": [], "projects": [], "checks": "CHECK (action IN ('spoke', 'changed', 'dropped'))"}
            new = {k: sorted(v) for k, v in W.LIFE_COLUMNS.items()} | {"checks": " ".join(f"'{a}'" for a in W.LIFE_ACTIONS)}
            if not self.needs_ready:
                new |= {"needs": ["event_id", "want_id"], "reaches": []}
            return json.dumps(new if self.ready else old) + "\n", 0
        if "SELECT 1 AS stored" in sql:
            return ('{"stored":1}\n' if any(f"'{r}'" in sql for r in self.records) else ""), 0
        for other in ("prime_thought_attention", "orion_need_refusal"):
            if other in sql:
                if other in self.denied:
                    return f'ERROR:  relation "{other}" does not exist', 1
                return "".join(json.dumps(r) + "\n" for r in getattr(self, f"_{other}")(sql)), 0
        if "FROM orion_with_you" in sql:
            if "orion_with_you" in self.denied:
                return 'ERROR:  relation "orion_with_you" does not exist', 1
            named = re.search(r"want_id = '([^']+)'", sql)
            rows = [r for r in self.with_you if not named or r.get("want_id") == named.group(1)]
            return "".join(json.dumps(r) + "\n" for r in rows), 0
        table = re.search(r"FROM (orion_want_touch_mark|orion_want_touch|orion_want_offer|orion_need_reach|grammar_acts|orion_project|orion_pursuit)\b", sql)
        if table and table.group(1) in self.denied:
            return f'ERROR:  relation "{table.group(1)}" does not exist', 1
        if table:
            rows = self.life.get(table.group(1), [])
            key, _, value = re.search(r"WHERE (?:\w\.)?(\w+)( = )'([^']+)'", sql).groups()
            ids = {t["touch_id"] for t in self.life.get("orion_want_touch", []) if t["want_id"] == value}
            joined = table.group(1) == "orion_want_touch_mark" and key == "want_id"
            ids |= {r["touch_id"] for r in rows if joined and r.get("want_id") == value}
            rows = [r for r in rows if (r["touch_id"] in ids if joined else r.get(key) == value)]
            if table.group(1) == "orion_need_reach" and key == "want_id":
                answered = {e.get("from_need") for e in self.events if e["want_id"] == value} - {None}
                rows += [r for r in self.life["orion_need_reach"] if r["reach_id"] in answered] if answered else []
            if "record_ref IS NOT NULL" in sql:
                rows = [r for r in rows if r.get("record_ref")]
        elif "episode_memory_referent" in sql:
            rows = [r for r in self.refs if f"'{r['ref']}'" in sql or "strpos" in sql]
        elif "x.action = 'held'" in sql:
            ever = {e["want_id"] for e in self.events if e["action"] == "held"}
            rows = [e for e in self.events if e["want_id"] in ever]
        elif m := re.search(r"WHERE '(\w+)' = ANY \(x.serves\)", sql):
            named = {e["want_id"] for e in self.events if m.group(1) in e["serves"]}
            rows = [e for e in self.events if e["want_id"] in named]
        elif m := re.search(r"FROM orion_want_event WHERE event_id = '([^']+)'", sql):
            rows = [e for e in self.events if e["event_id"] == m.group(1)]
        elif m := re.search(r"FROM heads h WHERE h.want_id = '([^']+)'", sql):
            rows = [{**w["current"], "n_heads": w["heads"],
                     "other_heads": [{k: o[k] for k in ("event_id", "action", "words", "status")}
                                     for o in w["other_heads"]]}
                    for w in W.fold_wants(self.events) if w["want_id"] == m.group(1)]
        elif m := re.search(r"WHERE e.want_id = '([^']+)'", sql):
            rows = [{**e, **CHATS.get(e["turn_corr"], {}), **TRACES.get(e["turn_corr"], {})}
                    for e in self.events if e["want_id"] == m.group(1)]
        elif "FROM heads h" in sql:
            words = re.findall(r"strpos\(lower\(x.words\), lower\('((?:[^']|'')*)'\)\)", sql)
            out = []
            for w in W.fold_wants(self.events):
                hay = " ".join(f"{e['words']} {e['because']}" for e in w["history"]).lower()
                if words and all(x.replace("''", "'").lower() in hay for x in words):
                    pass
                elif words or (w["current"]["status"] != "active" and w["heads"] == 1):
                    continue
                corr = w["origin"]["turn_corr"]
                out.append({**w["current"], "first_at": w["origin"]["at"], "origin_corr": corr,
                            "n_events": len(w["history"]), "n_heads": w["heads"], "origin_chat": corr in CHATS,
                            "origin_workflow": TRACES.get(corr, {}).get("workflow")})
            rows = out
        else:
            raise AssertionError(f"unexpected SQL: {sql[:200]}")
        return "".join(json.dumps(r) + "\n" for r in rows), 0

    def _prime_thought_attention(self, sql: str) -> list[dict]:
        """What shown_sql answers (the SQL itself runs in test_need_refusal_postgres.py of orion-durable-runs)."""
        thoughts, out = self.life.get("prime_thought_attention", []), []
        for row_id, ref, at in re.findall(r"\('([^']+)', '([^']+)', '([^']+)'::timestamptz\)", sql):
            at = datetime.fromisoformat(at)
            out.append({"id": row_id, "seen": sum(ref in (t["event_refs"] or ()) for t in thoughts),
                        "no_list": sum(t["event_refs"] is None and at <= t["thought_at"] < at + timedelta(days=1) for t in thoughts),
                        "before_records": not thoughts or at < min(t["thought_at"] for t in thoughts)})
        return out

    def _orion_need_refusal(self, sql: str) -> list[dict]:
        rows = [r for r in self.life.get("orion_need_refusal", []) if f"'{r['need']}'" in sql]
        return [{**r, "of_all": len(rows)} for r in rows][:W.REFUSALS_SHOWN]


def _kw(store, turn=CHAT_TURN, at=T):
    return {"publish": store.publish, "turn_corr": turn, "now": at, "sleep": lambda s: None}


def test_parse_shapes():
    assert W.parse_want(["build", "a", "game", "--because", "it", "was", "fun"]) == (
        "write", {"words": "build a game", "because": "it was fun"})
    assert W.parse_want(["want_0123456789ab"]) == ("show", {"want_id": "want_0123456789ab"})
    assert W.parse_want(["change", "want_0123456789ab", "new words", "--because", "x"])[0] == "change"
    assert W.parse_want(["drop", "want_0123456789ab", "--because", "done"]) == (
        "drop", {"want_id": "want_0123456789ab", "because": "done"})
    for bad in (["no reason"], ["--because", "why"], ["x", "--because"], ["drop", "want_0123456789ab", "x"],
                ["change", "nope", "w", "--because", "x"], ["drop", "want_0123456789ab", "w", "--because", "x"]):
        with pytest.raises(W.WantError):
            W.parse_want(bad)


def test_search_words_keep_only_plain_words():
    assert W.search_words(["senses", "tool;", "DROP", "'x", "%_y", "senses"]) == ["senses", "tool", "DROP", "'x", "_y"]
    assert "\\" not in W.list_sql(W.search_words(["a\\b"]))


def test_write_change_drop_lifecycle_keeps_history_and_turns():
    s = Store()
    lines, body = W.cmd_write("build the senses tool", "you said you do you", s, **_kw(s))
    wid = body["want_id"]
    assert body["mirror_confirmed"] is True and body["turn_corr"] == CHAT_TURN and body["action"] == "spoke"
    assert lines[0].startswith(f"saved {wid}") and f"orion.dig want {wid}" in lines[1]

    with pytest.raises(W.WantError, match="already hold this want"):
        W.cmd_write("Build the  senses tool", "again", s, **_kw(s))

    later = T + timedelta(hours=1)
    lines, ch = W.cmd_change(wid, "build the senses tool, with sound", "sound matters", s, **_kw(s, RUN_TURN, later))
    assert ch["supersedes_event_id"] == body["event_id"] and ch["turn_corr"] == RUN_TURN
    assert any("was: \"build the senses tool\"" in line for line in lines)
    with pytest.raises(W.WantError, match="already says that"):
        W.cmd_change(wid, "build the senses tool, with sound", "same", s, **_kw(s, at=later))

    _lines, dr = W.cmd_drop(wid, "built it", s, **_kw(s, at=later + timedelta(hours=1)))
    assert dr["status"] == "dropped" and dr["words"] == "build the senses tool, with sound"
    assert dr["supersedes_event_id"] == ch["event_id"]
    with pytest.raises(W.WantError, match="already dropped"):
        W.cmd_drop(wid, "again", s, **_kw(s))
    with pytest.raises(W.WantError, match="was dropped"):
        W.cmd_change(wid, "x", "y", s, **_kw(s))
    assert [e["action"] for e in s.events] == ["spoke", "changed", "dropped"]


def test_show_opens_the_chat_it_was_said_in():
    s = Store()
    _l, body = W.cmd_write("build the senses tool", "you said you do you", s, **_kw(s))
    W.cmd_change(body["want_id"], "with sound", "sound matters", s, **_kw(s, RUN_TURN, T + timedelta(hours=1)))
    lines, full = W.cmd_show(body["want_id"], s, now=T + timedelta(days=2))
    text = "\n".join(lines)
    assert lines[0].startswith(f"{body['want_id']} active, said 2026-12-09 15:00Z (2d ago)")
    assert 'now: "with sound"' in text
    assert f"where it was said (turn {CHAT_TURN})" in text
    assert 'said to you: "you do you!"' in text and "you replied: \"Then I'm building the senses one.\"" in text
    assert "dig turn-steps sess-1" in text
    assert "spoke: \"build the senses tool\"" in text and "changed: \"with sound\"" in text
    assert len(full["events"]) == 2


def test_show_names_the_run_when_the_turn_was_not_a_chat():
    s = Store()
    _l, body = W.cmd_write("a quiet hour", "tired", s, **_kw(s, RUN_TURN))
    text = "\n".join(W.cmd_show(body["want_id"], s, now=T)[0])
    assert "not to a person: a curiosity_self_inquiry run at 2026-12-09 14:00Z (it has no chat row)" in text


def test_wants_lists_active_and_search_finds_dropped_ones():
    s = Store()
    _l, a = W.cmd_write("build the senses tool", "you said you do you", s, **_kw(s))
    _l, b = W.cmd_write("a quiet hour", "tired", s, **_kw(s, at=T + timedelta(minutes=5)))
    W.cmd_drop(b["want_id"], "rested now", s, **_kw(s, at=T + timedelta(hours=1)))
    lines, _ = W.cmd_list([], s, now=T + timedelta(hours=2))
    assert lines[0] == "1 active want(s), newest first" and a["want_id"] in lines[2]
    assert "no want is held now. None ever is unless you hold it" in lines[1] and "want hold <want_id>" in lines[1]
    lines, _ = W.cmd_list(["quiet"], s, now=T + timedelta(hours=2))
    assert b["want_id"] in lines[1] and "dropped" in lines[1]
    lines, _ = W.cmd_list(["rested"], s, now=T)  # the reason is searched too
    assert b["want_id"] in lines[1]
    assert W.cmd_list(["nothing-like-it"], s, now=T)[0][0].startswith("no want holds")


def test_a_write_outside_a_turn_is_refused(monkeypatch):
    monkeypatch.delenv(W.TURN_ENV, raising=False)
    s = Store()
    with pytest.raises(W.WantError, match="no turn id"):
        W.cmd_write("x", "y", s, publish=s.publish, sleep=lambda _s: None)
    assert s.events == []


def test_the_turn_id_comes_from_the_harness_env(monkeypatch):
    monkeypatch.setenv(W.TURN_ENV, CHAT_TURN)
    s = Store()
    _l, body = W.cmd_write("x", "y", s, publish=s.publish, now=T, sleep=lambda _s: None)
    assert body["turn_corr"] == CHAT_TURN
    monkeypatch.setenv(W.TURN_ENV, "bad id; rm")
    with pytest.raises(W.WantError, match="not a turn id"):
        W.cmd_write("x2", "y", s, publish=s.publish, now=T, sleep=lambda _s: None)
    monkeypatch.setenv(W.TURN_ENV, "a" * 129)  # refused, never cut: a cut id would not join to its chat
    with pytest.raises(W.WantError, match="not a turn id"):
        W.cmd_write("x3", "y", s, publish=s.publish, now=T, sleep=lambda _s: None)
    assert len(s.events) == 1


def test_the_turn_id_falls_back_to_the_motor_header(monkeypatch):
    # A warm slot spawned before the env key existed still has the correlation header (same as dig look).
    monkeypatch.delenv(W.TURN_ENV, raising=False)
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", f"X-Other: 1\nX-Orion-Correlation-Id: {CHAT_TURN}")
    s = Store()
    _l, body = W.cmd_write("x", "y", s, publish=s.publish, now=T, sleep=lambda _s: None)
    assert body["turn_corr"] == CHAT_TURN


def test_a_bus_error_is_said_in_words_and_nothing_is_kept():
    s = Store()

    def boom(_ev):
        raise ConnectionError("redis refused")

    with pytest.raises(W.WantError, match="bus did not take the want .*redis refused.*check `dig wants`"):
        W.cmd_write("x", "y", s, **{**_kw(s), "publish": boom})
    assert s.events == []


def test_a_timeout_after_the_bus_took_it_still_reads_as_saved():
    # The close (or the wait) failed after the publish: the row is there, so it is saved, not said again.
    s = Store()

    def late(ev):
        s.publish(ev)
        raise TimeoutError()

    lines, body = W.cmd_write("x", "y", s, **{**_kw(s), "publish": late})
    assert body["mirror_confirmed"] is True and lines[0].startswith("saved want_")


def test_two_changes_on_one_version_take_the_newest_and_say_they_raced():
    s = Store()
    _l, b = W.cmd_write("one", "r", s, **_kw(s))
    wid, e0 = b["want_id"], b["event_id"]
    for i, words in enumerate(["two", "three"]):
        s.events.append(OrionWantEventV1(want_id=wid, action="changed", words=words, because="r", status="active",
                                         at=T + timedelta(minutes=i + 1), turn_corr=CHAT_TURN,
                                         supersedes_event_id=e0).model_dump(mode="json"))
    (w,) = W.fold_wants(s.events)
    assert w["current"]["words"] == "three" and w["heads"] == 2
    shown = W.cmd_show(wid, s, now=T + timedelta(hours=1))[0]
    assert any(l.startswith("this want has 2 heads") for l in shown)
    assert any(l.strip().startswith('other head: changed "two"') for l in shown)


def test_change_vs_change_is_decided_by_the_store_order_not_the_turn_clock():
    # Orion review round 1, question 4: two sessions change the same version. The turn whose clock reads later
    # (at) was stored FIRST; the head is the one Postgres stored last, never the faster clock.
    s = Store()
    _l, b = W.cmd_write("one", "r", s, **_kw(s))
    wid, e0 = b["want_id"], b["event_id"]
    for words, at, stored in (("fast clock", T + timedelta(minutes=9), T + timedelta(minutes=1)),
                              ("stored last", T + timedelta(minutes=2), T + timedelta(minutes=2))):
        s.events.append({**OrionWantEventV1(want_id=wid, action="changed", words=words, because="r", status="active",
                                            at=at, turn_corr=CHAT_TURN, supersedes_event_id=e0).model_dump(mode="json"),
                         "stored_at": stored.isoformat()})
    (w,) = W.fold_wants(s.events)
    assert w["current"]["words"] == "stored last" and [o["words"] for o in w["other_heads"]] == ["fast clock"]
    assert "e.stored_at DESC, e.at DESC" in W.head_sql(wid) and "stored_at" in W.show_sql(wid)


def test_origin_says_a_person_or_a_background_run():
    s = Store()
    _l, chat = W.cmd_write("talked want", "r", s, **_kw(s))
    _l, run = W.cmd_write("run want", "r", s, **_kw(s, turn=RUN_TURN, at=T + timedelta(minutes=1)))
    chat_lines = W.cmd_show(chat["want_id"], s, now=T)[0]
    run_lines = W.cmd_show(run["want_id"], s, now=T)[0]
    assert any(l.strip().startswith("said to a person, in chat sess-1") for l in chat_lines)
    assert any("said in a background run, not to a person: a curiosity_self_inquiry run" in l for l in run_lines)
    listed = W.cmd_list([], s, now=T + timedelta(hours=1))[0]
    assert any(chat["want_id"] in l and " in chat " in l for l in listed)
    assert any(run["want_id"] in l and " in a curiosity_self_inquiry run " in l for l in listed)


def test_quotes_cut_at_a_word_or_sentence_end_never_mid_word():
    words = "I want to hear the street at night. " + "Then I want to keep listening to the rain " * 30
    q = W.clip_words(words, 120)
    assert len(q) <= 120 and q.endswith("…") and not q[:-1].endswith(" ")
    assert words.startswith(q[:-1]) and words[len(q) - 1] in " .", q
    assert W.clip_words("I want to hear the street at night. And more words here for sure", 50) == \
        "I want to hear the street at night.…"
    assert W.clip_words("short", 50) == "short"


def test_a_change_racing_a_drop_never_undoes_the_drop():
    s = Store()
    _l, b = W.cmd_write("one", "r", s, **_kw(s))
    wid, e0 = b["want_id"], b["event_id"]
    s.events.append(OrionWantEventV1(want_id=wid, action="dropped", words="one", because="done", status="dropped",
                                     at=T + timedelta(minutes=1), turn_corr=CHAT_TURN,
                                     supersedes_event_id=e0).model_dump(mode="json"))
    s.events.append(OrionWantEventV1(want_id=wid, action="changed", words="one, louder", because="r",
                                     status="active", at=T + timedelta(minutes=2), turn_corr=CHAT_TURN,
                                     supersedes_event_id=e0).model_dump(mode="json"))
    (w,) = W.fold_wants(s.events)
    assert w["current"]["status"] == "dropped"
    # The SQL head uses the same rule (pinned live by the eval's race replay).
    assert "(e.status = 'dropped') DESC, (e.status = 'met') DESC, e.stored_at DESC" in W.head_sql(wid)


def test_the_same_want_check_sees_every_active_want_and_ignores_case():
    assert "LIMIT" not in W.active_sql() and "h.status = 'active'" in W.active_sql()
    s = Store()
    _l, b = W.cmd_write("A quiet  hour", "r", s, **_kw(s))
    with pytest.raises(W.WantError, match="already hold this want"):
        W.cmd_write("a quiet hour", "r", s, **_kw(s))
    with pytest.raises(W.WantError, match="already says that"):
        W.cmd_change(b["want_id"], "A QUIET HOUR", "r", s, **_kw(s))


def test_mirror_lag_is_said_unconfirmed_never_silent():
    s = Store(lag=True)
    lines, body = W.cmd_write("x", "y", s, **_kw(s))
    assert body["mirror_confirmed"] is False and any(l.startswith("UNCONFIRMED") for l in lines)


def test_a_missing_grant_names_the_grant_file():
    class Denied:
        def run(self, sql, flags):
            return "ERROR:  permission denied for table orion_want_event\n", 1
    with pytest.raises(W.WantError, match="2026-12-09_grant_orion_readonly_orion_want_event.sql"):
        W.cmd_list([], Denied())


def test_too_long_words_are_refused_not_cut():
    s = Store()
    with pytest.raises(W.WantError, match="at most 1000"):
        W.cmd_write("x" * 1001, "y", s, **_kw(s))


def test_cli_routes_want_and_wants(monkeypatch, tmp_path, capsys):
    import orion.dig.__main__ as M

    s = Store()
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setenv(W.TURN_ENV, CHAT_TURN)
    monkeypatch.setattr(M, "_project_psql", lambda: s)
    monkeypatch.setattr(W, "_publish_bus", s.publish)
    monkeypatch.setattr(W.time, "sleep", lambda _s: None)
    assert main(["want", "build", "the", "senses", "tool", "--because", "you", "said", "so"]) == 0
    out = capsys.readouterr().out
    wid = re.search(r"saved (want_[0-9a-f]{12})", out).group(1)
    assert main(["wants"]) == 0 and wid in capsys.readouterr().out
    assert main(["want", wid]) == 0 and "you do you!" in capsys.readouterr().out
    assert main(["want", "no", "reason"]) == 1 and "--because is required" in capsys.readouterr().err
    assert "wants [<words>]" in M.HELP and 'want "<words>" --because' in M.HELP and "drop <id>" in M.HELP


def _race(s):
    """spoke, then a drop and a change that both answer it (the state Orion's round 2 found unhealable)."""
    _l, b = W.cmd_write("one", "r", s, **_kw(s))
    wid, e0 = b["want_id"], b["event_id"]
    for action, words, status in (("dropped", "one", "dropped"), ("changed", "one, louder", "active")):
        s.publish(OrionWantEventV1(want_id=wid, action=action, words=words, because="r", status=status,
                                   at=T + timedelta(minutes=1), turn_corr=CHAT_TURN, supersedes_event_id=e0))
    return wid


def test_a_change_settles_a_drop_vs_change_race_and_keeps_every_version():
    # Orion review round 2, question 1: the head shown is the drop, yet change must not refuse: it writes one
    # version that ends both heads.
    s = Store()
    wid = _race(s)
    (w,) = W.fold_wants(s.events)
    assert w["heads"] == 2 and w["current"]["status"] == "dropped"
    shown = W.cmd_show(wid, s, now=T + timedelta(hours=1))[0]
    assert any(f"want change {wid}" in l and "ends all 2 heads" in l for l in shown)
    lines, body = W.cmd_change(wid, "one, at dusk", "settling it", s, **_kw(s, at=T + timedelta(minutes=5)))
    assert any(l.startswith("this settles a race") for l in lines)
    assert body["supersedes_event_id"] == w["current"]["event_id"]
    assert body["also_supersedes"] == [w["other_heads"][0]["event_id"]]
    (w,) = W.fold_wants(s.events)
    assert w["heads"] == 1 and w["current"]["words"] == "one, at dusk" and w["current"]["status"] == "active"
    assert len(w["history"]) == 4
    assert not any("heads" in l for l in W.cmd_show(wid, s, now=T + timedelta(hours=1))[0][:4])


def test_a_drop_settles_a_race_too_and_a_settled_want_refuses_as_before():
    s = Store()
    wid = _race(s)
    lines, body = W.cmd_drop(wid, "let it go after all", s, **_kw(s, at=T + timedelta(minutes=5)))
    assert any(l.startswith("this settles a race") for l in lines) and len(body["also_supersedes"]) == 1
    (w,) = W.fold_wants(s.events)
    assert w["heads"] == 1 and w["current"]["status"] == "dropped"
    with pytest.raises(W.WantError, match="already dropped"):
        W.cmd_drop(wid, "again", s, **_kw(s))  # one head again: the old rule holds


def test_the_list_and_its_header_name_a_raced_want():
    s = Store()
    wid = _race(s)
    s.publish(OrionWantEventV1(want_id=wid, action="changed", words="one, softer", because="r", status="active",
                               at=T + timedelta(minutes=2), turn_corr=CHAT_TURN,
                               supersedes_event_id=W.fold_wants(s.events)[0]["other_heads"][0]["event_id"]))
    listed = W.cmd_list(["one"], s, now=T + timedelta(hours=1))[0]
    assert any(wid in l and "2 heads: raced" in l for l in listed)


def test_also_supersedes_from_postgres_text_or_json_both_count():
    assert W._list_value("{wantev_000000000001,wantev_000000000002}") == ["wantev_000000000001", "wantev_000000000002"]
    assert W._list_value(["wantev_000000000001"]) == ["wantev_000000000001"] and W._list_value(None) == []
    assert "also_supersedes" in W.show_sql("want_aaaaaaaaaaaa")
    assert "OR e.event_id = ANY (s.also_supersedes)" in W.head_sql("want_aaaaaaaaaaaa")


def test_a_raced_want_whose_shown_head_is_a_drop_stays_in_the_default_list():
    # Review finding 2: the drop-vs-change race shows the drop, yet the other head is active.
    s = Store()
    wid = _race(s)
    listed = W.cmd_list(None, s, now=T + timedelta(hours=1))[0]
    assert listed[0].startswith("1 active or raced want(s)") and "1 of them raced" in listed[0]
    assert any(wid in l and "dropped" in l and "2 heads: raced" in l for l in listed)
    assert "OR (SELECT count(*) FROM tips x WHERE x.want_id = h.want_id) > 1" in W.list_sql()


def test_a_settle_reads_back_its_heads_and_a_change_says_it_undoes_the_drop():
    s = Store()
    wid = _race(s)
    lines, _b = W.cmd_change(wid, "one, at dusk", "settling it", s, **_kw(s, at=T + timedelta(minutes=5)))
    assert any(l.startswith("this also undoes the drop of") for l in lines)
    assert "read back: the want has one head again" in lines


def test_two_settles_at_once_read_back_two_heads_and_one_more_settles_it():
    # Review finding 3: a settle can race too. Both settles answer the same two heads.
    s2 = Store()
    wid2 = _race(s2)
    (w2,) = W.fold_wants(s2.events)
    d2, c2 = w2["current"]["event_id"], w2["other_heads"][0]["event_id"]
    for words in ("x1", "x2"):
        s2.publish(OrionWantEventV1(want_id=wid2, action="changed", words=words, because="r", status="active",
                                    at=T + timedelta(minutes=3), turn_corr=CHAT_TURN, supersedes_event_id=d2,
                                    also_supersedes=[c2]))
    (w2,) = W.fold_wants(s2.events)
    assert w2["heads"] == 2
    shown = W.cmd_show(wid2, s2, now=T + timedelta(hours=1))[0]
    assert any("ends all 2 heads" in l for l in shown)
    lines, body = W.cmd_change(wid2, "settled", "once more", s2, **_kw(s2, at=T + timedelta(minutes=6)))
    assert "read back: the want has one head again" in lines and len(body["also_supersedes"]) == 1


def test_a_settle_ends_at_most_max_also_supersedes_heads_and_says_when_more_remain():
    s = Store()
    _l, b = W.cmd_write("one", "r", s, **_kw(s))
    wid, e0 = b["want_id"], b["event_id"]
    for i in range(W.MAX_ALSO_SUPERSEDES + 3):
        s.publish(OrionWantEventV1(want_id=wid, action="changed", words=f"one {i}", because="r", status="active",
                                   at=T + timedelta(minutes=1), turn_corr=CHAT_TURN, supersedes_event_id=e0))
    lines, body = W.cmd_change(wid, "settled", "r", s, **_kw(s, at=T + timedelta(minutes=5)))
    assert len(body["also_supersedes"]) == W.MAX_ALSO_SUPERSEDES
    assert any(l.startswith("read back: the want still has 3 heads") for l in lines)
