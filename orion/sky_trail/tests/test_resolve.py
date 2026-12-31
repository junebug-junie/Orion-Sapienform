"""Acceptance checks 1, 2, 4a, 4c, 4d of the spec (fake db; the live eval covers real rows)."""
from __future__ import annotations

import json

import pytest

from orion.sky_trail import blind, resolve
from orion.sky_trail.tests.fakes import NOW, ORGAN_OF, ORGANS, FakeDb, denied, pk, rows

GPU_EVENT = {"event_id": "gpu_wait:006ff733", "at": 1764459053.63, "source_kind": "gpu_wait",
             "source_table": "gpu_pool_events", "source_ref": "006ff733", "correlation_id": "6c20bf13",
             "subject_ref": None, "related_refs": [], "label": None, "verdict": "granted",
             "payload_json": {"holder": "durable-runs:reading-6f66", "waited_ms": 669876.9}, "salience": 0.5}
GPU_ROW = {"event_id": "006ff733", "event": "granted", "holder": "durable-runs:reading-6f66", "priority": "background",
           "role": "agent", "cards": ["gpu1"], "waited_ms": 669876.9, "reason": None,
           "detail": {"grant": {"url": "http://x", "model_file": "m.gguf"}}}
PROMPT = ("url=https://arxiv.org/pdf/2611.12197\nreading_request={'request_id': 'r', 'url': "
          "'https://arxiv.org/pdf/2611.12197', 'requested_by': 'world_pulse'}")


def _go(ref, db):
    return resolve(ref, db, organ_of=ORGAN_OF, organs=ORGANS, now=NOW)


def gpu_db():
    return FakeDb([
        ("FROM orion_scope.temporal_self_event WHERE event_id = :id", rows(GPU_EVENT)),
        pk("event_id"),
        ("FROM public.gpu_pool_events WHERE \"event_id\"", rows(GPU_ROW)),
        ("count(*) FROM orion_scope.temporal_self_event WHERE correlation_id", rows({"n": 0})),
        ("FROM orion_scope.cockpit_turn_sighting", rows({"m": 0})),
        ("FROM public.durable_run_workflow", rows({"workflow": "reading.turn", "terminal": "completed"})),
        ("FROM public.reading_durable_turn", rows({"request_json": {"brief": {"prompt": PROMPT,
                                                   "retrieval_query": "https://arxiv.org/pdf/2611.12197"}}})),
        ("event = 'released'", rows({"holder": "http:anthropic", "priority": "system", "t": 1764459000.0,
                                     "held_ms": 960000.0})),
    ])


def test_check1_gpu_wait_names_the_reading_url_who_asked_and_reads_granted():
    d = _go("experience:gpu_wait:006ff733", gpu_db())
    assert (d.status.severity, d.status.rule) == ("normal", "granted")
    assert d.status.detail is None  # the grant blob is not a reason
    labels = " ".join(h.label for h in d.trail)
    assert "arxiv.org/pdf/2611.12197" in labels and "world_pulse" in labels
    assert "http:anthropic (system)" in labels
    assert "waited 11 min 10 s" in d.plain and "nothing failed" in d.plain
    assert d.dig == "dig sky experience:gpu_wait:006ff733"


def test_check2_red_metacog_shows_its_source_row_reason():
    ev = {**GPU_EVENT, "event_id": "metacog_observation:metacog_1", "source_kind": "metacog_observation",
          "source_table": "orion_metacog", "source_ref": "metacog_1", "verdict": "critical", "payload_json": {}}
    db = FakeDb([("WHERE event_id = :id", rows(ev)), pk("id", "character varying"),
                 ("FROM public.orion_metacog", rows({"id": "metacog_1", "trigger_reason": "turn took 94 s"}))])
    d = _go("experience:metacog_observation:metacog_1", db)
    assert d.status.severity == "red" and d.status.detail == "turn took 94 s"


def test_a_hop_the_role_cannot_read_is_a_gap_not_an_error():
    ev = {**GPU_EVENT, "event_id": "metacog_observation:metacog_1", "source_kind": "metacog_observation",
          "source_table": "orion_metacog", "source_ref": "metacog_1", "verdict": "critical", "payload_json": {},
          "correlation_id": None}
    db = FakeDb([("WHERE event_id = :id", rows(ev)), pk("id"), ("FROM public.orion_metacog", denied("orion_metacog"))])
    d = _go("experience:metacog_observation:metacog_1", db)
    assert "no read grant on orion_metacog" in d.gaps
    assert any("no reason text" in g for g in d.gaps)  # red with no detail says why


def _empty_db(oldest="2026-10-31T04:00:00+00:00"):
    return FakeDb([("min(", rows({"oldest": oldest}))])


@pytest.mark.parametrize("ref,what", [("experience:gpu_wait:gone", "experience"), ("cite:gone", "citation"),
                                      ("arc:gone", "closed arc")])
def test_check4a_4d_a_pruned_ref_is_unknown_with_the_oldest_kept_date_from_data(ref, what):
    d = _go(ref, _empty_db())
    assert d.status.severity == "unknown" and d.trail == []
    gap = d.gaps[0]
    assert gap.startswith("past retention") and f"oldest {what} still kept is from 2026-10-31" in gap
    assert "30" not in gap and "90" not in gap  # never a configured day count


def test_check4a_an_open_arc_never_gets_the_retention_gap():
    arc = {"arc_id": "a1", "kind": "interoception", "subject_ref": "node:x", "began": NOW - 60, "ended": None,
           "status": "open", "attention_returns": 0, "subject_label": None}
    db = FakeDb([("FROM public.temporal_self_arc WHERE arc_id", rows(arc))])
    d = _go("arc:a1", db)
    assert not any("retention" in g for g in d.gaps)
    assert d.plain.startswith("An interoception arc")


def _outcome_db():
    ev = {**GPU_EVENT, "event_id": "action_outcome:154475", "source_kind": "action_outcome", "verdict": "claim_upheld=true",
          "source_table": "substrate_action_outcomes", "source_ref": "154475", "correlation_id": None,
          "payload_json": {"signal_id": "s"}}
    row = {"id": 154475, "dispatch_kind": "self_regulate", "frame_dispatch_count": 0, "arm": "randomized_holdback"}
    return FakeDb([("WHERE event_id = :id", rows(ev)), pk("id", "bigint"),
                   ("FROM orion_scope.substrate_action_outcomes", rows(row))])


def test_check4c_action_outcome_hides_arm_and_its_proxy_and_says_so():
    db = _outcome_db()
    d = _go("experience:action_outcome:154475", db)
    assert "arm" not in d.row.fields and "frame_dispatch_count" not in d.row.fields
    assert not any(f.name in ("arm", "frame_dispatch_count") for f in d.facts)
    assert any(g.startswith("hidden: experiment blind") for g in d.gaps)
    assert any("FROM orion_scope.substrate_action_outcomes" in s for s in db.sql)


def test_only_the_cooling_acts_own_rows_lose_what_tells_their_arm():
    marks = {"surprise_nats": 0.0, "posterior_n": 3, "predicted_delta": -0.1}
    kept, hidden = blind.scrub("substrate_action_outcomes", {"dispatch_kind": "self_regulate", "observed_delta": 1, **marks})
    assert kept == {"dispatch_kind": "self_regulate", "observed_delta": 1} and hidden == sorted(marks)
    assert blind.scrub("substrate_action_outcomes", {"dispatch_kind": "act:make", **marks}) == ({"dispatch_kind": "act:make", **marks}, [])
    event = {"surprise_nats": 0.0, "payload_json": {"dispatch_kind": "self_regulate", "surprise_nats": 0.0, "prediction_error": 1, "signal_id": "s"}}
    assert blind.scrub("temporal_self_event", event)[0] == {"payload_json": {"dispatch_kind": "self_regulate", "signal_id": "s"}}


def test_check4c_changing_blind_columns_changes_the_dossier(monkeypatch):
    monkeypatch.setitem(blind.BLIND_COLUMNS, "substrate_action_outcomes", frozenset({"dispatch_kind"}))
    monkeypatch.delitem(blind.ROW_RULES, "substrate_action_outcomes")
    d = _go("experience:action_outcome:154475", _outcome_db())
    assert "dispatch_kind" not in d.row.fields and d.row.fields.get("frame_dispatch_count") == 0


@pytest.mark.parametrize("arm,kept", [("explore", False), ("self_inquiry", True)])
def test_check4c_curiosity_run_arm_is_hidden_except_self_inquiry(arm, kept):
    ev = {**GPU_EVENT, "event_id": "curiosity_run:r1", "source_kind": "curiosity_run", "verdict": None,
          "source_table": "curiosity_run_outcomes", "source_ref": "r1", "correlation_id": None,
          "payload_json": {"arm": arm, "n_tested": 1}}
    db = FakeDb([("WHERE event_id = :id", rows(ev)), pk("run_id"),
                 ("FROM public.curiosity_run_outcomes", rows({"run_id": "r1", "turn_ok": True}))])
    d = _go("experience:curiosity_run:r1", db)
    assert any(f.name == "payload.arm" for f in d.facts) is kept
    assert (f"'{arm}'" in str(d.model_dump())) is kept  # the arm's value, anywhere in the dossier


def test_a_code_written_seed_cite_is_not_shown_as_the_organs_own_cite():
    """#4090 review round 2: citing_ref "<run>|seed:<ref>" is a cite code wrote; the dossier says so."""
    db = FakeDb([
        ("FROM public.experience_use WHERE use_id", rows({"use_id": "u2", "event_id": "memory_episode:m1",
                                                          "citing_organ": "reverie",
                                                          "citing_ref": "reverie_question:q1|seed:episode_memory:m1",
                                                          "shown_id": "s", "at": NOW})),
        ("SELECT 1 AS ok", rows()),
    ])
    d = _go("cite:u2", db)
    assert "via seed" in d.title and "did not cite it itself" in d.plain and "Reverie cited" not in d.plain
    assert "reverie_question:q1" in d.plain and "episode_memory:m1" in d.plain
    assert any(f.name == "cite written by" and "code" in str(f.value) for f in d.facts)
    assert d.trail[-1].label == "reverie: reverie_question:q1"


def test_a_pursuit_arc_and_its_experiences_find_each_other():
    """The experiences carry no subject_ref, so the arc once said "no stored experience names this arc's subject"."""
    pid = "pursuit_aaaaaaaaaaaa"
    arc = {"arc_id": "a1", "kind": "pursuit", "subject_ref": f"pursuit:{pid}", "began": NOW - 60, "ended": None,
           "status": "open", "attention_returns": 0, "subject_label": "the pond"}
    ev = {**GPU_EVENT, "event_id": "pursuit_moment:m1", "source_kind": "pursuit_moment", "source_table": "orion_pursuit_moment",
          "source_ref": "m1", "correlation_id": None, "related_refs": [f"pursuit:{pid}"], "verdict": "opened", "label": "took up: the pond",
          "payload_json": {"pursuit_id": pid, "verdict": "opened"}}
    asked = []

    def experiences(params):
        asked.append(params["s"])
        return [ev]

    db = FakeDb([("FROM public.temporal_self_arc WHERE arc_id", rows(arc)), ("payload_json->>'pursuit_id' = :s", experiences)])
    d = _go("arc:a1", db)
    assert asked == [pid] and [h.ref for h in d.trail] == ["experience:pursuit_moment:m1"] and not d.gaps
    db = FakeDb([("WHERE event_id = :id", rows(ev)), pk("moment_id"), ("FROM public.temporal_self_arc WHERE subject_ref = :s", rows(arc))])
    assert "arc:a1" in [h.ref for h in _go("experience:pursuit_moment:m1", db).trail]


def test_a_code_written_arc_cite_is_not_shown_as_the_organs_own_cite():
    """#4241: citing_ref "<run>|arc:<id>" is a cite code wrote; the dossier says so (not the organ's model)."""
    db = FakeDb([
        ("FROM public.experience_use WHERE use_id", rows({"use_id": "u3", "event_id": "memory_episode:m2",
                                                          "citing_organ": "chat",
                                                          "citing_ref": "thought_decision:c1|arc:aaaaaaaaaaaaaaaa",
                                                          "shown_id": "s", "at": NOW})),
        ("SELECT 1 AS ok", rows()),
    ])
    d = _go("cite:u3", db)
    assert "via arc" in d.title and "one by one" in d.plain and "Chat used" not in d.plain
    assert "thought_decision:c1" in d.plain and "aaaaaaaaaaaaaaaa" in d.plain
    assert any(f.name == "cite written by" and "via arc" in str(f.value) for f in d.facts)
    assert d.trail[-1].label == "chat: thought_decision:c1"


def test_cite_corr_organ_link_service_resolve_without_a_graph():
    db = FakeDb([
        ("FROM public.experience_use WHERE use_id", rows({"use_id": "u1", "event_id": "gpu_wait:1", "citing_organ": "prime",
                                                          "citing_ref": "x:1", "shown_id": "s", "at": NOW})),
        ("SELECT 1 AS ok", rows()),
        ("WHERE correlation_id = :c ORDER BY", rows({"event_id": "chat_turn:c1", "at": NOW, "source_kind": "chat_turn",
                                                       "label": "hi", "verdict": None, "payload_json": {}})),
        ("source_kind = ANY(:kinds) ORDER BY", rows({"event_id": "gpu_wait:9", "at": NOW, "source_kind": "gpu_wait",
                                                      "label": None, "verdict": "granted", "payload_json": {}})),
        ("count(*) AS n", rows({"n": 4})),
    ])
    cite = _go("cite:u1", db)
    assert cite.trail[0].ref == "experience:gpu_wait:1"
    corr = _go("corr:c1", db)
    assert corr.trail[0].ref == "experience:chat_turn:c1" and corr.status.severity == "normal"
    organ = _go("organ:body", db)
    assert "4 experiences" in organ.plain and organ.trail
    link = _go("link:a->b", db)
    assert link.status.severity == "unknown" and any("no per-message ids" in g for g in link.gaps)
    svc = _go("service:orion-hub", db)
    assert svc.gaps


def test_link_from_the_bus_graph_reads_slow_as_amber():
    graph = lambda: {"services": [], "links": [{"a": "a", "b": "b", "n": 9, "last": NOW, "slow": True, "z": 4.2}]}  # noqa: E731
    d = resolve("link:a->b", FakeDb([]), organ_of=ORGAN_OF, organs=ORGANS, graph=graph, now=NOW)
    assert d.status.severity == "amber" and d.trail[0].ref == "service:a"


# --- review fixes (2026-12-01) --------------------------------------------------------------------------------

def _dream_db(row, table="dream_hypothesis", kind="dream_hypothesis"):
    ev = {**GPU_EVENT, "event_id": f"{kind}:d1", "source_kind": kind, "verdict": None, "source_table": table,
          "source_ref": "d1", "correlation_id": None, "payload_json": {"arm": "dream", "offered_at": None}}
    return FakeDb([("WHERE event_id = :id", rows(ev)), pk("hypothesis_id" if table == "dream_hypothesis" else "cycle_id"),
                   (f"FROM public.{table}", rows(row))])


def test_offered_dream_hypothesis_hides_arm_and_both_refs():
    row = {"hypothesis_id": "d1", "arm": "dream", "ref_a": "experience:x", "ref_b": "experience:y",
           "claim": "c", "offered_at": "2026-11-30T00:00:00+00:00"}
    d = _go("experience:dream_hypothesis:d1", _dream_db(row))
    assert set(d.row.fields) == {"hypothesis_id", "claim", "offered_at"}
    assert "'dream'" not in str(d.model_dump()) and "experience:x" not in str(d.model_dump())


def test_a_dream_hypothesis_not_yet_offered_is_hidden_whole():
    row = {"hypothesis_id": "d1", "arm": "control", "claim": "secret claim", "offered_at": None}
    d = _go("experience:dream_hypothesis:d1", _dream_db(row))
    assert "secret claim" not in str(d.model_dump())
    assert any("not yet offered" in g for g in d.gaps)


def test_dream_cycle_hides_cycle_json():
    row = {"cycle_id": "c1", "trigger": "pressure", "cycle_json": {"pairs": [{"arm": "dream"}]}}
    d = _go("experience:dream_cycle:d1", _dream_db(row, "dream_cycle", "dream_cycle"))
    assert "cycle_json" not in d.row.fields and any("experiment blind" in g for g in d.gaps)


def test_a_missing_hop_table_is_a_gap_not_a_failed_dossier():
    from orion.sky_trail.db import NoRelation

    def missing(_p):
        raise NoRelation("public.durable_run_workflow")
    db = gpu_db()
    db.rules.insert(0, ("FROM public.durable_run_workflow", missing))
    d = _go("experience:gpu_wait:006ff733", db)
    assert "public.durable_run_workflow does not exist here" in d.gaps


def test_a_backslash_ref_is_refused_before_it_reaches_psql():
    from orion.sky_trail.refs import SkyRefError
    with pytest.raises(SkyRefError):
        _go("corr:abc\\def", FakeDb([]))


def test_a_walled_source_row_still_says_why_the_trail_is_empty():
    ev = {**GPU_EVENT, "event_id": "metacog_observation:metacog_1", "source_kind": "metacog_observation",
          "source_table": "orion_metacog", "source_ref": "metacog_1", "verdict": "critical", "payload_json": {},
          "correlation_id": None}
    db = FakeDb([("WHERE event_id = :id", rows(ev)), pk("id", "character varying"),
                 ("FROM public.orion_metacog", denied("orion_metacog"))])
    d = _go("experience:metacog_observation:metacog_1", db)
    assert d.trail == [] and d.status.severity == "red" and d.status.detail is None
    assert "no read grant on orion_metacog" in d.gaps
    assert "no reason text on the source row or in the experience payload" in d.gaps


def test_hub_read_of_a_table_orion_cannot_read_says_hub_only():
    ev = {**GPU_EVENT, "event_id": "metacog_observation:metacog_1", "source_kind": "metacog_observation",
          "source_table": "orion_metacog", "source_ref": "metacog_1", "verdict": "critical", "payload_json": {}}
    db = FakeDb([("WHERE event_id = :id", rows(ev)), pk("id", "character varying"),
                 ("has_column_privilege('orion_readonly'", rows({"ro": False})),
                 ("FROM public.orion_metacog", rows({"id": "metacog_1", "trigger_reason": "turn took 94 s"}))])
    d = _go("experience:metacog_observation:metacog_1", db)
    assert d.status.detail == "turn took 94 s"
    assert any(g.startswith("hub-only: orion_readonly has no read grant on orion_metacog") for g in d.gaps)


def test_gpu_holder_line_counts_its_leases():
    db = gpu_db()
    db.rules[-1] = ("event = 'released'", rows(
        {"holder": "http:anthropic", "priority": "system", "t": 1764459000.0, "held_ms": 60000.0},
        {"holder": "http:anthropic", "priority": "system", "t": 1764459040.0, "held_ms": 30000.0}))
    labels = [h.label for h in _go("experience:gpu_wait:006ff733", db).trail]
    assert "http:anthropic (system) held it 1 min 30 s of the wait, in total over 2 leases" in labels


class _RefusingRunner:
    """ReadOnlyPsql's own refusal in front of a FakeDb: a statement with a backslash anywhere fails whole."""

    def __init__(self, fake):
        self.fake, self.refused = fake, []

    def run(self, sql, flags):
        import json as _json
        from orion.evals.model_replay.sandbox import psql_meta_refusal

        if (why := psql_meta_refusal(sql)) is not None:
            self.refused.append(sql)
            return f"psql: {why}\n", 1
        return _json.dumps(self.fake.query(sql, {}), default=str) + "\n", 0


def test_row_values_with_a_quote_and_a_backslash_cost_one_hop_not_the_dossier():
    from orion.sky_trail.db import PsqlDb

    ev = {**GPU_EVENT, "event_id": "metacog_observation:m'1", "source_kind": "metacog_observation",
          "source_table": "orion_metacog", "source_ref": "m'1", "verdict": "ok", "payload_json": {},
          "correlation_id": "c'or\\r", "subject_ref": "arc'\\x"}
    fake = FakeDb([("WHERE event_id = ", rows(ev)), pk("id", "character varying"),
                   ("FROM public.orion_metacog", rows({"id": "m'1"}))])
    runner = _RefusingRunner(fake)
    d = _go("experience:metacog_observation:m'1", PsqlDb(runner))
    assert d.row is not None and d.row.key == "id=m'1"  # the quote went through as a doubled literal
    assert "WHERE \"id\" = CAST('m''1' AS character varying)" in " ".join(fake.sql)
    assert runner.refused and all("\\" in s for s in runner.refused)  # only the backslash hops were refused
    assert any(g.startswith("a hop read failed (psql: psql backslash commands") for g in d.gaps)
    assert not any("is on no other experience" in g for g in d.gaps)  # a refused count is not a zero


def test_overlapping_holders_say_their_times_are_not_shares_of_the_wait():
    db = gpu_db()
    db.rules[-1] = ("event = 'released'", rows(
        {"holder": "http:anthropic", "priority": "system", "t": 1764459053.0, "held_ms": 600000.0},
        {"holder": "durable-runs:reading-x", "priority": "background", "t": 1764459053.0, "held_ms": 600000.0}))
    d = _go("experience:gpu_wait:006ff733", db)
    assert "http:anthropic and durable-runs:reading-x held gpu1 at the same time" in d.plain


def test_holders_one_after_another_get_no_overlap_line():
    start = GPU_EVENT["at"] - GPU_EVENT["payload_json"]["waited_ms"] / 1000.0
    db = gpu_db()
    db.rules[-1] = ("event = 'released'", rows(
        {"holder": "http:anthropic", "priority": "system", "t": start + 250, "held_ms": 200000.0},
        {"holder": "cortex-exec", "priority": "system", "t": start + 500, "held_ms": 200000.0}))
    d = _go("experience:gpu_wait:006ff733", db)
    assert len([h for h in d.trail if h.relation == "held the card"]) == 2
    assert "overlap" not in d.plain


def test_a_link_count_says_it_counts_since_the_graph_began():
    graph = {"services": [], "links": [{"a": "vision-retina-office", "b": "vision-frame-router", "n": 361541,
                                        "last": NOW - 60, "slow": False}]}
    d = resolve("link:vision-retina-office->vision-frame-router", FakeDb([]), organ_of=ORGAN_OF, organs=ORGANS,
                graph=lambda: graph, now=NOW)
    assert ("361541 times since the count began (a running total since the bus graph began counting, which it stores "
            "no date for; not all time") in d.plain


def test_the_overlap_line_names_two_shown_holders_that_really_overlapped():
    # a's two leases run back to back (never with each other); d's one lease spans the wait, so d and a overlap.
    # The sum and the named pair use only the three shown lines.
    start = GPU_EVENT["at"] - GPU_EVENT["payload_json"]["waited_ms"] / 1000.0
    db = gpu_db()
    db.rules[-1] = ("event = 'released'", rows(
        {"holder": "a", "priority": "system", "t": start + 300, "held_ms": 300000.0},
        {"holder": "a", "priority": "system", "t": start + 600, "held_ms": 300000.0},
        {"holder": "b", "priority": "system", "t": start + 669, "held_ms": 69000.0},
        {"holder": "c", "priority": "system", "t": start + 50, "held_ms": 40000.0},
        {"holder": "d", "priority": "system", "t": start + 669, "held_ms": 669000.0}))
    d = _go("experience:gpu_wait:006ff733", db)
    assert [h.label.split(" ")[0] for h in d.trail if h.relation == "held the card"] == ["d", "a", "b"]
    assert "d and a held gpu1 at the same time" in d.plain


def test_holders_are_read_by_the_card_each_release_names_not_by_role():
    # One role spanning two cards: the gpu2 lease of the same role never held gpu1, so it is not a holder here.
    db = gpu_db()
    released = [
        {"holder": "on-gpu1", "priority": "system", "t": GPU_EVENT["at"] - 10, "held_ms": 60000.0, "cards": ["gpu1"]},
        {"holder": "on-gpu2", "priority": "system", "t": GPU_EVENT["at"] - 10, "held_ms": 60000.0, "cards": ["gpu2"]},
    ]

    def by_card(p):
        want = {json.loads(v)[0] for k, v in p.items() if k.startswith("c")}
        return [dict(r) for r in released if want & set(r["cards"])] if want else [dict(r) for r in released]

    db.rules[-1] = ("event = 'released'", by_card)
    d = _go("experience:gpu_wait:006ff733", db)
    held = [h.label.split(" ")[0] for h in d.trail if h.relation == "held the card"]
    assert held == ["on-gpu1"]
    assert any("cards::jsonb @> CAST(:c0 AS jsonb)" in s and "role = :role" not in s for s in db.sql)


def test_a_sum_past_the_wait_says_why_even_with_no_shown_pair():
    # One holder's two leases overlap each other: no two shown holders overlap, yet the line still explains the sum.
    start = GPU_EVENT["at"] - GPU_EVENT["payload_json"]["waited_ms"] / 1000.0
    wait = GPU_EVENT["payload_json"]["waited_ms"]
    db = gpu_db()
    db.rules[-1] = ("event = 'released'", rows(
        {"lease_id": "L1", "holder": "a", "priority": "system", "t": GPU_EVENT["at"], "held_ms": wait},
        {"lease_id": "L2", "holder": "a", "priority": "system", "t": GPU_EVENT["at"], "held_ms": wait}))
    d = _go("experience:gpu_wait:006ff733", db)
    assert "Each holder's time below is its total over all its leases. some leases ran at the same time" in d.plain


def test_a_service_count_says_it_is_only_what_the_graph_still_holds():
    graph = {"services": [{"id": "whisper-tts", "n": 555220, "last": NOW - 60}], "links": []}
    d = resolve("service:whisper-tts", FakeDb([]), organ_of=ORGAN_OF, organs=ORGANS, graph=lambda: graph, now=NOW)
    assert "555220 messages on the channels the bus graph still holds, since the graph began counting" in d.plain


def test_a_lease_released_twice_counts_once():
    # Same lease_id twice: one hold, not two; no fake overlap and no "over 2 leases".
    db = gpu_db()
    db.rules[-1] = ("event = 'released'", rows(
        {"lease_id": "L1", "holder": "a", "priority": "system", "t": GPU_EVENT["at"], "held_ms": 600000.0},
        {"lease_id": "L1", "holder": "a", "priority": "system", "t": GPU_EVENT["at"], "held_ms": 600000.0}))
    d = _go("experience:gpu_wait:006ff733", db)
    assert [h.label for h in d.trail if h.relation == "held the card"] == ["a (system) held it 10 min of the wait"]
    assert "at the same time" not in d.plain
    assert any(g.startswith("1 release row(s) in the wait repeat a lease_id") for g in d.gaps)  # skipped, not hidden


def test_no_named_holder_says_the_card_cannot_tell_and_counts_unnamed_releases():
    db = gpu_db()
    db.rules[-1:] = [("count(*) AS n", rows({"n": 3})), ("event = 'released'", rows())]
    d = _go("experience:gpu_wait:006ff733", db)
    assert not [h for h in d.trail if h.relation == "held the card"]
    assert ("No other holder's release row on gpu1 covers part of the wait, so this card cannot say who held it; "
            "3 release rows in the wait name no usable card, and one of them may have.") in d.plain
    assert any(f.name == "release rows in the wait that name no usable card" and f.value == "3" for f in d.facts)
    count_sql = next(q for q in db.sql if "count(*) AS n" in q and "jsonb_typeof(cards::jsonb) <> 'array'" in q)
    assert "coalesce(role" not in count_sql  # a row with a role but no card is counted too


def test_no_named_holder_and_no_unnamed_rows_still_says_it_cannot_tell():
    db = gpu_db()
    db.rules[-1:] = [("count(*) AS n", rows({"n": 0})), ("event = 'released'", rows())]
    d = _go("experience:gpu_wait:006ff733", db)
    assert "No other holder's release row on gpu1 covers part of the wait, so this card cannot say who held it." in d.plain
    assert not any(f.name.startswith("release rows in the wait that name no usable card") for f in d.facts)


def test_a_failed_holder_read_is_a_gap_not_a_claim_about_holders():
    db = gpu_db()
    db.rules[-1:] = [("count(*) AS n", rows({"n": 0})), ("event = 'released'", denied("gpu_pool_events"))]
    d = _go("experience:gpu_wait:006ff733", db)
    assert "cannot say who held it" not in d.plain
    assert any("gpu_pool_events" in g for g in d.gaps)


def test_unnamed_count_shows_beside_named_holders_and_one_row_is_singular():
    db = gpu_db()
    db.rules.insert(-1, ("count(*) AS n", rows({"n": 1})))
    d = _go("experience:gpu_wait:006ff733", db)
    assert any(h.label.startswith("http:anthropic (system) held it") for h in d.trail if h.relation == "held the card")
    assert any(f.name == "release rows in the wait that name no usable card" and f.value == "1" for f in d.facts)
    assert "cannot say who held it" not in d.plain


def test_only_the_waiting_holders_own_release_still_says_the_card_cannot_tell():
    db = gpu_db()
    db.rules[-1:] = [("count(*) AS n", rows({"n": 1})), ("event = 'released'", rows(
        {"lease_id": "own", "holder": GPU_ROW["holder"], "priority": "background", "t": GPU_EVENT["at"], "held_ms": 60000.0}))]
    d = _go("experience:gpu_wait:006ff733", db)
    assert ("No other holder's release row on gpu1 covers part of the wait, so this card cannot say who held it; "
            "1 release row in the wait names no usable card, and one of them may have.") in d.plain


def test_a_wait_row_with_no_cards_says_so_and_reads_no_role_holders():
    # No live grant has this shape (every role has a card); if one appears the card says it, never infers by role.
    db = gpu_db()
    db.rules[2] = ("FROM public.gpu_pool_events WHERE \"event_id\"", rows({**GPU_ROW, "cards": []}))
    d = _go("experience:gpu_wait:006ff733", db)
    assert "This wait row names no usable card, so this card cannot say who held the GPU." in d.plain
    assert not any("event = 'released'" in q for q in db.sql)
    assert not [h for h in d.trail if h.relation == "held the card"]


def test_a_wait_under_one_second_is_still_read():
    # gpu_wait cards start at 500 ms; a short wait names its holders or says it cannot, never stays silent.
    short = {**GPU_EVENT, "payload_json": {**GPU_EVENT["payload_json"], "waited_ms": 600.0}}
    db = gpu_db()
    db.rules[0] = ("FROM orion_scope.temporal_self_event WHERE event_id = :id", rows(short))
    db.rules[2] = ("FROM public.gpu_pool_events WHERE \"event_id\"", rows({**GPU_ROW, "waited_ms": 600.0}))
    db.rules[-1:] = [("count(*) AS n", rows({"n": 0})), ("event = 'released'", rows())]
    d = _go("experience:gpu_wait:006ff733", db)
    assert "No other holder's release row on gpu1 covers part of the wait, so this card cannot say who held it." in d.plain


def test_the_unplaced_predicate_counts_every_shape_with_no_card_name():
    from orion.sky_trail.hops import _UNPLACED_CARDS
    for shape in ("IS NULL", "jsonb_typeof(cards::jsonb) <> 'array'", "jsonb_array_length(cards::jsonb) = 0",
                  "NOT EXISTS (SELECT 1 FROM pg_catalog.jsonb_array_elements(cards::jsonb) AS e WHERE jsonb_typeof(e) = 'string')"):
        assert shape in _UNPLACED_CARDS


def test_a_wait_with_no_time_is_a_gap_not_a_1970_window():
    db = gpu_db()
    db.rules[0] = ("FROM orion_scope.temporal_self_event WHERE event_id = :id", rows({**GPU_EVENT, "at": None}))
    d = _go("experience:gpu_wait:006ff733", db)
    assert "the wait has no time, so its window is unknown and no holder was read" in d.gaps
    assert "cannot say who held it" not in d.plain
    assert not any("event = 'released'" in q for q in db.sql)


def _wait_db(released, granted=0, swaps=0):
    return FakeDb([
        ("FROM orion_scope.temporal_self_event WHERE event_id = :id", rows(GPU_EVENT)),
        pk("event_id"),
        ("FROM public.gpu_pool_events WHERE \"event_id\"", rows(GPU_ROW)),
        ("count(*) FROM orion_scope.temporal_self_event WHERE correlation_id", rows({"n": 0})),
        ("FROM orion_scope.cockpit_turn_sighting", rows({"m": 0})),
        ("FROM public.durable_run_workflow", rows({"workflow": "reading.turn", "terminal": "completed"})),
        ("FROM public.reading_durable_turn", rows({"request_json": {}})),
        ("event = 'granted' AND", rows({"n": granted})),
        ("'swap_started', 'swapped'", rows({"n": swaps})),
        ("count(*) AS n FROM public.gpu_pool_events WHERE event = 'released'", rows({"n": 0})),
        ("event = 'released'", rows(*released)),
    ])


def test_a_lease_released_after_the_wait_still_names_the_holder():
    """Orion r3 on #4240: a lease granted before the wait and released after it held the card the whole time."""
    from orion.sky_trail import hops
    assert "generated_at > to_timestamp(:start)" in hops._OVERLAPS_WAIT
    assert "generated_at - coalesce(held_ms, 0) * interval '1 millisecond' < to_timestamp(:end)" in hops._OVERLAPS_WAIT
    end = GPU_EVENT["at"]
    d = _go("experience:gpu_wait:006ff733", _wait_db([
        {"holder": "cortex-exec", "priority": "system", "t": end + 600, "held_ms": 1_400_000.0}]))
    assert any(h.label.startswith("cortex-exec (system) held it 11 min 10 s") for h in d.trail if h.relation == "held the card")


def test_a_very_long_hold_is_kept_but_flagged():
    end = GPU_EVENT["at"]
    d = _go("experience:gpu_wait:006ff733", _wait_db([
        {"holder": "stuck", "priority": "background", "t": end, "held_ms": 20_000_000.0}]))
    assert [h for h in d.trail if h.relation == "held the card"]
    assert any("claim a hold over 9600 s" in g and "#4239" in g for g in d.gaps)


def test_a_lease_of_the_same_service_is_a_holder_and_the_waiting_lease_is_not():
    end = GPU_EVENT["at"]
    ev_row = {**GPU_ROW, "lease_id": "L-wait"}
    db = _wait_db([{"lease_id": "L-wait", "holder": GPU_ROW["holder"], "priority": "background", "t": end,
                    "held_ms": 1000.0},
                   {"lease_id": "L-other", "holder": GPU_ROW["holder"], "priority": "background", "t": end,
                    "held_ms": 60000.0}])
    db.rules.insert(0, ("FROM public.gpu_pool_events WHERE \"event_id\"", rows(ev_row)))
    d = _go("experience:gpu_wait:006ff733", db)
    held = [h for h in d.trail if h.relation == "held the card"]
    assert len(held) == 1 and "held it 1 min of the wait" in held[0].label


def test_a_failed_grant_read_claims_no_absence():
    db = _wait_db([], granted=0)
    db.rules.insert(0, ("event = 'granted' AND", denied("gpu_pool_events")))
    d = _go("experience:gpu_wait:006ff733", db)
    assert not any("No other lease was granted" in p for p in d.plain)


def test_an_empty_read_says_whether_a_grant_shows_the_card_was_taken():
    d = _go("experience:gpu_wait:006ff733", _wait_db([], granted=2))
    assert ("2 other leases were granted gpu1 during the wait, so the card was taken; no release row this card "
            "could count covers the wait (the lease may still be held).") in d.plain
    d = _go("experience:gpu_wait:006ff733", _wait_db([], granted=0))
    assert "No other lease was granted gpu1 during the wait either." in d.plain


def test_the_long_hold_line_is_the_background_cap_plus_the_recall_grace():
    from orion.gpu_pool.config import load_pool_config
    from orion.sky_trail import hops
    d = load_pool_config().defaults
    assert hops.LONG_HOLD_S == d.background_max_hold_sec + d.hold_clawback_grace_sec


def test_an_empty_wait_during_a_model_swap_says_the_model_was_loading():
    d = _go("experience:gpu_wait:006ff733", _wait_db([], granted=0, swaps=2))
    assert ("gpu1 was swapping models during the wait, so the wait was the model loading, not another lease "
            "holding the card.") in d.plain
    d = _go("experience:gpu_wait:006ff733", _wait_db([], granted=0, swaps=0))
    assert not any("swapping models" in p for p in d.plain)


def _metacog(row, **ev):
    return {**GPU_EVENT, "event_id": "metacog_observation:m1", "source_kind": "metacog_observation", "correlation_id": None,
            "source_table": "orion_metacog", "source_ref": "m1", "verdict": "critical", "payload_json": {}, **ev}, row


def test_a_red_metacog_card_gives_the_trigger_and_the_sentence_about_it():
    ev, row = _metacog({"id": "m1", "trigger_reason": "transport:timeouts=6", "summary": "Six lease timeouts."})
    db = FakeDb([("WHERE event_id = :id", rows(ev)), pk("id"), ("FROM public.orion_metacog", rows(row))])
    assert _go("experience:metacog_observation:m1", db).status.detail == "transport:timeouts=6. Six lease timeouts."


def test_a_bare_number_is_never_the_reason():
    # live 12-24: grammar_acts.error (a prediction error, -0.945) was shown as why an intention was not carried
    ev, _ = _metacog(None, event_id="intention_close:a1", source_kind="intention_close", source_table="grammar_acts",
                     source_ref="a1", verdict="not_produced")
    db = FakeDb([("WHERE event_id = :id", rows(ev)), pk("act_id"),
                 ("FROM orion_scope.grammar_acts", rows({"act_id": "a1", "error": -0.945, "outcome_note": "unclear: 0 of 3 read"}))])
    assert _go("experience:intention_close:a1", db).status.detail == "unclear: 0 of 3 read"


def test_a_faculty_change_shows_its_reasons_from_the_payload():
    ev, _ = _metacog(None, event_id="faculty_status_changed:f1", source_kind="faculty_status_changed",
                     source_table="self_monitor", source_ref="f1", verdict="unreliable",
                     payload_json={"reasons": ["works 22%", "31 tries"]})
    d = _go("experience:faculty_status_changed:f1", FakeDb([("WHERE event_id = :id", rows(ev))]))
    assert d.status.detail == "works 22%; 31 tries" and not any("no reason text" in g for g in d.gaps)


def test_a_claim_that_did_not_hold_says_what_was_expected():
    def card(**row):
        ev, _ = _metacog(None, event_id="action_outcome:7", source_kind="action_outcome",
                         source_table="substrate_action_outcomes", source_ref="7", verdict="claim_upheld=false")
        full = {"id": 7, "signal_id": "juniper_replied", "target_id": "hub.chat_reply", "predicted_delta": 0.61, **row}
        return _go("experience:action_outcome:7", FakeDb([("WHERE event_id = :id", rows(ev)), pk("id", "bigint"),
                   ("FROM orion_scope.substrate_action_outcomes", rows(full))])).status.detail
    assert card(dispatch_kind="act:say") == ("Expected juniper_replied on hub.chat_reply; it did not happen. "
                                             "The act ledger had given it a 61% chance.")
    # live 159965: heat was meant to fall and rose; "it did not happen" would read as if Orion wanted the heat
    heat = {"dispatch_kind": "self_regulate", "signal_id": "heat", "target_id": "gpu", "direction": "decrease"}
    assert card(**heat, baseline=0.541, observed_after=0.565) == "Expected heat on gpu to go down; it went from 0.541 to 0.565."
    assert card(**heat) == "Expected heat on gpu to go down; it did not."


def test_a_refused_question_says_why_it_was_refused_not_why_it_was_asked():
    ev, _ = _metacog(None, event_id="reverie_question:q1", source_kind="reverie_question", source_table="reverie_question",
                     source_ref="q1", verdict="refused")
    row = {"id": "q1", "why": "the dig showed x", "refused_reason": "too_long", "refused_detail": "274 chars"}
    db = FakeDb([("WHERE event_id = :id", rows(ev)), pk("id"), ("FROM public.reverie_question", rows(row))])
    assert _go("experience:reverie_question:q1", db).status.detail == "too_long: 274 chars"


def test_a_deferred_painting_finds_its_row_by_attempt_id():
    ev, _ = _metacog(None, event_id="visual_deferral:a1", source_kind="visual_deferral", source_ref="a1",
                     source_table="reverie_visual_attempt", verdict="abandoned")
    db = FakeDb([("WHERE event_id = :id", rows(ev)), pk("dispatch_id"),
                 ('FROM public.reverie_visual_attempt WHERE "attempt_id"', rows({"dispatch_id": "d", "attempt_id": "a1"}))])
    assert _go("experience:visual_deferral:a1", db).row.key == "attempt_id=a1"


def test_an_organ_whose_reason_could_not_be_read_says_so():
    db = _organ_db([_v(1, "critical")])
    db.rules = [(n, denied("orion_metacog")) if "orion_metacog" in n else (n, f) for n, f in db.rules]
    d = _go("organ:metacognition", db)
    assert "no read grant on orion_metacog" in d.status.detail and "no read grant on orion_metacog" in d.gaps


def _organ_db(verdict_rows):
    ev, row = _metacog({"id": "m1", "trigger_reason": "transport:timeouts=6"})
    return FakeDb([("verdict IS NOT NULL", rows(*verdict_rows)), ("WHERE event_id = :id", lambda p: [{**ev, "event_id": p["id"]}]),
                   pk("id"), ("FROM public.orion_metacog", rows(row)), ("count(*) AS n", rows({"n": 9}))])


def _v(i, verdict):
    return {"event_id": f"metacog_observation:{i}", "at": NOW - i, "source_kind": "metacog_observation", "verdict": verdict,
            "payload_json": {}}


def test_an_organ_that_flared_red_opens_with_what_broke_and_why():
    d = _go("organ:metacognition", _organ_db([*(_v(i, "degraded") for i in range(8)), _v(8, "critical")]))
    assert d.status.severity == "red" and "critical: " in d.status.detail and "transport:timeouts=6" in d.status.detail
    assert "1 broke (critical 1) and 8 went wrong (degraded 8)" in d.plain
    assert d.trail[0].relation == "broke" and d.trail[0].ref == "experience:metacog_observation:8"  # older, never hidden
    assert len([h for h in d.trail if h.relation == "went wrong"]) == 5


def test_an_organ_with_no_trouble_reads_normal():
    d = _go("organ:metacognition", _organ_db([_v(1, "resolved")]))
    assert d.status.severity == "normal" and d.status.detail is None


@pytest.mark.parametrize("n,words", [(20, "none of its 20 records in the last 12 h was judged"), (0, "recorded nothing")])
def test_an_organ_nobody_scored_is_not_called_calm(n, words):
    db = FakeDb([("verdict IS NOT NULL", rows()), ("count(*) AS n", rows({"n": n}))])
    status = _go("organ:metacognition", db).status
    assert status.severity == "unknown" and words in status.rule


def test_a_calm_organ_says_how_many_records_were_scored():
    assert "(1 of 9 records were judged)" in _go("organ:metacognition", _organ_db([_v(1, "resolved"), _v(2, "unknown")])).status.rule


def test_an_organ_whose_only_verdict_is_unknown_is_not_called_calm():
    status = _go("organ:metacognition", _organ_db([_v(1, "unknown")])).status
    assert status.severity == "unknown" and "none of its 9 records" in status.rule


def test_a_passed_line_with_odd_values_neither_crashes_nor_prints_none():
    from orion.sky_trail.verdicts import severity_of
    assert severity_of("crossed", {"name": ["shed"]}) is None
    ev = {**GPU_EVENT, "event_id": "prediction_surprise:p1", "source_kind": "prediction_surprise", "source_ref": "p1",
          "source_table": "prediction_exceedance", "verdict": "crossed", "correlation_id": None,
          "payload_json": {"name": "shed", "threshold": 34.0, "max_raw": None}}
    d = _go("experience:prediction_surprise:p1", FakeDb([("WHERE event_id = :id", rows(ev))]))
    assert d.status.severity == "amber" and not d.status.detail and any("no reason text" in g for g in d.gaps)


def test_a_capped_scan_that_found_nothing_is_not_called_calm(monkeypatch):
    import importlib
    monkeypatch.setattr(importlib.import_module("orion.sky_trail.resolve"), "TROUBLE_SCAN", 2)
    d = _go("organ:metacognition", _organ_db([_v(1, "resolved"), _v(2, "resolved")]))
    assert d.status.severity == "unknown" and "older ones were not checked" in d.status.rule


@pytest.mark.parametrize("name,severity", [("shed", "amber"), ("experiment_guard", "normal")])
def test_a_passed_heat_line_is_trouble_only_when_it_is_the_critical_one(name, severity):
    ev = {**GPU_EVENT, "event_id": "prediction_surprise:p1", "source_kind": "prediction_surprise", "source_ref": "p1",
          "source_table": "prediction_exceedance", "verdict": "crossed", "correlation_id": None,
          "payload_json": {"series_id": "athena.cabinet_temp_c", "name": name, "threshold": 34.0, "max_raw": 35.08, "probability": 0.03}}
    status = _go("experience:prediction_surprise:p1", FakeDb([("WHERE event_id = :id", rows(ev))])).status
    assert status.severity == severity
    if severity == "amber":
        assert "reached 35.08, at or over its shed line of 34.0. The forecast had given that 3%." in status.detail


def test_a_slow_link_says_how_slow():
    graph = {"services": [], "links": [{"a": "a", "b": "b", "n": 9, "last": NOW, "slow": True, "z": 6.46, "usual_sec": 0.4}]}
    d = resolve("link:a->b", FakeDb([]), organ_of=ORGAN_OF, organs=ORGANS, graph=lambda: graph, now=NOW)
    assert "6.5 times its normal spread" in d.status.detail and "running average is 400 ms" in d.status.detail
    assert "Only 9 hops are counted" in d.status.detail
    graph["links"][0]["n"] = 400
    d = resolve("link:a->b", FakeDb([]), organ_of=ORGAN_OF, organs=ORGANS, graph=lambda: graph, now=NOW)
    assert "rough guess" not in d.status.detail


def test_a_service_is_red_only_when_it_just_went_silent():
    def status(age):
        graph = {"services": [{"id": "dream", "n": 5, "last": NOW - age}, {"id": "hub", "n": 5, "last": NOW}], "links": []}
        return resolve("service:dream", FakeDb([]), organ_of=ORGAN_OF, organs=ORGANS, graph=lambda: graph, now=NOW).status
    assert status(3610).severity == "red" and "No message stored for 1 h 0 min" in status(3610).detail
    # a colourless reader (dig sky) must not read "normal" beside a two-hour silence
    assert status(7200).severity == "unknown" and "No message stored for 2 h 0 min" in status(7200).detail
    assert status(60).detail is None


def test_a_stopped_graph_recorder_never_calls_a_service_silent():
    def status(others):
        graph = {"services": [{"id": "dream", "n": 5, "last": NOW - 3610}, {"id": "hub", "n": 5, "last": NOW - others}], "links": []}
        return resolve("service:dream", FakeDb([]), organ_of=ORGAN_OF, organs=ORGANS, graph=lambda: graph, now=NOW).status
    assert status(10).severity == "red"
    assert status(3600).severity == "unknown" and "stopped recording" in status(3600).rule


def test_an_organ_with_an_unsorted_verdict_is_not_called_calm():
    d = _go("organ:metacognition", _organ_db([_v(1, "resolved"), _v(2, "exploded")]))
    assert d.status.severity == "unknown" and "1 verdicts are unsorted" in d.status.rule
    assert any("exploded 1" in g for g in d.gaps)


def test_an_organs_count_says_records_and_names_the_shared_cause():
    evs = [{**_v(i, "critical"), "source_table": "orion_metacog", "source_ref": f"m{i}", "correlation_id": "c1"} for i in range(3)]
    db = _organ_db(evs)
    db.rules.insert(0, ("trigger_reason AS reason", rows({"reason": "transport:rpc_timeout", "n": 3})))
    d = _go("organ:metacognition", db)
    assert "These are records, not separate failures. They come from 1 piece of work." in d.plain
    assert "The most common reason, 3 times: transport:rpc_timeout." in d.plain


def test_an_organ_line_for_a_kind_with_no_table_does_not_say_no_reason_was_stored():
    ev, _ = _metacog(None, source_kind="faculty_status_changed", source_table="self_monitor", source_ref="f1", verdict="broken")
    db = FakeDb([("verdict IS NOT NULL", rows({**_v(1, "broken"), "source_kind": "faculty_status_changed"})),
                 ("WHERE event_id = :id", lambda p: [{**ev, "event_id": p["id"]}]), ("count(*) AS n", rows({"n": 1}))])
    d = _go("organ:metacognition", db)
    assert "self_monitor is not a stored table" in d.status.detail and "no reason stored" not in d.status.detail


def test_an_arm_key_is_hidden_in_any_table_at_any_depth():
    from orion.sky_trail.blind import scrub
    out, hidden = scrub("a_table_nobody_listed", {"a": 1, "j": {"x": [{"arm": "holdback", "y": 2}]}, "arm": None})
    assert out == {"a": 1, "j": {"x": [{"y": 2}]}} and hidden == ["arm"]
    assert scrub("t", {"arm": "self_inquiry"}) == ({"arm": "self_inquiry"}, [])


def test_a_source_that_is_no_table_is_not_called_a_missing_grant():
    ev, _ = _metacog(None, event_id="faculty_status_changed:f1", source_kind="faculty_status_changed",
                     source_table="self_monitor", source_ref="f1", verdict="broken", payload_json={"reasons": ["11/16 failed"]})
    d = _go("experience:faculty_status_changed:f1", FakeDb([("WHERE event_id = :id", rows(ev))]))
    assert any("not a stored table" in g for g in d.gaps) and not any("no read grant" in g for g in d.gaps)


@pytest.mark.parametrize("back", [None, "2026-12-31T13:00:00+00:00"])
def test_words_orion_took_back_are_nowhere_in_the_dossier(back):
    said = "a door left open"
    ev = {**GPU_EVENT, "event_id": "feeling_noticed:tx1", "source_kind": "feeling_noticed", "source_table": "feeling", "source_ref": "tx1",
          "verdict": None, "label": "onset, words taken back" if back else f"onset: {said}",
          "payload_json": {"transition_id": "tx1", "words": said, **({"withdrawn_at": back} if back else {}),
                           "supersedes": [{"label": f"onset: {said}", "ingested_at": "x"}]}}
    d = _go("experience:feeling_noticed:tx1", FakeDb([("WHERE event_id = :id", rows(ev)), pk("event_id")]))
    assert (said in d.model_dump_json()) is (back is None)
    assert any("took their words back" in g for g in d.gaps) is (back is not None)


def test_words_taken_back_stay_out_of_the_dossier_after_orion_said_something_else():
    ev = {**GPU_EVENT, "event_id": "feeling_noticed:tx1", "source_kind": "feeling_noticed", "source_table": "feeling", "source_ref": "tx1",
          "verdict": None, "label": "onset: a lamp", "payload_json": {"transition_id": "tx1", "words": "a lamp", "supersedes": [
              {"label": "onset: a door left open", "ingested_at": "x"}, {"label": "onset, words taken back", "ingested_at": "y"}]}}
    said = _go("experience:feeling_noticed:tx1", FakeDb([("WHERE event_id = :id", rows(ev)), pk("event_id")])).model_dump_json()
    assert "a lamp" in said and "a door left open" not in said
