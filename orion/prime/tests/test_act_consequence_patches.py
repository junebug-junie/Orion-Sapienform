"""Act-consequence Patches 3 and 4, shipped behind one switch that defaults OFF.

Issue #4631 (Patch 3): Prime's frame names who used each act kind; hunger can wake on a
week-over-week used-rate drop; the output_used hold stays while the switch is off.
Issue #4632 (Patch 4): self-inquiry can seed from the day's top-surprise action_outcome;
now ranking of action_outcome stays age-order while the switch is off; the roundup watches
say->juniper_replied and ask->juniper_answered.

The switch is ``ACT_CONSEQUENCE_READERS_LIVE`` in ``orion/act_consequence.py``. Going live is
flipping that one constant, the way ``STREET_RHYTHM_SHADOW`` works.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from orion.act_consequence import (
    ACT_CONSEQUENCE_READERS_LIVE,
    CITING_BY_ACTOR_SQL,
    USE_DROP_CLOSES_SQL,
    action_outcome_seed,
    citing_organ_gate,
    citing_organs_by_actor,
    citing_sql_params,
    families_from_faculties,
    goodhart_roundup_line,
    magnitude_rule_for,
    now_pin_cap,
    track_record_line,
    use_drop_needs,
    use_drop_rows_from_closes,
)
from orion.curiosity.self_question_pool import SelfQuestion, pick_question
from orion.dig import organs
from orion.grammar.output_used_families import load_output_used_actors
from orion.integration.organs import load_organs
from orion.prime import hunger as hg
from orion.prime.state import PrimeStateV1
from orion.prime.thought import FrameInputs, build_frame, shown_experience_ids, system_prompt
from orion.temporal_self.now import parse_organs

T = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]


def test_the_switch_defaults_off():
    assert ACT_CONSEQUENCE_READERS_LIVE is False


def test_off_path_prime_frame_has_no_act_track_record_line():
    frame = build_frame(PrimeStateV1(), FrameInputs(now=T, attention_schema="attention: quiet"))
    assert "HOW MY ACTS HAVE GONE" not in frame
    assert "attention: quiet" in frame


def test_on_path_prime_frame_shows_readers_named_never_a_bare_rate():
    line = track_record_line(
        families=[{
            "actor": "hub.world_pulse_read",
            "verb": "look",
            "p_hit": 0.04,
            "n": 461,
            "readers": {"reverie": 16},
        }],
        goal={"target": "world:chat", "hours": 2, "verdict": "completed", "open": False},
        live=True,
    )
    assert line is not None
    assert "reverie" in line
    assert "4%" in line or "0.04" in line
    assert "n 461" in line or "n=461" in line
    assert "world:chat" in line
    # Danger 3: never a bare rate. The readers are named on the same line as the number.
    assert "used" in line.lower() or "reader" in line.lower()
    frame = build_frame(
        PrimeStateV1(),
        FrameInputs(now=T, attention_schema="attention: quiet", act_track_record=line),
    )
    assert "HOW MY ACTS HAVE GONE" in frame
    # The track-record line sits after the attention-schema line (spec Patch 3).
    assert frame.index("attention: quiet") < frame.index("HOW MY ACTS HAVE GONE")
    assert "reverie" in frame


def test_off_path_track_record_line_is_absent_even_with_data():
    assert track_record_line(
        families=[{"actor": "hub.world_pulse_read", "verb": "look", "p_hit": 0.04, "n": 461,
                   "readers": {"reverie": 16}}],
        goal=None,
        live=False,
    ) is None


def test_off_path_hunger_still_holds_output_used_acts():
    used = {"dispatch_kind": "act:look", "target_id": "hub.retro_watch", "signal_id": "output_used"}
    assert hg.is_held_output_used_act("action_outcome", used) is True
    # Even with a citing-organ mix that would pass the gate, the hold stays while the switch is off.
    assert hg.is_held_output_used_act(
        "action_outcome", used,
        citing={"reverie": 10, "curiosity": 8, "dream": 7},
    ) is True


def test_on_path_hunger_hold_lifts_only_when_citing_organ_gate_passes():
    used = {"dispatch_kind": "act:look", "target_id": "hub.retro_watch", "signal_id": "output_used"}
    # Today: one reader. Gate fails. Hold stays even with the switch on.
    assert citing_organ_gate({"reverie": 16}) is False
    assert hg.is_held_output_used_act(
        "action_outcome", used, citing={"reverie": 16}, live=True,
    ) is True
    # Three organs, none above 70%.
    mix = {"reverie": 10, "curiosity": 8, "dream": 7}
    assert citing_organ_gate(mix) is True
    assert hg.is_held_output_used_act(
        "action_outcome", used, citing=mix, live=True,
    ) is False
    # Three organs, one above 70%.
    dominated = {"reverie": 80, "curiosity": 10, "dream": 10}
    assert citing_organ_gate(dominated) is False
    assert hg.is_held_output_used_act(
        "action_outcome", used, citing=dominated, live=True,
    ) is True


def test_off_path_use_drop_need_is_absent():
    needs = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 4}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 40}},
    }], live=False)
    assert needs == []
    computed = hg.compute_needs(PrimeStateV1(), T, {"surprises": [], "use_drops": [{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 4}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 40}},
    }]})
    assert all("painting" not in n.content for n in computed)


def test_on_path_use_drop_need_names_the_reader_that_stopped():
    needs = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 2, "curiosity": 2}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 30, "curiosity": 10}},
        "citing": {"reverie": 10, "curiosity": 8, "dream": 7},
    }], live=True)
    assert needs, "a 40% -> 4% drop at n=100 must pass p < 0.05"
    content = needs[0][2]
    assert "reverie" in content
    assert "painting" in content
    computed = hg.compute_needs(
        PrimeStateV1(), T,
        {"surprises": [], "use_drops": [{
            "actor": "thought.painting",
            "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 2, "curiosity": 2}},
            "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 30, "curiosity": 10}},
            "citing": {"reverie": 10, "curiosity": 8, "dream": 7},
        }]},
        readers_live=True,
    )
    assert any("reverie" in n.content and "painting" in n.content for n in computed)


def test_on_path_use_drop_does_not_fire_on_noise():
    needs = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 38, "by_reader": {"reverie": 20, "curiosity": 18}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 22, "curiosity": 18}},
        "citing": {"reverie": 10, "curiosity": 8, "dream": 7},
    }], live=True)
    assert needs == []


def test_on_path_use_drop_still_requires_the_citing_organ_gate():
    needs = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 4}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 40}},
        "citing": {"reverie": 16},
    }], live=True)
    assert needs == []


def _pool_q(qid="lived.alive"):
    return SelfQuestion(question_id=qid, text="Am I alive?", family="lived", pinned=False,
                        minted_by="juniper", status="open", ask_count=0, last_asked_at=None)


def test_off_path_self_inquiry_seed_is_unchanged():
    seed = action_outcome_seed({
        "event_id": "action_outcome:9",
        "label": "act outcome thought.painting (act:make)",
        "surprise_nats": 4.2,
        "payload": {"target_id": "thought.painting", "dispatch_kind": "act:make",
                    "signal_id": "output_used"},
        "claim_upheld": False,
    }, live=False)
    assert seed is None
    pool = [_pool_q()]
    picked = pick_question(pool=pool, recent_families=[], now=T)
    assert picked.question_id == "lived.alive"


def test_on_path_self_inquiry_can_seed_from_top_surprise_action_outcome():
    seed = action_outcome_seed({
        "event_id": "action_outcome:9",
        "label": "act outcome thought.painting (act:make)",
        "surprise_nats": 4.2,
        "payload": {"target_id": "thought.painting", "dispatch_kind": "act:make",
                    "signal_id": "output_used"},
        "claim_upheld": False,
    }, live=True)
    assert seed is not None
    assert "used" in seed.text.lower() or "nobody" in seed.text.lower()
    assert "why" in seed.text.lower()
    other = action_outcome_seed({
        "event_id": "action_outcome:10",
        "payload": {"target_id": "hub.chat", "signal_id": "juniper_replied"},
        "claim_upheld": False,
    }, live=True)
    assert other is None
    # The seed is a real candidate: door=None so a code-written Orion question can be asked.
    picked = pick_question(pool=[seed], recent_families=[], now=T)
    assert picked.question_id == seed.question_id
    assert seed.door is None
    # Beside another lived question it stays in the pool; it does not take the sitting.
    pool = [_pool_q(), seed]
    picked = pick_question(pool=pool, recent_families=[], now=T)
    assert picked.question_id in {"lived.alive", seed.question_id}


def test_off_path_now_ranking_leaves_action_outcome_without_magnitude():
    organs_doc = yaml.safe_load((REPO / "config/integration/organs.yaml").read_text())
    pred = organs_doc["organs"]["prediction"]
    assert pred["salience_magnitude"].get("action_outcome") == "surprise_nats"
    reg = parse_organs(organs_doc)
    assert "action_outcome" not in reg.magnitude_rule
    assert magnitude_rule_for("action_outcome", "surprise_nats", live=False) is None
    live_reg = load_organs()
    assert "action_outcome" not in live_reg.magnitude_rule


def test_on_path_now_ranking_uses_action_outcome_surprise(monkeypatch):
    import orion.act_consequence as ac
    monkeypatch.setattr(ac, "ACT_CONSEQUENCE_READERS_LIVE", True)
    organs_doc = yaml.safe_load((REPO / "config/integration/organs.yaml").read_text())
    # parse_organs reads the switch; re-parse after the flip.
    reg = parse_organs(organs_doc)
    assert reg.magnitude_rule.get("action_outcome") == "surprise_nats"
    assert magnitude_rule_for("action_outcome", "surprise_nats", live=True) == "surprise_nats"


def test_off_path_roundup_queries_are_unchanged():
    qs = organs.queries(datetime(2026, 11, 15).date())
    assert "goodhart" not in qs


def test_off_path_roundup_has_no_goodhart_line():
    rows = {
        "kinds": [], "uses": [], "cites_made": [], "reads": [], "top": [], "history": [],
        "acts": [], "prime_wakes": [], "cited": [], "notify": [], "notify_titles": [],
        "goodhart": [{"pair": "say_juniper_replied", "recent_n": 100, "recent_hit": 20,
                      "prior_n": 100, "prior_hit": 62, "cite_recent": 0.4, "cite_prior": 0.1}],
    }
    r = organs.build(datetime(2026, 11, 15).date(), rows, load_organs())
    assert not any("juniper_replied" in line and "cite" in line for line in r.lines)
    assert goodhart_roundup_line(rows["goodhart"], live=False) is None


def test_on_path_roundup_watches_say_and_ask_against_cite_rate():
    rows_in = [
        {"pair": "say_juniper_replied", "recent_n": 110, "recent_hit": 30,
         "prior_n": 110, "prior_hit": 68, "cite_recent": 0.40, "cite_prior": 0.10},
        {"pair": "ask_juniper_answered", "recent_n": 74, "recent_hit": 59,
         "prior_n": 74, "prior_hit": 59, "cite_recent": 0.40, "cite_prior": 0.10},
    ]
    line = goodhart_roundup_line(rows_in, live=True)
    assert line is not None
    assert "juniper_replied" in line
    assert "juniper_answered" in line
    # The line rule: a count, a quote, or a ref.
    organs.check_lines([line])


def test_on_path_roundup_queries_include_goodhart(monkeypatch):
    import orion.act_consequence as ac
    monkeypatch.setattr(ac, "ACT_CONSEQUENCE_READERS_LIVE", True)
    qs = organs.queries(datetime(2026, 11, 15).date())
    assert "goodhart" in qs
    assert "juniper_replied" in qs["goodhart"]
    assert "juniper_answered" in qs["goodhart"]


def test_on_path_surprise_need_does_not_say_nobody_used_an_output_used_act(monkeypatch):
    import orion.act_consequence as ac
    monkeypatch.setattr(ac, "ACT_CONSEQUENCE_READERS_LIVE", True)
    hit = hg.surprise_needs({"surprises": [{
        "organ": "prediction", "label": "look", "source_kind": "action_outcome",
        "surprise_nats": 4.0, "event_id": "e1", "signal_id": "output_used",
        "verdict": "claim_upheld=true",
    }]})
    assert "this output was used" in hit[0][2]
    assert "nobody has used it yet" not in hit[0][2]
    miss = hg.surprise_needs({"surprises": [{
        "organ": "prediction", "label": "look", "source_kind": "action_outcome",
        "surprise_nats": 4.0, "event_id": "e2", "signal_id": "output_used",
        "verdict": "claim_upheld=false",
    }]})
    assert "this output was not used" in miss[0][2]
    assert "this output was used" not in miss[0][2]


def test_citing_sql_joins_the_acts_own_organ_experience_not_the_grade_row():
    """Review Critical: a use is a cite of the act's own-organ experience, not of the action_outcome row."""
    for sql in (CITING_BY_ACTOR_SQL, USE_DROP_CLOSES_SQL):
        assert "e.correlation_id = a.correlation_id" in sql
        assert "e.source_kind = k.kind" in sql
        assert "source_kind = 'action_outcome'" not in sql
        assert "%(kind_actors)s" in sql
        assert "%(kinds)s" in sql
        assert "output_used" in sql
    params = citing_sql_params(load_organs(), lo=T, as_of=T)
    assert params["kind_actors"] and params["kinds"]
    assert "thought.painting" in params["actors"]
    store = (REPO / "services/orion-durable-runs/app/temporal_self_store.py").read_text()
    mind = (REPO / "services/orion-mind/app/prime_loop.py").read_text()
    assert "citing_sql_params" in store
    assert "citing_sql_params" in mind


def test_mind_registry_and_role_sql_grant_the_track_record_reads():
    reads = yaml.safe_load((REPO / "config/integration/postgres_table_writers.yaml").read_text())
    mind = reads["services"]["orion-mind"]["reads"]
    for table in ("public.experience_use", "public.field_goal_episode", "public.act_downstream_use"):
        assert table in mind
    role = (REPO / "scripts/sql/2026-12-11_create_role_orion_mind.sql").read_text()
    assert "GRANT SELECT ON public.experience_use TO orion_mind;" in role
    assert "GRANT SELECT ON public.field_goal_episode TO orion_mind;" in role
    assert "GRANT SELECT ON public.act_downstream_use TO orion_mind;" in role


def test_off_path_cite_prompt_is_unchanged():
    assert system_prompt(None) == system_prompt(None, act_track=False)
    assert "HOW MY ACTS HAVE GONE" not in system_prompt(None)
    frame = FrameInputs(now=T)
    assert shown_experience_ids(frame) is None


def test_on_path_track_record_ids_are_citable():
    prompt = system_prompt(None, act_track=True)
    assert "HOW MY ACTS HAVE GONE" in prompt
    assert "experience" in prompt
    ids = shown_experience_ids(FrameInputs(
        now=T, act_track_record="thought.painting 4% (n 10); reverie used it 2.",
        act_track_ids=["action_outcome:9"],
    ))
    assert ids == ["action_outcome:9"]


def test_families_prefer_switched_output_used_actors():
    faculties = {
        "act.hub.world_pulse_read.look": {"reliability": 0.9, "n_graded": 1000},
        "act.thought.painting.make": {"reliability": 0.1, "n_graded": 10},
    }
    rows = families_from_faculties(
        faculties, {}, limit=1, prefer_actors=sorted(load_output_used_actors()),
    )
    assert rows[0]["actor"] == "thought.painting"


def test_families_keep_only_act_faculties():
    faculties = {
        "act.thought.painting.make": {"reliability": 0.1, "n_graded": 10},
        "turn.self.steps": {"reliability": 0.9, "n_graded": 1657},
        "juniper.reachable": {"reliability": 0.8, "n_graded": 400},
    }
    rows = families_from_faculties(faculties, {}, limit=6)
    assert [r["actor"] for r in rows] == ["thought.painting"]


def test_use_drop_counts_each_act_once_per_reader():
    closed = T
    rows = [
        {"actor": "thought.painting", "act_id": "a1", "closed_at": closed,
         "outcome_value": 1.0, "citing_organ": "reverie"},
        {"actor": "thought.painting", "act_id": "a1", "closed_at": closed,
         "outcome_value": 1.0, "citing_organ": "reverie"},
        {"actor": "thought.painting", "act_id": "a1", "closed_at": closed,
         "outcome_value": 1.0, "citing_organ": "curiosity"},
    ]
    out = use_drop_rows_from_closes(rows, as_of=T + timedelta(hours=1), citing={})
    assert len(out) == 1
    assert out[0]["this_week"]["n"] == 1
    assert out[0]["this_week"]["used"] == 1
    assert out[0]["this_week"]["by_reader"] == {"reverie": 1, "curiosity": 1}


def test_relief_store_keeps_the_output_used_hold_even_if_the_switch_flips():
    text = (REPO / "services/orion-durable-runs/app/relief_store.py").read_text()
    assert "ACT_CONSEQUENCE_READERS_LIVE" not in text
    assert "HUNGER_COUNTS_SQL_RELIEF" in text
    from orion.prime.hunger import HUNGER_COUNTS_SQL_RELIEF
    assert "signal_id', '') = 'output_used'" in HUNGER_COUNTS_SQL_RELIEF
    hunger = (REPO / "orion/prime/hunger.py").read_text()
    assert "HUNGER_COUNTS_SQL_RELIEF" in hunger
    assert "_HUNGER_HELD_OUTPUT_USED_SQL" in hunger


def test_chooser_does_not_read_the_output_used_posterior():
    text = (REPO / "orion/physiology/choice.py").read_text()
    assert "act_consequence" not in text
    assert "FacultyRecord" not in text
    assert "reliability" not in text


def test_use_drop_without_dominant_counts_acts_not_cites():
    needs = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 4, "curiosity": 4},
                      "used_acts": [["reverie", "curiosity"]] * 4},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 40, "curiosity": 40},
                      "used_acts": [["reverie", "curiosity"]] * 40},
        "citing": {"reverie": 10, "curiosity": 8, "dream": 7},
    }], live=True)
    assert needs, "a family drop must still fire when every used act had two readers"
    assert "stopped being used" in needs[0][2]


def test_top_surprise_sql_seeds_only_output_used_rows():
    from orion.act_consequence import TOP_SURPRISE_ACTION_OUTCOME_SQL
    assert "output_used" in TOP_SURPRISE_ACTION_OUTCOME_SQL


def test_drop_sql_includes_the_downstream_use_path():
    assert "act_downstream_use" in USE_DROP_CLOSES_SQL
    assert "first_use_at" in USE_DROP_CLOSES_SQL


def test_drop_sql_and_rows_skip_void_closes():
    assert "void:" in USE_DROP_CLOSES_SQL
    rows = [
        {"actor": "thought.painting", "act_id": "void1", "closed_at": T,
         "outcome_value": 0.0, "outcome_note": "void:unobservable no link path",
         "citing_organ": None},
        {"actor": "thought.painting", "act_id": "miss1", "closed_at": T,
         "outcome_value": 0.0, "outcome_note": "unused: output was observable",
         "citing_organ": None},
        {"actor": "thought.painting", "act_id": "hit1", "closed_at": T,
         "outcome_value": 1.0, "outcome_note": "used", "citing_organ": "reverie"},
    ]
    out = use_drop_rows_from_closes(rows, as_of=T + timedelta(hours=1), citing={})
    assert out[0]["this_week"]["n"] == 2
    assert out[0]["this_week"]["used"] == 1


def test_citing_organ_gate_counts_organs_not_downstream_sites():
    rows = [
        {"actor": "thought.painting", "citing_organ": "reverie", "n": 10, "path": "experience"},
        {"actor": "thought.painting", "citing_organ": "curiosity", "n": 8, "path": "experience"},
        {"actor": "thought.painting", "citing_organ": "journal", "n": 7, "path": "downstream"},
        {"actor": "thought.painting", "citing_organ": "day_letter", "n": 7, "path": "downstream"},
    ]
    organs = citing_organs_by_actor(rows)
    assert citing_organ_gate(organs.get("thought.painting")) is False
    mixed = citing_organs_by_actor([
        *rows,
        {"actor": "thought.painting", "citing_organ": "dream", "n": 7, "path": "experience"},
    ])
    assert citing_organ_gate(mixed.get("thought.painting")) is True
    assert "path" in CITING_BY_ACTOR_SQL


def test_off_path_now_pin_cap_stays_three():
    from orion.temporal_self.now import NOW_MAX_PINNED
    assert now_pin_cap() == NOW_MAX_PINNED
    assert now_pin_cap(live=False) == NOW_MAX_PINNED


def test_on_path_now_pin_cap_leaves_room_for_track_record_ids():
    from orion.temporal_self.now import NOW_MAX_PINNED
    assert now_pin_cap(live=True) > NOW_MAX_PINNED


def test_track_record_ids_are_pinned_into_the_now_read():
    text = (REPO / "services/orion-mind/app/prime_loop.py").read_text()
    start = text.index("async def _ask(")
    chunk = text[start:start + 2200]
    assert "_read_act_track_record" in chunk
    assert chunk.index("_read_act_track_record") < chunk.index("_read_now")
    now_fn = text[text.index("async def _read_now"):text.index("async def _read_now") + 1800]
    assert "_act_track_ids" in now_fn
    durable = (REPO / "services/orion-durable-runs/app/main.py").read_text()
    assert "now_pin_cap" in durable


def test_track_record_reads_the_published_view_without_resetting_the_act_gate():
    text = (REPO / "services/orion-mind/app/prime_loop.py").read_text()
    start = text.index("async def _read_act_track_record")
    chunk = text[start:start + 1800]
    assert "self.gate.begin" not in chunk
    assert "self.gate._read_view" in chunk


@pytest.mark.skipif(not __import__("os").getenv("ORION_ADMISSION_TEST_DSN"),
                    reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_citing_sql_counts_own_organ_cites_and_downstream_not_grade_row_or_seed():
    """Row proof for the grader join. Skips locally when no disposable DSN is set."""
    import os
    from uuid import uuid4

    import psycopg
    from psycopg.rows import dict_row

    from orion.act_consequence import citing_sql_params, readers_by_actor

    dsn = os.environ["ORION_ADMISSION_TEST_DSN"]
    schema = "act_cite_" + uuid4().hex[:10]
    as_of = T
    lo = T - timedelta(days=14)
    with psycopg.connect(dsn, autocommit=True, row_factory=dict_row) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        conn.execute(f'SET search_path TO "{schema}"')
        try:
            conn.execute("""
                CREATE TABLE grammar_acts (
                  act_id text primary key, actor text, verb text, signal_id text,
                  correlation_id text, opened_at timestamptz, created_at timestamptz,
                  closed_at timestamptz, outcome_value float, outcome_note text,
                  horizon_sec float, horizon_at timestamptz)
            """)
            conn.execute("""
                CREATE TABLE temporal_self_event (
                  event_id text primary key, correlation_id text, source_kind text, occurred_at timestamptz)
            """)
            conn.execute("""
                CREATE TABLE experience_use (
                  event_id text, citing_organ text, citing_ref text, cited_at timestamptz)
            """)
            conn.execute("""
                CREATE TABLE act_downstream_use (
                  act_id text, used boolean, first_use_at timestamptz, site text)
            """)
            opened = T - timedelta(hours=2)
            conn.execute(
                "INSERT INTO grammar_acts (act_id, actor, verb, signal_id, correlation_id, opened_at,"
                " created_at, closed_at, outcome_value, outcome_note, horizon_sec, horizon_at)"
                " VALUES ('a1','thought.painting','make','output_used','corr-1',"
                "%s,%s,%s,1.0,'used',86400,%s)",
                (opened, opened, T - timedelta(hours=1), opened + timedelta(hours=24)))
            # Own-organ experience of the act, cited by reverie: counts.
            conn.execute("INSERT INTO temporal_self_event VALUES ('paint:1','corr-1','visual_run',%s)",
                         (opened,))
            conn.execute("INSERT INTO experience_use VALUES ('paint:1','reverie','run:1',%s)",
                         (opened + timedelta(minutes=5),))
            # Cite of the action_outcome grade row: must not count.
            conn.execute("INSERT INTO temporal_self_event VALUES ('action_outcome:1','corr-1','action_outcome',%s)",
                         (opened,))
            conn.execute("INSERT INTO experience_use VALUES ('action_outcome:1','curiosity','run:2',%s)",
                         (opened + timedelta(minutes=6),))
            # Seed cite of the own-organ experience: must not count.
            conn.execute("INSERT INTO experience_use VALUES ('paint:1','dream','run:3|seed:x',%s)",
                         (opened + timedelta(minutes=7),))
            # Downstream use: counts.
            conn.execute("INSERT INTO act_downstream_use VALUES ('a1', true, %s, 'journal')",
                         (opened + timedelta(minutes=8),))
            params = citing_sql_params(load_organs(), lo=lo, as_of=as_of)
            rows = list(conn.execute(CITING_BY_ACTOR_SQL, params))
            by = readers_by_actor(rows)
            readers = by.get("thought.painting") or {}
            assert readers.get("reverie") == 1
            assert readers.get("journal") == 1
            assert "curiosity" not in readers
            assert "dream" not in readers
            closes = list(conn.execute(USE_DROP_CLOSES_SQL, params))
            organs = {r["citing_organ"] for r in closes if r.get("citing_organ")}
            assert "reverie" in organs
            assert "journal" in organs
            assert "curiosity" not in organs
        finally:
            conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
