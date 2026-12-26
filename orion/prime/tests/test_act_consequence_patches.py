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
    citing_gate_note,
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


def test_an_actor_whose_readers_are_never_counted_takes_no_place():
    faculties = {
        "act.hub.chat.say": {"reliability": 0.6, "n_graded": 1000},
        "act.thought.painting.make": {"reliability": 0.1, "n_graded": 10},
    }
    rows = families_from_faculties(faculties, {}, prefer_actors=sorted(load_output_used_actors()))
    assert [r["actor"] for r in rows] == ["thought.painting"]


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
    assert "were used less" in needs[0][2]
    assert "40% last week, 4% this week" in needs[0][2]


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


# The SQL itself runs on a real Postgres in services/orion-durable-runs/tests/test_act_consequence_sql_postgres.py,
# in the CI job that has a database.


def test_parametrized_sql_has_no_bare_percent_sign():
    """psycopg refuses a query with parameters and a bare percent sign. LIKE 'void:%' did that to the drop query, and
    with the switch on every hunger read would have failed."""
    import re

    from orion.act_consequence import TOP_SURPRISE_ACTION_OUTCOME_SQL, TRACK_EVENTS_SQL

    for sql in (CITING_BY_ACTOR_SQL, USE_DROP_CLOSES_SQL, TRACK_EVENTS_SQL, TOP_SURPRISE_ACTION_OUTCOME_SQL):
        assert "%" not in re.sub(r"%\(\w+\)s", "", sql)


def test_every_image_that_reads_the_registry_for_the_acts_carries_both_files():
    """orion-mind copied orion/ and not config/, so its track-record read would have failed on every thought."""
    for service in ("orion-mind", "orion-durable-runs", "orion-hub"):
        text = (REPO / "services" / service / "Dockerfile").read_text()
        for path in ("config/integration/organs.yaml", "config/grammar/output_used_families.yaml"):
            assert f"COPY {path} /app/{path}" in text, f"{service} must COPY {path}"


def test_the_track_record_read_needs_no_sqlalchemy():
    """orion-mind has no sqlalchemy. The first import of it here would leave the line unread on every thought."""
    import subprocess
    import sys

    code = ("import sys; sys.modules['sqlalchemy'] = None\n"
            "from orion.act_consequence import citing_sql_params\n"
            "from orion.grammar.output_used_families import load_output_used_actors\n"
            "from orion.integration.organs import load_organs\n"
            "assert citing_sql_params(load_organs(), lo=1, as_of=2)['kinds'] and load_output_used_actors()\n")
    done = subprocess.run([sys.executable, "-P", "-c", code], cwd=REPO, env={"PYTHONPATH": str(REPO)},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_a_rate_with_no_reader_named_is_not_shown():
    line = track_record_line(
        families=[{"actor": "hub.retro_watch", "verb": "look", "p_hit": 0.04, "n": 40, "readers": {}}], live=True)
    assert "4%" not in line
    assert "no reader named, rate not shown (n 40)" in line


def test_citing_gate_note_says_why_it_holds():
    assert citing_gate_note({}).startswith("held(organs=0/3")
    assert citing_gate_note({"reverie": 80, "curiosity": 10, "dream": 10}) == (
        "held(organs=3/3 max_share=0.80/0.70 cites=100)")
    assert citing_gate_note({"chat": 6, "metacognition": 5, "dream": 2, "curiosity": 1}).startswith("open(organs=4/3")


def test_goodhart_does_not_call_a_rise_when_a_window_has_no_graded_act():
    row = {"pair": "say_juniper_replied", "recent_n": 110, "recent_hit": 30, "prior_n": 110, "prior_hit": 68,
           "cite_recent": 0.4}
    for empty in (None, ""):
        line = goodhart_roundup_line([{**row, "cite_prior": empty}], live=True)
        assert "cite rate unread" in line and "(fell)" in line and "ALARM" not in line
    assert "ALARM" in goodhart_roundup_line([{**row, "cite_prior": 0.1}], live=True)


def test_on_path_seed_refuses_surprise_under_the_hunger_bar():
    """Hunger already refuses to score under ln 10. A seed below that bar is not a surprise."""
    low = action_outcome_seed({
        "event_id": "action_outcome:low",
        "surprise_nats": 0.188,
        "payload": {"target_id": "thought.painting", "signal_id": "output_used"},
        "claim_upheld": False,
    }, live=True)
    assert low is None
    missing = action_outcome_seed({
        "event_id": "action_outcome:none",
        "payload": {"target_id": "thought.painting", "signal_id": "output_used"},
        "claim_upheld": False,
    }, live=True)
    assert missing is None
    nan_seed = action_outcome_seed({
        "event_id": "action_outcome:nan",
        "surprise_nats": float("nan"),
        "payload": {"target_id": "thought.painting", "signal_id": "output_used"},
        "claim_upheld": False,
    }, live=True)
    assert nan_seed is None
    from orion.act_consequence import TOP_SURPRISE_ACTION_OUTCOME_SQL
    assert "ln(10)" in TOP_SURPRISE_ACTION_OUTCOME_SQL


def test_pooled_faculty_rate_is_not_shown_as_a_used_rate():
    """act.thought.painting.make pools every signal. The readers count output_used cites only."""
    rows = families_from_faculties(
        {"act.thought.painting.make": {"reliability": 0.172, "n_graded": 30}},
        {"thought.painting": {"reverie": 2}},
        prefer_actors=["thought.painting"],
    )
    assert rows[0]["pooled"] is True
    line = track_record_line(families=rows, live=True)
    assert line is not None
    assert "pooled across signals" in line
    assert "17%" in line
    assert "reverie used it 2" in line


def test_use_drop_drive_scales_with_the_drop_and_ref_keys_on_the_actor():
    mix = {"reverie": 10, "curiosity": 8, "dream": 7}
    large = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 2, "curiosity": 2}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 30, "curiosity": 10}},
        "citing": mix,
    }], live=True)
    small = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 26, "by_reader": {"reverie": 16, "curiosity": 10}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 30, "curiosity": 10}},
        "citing": mix,
    }], live=True)
    assert large and small
    assert large[0][1] > small[0][1]
    assert small[0][1] < 0.95
    assert large[0][3] == "use_drop:thought.painting"
    assert small[0][3] == "use_drop:thought.painting"
    assert large[0][6] == "use_drop:thought.painting"


def test_use_drop_damps_per_actor_and_rearms_only_after_both_weeks_roll():
    """Ignoring one actor's drop does not damp another; a flapping gate mid-week cannot re-fire, but a later drop can."""
    mix = {"reverie": 10, "curiosity": 8, "dream": 7}
    painting_row = {
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 2, "curiosity": 2}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 30, "curiosity": 10}},
        "citing": mix,
    }
    dream_row = {
        "actor": "dream.cycle",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 2, "curiosity": 2}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 30, "curiosity": 10}},
        "citing": mix,
    }
    state = PrimeStateV1()
    needs = hg.compute_needs(state, T, {"surprises": [], "use_drops": [painting_row]}, readers_live=True)
    painting = needs[0]
    damped_state = hg.after_answer(state, [painting], T, acted=False)
    both = hg.compute_needs(damped_state, T + timedelta(hours=1),
                            {"surprises": [], "use_drops": [painting_row, dream_row]}, readers_live=True)
    by_ref = {n.ref: n for n in both}
    assert by_ref["use_drop:thought.painting"].damped < by_ref["use_drop:thought.painting"].drive
    assert by_ref["use_drop:dream.cycle"].damped == by_ref["use_drop:dream.cycle"].drive

    fired = hg.note_thought(state, T, painting)
    assert not hg.may_fire(painting, fired.needs)
    # Gate flaps closed 3 days later while the same drop is still in window: must NOT re-arm yet.
    mid_week = hg.track_troughs(fired, [], hunger_read=True, now=T + timedelta(days=3))
    assert not hg.may_fire(painting, mid_week.needs)
    # 14 days later both 7-day windows are fresh and the drop is gone: re-arms for a future drop.
    later = hg.track_troughs(fired, [], hunger_read=True, now=T + timedelta(days=14))
    assert later.needs.fired[painting.key].drive == 0.0
    assert hg.may_fire(painting, later.needs)
    # An unread hunger source never re-arms, even after 14 days.
    unread = hg.track_troughs(fired, [], hunger_read=False, now=T + timedelta(days=14))
    assert not hg.may_fire(painting, unread.needs)


def test_use_drop_says_used_less_when_the_reader_still_used_them():
    mix = {"reverie": 10, "curiosity": 8, "dream": 7}
    partial = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 3, "curiosity": 1}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 32, "curiosity": 8}},
        "citing": mix,
    }], live=True)
    assert partial
    content = partial[0][2]
    assert "reverie" in content
    assert "32 last week, 3 this week" in content
    assert "stopped" not in content
    assert "used them less" in content
    assert "were used less" in content

    stopped = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 0, "by_reader": {}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 32, "curiosity": 8}},
        "citing": mix,
    }], live=True)
    assert stopped
    assert "stopped being used" in stopped[0][2]
    assert "reverie stopped using them (32 last week, 0 this week)" in stopped[0][2]


def test_on_path_extra_now_pins_are_primes_alone():
    from orion.temporal_self.now import NOW_MAX_PINNED
    assert now_pin_cap(live=True, organ="prime") > NOW_MAX_PINNED
    assert now_pin_cap(live=True, organ="reverie") == NOW_MAX_PINNED
    assert now_pin_cap(live=False, organ="prime") == NOW_MAX_PINNED
    durable = (REPO / "services/orion-durable-runs/app/main.py").read_text()
    assert "now_pin_cap(organ=organ)" in durable


def test_no_signal_act_row_stays_held_even_when_switch_is_on_and_citing_gate_passes():
    """Fail-closed guard for acts with no signal_id must hold even when output_used lifts."""
    open_gate = {"reverie": 10, "curiosity": 8, "dream": 7}
    assert hg.is_held_output_used_act(
        "action_outcome",
        {"dispatch_kind": "act:make", "target_id": "thought.painting"},
        citing=open_gate,
        live=True,
    ) is True
    assert hg.is_held_output_used_act(
        "action_outcome",
        {"dispatch_kind": "act:make", "target_id": "thought.painting", "signal_id": "output_used"},
        citing=open_gate,
        live=True,
    ) is False
    assert "LIKE 'act:%%'" not in hg._HUNGER_HELD_OUTPUT_USED_SQL
    assert "left(coalesce(e.payload_json->>'dispatch_kind', ''), 4) = 'act:'" in hg._HUNGER_NO_SIGNAL_ACT_SQL


def test_use_drops_row_shape_is_typed():
    from datetime import datetime, timezone

    from pydantic import ValidationError

    from orion.schemas.registry import resolve
    from orion.schemas.temporal_self import TemporalHungerInputsV1

    as_of = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
    row = {
        "actor": "thought.painting",
        "this_week": {"n": 10, "used": 2, "by_reader": {"reverie": 2}, "used_acts": [["reverie"]]},
        "last_week": {"n": 10, "used": 6, "by_reader": {"reverie": 6}, "used_acts": [["reverie"]]},
        "citing": {"reverie": 10, "curiosity": 8, "dream": 7},
    }
    body = TemporalHungerInputsV1(organ="prime", as_of=as_of, use_drops=[row])
    assert body.use_drops[0].actor == "thought.painting"
    assert resolve("HungerUseDropV1").__name__ == "HungerUseDropV1"
    with pytest.raises(ValidationError):
        TemporalHungerInputsV1(organ="prime", as_of=as_of, use_drops=[{
            "actor": "thought.painting",
            "thisWeek": {"n": 10, "used": 2},
            "last_week": {"n": 10, "used": 6},
        }])


def test_use_drop_review_fixes_rate_growth_roundtrip_caps_and_guards():
    """Code-review findings: growing volume uses shares, schema round-trip keeps family drops, long actor
    names truncate cleanly, track_troughs without now fails closed, and track_rises keeps the 14-day window."""
    from datetime import datetime, timezone

    from orion.schemas.temporal_self import TemporalHungerInputsV1

    mix = {"reverie": 10, "curiosity": 8, "dream": 7}
    # 1. Growing volume: raw counts rose (10->12) while rate fell (90%->25%); must say smaller share, not used less.
    grew = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 25, "by_reader": {"reverie": 12, "curiosity": 13}},
        "last_week": {"n": 20, "used": 18, "by_reader": {"reverie": 10, "curiosity": 8}},
        "citing": mix,
    }], live=True)
    assert grew and "used a smaller share (10/20 last week, 12/100 this week)" in grew[0][2]
    assert "used them less" not in grew[0][2]
    # Single-reader rate drop with growing volume keeps positive rate-based drive.
    single_grew = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 30, "by_reader": {"reverie": 15, "curiosity": 15}},
        "last_week": {"n": 20, "used": 16, "by_reader": {"reverie": 10, "curiosity": 6}},
        "citing": mix,
    }], live=True)
    assert single_grew and single_grew[0][1] > 0.5
    assert "10/20 last week, 15/100 this week" in single_grew[0][2]
    # Empty by_then says no reader named, never "(0 last week, 0 this week)".
    no_reader = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 20, "used": 2, "by_reader": {}},
        "last_week": {"n": 20, "used": 15, "by_reader": {}},
        "citing": mix,
    }], live=True)
    assert no_reader and "no reader named" in no_reader[0][2] and "0 last week, 0 this week" not in no_reader[0][2]

    # 2. Schema round-trip without used_acts must not flip a family drop into a single-reader drop.
    raw_row = {
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 2, "curiosity": 2}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 25, "curiosity": 15}},
        "citing": mix,
    }
    direct = use_drop_needs([raw_row], live=True)
    dumped = TemporalHungerInputsV1(
        organ="prime", as_of=datetime(2026, 12, 25, 12, tzinfo=timezone.utc), use_drops=[raw_row],
    ).model_dump(mode="json")
    roundtripped = use_drop_needs(dumped["use_drops"], live=True)
    assert direct[0][2] == roundtripped[0][2] and "other readers did not drop" not in roundtripped[0][2]

    # 3. Long actor name (> REF_CAP) truncates ref and damp_as without ValidationError.
    long_actor = "a" * 130
    long_needs = hg.compute_needs(
        PrimeStateV1(), T,
        {"surprises": [], "use_drops": [{**raw_row, "actor": long_actor}]},
        readers_live=True,
    )
    assert long_needs and len(long_needs[0].damp_key) <= hg.REF_CAP

    # 4. track_troughs without now fails closed; track_rises keeps use_drop past 24 h until 14 days.
    painting = hg.compute_needs(PrimeStateV1(), T, {"surprises": [], "use_drops": [raw_row]}, readers_live=True)[0]
    fired = hg.note_thought(PrimeStateV1(), T, painting)
    no_now = hg.track_troughs(fired, [], hunger_read=True)
    assert not hg.may_fire(painting, no_now.needs)
    reached_state = hg.track_rises(fired, [painting], {}, T, hunger_read=True)
    assert painting.key in reached_state.needs.reached
    day_two = hg.track_rises(reached_state, [], {}, T + timedelta(days=2), hunger_read=True)
    assert painting.key in day_two.needs.reached
    day_fourteen = hg.track_rises(reached_state, [], {}, T + timedelta(days=14), hunger_read=True)
    assert painting.key not in day_fourteen.needs.reached
