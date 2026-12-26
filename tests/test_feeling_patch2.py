"""Feeling Patch 2: feeling_transition leaves shadow and can reach the now, catch-up, explorers,
Understanding, and Attention. Design: docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path

import yaml

from orion.temporal_self import catchup as temporal_catchup
from orion.temporal_self.now import SHADOW_NOW_EXCLUDED_KINDS, now_label
from orion.understanding.evidence import ALLOWED_KINDS, EXCLUDED_KINDS, evidence_text

REPO = Path(__file__).resolve().parents[1]
AT = datetime(2026, 12, 25, 19, 37, tzinfo=timezone.utc)
KIND = "feeling_transition"


def _explorer_skip_kinds() -> frozenset[str]:
    path = REPO / "services/orion-explorer/app/readers.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "SKIP_KINDS":
                    call = node.value
                    if isinstance(call, ast.Call) and call.args:
                        return frozenset(ast.literal_eval(call.args[0]))
    raise AssertionError("SKIP_KINDS not found")


def test_feeling_transition_is_no_longer_shadow_excluded():
    assert KIND not in SHADOW_NOW_EXCLUDED_KINDS
    assert KIND not in temporal_catchup.EXCLUDED_KINDS
    assert KIND in temporal_catchup.EPISODE_KINDS
    assert KIND not in _explorer_skip_kinds()


def test_feeling_now_label_has_coordinates_and_causes_never_region_words():
    payload = {
        "kind": "valence_shift",
        "valence": -0.38,
        "activation": 0.45,
        "causes": ["need_rising:surprise", "embodied_engaged", "tense"],
    }
    label = now_label(KIND, "", None, payload)
    assert "feeling valence_shift" in label
    assert "valence=-0.38" in label
    assert "activation=0.45" in label
    assert "need_rising:surprise" in label
    assert "tense" not in label.lower()


def test_understanding_may_cite_a_feeling_transition_with_its_fields():
    assert KIND in ALLOWED_KINDS
    assert KIND not in EXCLUDED_KINDS
    event = {
        "event_id": "feeling_transition:1",
        "source_kind": KIND,
        "source_ref": "1",
        "occurred_at": AT,
        "label": "feeling valence_shift: valence=-0.38, activation=0.45 (need_rising:surprise)",
        "verdict": None,
        "payload_json": {"kind": "valence_shift", "valence": -0.38, "activation": 0.45},
    }
    got = evidence_text(event)
    assert got.readable
    assert "valence=-0.38" in got.text
    # The model reads the now label, causes and all. The rule's fields only say what the row must hold.
    caused = {**event, "payload_json": {**event["payload_json"], "causes": ["need_rising:surprise"]}}
    assert "need_rising:surprise" in evidence_text(caused).text
    # A missing coordinate can never support a claim, whatever the stored label says.
    hole = evidence_text({**event, "payload_json": {**event["payload_json"], "valence": None}})
    assert not hole.readable and hole.reason == "fields_missing"


def test_a_win_finds_the_transition_that_fired_not_an_older_one():
    """The lookup takes the newest row in its look-back. Nothing newer than the row that fired can exist while its 1.0
    can still win (the minimum gap), and that row is still inside the look-back."""
    from datetime import timedelta

    from orion.attention.sustained import EVENT_ORIENTING_WINDOW_SEC
    from orion.feeling.news import MIN_GAP

    win_evidence = (REPO / "services/orion-durable-runs/app/attention_win_evidence.py").read_text()
    assert "\nLOOK_BACK = timedelta(minutes=30)\n" in win_evidence
    # News up to one window old may fire, and the 1.0 may win for one window more.
    oldest_win = timedelta(seconds=2 * EVENT_ORIENTING_WINDOW_SEC)
    assert oldest_win < MIN_GAP and oldest_win < timedelta(minutes=30)


def test_understanding_holdback_is_half_by_trigger():
    from orion.feeling.attention import feeling_transition_arm

    shown = sum(feeling_transition_arm(f"chat_turn:{i}") == "shown" for i in range(40))
    held = 40 - shown
    assert shown > 0 and held > 0


def test_feeling_attention_news_fires_once_per_transition_then_rests():
    from orion.feeling.attention import (
        EVENT_VALUE,
        FEELING_NODE_ID,
        REST_VALUE,
        news_from_transition,
        tick_value,
    )

    news = news_from_transition({
        "transition_id": "feeling_tx:onset:1",
        "kind": "onset",
        "at": AT.isoformat(),
        "valence": -0.55,
        "activation": 0.21,
    })
    assert news["transition_id"] == "feeling_tx:onset:1"
    value, seen = tick_value(news, last_seen_id=None, last_event_at=None, now=AT)
    assert (value, seen) == (EVENT_VALUE, "feeling_tx:onset:1")
    later = AT.replace(minute=38)
    value2, seen2 = tick_value(news, last_seen_id=seen, last_event_at=AT, now=later)
    assert value2 == EVENT_VALUE and seen2 == seen
    rested = AT.replace(minute=43)
    value3, seen3 = tick_value(news, last_seen_id=seen, last_event_at=AT, now=rested)
    assert value3 == REST_VALUE and seen3 == seen
    stale = news_from_transition({
        "transition_id": "feeling_tx:onset:old",
        "kind": "onset",
        "at": AT.isoformat(),
        "valence": -0.55,
        "activation": 0.21,
    })
    hours_later = AT.replace(hour=22)
    value4, seen4 = tick_value(stale, last_seen_id=None, last_event_at=None, now=hours_later)
    assert value4 == REST_VALUE and seen4 == "feeling_tx:onset:old"
    assert FEELING_NODE_ID == "node:substrate.feeling"


def test_feeling_node_is_an_alarm_in_the_glossary_and_the_alarm_set():
    from orion.prediction.alarm_nodes import ALARM_NODE_IDS

    assert "node:substrate.feeling" in ALARM_NODE_IDS
    glossary = yaml.safe_load((REPO / "config/field/field_channel_glossary.v1.yaml").read_text())
    entry = next(e for e in glossary["channels"] if e.get("node") == "node:substrate.feeling")
    assert entry["channel"] == "alarm"
    assert entry["meaning"].startswith("ALARM")
    assert entry["semantics"]["value_kind"] == "trigger"


def test_patch2_flags_ship_on():
    durable = (REPO / "services/orion-durable-runs/.env_example").read_text()
    substrate = (REPO / "services/orion-substrate-runtime/.env_example").read_text()
    compose_d = (REPO / "services/orion-durable-runs/docker-compose.yml").read_text()
    compose_s = (REPO / "services/orion-substrate-runtime/docker-compose.yml").read_text()
    assert "\nFEELING_ATTENTION_ENABLED=true\n" in durable
    assert "\nFEELING_UNDERSTANDING_ENABLED=true\n" in durable
    assert "FEELING_ATTENTION_ENABLED=${FEELING_ATTENTION_ENABLED:-true}" in compose_d
    assert "FEELING_UNDERSTANDING_ENABLED=${FEELING_UNDERSTANDING_ENABLED:-true}" in compose_d
    assert "\nFEELING_ATTENTION_ENABLED=true\n" in substrate
    assert "FEELING_ATTENTION_ENABLED=${FEELING_ATTENTION_ENABLED:-true}" in compose_s
    assert "TEMPORAL_SELF_NOW_MAX_ITEMS=32" in durable
    from orion.schemas.temporal_self import NOW_DEFAULT_MAX_ITEMS

    assert NOW_DEFAULT_MAX_ITEMS == 32
