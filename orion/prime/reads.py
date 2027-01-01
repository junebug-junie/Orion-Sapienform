"""What Prime can read in a thought, as a short list of names (issue #5334).

The attention winner test compares how often Prime acts. If what Prime reads changes while the test runs, the result mixes two
different Primes. So orion-mind stores this list with every thought (``PrimeThoughtAttentionV1.prime_reads``), and
orion-durable-runs stops the test when the list differs from the one it started with.

The list holds the headers of the frame's sections, the moves Prime can make, what Prime can take on, the switches that
change Prime without adding a section, how many concerns Prime can hold, and the few numbers that set how often Prime
thinks. It is built from
the switches, plus the sections this thought was really shown. A section that shows only sometimes (a game sitting, the now) is
therefore listed always while its switch is on, so an ordinary quiet hour is not a change. The words inside a section, and the
wording of the prompt, are NOT compared. Neither is the model behind a route: the test's report
lists the models that answered, from llm_call_usage.

No I/O, except that ``known_changes`` reads the test's file.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from orion.act_consequence import readers_live
from orion.prime.intention import ADAPTERS, FALLBACK
from orion.prime.look import MOVE_KIND as LOOK
from orion.prime.pursuits import MOVE_KIND as STOP_PURSUIT
from orion.prime.state import MAX_CONCERNS, PrimeStateV1
from orion.prime.wants_menu import MOVE_KIND as TAKE_UP_WANT
from orion.prime.thought import MOVE_KINDS, FrameInputs, frame_sections, work_moves

# name in the list -> the setting. These change what wakes Prime, or what the prompt says, without a section of their own.
SWITCHES = {
    "switch: a ripe thread wakes Prime": "AGENDA_WAKES",
    "switch: a kept concern still ages": "PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED",
    "switch: presence": "PRIME_PRESENCE_ENABLED",
    "switch: the dream's day plan": "PRIME_DREAM_DAY_ENABLED",
    "switch: the day letter": "PRIME_DAY_LETTER_ENABLED",  # a letter counts as a move
    "switch: a fix from the daily letter": "PRIME_LETTER_CHORE_ENABLED",  # one concern a written letter
    "switch: a need brings a want": "ORION_NEED_REACH_ENABLED",  # orion-durable-runs has it too; listed here only, once it is on
}
# The numbers that set how often Prime thinks, or how many of its questions are sent. Their value is in the name.
AMOUNTS = ("PRIME_REFRACTORY_SEC", "PRIME_HUNGER_THRESHOLD", "PRIME_HUNGER_DAILY_BUDGET", "AGENDA_DAILY_BUDGET",
           "PRIME_HOLDBACK_FRACTION", "PRIME_EVENT_WANTS_LIMIT")
# Shown only while something is true, so the switch lists them: (setting, the headers it can give).
SOMETIMES = (("PRIME_SITTING_WAKE_ENABLED", ("GAME SITTING", "A GAME SITTING IS OPEN")),)


# orion-durable-runs' own switches that change what Prime is given: (name, its settings attribute, its env key). That service adds
# them when it stores the thought, because orion-mind can not see them.
SERVICE_SWITCHES = (
    # Four that stand above others: off, what they build is gone while the names below still say "on".
    ("durable-runs: the temporal self", "temporal_self_enabled", "TEMPORAL_SELF_ENABLED"),
    ("durable-runs: the chronicle", "temporal_self_chronicle_enabled", "TEMPORAL_SELF_CHRONICLE_ENABLED"),
    ("durable-runs: the body economy", "physiology_enabled", "ORION_PHYSIOLOGY_ENABLED"),
    ("durable-runs: the need readings", "physiology_needs_enabled", "ORION_PHYSIOLOGY_NEEDS_ENABLED"),
    ("durable-runs: the now", "temporal_self_now_enabled", "TEMPORAL_SELF_NOW_ENABLED"),
    ("durable-runs: the energy report", "physiology_report_enabled", "ORION_PHYSIOLOGY_REPORT_ENABLED"),
    ("durable-runs: Prime's signals are charged", "physiology_prime_regulation", "ORION_PHYSIOLOGY_PRIME_REGULATION"),
    ("durable-runs: care in the event list", "physiology_personality_values", "PHYSIOLOGY_PERSONALITY_VALUES"),
    ("durable-runs: reads bid", "physiology_bid_reading", "ORION_PHYSIOLOGY_BID_READING"),
    ("durable-runs: offers of wants Orion holds", "want_offers_enabled", "ORION_WANT_OFFERS_ENABLED"),
)


TEST_FILE = Path(__file__).resolve().parents[2] / "config/attention_win_test.json"


def open_test_id() -> str:
    """The attention winner test now running. This file is the only place its id is set, so a new test can start only with the code
    that is deployed beside it."""
    return json.loads(TEST_FILE.read_text())["test_id"]


def test_is_open() -> bool:
    """False once the test was closed by hand (``open`` in the file). orion-durable-runs then judges no win and makes no offer."""
    return bool(json.loads(TEST_FILE.read_text())["open"])


def expected_reads() -> list[str]:
    """What the pull request check says Prime reads, worked out from the example settings. The live list should be the same."""
    return json.loads(TEST_FILE.read_text())["prime_reads"]


def known_changes(test_id: str) -> list[str]:
    """Changes to Prime during this test that no record shows, written down by hand."""
    return list(json.loads(TEST_FILE.read_text()).get("known_changes", {}).get(test_id, []))


def service_reads(value_of: Callable[[str, str], Any]) -> list[str]:
    """One entry per switch, with its value. ``value_of(attribute, env key)`` reads it."""
    words = {"true": "on", "1": "on", "yes": "on", "false": "off", "0": "off", "no": "off"}
    out = []
    for name, attribute, key in SERVICE_SWITCHES:
        value = str(value_of(attribute, key)).strip().lower()
        out.append(f"{name}={words.get(value, value or 'unset')}")
    return out


def header_name(section: str) -> str:
    """'YOUR CONCERNS' for 'YOUR CONCERNS:\\n(none)'. What follows a bracket or a colon explains the header; it is not its name."""
    first = section.split("\n", 1)[0]
    cut = min((i for i in (first.find(" ("), first.find(":")) if i >= 0), default=len(first))
    return first[:cut].strip()


def _on(settings: Any, name: str) -> bool:
    return bool(getattr(settings, name, False))


def _text(settings: Any, name: str) -> str:
    return str(getattr(settings, name, "") or "").strip()


def _amount(settings: Any, name: str) -> str:
    """One spelling for 600, 600.0 and "600", so a setting read another way is not a change."""
    value = getattr(settings, name, None)
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return "unset"


def possible_inputs(settings: Any) -> FrameInputs:
    """A frame's inputs with every section these settings allow. A new section needs a line here (the test says so)."""
    line = ["x"]
    return FrameInputs(
        now=datetime(2026, 1, 1, tzinfo=timezone.utc),
        event_mode=_on(settings, "PRIME_CONCERNS_FROM_EVENT_WANTS"),
        receptors={} if _on(settings, "PRIME_REGULATE_ENABLED") else None,
        organ_replies_on=_on(settings, "CURIOSITY_REPLICA_ENABLED") and _on(settings, "CURIOSITY_REPLICA_ANSWERS_ENABLED"),
        turns=line if _on(settings, "PRIME_TURN_HANDBACK_ENABLED") else None,
        take_on=_on(settings, "PRIME_INTENTION_TAKE_ON_ENABLED"),
        intentions=line if _on(settings, "PRIME_INTENTION_TAKE_ON_ENABLED") else None,
        waiting=line if _on(settings, "PRIME_CONCERN_CONTEST_ENABLED") else None,
        tending=[] if _on(settings, "PRIME_PERSONALITY_LINE_ENABLED") else None,
        orion_now={"shown_id": "x", "items": []},  # its switch is in orion-durable-runs, so it is always listed
        stretch_on=_on(settings, "PRIME_CATCHUP_ENABLED"),
        needs=line if _on(settings, "PRIME_HUNGER_NEEDS_ENABLED") else None,
        attention_schema="x" if _on(settings, "PRIME_ATTENTION_SCHEMA_LINE_ENABLED") else None,
        # Act-consequence Patch 3: the section is listed only while the code switch is on. Ships off.
        act_track_record="x" if readers_live() else None,
        told_juniper=line if _on(settings, "PRIME_GATE_ENABLED") else None,
        processes=line if _text(settings, "PRIME_EXPLORER_URL") else None,
        looked=line if _on(settings, "PRIME_LOOK_ENABLED") else None,
        wants_menu=line if _on(settings, "PRIME_WANTS_MENU_ENABLED") else None,
        worth_doing=line if _on(settings, "WAY_ROUND_ANSWERS_ENABLED") else None,
        pursuits=line,  # no switch: shown whenever Orion has one, so it is always listed
    )


def prime_reads(settings: Any, state: PrimeStateV1, shown: Sequence[str] = ()) -> list[str]:
    """The sorted list for one thought. ``shown``: the sections it really had (``frame_sections``). No header depends on ``state``."""
    names = {header_name(s) for s in (*frame_sections(state, possible_inputs(settings)), *shown)}
    for switch, headers in SOMETIMES:
        if _on(settings, switch):
            names.update(headers)
    names.update(name for name, switch in SWITCHES.items() if _on(settings, switch))
    names.update(f"move: {kind}" for kind in (*MOVE_KINDS, STOP_PURSUIT, *work_moves(settings)))
    if _on(settings, "PRIME_LOOK_ENABLED"):  # orion/prime/look.py. Named only while it is on, so the switch itself is a change of the list
        names.update((f"move: {LOOK}", f"PRIME_LOOK_DAILY_LIMIT={_amount(settings, 'PRIME_LOOK_DAILY_LIMIT')}"))
    if _on(settings, "PRIME_WANTS_MENU_ENABLED"):  # orion/prime/wants_menu.py. Named only while it is on, as above
        names.add(f"move: {TAKE_UP_WANT}")
    if _on(settings, "PRIME_INTENTION_TAKE_ON_ENABLED"):  # a new source changes what Prime can do about a concern, and opens no section
        names.update(f"take on: {prefix.rstrip(':')}" for prefix in ADAPTERS)
        names.add(f"take on: {FALLBACK.SOURCE}")  # every concern no prefix claims
    names.update(f"{name}={_amount(settings, name)}" for name in AMOUNTS)
    names.add(f"MAX_CONCERNS={MAX_CONCERNS}")
    names.add(f"route: {_text(settings, 'PRIME_LLM_ROUTE') or 'unset'}")
    names.add(f"route when starved: {_text(settings, 'PRIME_STARVED_LLM_ROUTE') or 'unset'}")
    return sorted(names)
