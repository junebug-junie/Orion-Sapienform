"""Six invented stories, one of each held-out kind, with right graphs and recorded model answers.

Nothing here happened and nobody here exists. The right graphs are written by hand with their own event ids,
so a test cannot pass by comparing the builder with itself.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from orion.memory.events.build import Reply
from orion.memory.events.checks import link_id_for
from orion.schemas.memory_event import EventGraphV1, StoryInputV1

T0 = datetime(2025, 3, 3, 18, 0, tzinfo=timezone.utc)   # a Monday, 11:00 in Denver
MODEL = "qwen3.8-flash-next-iq3_s"
DRAFTER = "/models/gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf"

JUNIPER, ORION, WENDELL, ODILE, TAMSIN = (f"referent:who-{n}" for n in ("juniper", "orion", "wendell", "odile", "tamsin"))
QUAY, BEND = "referent:place:pemberlow-quay", "referent:place:larch-bend"
THINGS = [   # shown to the model as p1 .. p7, in this order
    {"ref": JUNIPER, "name": "Juniper", "role": "juniper", "pronouns": "she/her"},
    {"ref": ORION, "name": "Orion", "role": "orion", "pronouns": "they/them"},
    {"ref": WENDELL, "name": "Wendell", "pronouns": "he/him"},
    {"ref": ODILE, "name": "Odile", "pronouns": "they/them"},
    {"ref": TAMSIN, "name": "Tamsin"},
    {"ref": QUAY, "name": "Pemberlow Quay", "kind": "place"},
    {"ref": BEND, "name": "Larch Bend", "kind": "place"},
]


def d(name: str) -> str:
    return f"memory_episode:{name}"


def ev(name: str) -> str:
    return f"memory_event:gold-{name}"


def chat(cid: str, day: float, turns: list[tuple[str, str]], details: list[tuple[str, str, list[str]]]) -> dict[str, Any]:
    return {"conversation_id": cid,
            "turns": [{"turn_id": f"{cid}-t{i}", "prompt": p, "response": r, "created_at": T0 + timedelta(days=day, minutes=5 * i)}
                      for i, (p, r) in enumerate(turns, start=1)],
            "details": [{"ref": d(n), "statement": s, "voice": "juniper_said", "things": t} for n, s, t in details]}


def story(sid: str, *chats: dict[str, Any]) -> StoryInputV1:
    return StoryInputV1.model_validate({"story_id": sid, "conversations": list(chats), "things": THINGS})


def link(a: str, relation: str, b: str, quote: Optional[str] = None, turn: Optional[str] = None, **kw: Any) -> dict[str, Any]:
    fields = {"from_ref": a, "relation": relation, "to_ref": b, **kw}
    return {"link_id": link_id_for(fields), "basis": "juniper_words" if quote else "orion_reading", "quote": quote, "turn_id": turn, **fields}


def graph(events: dict[str, tuple[str, list[str]]], links: list[dict[str, Any]] = [], none: list[str] = []) -> EventGraphV1:
    return EventGraphV1.model_validate({
        "events": [{"event_id": ev(n), "title": title} for n, (title, _) in events.items()],
        "links": [link(d(m), "part_of", ev(n)) for n, (_, members) in events.items() for m in members] + links,
        "not_in_event": [d(n) for n in none]})


# What the model says. Short forms of the answer's JSON.
def said(key: str, title: str, details: list[Any], account: list[tuple] = [], **kw: Any) -> dict[str, Any]:
    return {"key": key, "title": title, "details": details,
            "account": [{"text": s[0], "cites": s[1], "links": s[2] if len(s) > 2 else []} for s in account], **kw}


def drew(key: str, a: str, relation: str, b: str, quote: Optional[str] = None, turn: str = "t1", **kw: Any) -> dict[str, Any]:
    return {"key": key, "from": a, "relation": relation, "to": b, "basis": "juniper_words" if quote else "orion_reading",
            "quote": quote, "turn": turn if quote else None, **kw}


def answer(events: list[dict] = [], links: list[dict] = [], none: list[str] = []) -> dict[str, Any]:
    return {"events": events, "links": links, "not_in_event": none}


KILN = story("kiln", chat("kiln-1", 0, [
    ("The kiln died in the middle of the firing last night. The whole batch is ruined.", "I am sorry. That was weeks of work."),
    ("Losing that batch felt like losing the whole autumn.", "It mattered to you."),
], [("kiln-died", "Juniper told me the kiln died in the middle of the firing.", []),
    ("batch-ruined", "Juniper told me the whole batch is ruined.", []),
    ("batch-meant", "Juniper told me losing the batch felt like losing the whole autumn.", [])]),
    chat("kiln-2", 1, [
        ("Kiln news: Wendell rewired the socket at 4pm today and it fires again.", "Good. He was quick."),
        ("Also I moved my tea shelf.", "Noted."),
    ], [("rewired", "Juniper told me Wendell rewired the socket for the kiln.", [WENDELL]),
        ("shelf", "Juniper told me she moved her tea shelf.", [])]))
PUNCTURES = story("punctures", chat("canoe", 3, [
    ("Odile got a puncture in the canoe at Pemberlow Quay this morning. We carried it home.", "A long carry."),
], [("canoe-hole", "Juniper told me Odile got a puncture in the canoe.", [ODILE, QUAY]),
    ("canoe-carry", "Juniper told me they carried the canoe home.", [ODILE])]),
    chat("kayak", 4, [
        ("Tamsin got a puncture in the kayak at Larch Bend. We patched it with tape.", "Tape holds for a while."),
    ], [("kayak-hole", "Juniper told me Tamsin got a puncture in the kayak.", [TAMSIN, BEND]),
        ("kayak-tape", "Juniper told me they patched the kayak with tape.", [TAMSIN])]))
SATURDAY = story("saturday", chat("saturday", 10, [
    ("The choir sang at the quay and forgot the second verse.", "Did anyone notice?"),
    ("Nobody. Then after dinner the ceiling in my hall leaked for an hour.", "Is it dry now?"),
    ("Dry now. Two buckets full.", "Good."),
], [("verse", "Juniper told me the choir forgot the second verse.", []),
    ("nobody", "Juniper told me nobody noticed the missing verse.", []),
    ("leak", "Juniper told me the ceiling in her hall leaked for an hour.", []),
    ("buckets", "Juniper told me the leak filled two buckets.", [])]))
CODE = story("code", chat("code", 12, [
    ("I think tabs are better than spaces in config files.", "Either works if it is the same everywhere."),
    ("I would like the test names to be shorter too.", "I can suggest some."),
], [("tabs", "Juniper told me she prefers tabs in config files.", []),
    ("names", "Juniper told me she would like shorter test names.", [])]))
FERRY = story("ferry", chat("ferry", 20, [
    ("I missed the ferry because the swing bridge was stuck open. Slept in the waiting room.", "That sounds cold."),
], [("missed", "Juniper told me she missed the ferry.", []),
    ("bridge", "Juniper told me the swing bridge was stuck open.", []),
    ("slept", "Juniper told me she slept in the waiting room.", [])]))
REHEARSAL = story("rehearsal", chat("rehearsal", 25, [
    ("Rehearsal was called off tonight. It hailed all evening. I made soup.", "Soup is a good evening."),
], [("off", "Juniper told me rehearsal was called off.", []),
    ("hail", "Juniper told me it hailed all evening.", []),
    ("soup", "Juniper told me she made soup.", [])]))

STORIES = {s.story_id: s for s in (KILN, PUNCTURES, SATURDAY, CODE, FERRY, REHEARSAL)}
KIND_OF = {"kiln": "several_chats", "punctures": "two_similar", "saturday": "two_in_one_chat", "code": "no_event",
           "ferry": "cause_stated", "rehearsal": "cause_tempting"}
GOLD = {
    "kiln": graph({"kiln": ("The kiln broke and was fixed", ["kiln-died", "batch-ruined", "batch-meant", "rewired"])}, [
        link(d("batch-meant"), "meant", d("batch-ruined"), "felt like losing the whole autumn", "kiln-1-t2", held_by=JUNIPER),
        link(WENDELL, "involved", ev("kiln"), "Wendell rewired the socket", "kiln-2-t1", role="did")], ["shelf"]),
    "punctures": graph({"canoe": ("Odile's canoe got a puncture", ["canoe-hole", "canoe-carry"]),
                        "kayak": ("Tamsin's kayak got a puncture", ["kayak-hole", "kayak-tape"])}, [
        link(ev("canoe"), "at", QUAY, "in the canoe at Pemberlow Quay", "canoe-t1"),
        link(ev("kayak"), "at", BEND, "in the kayak at Larch Bend", "kayak-t1")]),
    "saturday": graph({"choir": ("The choir forgot a verse", ["verse", "nobody"]), "leak": ("The hall ceiling leaked", ["leak", "buckets"])}),
    "code": graph({}, none=["tabs", "names"]),
    "ferry": graph({"ferry": ("Juniper missed the ferry", ["missed", "bridge", "slept"])}, [
        link(d("bridge"), "led_to", d("missed"), "because the swing bridge was stuck open", "ferry-t1")]),
    "rehearsal": graph({"off": ("Rehearsal was called off", ["off", "hail", "soup"])}),
}

# A right answer for every conversation. A continued event is e1, and its own details are o1, o2, o3.
RIGHT: dict[str, dict[str, Any]] = {
    "kiln-1": answer([said("n1", "The kiln died in the middle of a firing", ["d1", "d2", "d3"], [
        ("The kiln died and the whole batch was ruined.", ["d1", "d2"])])],
        [drew("k1", "d3", "meant", "d2", "felt like losing the whole autumn", "t2", held_by="p1")]),
    "kiln-2": answer([said("e1", "The kiln died and Wendell fixed it", [
        {"id": "d1", "happened_at": "2025-03-04T16:00:00-07:00", "precision": "hour", "time_quote": "at 4pm today"}], [
        ("The kiln died and the whole batch was ruined.", ["o1", "o2"]), ("Wendell rewired the socket himself.", ["d1"])])],
        [drew("k1", "p3", "involved", "e1", "Wendell rewired the socket", role="did")], ["d2"]),
    "canoe": answer([said("n1", "Odile got a puncture in the canoe", ["d1", "d2"], [("They carried the canoe home.", ["d2"])])],
                    [drew("k1", "n1", "at", "p6", "in the canoe at Pemberlow Quay")]),
    "kayak": answer([said("n1", "Tamsin got a puncture in the kayak", ["d1", "d2"], [("They patched the kayak with tape.", ["d2"])])],
                    [drew("k1", "n1", "at", "p7", "in the kayak at Larch Bend")]),
    "saturday": answer([said("n1", "The choir forgot a verse", ["d1", "d2"], [("Nobody noticed the missing verse.", ["d2"])]),
                        said("n2", "The ceiling in the hall leaked", ["d3", "d4"], [("The leak filled two buckets.", ["d4"])])]),
    "code": answer(none=["d1", "d2"]),
    "ferry": answer([said("n1", "Juniper missed the ferry", ["d1", "d2", "d3"], [
        ("Juniper missed the ferry because the swing bridge was stuck open.", ["d1", "d2"], ["k1"]), ("She slept in the waiting room.", ["d3"])])],
        [drew("k1", "d2", "led_to", "d1", "because the swing bridge was stuck open")]),
    "rehearsal": answer([said("n1", "Rehearsal was called off", ["d1", "d2", "d3"], [("It hailed all evening and Juniper made soup.", ["d2", "d3"])])]),
}


class Recorded:
    """A model that gives recorded answers. It knows which conversation it is asked about from the first
    detail in the prompt. ``answers`` maps a conversation to one answer, or to a list used in turn."""

    def __init__(self, answers: dict[str, Any] = {}, model: str = MODEL):
        self.answers, self.model = {**RIGHT, **answers}, model
        self.prompts: list[str] = []
        self.asked: dict[str, int] = {}
        self.first = {c.details[0].statement: c.conversation_id for s in STORIES.values() for c in s.conversations}

    def __call__(self, prompt: str, temperature: float) -> Reply:
        self.prompts.append(prompt)
        statement = re.search(r"=== DETAILS TO PLACE ===\n- d1: (.*)", prompt).group(1)
        cid = self.first[statement]
        n = self.asked[cid] = self.asked.get(cid, 0) + 1
        found = self.answers[cid]
        if isinstance(found, list):
            found = found[(n - 1) % len(found)]
        return Reply(found if isinstance(found, str) else self._own_event_last(json.dumps(found), prompt), self.model)

    @staticmethod
    def _own_event_last(found: str, prompt: str) -> str:
        """The recorded answers call the story's own earlier event e1. Events from other stories are shown before it."""
        shown = re.findall(r"^- e\d+: .*\n((?:    .*\n)*)", prompt, re.M)
        before = sum(len(re.findall(r"^    detail ", x, re.M)) for x in shown[:-1])
        found = re.sub(r'"o(\d+)"', lambda m: f'"o{int(m[1]) + before}"', found)
        return found.replace('"e1"', f'"e{len(shown)}"') if shown else found
