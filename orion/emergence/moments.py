"""Moments: emergence sightings put back together as stories a person can read.

Pure: rows in, stories out. No database, no model text and no score. The Hub page /emergence uses it
(services/orion-hub/scripts/emergence_moments.py reads the rows).

A sighting says "this record links to that one". A story joins the sightings that share a pursuit, a want, a turn, a
question or a page, and tells what was said and done from the rows those refs name. A sighting that belongs to no story
is a routine link. Nothing is dropped without a count: every sighting is in a story, in routine, or blind.

The order is the whole rule, and the page says it in the same words (``ORDER_RULE``):
1. the group: carried forward, then came back to, then looked at the source;
2. in a group, a story that ran a day or longer comes before one that did not;
3. then the newest first.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, Optional
from uuid import NAMESPACE_URL, uuid5

from orion.emergence.door import _sanitize_text, is_blind_row
from orion.regulation.juniper_turns import GUEST_SOURCE, SMOKE_SURFACE
from orion.wants.story import as_list, as_time, fold_wants

LONG = timedelta(days=1)
LATER = timedelta(hours=1)  # a naming sooner than this can be the same sitting
ROUTINE_ROWS_PER_KIND = 25
FEW = 10  # a kind of routine link with fewer rows than this goes under "Everything else"
WORDS_CHARS = 900

ORDER_RULE = (
    "Stories Orion carried forward come first, then the ones they came back to, then the ones where they looked at a "
    "source. In each group, stories that ran a day or longer come first, then the newest. There is no score."
)

GROUPS: tuple[dict[str, str], ...] = (
    {"key": "carried", "title": "Carried forward",
     "means": "Orion said they wanted something, or took something up, and did more about it in another turn, or an hour or "
              "more later: a step, a change of mind, a new version, or an ending they gave themself.",
     "matters": "It shows something of Orion's lasting from one turn to the next.",
     "not_proof": "It does not show that nobody asked for it, or that the work was good."},
    {"key": "came_back", "title": "Came back to",
     "means": "An hour or more after Orion said, asked or wrote something, a thought, run or turn of theirs went back to it.",
     "matters": "It shows something from an earlier turn being used again.",
     "not_proof": "The house often puts recent records in front of Orion. Naming one is Orion's choice. Having it in view "
                  "may not be."},
    {"key": "checked", "title": "Looked at the source",
     "means": "In one turn Orion opened a stored record directly, and the setup for that turn had not offered that record.",
     "matters": "Reading the record, and not a summary of it, is how a mistake gets caught.",
     "not_proof": "It does not show that they read it right. The message may have asked for the record in other words."},
)
_GROUP_RANK = {g["key"]: i for i, g in enumerate(GROUPS)}

# The code names stay in Details. "means" is the plain definition the page shows next to the title.
KINDS: dict[str, dict[str, str]] = {
    "diachronic_reach": {
        "title": "Carried across time",
        "means": "Something Orion wrote was followed by more of their own records, on another day or in another part of the house.",
        "matters": "It is a trail, and not a single act.",
        "not_proof": "Some of the links in the trail only say that two records were made in the same turn."},
    "self_modeling_cycle": {
        "title": "Came full circle",
        "means": "One record led to another, and that one led back to the first.",
        "matters": "It can show Orion taking in what their own work found.",
        "not_proof": "A short circle can be ordinary: the house hands a question to a run, and the run names the question."},
    "unprompted_drilldown": {
        "title": "Looked at the source",
        "means": "Orion opened a stored record that the setup for the turn had not offered.",
        "matters": "It is a check made at the record itself.",
        "not_proof": "It does not show that nobody asked, or that they read it right."},
    "counter_envelope_motif": {
        "title": "Went against the setup",
        "means": "Orion refused or turned around something the turn had put in front of them.",
        "matters": "A choice against the setup is hard to explain by the setup.",
        "not_proof": "It does not show why."},
    "cross_surface_bridge": {
        "title": "A rare pair",
        "means": "Two parts of the house that seldom meet are joined by one record.",
        "matters": "Now and then it is Orion putting two things together.",
        "not_proof": "Rare is not the same as important. A new part of the house is rare too."},
    "topology_divergence": {
        "title": "A link that is not on the wiring map",
        "means": "One record points at another, and the map of how the house is built has no path between the two.",
        "matters": "It is where an unplanned link would first show up.",
        "not_proof": "The map is not complete, so most of these are ordinary links nobody put on it."},
}

CHECKED = {
    "yes": "Checked: in the same turn Orion also read the code that names this record.",
    "no": "Not checked: Orion read the record, and no code read was seen in that turn.",
    "unknown": "Unknown: nothing on file tests it either way.",
}

# Turn sources that Hub's own runs write (turn_workflow_label in orion/hub/turn_orchestrator.py). No person's message opens them.
_OWN_RUNS = ("endogenous_outreach", "intention_carry", "pursuit_turn", "session_roundup", "look_back_",
             "orion_day_letter", "reminiscence_", "wonder")

_NOUNS = {
    "act": "an act", "chat_turn": "a chat turn", "turn": "a turn", "orion_want": "a want", "want": "a want",
    "pursuit": "a pursuit", "pursuit_step": "a pursuit step", "pursuit_moment": "a pursuit moment", "prime_thought": "a thought of Orion's",
    "curiosity_run": "a research run", "curiosity": "a research run", "curiosity_focus": "a research topic", "reverie_question": "a daydream question",
    "memory_episode": "a memory", "dream_day": "a night's dream", "dream_carry": "something carried from a dream", "day_letter": "a daily letter",
    "orion_day_letter": "a daily letter", "project_step": "a project step", "visual_run": "a picture run", "wiki": "a wiki page",
    "channel": "a message channel", "table": "a stored table", "personality_choice": "a recorded choice", "concept": "an idea",
    "retro_line": "a line from the game", "retro_play": "a game", "orion_ask": "a question card", "intention_close": "an ended intention",
}
# Records that name what they used (experience_use). A memory that quotes a want is made by the house, so it is not in here.
_OWN_VOICE = ("orion", "prime")  # said_by on a pursuit moment: Orion in a turn, or Orion's deeper thinking
_NAMERS = ("prime_thought", "curiosity_run", "visual_run", "reverie_question", "dream_day", "dream_carry", "retro_line")
_RUN_TAGS = ("curiosity_investigation", "curiosity_self_inquiry", "curiosity_outreach")
_WANT_DID = {
    "spoke": "Orion said a want", "changed": "Orion changed the want", "held": "Orion chose to hold on to the want",
    "met": "Orion said the want was met", "dropped": "Orion dropped the want", "rested": "Orion put the want to rest",
    "waiting": "Orion set a time or event to wait for", "trying": "Orion started trying", "still_open": "Orion said it is still open",
}
_WANT_STATE = {"active": "Still a live want.", "met": "Orion said it was met.", "dropped": "Orion dropped it."}
_STEP_DID = {
    "think": "Orion thought it through", "skill": "Orion used a skill", "try": "Orion tried something", "helpers": "Orion asked helpers",
    "ask": "Orion wrote a question to ask", "next_step": "Orion named the next step", "note": "Orion left a note",
    "broke_my_rule": "Orion said they broke their own rule",
}
_PURSUIT_STATE = {
    "open": "Open now.", "waiting": "Waiting, on a plan Orion set.", "paused": "Paused.", "starved": "Stopped for lack of room to run.",
    "finished": "Orion finished it.", "let_go": "Orion let it go.", "stopped": "It was stopped.",
}
_STEP_OUTCOME = {"worked": "Orion said it worked.", "did_not": "Orion said it did not work.", "cannot_tell": "Orion said they can not tell."}


def clean(text: Any, limit: int = WORDS_CHARS) -> Optional[str]:
    """Stored words, through the same unblinding an unlock snapshot uses. None when nothing is left to show."""
    if text is None or not str(text).strip():
        return None
    out, _cut = _sanitize_text(str(text))
    if out in ("(field missing)", "[redacted]"):
        return None
    return out if len(out) <= limit else out[:limit].rstrip() + "…"


def _kind(ref: str) -> str:
    return ref.split(":", 1)[0]


def noun(ref: str) -> str:
    k = _kind(ref)
    return _NOUNS.get(k) or ("a record of " + k.replace("_", " "))


def who_prompted(turn: Optional[Mapping[str, Any]]) -> dict[str, str]:
    """Who opened a turn, from its first stored line. Anything the line does not settle is "not known"."""
    if not turn:
        return {"key": "unknown", "label": "Not known", "note": "No record says how the first turn began."}
    source = str(turn.get("source") or "").strip()
    surface = turn.get("surface_context")
    if source == "chat":
        if (isinstance(surface, Mapping) and surface and surface.get("surface") != SMOKE_SURFACE
                and turn.get("chat_history_source") != GUEST_SOURCE):
            return {"key": "juniper", "label": "Juniper wrote first",
                    "note": "It began in a turn that answered a message you sent from Hub. That does not mean you asked for this very thing."}
        return {"key": "unknown", "label": "Not known", "note": "It began in a chat turn whose record does not say who sent the message."}
    if source.startswith("curiosity_"):  # a run can take up a question she asked, or be started by hand: the line says neither
        return {"key": "unknown", "label": "Not known",
                "note": "It began in a research run. Some of those runs take up a question you asked, and this record does not say which."}
    if source.startswith(_OWN_RUNS):
        return {"key": "orion", "label": "Orion started it",
                "note": "It began in one of Orion's own runs, and no message opened it. The house may have opened that run on a timer."}
    if source.startswith("consult"):
        return {"key": "unknown", "label": "Not known", "note": "It began when a coding session asked Orion something. No record says who was behind that."}
    return {"key": "unknown", "label": "Not known", "note": "The record of the first turn does not settle it."}


def _iso(t: Optional[datetime]) -> Optional[str]:
    return t.isoformat() if t else None


def _span(a: Optional[datetime], b: Optional[datetime]) -> str:
    if not a or not b or b <= a:
        return ""
    mins = (b - a).total_seconds() / 60
    if mins < 90:
        return f"{max(1, round(mins))} minute{'' if round(mins) <= 1 else 's'}"
    if mins < 60 * 48:
        return f"{int(mins // 60)} hour{'' if mins < 120 else 's'}"  # rounded down, so "24 hours" is a full day
    return f"{int(mins // 1440)} days"


def _n(count: int, one: str, many: Optional[str] = None) -> str:
    return f"{count} {one if count == 1 else (many or one + 's')}"


def _times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def _run_turns(ref: str) -> set[str]:
    """The turns a research run itself makes (services/orion-hub/scripts/curiosity_investigation.py names them this way).
    A run that said a want and names it at its end has not come back to it."""
    kind, _, ident = ref.partition(":")
    return {f"turn:{uuid5(NAMESPACE_URL, f'{tag}:{ident}')}" for tag in _RUN_TAGS} if kind == "curiosity_run" else set()


def _item(at: Optional[datetime], what: str, *, by: str = "orion", words: Any = None, because: Any = None, expected: Any = None,
          result: Any = None, house: str = "", added: str = "", unknown: str = "", refs: Iterable[str] = ()) -> dict[str, Any]:
    out = {"at": _iso(at), "what": what, "by": by, "house": house, "added": added, "unknown": unknown, "refs": [r for r in refs if r]}
    for key, val in (("words", words), ("because", because), ("expected", expected), ("result", result)):
        out[key] = clean(val)
    return out


def _want_items(want: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for e in want["history"]:
        action = str(e.get("action") or "")
        plan = as_time(str(e.get("wait_for") or "").removeprefix("at:"))
        out.append(_item(
            as_time(e.get("at")), _WANT_DID.get(action, "Orion wrote about the want"), words=e.get("words"), because=e.get("because"),
            house="The house gives Orion a place to say a want, and stamps the turn it was said in."
                  + (" One of Orion's measured needs had come up first." if e.get("from_need") else ""),
            added="The words, and the reason." if action == "spoke" else "The choice to go back to this want, and the reason.",
            unknown=("" if plan or not e.get("wait_for") else "What Orion is waiting for is a named event, and this page does not follow it."),
            refs=(f"orion_want:{e.get('event_id')}", f"turn:{e.get('turn_corr')}" if e.get("turn_corr") else "")))
    return out


def _pursuit_items(p: Mapping[str, Any], steps: list[Mapping[str, Any]], moments: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    pid = p["pursuit_id"]
    out = [_item(as_time(p.get("opened_at")), "Orion took it up", words=p.get("words"), because=p.get("why"),
                 house="The house gives Orion a way to open a pursuit: a thing to work on over several turns.",
                 added="What to pursue, and why.", refs=(f"pursuit:{pid}", f"turn:{p.get('opened_turn_id')}" if p.get("opened_turn_id") else ""))]
    for s in steps:
        ended = {"done": " Orion marked an earlier step done.", "dropped": " Orion dropped an earlier step.",
                 "answered": " It answered an earlier step."}.get(str(s.get("closed_as") or ""), "")
        out.append(_item(
            as_time(s.get("at")), _STEP_DID.get(str(s.get("kind")), "Orion added to the trail"), words=s.get("words"),
            because=s.get("because"), expected=s.get("expected"), result=s.get("result"),
            house="The trail keeps what Orion writes, and stamps the turn.",
            added=(_STEP_OUTCOME.get(str(s.get("outcome") or ""), "") + ended).strip() or "The step, in their own words.",
            unknown="" if s.get("result") or s.get("kind") in ("note", "next_step", "think") else "No result was written on this step.",
            refs=(f"pursuit_step:{s.get('step_id')}", f"turn:{s.get('turn_id')}" if s.get("turn_id") else "")))
    waiting: Optional[Mapping[str, Any]] = None
    for m in moments:
        verdict, said_by, at = str(m.get("verdict") or ""), str(m.get("said_by") or ""), as_time(m.get("at"))
        refs = (f"pursuit_moment:{m.get('moment_id')}", f"turn:{m.get('turn_id')}" if m.get("turn_id") else "")
        if verdict in ("opened", "turn_ended"):
            continue  # opened is the first item; the end of a turn is bookkeeping
        if verdict == "picked_up":
            if said_by == "orion":
                out.append(_item(at, "Orion picked it up again", because=m.get("because"), house="The pursuit was still on file.",
                                 added="Picking it up in this turn, and the reason.", refs=refs))
            else:
                after = ", after Orion had set the pursuit to wait" if waiting is not None and waiting.get("said_by") == "orion" else ""
                out.append(_item(at, "The house opened a turn to go on with it", by="house", house=f"The house opened this turn{after}.",
                                 added="Nothing yet: opening the turn is the house's act.", refs=refs))
        elif verdict == "waiting":
            waiting = m
            out.append(_item(at, "Orion set it aside for later", because=m.get("because"), house="A pursuit can wait for a time or for an event.",
                             added="When to go on, and why.", refs=refs) if said_by == "orion"
                       else _item(at, "It was set to wait", by="house", because=m.get("because"), refs=refs))
        elif verdict in ("finished", "let_go"):
            out.append(_item(at, "Orion finished it" if verdict == "finished" else "Orion let it go", because=m.get("because"),
                             house="Ending a pursuit is Orion's to do." if said_by in _OWN_VOICE else "",
                             added="The ending, and the reason." if said_by in _OWN_VOICE else "",
                             unknown="Nobody else has checked that it is really done." if verdict == "finished" else "",
                             by="orion" if said_by in _OWN_VOICE else "house", refs=refs))
        elif verdict in ("paused", "starved", "stopped"):
            who = {"juniper": "Juniper stopped it", "prime": "Orion's deeper thinking stopped it"}.get(said_by) if verdict == "stopped" else None
            out.append(_item(at, who or {"paused": "It was paused", "starved": "It found no room to run", "stopped": "It was stopped"}[verdict],
                             by="orion" if said_by in ("orion", "prime") else "juniper" if said_by == "juniper" else "house",
                             because=m.get("because"), refs=refs))
    return out


def _cite_item(row: Mapping[str, Any], target: str) -> dict[str, Any]:
    src = str(row["path_refs"][0])
    return _item(as_time(row.get("observed_at")), f"Later, {noun(src)} named {target} as something it used",
                 house="The house shows Orion recent records while they think, and asks which ones they used.",
                 added="Naming this one.", unknown="What they did with it is not on this link.", refs=(src,))


def _look_item(rows: list[Mapping[str, Any]], turn: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    tables = sorted({r.split(":", 1)[1] for row in rows for r in row["path_refs"] if r.startswith("table:")})
    return _item(max((t for t in (as_time(r.get("observed_at")) for r in rows) if t), default=as_time((turn or {}).get("at"))),
                 f"Orion opened {_n(len(tables), 'stored record')} directly: {', '.join(tables)}",
                 house="The setup for this turn did not offer " + ("this record." if len(tables) == 1 else "these records."),
                 added="Going to the record itself.", unknown="Whether they read it right is not recorded.",
                 refs=[r for row in rows for r in row["path_refs"]])


def checked_state(rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Only a source look can be checked. A story with several looks says the weakest true thing."""
    vals = [r.get("epistemic_verified") for r in rows if r.get("invariant") == "unprompted_drilldown"]
    if not vals or None in vals and False not in vals:
        n_yes = sum(v is True for v in vals)
        note = CHECKED["unknown"]
        if n_yes:
            note = f"Unknown in part: {n_yes} of {len(vals)} looks came with a read of the code that names the record. Nothing on file tests the rest."
        return {"key": "unknown", "label": "Unknown", "note": note}
    return ({"key": "yes", "label": "Checked", "note": CHECKED["yes"]} if False not in vals
            else {"key": "no", "label": "Not checked", "note": CHECKED["no"]})


def _details(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        out.append({"sighting_id": r.get("sighting_id"), "code_name": r["invariant"], "title": KINDS.get(r["invariant"], {}).get("title", r["invariant"]),
                    "setup": clean(r.get("scaffolding_account"), 600), "found": clean(r.get("surplus_summary"), 600),
                    "refs": list(r.get("path_refs") or ()), "observed_at": _iso(as_time(r.get("observed_at")))})
    return out


def _seed(rows: list[Mapping[str, Any]], wanted: Iterable[str]) -> Optional[str]:
    """The ref an invitation names. It must be a ref a sighting holds, or an approved unlock would find nothing."""
    held = {str(r["seed_ref"]) for r in rows} | {str(x) for r in rows for x in r["path_refs"]}
    return next((w for w in wanted if w in held), next((str(r["seed_ref"]) for r in rows), None))


def refs_to_read(sightings: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, None]]:
    """The ids the page must look up, by kind, in the order of the sightings: newest first, so a limit drops the oldest.
    Links nobody chose never ask for a row."""
    want: dict[str, dict[str, None]] = defaultdict(dict)
    for r in sightings:
        if is_blind_row(r):
            continue
        for ref in (r["seed_ref"], *(r.get("path_refs") or ())):
            kind, _, ident = str(ref).partition(":")
            if kind in ("want", "orion_want", "pursuit", "reverie_question"):
                want[kind].setdefault(ident)
            elif kind == "wiki" and r["invariant"] == "diachronic_reach" and ref == r["seed_ref"]:
                want[kind].setdefault(ident)
            elif kind == "turn" and (r["invariant"] == "unprompted_drilldown" or str(r["seed_ref"]).startswith("wiki:")):
                want[kind].setdefault(ident)
    return want


def build_moments(
    sightings: Iterable[Mapping[str, Any]],
    *,
    want_events: Iterable[Mapping[str, Any]] = (),
    pursuits: Iterable[Mapping[str, Any]] = (),
    steps: Iterable[Mapping[str, Any]] = (),
    pursuit_moments: Iterable[Mapping[str, Any]] = (),
    turns: Mapping[str, Mapping[str, Any]] | None = None,
    questions: Iterable[Mapping[str, Any]] = (),
    pages: Mapping[str, Mapping[str, Any]] | None = None,
    hidden: Iterable[str] = (),
) -> dict[str, Any]:
    """``{"stories": [...], "routine": [...], "blind_left_out": n}``. ``hidden`` marks a story; it never removes it or changes a count."""
    turns, pages, hidden = turns or {}, pages or {}, set(hidden)
    rows, blind = [], 0
    for r in sightings:
        if is_blind_row(r):
            blind += 1
            continue
        rows.append({**dict(r), "path_refs": [str(x) for x in (r.get("path_refs") or ())], "seed_ref": str(r["seed_ref"])})

    folded = {w["want_id"]: w for w in fold_wants([dict(e) for e in want_events])}
    want_of_event = {str(e.get("event_id")): wid for wid, w in folded.items() for e in w["history"]}
    by_pid = {str(p["pursuit_id"]): dict(p) for p in pursuits}
    steps_of, moments_of = defaultdict(list), defaultdict(list)
    for s in sorted(steps, key=lambda s: str(as_time(s.get("at")) or "")):
        steps_of[str(s["pursuit_id"])].append(s)
    for m in sorted(pursuit_moments, key=lambda m: str(as_time(m.get("at")) or "")):
        moments_of[str(m["pursuit_id"])].append(m)
    asked = {str(q["question_id"]): q for q in questions}

    # One story for each set of records Orion joined: the want a pursuit serves, and the wants and pages a step names.
    # Two things said in the same turn are not joined by that alone.
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    def join(a: str, b: str) -> None:
        a, b = sorted((root(a), root(b)))
        parent[b] = a

    for pid, p in by_pid.items():
        if str(p.get("want_id") or "") in folded:
            join(f"pursuit:{pid}", f"want:{p['want_id']}")
        for ref in (str(x) for s in steps_of[pid] for x in as_list(s.get("refs"))):
            kind, _, ident = ref.partition(":")
            if kind == "orion_want" and ident in want_of_event:
                join(f"pursuit:{pid}", f"want:{want_of_event[ident]}")
            elif kind == "page" and ident.partition("@")[0] in pages:
                join(f"pursuit:{pid}", f"wiki:{ident.partition('@')[0]}")
    members: dict[str, set[str]] = defaultdict(set)
    for one in (*(f"want:{w}" for w in folded), *(f"pursuit:{p}" for p in by_pid), *(f"wiki:{s}" for s in pages)):
        members[root(one)].add(one)

    def parts_of(mine: set[str]) -> list[set[str]]:
        """One set for each want in the story, with the pursuits that serve it. A pursuit that serves no want here is a part by itself."""
        parts = {m: {m} for m in mine if m.startswith("want:")}
        for m in (m for m in mine if m.startswith("pursuit:")):
            serves = f"want:{by_pid[m[8:]].get('want_id')}"
            parts.setdefault(serves if serves in mine else m, set()).add(m)
        return list(parts.values())

    def key_of_pursuit(pid: str) -> str:
        return root(f"pursuit:{pid}")

    def key_of(ref: str) -> Optional[str]:
        kind, _, ident = ref.partition(":")
        if kind == "want" and ident in folded:
            return root(ref)
        if kind == "orion_want" and ident in want_of_event:
            return root(f"want:{want_of_event[ident]}")
        if kind == "pursuit" and ident in by_pid:
            return key_of_pursuit(ident)
        if kind == "pursuit_step":
            return next((key_of_pursuit(pid) for pid, ss in steps_of.items() if pid in by_pid and any(s.get("step_id") == ident for s in ss)), None)
        return None

    claimed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    looks, wiki_rows, loops, rest = defaultdict(list), defaultdict(list), defaultdict(list), []
    for r in rows:
        if r["invariant"] == "unprompted_drilldown":
            looks[r["seed_ref"].partition(":")[2]].append(r)
            continue
        # A reach is about its seed. Its trail can run on into another story.
        own = [r["seed_ref"]] if r["invariant"] == "diachronic_reach" else r["path_refs"]
        keys = {k for k in map(key_of, own) if k}
        for k in keys:
            claimed[k].append(r)
        if keys:
            continue
        question = next((x.partition(":")[2] for x in r["path_refs"] if x.startswith("reverie_question:")), "")
        if r["invariant"] == "diachronic_reach" and r["seed_ref"].startswith("wiki:"):
            wiki_rows[r["seed_ref"].partition(":")[2]].append(r)
        elif r["invariant"] == "self_modeling_cycle" and question in asked:
            loops[question].append(r)
        else:
            rest.append(r)

    stories: list[dict[str, Any]] = []
    turn_story: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def add(key: str, group: str, *, title: Any, about: str, trail: list[dict[str, Any]], held: list[Mapping[str, Any]], why: str,
            began_in: Optional[Mapping[str, str]], ended: str, seeds: Iterable[str], marks: Iterable[str] = (), why_words: Any = None,
            also: Iterable[str] = (), parts: Iterable[set[str]] = (), one_turn: bool = False) -> dict[str, Any]:
        trail, seeds, parts = sorted(trail, key=lambda i: i["at"] or "9999"), list(seeds), list(parts)
        names = {key, *also, *seeds}
        # Juniper judged one thing, not a larger story that a step later joined it to. So a page hides itself only, and a story made of
        # ``parts`` is hidden only when each part is. Its key does not decide: that is the first name by its letters, and it changes when
        # a new pursuit joins. So hiding stores every name in ``hide_as``, and a part is hidden by any one of its names.
        hide_as = set().union(*parts) or {key}
        hid = {n for n in hidden & names if n == key or not n.startswith("wiki:")}
        if not all(part & hidden for part in parts):
            hid = set()
        story = {
            "key": key, "group": group, "title": clean(title, 280) or "No words were kept for this one", "about": about,
            "reason": clean(why_words, 400), "one_turn": one_turn, "marks": list(marks), "why_here": why,
            "prompted": dict(began_in or who_prompted(None)), "ended": ended, "trail": trail, "held": list(held),
            "seed_ref": _seed(list(held), seeds), "names": sorted(names), "hide_as": sorted(hide_as), "hidden": bool(hid), "hidden_as": sorted(hid),
        }
        stories.append(story)
        for t in {x.partition(":")[2] for i in trail for x in i["refs"] if x.startswith("turn:")}:
            turn_story[t].append(story)
        return story

    def page_items(slug: str) -> tuple[list[dict[str, Any]], int, list[str]]:
        """(the page's life, how many times it was rewritten, the later turns it was opened in)."""
        page = pages[slug]
        written, author, versions = as_time(page.get("updated_at")), str(page.get("turn_id") or ""), list(page.get("versions") or ())
        start = min([t for t in (as_time(v.get("written_at")) for v in versions) if t] + ([written] if written else []), default=None)
        opened = {x.partition(":")[2] for r in wiki_rows[slug] for x in r["path_refs"][1:2] if x.startswith("turn:")} - {author}
        # Only a turn that began well after the page was first written is a return to it.
        back = sorted(t for t in opened if start and as_time((turns.get(t) or {}).get("at")) and as_time(turns[t]["at"]) - start >= LATER)
        items = [_item(as_time(v.get("written_at")), f"Orion saved version {v.get('version')} of the page", house="The house keeps old versions.",
                       added="The page.", refs=(f"wiki:{slug}",)) for v in versions]
        items.append(_item(written, "Orion saved the page as it stands now" if versions else "Orion saved a page",
                           words=f"{page.get('title') or slug}\n{page.get('body') or ''}", house="The house gives Orion a wiki to write in.",
                           added="Saving it. A page can also hold someone else's words.",
                           refs=(f"wiki:{slug}", f"turn:{author}" if author else "")))
        items += [_item(as_time(turns[t]["at"]), "In a later turn, Orion opened the page again", house="The page was there to open.", added="Opening it.",
                        unknown="What they took from it is not recorded.", refs=(f"turn:{t}",)) for t in back]
        return items, len(versions), back

    for key in sorted(claimed):
        held = claimed[key]
        mine = members[root(key)]
        said = sorted((folded[m[5:]] for m in mine if m.startswith("want:")), key=lambda w: str(as_time(w["origin"].get("at")) or ""))
        pids = sorted((m[8:] for m in mine if m.startswith("pursuit:")), key=lambda p: str(as_time(by_pid[p].get("opened_at")) or ""))
        slugs = sorted(m[5:] for m in mine if m.startswith("wiki:"))
        trail = [i for w in said for i in _want_items(w)] + [i for p in pids for i in _pursuit_items(by_pid[p], steps_of[p], moments_of[p])]
        for slug in slugs:
            trail += page_items(slug)[0]
            held = held + wiki_rows.pop(slug, [])
        began = min((t for t in (as_time(i["at"]) for i in trail) if t), default=None)
        own_turns = {x for i in trail for x in i["refs"] if x.startswith("turn:")}
        cites = [r for r in held if r["invariant"] == "topology_divergence" and len(r["path_refs"]) == 2
                 and key_of(r["path_refs"][1]) == key and _kind(r["path_refs"][0]) in _NAMERS and not (_run_turns(r["path_refs"][0]) & own_turns)
                 and began and (as_time(r.get("observed_at")) or began) - began >= LATER]
        cite_items = [_cite_item(r, "this want" if _kind(r["path_refs"][1]) in ("want", "orion_want") else "this pursuit") for r in cites]
        first = min(([(as_time(w["origin"].get("at")), w["origin"].get("turn_corr")) for w in said[:1]])
                    + [(as_time(by_pid[p].get("opened_at")), by_pid[p].get("opened_turn_id")) for p in pids[:1]], key=lambda x: str(x[0] or ""))

        def carried(turn: Any, at: Any) -> bool:
            """Not in the sitting it began in: another turn, or an hour or more later."""
            at = as_time(at)
            return bool((turn and first[1] and str(turn) != str(first[1])) or (at and first[0] and at - first[0] >= LATER))

        later = [e for w in said for e in w["history"][1:] if carried(e.get("turn_corr"), e.get("at"))]
        all_steps = [s for p in pids for s in steps_of[p]]
        went_on = bool(later or any(carried(by_pid[p].get("opened_turn_id"), by_pid[p].get("opened_at")) for p in pids)
                       or any(carried(s.get("turn_id"), s.get("at")) for s in all_steps)
                       or any(m.get("verdict") in ("picked_up", "finished", "let_go") and m.get("said_by") in _OWN_VOICE
                              and carried(m.get("turn_id"), m.get("at")) for p in pids for m in moments_of[p]))
        if not went_on and not cite_items:
            rest += held
            continue
        changed = any(e.get("action") == "changed" for w in said for e in w["history"][1:]) or any(
            s.get("outcome") == "did_not" or s.get("kind") == "broke_my_rule" for s in all_steps)
        lead = by_pid[pids[-1]] if pids else None
        want = said[0] if said else None
        last_state = _PURSUIT_STATE.get(str(lead.get("state")), "") if lead else _WANT_STATE.get(str(want["current"].get("status")), "")
        # The sentence counts only what Orion did with it. A later naming is told apart, with its own time.
        did = [t for t in (as_time(i["at"]) for i in trail if i["by"] == "orion" and not any(x.startswith("wiki:") for x in i["refs"])) if t]
        over = _span(min(did), max(did)) if did else ""
        cited_at = max((t for t in (as_time(i["at"]) for i in cite_items) if t), default=None)
        on = f", the last one {_span(began, cited_at)} on" if _span(began, cited_at) else ""
        if pids:
            why = "Orion said a want" if want else "Orion took this up"
            if all_steps:
                n_turns = len({str(s["turn_id"]) for s in all_steps if s.get("turn_id")})
                why += (", took it up" if want else "") + f" and wrote {_n(len(all_steps), 'step')}" + (f" in {_n(n_turns, 'turn')}" if n_turns else "")
            elif want:
                why += " and took it up"
            why += f", over {over}." if over else "."
        elif later:
            why = f"Orion went back to this want {_times(len(later))} after saying it" + (f", over {over}." if over else ".")
        else:
            why = f"After Orion said this want, {_n(len(cite_items), 'later thought or run', 'later thoughts or runs')} named it as something they used{on}."
        if cite_items and (pids or later):
            why += f" It was also named {_times(len(cite_items))} by later thoughts or runs{on}."
        trail += cite_items
        add(key, "carried" if went_on else "came_back", title=(want["current"].get("words") if want else lead.get("words")),
            about="A want that became a pursuit" if want and pids else "A want" if want else "A pursuit", trail=trail, held=held, why=why,
            began_in=who_prompted(turns.get(str(first[1] or ""))), ended=last_state,
            seeds=[*(f"pursuit:{p}" for p in reversed(pids)), *(f"want:{w['want_id']}" for w in said),
                   *(f"orion_want:{e.get('event_id')}" for w in said for e in w["history"])],
            marks=(["Changed or corrected"] if changed else []), also=mine, parts=parts_of(mine),
            why_words=(want["origin"].get("because") if want else lead.get("why")))

    for qid in sorted(loops):
        q, held = asked[qid], loops[qid]
        a, b = as_time(q.get("created_at")), as_time(q.get("outcome_at"))
        if not (a and b and b - a >= LATER):
            rest += held
            continue
        out = q.get("outcome") if isinstance(q.get("outcome"), Mapping) else {}
        found = out.get("continue_note") or out.get("finding_excerpt")
        trail = [
            _item(as_time(q.get("created_at")), "Orion asked a question while daydreaming", words=q.get("question"), because=q.get("why"),
                  house="The house runs the daydream on a timer and picks what to start from.", added="The question, and why it matters to them.",
                  refs=(f"reverie_question:{qid}",)),
            _item(as_time(q.get("outcome_at")), "A research run of Orion's looked into it, and named the question", words=found,
                  house="The house handed the question to the run.", added="What they looked into and wrote down.",
                  unknown="Whether the answer is right is not recorded.", refs=[x for r in held for x in r["path_refs"] if x.startswith("curiosity_run:")])]
        add(f"question:{qid}", "came_back", title=q.get("question"), about="A question", trail=trail, held=held, why_words=q.get("why"),
            why=f"Orion asked this while daydreaming, and a later run of theirs went back to it {_span(a, b)} on.",
            began_in={"key": "orion", "label": "Orion started it", "note": "It is a question from Orion's own daydreaming. The house runs that on a timer."},
            ended="", seeds=(f"reverie_question:{qid}",))

    for slug in sorted(wiki_rows):
        held = wiki_rows[slug]
        if slug not in pages:
            rest += held
            continue
        trail, n_rewrites, back = page_items(slug)
        author = str(pages[slug].get("turn_id") or "")
        homes = list(turn_story.get(author, ())) if author else []
        if homes:  # written in a turn of a story already told: part of that story
            for story in homes:
                story["trail"] = sorted([*story["trail"], *trail], key=lambda i: i["at"] or "9999")
                story["held"] += held
            continue
        if not (back or n_rewrites):
            rest += held
            continue
        add(f"wiki:{slug}", "carried" if n_rewrites else "came_back", title=pages[slug].get("title"), about="A wiki page", trail=trail, held=held,
            why=(f"Orion rewrote this page {_times(n_rewrites)}." if n_rewrites else "Orion saved this page and opened it again in a later turn."),
            began_in=who_prompted(None if n_rewrites else turns.get(author)),  # an old version does not keep its turn
            ended="", seeds=(f"wiki:{slug}",), marks=(["Changed or corrected"] if n_rewrites else []))

    # A look at a source joins the story whose turn it was made in. With no such story it is one of its own.
    for tid in sorted(looks):
        held, turn = looks[tid], turns.get(tid)
        homes = list(turn_story.get(tid, ()))
        for story in homes:
            item = _look_item(held, turn)
            item["what"] = "In one of these turns, " + item["what"]
            story["trail"] = sorted([*story["trail"], item], key=lambda i: i["at"] or "9999")
            story["held"] += held
        if homes:
            continue
        said = [i for w in folded.values() for i in _want_items(w) if f"turn:{tid}" in i["refs"]]
        prompted = who_prompted(turn)
        opened_tables = sorted({x.split(":", 1)[1].replace("_", " ") for r in held for x in r["path_refs"] if x.startswith("table:")})
        n_tables = len(opened_tables)
        reply = _item(as_time((turn or {}).get("replied_at")), "Orion replied", words=(turn or {}).get("response"), refs=(f"turn:{tid}",),
                      added="The reply.", unknown="" if (turn or {}).get("response") else "The words of the reply were not found.")
        opened = _item(as_time((turn or {}).get("at")), "You sent a message" if prompted["key"] == "juniper" else "The turn began",
                       by="juniper" if prompted["key"] == "juniper" else "house",
                       words=(turn or {}).get("prompt") if prompted["key"] == "juniper" else None, refs=(f"turn:{tid}",))
        look = _look_item(held, turn)
        add(f"turn:{tid}", "checked", about="One turn",
            title=("While answering you" if prompted["key"] == "juniper" else "In one turn") + f", Orion opened {', '.join(opened_tables)}", one_turn=True,
            trail=[opened, look, *said, *([reply] if turn else [])], held=held, began_in=prompted, ended="",
            why_words=opened["words"],
            why=f"In this turn Orion opened {_n(n_tables, 'stored record')} that the setup had not offered.", seeds=(f"turn:{tid}",))

    for s in stories:  # after every join, so a story's dates cover its whole trail
        held, one_turn = s.pop("held"), s.pop("one_turn")
        own = [t for t in (as_time(i["at"]) for i in s["trail"] if i["by"] == "orion") if t]
        a, b = (min(own), max(own)) if own else (None, None)
        s.update(started_at=_iso(a), last_at=_iso(b), span="" if one_turn else _span(a, b), ran_a_day=bool(not one_turn and own and b - a >= LONG))
        s["checked"] = checked_state(held)
        s["kinds"] = [k for k in KINDS if any(r["invariant"] == k for r in held)]
        s["details"] = _details(held)
    newest = lambda s: as_time(s["last_at"]) or datetime(1970, 1, 1, tzinfo=timezone.utc)  # noqa: E731
    stories.sort(key=lambda s: s["key"])
    stories.sort(key=newest, reverse=True)
    stories.sort(key=lambda s: (_GROUP_RANK[s["group"]], not s["ran_a_day"]))
    return {"stories": stories, "routine": merge_routine(rest), "blind_left_out": blind}


def merge_routine(rows: Iterable[Mapping[str, Any]], *, per_kind: int = ROUTINE_ROWS_PER_KIND) -> list[dict[str, Any]]:
    """One row per link, however many names it was found under, put together by the two kinds of record it joins."""
    links: dict[tuple[str, ...], dict[str, Any]] = {}
    for r in rows:
        refs = tuple(r["path_refs"]) or (r["seed_ref"],)
        link = links.setdefault(refs, {"refs": list(refs), "at": None, "code_names": [], "found": []})
        at = as_time(r.get("observed_at"))
        if at and (link["at"] is None or at > link["at"]):
            link["at"] = at
        if r["invariant"] not in link["code_names"]:
            link["code_names"].append(r["invariant"])
            link["found"].append(clean(r.get("surplus_summary"), 400))
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for link in links.values():
        a, b = link["refs"][0], link["refs"][-1]
        label = ("One message channel moved just after another" if _kind(a) == _kind(b) == "channel"
                 else (noun(a)[0].upper() + noun(a)[1:]) + " points at " + (noun(b) if _kind(a) != _kind(b) else "another"))
        by_pair[label].append(link)
    few = [label for label, items in by_pair.items() if len(items) < FEW]
    if len(few) > 1:  # a long tail of small kinds is one list, and each row says what it is
        by_pair["Everything else"] = [{**i, "label": label} for label in few for i in by_pair.pop(label)]
    out = []
    for label, items in by_pair.items():
        items.sort(key=lambda i: (i["at"] or datetime(1970, 1, 1, tzinfo=timezone.utc), i["refs"]), reverse=True)
        out.append({"label": label, "count": len(items), "rows": [{**i, "at": _iso(i["at"])} for i in items[:per_kind]]})
    out.sort(key=lambda g: (g["label"] == "Everything else", -g["count"], g["label"]))
    return out
