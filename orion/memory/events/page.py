"""The local page where Juniper corrects the test stories. No commands to remember and no JSON to edit.

Standard library only. The page is served from this host, every address on it starts with a random token, and
nothing is loaded from anywhere else. All story text is escaped. It works without JavaScript; the small script
only hides boxes a link does not use and warns before unsaved work is lost.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import secrets
import threading
import uuid
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterable, Mapping, Optional, Sequence
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from orion.memory.episode.validate import DEFAULT_TZ
from orion.memory.events import runner
from orion.memory.events.checks import her_words, link_id_for, quote_in_turn
from orion.memory.events.store import KINDS, FirstCause, GoldStore, InputStore, Refused, StoryPlan, held_out_outcomes, lock, lock_problems, unanswered
from orion.schemas.memory_event import (
    EVENT_PREFIX,
    MAX_ACCOUNT_SENTENCES,
    AccountSentenceV1,
    EventGraphV1,
    EventLinkV1,
    MemoryEventV1,
    StoryConversationV1,
    StoryInputV1,
    is_event,
)

MAX_BODY = 4_000_000
TAILNET = ipaddress.ip_network("100.64.0.0/10")   # Tailscale's addresses. What travels between them is encrypted
JUDGE_AT_ONCE = 10
KIND_WORDS = {
    "several_chats": "One event told over several chats",
    "two_similar": "Two similar events that must stay apart",
    "two_in_one_chat": "One chat with two events in it",
    "no_event": "Nothing in it is an event",
    "cause_stated": "I said why something happened",
    "cause_tempting": "It is tempting to guess a reason, but I did not give one",
}
PART_WORDS = {"held_out": "Hold it back for the real test", "tuning": "Use it for tuning"}
RELATION_WORDS = {"led_to": "led to", "involved": "was involved in", "at": "happened at", "meant": "says what this meant:"}
ROLE_WORDS = {"did": "did something", "received": "it was done to or for them", "affected": "was affected", "present": "was there"}
FIRST_WORDS = {"led_to": RELATION_WORDS["led_to"], "meant": RELATION_WORDS["meant"]}
FIRST_CAUSES = 6   # lines for causes on the first grouping page
GROUPS = tuple(f"Event {n}" for n in "ABCDEFGH")
NO_CAUSES = "I looked, and I see no cause and no meaning in this chat"
BASIS_WORDS = {"juniper_words": "I said so, in these words", "orion_reading": "I did not say so, but it is right"}
QUESTION_WORDS = {
    "quote_does_not_say_it": "My words do not say this",
    "unlabelled_cause": "It gives a reason or a meaning I did not give, and does not start with I think",
    "wrong_name_or_pronoun": "A name is wrong, or a he, she, they or it (for a person, an animal or Orion)",
}
NOTHING_WRONG = "I read this, and nothing in it is wrong"
ROW_WORDS = {
    "builds_that_failed": "Builds that failed",
    "blended_events": "Two different events mixed into one",
    "events_in_a_story_with_none": "Events made in a story where nothing happened",
    "quotes_not_in_chat": "Quotes that are not in the chat",
    "wrong_names_or_pronouns": "Wrong names or pronouns",
    "inferred_as_hers_or_unlabelled_cause": "Guesses shown as your words, or reasons nobody gave",
    "details_in_right_event": "Details put in the right event",
    "links_correct": "Links that are right",
    "led_to_correct": "Causes that are right",
    "causes_and_meanings_found": "Your causes and meanings that were found",
    "beats_one_conversation_one_event": "Better than treating each chat as one event",
}
VERDICT_WORDS = {"PASS": "It passed.", "FAIL": "It did not pass.", "NEEDS_JUDGEMENT": "It waits for your answers."}
LINK_HELP = {
    "led_to": "A cause joins events and details.",
    "involved": "Someone was involved in an event, not in a detail, and you need to say how.",
    "at": "An event happened at a place.",
    "meant": "A meaning goes from a detail where someone says it, to an event or another detail.",
}

STYLE = """
body{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:0 auto;padding:1rem;color:#222;background:#faf9f7}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:.8rem 1rem;margin:.8rem 0}
.chat{white-space:pre-wrap;overflow-wrap:anywhere}.who{font-weight:600}.dim{color:#666;font-size:.9rem}
.bad{background:#fdecea;border-color:#e0a29b}.good{background:#eaf6ec;border-color:#9fceab}
input[type=text],textarea,select{font:inherit;width:100%;box-sizing:border-box;padding:.35rem;margin:.15rem 0}
textarea{min-height:3.2rem}label{display:block}.inline label{display:inline-block;margin-right:.9rem}
fieldset{border:0;padding:0;margin:0}[hidden]{display:none}
button{font:inherit;padding:.5rem 1rem;margin:.4rem .5rem .4rem 0;border-radius:6px;border:1px solid #888;background:#fff;cursor:pointer}
button.main{background:#245c3a;color:#fff;border-color:#245c3a}
.bar{position:sticky;bottom:0;background:#faf9f7;border-top:1px solid #ddd;padding:.3rem 0}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.3rem .5rem;border-bottom:1px solid #eee;vertical-align:top;overflow-wrap:anywhere}
@media(max-width:600px){.stories th{display:none}.stories td{display:block;border:0;padding:.1rem 0}.stories tr{display:block;border-bottom:1px solid #ddd;padding:.5rem 0}}
"""
SCRIPT = """
document.querySelectorAll('[data-link]').forEach(function(box){
  var rel=box.querySelector('[data-rel]');
  function show(){
    box.querySelectorAll('[data-for]').forEach(function(x){x.hidden=x.dataset.for!==rel.value});
  }
  rel.addEventListener('change',show);show();
});
var dirty=document.body.dataset.unsaved==='1';
document.querySelectorAll('form').forEach(function(f){
  f.addEventListener('input',function(){dirty=true});
  f.addEventListener('submit',function(){dirty=false});
});
window.addEventListener('beforeunload',function(ev){if(dirty){ev.preventDefault();ev.returnValue=''}});
"""


def e(value: Any) -> str:
    return escape(str(value if value is not None else ""), quote=True)


def options(choices: Iterable[tuple[str, str]], chosen: Optional[str]) -> str:
    return "".join(f'<option value="{e(v)}"{" selected" if v == (chosen or "") else ""}>{e(t)}</option>' for v, t in choices)


def tick(name: str, value: str, words: str, on: bool = False) -> str:
    return f'<label><input type="checkbox" name="{e(name)}" value="{e(value)}"{" checked" if on else ""}> {e(words)}</label>'


def listed(items: Iterable[str]) -> str:
    return "<ul>" + "".join(f"<li>{e(i)}</li>" for i in items) + "</ul>"


def short(text: str, n: int = 90) -> str:
    return text if len(text) <= n else text[: n - 3].rstrip() + "..."


# --- the editor's state: plain values, so that what she typed is never lost to an error --------------------


def state_from_graph(story: StoryInputV1, graph: Optional[EventGraphV1]) -> dict[str, Any]:
    graph = graph or EventGraphV1()
    where, parent = graph.event_of(), graph.parent_of()
    return {
        "place": {d.ref: where.get(d.ref) or ("none" if d.ref in graph.not_in_event else "") for d in story.details},
        "times": {k.from_ref: k for k in graph.links if k.relation == "part_of" and k.happened_at},
        "wrong_times": [],
        "events": [{"id": ev.event_id, "title": ev.title, "inside": parent.get(ev.event_id, ""),
                    "account": [{"text": s.text, "cites": list(s.cites), "links": list(s.links)} for s in ev.account]}
                   for ev in graph.events],
        "links": [{"key": k.link_id, "from": k.from_ref, "relation": k.relation, "to": k.to_ref, "role": k.role or "",
                   "held_by": k.held_by or "", "basis": k.basis, "quote": k.quote or ""}
                  for k in graph.links if k.relation != "part_of"],
    }


def state_from_form(story: StoryInputV1, form: dict[str, list[str]], before: dict[str, Any]) -> dict[str, Any]:
    def one(name: str) -> str:
        return (form.get(name) or [""])[0].strip()

    place, times, wrong_times = {}, {}, []
    for i, d in enumerate(story.details):
        place[d.ref] = one(f"place{i}")
        if one(f"notime{i}"):
            wrong_times.append(d.ref)
        elif d.ref in before["times"]:
            times[d.ref] = before["times"][d.ref]
    events, gone = [], set()
    i = 0
    while f"ev{i}_id" in form:
        ref = one(f"ev{i}_id")
        if one(f"ev{i}_delete"):
            gone.add(ref)
        elif is_event(ref):
            account = [{"text": one(f"ev{i}_s{j}_text"), "cites": form.get(f"ev{i}_s{j}_cites", []),
                        "links": form.get(f"ev{i}_s{j}_links", [])}
                       for j in range(MAX_ACCOUNT_SENTENCES) if one(f"ev{i}_s{j}_text")]
            events.append({"id": ref, "title": one(f"ev{i}_title"), "inside": one(f"ev{i}_inside"), "account": account})
        i += 1
    if title := one("new_event"):
        events.append({"id": EVENT_PREFIX + str(uuid.uuid4()), "title": title, "inside": "", "account": []})
    for ev in events:
        ev["inside"] = "" if ev["inside"] in gone else ev["inside"]
    links = []
    i = 0
    while f"lk{i}_relation" in form:
        link = {k: one(f"lk{i}_{k}") for k in ("key", "from", "relation", "to", "role", "held_by", "basis", "quote")}
        if not one(f"lk{i}_delete") and (link["from"] or link["to"] or link["quote"]) and not gone & {link["from"], link["to"]}:
            links.append(link)
        i += 1
    return {"place": {d: "" if p in gone else p for d, p in place.items()}, "times": times, "wrong_times": wrong_times,
            "events": events, "links": links}


def graph_from_state(story: StoryInputV1, state: dict[str, Any]) -> tuple[Optional[EventGraphV1], list[str]]:
    """(the graph, []) or (None, what is wrong in plain words)."""
    problems: list[str] = []
    ids = {ev["id"] for ev in state["events"]}
    links: list[EventLinkV1] = []
    new_id: dict[str, str] = {}   # the link's id on the page -> its id now that its ends may have changed

    def part_of(member: str, event: str, time: Optional[EventLinkV1] = None) -> None:
        fields = {"from_ref": member, "relation": "part_of", "to_ref": event}
        when = ({k: getattr(time, k) for k in ("happened_at", "happened_precision", "time_quote")} if time
                else {} if is_event(member) else {"happened_precision": "unknown"})
        links.append(EventLinkV1(link_id=link_id_for(fields), basis="orion_reading", **fields, **when))

    for d, p in state["place"].items():
        if p in ids:
            part_of(d, p, state["times"].get(d))
        elif p not in ("", "none"):
            problems.append("A detail points at an event that is gone. Choose again.")
    insiders = {ev["id"] for ev in state["events"] if ev["inside"]}
    for ev in state["events"]:
        if not ev["title"]:
            problems.append("Every event needs a name.")
        if ev["inside"] and (ev["inside"] in insiders or ev["inside"] not in ids):
            problems.append(f'"{ev["title"]}" can only be inside an event that is not itself inside another one.')
        elif ev["inside"]:
            part_of(ev["id"], ev["inside"])
    for n, k in enumerate(state["links"], start=1):
        quote, relation, hers = k["quote"] or None, k["relation"], k["basis"] == "juniper_words"
        turn = next((t for t in story.turns if quote and (her_words(quote, t) if hers else quote_in_turn(quote, t))), None)
        if hers and quote is None:
            problems.append(f'Link {n}: copy your words from the chat, or choose "{BASIS_WORDS["orion_reading"]}".')
            continue
        if quote and turn is None:
            where = "your messages" if hers else "the chat"
            problems.append(f'Link {n}: "{short(quote)}" is not in {where}. Copy it exactly, at least three words.')
            continue
        fields = {"from_ref": k["from"], "relation": relation, "to_ref": k["to"],
                  "role": (k["role"] or None) if relation == "involved" else None,
                  "held_by": (story.juniper.ref if hers else k["held_by"] or story.juniper.ref) if relation == "meant" else None}
        try:
            link = EventLinkV1(link_id=link_id_for(fields), basis=k["basis"], quote=quote,
                               turn_id=turn.turn_id if turn else None, **fields)
        except ValidationError:
            problems.append(f"Link {n}: these two do not fit together. {LINK_HELP.get(relation, '')}")
            continue
        if link.link_id in new_id.values():
            problems.append(f"Link {n} is there twice.")
            continue
        links.append(link)
        new_id[k["key"] or f"new{n}"] = link.link_id

    parent = {ev["id"]: ev["inside"] for ev in state["events"] if ev["inside"]}
    events = []
    for ev in state["events"]:
        inside = {d for d, p in state["place"].items() if ev["id"] in (p, parent.get(p))}
        account = []
        for s in ev["account"]:
            cites = [c for c in s["cites"] if c in inside]   # a detail that moved away no longer supports the sentence
            if not cites:
                problems.append(f'In "{ev["title"]}", tick which details this sentence comes from: "{short(s["text"])}"')
                continue
            account.append(AccountSentenceV1(text=s["text"], cites=cites, links=[new_id[x] for x in s["links"] if x in new_id]))
        if ev["title"]:
            events.append(MemoryEventV1(event_id=ev["id"], title=ev["title"], account=account))
    if problems:
        return None, problems
    try:
        return EventGraphV1(events=events, links=links, not_in_event=[d for d, p in state["place"].items() if p == "none"]), []
    except ValidationError:
        return None, ["Something here does not fit together. Check which event is inside which."]


# --- the pages ---------------------------------------------------------------------------------------------


class Page:
    """Turns a request into (status, html) or (303, address). No sockets here, so tests can call it."""

    def __init__(self, inputs: InputStore, gold: GoldStore, token: str, tz_name: str = DEFAULT_TZ):
        self.inputs, self.gold, self.token, self.tz = inputs, gold, token, ZoneInfo(tz_name)
        self.base = f"/{token}"
        self._lock = threading.Lock()

    def knows(self, path: str) -> bool:
        """The address starts with the token."""
        try:
            parts = [p for p in urlsplit(path).path.split("/") if p]
        except ValueError:   # not an address at all
            return False
        return bool(parts) and hmac.compare_digest(parts[0].encode(), self.token.encode())

    def handle(self, method: str, path: str, form: dict[str, list[str]]) -> tuple[int, str]:
        if not self.knows(path):
            return 404, self._frame("Not found", "<p>This address is not complete. Use the whole address that was printed.</p>")
        where, story_id = [p for p in urlsplit(path).path.split("/") if p][1:], ""
        if len(where) == 2 and where[0] == "story" and where[1] in self.inputs.ids():
            where, story_id = ["story"], where[1]
        with self._lock:
            try:
                if method == "GET":
                    if not where:
                        return 200, self._home()
                    if where == ["choose"]:
                        return 200, self._choose()
                    if where == ["judge"]:
                        return 200, self._judge()
                    if where == ["judge", "finish"]:
                        return 200, self._judge(finish=True)
                    if story_id:
                        return 200, self._story(story_id)
                else:
                    if where == ["choose"]:
                        return self._post_choose(form)
                    if where == ["lock"]:
                        lock(self.inputs, self.gold)
                        return 303, self.base + "/"
                    if where == ["judge"]:
                        return self._post_judge(form)
                    if story_id:
                        return self._post_story(story_id, form)
            except Refused as exc:
                return 409, self._frame("Not now", f'<div class="card bad">{e(exc)}</div>{self._back()}')
        return 404, self._frame("Not found", f"<p>There is no such page.</p>{self._back()}")

    def _back(self) -> str:
        return f'<p><a href="{self.base}/">Back to the list</a></p>'

    def _frame(self, title: str, body: str, *, unsaved: bool = False) -> str:
        return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                f'<title>{e(title)}</title><style>{STYLE}</style></head><body data-unsaved="{int(unsaved)}">'
                f"<h1>{e(title)}</h1>{body}<script>{SCRIPT}</script></body></html>")

    def _day(self, c: StoryConversationV1) -> str:
        return f"{c.started_at.astimezone(self.tz):%A %d %B %Y, %H:%M}"

    def _chat(self, c: StoryConversationV1) -> str:
        out = [f"<h3>{e(self._day(c))}</h3>"]
        for t in sorted(c.turns, key=lambda t: t.created_at):
            when = f'<span class="dim">{t.created_at.astimezone(self.tz):%H:%M}</span>'
            if t.prompt:
                out.append(f'<p class="chat">{when} <span class="who">You:</span> {e(t.prompt)}</p>')
            out.append(f'<p class="chat">{when} <span class="who">Orion:</span> {e(t.response)}</p>')
        return "".join(out)

    # -- the list

    def _status(self, story_id: str, plan: Optional[StoryPlan]) -> str:
        done = self.gold.gold(story_id)
        if self.gold.is_locked(story_id):
            return "Locked for the test"
        if done:
            return "Right" if done.right else "Started"
        if plan and plan.group_first and not self.gold.blank(story_id):
            return "Waiting for you to group it, before a draft is made"
        return "Has a draft, waiting for you" if self.gold.draft(story_id) else "No draft yet. Wait for one, or start by hand"

    def _home(self) -> str:
        plans = {p.story_id: p for p in self.gold.plans()}
        ledger = self.gold.ledger()
        rows = []
        for story_id in self.inputs.ids():
            plan, story = plans.get(story_id), self.inputs.load(story_id)
            what = (PART_WORDS[plan.part] + (f": {KIND_WORDS[plan.kind]}" if plan.kind else "")) if plan else ""
            size = f"{len(story.conversations)} chat(s), {len(story.details)} details"
            rows.append(f'<tr><td><a href="{self.base}/story/{e(story_id)}">{e(story_id)}</a></td>'
                        f'<td>{e(self._day(story.conversations[0]))}<br><span class="dim">{size}</span></td>'
                        f"<td>{e(what)}</td><td>{e(self._status(story_id, plan))}</td></tr>")
        body = ["<p>Pick ten stories, check how each one is put together, then lock them. The builder is measured against your version.</p>",
                f'<p><a href="{self.base}/choose">Choose a story from your chats</a></p>']
        if rows:
            body.append('<table class="stories"><tr><th>Story</th><th>When</th><th>Used for</th><th>Where it is</th></tr>' + "".join(rows) + "</table>")
        if runner.waiting_run(self.gold):
            body.append(f'<div class="card bad"><a href="{self.base}/judge">The builder has answered. Some of it needs your eye</a></div>')
        problems = lock_problems(self.inputs, self.gold)
        body.append("<h2>Lock the stories</h2>")
        if (runs := held_out_outcomes(ledger)) and runs[-1]["verdict"] == "PASS":
            body.append("<p>The builder passed. Six new stories are only needed if it is changed.</p>")
        body.append(f"<p>Before they can be locked:</p>{listed(problems)}" if problems else
                    f'<form method="post" action="{self.base}/lock"><p>Everything is ready. After this the six held-out stories cannot be changed. '
                    'Check first that no tuning story is about the same event as a held-out one. The builder is shown events from the tuning stories, and joining one counts as a mistake. The same goes for two tuning stories.</p>'
                    f'{self._could_be_the_same()}'
                    '<button class="main">Lock them</button></form>')
        results = [x for x in ledger if x["what"] in ("finished", "judged")]
        if results:
            body.append("<h2>Last result</h2>" + self._result(results[-1]))
        return self._frame("Event stories", "".join(body))

    def _could_be_the_same(self) -> str:
        """Tuning stories next to every story that is offered their events, when both are about the same person or place."""
        about, plans = {}, [p for p in self.gold.plans() if not self.gold.is_locked(p.story_id)]
        for p in plans:
            story = self.inputs.load(p.story_id)
            used = {r for d in story.details for r in d.things}
            about[p.story_id] = {t.ref: t.name for t in story.things if t.ref in used and t.role not in ("juniper", "orion")}
        pairs = []
        for i, a in enumerate(plans):
            for b in plans[i + 1:]:
                if "tuning" in (a.part, b.part) and (both := about[a.story_id].keys() & about[b.story_id].keys()):
                    pairs.append(f"{a.story_id} and {b.story_id}: {', '.join(sorted(about[a.story_id][r] for r in both))}")
        if not pairs:
            return "<p>No two of them share a person or a place. They could still be about the same event.</p>"
        return f"<p>Look at these first. They share a person or a place:</p>{listed(pairs)}"

    def _result(self, r: dict[str, Any]) -> str:
        def show(v: Any) -> str:
            return "nothing to count" if v is None else f"{v:.0%}" if isinstance(v, float) else str(v)

        rows = "".join(f"<tr><td>{e(ROW_WORDS.get(x['check'], x['check']))}</td><td>{e(show(x['got']))}</td>"
                       f"<td>{e(show(x['need']))}</td><td>{'yes' if x['ok'] else 'NO'}</td></tr>" for x in r["rows"])
        part = "Tuning stories. " if str(r["run_id"]).startswith("tuning") else "Held-out stories. "
        return (f'<div class="card {"good" if r["verdict"] == "PASS" else "bad"}"><p>{part}{e(VERDICT_WORDS[r["verdict"]])}</p>'
                f"<table><tr><th>Check</th><th>Result</th><th>Needed</th><th>OK</th></tr>{rows}</table></div>")

    # -- choosing

    def _used(self) -> set[str]:
        return {c.conversation_id for i in self.inputs.ids() for c in self.inputs.load(i).conversations}

    def _choose(self, problem: str = "") -> str:
        used = self._used()
        free = [c for c in self.gold.pool().conversations if c.conversation_id not in used]
        body = self._back() + (f'<div class="card bad">{e(problem)}</div>' if problem else "")
        if not free:
            return self._frame("Choose a story", body + "<p>There are no chats to choose from. The list has to be fetched first.</p>")
        cards = "".join(
            f'<div class="card">{tick("chat", c.conversation_id, self._day(c))}'
            f'<span class="dim">{len(c.turns)} messages, {len(c.details)} details</span>{listed(d.statement for d in c.details)}'
            f"<details><summary>Read the chat</summary>{self._chat(c)}</details></div>" for c in reversed(free))
        return self._frame("Choose a story", body + '<form method="post"><p>Tick one chat. Tick more than one when the same story goes on in a later chat.</p>'
                           f'{cards}<div class="bar card">{self._plan_fields(None)}<button class="main">Make this a story</button></div></form>')

    def _plan_fields(self, plan: Optional[StoryPlan]) -> str:
        kinds = [("", "Not said"), *KIND_WORDS.items()]
        return (f'<label>What is it for?<select name="part">{options(PART_WORDS.items(), plan.part if plan else "held_out")}</select></label>'
                f'<label>What kind of story is it?<select name="kind">{options(kinds, plan.kind if plan else "")}</select></label>'
                + tick("group_first", "1", "I will group this one myself before I see a draft (two of the held-out stories need this)",
                       bool(plan and plan.group_first)))

    def _plan(self, story_id: str, form: dict[str, list[str]]) -> StoryPlan:
        part, kind = (form.get("part") or [""])[0], (form.get("kind") or [""])[0]
        if part not in PART_WORDS or (kind and kind not in KINDS):
            raise Refused("Choose what the story is for from the list.")
        return StoryPlan(story_id=story_id, part=part, kind=kind or None, group_first=bool(form.get("group_first")))

    def _post_choose(self, form: dict[str, list[str]]) -> tuple[int, str]:
        pool, wanted = self.gold.pool(), set(form.get("chat", []))
        chats = [c for c in pool.conversations if c.conversation_id in wanted]
        if not chats or len(chats) != len(wanted):
            return 400, self._choose("Tick at least one chat first.")
        if wanted & self._used():
            return 400, self._choose("One of those chats is already in a story.")
        things = {t.ref: t for c in chats for t in pool.things.get(c.conversation_id, [])}
        # A story taken out keeps its number, so a number always means one story.
        gone = [p.name.rsplit("-", 1)[0] for p in (self.gold.root / "removed").glob("story-*")]
        n = 1 + max((int(i.split("-")[1]) for i in [*self.inputs.ids(), *gone] if i.startswith("story-")), default=0)
        plan = self._plan(f"story-{n:02d}", form)
        self.inputs.save(StoryInputV1(story_id=plan.story_id, conversations=chats, things=list(things.values())))
        self.gold.save_plan(plan)
        return 303, f"{self.base}/story/{plan.story_id}"

    # -- one story

    def _rev(self, story_id: str) -> str:
        done = self.gold.gold(story_id)
        return hashlib.sha256(done.model_dump_json().encode()).hexdigest()[:16] if done else "new"

    def _start(self, story: StoryInputV1) -> dict[str, Any]:
        found = self.gold.gold(story.story_id) or self.gold.draft(story.story_id)
        return state_from_graph(story, found.graph if found else None)

    def _story(self, story_id: str) -> str:
        story, plan = self.inputs.load(story_id), self.gold.plan(story_id)
        if plan and plan.group_first and self.gold.blank(story_id) is None and not self.gold.is_locked(story_id):
            return self._blank(story)
        return self._editor(story, self._start(story), [])

    def _whole_chat(self, story: StoryInputV1) -> str:
        return "<details open><summary>Read the chat</summary>" + "".join(self._chat(c) for c in story.conversations) + "</details>"

    def _blank(self, story: StoryInputV1, problem: str = "", form: Mapping[str, list[str]] = {}) -> str:
        def was(name: str) -> str:
            return (form.get(name) or [""])[0]

        groups = [("", "Choose"), ("none", "Not part of anything that happened"), *((g, g) for g in GROUPS)]
        ends = [("", "Choose"), *((g, g) for g in GROUPS), *((d.ref, f"Detail {i}: {short(d.statement, 70)}") for i, d in enumerate(story.details, start=1))]
        rows = "".join(f'<div class="card"><p>{i + 1}. {e(d.statement)}</p>'
                       f'<select name="place{i}" aria-label="Group for detail {i + 1}">{options(groups, was(f"place{i}"))}</select></div>'
                       for i, d in enumerate(story.details))
        causes = "".join(f'<div class="card"><select name="c{i}_from" aria-label="Cause {i + 1}, from">{options(ends, was(f"c{i}_from"))}</select>'
                         f'<select name="c{i}_relation" aria-label="Cause {i + 1}, how they relate">{options(FIRST_WORDS.items(), was(f"c{i}_relation"))}</select>'
                         f'<select name="c{i}_to" aria-label="Cause {i + 1}, to">{options(ends, was(f"c{i}_to"))}</select></div>' for i in range(FIRST_CAUSES))
        return self._frame(f"Group {story.story_id} yourself", self._back() + (f'<div class="card bad">{e(problem)}</div>' if problem else "")
                           + "<p>Give the details that belong to the same event the same letter. No draft of this story has been made. "
                             "This shows whether the drafts change how you group things, and which causes you see.</p>" + self._whole_chat(story)
                           + f'<form method="post">{rows}<h2>What caused what, and what meant something</h2>'
                             "<p>Write down each cause or meaning you see in the chat, up to six. An event goes by its letter. Leave the rest empty.</p>"
                             f'{causes}{tick("no_causes", "1", NO_CAUSES, bool(was("no_causes")))}'
                             '<div><button class="main" name="do" value="blank">Save my grouping</button>'
                             '<button name="do" value="remove">Take this story out</button></div></form>')

    def _first_look(self, story: StoryInputV1, form: dict[str, list[str]]) -> tuple[dict[str, Optional[str]], list[FirstCause], str]:
        """(her groups, her causes, what is still missing in plain words)."""
        def one(name: str) -> str:
            return (form.get(name) or [""])[0]

        places = [one(f"place{i}") for i in range(len(story.details))]
        if not set(places) <= {"none", *GROUPS}:
            return {}, [], "Choose something for every detail. Nothing is saved yet, and what you chose is still here."
        details, causes = {d.ref for d in story.details}, []
        for i in range(FIRST_CAUSES):
            a, relation, b = one(f"c{i}_from"), one(f"c{i}_relation"), one(f"c{i}_to")
            if not a and not b:
                continue
            if not {a, b} <= details | set(places) - {"none"} or a == b or relation not in FIRST_WORDS:
                return {}, [], f"Line {i + 1} of the causes needs two different ends. An event letter has to be one you gave to a detail."
            if relation == "meant" and a not in details:
                return {}, [], f"Line {i + 1} of the causes: {LINK_HELP['meant'][0].lower()}{LINK_HELP['meant'][1:]}"
            causes.append(FirstCause(from_end=a, relation=relation, to_end=b))
        if bool(causes) == bool(one("no_causes")):   # an empty list she passed over is no answer
            return {}, [], f'Write down the causes and meanings you see, or tick "{NO_CAUSES}". One of the two, not both.'
        return {d.ref: None if p == "none" else p for d, p in zip(story.details, places)}, causes, ""

    def _editor(self, story: StoryInputV1, state: dict[str, Any], problems: list[str], *, unsaved: bool = False,
                plan: Optional[StoryPlan] = None) -> str:
        locked = self.gold.is_locked(story.story_id)
        done, draft = self.gold.gold(story.story_id), self.gold.draft(story.story_id)
        note = ("This story is locked for the test. You can read it, but not change it." if locked
                else "You marked this story right. If you save a change, mark it right again." if done and done.right
                else "This is your saved version." if done
                else "Another local model made this draft. Change anything that is wrong, and read the chat for causes and meanings it missed. Your version is the one that counts." if draft
                else "There is no draft of this story. You can put it together by hand.")
        head = self._back() + f"<p>{e(note)}</p>"
        if problems:
            head += f'<div class="card bad"><p>Not saved yet. What you typed is still here.</p>{listed(dict.fromkeys(problems))}</div>'
        number = {d.ref: i + 1 for i, d in enumerate(story.details)}
        form = (f'<form method="post"><input type="hidden" name="rev" value="{e(self._rev(story.story_id))}">'
                f"<h2>The details, and the event each one belongs to</h2>{self._detail_rows(story, state)}"
                f"<h2>The events</h2>{self._event_rows(story, state, number) or '<p>None yet.</p>'}"
                '<div class="card"><label>Add an event<input type="text" name="new_event" placeholder="What happened, in a few words"></label></div>'
                "<h2>How things relate</h2><p>Only causes and meanings you are sure of. An empty list is fine.</p>"
                f"{self._link_rows(story, state, number)}"
                f'<h2>What this story is for</h2><div class="card">{self._plan_fields(plan or self.gold.plan(story.story_id))}</div>'
                '<div class="bar"><button class="main" name="do" value="save">Save</button>'
                '<button class="main" name="do" value="right">This story is right</button>'
                '<button name="do" value="remove">Take this story out</button></div></form>')
        return self._frame(story.story_id, head + self._whole_chat(story) + (f"<fieldset disabled>{form}</fieldset>" if locked else form), unsaved=unsaved)

    def _detail_rows(self, story: StoryInputV1, state: dict[str, Any]) -> str:
        places = [("", "Choose"), *((ev["id"], ev["title"] or "(no name)") for ev in state["events"]), ("none", "Not part of an event")]
        rows = []
        for i, d in enumerate(story.details):
            time, when = state["times"].get(d.ref), ""
            if d.ref in state["wrong_times"]:   # ticked, and not saved yet: the next save must still know it
                when = f'<div class="dim">{tick(f"notime{i}", "1", "The time in the draft is wrong", True)}</div>'
            elif time is not None:
                when = (f'<div class="dim">When: {time.happened_at.astimezone(self.tz):%A %d %B %Y, %H:%M} '
                        f'(to the {e(time.happened_precision)}), from "{e(time.time_quote)}"{tick(f"notime{i}", "1", "This time is wrong")}</div>')
            rows.append(f'<div class="card"><p>{i + 1}. {e(d.statement)}</p><select name="place{i}" aria-label="Event for detail {i + 1}">'
                        f"{options(places, state['place'].get(d.ref, ''))}</select>{when}</div>")
        return "".join(rows)

    def _event_rows(self, story: StoryInputV1, state: dict[str, Any], number: dict[str, int]) -> str:
        events = state["events"]
        causal = [(k["key"], n) for n, k in enumerate(state["links"], start=1) if k["relation"] in ("led_to", "meant") and k["key"]]
        rows = []
        for i, ev in enumerate(events):
            family = {ev["id"], *(x["id"] for x in events if x["inside"] == ev["id"])}
            mine = [d.ref for d in story.details if state["place"].get(d.ref) in family]
            sentences = [*ev["account"], *([{"text": "", "cites": [], "links": []}] if len(ev["account"]) < MAX_ACCOUNT_SENTENCES else [])]
            lines = "".join(
                f'<textarea name="ev{i}_s{j}_text" aria-label="Sentence {j + 1}" placeholder="Add a sentence">{e(s["text"])}</textarea>'
                '<div class="inline dim">It comes from details: '
                + "".join(tick(f"ev{i}_s{j}_cites", d, str(number[d]), d in s["cites"]) for d in mine)
                + "".join(tick(f"ev{i}_s{j}_links", key, f"link {n}", key in s["links"]) for key, n in causal) + "</div>"
                for j, s in enumerate(sentences))
            others = [("", "No"), *((x["id"], x["title"]) for x in events if x["id"] != ev["id"])]
            rows.append(
                f'<div class="card"><input type="hidden" name="ev{i}_id" value="{e(ev["id"])}">'
                f'<label>Name<input type="text" name="ev{i}_title" value="{e(ev["title"])}"></label>'
                f'<p class="dim">Details in it: {", ".join(str(number[d]) for d in mine) or "none"}</p><p>What happened</p>{lines}'
                f'<label>Is it a small part of a larger event?<select name="ev{i}_inside">{options(others, ev["inside"])}</select></label>'
                f'{tick(f"ev{i}_delete", "1", "Delete this event")}</div>')
        return "".join(rows)

    def _link_rows(self, story: StoryInputV1, state: dict[str, Any], number: dict[str, int]) -> str:
        ends = [("", "Choose"), *((ev["id"], f"Event: {ev['title']}") for ev in state["events"]),
                *((d.ref, f"Detail {number[d.ref]}: {short(d.statement, 70)}") for d in story.details),
                *((t.ref, f"{t.name} ({t.kind})") for t in story.things)]
        people = [(t.ref, t.name) for t in story.things if t.kind in ("person", "animal")]
        roles = [("", "Choose"), *ROLE_WORDS.items()]
        new = {"key": "", "from": "", "relation": "led_to", "to": "", "role": "", "held_by": "", "basis": "juniper_words", "quote": ""}
        rows = []
        for i, k in enumerate([*state["links"], new]):
            old = i < len(state["links"])
            rows.append(
                f'<div class="card" data-link><p>{f"Link {i + 1}" if old else "Add a link"}</p>'
                f'<input type="hidden" name="lk{i}_key" value="{e(k["key"])}">'
                f'<select name="lk{i}_from" aria-label="From">{options(ends, k["from"])}</select>'
                f'<select name="lk{i}_relation" aria-label="How they relate" data-rel>{options(RELATION_WORDS.items(), k["relation"])}</select>'
                f'<select name="lk{i}_to" aria-label="To">{options(ends, k["to"])}</select>'
                f'<label data-for="involved">How were they involved?<select name="lk{i}_role">{options(roles, k["role"])}</select></label>'
                f'<label data-for="meant">Whose meaning is it?<select name="lk{i}_held_by">{options(people, k["held_by"] or story.juniper.ref)}</select></label>'
                f'<select name="lk{i}_basis" aria-label="Who says so">{options(BASIS_WORDS.items(), k["basis"])}</select>'
                f'<label>The words, copied from the chat<input type="text" name="lk{i}_quote" value="{e(k["quote"])}"></label>'
                f'{tick(f"lk{i}_delete", "1", "Remove this link") if old else ""}</div>')
        return "".join(rows)

    def _post_story(self, story_id: str, form: dict[str, list[str]]) -> tuple[int, str]:
        story, plan = self.inputs.load(story_id), self.gold.plan(story_id)
        do = (form.get("do") or ["save"])[0]
        if self.gold.is_locked(story_id):
            raise Refused("This story is locked for the test, so it can no longer be changed.")
        if do == "remove":
            self.gold.remove(story_id)
            return 303, self.base + "/"
        if do == "blank":
            groups, causes, problem = self._first_look(story, form)
            if problem:
                return 400, self._blank(story, problem, form)
            self.gold.save_blank(story_id, groups, causes)
            return 303, self.base + "/"
        if plan and plan.group_first and self.gold.blank(story_id) is None:
            raise Refused("Group this story yourself first.")
        state, new_plan = state_from_form(story, form, self._start(story)), self._plan(story_id, form)
        if (form.get("rev") or [""])[0] != self._rev(story_id):
            return 409, self._editor(story, state, ["This story was saved from another window after you opened this one. "
                                                    "What you see here is yours. Save again to keep it instead."], unsaved=True, plan=new_plan)
        graph, problems = graph_from_state(story, state)
        if graph is not None and do == "right" and (missing := unanswered(story, graph)):
            problems = [f'Not ready: {missing}. Choose an event, or "Not part of an event".']
        if problems:
            return 400, self._editor(story, state, problems, unsaved=True, plan=new_plan)
        try:
            self.gold.save_plan(new_plan)
        except Refused as exc:
            return 409, self._editor(story, state, [str(exc)], unsaved=True)
        self.gold.save_gold(story_id, graph, right=do == "right")
        return 303, self.base + ("/" if do == "right" else f"/story/{story_id}")

    # -- judging

    def _judge(self, finish: bool = False) -> str:
        """The next few questions, or every answer once more before it counts."""
        run_id = runner.waiting_run(self.gold)
        if run_id is None:
            return self._frame("Nothing to judge", "<p>No run waits for you.</p>" + self._back())
        groups: dict[tuple[str, str, str], list[Any]] = {}
        given = self.gold.judgements()
        every = runner.questions(self.inputs, self.gold, run_id)
        left = [x for x in every if x[1].key not in given]
        finish = finish or not left
        for story_id, item in [x for x in every if x[1].key in given] if finish else left:
            groups.setdefault((story_id, item.text, item.context), []).append(item)
        which = f'<input type="hidden" name="run" value="{e(run_id)}">'   # a newer run may wait by the time she answers
        cards = []
        for (story_id, text, context), items in list(groups.items())[:None if finish else JUDGE_AT_ONCE]:
            lead = (f'<p>Your words: <strong>"{e(text)}"</strong></p><p>The builder says they show this: {e(context)}</p>'
                    if items[0].kind == "quote_does_not_say_it" else
                    f'<p><strong>{e(text)}</strong></p><p class="dim">It rests on:</p>{listed(context.splitlines())}')
            ticks = "".join(f'<input type="hidden" name="seen" value="{e(i.key)}">{tick("bad", i.key, QUESTION_WORDS[i.kind], given.get(i.key, False))}' for i in items)
            # One tick per card either way. A card she passed over has no answer, and comes back.
            ticks += tick("fine", items[0].key, NOTHING_WRONG, finish and not any(given.get(i.key) for i in items))
            cards.append(f'<div class="card">{lead}{ticks}<p class="dim"><a href="{self.base}/story/{e(story_id)}" target="_blank" '
                         f'rel="noreferrer">Open {e(story_id)}</a></p></div>')
        if finish:
            return self._frame("Your answers", self._back() + "<p>These are your answers so far. Change any that is not right. "
                               "Nothing counts until you press the button at the end, and a card with no tick, or with both, is asked again.</p>"
                               f'<form method="post" action="{self.base}/judge">{which}{"".join(cards)}'
                               '<input type="hidden" name="do" value="finish"><button class="main">These are my answers</button></form>')
        enough = (f'<p>You ticked something that is wrong, and one is enough to fail the test. '
                  f'<a href="{self.base}/judge/finish">Check your answers and finish</a>, or go on.</p>'
                  if any(given.get(i.key) for _, i in every) else "")
        return self._frame("The builder's answers", self._back() + f"<p>{len(groups)} left. Every card needs a tick: what is wrong, or that nothing is. "
                           f"A card with no tick, or with both, is asked again. You can change your answers at the end.</p>{enough}"
                           f'<form method="post">{which}{"".join(cards)}<button class="main">Save these answers</button></form>')

    def _post_judge(self, form: dict[str, list[str]]) -> tuple[int, str]:
        run_id = (form.get("run") or [""])[0]
        if not any(x["what"] in ("finished", "judged") and x["run_id"] == run_id for x in self.gold.ledger()):
            return 409, self._frame("Not saved", "<p>This page does not say which run it is about. Nothing was saved. "
                                    f'<a href="{self.base}/judge">Open the questions again</a>.</p>')
        if any(x["what"] == "judged" and x["run_id"] == run_id for x in self.gold.ledger()):
            return 409, self._frame("Not saved", "<p>You finished judging this run already. Its result stands, and nothing was changed.</p>" + self._back())
        cards: dict[tuple[str, str, str], list[str]] = {}
        for story_id, item in runner.questions(self.inputs, self.gold, run_id):
            cards.setdefault((story_id, item.text, item.context), []).append(item.key)
        seen, bad, fine = (set(form.get(name, [])) for name in ("seen", "bad", "fine"))
        answers: dict[str, Optional[bool]] = {}
        for keys in cards.values():
            shown = {k for k in keys if k in seen}
            answered = bool(bad & shown) != bool(fine & shown)   # neither, or both, is no answer
            answers.update({k: k in bad if answered else None for k in shown})
        self.gold.add_judgements(answers)
        if (form.get("do") or [""])[0] == "finish" and None not in answers.values() and runner.waiting_run(self.gold) == run_id:
            runner.settle(self.inputs, self.gold, run_id)
        return 303, self.base + ("/judge" if runner.waiting_run(self.gold) else "/")


# --- the server ----------------------------------------------------------------------------------------------


def refuse_open_network(host: str) -> None:
    """This page has no encryption of its own, so it is only served to this machine or over Tailscale."""
    try:
        address = ipaddress.IPv4Address("127.0.0.1" if host == "localhost" else host)
    except ValueError:
        address = None
    if address is None or not (address.is_loopback or address in TAILNET):
        raise Refused("The page is only served on this machine (127.0.0.1) or on its Tailscale address (--host tailnet). "
                      "On any other network the stories could be read on the way.")


def make_server(page: Page, host: str, port: int) -> ThreadingHTTPServer:
    refuse_open_network(host)

    def allow(text: str) -> str:
        return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"

    policy = (f"default-src 'none'; style-src {allow(STYLE)}; script-src {allow(SCRIPT)}; "
              "form-action 'self'; base-uri 'none'; frame-ancestors 'none'")

    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = "stories", ""
        timeout = 30   # seconds of silence before a connection is dropped

        def log_message(self, *args: Any) -> None:
            pass   # the address holds the token, and must not reach a log

        def _send(self, status: int, body: str) -> None:
            self.send_response(status)
            data = b"" if status == 303 else body.encode("utf-8")
            if status == 303:
                self.send_header("Location", body)
            for name, value in (("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(data))),
                                ("Cache-Control", "no-store"), ("Referrer-Policy", "no-referrer"),
                                ("X-Content-Type-Options", "nosniff"), ("Content-Security-Policy", policy)):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def _run(self, method: str, form: dict[str, list[str]]) -> None:
            try:
                status, body = page.handle(method, self.path, form)
            except Exception as exc:  # noqa: BLE001 -- only its kind is shown: the message can hold story text
                status, body = 500, page._frame("Something broke", f"<p>Nothing was saved. Tell Claude: {e(type(exc).__name__)}</p>")
            self._send(status, body)

        def do_GET(self) -> None:
            self._run("GET", {})

        def do_POST(self) -> None:
            length = self.headers.get("Content-Length") or "0"
            size = int(length) if length.isascii() and length.isdigit() and len(length) <= 10 else -1
            if not page.knows(self.path):   # nothing large is read for someone without the address
                self.rfile.read(min(max(size, 0), 65536))
                self._run("POST", {})
                return
            if not 0 <= size <= MAX_BODY or not (self.headers.get("Content-Type") or "").startswith("application/x-www-form-urlencoded"):
                self.close_connection = True
                self._send(400, page._frame("Not saved", "<p>That was too large, or not from this page.</p>"))
                return
            data = self.rfile.read(size)
            if len(data) != size:   # the connection broke: a tick that did not arrive must not read as "fine"
                self.close_connection = True
                self._send(400, page._frame("Not saved", "<p>The page did not arrive whole. Nothing was saved. Send it again.</p>"))
                return
            self._run("POST", parse_qs(data.decode("utf-8", "replace"), keep_blank_values=True))

    return ThreadingHTTPServer((host, port), Handler)


def new_token() -> str:
    return secrets.token_urlsafe(24)
