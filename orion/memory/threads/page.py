"""The private page: three real days, each told in two ways.

One way is the threads. The other is the simplest rule, one chat is one thread. They are called A and B, and nothing on the page
says which is which: the key is a separate file. The page holds real chat, so it is one file with no request to anywhere.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import date
from html import escape
from typing import Sequence

from orion.memory.threads.fold import ThreadState
from orion.memory.threads.replay import World
from orion.memory.threads.source import TZ


@dataclass(frozen=True)
class Day:
    day: date
    threads: World
    chats: World      # one chat is one thread


CSS = """
:root{color-scheme:light dark;--bg:#fbfaf8;--card:#fff;--ink:#23211e;--soft:#6b665f;--line:#e2ddd5;--blue:#1d4ed8}
@media(prefers-color-scheme:dark){:root{--bg:#191816;--card:#22201e;--ink:#ece8e1;--soft:#a39d93;--line:#3a3733;--blue:#93b4ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:18px/1.6 system-ui,sans-serif}
main{max-width:720px;margin:0 auto;padding:24px 18px 80px}h1{font-size:1.5rem;margin:0 0 8px}h2{font-size:1.35rem;margin:0}
p{margin:0 0 10px}.soft{color:var(--soft)}section{margin-top:56px}
.bar{position:sticky;top:0;z-index:1;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 0;margin-bottom:18px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
.pick{display:flex;gap:8px}.pick button{font:inherit;padding:6px 22px;min-height:44px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);cursor:pointer}
.pick button[aria-pressed=true]{background:var(--ink);color:var(--bg)}.way[hidden]{display:none}
.story{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin-bottom:14px}
.story h3{margin:0 0 6px;font-size:1.1rem;line-height:1.35}.story ol{margin:4px 0 10px;padding-left:22px}.story li{margin-bottom:6px}.mine{font-style:italic}
details summary{cursor:pointer;color:var(--blue);padding:8px 0;min-height:44px}.short{margin:0;padding-left:22px}.short li{margin-bottom:6px;overflow-wrap:anywhere}
.said{border-left:3px solid var(--line);padding-left:12px;margin:0 0 14px;font-size:.95rem;overflow-wrap:anywhere}.said p{margin:0 0 6px}.who{font-weight:600}
:focus-visible{outline:3px solid var(--blue);outline-offset:2px}
"""

JS = """
document.addEventListener('click',function(e){var b=e.target.closest('button[data-way]');if(!b)return;var day=b.closest('section');
day.querySelectorAll('.way').forEach(function(w){w.hidden=w.dataset.way!==b.dataset.way});
day.querySelectorAll('.pick button').forEach(function(x){x.setAttribute('aria-pressed',x===b)});day.scrollIntoView()});
"""
SHORT = 280      # a message is shown by its start. The whole day in full was unreadable (Juniper, 2026-12-29)


def _states(world: World) -> list[ThreadState]:
    end = max((t.said_at for t in world.turns.values()), default=None)
    return sorted(world.states(end).values(), key=lambda s: (s.opened_at, str(s.thread_id))) if end else []


def _start(text: str) -> str:
    words = " ".join(text.split())
    return escape(words if len(words) <= SHORT else words[:SHORT].rsplit(" ", 1)[0] + " …")


def _way(world: World, name: str, hidden: bool) -> str:
    """The subjects with a story first, each as its title and one summary. The rest is folded away."""
    told, untold = [], []
    for s in _states(world):
        telling = next((world.tellings[i][-1] for i in (s.thread_id, *s.joined) if world.tellings.get(i)), None)
        if telling is None:
            untold.append(f"<li>{escape(s.title)}</li>")
            continue
        lines = "".join(f'<li{" class=mine" if x.basis == "orion_reading" else ""}>{escape(x.text)}{" (Orion&#39;s own reading)" if x.basis == "orion_reading" else ""}</li>'
                        for x in telling.story)
        turns = sorted((world.turns[t] for t in {m.turn_id for m in s.moves} if t in world.turns), key=lambda t: (t.said_at, t.turn_id))
        said = "".join(f'<div class="said"><p class="soft">{t.said_at.astimezone(TZ):%H:%M}</p>'
                       + "".join(f'<p><span class="who">{who}:</span> {_start(text)}</p>' for who, text in (("Juniper", t.juniper), ("Orion", t.orion)) if text.strip()) + "</div>"
                       for t in turns)
        told.append(f'<article class="story"><h3>{escape(telling.title)}</h3><p>{escape(telling.gist)}</p><details><summary>Read the story</summary><ol>{lines}</ol></details>'
                    f'<details><summary>What was said ({len(turns)})</summary>{said}</details></article>')
    rest = (f'<details><summary>{len(untold)} more without a story, by title</summary><ul class="short">{"".join(untold)}</ul></details>' if untold else "")
    return f'<div class="way" data-way="{name}"{" hidden" if hidden else ""}>{"".join(told) or "<p class=soft>No story was kept.</p>"}{rest}</div>'


def build_page(days: Sequence[Day], rng: random.Random | None = None, *, key: dict[str, dict[str, str]] | None = None) -> tuple[str, str]:
    """(the page, the key). Which of the two is A is drawn again for each day, or taken from `key`: a new layout must not change what A means."""
    rng = rng or random.SystemRandom()
    sections, drawn = [], {}
    for d in days:
        by_name = {"threads": d.threads, "one chat is one thread": d.chats}
        names = list(by_name)
        rng.shuffle(names)
        if key is not None:
            names = [key[d.day.isoformat()][side] for side in "AB"]
        drawn[d.day.isoformat()] = dict(zip("AB", names))
        sections.append(f'<section><div class="bar"><h2>{d.day:%A %d %B}</h2><div class="pick"><button type="button" data-way="A" aria-pressed="true">A</button>'
                        f'<button type="button" data-way="B" aria-pressed="false">B</button></div></div>{_way(by_name[names[0]], "A", False)}{_way(by_name[names[1]], "B", True)}</section>')
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'\">"
            f"<title>Three days, sorted two ways</title><style>{CSS}</style></head><body><main><h1>Three days, sorted two ways</h1>"
            "<p>Orion told each day twice, as A and as B. Read the summaries of A, press B, and read those. You can skip everything that is folded.</p>"
            "<p>For each day: which one is more like the day you had? A, B or neither.</p>"
            "<p class='soft'>Which way is A was drawn at random for each day. This page is private.</p>"
            f"{''.join(sections)}</main><script>{JS}</script></body></html>")
    return page, json.dumps(drawn, indent=2)
