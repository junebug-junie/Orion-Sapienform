"""The private page: three real days, each sorted in two ways, side by side.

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

from orion.memory.threads.checks import Turn, cut_pairs
from orion.memory.threads.fold import ThreadState
from orion.memory.threads.replay import World
from orion.memory.threads.retell import current, title_of
from orion.memory.threads.source import TZ

COLOURS = 8


@dataclass(frozen=True)
class Day:
    day: date
    threads: World
    chats: World      # one chat is one thread


CSS = """
:root{color-scheme:light dark;--bg:#fbfaf8;--card:#fff;--ink:#23211e;--soft:#6b665f;--line:#e2ddd5;
--c0:#c2410c;--c1:#1d4ed8;--c2:#047857;--c3:#9333ea;--c4:#b45309;--c5:#0e7490;--c6:#be185d;--c7:#4d7c0f}
@media(prefers-color-scheme:dark){:root{--bg:#191816;--card:#22201e;--ink:#ece8e1;--soft:#a39d93;--line:#3a3733;
--c0:#fb923c;--c1:#93b4ff;--c2:#4ade80;--c3:#d8b4fe;--c4:#fbbf24;--c5:#67e8f9;--c6:#f9a8d4;--c7:#bef264}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px 16px 60px}h1{font-size:1.5rem;margin:0 0 4px}h2{font-size:1.2rem;margin:36px 0 8px}
p{margin:0 0 10px}.soft{color:var(--soft)}.pick{display:flex;gap:8px;margin:10px 0 14px}
.pick button{font:inherit;padding:8px 20px;min-height:44px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);cursor:pointer}
.pick button[aria-pressed=true]{background:var(--ink);color:var(--bg)}
.way[hidden]{display:none}.two{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:20px;align-items:start}
@media(max-width:800px){.two{grid-template-columns:minmax(0,1fr)}.stories{order:-1}}
.msg{display:flex;border-bottom:1px solid var(--line);background:var(--card)}.lanes{display:flex;flex:none;gap:3px;padding:0 6px}
.lane{width:9px;background:var(--line);opacity:.35}.lane.on{background:var(--c);opacity:1}
.text{padding:10px 12px;min-width:0;flex:1}.said{white-space:pre-wrap;overflow-wrap:anywhere;margin:2px 0 8px}.who{font-weight:600}.time{color:var(--soft);font-size:.85rem}
.tag{display:inline-block;font-size:.8rem;border:1px solid var(--c);color:var(--c);border-radius:99px;padding:1px 9px;margin:0 5px 4px 0}
.story{background:var(--card);border:1px solid var(--line);border-left:6px solid var(--c);border-radius:6px;padding:12px 14px;margin-bottom:12px}
.story h3{margin:0 0 4px;font-size:1.05rem}.story ol{margin:8px 0 0;padding-left:20px}.mine{font-style:italic}
details summary{cursor:pointer;min-height:32px}.msg.off{opacity:.3}.story button{font:inherit;font-size:.85rem;border:0;background:none;color:var(--c);padding:6px 0;cursor:pointer;text-decoration:underline}
:focus-visible{outline:3px solid var(--c1);outline-offset:2px}
"""

JS = """
document.addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;var day=b.closest('section');
if(b.dataset.way){day.querySelectorAll('.way').forEach(function(w){w.hidden=w.dataset.way!==b.dataset.way});
day.querySelectorAll('.pick button').forEach(function(x){x.setAttribute('aria-pressed',x===b)})}
if(b.dataset.thread){var way=b.closest('.way'),on=b.getAttribute('aria-pressed')!=='true';
way.querySelectorAll('.story button').forEach(function(x){x.setAttribute('aria-pressed',on&&x===b)});
way.querySelectorAll('.msg').forEach(function(m){m.classList.toggle('off',on&&m.dataset.on.split(' ').indexOf(b.dataset.thread)<0)})}});
"""


def _states(world: World) -> list[ThreadState]:
    end = max((t.said_at for t in world.turns.values()), default=None)
    return sorted(world.states(end).values(), key=lambda s: (s.opened_at, str(s.thread_id))) if end else []


def _way(world: World, name: str, hidden: bool) -> str:
    states = _states(world)
    cuts = cut_pairs(world.moves)
    now_told = {s.thread_id: current(s, world.tellings, world.moves, cuts=cuts) for s in states}
    title = {s.thread_id: (t.title if (t := now_told[s.thread_id].telling) else title_of(s, cuts)) for s in states}
    colour = {s.thread_id: f"--c:var(--c{n % COLOURS})" for n, s in enumerate(states)}
    on = {t: [s for s in states if any(m.turn_id == t for m in s.moves)] for t in world.turns}
    number = {s.thread_id: str(n) for n, s in enumerate(states)}

    messages = []
    for t in sorted(world.turns.values(), key=lambda t: (t.said_at, t.turn_id)):
        lanes = "".join(f'<span class="lane{" on" if s in on[t.turn_id] else ""}" style="{colour[s.thread_id]}"></span>' for s in states)
        tags = "".join(f'<span class="tag" style="{colour[s.thread_id]}">{escape(title[s.thread_id])}</span>' for s in on[t.turn_id])
        halves = "".join(f'<span class="who">{who}</span><div class="said">{escape(text)}</div>' for who, text in (("Juniper", t.juniper), ("Orion", t.orion)) if text.strip())
        messages.append(f'<div class="msg" data-on="{" ".join(number[s.thread_id] for s in on[t.turn_id])}"><div class="lanes" aria-hidden="true">{lanes}</div>'
                        f'<div class="text"><div class="time">{t.said_at.astimezone(TZ):%H:%M}</div>{tags}{halves}</div></div>')
    stories = []
    for s in states:
        telling = now_told[s.thread_id].telling
        n = sum(1 for t in world.turns if s in on[t])
        body = ("<p class='soft'>Orion put something right since this was told, so the story is not shown until it is told again.</p>" if now_told[s.thread_id].revised
                else "<p class='soft'>No story was kept for this one.</p>")
        if telling:
            lines = "".join(f'<li{" class=mine" if x.basis == "orion_reading" else ""}>{escape(x.text)}{" (Orion&#39;s own reading)" if x.basis == "orion_reading" else ""}</li>'
                            for x in telling.story)
            body = f"<p>{escape(telling.gist)}</p><details><summary>The story</summary><ol>{lines}</ol></details>"
        stories.append(f'<article class="story" style="{colour[s.thread_id]}"><h3>{escape(title[s.thread_id])}</h3>{body}'
                       f'<button type="button" data-thread="{number[s.thread_id]}" aria-pressed="false">Show its {n} message{"s" if n != 1 else ""}</button></article>')
    return (f'<div class="way" data-way="{name}"{" hidden" if hidden else ""}><div class="two"><div class="messages">{"".join(messages)}</div>'
            f'<div class="stories">{"".join(stories)}</div></div></div>')


def _head(title: str, script: bool = False) -> str:
    """No request to anywhere, whatever a message says."""
    may = "default-src 'none'; style-src 'unsafe-inline'" + ("; script-src 'unsafe-inline'" if script else "")
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta http-equiv="Content-Security-Policy" content="{may}">'
            f"<title>{escape(title)}</title><style>{CSS}</style></head><body><main><h1>{escape(title)}</h1>")


def nothing_page(turns: Sequence[Turn]) -> str:
    """Messages where the keeper found nothing to keep, for a reader who can say whether that was right."""
    messages = "".join(
        f'<div class="msg"><div class="text"><div class="time">{t.said_at.astimezone(TZ):%A %d %B, %H:%M}</div>'
        + "".join(f'<span class="who">{who}</span><div class="said">{escape(text)}</div>' for who, text in (("Juniper", t.juniper), ("Orion", t.orion)) if text.strip())
        + "</div></div>" for t in sorted(turns, key=lambda t: (t.said_at, t.turn_id)))
    return (_head("Messages where nothing was kept")
            + "<p>The keeper read each of these and found no subject to follow. For each one: is that right?</p>"
            + f"<p class='soft'>This page is private. It stays on this machine.</p>{messages}</main></body></html>")


def build_page(days: Sequence[Day], rng: random.Random | None = None) -> tuple[str, str]:
    """(the page, the key). Which of the two is A is drawn again for each day."""
    rng = rng or random.SystemRandom()
    sections, key = [], {}
    for d in days:
        ways = [("threads", d.threads), ("one chat is one thread", d.chats)]
        rng.shuffle(ways)
        key[d.day.isoformat()] = {"A": ways[0][0], "B": ways[1][0]}
        sections.append(f'<section><h2>{d.day:%A %d %B}</h2><div class="pick"><button type="button" data-way="A" aria-pressed="true">A</button>'
                        f'<button type="button" data-way="B" aria-pressed="false">B</button></div>{_way(ways[0][1], "A", False)}{_way(ways[1][1], "B", True)}</section>')
    page = (_head("Three days, sorted two ways", script=True) +
            "<p>Each day is sorted once as A and once as B. Which way is which was drawn at random for each day.</p>"
            "<p class='soft'>For each day: which one is more like the day you had? You do not have to sort anything. This page is private. It stays on this machine.</p>"
            f"{''.join(sections)}</main><script>{JS}</script></body></html>")
    return page, json.dumps(key, indent=2)
