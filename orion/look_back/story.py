"""One look-back answer as a dated line of the "Who am I now?" text: which may enter, and in which words.

Orion's two conditions for the switch (review of PR #6062) that are code's to keep:

* no chat words come in this way. That text gives each day's chat a shared allowance (orion/curiosity/self_now.py CHAT_CHARS_PER_DAY), and an
  answer does not count against it. So whatever quotes chat is left out: the act's first words, or Orion's words on one question, whole.
  Orion's words are never cut in the middle. When nothing they said is left, the line is left out and counted.
* each line has the id of its answer, so the sitting's own record says which ones it held (``self_now_sitting.story_refs``), and
  ``dig look-back`` can show it (``TOLD_SQL``).

A quote is found by comparing with every stored chat message, never by a word list. Chat told in other words is not a quote, and a run of
fewer than ``RUN`` words outside quotation marks is not seen."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from orion.look_back import core
from orion.look_back.lookups import _plain

REF = "looked_back:"
#: Every message, whoever's: an answer can quote one of any day, because Orion may look it up.
CHAT_SQL = "SELECT prompt, response FROM chat_history_log"
#: The answers that stood in the text of a sitting. A sitting whose first turn never came back showed Orion nothing that is on record.
TOLD_SQL = f"""
SELECT substr(r ->> 'ref', {len(REF) + 1}) AS answer_id, s.run_id,
       to_char(s.started_at AT TIME ZONE 'America/Denver', 'YYYY-MM-DD') AS day,
       to_char(s.started_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"') AS started_at
  FROM self_now_sitting s, jsonb_array_elements(s.story_refs) r
 WHERE s.written_text IS NOT NULL AND starts_with(r ->> 'ref', '{REF}')
 ORDER BY s.started_at, s.run_id
"""
RUN = 6           # so many words in a row that also stand in a message are a quote
RUN_IN_MARKS = 3  # and so many between quotation marks
# Where quoted words can begin: at every quotation mark that does not only close, double or single, whatever its partner is. A stray mark
# then hides nothing. A mark right after a letter is an apostrophe or a closing one, unless it is a double one with a letter after it.
_OPENS = re.compile(r"""(?<!\w)["“”„«»'‘’‚‹›`](?=[^\w\s]*\w)|["“”„«»](?=\w)|(?<!\S)["“”„«»](?=\s)""")
# Where they can end: the next mark that is no apostrophe, any later one, or a break in the sentence.
_ENDS = re.compile(r"""["“”„«»`]|(?<!\w)['‘’‚‹›]|['‘’‚‹›](?!\w)|[.,;:!?…—–()\[\]\n]|$""")
_LEFT_OUT = {"why": "why", "changed": "what changed", "differently": "what you would do differently"}


def _runs(plain: str) -> set[str]:
    words = plain.split()
    return {" ".join(words[i:i + RUN]) for i in range(len(words) - RUN + 1)}


def _marked(text: str) -> set[str]:
    """What can stand between quotation marks: from each opening one to each place it can end, ``RUN_IN_MARKS`` words or more. ``RUN`` words
    are found without marks, so nothing longer is needed."""
    ends, out = [m.start() for m in _ENDS.finditer(text)], set()
    for opening in _OPENS.finditer(text):
        for end in ends:
            if end < opening.end():
                continue
            said = _plain(text[opening.end():end])
            if len(said.split()) >= RUN:
                break
            if len(said.split()) >= RUN_IN_MARKS:
                out.add(said)
    return out


class Chat:
    """Every message, as words only. Kept apart from each other, so that no quote is found across two of them. ``said`` is what will be asked
    about: of the runs of words in the chat only those that also stand there are kept, or memory would grow with every message ever sent."""

    def __init__(self, rows: Iterable[Mapping[str, Any]], said: Iterable[str]):
        messages = [_plain(text) for r in rows for text in (r["prompt"], r["response"]) if text]
        self.said = set(said)
        asked = {run for text in self.said for run in _runs(_plain(text))}
        self.runs = {run for m in messages for run in _runs(m) if run in asked}
        self.text = "\n".join(f" {m} " for m in messages)

    def quoted_in(self, text: str) -> bool:
        if text not in self.said:
            raise ValueError("this text was not named when the chat was read, so a quote in it would be missed")
        return not self.runs.isdisjoint(_runs(_plain(text))) or any(f" {said} " in self.text for said in _marked(text))


def may_enter(a: core.LookedBackV1) -> bool:
    """Never a declined answer, nor one Orion took back (``core.load_answers`` shows it as declined), nor a second asking."""
    return a.recheck_of is None and a.worth != "declined"


def story_line(a: core.LookedBackV1, chat: Chat) -> Optional[tuple[str, str]]:
    """(the act in words, the line), or None when everything Orion said quotes chat. The saved answer, never the first one."""
    said = {k: v for k in _LEFT_OUT if (v := getattr(a, k))}
    kept = {k: v for k, v in said.items() if not chat.quoted_in(v)}
    if said and not kept:
        return None
    # A message is chat from its first word on, however short. "kind, time" is what stands before the first ": " of an act's name.
    name = a.act_name.partition(": ")[0] if a.family == "message" or chat.quoted_in(a.act_name) else a.act_name
    words = {"yes": "it was worth doing", "partly": "it was partly worth doing", "no": "it was not worth doing",
             "cant_tell": "you could not tell whether it was worth doing"}[a.worth]
    text = f"You looked back at {name}. You said {words}" + (f': "{kept["why"]}"' if "why" in kept else ".")
    if "changed" in kept:
        text += f' What changed, you said: "{kept["changed"]}"'
    if "differently" in kept:
        text += f' What you would do differently: "{kept["differently"]}"'
    if out := [_LEFT_OUT[k] for k in said if k not in kept]:
        text += f" (Your words on {' and on '.join(out)} quote chat and are left out here.)"
    return name, " ".join(text.split())


def due(self_dir: str | Path, since: datetime, until: datetime) -> list[core.LookedBackV1]:
    """The answers saved in that time that may enter. With none, nobody needs to read the chat."""
    return [a for a in core.load_answers(self_dir)[0] if may_enter(a) and since <= datetime.fromisoformat(a.written_at) < until]


def taken_back_refs(self_dir: str | Path, refs: Iterable[str]) -> set[str]:
    """Of these ids from a stored text, those whose answer Orion has taken back or declined since. Ids in, ids out: no grade and no word."""
    looked = {r for r in refs if r.startswith(REF)}
    if not looked:
        return set()
    gone = {(a.day, a.n) for a in core.load_answers(self_dir)[0] if a.worth == "declined"}
    saved = core.versions(self_dir)
    return looked & {REF + answer_id for key in gone for answer_id in saved.get(key, ())}


def story_lines(answers: Iterable[core.LookedBackV1], rows: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, str]], int]:
    """(the lines of these answers, how many were left out because they could not be cleaned). ``rows``: ``CHAT_SQL``."""
    answers = list(answers)
    chat = Chat(rows, [text for a in answers for text in (a.act_name, *(getattr(a, k) for k in _LEFT_OUT)) if text])
    lines, left_out = [], 0
    for a in answers:
        told = story_line(a, chat)
        if told is None:
            left_out += 1
        else:
            lines.append({"at": a.written_at, "ref": REF + a.answer_id, "label": f"looked back at {told[0]}", "text": told[1]})
    return lines, left_out
