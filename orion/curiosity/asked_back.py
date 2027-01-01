"""What came back to a belief is asked about, and Orion may answer (Join 6, part 6c, WAY_ROUND_ANSWERS_ENABLED). Pure.

A lost bet (orion/curiosity/returned_bets.py) or an article that strains a belief (orion/world_pulse_read/resonance_strain.py) already puts a
belief on top of a run's list, with the facts. This adds one question under that belief's line, and says at the end of the prompt where an
answer goes. The answer is a property of the run's own :TurnOutcome. Nothing is read out of prose.

It is asked in at most two runs that ran, whatever arm the run is in: after an answer, or after the second silence, that bet or that article no
longer brings the belief back. One belief used to be put on top 51 times.

The prompt itself says what was asked (``questions_in``): it travels with the run, so a restart of Hub loses no question, and a question that
was cut from the prompt is never counted as shown."""
from __future__ import annotations

import re
from dataclasses import replace
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.mind_answer import FULL_HOUSE, NOT_OPENED, answer_id_for, next_showing, one_line, read_word
from orion.schemas.mind_answer import SHOWN_MAX
from orion.schemas.orion_pursuit import MAX_OPEN

BET, STRAIN = "curiosity_finding_bet", "reading_resonance"
QUESTIONS_MAX = 2  # select_priors puts at most two such beliefs on top
_REF = re.compile(r"[a-z_]+:\S+")
_LINE = re.compile(r"^      (Q[12]) \((\S+) about (prior:\S+)\): ", re.M)

Seen = Mapping[tuple[str, str], tuple[int, bool]]


def bet_ref(run_id: str) -> str:
    return f"{BET}:{run_id}"


def strain_ref(resonance_id: str) -> str:
    return f"{STRAIN}:{resonance_id}"


def prior_ref(prior_id: str) -> str:
    return f"prior:{prior_id}"


def still_open(strained: Mapping[str, Any], bets: Any, seen: Seen) -> tuple[dict[str, Any], Any]:
    """(the strains, the bets) without what was answered or asked twice. Before the list is made, so the limit is the same on every arm."""
    kept = {pid: note for pid, note in strained.items() if next_showing(seen, strain_ref(note.resonance_id), prior_ref(pid))}
    lost = {pid: [n for n in notes if next_showing(seen, bet_ref(n.bet_run_id), prior_ref(pid))] for pid, notes in bets.lost.items()}
    return kept, replace(bets, lost={pid: notes for pid, notes in lost.items() if notes})


def with_questions(view: Any) -> Any:
    """The view with one question on each belief that a lost bet or a strain put on top. An id with a space in it names no record, so it is not asked."""
    n, live = 0, []
    for p in view.live_priors:
        source = bet_ref(p.lost_bet_run_id) if p.lost_bet_run_id else strain_ref(p.strain_id) if p.strain_note and p.strain_id else ""
        about = prior_ref(p.prior_id)
        if source and n < QUESTIONS_MAX and all(_REF.fullmatch(r) and len(r) <= 300 for r in (source, about)):
            n += 1
            p = replace(p, question=f"Q{n} ({source} about {about}): what do you make of this belief now? Where an answer goes is said near the end.")
        live.append(p)
    return replace(view, live_priors=live) if n else view


def questions_in(prompt: str) -> dict[str, tuple[str, str]]:
    """handle -> (what came back, the belief), as this prompt asked them."""
    out: dict[str, tuple[str, str]] = {}
    for handle, source, about in _LINE.findall(prompt or ""):
        out.setdefault(handle, (source, about))
    return out


def handles_on(view: Any) -> list[str]:
    return [p.question.split(" ", 1)[0] for p in getattr(view, "live_priors", ()) if getattr(p, "question", "")]


def answer_section(run_id: str, handles: Sequence[str]) -> list[str]:
    """Empty when nothing is asked, so the prompt is then what it was."""
    if not handles:
        return []
    sets = [f'      t.answer_{h.lower()} = "<keep | change | let_go | not_sure> | <why, in one sentence>"' for h in handles]
    return [
        f"WHAT CAME BACK ({' and '.join(handles)}, under your beliefs above). If you want to answer, write it on the same node:",
        "",
        f'    MERGE (t:TurnOutcome {{run_id: "{run_id}"}})',
        "    ON CREATE SET t.written_at = timestamp(), t.continue_line = false",
        "    SET",
        *[line + ("," if i < len(sets) - 1 else "") for i, line in enumerate(sets)],
        "",
        "Take one of the four words. not_sure is a full answer. The answer is kept and changes nothing by itself: a belief you want to change or "
        "retire you change yourself, as described above. Writing nothing is fine too, and is kept as no answer. Each is asked in at most two runs.",
        "",
        "If you want to go after it, open a pursuit in this run and add \" | pursue\" to the answer:",
        "",
        '    python -P -m orion.dig pursue "<what>" --about question --because "<why>" --ref <the prior: ref in the question>',
        '    python -P -m orion.dig pursue next --now | --at <time with zone> | --wait juniper-chat --because "<why>"',
        "",
        f"With no next it rests until you pick it up. At most {MAX_OPEN} can be open, and a refusal says why.",
        "",
    ]


def answers_cypher(run_id: str) -> str:
    from orion.curiosity.worldview import _RUN_ID_RE, LABEL_TURN_OUTCOME

    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (f"MATCH (t:{LABEL_TURN_OUTCOME}) WHERE t.run_id = '{run_id}' "
            "RETURN t.answer_q1 AS q1, t.answer_q2 AS q2 ORDER BY t.written_at DESC LIMIT 1")


def read_answer(raw: Any) -> tuple[str, str, bool]:
    """(the word, why, whether Orion marked it with "pursue"). Anything but one of the four words is not_answered, and its text is kept as the reason."""
    parts = [p.strip() for p in str(raw or "").split("|")]
    pursue = len(parts) > 1 and parts[-1].lower() == "pursue"
    if pursue:
        parts = parts[:-1]
    word = read_word(parts[0])
    if word is None:
        return "not_answered", one_line(" | ".join(p for p in parts if p)), pursue
    return word, one_line(" | ".join(p for p in parts[1:] if p)), pursue


def answer_rows(run_id: str, asked: Mapping[str, tuple[str, str]], props: Optional[Mapping[str, Any]], seen: Seen, *,
                opened: Mapping[str, str], open_now: Optional[int], at: datetime) -> list[dict[str, Any]]:
    """One row for each question of the prompt. ``seen``: the showings of the other runs. ``opened``: what each pursuit of this turn is about ->
    its id. ``open_now``: how many are open. None: that could not be read."""
    rows = []
    for handle, (source, about) in asked.items():
        word, why, marked = read_answer((props or {}).get(handle.lower()))
        pursuit = opened.get(about)
        refused = None
        if marked and pursuit is None:
            refused = FULL_HOUSE if open_now is not None and open_now >= MAX_OPEN else NOT_OPENED
        rows.append({"answer_id": answer_id_for(source, about, run_id), "source_ref": source, "about_ref": about, "run_id": run_id,
                     "shown_count": min(SHOWN_MAX, seen.get((source, about), (0, False))[0] + 1), "answer": word, "reason": why,
                     "pursue": bool(pursuit or refused), "pursuit_id": pursuit, "pursue_refused": refused, "answered_at": at})
    return rows


def others(rows: Iterable[Mapping[str, Any]], run_id: str) -> list[Mapping[str, Any]]:
    """The showings of every run but this one: a turn that is stored twice is one showing."""
    return [r for r in rows if r["run_id"] != run_id]
