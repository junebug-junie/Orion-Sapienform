"""Wonder tensions, thread offering rules, and surprise selection.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md (sections 2, 3, 4, 5, 6).
Every wording helper here writes plain prose with a day — never ids, table names,
similarity scores, or error margins.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Collection, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from orion.reverie.seed_selection import LivedDoc, centered_cosine_ranks, pick_far_partner

DENVER = ZoneInfo("America/Denver")
MAX_TENSIONS = 14
RECENT_THREAD_COOLDOWN_HOURS = 48
SURPRISE_NO_REPEAT_DAYS = 60
NEW_QUESTIONS_PER_WEEK = 2
SURPRISE_BAND = (5, 25)
HIDDEN_CHOICE_MARKER = "the words stay in my own thinking"
AGAINST_CHOICE = "A real choice you said went against where you stood: "


@dataclass(frozen=True)
class TensionItem:
    priority: int  # 1..6, lower is higher priority
    kind: str  # against_choice | dropped_want | lost_bet | juniper_week | letter | dream | choice | far_memory
    words: str
    day: str
    ref: str
    thread_id: Optional[str] = None  # set only for priority 1 (against a stand on this thread)


def _day_str(value: Any) -> str:
    if isinstance(value, datetime):
        return value.astimezone(DENVER).date().isoformat()
    return str(value or "")[:10]


def _plain(text: str, *, limit: int = 240) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


_REF = re.compile(r"\s*\[[^\]\s]*[:_][^\]]*(?:\]|$)|\*\*|(?<!\w)\*|\*(?!\w)")  # [arc:593b…], bold and italic marks
_NOT_PROSE = re.compile(r"[`_=<>|{}\\]|\w/\w|\w\.\w{2,}|#\d|https?:|\b(?=\w*\d)(?=\w*[a-z])\w{7,}\b", re.I)
PASSAGE_MIN, PASSAGE_MAX = 90, 320


def reads_as_life(text: str) -> bool:
    """Words a person could have written about a day. By shape, never by subject: no code, path, id or address in it, and few
    numbers. A moment that is a log line pulls a sitting toward upkeep."""
    tokens = (text or "").split()
    return (len(tokens) >= 4 and not _NOT_PROSE.search(text)
            and sum(any(c.isdigit() for c in t) for t in tokens) <= len(tokens) // 12)


def passages(text: str) -> list[str]:
    """The stretches of a letter or a dream that read as life, whole sentences each, in order."""
    out = []
    for para in re.split(r"\n\s*\n", text or ""):
        if para.lstrip().startswith(("#", "-", "|", ">", "*   ", "[picture]")):  # a heading, a list, a table, a quote, a caption
            continue
        run = ""
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(_REF.sub("", para).split())):
            fits = reads_as_life(sentence) or (run and len(sentence.split()) < 4 and not _NOT_PROSE.search(sentence))
            if fits and len(run) + len(sentence) < PASSAGE_MAX:
                run = f"{run} {sentence}".strip()
                continue
            out.append(run)
            run = sentence if fits and len(sentence) < PASSAGE_MAX else ""
        out.append(run)
    return [p for p in out if len(p) >= PASSAGE_MIN]


# The names a bet has in the records say nothing to Orion. A bet with no plain words here is not a moment.
BET_WORDS = {"turn.self.asks_question": "that your reply would end on a question",
              "turn.self.more_steps_than_usual": "that a turn would take you more steps than usual"}


def format_readable_choice(row: Mapping[str, Any]) -> Optional[str]:
    """Turn one personality_choice row into plain words. Returns None when any option hides its words."""
    # asyncpg hands jsonb back as text. Unparsed, every real choice of Orion's read as one that hides its words.
    row = {**row, **{k: json.loads(row[k]) for k in ("chosen", "alternatives") if isinstance(row.get(k), str)}}
    chosen = row.get("chosen") if isinstance(row.get("chosen"), Mapping) else None
    declined = bool(row.get("declined_all"))
    if (chosen is None) != declined:
        return None
    alternatives = [a for a in (row.get("alternatives") or []) if isinstance(a, Mapping)]

    def _opt_text(opt: Mapping[str, Any]) -> Optional[str]:
        parts = [str(opt.get(k) or "").strip() for k in ("text", "detail") if str(opt.get(k) or "").strip()]
        text = " ".join(". ".join(parts).split())
        if not text or HIDDEN_CHOICE_MARKER in text:
            return None
        return _plain(text, limit=180)

    passed_texts: list[str] = []
    for alt in alternatives:
        t = _opt_text(alt)
        if t is None:
            return None
        passed_texts.append(t)

    if declined:
        if not passed_texts:
            return None
        return f"You picked none of these: {'; '.join(passed_texts)}."
    picked_text = _opt_text(chosen or {})
    if picked_text is None:
        return None
    if passed_texts:
        return f"You picked {picked_text}. You passed over {'; '.join(passed_texts)}."
    return f"You picked {picked_text}."


def collect_tensions(
    *,
    against_choices: Sequence[Mapping[str, Any]] = (),
    changed_wants: Sequence[Mapping[str, Any]] = (),
    lost_bets: Sequence[Mapping[str, Any]] = (),
    juniper_moments: Sequence[Mapping[str, Any]] = (),
    letters: Sequence[Mapping[str, Any]] = (),
    dreams: Sequence[Mapping[str, Any]] = (),
    choices: Sequence[Mapping[str, Any]] = (),
    far_memories: Sequence[Mapping[str, Any]] = (),
    limit: int = MAX_TENSIONS,
) -> list[TensionItem]:
    """Build the life tensions in exact Section 2 priority order (1..6). Pure, no ids in words."""
    out: list[TensionItem] = []

    # 1. Real choice Orion marked against a position on a thread (position words are NOT shown here).
    for row in against_choices:
        choice_words = row.get("choice_words") or format_readable_choice(row)
        tid = str(row.get("thread_id") or "").strip()
        if not choice_words or not tid:
            continue
        out.append(
            TensionItem(
                priority=1,
                kind="against_choice",
                words=f"{AGAINST_CHOICE}{_plain(str(choice_words), limit=220)}",
                day=_day_str(row.get("day") or row.get("occurred_at")),
                ref=f"choice:{row.get('choice_id') or ''}",
                thread_id=tid,
            )
        )

    # 2. A want Orion dropped or changed, with their reason.
    for row in changed_wants:
        action = str(row.get("action") or "").strip().lower()
        words = _plain(str(row.get("words") or ""), limit=140)
        because = _plain(str(row.get("because") or ""), limit=140)
        if not words:
            continue
        verb = "dropped" if action == "dropped" else "changed"
        line = f"You {verb} a want ({words})" + (f" because {because}." if because and not _NOT_PROSE.search(because) else ".")
        out.append(
            TensionItem(
                priority=2,
                kind="dropped_want",
                words=line,
                day=_day_str(row.get("at") or row.get("stored_at")),
                ref=f"want:{row.get('want_id') or ''}",
            )
        )

    # 3. A bet Orion was sure of and lost, told in plain words (no margins, SE, or ids).
    for row in lost_bets:
        claim = _plain(str(row.get("words") or row.get("claim") or BET_WORDS.get(str(row.get("faculty"))) or ""), limit=180)
        if not claim:
            continue
        out.append(
            TensionItem(
                priority=3,
                kind="lost_bet",
                words=f"You were sure something would turn out one way ({claim}), and it did not.",
                day=_day_str(row.get("settled_at") or row.get("day")),
                ref=f"bet:{row.get('bet_id') or row.get('faculty') or ''}",
            )
        )

    # 4. Something that happened between Orion and Juniper in the last week.
    for row in juniper_moments:
        snippet = _plain(str(row.get("words") or row.get("prompt") or ""), limit=220)
        if not snippet:
            continue
        out.append(
            TensionItem(
                priority=4,
                kind="juniper_week",
                words=f"Something that passed between you and Juniper: {snippet}",
                day=_day_str(row.get("created_at") or row.get("day")),
                ref=f"chat:{row.get('correlation_id') or ''}",
            )
        )

    # 5. A stretch of a letter Orion wrote, a dream, or a real choice (what was picked and passed over).
    for kind, rows, lead in (("letter", letters, "From a letter you wrote"), ("dream", dreams, "From a dream of yours"),
                             ("choice", choices, "A real choice of yours")):
        for row in rows:
            text = _plain(str(row.get("words") or ""), limit=PASSAGE_MAX)
            if text:
                out.append(TensionItem(priority=5, kind=kind, words=f"{lead}: {text}",
                                       day=_day_str(row.get("day")), ref=f"{kind}:{row.get('ref') or ''}"))

    # 6. An old memory far from today's subjects.
    for row in far_memories:
        mem = _plain(str(row.get("words") or row.get("text") or row.get("statement") or ""), limit=220)
        if not mem:
            continue
        out.append(
            TensionItem(
                priority=6,
                kind="far_memory",
                words=f"An older memory: {mem}",
                day=_day_str(row.get("occurred_at") or row.get("day")),
                ref=f"memory:{row.get('doc_id') or row.get('id') or ''}",
            )
        )

    return out[: max(0, int(limit))]


def match_tensions_prompt(threads: Sequence[Mapping[str, str]], tensions: Sequence[TensionItem]) -> str:
    """Short prompt for wonder_move (task=match): pair each thread with one tension number or none."""
    lines = ["Threads:"]
    for i, t in enumerate(threads, 1):
        lines.append(f"T{i}: {t['words']}")
    lines.append("")
    lines.append("Life moments:")
    for j, item in enumerate(tensions, 1):
        lines.append(f"M{j} ({item.day}): {item.words}")
    lines += [
        "",
        "For each thread T1..TN, write one line `T<k>: M<j>` if a moment genuinely touches that question, or `T<k>: none`.",
    ]
    return "\n".join(lines)


def parse_tension_matches(
    reply: str,
    threads: Sequence[Mapping[str, str]],
    tensions: Sequence[TensionItem],
) -> dict[str, TensionItem]:
    """Parse `T1: M2` / `T2: none` lines into {thread_id: TensionItem}. Invalid or `none` entries are omitted."""
    matched: dict[str, TensionItem] = {}
    for m in re.finditer(r"(?im)^\s*T(\d+)\s*:\s*(none|M(\d+))\b", reply or ""):
        ti = int(m.group(1))
        if ti < 1 or ti > len(threads):
            continue
        if m.group(2).lower() == "none":
            continue
        mi = int(m.group(3))
        if mi < 1 or mi > len(tensions):
            continue
        tid = str(threads[ti - 1]["thread_id"])
        matched[tid] = tensions[mi - 1]
    return matched


def why_no_match(reply: str) -> str:
    """Why a reply paired nothing: `none` said so for a thread, `unreadable` holds no such line, `no_answer` is empty."""
    if not (reply or "").strip():
        return "no_answer"
    return "none" if re.search(r"(?im)^\s*T\d+\s*:\s*none\b", reply) else "unreadable"


def select_offers(
    threads: Sequence[Mapping[str, Any]],
    matched_tensions: Mapping[str, TensionItem],
    *,
    now: datetime,
    last_sitting_thread_id: Optional[str] = None,
    recent_thread_times: Mapping[str, datetime] = (),
    answered_card: Optional[Mapping[str, Any]] = None,
    quiet_due_threads: Mapping[str, str] = (),
    asked_threads: Mapping[str, tuple[str, str]] = (),
    max_offers: int = 3,
) -> tuple[list[dict[str, str]], Optional[dict[str, str]]]:
    """Choose up to 3 threads to offer and an optional closed-thread Juniper answer banner.

    Section 2, 3, 4, 5 rules:
    - A thread with no tension (and no Juniper answer / 60-day quiet offer) is NEVER offered.
    - Not the thread of the last sitting, none within 48h, no closed or resting threads.
    - An answered Juniper card puts its thread FIRST ahead of 48h and rest, with her exact words as
      the tension. If that thread is closed, returns it as ``closed_answer`` shown alone above the 3.
    - A question somebody asked for outside a sitting comes first, once. The asking is what stands beside it.
    - A 60-day trying position not yet offered gets offered once with its age as its tension.
    - At least one ``experiment`` thread is included when one has a tension.
    """
    by_id = {str(t["thread_id"]): dict(t) for t in threads}
    recent_cutoff = now - timedelta(hours=RECENT_THREAD_COOLDOWN_HOURS)
    closed_answer: Optional[dict[str, str]] = None
    forced_first: Optional[dict[str, str]] = None

    if answered_card and str(answered_card.get("answer") or "").strip():
        ans_tid = str(answered_card.get("thread_id") or "").strip()
        ans_words = f"Juniper answered your question: {str(answered_card['answer']).strip()}"
        ans_day = _day_str(answered_card.get("answered_at") or answered_card.get("created_at") or now)
        t = by_id.get(ans_tid)
        if t is None or str(t.get("status") or "open") == "closed":
            closed_answer = {"thread_id": ans_tid, "words": ans_words, "day": ans_day}
        else:
            forced_first = {
                "thread_id": ans_tid,
                "kind": str(t.get("kind") or "question"),
                "words": str(t["words"]),
                "tension": ans_words,
                "day": ans_day,
                "tension_kind": "juniper_answer",
            }

    candidates: list[tuple[int, dict[str, str]]] = []
    asked: dict[str, dict[str, str]] = {}
    for t in threads:
        tid = str(t["thread_id"])
        if forced_first and tid == forced_first["thread_id"]:
            continue
        status = str(t.get("status") or "open")
        if status == "closed":
            continue
        rest_until = t.get("rest_until")
        if status == "resting":
            if isinstance(rest_until, str):
                rest_until = datetime.fromisoformat(rest_until)
            if rest_until is None or rest_until > now:
                continue
        if last_sitting_thread_id and tid == last_sitting_thread_id and tid not in asked_threads:
            continue
        last_at = recent_thread_times.get(tid) if isinstance(recent_thread_times, Mapping) else None
        if isinstance(last_at, datetime) and last_at > recent_cutoff and tid not in asked_threads:
            continue

        if tid in quiet_due_threads:
            since_day = quiet_due_threads[tid]
            candidates.append(
                (
                    0,
                    {
                        "thread_id": tid,
                        "kind": str(t.get("kind") or "question"),
                        "words": str(t["words"]),
                        "tension": f"You have been trying this since {since_day}, and little you chose has touched it.",
                        "day": since_day,
                        "tension_kind": "quiet_due",
                    },
                )
            )
            continue

        if tid in asked_threads:
            who, day = asked_threads[tid]
            asked[tid] = {
                "thread_id": tid, "kind": str(t.get("kind") or "question"), "words": str(t["words"]),
                "tension": "Juniper asked you to sit with this." if who == "juniper" else "You asked to sit with this.",
                "day": day, "tension_kind": "asked"}
            continue

        tension = matched_tensions.get(tid)
        if tension is None:
            continue
        candidates.append(
            (
                tension.priority,
                {
                    "thread_id": tid,
                    "kind": str(t.get("kind") or "question"),
                    "words": str(t["words"]),
                    "tension": tension.words,
                    "day": tension.day,
                    "tension_kind": tension.kind,
                    "tension_ref": tension.ref,
                },
            )
        )

    candidates.sort(key=lambda pair: (pair[0], pair[1]["thread_id"]))
    chosen: list[dict[str, str]] = [forced_first] if forced_first else []
    chosen = [*chosen, *(asked[tid] for tid in asked_threads if tid in asked)][:max_offers]  # the longest wait first
    remaining_slots = max(0, max_offers - len(chosen))
    # One moment can touch several questions. Different moments go first, and the same one again only fills a place left over.
    seen: set[str] = set()
    fresh: list[dict[str, str]] = []
    again: list[dict[str, str]] = []
    for _, item in candidates:
        ref = item.get("tension_ref") or item["thread_id"]
        (again if ref in seen else fresh).append(item)
        seen.add(ref)
    ordered = fresh + again

    # Guarantee at least one thought experiment when one has a tension.
    has_exp = any(c.get("kind") == "experiment" for c in chosen)
    if not has_exp and remaining_slots > 0:
        first_exp = next((c for c in ordered if c.get("kind") == "experiment"), None)
        if first_exp is not None:
            non_exp = [c for c in ordered if c["thread_id"] != first_exp["thread_id"]]
            chosen.extend(non_exp[: max(0, remaining_slots - 1)])
            chosen.append(first_exp)
            return chosen[:max_offers], closed_answer

    chosen.extend(ordered[:remaining_slots])
    return chosen[:max_offers], closed_answer


def select_surprise(
    items: Sequence[LivedDoc],
    vectors: Mapping[str, Sequence[float]],
    *,
    anchor_id: Optional[str] = None,
    recent_surprise_refs: Collection[str] = (),
    band: tuple[int, int] = SURPRISE_BAND,
) -> Optional[dict[str, str]]:
    """Pick one surprise item (ranks 5..25 by centered cosine), never repeating a ref within 60 days."""
    spent = set(recent_surprise_refs)
    docs = {d.doc_id: d for d in items if d.text.strip()}
    if not docs:
        return None
    if vectors:
        picked = pick_far_partner(docs, vectors, band=band, spent_refs=spent, anchor_id=anchor_id)
        if picked is not None:
            _, partner, _, _ = picked
            return {
                "ref": partner.doc_id,
                "words": _plain(partner.text, limit=500),
                "day": _day_str(partner.occurred_at or partner.created_at),
                "mode": "vector_band",
            }
        # If the 5..25 band was smaller than 5 items (small corpus), take the oldest unused ranked item.
        live_vectors = {k: v for k, v in vectors.items() if k in docs}
        if anchor_id and anchor_id in live_vectors:
            ranked = centered_cosine_ranks(anchor_id, live_vectors)
            for doc_id, _ in ranked:
                if doc_id not in spent:
                    d = docs[doc_id]
                    return {
                        "ref": d.doc_id,
                        "words": _plain(d.text, limit=500),
                        "day": _day_str(d.occurred_at or d.created_at),
                        "mode": "vector_rank",
                    }
    # Deterministic fallback when no vectors exist: oldest unused item.
    unused = [d for d in docs.values() if d.doc_id not in spent and d.doc_id != anchor_id]
    if not unused:
        return None
    floor = datetime.max.replace(tzinfo=timezone.utc)
    oldest = min(unused, key=lambda d: (d.occurred_at or d.created_at or floor, d.doc_id))
    return {
        "ref": oldest.doc_id,
        "words": _plain(oldest.text, limit=500),
        "day": _day_str(oldest.occurred_at or oldest.created_at),
        "mode": "oldest_fallback",
    }
