"""What came back to Orion, how often it was shown, and what they said. Pure. (Join 6, part 6c; orion/schemas/mind_answer.py)

The answers to wrong guesses and to wants keep their own tables. ``from_miss_answer`` and ``from_want_event`` read them as the same shape, and
``together`` counts an answer that is in both places once."""
from __future__ import annotations

import hashlib
from typing import Any, Iterable, Mapping, Optional, get_args

from orion.schemas.mind_answer import REASON_MAX, SHOWN_MAX, MindAnswerV1, MindAnswerWord

WORDS: tuple[str, ...] = tuple(w for w in get_args(MindAnswerWord) if w != "not_answered")
COLUMNS: tuple[str, ...] = tuple(MindAnswerV1.model_fields)
INSERT_SQL = (f"INSERT INTO mind_answer ({', '.join(COLUMNS)}) VALUES ({', '.join(f'%({c})s' for c in COLUMNS)}) "
              "ON CONFLICT (answer_id) DO NOTHING")

FULL_HOUSE = "5 pursuits are open already"
NOT_OPENED = "no pursuit was opened in this run"

_MISS = {"changed": "change", "dropped": "let_go", "wrong_link": "keep", "disputed": "keep", "bad_luck": "keep", "not_answered": "not_answered"}
# A want that is spoken, tried or met is not an answer to something that came back.
_WANT = {"held": "keep", "waiting": "keep", "still_open": "keep", "changed": "change", "rested": "let_go", "dropped": "let_go"}


def answer_id_for(source_ref: str, about_ref: str, run_id: str) -> str:
    """One bet can be about two beliefs and one guess about two claims, so what the answer is about is part of the id."""
    return "ma_" + hashlib.sha256(f"{source_ref}|{about_ref}|{run_id}".encode()).hexdigest()[:24]


def one_line(words: Any, longest: int = REASON_MAX) -> str:
    text = " ".join(words.split()) if isinstance(words, str) else ""
    return text if len(text) <= longest else text[: longest - 1] + "…"


def read_word(said: Any) -> Optional[str]:
    """One of the four words, however it is spelled ("let go", "Not-sure"). Anything else is None: a word is never guessed."""
    word = "_".join(str(said or "").lower().replace("-", " ").replace("_", " ").split())
    return word if word in WORDS else None


def showings(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], tuple[int, bool]]:
    """(source, about) -> (how often it was shown, whether it is closed). An answer closes it, and so does the second silence."""
    out: dict[tuple[str, str], tuple[int, bool]] = {}
    for r in rows:
        pair = (str(r["source_ref"]), str(r["about_ref"]))
        shown, closed = out.get(pair, (0, False))
        shown = max(shown, int(r["shown_count"]))
        out[pair] = (shown, closed or r["answer"] != "not_answered" or shown >= SHOWN_MAX)
    return out


def next_showing(seen: Mapping[tuple[str, str], tuple[int, bool]], source_ref: str, about_ref: str) -> Optional[int]:
    """1 or 2: which showing the next one would be. None: it is not asked again."""
    shown, closed = seen.get((source_ref, about_ref), (0, False))
    return None if closed else shown + 1


def from_miss_answer(row: Mapping[str, Any]) -> dict[str, Any]:
    source, about = f"mind_expectation:{row['expectation_id']}", f"understanding_claim:{row['root_claim_id']}"
    return {"answer_id": answer_id_for(source, about, row["run_id"]), "source_ref": source, "about_ref": about, "run_id": row["run_id"],
            "shown_count": int(row["shown_count"]), "answer": _MISS[row["answer"]], "reason": row.get("reason") or "", "pursue": False,
            "pursuit_id": None, "pursue_refused": None, "answered_at": row["answered_at"]}


def from_want_event(row: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """None: that act on a want is not an answer. A want is asked about as often as it is touched, so there is no count: 1."""
    if row["action"] not in _WANT:
        return None
    source, about, run_id = f"orion_want_event:{row['event_id']}", f"orion_want:{row['want_id']}", row.get("turn_corr") or row["event_id"]
    return {"answer_id": answer_id_for(source, about, run_id), "source_ref": source, "about_ref": about, "run_id": run_id, "shown_count": 1,
            "answer": _WANT[row["action"]], "reason": row.get("because") or "", "pursue": False, "pursuit_id": None, "pursue_refused": None,
            "answered_at": row["at"]}


def together(own: Iterable[Mapping[str, Any]], *native: Iterable[Optional[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Every answer once. The mind_answer row wins, because only it can say "not sure" and which pursuit came of it."""
    out = {r["answer_id"]: dict(r) for rows in native for r in rows if r is not None}
    out.update({r["answer_id"]: dict(r) for r in own})
    return sorted(out.values(), key=lambda r: (r["answered_at"], r["answer_id"]))
