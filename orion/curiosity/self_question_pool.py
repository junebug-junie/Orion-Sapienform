"""Self-question pool: seed YAML, family draw, pinned floor, and the door.

Pure module — no Hub, no Postgres. Task 3 persists ask records.

The door (docs/superpowers/specs/2026-11-25-orion-self-reflection-drift-design.md): every question
Orion writes for its own self-inquiry (a sitting's ``:SelfQuestionMint``, or the self-monitor's
"Why?" question) is stored ``door = 'held'`` and is never picked, nor offered as an open lived
question, until the local judge (services/orion-hub/scripts/self_question_door.py) admits it.
``routed`` (operational, sent to the investigate line), ``demoted`` (admitted, but its sitting's
finding was operational) and ``unjudged`` (no label after the retries) are never picked either.
``door IS NULL`` is a row written before the door existed: eligible as before, until the one-time
backfill holds it. Juniper's questions never pass the door: their ``door`` is ignored.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence

import yaml

Family = Literal["lived", "anatomy"]
MintedBy = Literal["juniper", "orion"]
QuestionStatus = Literal["open", "answered", "parked"]
Door = Literal["held", "admitted", "routed", "demoted", "unjudged"]

DOOR_HELD, DOOR_ADMITTED, DOOR_ROUTED, DOOR_DEMOTED, DOOR_UNJUDGED = (
    "held", "admitted", "routed", "demoted", "unjudged",
)
DOOR_VALUES = (DOOR_HELD, DOOR_ADMITTED, DOOR_ROUTED, DOOR_DEMOTED, DOOR_UNJUDGED)

_DEFAULT_SEED_PATH = Path(__file__).with_name("self_question_seed.yaml")
_EPOCH = datetime.min.replace(tzinfo=timezone.utc)

SELECT_ALL_SQL = (
    "SELECT question_id, text, family, pinned, minted_by, words_by, status, ask_count, last_asked_at, door "
    "FROM curiosity_self_questions"
)

UPSERT_ASK_SQL = (
    "INSERT INTO curiosity_self_questions "
    "(question_id, text, family, pinned, minted_by, status, ask_count, last_asked_at, words_by) "
    "VALUES ($1, $2, $3, $4, $5, $6, 1, $7, $8) "
    "ON CONFLICT (question_id) DO UPDATE SET "
    "ask_count = curiosity_self_questions.ask_count + 1, "
    "last_asked_at = EXCLUDED.last_asked_at, "
    "words_by = COALESCE(curiosity_self_questions.words_by, EXCLUDED.words_by)"
)

# A picked question that could not start (issue #5682). The ask is not recorded: the sitting did not happen,
# so ask_count and last_asked_at stay as they are.
UPSERT_SKIP_SQL = (
    "INSERT INTO curiosity_self_questions "
    "(question_id, text, family, pinned, minted_by, status, words_by, last_skip_at, last_skip_reason, skip_count) "
    "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 1) "
    "ON CONFLICT (question_id) DO UPDATE SET "
    "last_skip_at = EXCLUDED.last_skip_at, "
    "last_skip_reason = EXCLUDED.last_skip_reason, "
    "skip_count = COALESCE(curiosity_self_questions.skip_count, 0) + 1"
)

# A sitting's mint. A new row is held at the door. A re-mint of an existing Orion row is held again
# when its text changed (new words are unjudged words) or when it predates the door; a demoted row
# stays demoted (its own sitting already answered it as plumbing).
UPSERT_MINT_SQL = (
    "INSERT INTO curiosity_self_questions "
    "(question_id, text, family, pinned, minted_by, status, door) "
    "VALUES ($1, $2, $3, $4, 'orion', 'open', 'held') "
    "ON CONFLICT (question_id) DO UPDATE SET "
    "door = CASE WHEN curiosity_self_questions.door = 'demoted' THEN 'demoted' "
    "WHEN curiosity_self_questions.door IS NULL "
    "OR curiosity_self_questions.text IS DISTINCT FROM EXCLUDED.text THEN 'held' "
    "ELSE curiosity_self_questions.door END, "
    "door_attempts = CASE WHEN curiosity_self_questions.door IS DISTINCT FROM 'demoted' "
    "AND curiosity_self_questions.text IS DISTINCT FROM EXCLUDED.text THEN 0 "
    "ELSE curiosity_self_questions.door_attempts END, "
    "text = EXCLUDED.text, family = EXCLUDED.family, "
    "status = CASE WHEN curiosity_self_questions.status = 'parked' "
    "THEN 'parked' ELSE 'open' END "
    # Never rewrite a Juniper question: its row would keep minted_by='juniper' while
    # holding Orion's text, and that text is quoted into the task anchor as hers.
    "WHERE curiosity_self_questions.minted_by = 'orion'"
)

UPSERT_SEED_SQL = (
    "INSERT INTO curiosity_self_questions "
    "(question_id, text, family, pinned, minted_by, status, words_by) "
    "VALUES ($1, $2, $3, $4, $5, 'open', $6) "
    "ON CONFLICT (question_id) DO NOTHING"
)

# Another organ's Orion-written question (the self-monitor's "Why?"): held at the door, never
# rewrites an existing row (its id is deterministic per episode).
INSERT_HELD_SQL = (
    "INSERT INTO curiosity_self_questions "
    "(question_id, text, family, pinned, minted_by, status, door) "
    "VALUES ($1, $2, $3, false, 'orion', 'open', 'held') "
    "ON CONFLICT (question_id) DO NOTHING"
)

# Same insert for SQLAlchemy named binds (orion-thought store). Keep in lockstep with INSERT_HELD_SQL.
INSERT_HELD_SQL_NAMED = (
    "INSERT INTO curiosity_self_questions "
    "(question_id, text, family, pinned, minted_by, status, door) "
    "VALUES (:qid, :text, :family, false, 'orion', 'open', 'held') "
    "ON CONFLICT (question_id) DO NOTHING"
)

PARK_SQL = (
    "UPDATE curiosity_self_questions SET status = 'parked' "
    "WHERE question_id = $1 RETURNING question_id, status"
)

PIN_SQL = (
    "UPDATE curiosity_self_questions SET pinned = true, status = 'open' "
    "WHERE question_id = $1 RETURNING question_id, pinned, status"
)


@dataclass(frozen=True)
class SelfQuestion:
    question_id: str
    text: str
    family: Family
    pinned: bool
    minted_by: MintedBy
    status: QuestionStatus
    ask_count: int
    last_asked_at: Optional[datetime]
    door: Optional[Door] = None
    words_by: Optional[MintedBy] = None


def load_seed_questions(path: Path | None = None) -> list[SelfQuestion]:
    """Load Juniper's pinned starter pack from YAML."""
    seed_path = path or _DEFAULT_SEED_PATH
    raw = yaml.safe_load(seed_path.read_text(encoding="utf-8"))
    rows = raw.get("questions") if isinstance(raw, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f"seed file {seed_path} must contain a questions list")

    out: list[SelfQuestion] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        out.append(
            SelfQuestion(
                question_id=str(row["question_id"]),
                text=str(row["text"]),
                family=row["family"],
                pinned=bool(row.get("pinned", False)),
                minted_by=row.get("minted_by", "juniper"),
                status="open",
                ask_count=0,
                last_asked_at=None,
                words_by=row.get("words_by"),
            )
        )
    return out


# Evolving self (docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 1).
SELF_NOW_QUESTION_ID = "self.now"
SELF_NOW_MIN_INTERVAL_SEC = 24 * 3600


def is_self_now_question(question_id: str) -> bool:
    """True for the "Who am I now, and how have I been showing up?" question."""
    return str(question_id or "").strip() == SELF_NOW_QUESTION_ID


def self_now_eligible(
    q: SelfQuestion,
    *,
    now: datetime,
    last_version_at: Optional[datetime],
    newest_material_at: Optional[datetime],
    min_interval_sec: float = SELF_NOW_MIN_INTERVAL_SEC,
) -> bool:
    """Whether `self.now` may enter the self-inquiry draw right now (spec part 1).

    At most once per `min_interval_sec` (default 24h) since `q.last_asked_at`, and
    once a first `self.now` version exists (`last_version_at` is not None), only when
    a letter, a want or a chat is newer than `last_version_at` (the last answer given).
    """
    anchor = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    if q.last_asked_at is not None:
        ref = q.last_asked_at if q.last_asked_at.tzinfo else q.last_asked_at.replace(tzinfo=timezone.utc)
        if (anchor - ref).total_seconds() < min_interval_sec:
            return False
    if last_version_at is None:
        return True
    if newest_material_at is None:
        return False
    last_v = last_version_at if last_version_at.tzinfo else last_version_at.replace(tzinfo=timezone.utc)
    newest_m = newest_material_at if newest_material_at.tzinfo else newest_material_at.replace(tzinfo=timezone.utc)
    return newest_m > last_v


# The voice mirror's pinned question (docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md).
# It stays pinned, so the weekly floor still asks it, but its answer renders whole as the voice note
# in WHO YOU ARE, never in the shared lived lane, the lived gists, or relevance. Every reader of the
# "pinned lived" set goes through ``rendered_lived_question_ids`` so chat and evals see one set.
VOICE_QUESTION_ID = "lived.voice"
LIVED_CONCEPT_PREFIX = "self:lived:"


def rendered_lived_question_ids(path: Path | None = None) -> tuple[str, ...]:
    """Pinned lived seed questions that render in the shared lived lane, in seed-YAML order.

    That is every ``pinned`` question of family ``lived`` except ``VOICE_QUESTION_ID`` and the
    surface-specific ``showing.*`` questions (spec part 4, Patch 2). This is a render filter, not
    an un-pin: ``_needs_pinned_floor`` still sees them as pinned."""
    from orion.curiosity.self_showing import is_showing_question

    return tuple(
        q.question_id
        for q in load_seed_questions(path)
        if q.pinned and q.family == "lived" and q.question_id != VOICE_QUESTION_ID
        and not is_showing_question(q.question_id)
    )


def rendered_lived_concept_ids(path: Path | None = None) -> tuple[str, ...]:
    """``rendered_lived_question_ids`` as ``self_concept_history`` concept ids (``self:lived:<id>``)."""
    return tuple(f"{LIVED_CONCEPT_PREFIX}{qid}" for qid in rendered_lived_question_ids(path))


def is_voice_question(question_id: str) -> bool:
    """True for the voice question, given either its bare id or its ``self:lived:`` concept id."""
    return str(question_id or "").removeprefix(LIVED_CONCEPT_PREFIX) == VOICE_QUESTION_ID


def with_ask_recorded(q: SelfQuestion, *, now: datetime) -> SelfQuestion:
    """Return a copy with ask_count incremented and last_asked_at set."""
    return replace(q, ask_count=q.ask_count + 1, last_asked_at=now)


def _parse_last_asked_at(raw: Any) -> Optional[datetime]:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    ref = datetime.fromisoformat(str(raw))
    return ref if ref.tzinfo else ref.replace(tzinfo=timezone.utc)


def _row_to_question(row: Mapping[str, Any], *, fallback: SelfQuestion | None = None) -> SelfQuestion:
    base = fallback
    return SelfQuestion(
        question_id=str(row["question_id"]),
        text=str(row.get("text") or (base.text if base else "")),
        family=row.get("family") or (base.family if base else "lived"),
        pinned=bool(row.get("pinned") if "pinned" in row else (base.pinned if base else False)),
        minted_by=row.get("minted_by") or (base.minted_by if base else "juniper"),
        status=row.get("status") or (base.status if base else "open"),
        ask_count=int(row.get("ask_count") or 0),
        last_asked_at=_parse_last_asked_at(row.get("last_asked_at")),
        door=row.get("door") if "door" in row else (base.door if base else None),
        words_by=row.get("words_by") if row.get("words_by") is not None else (base.words_by if base else None),
    )


#: Questions that were replaced, and by which. Their rows stay in Postgres, because old answers point at
#: them; they are never asked, whatever the row's status says.
REPLACED_BY = {"anatomy.made_of": "anatomy.as_one"}
RETIRED_QUESTION_IDS = frozenset(REPLACED_BY)


def merge_seed_with_rows(
    seed: Sequence[SelfQuestion], rows: Sequence[Mapping[str, Any]]
) -> list[SelfQuestion]:
    """Merge YAML seed with Postgres rows; DB ask stats win on id collision."""
    by_id = {q.question_id: q for q in seed}
    extras: list[SelfQuestion] = []
    for row in rows:
        qid = str(row["question_id"])
        if qid in by_id:
            base = by_id[qid]
            by_id[qid] = _row_to_question(row, fallback=base)
        else:
            extras.append(_row_to_question(row))
    # A replacement takes over its predecessor's place in the queue. Without this it counts as never asked,
    # goes first, and takes the turn of whatever was waiting ("Who am I now?").
    for old in (q for q in extras if q.question_id in REPLACED_BY):
        new = by_id.get(REPLACED_BY[old.question_id])
        if new is not None and new.last_asked_at is None and old.last_asked_at is not None:
            by_id[new.question_id] = replace(new, last_asked_at=old.last_asked_at)
    return list(by_id.values()) + extras


def passes_door(q: SelfQuestion, *, door_enabled: bool = True) -> bool:
    """Whether the door lets ``q`` be asked as self-inquiry. Juniper's questions always pass (they
    never go through the door); an Orion question passes only when admitted, or when it was written
    before the door (``door`` None). With the door off, every question passes, as before."""
    if not door_enabled or q.minted_by != "orion":
        return True
    return q.door is None or q.door == DOOR_ADMITTED




def _eligible(pool: Sequence[SelfQuestion], *, door_enabled: bool = True) -> list[SelfQuestion]:
    return [q for q in pool if q.status != "parked" and q.question_id not in RETIRED_QUESTION_IDS
            and passes_door(q, door_enabled=door_enabled)]


def _age_days(last_asked_at: Optional[datetime], now: datetime) -> Optional[float]:
    if last_asked_at is None:
        return None
    ref = last_asked_at
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    anchor = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    return (anchor - ref).total_seconds() / 86400.0


def _needs_pinned_floor(q: SelfQuestion, *, pinned_floor_days: float, now: datetime) -> bool:
    if not (q.pinned and q.family == "lived"):
        return False
    age = _age_days(q.last_asked_at, now)
    return age is None or age >= pinned_floor_days


def _pick_sort_key(q: SelfQuestion) -> tuple:
    """Never-asked first, then oldest, then lowest ask_count."""
    return (
        q.last_asked_at is not None,
        q.last_asked_at or _EPOCH,
        q.ask_count,
    )


def _want_lived(recent_families: Sequence[str], lived_weight: float, rng: random.Random) -> bool:
    window = list(recent_families)[-12:]
    if not window:
        return rng.random() < lived_weight
    lived_share = sum(1 for f in window if f == "lived") / len(window)
    if lived_share < lived_weight:
        return True
    if lived_share > lived_weight + 0.05:
        return False
    return rng.random() < lived_weight


def pick_question(
    *,
    pool: Sequence[SelfQuestion],
    recent_families: Sequence[str],
    lived_weight: float = 0.75,
    pinned_floor_days: float = 7.0,
    now: datetime | None = None,
    rng: random.Random | None = None,
    door_enabled: bool = True,
) -> SelfQuestion:
    """Choose the next self-inquiry question from the pool. A question the door has not admitted is
    never chosen (``passes_door``)."""
    anchor = now or datetime.now(timezone.utc)
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=timezone.utc)
    roll = rng or random.Random()

    candidates = _eligible(pool, door_enabled=door_enabled)
    if not candidates:
        raise ValueError("pool has no eligible (non-parked, door-admitted) questions")

    floor = [q for q in candidates if _needs_pinned_floor(q, pinned_floor_days=pinned_floor_days, now=anchor)]
    if floor:
        return sorted(floor, key=_pick_sort_key)[0]

    family: Family = "lived" if _want_lived(recent_families, lived_weight, roll) else "anatomy"
    in_family = [q for q in candidates if q.family == family]
    if not in_family:
        other: Family = "anatomy" if family == "lived" else "lived"
        in_family = [q for q in candidates if q.family == other]
    if not in_family:
        return sorted(candidates, key=_pick_sort_key)[0]

    return sorted(in_family, key=_pick_sort_key)[0]
