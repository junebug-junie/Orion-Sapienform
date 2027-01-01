"""Reveries that ask: the quiet gate, the seed builders, and the seed picker.

Spec: docs/superpowers/specs/2026-11-18-reverie-questions-design.md ("The quiet gate", "Seeds").

Everything here is pure (no I/O): the worker (``app/reverie.py``) reads rows and hands them in, so each
rule is a unit test. The SQL that produces the rows is next to the builder that reads them, and is the
tested form of Patch 0's measurement (``scripts/analysis/reverie_patch0_measure.py``).

* **Quiet gate.** A reverie may start only when arousal is ``idle`` AND the attention broadcast has had
  no winner for ``min_calm_sec``. A stretch is the time since the last broadcast tick with a winner; its
  allowance is spent only when a ``reverie_question`` row is written for it (a question or a
  none_reason). A lane refusal writes no row, so the next poll tries again; after ``max_lane_refusals``
  refusals the stretch is given up (``lane_refused_stretch``). Focus-bound backlog pause lives in the
  worker (not this pure gate): when focus-kind ``waiting_count`` is at or above ``max_waiting``, only
  focus-bound seeds pause (``backlog_waiting``); pool-bound kinds (body_change, contradiction) still
  mint. The waiting re-offer path still runs first and does not call the model.
* **Seeds.** absence, lost bet, far memory (Patch 1); rehearse (Juniper's last turn), body change
  (sandbox commits touching orion/ or services/, SHA + paths only), contradiction (self-definition
  beside the track record) (Patch 2). A ref a reverie used in the last
  ``ORION_REVERIE_THREAD_LAPSE_DAYS`` is spent, including a code-refused row. A lane refusal
  writes no row, so it does not spend the ref.
* **Picker.** Least recently used kind first; the first kind with material wins; none -> no reverie. The dice
  (app/reverie_dice.py) are not in this rotation: they have one daily turn of their own, for 14 days.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Collection, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

from orion.reverie.questions import WORD as _WORD, is_near_duplicate
from orion.reverie.seed_selection import (
    LOST_BET_MIN_GAP,
    LOST_BET_MIN_N,
    LOST_BET_SQL,
    LOST_BET_WINDOW_DAYS,
    REHEARSE_LAST_TURN_SQL,
    CalibrationBin,
    LivedDoc,
    calibration_bins,
    centered_cosine_ranks,
    pick_anchor,
    pick_far_partner,
)
from orion.schemas.agenda import THREAD_REF, AgendaThreadV1, PrimeAgendaV1
from orion.schemas.reverie import (
    MAX_REVERIE_SEED_MATERIAL_CHARS,
    MAX_REVERIE_SEED_REFS,
    REVERIE_SEED_KINDS,
    ReverieSeedV1,
)

# --- the quiet gate --------------------------------------------------------------------------------

# The broadcast ticks about every 30 s. Older than this, "no winner" means "no broadcast", not calm.
MAX_TICK_AGE_SEC = 300.0
# A stretch with no winner in this window starts at its edge (bounds the "rows since" read).
STRETCH_LOOKBACK = timedelta(hours=24)
MAX_LANE_REFUSALS = 3
# A memory that was the "newest" half of an old-memory reverie rests this long before it is used so again.
FAR_MEMORY_ANCHOR_REST_DAYS = 3

GATE_OPEN = "open"


@dataclass(frozen=True)
class QuietGateInputs:
    now: datetime
    arousal_level: str | None  # None when unknown (unreadable, stale, flag off)
    last_winner_at: datetime | None  # newest broadcast tick with a winner inside STRETCH_LOOKBACK
    latest_tick_at: datetime | None  # newest broadcast tick at all
    rows_since_stretch: int  # reverie_question rows created at or after the stretch start
    rows_last_24h: int
    lane_refusals_this_stretch: int = 0
    # Oldest broadcast row still in the log. When nothing won attention inside STRETCH_LOOKBACK, the stretch
    # starts here: a STABLE key (review of #3814: "now - 24 h" moved every poll, so the 3-refusal limit and
    # the no-material memo never matched). Moves only when the log's retention prunes its tail.
    oldest_tick_at: datetime | None = None
    # Accepted questions still waiting to be offered again (offer_status=waiting). Minting pauses when
    # this is at or above max_waiting so curiosity can catch up (no model call).
    waiting_count: int = 0


@dataclass(frozen=True)
class QuietGateDecision:
    open: bool
    reason: str
    stretch_start: datetime | None
    calm_sec: float


def stretch_start_for(
    now: datetime, last_winner_at: datetime | None, oldest_tick_at: datetime | None = None
) -> datetime:
    """The quiet stretch's start: the last tick with a winner; with no winner inside STRETCH_LOOKBACK, the
    oldest broadcast row (stable across polls); with no broadcast rows at all, now - STRETCH_LOOKBACK (the
    gate is shut then anyway: broadcast_stale)."""
    if last_winner_at is not None:
        return last_winner_at
    if oldest_tick_at is not None:
        return oldest_tick_at
    return now - STRETCH_LOOKBACK


def quiet_gate(
    i: QuietGateInputs,
    *,
    min_calm_sec: float,
    max_per_day: int,
    max_tick_age_sec: float = MAX_TICK_AGE_SEC,
    max_lane_refusals: int = MAX_LANE_REFUSALS,
    max_waiting: int = 3,
) -> QuietGateDecision:
    """Whether a reverie may start now, and why not. Pure; the order of checks is the order of cost.

    ``max_waiting`` is accepted for call-site compatibility but is **not** checked here. Focus-bound
    backlog pause runs in the worker after the seed is known (pool kinds must not be blocked by a
    jammed focus slot). Pass ``max_waiting=0`` at the worker if you want the pause fully off.
    """
    del max_waiting  # focus-scoped in the worker; kept on the signature so call sites stay stable
    start = stretch_start_for(i.now, i.last_winner_at, i.oldest_tick_at)
    calm = max(0.0, (i.now - start).total_seconds())

    def shut(reason: str) -> QuietGateDecision:
        return QuietGateDecision(False, reason, start, calm)

    if max_per_day <= 0:
        return shut("disabled")
    if i.arousal_level is None or i.arousal_level == "unknown":
        return shut("arousal_unknown")
    if i.arousal_level != "idle":
        return shut("arousal_not_idle")
    if i.latest_tick_at is None or (i.now - i.latest_tick_at).total_seconds() > max_tick_age_sec:
        return shut("broadcast_stale")
    if calm < min_calm_sec:
        return shut("calm_too_short")
    if i.rows_last_24h >= max_per_day:
        return shut("daily_cap")
    if i.rows_since_stretch > 0:
        return shut("stretch_spent")
    if i.lane_refusals_this_stretch >= max_lane_refusals:
        return shut("lane_refused_stretch")
    return QuietGateDecision(True, GATE_OPEN, start, calm)


# Rows the gate reads (substrate_attention_broadcast_log: the same winner rule as has_attention_winner).
LAST_WINNER_SQL = """
SELECT max(generated_at) AS last_winner_at FROM substrate_attention_broadcast_log
WHERE generated_at > now() - interval '24 hours'
  AND (jsonb_array_length(coalesce(projection_json->'attended_node_ids', '[]'::jsonb)) > 0
       OR coalesce(projection_json->>'selected_open_loop_id', '') <> '')
"""
LATEST_TICK_SQL = "SELECT max(generated_at) AS latest_tick_at FROM substrate_attention_broadcast_log"
# Index-backed (idx_attention_broadcast_log_generated); read only when no winner in 24 h.
OLDEST_TICK_SQL = "SELECT min(generated_at) AS oldest_tick_at FROM substrate_attention_broadcast_log"


# --- seed picker -----------------------------------------------------------------------------------


def kinds_by_least_recent(last_used: Mapping[str, datetime | None]) -> list[str]:
    """Seed kinds, least recently used first. Never used comes first; ties keep REVERIE_SEED_KINDS order.
    The dice are not in the rotation: app/reverie_dice.py gives them one turn a day."""
    epoch = datetime.min.replace(tzinfo=timezone.utc)

    def key(kind: str) -> tuple[datetime, int]:
        at = last_used.get(kind)
        return (at if at is not None else epoch, REVERIE_SEED_KINDS.index(kind))

    return sorted((k for k in REVERIE_SEED_KINDS if k != "dice"), key=key)


def pick_seed(
    candidates: Mapping[str, Sequence[ReverieSeedV1]], last_used: Mapping[str, datetime | None]
) -> ReverieSeedV1 | None:
    """The first seed of the least recently used kind that has material; None when no kind has any."""
    for kind in kinds_by_least_recent(last_used):
        seeds = candidates.get(kind) or ()
        if seeds:
            return seeds[0]
    return None


def _clip(text: str, limit: int) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _seed(kind: str, material: str, refs: list[str], thread_key: str, **extra: Any) -> ReverieSeedV1:
    return ReverieSeedV1(
        kind=kind,  # type: ignore[arg-type]
        material=material[:MAX_REVERIE_SEED_MATERIAL_CHARS],
        refs=refs,
        thread_key=thread_key[:300],
        **extra,
    )


# --- absence ---------------------------------------------------------------------------------------

# Named PERSON individuals only (vehicles carry hash labels). A `missed` means no sighting was
# ATTRIBUTED to the individual in the window; re-identification decides that, not the raw detector. So
# each miss carries the raw census: persons_seen = inventory rows in the window that counted a person.
# 0 -> clean (nobody passed); > 0 -> unrecognised (somebody passed, not matched to them).
ABSENCE_SQL = """
SELECT e.expectation_id, e.stream_id, e.subject_key, i.label, e.day_kind, e.window_start, e.window_end,
  e.support_days, e.scored_at,
  (SELECT count(*) FROM vision_scene_inventory v WHERE v.stream_id = e.stream_id
     AND v.observed_at BETWEEN e.window_start AND e.window_end
     AND coalesce((v.counts->>'person')::int, 0) > 0) AS persons_seen
FROM vision_percept_expectation e
JOIN vision_individual i ON e.subject_key = 'individual:' || i.individual_id
WHERE e.status = 'missed' AND i.kind = 'person' AND i.label IS NOT NULL AND btrim(i.label) <> ''
  AND e.window_end > now() - interval '36 hours'
ORDER BY e.window_end DESC
LIMIT 20
"""

_DAY_KIND_WORDS = {"weekday": "on weekdays", "weekend": "on weekends", "any": "most days"}


def _local(ts: datetime, tz: ZoneInfo) -> datetime:
    return (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(tz)


def absence_seeds(rows: Iterable[Mapping[str, Any]], *, tz_name: str, spent_refs: set[str]) -> list[ReverieSeedV1]:
    """One seed per named-person miss whose expectation ref is not spent, newest first.

    An unrecognised miss (a person WAS detected in the window) is never phrased as "did not come":
    the material says whether they came is unknown, and how many detections nobody was matched to."""
    tz = ZoneInfo(tz_name)
    out: list[ReverieSeedV1] = []
    for r in rows:
        ref = f"vision_percept_expectation:{r['expectation_id']}"
        label = " ".join(str(r.get("label") or "").split())
        if ref in spent_refs or not label or r.get("window_start") is None or r.get("window_end") is None:
            continue
        start, end = _local(r["window_start"], tz), _local(r["window_end"], tz)
        seen = int(r.get("persons_seen") or 0)
        evidence = "clean" if seen == 0 else "unrecognised"
        habit = (
            f"{label} usually passes the {r.get('stream_id') or 'walkway'} camera between "
            f"{start:%H:%M} and {end:%H:%M} {_DAY_KIND_WORDS.get(str(r.get('day_kind')), 'on some days')} "
            f"({int(r.get('support_days') or 0)} days of support)."
        )
        if evidence == "clean":
            what = (
                f" On {start:%A %Y-%m-%d} the camera watched that window and saw no person at all: "
                f"nobody passed."
            )
        else:
            what = (
                f" On {start:%A %Y-%m-%d} the camera detected a person in {seen} frame(s) of that window, "
                f"but none of them was recognised as {label}. Whether {label} came is unknown: it may "
                f"have been {label}, unrecognised. A look at those sightings can tell."
            )
        out.append(_seed("absence", habit + what, [ref], f"absence:{r['subject_key']}", evidence=evidence))
    return out


# --- lost bet --------------------------------------------------------------------------------------
# CalibrationBin, calibration_bins, and LOST_BET_* live in orion.reverie.seed_selection (shared with Hub wonder).


def lost_bet_seeds(rows: Iterable[Mapping[str, Any]], *, spent_refs: set[str]) -> list[ReverieSeedV1]:
    """One seed per calibration gap whose ref is not spent, largest gap in standard errors first. The
    material shows the gap bin and the faculty's other well-filled bins, so the whole curve is visible."""
    bins = calibration_bins(rows)
    by_faculty: dict[str, list[CalibrationBin]] = {}
    for b in bins:
        by_faculty.setdefault(b.faculty, []).append(b)
    gaps = sorted((b for b in bins if b.is_gap), key=lambda b: (-abs(b.gap) / b.se, b.faculty, b.bin))
    out: list[ReverieSeedV1] = []
    for g in gaps:
        ref = f"self_bet_bin:{g.faculty}:{g.span}"
        if ref in spent_refs:
            continue
        others = [b for b in sorted(by_faculty[g.faculty], key=lambda b: b.bin)
                  if b.bin != g.bin and b.n >= LOST_BET_MIN_N]
        material = (
            f"My own self-bets that a turn will show '{g.faculty}', settled over the last "
            f"{LOST_BET_WINDOW_DAYS} days. When I {g.line()}. "
            f"That is off by {abs(g.gap):.2f}, more than two standard errors ({g.se:.3f}), so it is not one "
            f"bad roll."
        )
        if others:
            material += " The same bet at other probabilities: " + "; ".join(b.line() for b in others) + "."
        out.append(_seed("lost_bet", material, [ref], f"lost_bet:{g.faculty}:{g.span}"))
    return out


# --- far memory ------------------------------------------------------------------------------------
# centered_cosine_ranks, LivedDoc, pick_anchor, and pick_far_partner live in orion.reverie.seed_selection.


def far_memory_seed(
    docs: Mapping[str, LivedDoc],
    vectors: Mapping[str, Sequence[float]],
    *,
    band: tuple[int, int],
    spent_refs: set[str],
    rested_anchors: Collection[str] = (),
) -> ReverieSeedV1 | None:
    """Anchor = newest live memory not in ``rested_anchors`` (used as the newest one in the last
    FAR_MEMORY_ANCHOR_REST_DAYS; before 2026-12-25 one memory anchored 10 reveries); partner = from
    centered-cosine ranks ``band`` (inclusive, rank 1 = nearest), among LIVE docs only, not spent; the oldest such memory wins (far in time, near in theme)."""
    picked = pick_far_partner(docs, vectors, band=band, spent_refs=spent_refs, rested_anchors=rested_anchors)
    if picked is None:
        return None
    anchor, partner, rank, sim = picked

    def when(d: LivedDoc) -> str:
        return d.occurred_at.date().isoformat() if d.occurred_at else "undated"

    material = (
        f"A memory I kept most recently ({when(anchor)}, {anchor.doc_id}): {_clip(anchor.text, 900)}\n"
        f"An older memory ({when(partner)}, {partner.doc_id}), related to it but not the same "
        f"(rank {rank} by meaning, centered similarity {sim:.2f}): {_clip(partner.text, 900)}"
    )
    return _seed("far_memory", material, [anchor.doc_id, partner.doc_id], f"far_memory:{anchor.doc_id}:{partner.doc_id}")


# --- rehearse (Patch 2) ----------------------------------------------------------------------------
# REHEARSE_LAST_TURN_SQL lives in orion.reverie.seed_selection.


def rehearse_seeds(
    last_turn: Mapping[str, Any] | None,
    *,
    spent_refs: set[str],
) -> list[ReverieSeedV1]:
    """One seed from Juniper's last turn. Open promises are not material here (issue #4598).

    Skips when there is no last turn, or its ref is spent. Quiet stretch already means she has
    been away; this is rehearsal for the next talk, not a prediction of when she arrives.
    """
    turn = last_turn or {}
    corr = str(turn.get("correlation_id") or "").strip()
    prompt = " ".join(str(turn.get("prompt") or "").split())
    if not corr or not prompt:
        return []
    ref = f"chat_turn:{corr}"
    if ref in spent_refs:
        return []
    when = turn.get("created_at")
    when_s = when.isoformat() if isinstance(when, datetime) else "recently"
    material = (
        "Juniper's last turn is below. Quiet stretch: she has been away. What should I find out "
        "before we talk again?\n"
        f"Juniper's last turn ({when_s}): {_clip(prompt, 400)}"
    )
    return [_seed("rehearse", material, [ref], f"rehearse:{ref}")]


# --- body change (Patch 2) -------------------------------------------------------------------------
# Commits in Orion's own sandbox that touch orion/ or services/. Refs = commit SHA + changed paths.
# Reverie uses commit SHA + paths only; it never opens the body self-ledgers.

BODY_CHANGE_PATH_PREFIXES = ("orion/", "services/")
BODY_CHANGE_LOOKBACK_DAYS = 3


@dataclass(frozen=True)
class BodyCommit:
    sha: str
    author_date: str  # YYYY-MM-DD (author date; sandbox reset rewrites committer dates)
    subject: str
    paths: tuple[str, ...]


_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")


def parse_body_change_git_log(text: str) -> list[BodyCommit]:
    """Parse ``git log --format=COMMIT %H%nDATE %ad%nSUBJ %s --name-only`` output into BodyCommit rows.

    Paths that do not start with ``orion/`` or ``services/`` are dropped. Empty after filter -> skip.
    """
    commits: list[BodyCommit] = []
    sha = author_date = subject = ""
    paths: list[str] = []

    def flush() -> None:
        nonlocal sha, author_date, subject, paths
        if not sha:
            return
        kept = tuple(p for p in paths if any(p.startswith(pref) for pref in BODY_CHANGE_PATH_PREFIXES))
        if kept:
            commits.append(BodyCommit(sha=sha, author_date=author_date, subject=subject, paths=kept))
        sha, author_date, subject, paths = "", "", "", []

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("COMMIT "):
            flush()
            sha = line[7:].strip()
            continue
        if line.startswith("DATE "):
            author_date = line[5:].strip()
            continue
        if line.startswith("SUBJ "):
            subject = line[5:].strip()
            continue
        if sha and not _SHA_RE.fullmatch(line):
            paths.append(line)
    flush()
    return commits


def today_iso_in_tz(tz_name: str) -> str:
    """Calendar date in ``tz_name`` (e.g. America/Denver). Falls back to UTC on a bad zone name."""
    try:
        return datetime.now(ZoneInfo(tz_name)).date().isoformat()
    except Exception:  # noqa: BLE001 -- bad tz must not kill the seed reader
        return datetime.now(timezone.utc).date().isoformat()


def filter_body_commits_by_author_lookback(
    commits: Iterable[BodyCommit], *, days: int, today: str | None = None,
) -> list[BodyCommit]:
    """Keep commits whose author_date (YYYY-MM-DD) is within ``days`` of ``today``.

    Pure. Used instead of ``git --since`` because sandbox reset rewrites committer dates (Patch 0).
    ``today`` is an ISO date string. Callers should pass ``today_iso_in_tz(ORION_REVERIE_TIMEZONE)`` so
    the cutoff matches author-local dates; bare ``date.today()`` follows the host/UTC clock and can
    slide ±1 day near midnight Denver.
    """
    from datetime import date, timedelta

    try:
        end = date.fromisoformat(today or date.today().isoformat())
    except ValueError:
        return []
    cutoff = (end - timedelta(days=max(int(days), 0))).isoformat()
    return [c for c in commits if c.author_date >= cutoff]


def body_change_seeds(commits: Iterable[BodyCommit], *, spent_refs: set[str]) -> list[ReverieSeedV1]:
    """One seed per recent sandbox commit whose SHA ref is not spent, newest first.

    Paths are truncated to fit ``MAX_REVERIE_SEED_REFS`` (1 for the commit + up to 7 paths).
    """
    out: list[ReverieSeedV1] = []
    for c in commits:
        sha = str(c.sha or "").strip()
        if not sha or len(sha) < 7:
            continue
        commit_ref = f"commit:{sha}"
        if commit_ref in spent_refs:
            continue
        paths = [p for p in c.paths if any(p.startswith(pref) for pref in BODY_CHANGE_PATH_PREFIXES)]
        if not paths:
            continue
        path_refs = [f"path:{p}" for p in paths[: MAX_REVERIE_SEED_REFS - 1]]
        refs = [commit_ref, *path_refs]
        shown = ", ".join(paths[:12]) + ("…" if len(paths) > 12 else "")
        material = (
            f"A change landed in my own sandbox on {c.author_date} "
            f"(commit {sha[:12]}: {_clip(c.subject, 160)}). "
            f"It touched: {shown}. Did it change what I do?"
        )
        out.append(_seed("body_change", material, refs, f"body_change:{sha}"))
    return out


# --- contradiction (Patch 2) -----------------------------------------------------------------------
# Latest self-definition beside the track-record cue. Both required; empty track record -> no seed.

CONTRADICTION_DEFINITION_SQL = """
SELECT entry_id, version, content, created_at
FROM self_concept_history
WHERE concept_id = 'self:definition' AND withdrawn_at IS NULL
ORDER BY (change_note IS NOT NULL) DESC, created_at DESC
LIMIT 1
"""


def contradiction_seeds(
    definition: Mapping[str, Any] | None,
    track_record_text: str | None,
    *,
    spent_refs: set[str],
) -> list[ReverieSeedV1]:
    """One seed when Orion's latest self-definition and the track-record cue both have text.

    Ref is ``self_definition:<entry_id>``. Spent after one use in the lapse window.
    """
    if not definition:
        return []
    entry_id = str(definition.get("entry_id") or "").strip()
    content = " ".join(str(definition.get("content") or "").split())
    track = " ".join(str(track_record_text or "").split())
    if not entry_id or not content or not track:
        return []
    # Two voices that say the same thing are a restatement, not a contradiction.
    if is_near_duplicate(content, track):
        return []
    ref = f"self_definition:{entry_id}"
    if ref in spent_refs:
        return []
    version = definition.get("version")
    ver = f"v{version}" if version is not None else "latest"
    material = (
        f"I describe myself as ({ver}): {_clip(content, 1200)}\n"
        f"My track record right now says: {_clip(track, 1200)}\n"
        f"Which is true?"
    )
    return [_seed("contradiction", material, [ref], f"contradiction:{entry_id}")]


# --- agenda thread (mind design step 5) --------------------------------------------------------------
# What is unresolved is already on Prime's agenda (Redis ``orion:prime:agenda``). This reads that list and keeps none of its
# own. The words come from the stored events the thread is about: a finding's own label is mostly ids.

THREAD_WORDS_SQL = "SELECT event_id, label FROM orion_scope.temporal_self_event WHERE event_id = ANY(:refs)"


def open_agenda_threads(agenda: PrimeAgendaV1) -> list[tuple[AgendaThreadV1, list[str]]]:
    """(thread, what it is about), the longest open first. Open: it is not closed, and a finding on it has no answer yet."""
    waiting: dict[str, list[str]] = {}
    for item in agenda.items:
        if item.state == "open" and item.kind == "finding" and item.thread_id:
            waiting.setdefault(item.thread_id, []).extend(item.refs)
    threads = sorted((t for t in agenda.threads if t.state != "closed" and t.thread_id in waiting), key=lambda t: t.opened_at)
    return [(t, list(dict.fromkeys([*t.core_refs, *waiting[t.thread_id]]))) for t in threads]


def agenda_thread_seeds(
    threads: Sequence[tuple[AgendaThreadV1, list[str]]], words: Mapping[str, str], *, spent_refs: set[str],
) -> list[ReverieSeedV1]:
    """One seed for each open thread that has words. The first ref is ``thread:<id>``: it makes the thread spent, and by it
    orion/prime/agenda.py knows that what comes of this reverie is no new support for the thread."""
    out: list[ReverieSeedV1] = []
    for thread, about in threads:
        ref = f"{THREAD_REF}{thread.thread_id}"
        said = [r for r in about if any(ch.isalpha() for ch in words.get(r) or "")][: MAX_REVERIE_SEED_REFS - 1]
        if ref in spent_refs or not said:
            continue
        lines = "\n".join(f"- {_clip(words[r], 400)} ({r})" for r in said)
        material = f"An open thread on Prime's agenda since {thread.opened_at:%Y-%m-%d}, not settled yet. It is about:\n{lines}"
        out.append(_seed("agenda_thread", material, [ref, *said], f"agenda_thread:{thread.thread_id}"))
    return out


# --- spent refs and threads ------------------------------------------------------------------------

def thread_id_for(thread_key: str, recent: Mapping[str, str]) -> str | None:
    """The thread a seed continues: ``recent`` maps thread_key -> thread_id of reverie rows inside the
    lapse window. None = a new thread (the caller mints the id)."""
    return recent.get(thread_key)
