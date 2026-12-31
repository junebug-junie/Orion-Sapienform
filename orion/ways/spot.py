"""Door 1 & 2 matching, seat selection, cooldowns, and reminder formatting.

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (sections 3 & 4).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from orion.ways.record import (
    JUNIPER_PRIOR,
    active_about_ties,
    is_map_quiet,
    is_way_rested,
    way_events,
)

COOLDOWN_DAYS = 14
SEAT_ONE_MIN_SETTLED = 3
MAX_WAYS_SHOWN = 2
MAX_PAGES_SHOWN = 2

# Section 3 allowlist: turns where Orion works by their own judgment.
ALLOWED_HOOK_TURN_KINDS: frozenset[str] = frozenset({
    "chat",
    "pursuit",
    "pursuit-marked",
    "session_roundup",
    "intention_carry",
    "endogenous_outreach",
    "consult_orion_turn",
    "orion_pr_fix",  # Orion fixing their own pull request. Not a review, so silence counts there (Juniper, 2026-12-31, issue #6048)
    # The durable names of the same turns. A real turn carries the tag above; a change to that must not switch reminders off.
    "pursuit.turn",
    "session_roundup.orion_turn",
    "intention.carry",
    "consult.orion_turn",
    "orion_pr_fix.orion_turn",
})


def is_hook_turn_allowed(workflow: str | None) -> bool:
    """True only for the named turn kinds in section 3; new/unknown workflows get no reminder."""
    return (workflow or "").strip().split(":", 1)[0] in ALLOWED_HOOK_TURN_KINDS


def is_review_turn(workflow: str | None) -> bool:
    """Orion's round-up of pull requests and coding-session messages. A marked pursuit is not one."""
    return (workflow or "").strip().split(":", 1)[0] in ("session_roundup", "session_roundup.orion_turn")


def _parse_iso(ts: Any) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _lower80(successes: float, failures: float, *, from_juniper: bool = False) -> float:
    """Lower bound of the 80% credible interval for Beta(a, b) (pure Python, no scipy)."""
    ps = JUNIPER_PRIOR["successes"] if from_juniper else 0.0
    pf = JUNIPER_PRIOR["failures"] if from_juniper else 0.0
    a = 1.0 + ps + successes
    b = 1.0 + pf + failures
    n = a + b
    mean = a / n
    sd = math.sqrt((a * b) / (n * n * (n + 1.0)))
    # 10th percentile normal-Beta approximation (z_0.10 = 1.28155), clamped to [0, 1].
    return max(0.0, min(1.0, mean - 1.2815515655446004 * sd))


def _in_cooldown(events: list[dict[str, Any]], spot: str, now: datetime) -> bool:
    """14-day cooldown in one spot after a skip, or two offers that code recorded as ``unanswered`` when their turn finished.
    An offer with no closing row (a killed process) or one closed as ``silent_in_review`` is no silence."""
    cutoff = now - timedelta(days=COOLDOWN_DAYS)
    spot_events = [e for e in events if (e.get("spot") or "") == spot]
    recent_unanswered = 0
    for e in spot_events:
        at = _parse_iso(e.get("at"))
        if at is None or at < cutoff:
            continue
        if e.get("event") == "skipped":
            return True
        if e.get("event") == "unanswered":
            recent_unanswered += 1
    return recent_unanswered >= 2


def _spot_counts(events: list[dict[str, Any]], spot: str) -> tuple[int, int, int, datetime]:
    """(successes, failures, offer_count, last_offered_at) for one way in one spot."""
    s = f = offers = 0
    last_offer = datetime.min.replace(tzinfo=timezone.utc)
    for e in events:
        if (e.get("spot") or "") != spot:
            continue
        ev = e.get("event")
        if ev == "offered":
            offers += 1
            at = _parse_iso(e.get("at"))
            if at and at > last_offer:
                last_offer = at
        elif ev == "went" and not e.get("after_skip"):
            if e.get("outcome") == "worked":
                s += 1
            elif e.get("outcome") in ("did-not", "did_not"):
                f += 1
    return s, f, offers, last_offer


def select_reminders(
    root: Path,
    *,
    pages_by_slug: Mapping[str, dict[str, Any]],
    clean_slugs: set[str],
    refs: Iterable[str] = (),
    shapes: Iterable[str] = (),
    shown_this_turn: set[str] | None = None,
    now: datetime | None = None,
    max_ways: int = MAX_WAYS_SHOWN,
    max_pages: int = MAX_PAGES_SHOWN,
    review_turn: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (chosen_ways, chosen_pages) for this spot.

    Exact matches only (refs -> pages + 1-hop links; shapes -> ways). No text similarity.
    Marked/unjudged pages and ways, rested ways, how-i-am ways, and already-shown ways are never returned.
    In a review turn, a way tied to nothing but pull requests is not returned either.
    """
    if is_map_quiet(root):
        return [], []
    now = now or datetime.now(timezone.utc)
    shown = shown_this_turn or set()
    ref_set = {r.strip() for r in refs if r and r.strip()}
    shape_set = {s.strip() for s in shapes if s and s.strip()}

    # Door 1: exact ref -> pages, then 1 link away.
    exact_pages: list[str] = []
    for tie in active_about_ties(root):
        slug = str(tie.get("slug") or "")
        if str(tie.get("ref") or "") in ref_set and slug in pages_by_slug and slug not in exact_pages:
            exact_pages.append(slug)

    one_hop_pages: list[str] = []
    # Outgoing and incoming 1-hop links from exact_pages.
    for ep in exact_pages:
        for target in pages_by_slug[ep].get("links") or ():
            if target in pages_by_slug and target not in exact_pages and target not in one_hop_pages:
                one_hop_pages.append(target)
        for slug, info in pages_by_slug.items():
            if ep in (info.get("links") or ()) and slug not in exact_pages and slug not in one_hop_pages:
                one_hop_pages.append(slug)

    candidate_pages = [
        pages_by_slug[s]
        for s in (*exact_pages, *one_hop_pages)
        if s in clean_slugs and s not in shown and pages_by_slug[s].get("kind") != "way"
    ][:max_pages]

    # Candidate ways: match by exact ref, exact/1-hop page slug, or shape.
    place_slugs = set(exact_pages) | set(one_hop_pages)
    candidate_ways: list[tuple[dict[str, Any], str]] = []
    for slug, info in pages_by_slug.items():
        if info.get("kind") != "way":
            continue
        if slug not in clean_slugs or slug in shown:
            continue
        if info.get("topic") == "how-i-am":
            continue
        if is_way_rested(root, slug):
            continue
        way_ats = set(info.get("at") or ())
        way_shapes = set(info.get("shapes") or ())
        if review_turn and way_ats and not way_shapes and all(a.startswith("pr:") for a in way_ats):
            continue
        matched_spot: str | None = None
        for r in sorted(ref_set):
            if r in way_ats:
                matched_spot = r
                break
        if matched_spot is None:
            for ps in exact_pages:
                if ps in way_ats or f"[[{ps}]]" in way_ats:
                    matched_spot = ps
                    break
        if matched_spot is None:
            for sh in sorted(shape_set):
                if sh in way_shapes:
                    matched_spot = sh
                    break
        if matched_spot is None:
            for ps in one_hop_pages:
                if ps in way_ats or f"[[{ps}]]" in way_ats:
                    matched_spot = ps
                    break
        if matched_spot is None:
            continue
        evs = way_events(root, slug)
        if _in_cooldown(evs, matched_spot, now):
            continue
        candidate_ways.append((info, matched_spot))

    if not candidate_ways or max_ways <= 0:
        return [], candidate_pages

    chosen_ways: list[dict[str, Any]] = []
    chosen_slugs: set[str] = set()

    # Seat 1: best record in this spot (>= 3 settled uses, ranked by lower bound of 80% Beta interval).
    seat1_pool = []
    for info, spot in candidate_ways:
        evs = way_events(root, info["slug"])
        s, f, _offers, _last = _spot_counts(evs, spot)
        if s + f >= SEAT_ONE_MIN_SETTLED:
            score = _lower80(s, f, from_juniper=str(info.get("from") or "").startswith("juniper"))
            seat1_pool.append((score, info["slug"], info, spot))
    if seat1_pool:
        seat1_pool.sort(key=lambda x: (-x[0], x[1]))
        _, slug, info, spot = seat1_pool[0]
        chosen_ways.append({**info, "matched_spot": spot, "seat": 1})
        chosen_slugs.add(slug)

    # Seat 2 (or sole seat if no way qualified for seat 1): least offered here, then oldest.
    if len(chosen_ways) < max_ways:
        seat2_pool = []
        for info, spot in candidate_ways:
            if info["slug"] in chosen_slugs:
                continue
            evs = way_events(root, info["slug"])
            _s, _f, offers, last_offer = _spot_counts(evs, spot)
            seat2_pool.append((offers, last_offer, info["slug"], info, spot))
        seat2_pool.sort(key=lambda x: (x[0], x[1], x[2]))
        for _offers, _last, slug, info, spot in seat2_pool[: max_ways - len(chosen_ways)]:
            chosen_ways.append({**info, "matched_spot": spot, "seat": 2})
            chosen_slugs.add(slug)

    return chosen_ways, candidate_pages


def format_reminder_lines(ways: Iterable[dict[str, Any]], pages: Iterable[dict[str, Any]]) -> list[str]:
    """Always begins with 'On your map:'. Titles only, one line each, bodies never."""
    lines: list[str] = []
    for w in ways:
        lines.append(f"On your map: [[{w['slug']}]] {w['title']}")
    for p in pages:
        lines.append(f"On your map: [[{p['slug']}]] {p['title']}")
    return lines
