"""Read way lifecycle moments (born, changed, rested, unrested) from the wiki directory.

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 10, "Days and the now").
One experience when a way is born (v1), changed (v>1), rested, or unrested — NOT one per use.
Reads files only; safe on a :ro bind of /mnt/orion-fcc/wiki. The turn marks come from Postgres
(orion/dig/wiki.py turn_marks, a blocking psql call), so call this off the event loop.

A title is judged by the turn in its own version file's header, never by the page's current version.
``title_withheld`` says why a title is missing: see WITHHELD_WORDS.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from orion.ways.record import cleared_versions, clears_seen, clears_status, way_events, ways_enabled

# A turn is judged when it ends, and the chronicle stores a moment once. So a moment whose turn has no judgment yet waits this
# long. After it, the moment is given out without a title. LATE_PROBE_OVERRIDES["way_moment"] (26 h) must stay above it.
HOLD_FOR = timedelta(hours=24)

WITHHELD_WORDS: dict[str, str] = {
    "marked": "the turn that wrote it took in outside content",
    "not_judged": "nobody has judged the turn that wrote it",
    "marks_unread": "the marks could not be read",
    "personal_terms": "it holds a word from the personal-terms list",
    "terms_unread": "the personal-terms list could not be read",
}

# The reasons that a clear by Juniper would have lifted. When her clears could not be read, the row says ``clears_unread``: she may
# have cleared that version, and nobody here could know. Without it, such a row looks like one that is rightly withheld.
CLEARABLE = frozenset({"marked", "not_judged", "marks_unread"})

_HEADER_RE = re.compile(
    r"^wiki:(?P<slug>[a-z0-9][a-z0-9/-]{0,127})\s+v(?P<ver>\d+)\s+turn:(?P<turn>\S+)\s+written:(?P<at>\S+)"
)
_VERSION_FILE_RE = re.compile(r"^(.+)\.v(\d+)\.md$")


def _parse_ts(raw: str | None) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _why_withheld(title: str, slug: str, verdict: str, cleared: bool, hashes: set[str] | None) -> tuple[str | None, bool]:
    """(reason or None, whether a later read may answer otherwise)."""
    from orion.dig import wiki

    if hashes is None:
        return "terms_unread", True
    if wiki._hit_lines(title, hashes) or wiki._slug_hits(slug, hashes):
        return "personal_terms", False
    if cleared or verdict == wiki.CLEAN:
        return None, False
    if verdict == wiki.MARKED:
        return "marked", False
    if verdict == wiki.NOT_READ:
        return "marks_unread", True
    return "not_judged", verdict == wiki.NO_RECORD


def _count_unversioned(wiki_root: Path) -> int:
    """Ways on the shelf with no matching version file: written straight to disk, so they give no moment."""
    from orion.dig import wiki

    n = 0
    for path in wiki._current_pages(wiki_root):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            slug, version, _turn, _title, _body = wiki._parse_page(text)
        except (OSError, wiki.WikiError):
            continue
        if wiki._kind(text) == "way" and not wiki._has_matching_version(wiki_root, slug, version, text):
            n += 1
    return n


def read_way_moments(
    wiki_root: Path,
    lo: datetime,
    hi: datetime,
    *,
    hold_unjudged: bool = False,
    marks: Any = None,
    now: datetime | None = None,
    environ: dict[str, str] | None = None,
    receipt: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Way moments in ``[lo, hi)`` for ``temporal_self/sources.py:way_moment`` and the daily letter.

    With ``hold_unjudged`` a moment whose turn may still be judged is left out until it is HOLD_FOR old: the chronicle stores
    a moment once, so a title withheld too early would stay withheld. ``receipt`` is filled with what was read, so "nothing
    to show" and "never ran" do not look the same.
    """
    note: dict[str, Any] = receipt if receipt is not None else {}
    if not ways_enabled(environ):
        note["status"] = "off"
        return []
    if not wiki_root.is_dir():
        note["status"] = "missing"
        return []

    from orion.dig import wiki

    now = now or datetime.now(timezone.utc)
    way_versions = 0
    found: list[dict[str, Any]] = []
    # 1. Way version files (*.v<n>.md) -> born (v1) or changed (v>1)
    for path in sorted(wiki_root.rglob("*.md")):
        if path.name.startswith("."):
            continue
        if not _VERSION_FILE_RE.match(path.relative_to(wiki_root).as_posix()):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        if len(lines) < 2:
            continue
        hm = _HEADER_RE.match(lines[0].strip())
        if not hm:
            continue
        if "kind:way" not in lines[0] and "kind: way" not in lines[0]:
            continue
        way_versions += 1
        at = _parse_ts(hm.group("at"))
        if at is None or not (lo <= at < hi):
            continue
        slug, ver = hm.group("slug"), int(hm.group("ver"))
        verdict = "born" if ver == 1 else "changed"
        topic_m = re.search(r"\btopic:([a-z-]+)", lines[0])
        found.append({
            "moment_id": f"{slug}@v{ver}:{verdict}",
            "slug": slug,
            "version": ver,
            "verdict": verdict,
            "title": lines[1].strip(),
            "topic": topic_m.group(1) if topic_m else None,
            "turn_id": hm.group("turn"),
            "at": at,
        })

    rows: list[dict[str, Any]] = []
    held: dict[str, datetime] = {}
    if found:
        hashes = wiki._denylist(environ)
        clears = cleared_versions(wiki_root, environ)
        clears_state = clears_status(wiki_root, environ)[0]
        verdicts = wiki._verdicts({r["turn_id"] for r in found}, "", marks or wiki.turn_marks)
        for r in found:
            why, may_change = _why_withheld(
                r["title"], r["slug"], verdicts[r["turn_id"]], (r["slug"], r["version"]) in clears, hashes)
            if hold_unjudged and may_change and now - r["at"] < HOLD_FOR:
                held[r["moment_id"]] = r["at"]
                continue
            rows.append({**r, "title": None if why else r["title"], "title_withheld": why,
                         "clears_unread": why in CLEARABLE and clears_state != "ok"})

    # 2. .ways.jsonl rested / unrested events
    for ev in way_events(wiki_root):
        kind = str(ev.get("event") or "")
        if kind not in ("rested", "unrested"):
            continue
        at = _parse_ts(ev.get("at"))
        if at is None or not (lo <= at < hi):
            continue
        slug = str(ev.get("slug") or "").strip()
        if not slug:
            continue
        rows.append({
            "moment_id": f"{slug}:{kind}:{ev.get('at')}",
            "slug": slug,
            "version": None,
            "verdict": kind,
            "title": None,
            "title_withheld": None,
            "topic": None,
            "turn_id": ev.get("turn_id"),
            "at": at,
        })

    if receipt is not None:
        note.update(status="read", way_versions=way_versions, unversioned=_count_unversioned(wiki_root), held=held,
                    clears=clears_status(wiki_root, environ)[0], clears_seen=clears_seen(wiki_root, environ))
    rows.sort(key=lambda r: (r["at"], r["moment_id"]))
    return rows
