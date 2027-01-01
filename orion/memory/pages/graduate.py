"""Swing 6 graduation dry-run: scratch pages that may become guarded concept pages.

Writes ``wiki/pending/<slug>.md`` review files. Never writes ``self_concept_history``.
``ORION_WIKI_GRADUATE_APPLY`` ships false; even if flipped, this patch refuses apply.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.dig.wiki import (
    CORE_PAGE_SLUGS,
    LINK_RE,
    WikiError,
    _current_pages,
    _follow_moved_slug,
    _hand_move_aliases,
    _hit_lines,
    _kind,
    _moves,
    _parse_page_full,
    _resolve_slug_alias,
    _slug_from_path,
    _slug_hits,
    _statuses,
)
from orion.privacy.personal_terms import DENYLIST_REL, load_denylist
from orion.schemas.said import words_are_junipers_sql

APPLY_ENV = "ORION_WIKI_GRADUATE_APPLY"
WINDOW_DAYS = 14
MIN_SPOKE_OPENS = 3

# Juniper-spoke: hub_orion + non-empty prompt + cockpit_turn_sighting + words_are_junipers_sql.
# Wiki opens store the motor turn id. Live, that id is often chat.reply_turn_id, and the
# sighting row is on that same motor id. Emit both ids so an open can match.
_SPOKE_SIGHTING = """
      AND EXISTS (
          SELECT 1
          FROM cockpit_turn_sighting s
          WHERE s.correlation_id::text = c.correlation_id::text
             OR (
                 c.reply_turn_id IS NOT NULL
                 AND s.correlation_id::text = c.reply_turn_id::text
             )
      )
"""
SPOKE_TURN_IDS_SQL = f"""
WITH window_start AS (
    SELECT now() - make_interval(days => $1::int) AS since_ts
),
spoke_chat AS (
    SELECT
        c.correlation_id::text AS chat_corr,
        nullif(btrim(c.reply_turn_id::text), '') AS reply_corr
    FROM chat_history_log c
    CROSS JOIN window_start w
    WHERE c.created_at >= w.since_ts
      AND c.source = 'hub_orion'
      AND coalesce(btrim(c.prompt), '') <> ''
      AND {words_are_junipers_sql("c")}
{_SPOKE_SIGHTING}
)
SELECT DISTINCT tid AS spoke_turn_id
FROM (
    SELECT chat_corr AS tid FROM spoke_chat
    UNION
    SELECT reply_corr FROM spoke_chat WHERE reply_corr IS NOT NULL
) ids
WHERE tid IS NOT NULL AND tid <> ''
"""

SPOKE_JOIN_TOTALS_SQL = f"""
WITH window_start AS (
    SELECT now() - make_interval(days => $1::int) AS since_ts
)
SELECT
    count(*) FILTER (
        WHERE EXISTS (
            SELECT 1
            FROM cockpit_turn_sighting s
            WHERE s.correlation_id::text = c.correlation_id::text
               OR (
                   c.reply_turn_id IS NOT NULL
                   AND s.correlation_id::text = c.reply_turn_id::text
               )
        )
    )::int AS joined,
    count(*)::int AS hub_orion_with_prompt
FROM chat_history_log c
CROSS JOIN window_start w
WHERE c.created_at >= w.since_ts
  AND c.source = 'hub_orion'
  AND coalesce(btrim(c.prompt), '') <> ''
  AND {words_are_junipers_sql("c")}
"""

NIGHT_SLUG = "__night__"  # wiki slugs are [a-z0-9][a-z0-9-], so this cannot be a page
NIGHT_STATUS = "night"
NIGHT_SPOKE_UNREADABLE = "spoke_unreadable"
NIGHT_GRANT_MISS = "grant_miss"
DRY_RUN_DELETE_STALE_SQL = """
DELETE FROM wiki_graduate_dry_run
WHERE run_date = $1
  AND NOT (slug = ANY($2))
"""
DRY_RUN_UPSERT_SQL = """
INSERT INTO wiki_graduate_dry_run (
    run_date, slug, status, spoke_opens, opens, turn_ids, missing_links, lint_ok, eligible,
    joined, hub_orion_with_prompt, wiki_opens, wiki_opens_not_spoke,
    wiki_unreadable, denylist_unreadable, computed_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, now())
ON CONFLICT (run_date, slug) DO UPDATE SET
    status = EXCLUDED.status,
    spoke_opens = EXCLUDED.spoke_opens,
    opens = EXCLUDED.opens,
    turn_ids = EXCLUDED.turn_ids,
    missing_links = EXCLUDED.missing_links,
    lint_ok = EXCLUDED.lint_ok,
    eligible = EXCLUDED.eligible,
    joined = EXCLUDED.joined,
    hub_orion_with_prompt = EXCLUDED.hub_orion_with_prompt,
    wiki_opens = EXCLUDED.wiki_opens,
    wiki_opens_not_spoke = EXCLUDED.wiki_opens_not_spoke,
    wiki_unreadable = EXCLUDED.wiki_unreadable,
    denylist_unreadable = EXCLUDED.denylist_unreadable,
    computed_at = EXCLUDED.computed_at
"""


@dataclass
class GraduationCandidate:
    slug: str
    status: str
    spoke_opens: int
    opens: int
    turn_ids: list[str]
    lint_ok: bool
    missing_links: list[str]
    eligible: bool
    title: str
    body: str


@dataclass
class GraduationDryRunReport:
    candidates: list[GraduationCandidate] = field(default_factory=list)
    candidate_count: int = 0
    spoke_turns: int = 0
    joined: int = 0
    hub_orion_with_prompt: int = 0
    wiki_opens: int = 0
    wiki_opens_not_spoke: int = 0
    apply: bool = False
    apply_refused: bool = False
    wiki_unreadable: bool = False
    denylist_unreadable: bool = False

    def summary_line(self) -> str:
        return (
            f"wiki_graduate_dry_run candidates={self.candidate_count} "
            f"spoke_turns={self.spoke_turns} joined={self.joined}/{self.hub_orion_with_prompt} "
            f"wiki_opens={self.wiki_opens} wiki_opens_not_spoke={self.wiki_opens_not_spoke} "
            f"wiki_unreadable={str(self.wiki_unreadable).lower()} "
            f"denylist_unreadable={str(self.denylist_unreadable).lower()} "
            f"apply={str(self.apply).lower()}"
        )


def _apply_requested(environ: dict | None = None) -> bool:
    env = os.environ if environ is None else environ
    return str(env.get(APPLY_ENV, "false")).strip().lower() in {"1", "true", "yes", "on"}


def _checkout_denylist_path() -> Path:
    """Image or checkout copy beside ``orion/``, same fallback fold uses."""
    return Path(__file__).resolve().parents[3] / DENYLIST_REL


def _graduate_denylist(environ: dict | None = None) -> set[str] | None:
    """Hashed personal-terms list. Prefer ``ORION_DIG_NOW_ROOT``, then the checkout copy.

    Fail closed (None) only when neither file can be read.
    """
    env = os.environ if environ is None else environ
    candidates: list[Path] = []
    env_root = str(env.get("ORION_DIG_NOW_ROOT") or "").strip()
    if env_root:
        candidates.append(Path(env_root) / DENYLIST_REL)
    candidates.append(_checkout_denylist_path())
    for path in candidates:
        try:
            hashes = load_denylist(path)[0]
        except (OSError, ValueError):
            continue
        if hashes:
            return hashes
    return None


def _pending_stem(slug: str) -> str:
    """Filename stem that cannot collide: ``a/b`` and ``a--b`` stay distinct."""
    return slug.replace("%", "%25").replace("/", "%2F")


def _opens_in_window(
    root: Path,
    *,
    now: datetime,
    days: int,
    pages: list[Path] | None = None,
) -> dict[str, list[tuple[str, datetime]]]:
    path = root / ".opens.jsonl"
    out: dict[str, list[tuple[str, datetime]]] = {}
    if not path.is_file() or path.is_symlink():
        return out
    cutoff = now - timedelta(days=days)
    moves, hand = _moves(root), _hand_move_aliases(root, pages)
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        raw_slug = str(row.get("slug") or "").strip()
        tid = row.get("turn_id")
        opened = str(row.get("opened_at") or "").strip()
        if not raw_slug or not tid or not opened:
            continue
        if opened.endswith("Z"):
            opened = opened[:-1] + "+00:00"
        try:
            when = datetime.fromisoformat(opened)
        except ValueError:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if when < cutoff:
            continue
        slug = _resolve_slug_alias(raw_slug, when, moves, hand)
        out.setdefault(slug, []).append((str(tid), when))
    return out


def evaluate_graduation_candidates(
    wiki_root: Path,
    *,
    spoke_turn_ids: set[str],
    now: datetime | None = None,
    joined: int = 0,
    hub_orion_with_prompt: int = 0,
    personal_hit_slugs: set[str] | None = None,
    environ: dict | None = None,
) -> GraduationDryRunReport:
    at = now or datetime.now(timezone.utc)
    apply_refused = _apply_requested(environ)
    hits = set(personal_hit_slugs) if personal_hit_slugs is not None else None
    denylist_unreadable = False
    if hits is None:
        hashes = _graduate_denylist(environ)
        if hashes is None:
            denylist_unreadable = True
            hits = set()
        else:
            hits = set()
    else:
        hashes = None
    report = GraduationDryRunReport(
        spoke_turns=joined if (joined or hub_orion_with_prompt) else len(spoke_turn_ids),
        joined=joined,
        hub_orion_with_prompt=hub_orion_with_prompt,
        apply=False,
        apply_refused=apply_refused,
        denylist_unreadable=denylist_unreadable,
    )
    if not wiki_root.is_dir() or wiki_root.is_symlink():
        report.wiki_unreadable = True
        return report

    pages = _current_pages(wiki_root)
    statuses = _statuses(wiki_root, pages)
    opens = _opens_in_window(wiki_root, now=at, days=WINDOW_DAYS, pages=pages)
    all_open_ids = {tid for rows in opens.values() for tid, _when in rows}
    report.wiki_opens = len(all_open_ids)
    report.wiki_opens_not_spoke = len(all_open_ids - set(spoke_turn_ids))
    present = {_slug_from_path(wiki_root, path) for path in pages}
    present.discard(None)
    present.update(CORE_PAGE_SLUGS)

    for path in pages:
        slug = _slug_from_path(wiki_root, path)
        if not slug:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            text = ""
        if _kind(text) != "page":
            continue
        status = str((statuses.get(slug) or {}).get("status") or "draft")
        try:
            _s, _v, _t, _w, title, body = _parse_page_full(text)
        except WikiError:
            title, body = "", ""
        spoke_ids: list[str] = []
        seen: set[str] = set()
        open_ids: set[str] = set()
        for tid, _when in opens.get(slug, []):
            open_ids.add(tid)
            if tid in spoke_turn_ids and tid not in seen:
                seen.add(tid)
                spoke_ids.append(tid)
        missing = sorted({
            link for link in LINK_RE.findall(f"{title}\n{body}")
            if link not in present and _follow_moved_slug(wiki_root, link) not in present
        })
        personal_hit = slug in hits
        if hashes is not None:
            personal_hit = personal_hit or _slug_hits(slug, hashes) or bool(
                _hit_lines(f"{title}\n{body}", hashes)
            )
        lint_ok = (
            bool(title.strip())
            and bool(body.strip())
            and not personal_hit
            and not denylist_unreadable
        )
        eligible = (
            status == "draft"
            and len(spoke_ids) >= MIN_SPOKE_OPENS
            and lint_ok
        )
        report.candidates.append(GraduationCandidate(
            slug=slug,
            status=status,
            spoke_opens=len(spoke_ids),
            opens=len(open_ids),
            turn_ids=spoke_ids,
            lint_ok=lint_ok,
            missing_links=missing,
            eligible=eligible,
            title=title,
            body=body,
        ))
    report.candidate_count = sum(1 for c in report.candidates if c.eligible)
    return report


def write_pending_reviews(wiki_root: Path, report: GraduationDryRunReport) -> list[str]:
    """Write pending review files for eligible candidates. Never writes a concept page."""
    eligible = [cand for cand in report.candidates if cand.eligible]
    if not eligible:
        return []
    pending = wiki_root / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for cand in eligible:
        dest = pending / f"{_pending_stem(cand.slug)}.md"
        dest.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"target: {cand.slug}",
            f"opens: {cand.spoke_opens}",
            "turns: " + ", ".join(cand.turn_ids),
            "missing_links: " + (", ".join(cand.missing_links) if cand.missing_links else "(none)"),
            "",
            cand.title,
            cand.body,
            "",
        ]
        dest.write_text("\n".join(lines), encoding="utf-8")
        written.append(cand.slug)
    return written
