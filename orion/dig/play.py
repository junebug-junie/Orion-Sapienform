"""`dig play`: Orion's own action-bet ledger, in ordinary words, with row ids.

Two sources, each named in the print:

- The graded numbers (each skill's chance, and whether the world-model shadow is better or worse than the served
  chance) are orion-prediction's own, from GET /action-bets/live?expire=false. This file grades nothing: a second grader
  would be a second answer (Orion's review of PR #5977, questions 3 and 5). expire=false keeps the read from voiding a bet.
- The rows (raw counts, rooms that missed, last misses, how fresh the shadow is) are read from ``prediction_action_bet`` as
  ``orion_readonly``. The table is closed until
  ``scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql`` is applied.

The dig writes nothing itself. A missing grant names that file, and the live page still prints. A part that failed is
printed as UNREAD, and a failed read is never an empty ledger. Only when both sources fail is there no print.
"""
from __future__ import annotations

import http.client
import json
import math
import os
import urllib.request
from typing import Any, Callable

GRANT_FILE = "scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql"
MISS_LIMIT = 8  # read, and kept in the file
MISS_SHOWN = 3  # printed: what fits under the dig's 4,000 characters beside the rooms, and the print says so when it is fewer
ROOM_LIMIT = 5
RECENT = 100
# The skills the world model has a chance for (orion/embodiment/transition.py:success_p; a test holds the two together).
SHADOW_SKILLS = ("acquire", "hold", "traverse")
PREDICTION_URL_ENV = "ORION_PREDICTION_URL"
DEFAULT_PREDICTION_URL = "http://orion-athena-prediction:8132"
LIVE_TIMEOUT_SEC = 15.0
# What is kept of the live page. Its last_bets carry ``action`` and ``detail``, which the grant leaves closed.
LIVE_KEYS = ("skills", "shadow_verdict", "world_model_shadow")

_SETTLED = "result IN ('success', 'failure')"
_PLAY_BODY = "body NOT IN ('mind', 'car')"
_NEWEST = "ORDER BY settled_at DESC NULLS LAST, bet_id DESC"
_PLACED = "coalesce(place, '') <> ''"
_HAS_SHADOW = "jsonb_typeof(shadow->'p') = 'number'"

SKILLS_SQL = (
    "SELECT skill, "
    "count(*) FILTER (WHERE result = 'success') AS successes, "
    "count(*) FILTER (WHERE result = 'failure') AS failures, "
    f"count(*) FILTER (WHERE {_PLACED}) AS placed, "
    f"(array_agg(bet_id {_NEWEST}))[1] AS newest_bet_id "
    f"FROM prediction_action_bet WHERE {_SETTLED} AND {_PLAY_BODY} "
    "GROUP BY skill ORDER BY skill"
)
MISSES_SQL = (
    "SELECT bet_id, skill, place, p, shadow->>'p' AS shadow_p, settled_at, session_id "
    f"FROM prediction_action_bet WHERE result = 'failure' AND {_PLAY_BODY} "
    f"{_NEWEST} LIMIT {MISS_LIMIT}"
)
# Rooms that missed. Counts only: the chance to quote stays the skill line (Juniper, 2026-12-31). A bet with no place is
# not a room, so it is left out here and counted in the print (Orion's review of PR #6134, question 1).
# ``groups`` is counted before the LIMIT: how many place-and-skill groups have a miss.
# ``rooms`` is the distinct rooms those groups sit in: a place is one side, so two sides of one room count once
# (Orion's review of PR #6134, round 2).
_MISSED_GROUPS = (
    f"SELECT place, skill FROM prediction_action_bet WHERE {_SETTLED} AND {_PLAY_BODY} AND {_PLACED} "
    "GROUP BY place, skill HAVING count(*) FILTER (WHERE result = 'failure') > 0"
)
ROOMS_SQL = (
    "SELECT place, skill, "
    "count(*) FILTER (WHERE result = 'success') AS successes, "
    "count(*) FILTER (WHERE result = 'failure') AS failures, "
    f"(array_agg(bet_id {_NEWEST}))[1] AS newest_bet_id, "
    "count(*) OVER () AS groups, "
    f"(SELECT count(DISTINCT regexp_replace(place, ':[^:]+$', '')) FROM ({_MISSED_GROUPS}) missed) AS rooms "
    f"FROM prediction_action_bet WHERE {_SETTLED} AND {_PLAY_BODY} AND {_PLACED} "
    "GROUP BY place, skill "
    "HAVING count(*) FILTER (WHERE result = 'failure') > 0 "
    "ORDER BY count(*) FILTER (WHERE result = 'failure') DESC, "
    "(count(*) FILTER (WHERE result = 'failure'))::float / count(*) DESC, place, skill "
    f"LIMIT {ROOM_LIMIT}"
)
# Is the shadow still being written? The grade alone cannot say: it would stay on old rows if the shadow went dark.
SHADOW_SQL = (
    f"WITH recent AS (SELECT {_HAS_SHADOW} AS carries FROM prediction_action_bet WHERE {_SETTLED} AND {_PLAY_BODY} "
    f"AND skill IN ({', '.join(repr(s) for s in SHADOW_SKILLS)}) {_NEWEST} LIMIT {RECENT}), "
    "newest AS (SELECT bet_id, settled_at, shadow->>'tag' AS tag FROM prediction_action_bet "
    f"WHERE {_SETTLED} AND {_PLAY_BODY} AND {_HAS_SHADOW} {_NEWEST} LIMIT 1) "
    "SELECT (SELECT count(*) FROM recent) AS recent, (SELECT count(*) FROM recent WHERE carries) AS recent_with, "
    "(SELECT bet_id FROM newest) AS newest_bet_id, (SELECT settled_at FROM newest) AS newest_at, "
    "(SELECT tag FROM newest) AS newest_tag"
)
STATUS_SQL = (
    "SELECT count(*) AS n, "
    "count(*) FILTER (WHERE result IS NULL) AS open, "
    "count(*) FILTER (WHERE result = 'void' AND outcome = 'never_settled') AS never_settled, "
    "count(*) FILTER (WHERE result = 'void') AS void, "
    f"count(*) FILTER (WHERE {_SETTLED}) AS settled, "
    "max(placed_at) AS last_placed "
    f"FROM prediction_action_bet WHERE {_PLAY_BODY}"
)
ONE_ROW = ("counts", "shadow rows")  # these always answer with one row, so no row means the read failed
READS = {"counts": STATUS_SQL, "skills": SKILLS_SQL, "rooms": ROOMS_SQL, "misses": MISSES_SQL, "shadow rows": SHADOW_SQL}


def prediction_url() -> str:
    return (os.environ.get(PREDICTION_URL_ENV) or DEFAULT_PREDICTION_URL).strip().rstrip("/")


def _get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=LIVE_TIMEOUT_SEC) as resp:  # noqa: S310 -- fixed internal URL
        return json.loads(resp.read().decode("utf-8"))


def _page_problem(page: Any) -> str:
    """Why this is not the live page's shape, or "". An absent key is not "off": the service sends null for off."""
    if not isinstance(page, dict):
        return "the page is not an object"
    if absent := [k for k in LIVE_KEYS if k not in page]:
        return f"the page has no {', '.join(absent)}"
    verdict = page["shadow_verdict"]
    if not isinstance(verdict, dict) or not verdict.get("verdict") or not isinstance(verdict.get("tags") or [], list):
        return "the page's shadow_verdict is not a verdict"
    if not isinstance(page["skills"], list):
        return "the page's skills are not a list"
    return ""


def fetch_live(get: Callable[[str], Any] | None = None) -> dict[str, Any]:
    """The graded numbers from the live page. Raises RuntimeError with a plain reason."""
    url = f"{prediction_url()}/action-bets/live?body=retro&expire=false"
    try:
        page = (get or _get_json)(url)
        if problem := _page_problem(page):
            raise ValueError(problem)
        return {k: page[k] for k in LIVE_KEYS}
    except (OSError, ValueError, http.client.HTTPException) as exc:  # HTTPException: a reply cut short is no OSError
        raise RuntimeError(f"{url}: {type(exc).__name__}: {str(exc)[:160]}") from exc


def _int(value: Any) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def _float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _ref(bet_id: str) -> str:
    return f"prediction_action_bet:{bet_id}"


def _raw_rate(row: dict[str, Any]) -> str:
    successes, failures = _int(row.get("successes")), _int(row.get("failures"))
    return f"worked {successes} of {successes + failures} settled tries"


def _fmt_p(p: float) -> str:
    if p == 0:
        return "0"
    if abs(p) < 0.01:
        return f"{p:.2g}"
    return f"{p:.2f}"


def _status_lines(status: dict[str, Any]) -> list[str]:
    n, settled, open_n, void = (_int(status.get(k)) for k in ("n", "settled", "open", "void"))
    lines = []
    if last_placed := (status.get("last_placed") or "").strip():
        lines.append(f"last bet placed {last_placed}.")
    lines.append(f"settled {settled} of {n} rows; {open_n} still open; {void} void, "
                 f"of them {_int(status.get('never_settled'))} never settled (all-time).")
    if other := n - settled - open_n - void:
        lines.append(f"{other} rows carry a result this command does not know, so they are in none of these counts.")
    return lines


def _skill_lines(skills: list[dict[str, Any]] | None, live: dict[str, Any] | None) -> list[str]:
    lines = ["Skill chances (all places and sessions together; the same move can go differently by room):"]
    raw = {str(r.get("skill")): r for r in skills or []}
    graded = {str(r.get("skill")): r for r in (live or {}).get("skills") or [] if isinstance(r, dict)}
    if not raw and not graded and skills is not None:
        lines.append("  no settled success or failure yet.")
    for skill in sorted({*raw, *graded}):
        parts, cite = [], ""
        mean = _float(graded.get(skill, {}).get("mean"))
        if mean is not None:
            parts.append(f"chance about {round(100 * mean)} in 100")
        if skill in raw:
            parts.append(_raw_rate(raw[skill]))
            if newest := (raw[skill].get("newest_bet_id") or "").strip():
                cite = f" [newest of these: {_ref(newest)}]"
        lines.append(f"  {skill}: {'; '.join(parts) or 'chance unread'}.{cite}")
    if graded:
        lines.append("  The chance is the live page's number, and the one to quote: many tries at one place count as one."
                     + (' "Worked" counts every try.' if raw else ""))
    return lines


def _coverage_line(skills: list[dict[str, Any]] | None) -> str:
    """How much of the play the room list can see at all."""
    if skills is None:
        return "  How many tries name a place is UNREAD, so this list may miss most of the play."
    tries = {str(r.get("skill")): _int(r.get("successes")) + _int(r.get("failures")) for r in skills}
    placed = {str(r.get("skill")): _int(r.get("placed")) for r in skills}
    line = f"  {sum(placed.values())} of {sum(tries.values())} settled tries name a place; the rest cannot be in this list."
    if never := sorted(s for s, n in placed.items() if not n):
        line += f" Never with a place: {', '.join(never)}."
    return line


def _room_lines(rooms: list[dict[str, Any]], skills: list[dict[str, Any]] | None) -> list[str]:
    lines = ["Rooms that missed (raw all-time counts, not the chance a bet there was served; quote the skill line's chance):",
             _coverage_line(skills)]
    if not rooms:
        if skills is not None and not any(_int(r.get("placed")) for r in skills):
            return [lines[0], "  no settled try names a place yet, so there is nothing to list."]
        return [*lines, "  no try that names a place missed."]
    lines.append(f"  The {len(rooms)} with the most misses, of {_int(rooms[0].get('groups'))} place-and-skill groups that missed. "
                 f"Those groups are sides of {_int(rooms[0].get('rooms'))} rooms. "
                 "A place tried a few times can be worse and not show. A place is zelda:map:room:side; [its newest bet].")
    for row in rooms:
        cite = f" [{_ref(newest)}]" if (newest := (row.get("newest_bet_id") or "").strip()) else ""
        lines.append(f"  {row.get('skill')} at {(row.get('place') or '').strip()}: {_raw_rate(row)}.{cite}")
    return lines


def _miss_lines(misses: list[dict[str, Any]]) -> list[str]:
    shown = misses[:MISS_SHOWN]
    lines = ["Last misses:" if len(shown) == len(misses)
             else f"Last misses (newest {len(shown)}; the file has the newest {len(misses)}):"]
    if not misses:
        lines.append("  none.")
    for row in shown:
        place = (row.get("place") or "").strip() or "no place named"
        served, shadow_p = _float(row.get("p")), _float(row.get("shadow_p"))
        chance = f"served chance {_fmt_p(served)}" if served is not None else "served chance unread"
        if shadow_p is not None:
            chance += f", shadow chance {_fmt_p(shadow_p)}"
        when = (row.get("settled_at") or "").strip() or "time unread"
        lines.append(f"  {row.get('skill')} at {place}: {chance}, settled {when} [{_ref(row.get('bet_id') or '')}]")
    return lines


_VERDICT = {
    "better": "better than the served chance",
    "worse": "worse than the served chance",
    "unclear": "no clear difference from the served chance",
    "pending": "pending, too few sessions to say",
}


def _grade_lines(live: dict[str, Any]) -> list[str]:
    v = live.get("shadow_verdict") or {}
    word = str(v.get("verdict"))
    text = f"World-model shadow, as the live page grades it: {_VERDICT.get(word, f'{word} (a word this command does not know)')}"
    text += f" ({_int(v.get('n_scored'))} bets in {_int(v.get('n_independent'))} sessions"
    if (rel := _float(v.get("rel_mse"))) is not None:
        text += f"; its error is {rel:.2f} times the served error"
    text += ")."
    if tags := [str(t) for t in v.get("tags") or []]:
        text += f" Weights graded: {', '.join(tags)}."
    lines = [text]
    now = live.get("world_model_shadow")
    if not isinstance(now, dict):
        lines.append("  The shadow is switched off now.")
    elif now.get("loaded"):
        lines.append(f"  Its weights are loaded now: {now.get('tag')}.")
    else:
        lines.append(f"  The shadow is DARK now: no weights loaded ({now.get('error')}). The grade above is from older bets.")
    return lines


def _fresh_lines(shadow: dict[str, Any]) -> list[str]:
    recent, carry = _int(shadow.get("recent")), _int(shadow.get("recent_with"))
    line = f"  {carry} of the newest {recent} settled {', '.join(SHADOW_SKILLS)} bets carry a shadow chance (it has none for other skills)."
    newest = (shadow.get("newest_bet_id") or "").strip()
    if not newest:
        return [line + " No settled bet carries one."]
    return [line, f"  Newest settled bet with one: {shadow.get('newest_at')}, weights {shadow.get('newest_tag') or 'untagged'} [{_ref(newest)}]"]


def print_parts(lines: list[str]) -> tuple[list[str], list[str]]:
    """Body, then the shadow grade. The grade is the dig tail, so a 4,000-char cut cannot hide it."""
    for i, line in enumerate(lines):
        if line.startswith("World-model shadow"):
            return lines[:i], lines[i:]
    return lines, []


def render(rows: dict[str, list[dict[str, Any]]], live: dict[str, Any] | None, unread: dict[str, str]) -> list[str]:
    """``rows``: the READS that worked. ``unread``: part name -> why, for the ones that did not."""
    lines = ["play ledger (prediction_action_bet): skill chances, rooms that missed, last misses, world-model shadow vs the chance each bet was served."]
    lines += [f"UNREAD {part}: {why}" for part, why in unread.items()]
    if "counts" in rows:
        status = rows["counts"][0]
        if _int(status.get("n")) == 0 and not rows.get("skills"):
            return [*lines, "No play bets are on the ledger."]
        lines += _status_lines(status)
    if "skills" in rows or live:
        lines += _skill_lines(rows.get("skills"), live)
    if "rooms" in rows:
        lines += _room_lines(rows["rooms"], rows.get("skills"))
    if "misses" in rows:
        lines += _miss_lines(rows["misses"])
    lines += _grade_lines(live) if live else ["World-model shadow: the grade is UNREAD, so do not call it better or worse."]
    if "shadow rows" in rows:
        lines += _fresh_lines(rows["shadow rows"][0])
    return lines


def rows_error(text: str) -> str:
    """Why none of the rows could be read, with the grant file when the table is closed."""
    if "prediction_action_bet" in text and ("permission denied" in text or "GRANT SELECT" in text):
        return f"{text}. The grant that would open it is {GRANT_FILE}"
    return text
