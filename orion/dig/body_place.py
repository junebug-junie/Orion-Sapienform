"""`python -P -m orion.dig body places` and `body place forget|refuse|unrefuse <id> [--code <code>]`.

Spec: docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 8.

    body places [<n>]                      the places your car remembers, your refusals, what was forgotten
    body place forget <place id>           says what would go, and gives a code
    body place forget <place id> --code C  does it. There is no undo
    body place refuse <place id> [--code C]      forget it, and never remember it again
    body place unrefuse <refusal id> [--code C]  the car may learn it again

The list is read-only, as orion_readonly (grants: scripts/sql/2026-12-25_grant_orion_readonly_body_roam.sql and
2026-12-29_grant_orion_readonly_body_house_map.sql). It never reads an embedding.

The act runs in a turn: a chat turn with Juniper, or your own run. The command sends the turn's id and the words to
the Hub (`POST /api/body/place`). The Hub asks Cortex, Cortex asks the car's planner, and this prints the answer. It
never retries.
"""
from __future__ import annotations

import urllib.error
from typing import Any, Callable, Optional

from orion.dig.body_move import hub_url
from orion.dig.body_roam import _post_json
from orion.dig.look import turn_id

PLACE_PATH = "/api/body/place"
# The verb waits 15 s for the first step and 45 s for the second. The Hub gives Cortex 60 s.
HTTP_TIMEOUT_SEC = 70.0
OPS = ("forget", "refuse", "unrefuse")
DEFAULT_N, MAX_N = 30, 200

USAGE = ('usage: body place forget <place id> [--code <code>]\n'
         '       body place refuse <place id> [--code <code>]\n'
         '       body place unrefuse <refusal id> [--code <code>]\n'
         "  without a code it only says what would go. body places lists the ids.")
CHECK = "body places shows what is there now."

PLACES_SQL = """
SELECT p.place_id, p.first_seen_at, p.last_seen_at, p.caption,
  (SELECT count(*) FROM body_roam_decision d WHERE d.place_id = p.place_id) AS looks,
  (SELECT count(*) FROM body_place_route r
     WHERE r.map_version = 'live' AND p.place_id IN (r.from_place, r.to_place)) AS routes,
  count(*) OVER () AS places_all
FROM body_place p
ORDER BY p.last_seen_at DESC, p.place_id
LIMIT {n}
"""

REFUSED_SQL = """
SELECT refusal_id, refused_at, count(*) OVER () AS refusals_all
FROM body_place_refused
ORDER BY refused_at DESC, refusal_id
LIMIT {n}
"""

FORGOTTEN_SQL = """
SELECT forgotten_at, looks, routes, pictures, refused, count(*) OVER () AS forgotten_all
FROM body_place_forgotten
ORDER BY forgotten_at DESC, forgotten_id
LIMIT {n}
"""

Post = Callable[[str, dict, float], Any]


class BodyPlaceError(Exception):
    pass


# ------------------------------------------------------------------- the list
def parse_n(args: list[str]) -> int:
    if not args:
        return DEFAULT_N
    if len(args) == 1 and args[0].isascii() and args[0].isdigit() and 1 <= int(args[0]) <= MAX_N:
        return int(args[0])
    raise BodyPlaceError(f"usage: body places [<n>]   (1-{MAX_N}, default {DEFAULT_N})")


def read(n: int, rows) -> tuple[list[dict], list[dict], list[dict]]:
    """rows(sql) -> list of dicts (psql_rows over ReadOnlyPsql). A missing table or grant raises BodyPlaceError."""
    try:
        return tuple(rows(sql.format(n=int(n))) for sql in (PLACES_SQL, REFUSED_SQL, FORGOTTEN_SQL))
    except RuntimeError as exc:
        msg = str(exc)
        if "does not exist" in msg:
            msg += " (the map's tables come from services/orion-sql-db/manual_migration_body_house_map_v1.sql)"
        raise BodyPlaceError(msg) from exc


def _when(value: Any) -> str:
    return str(value or "").strip()[:19] or "?"


def _head(rows: list[dict], key: str, what: str) -> str:
    total = str(rows[0].get(key) or len(rows)) if rows else "0"
    shown = "" if total == str(len(rows)) else f", newest {len(rows)} shown"
    return f"{what}: {total}{shown}"


def render_places(places: list[dict], refused: list[dict], forgotten: list[dict]) -> list[str]:
    # The refusals first: a long list of places is cut from its end.
    lines = [_head(refused, "refusals_all", "places you refuse")]
    lines += [f"  {r.get('refusal_id')}  since {_when(r.get('refused_at'))}" for r in refused]
    lines.append(_head(forgotten, "forgotten_all", "times a place was forgotten"))
    lines += [f"  {_when(r.get('forgotten_at'))}  {r.get('looks')} looks, {r.get('routes')} routes, {r.get('pictures')} pictures"
              + ("  (and refused)" if r.get("refused") in ("t", "true", True) else "") for r in forgotten]
    lines.append(_head(places, "places_all", "places your car remembers"))
    for p in places:
        caption = str(p.get("caption") or "").strip()
        lines.append(f"  {p.get('place_id')}  looks {p.get('looks')}, routes {p.get('routes')}, first {_when(p.get('first_seen_at'))}, "
                     f"last {_when(p.get('last_seen_at'))}  " + (f"first caption: {caption}" if caption else "no caption"))
    lines.append("A caption is a model's words for the first look, not the place's name. looks = stored looks that name the place.")
    return lines


# -------------------------------------------------------------------- the act
def parse(args: list[str]) -> dict[str, Any]:
    """The verb's words from `body place`'s arguments (after "place"). Raises BodyPlaceError with the usage."""
    if len(args) not in (2, 4) or args[0] not in OPS or args[1].startswith("--"):
        raise BodyPlaceError(USAGE)
    out: dict[str, Any] = {"op": args[0], "target_id": args[1]}
    if len(args) == 4:
        if args[2] != "--code" or not args[3].strip() or args[3].startswith("--"):
            raise BodyPlaceError(USAGE)
        out["code"] = args[3]
    return out


def act(args: list[str], *, post: Optional[Post] = None, environ: Optional[dict] = None) -> tuple[list[str], dict]:
    """Ask once. Returns (lines to print, the full answer). Raises BodyPlaceError when it could not ask."""
    words = parse(args)
    tid = turn_id(environ)
    if not tid:
        raise BodyPlaceError("only inside a turn (no ORION_TURN_CORRELATION_ID here); nothing was sent")
    lost = (f"it may or may not have happened. {CHECK}" if "code" in words
            else "this was the first step, which changes nothing. Ask again later")
    try:
        answer = (post or _post_json)(hub_url(environ) + PLACE_PATH, {"turn_id": tid, **words}, HTTP_TIMEOUT_SEC)
    except urllib.error.HTTPError as exc:
        if 400 <= exc.code < 500:
            raise BodyPlaceError(f"the Hub refused the request (HTTP {exc.code}); nothing was sent") from exc
        raise BodyPlaceError(f"the Hub failed (HTTP {exc.code}); {lost}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise BodyPlaceError(f"no answer from the Hub ({type(exc).__name__}); {lost}") from exc
    if not isinstance(answer, dict):
        raise BodyPlaceError(f"the Hub's answer was not an object; {lost}")
    return render(answer, words), answer


def render(answer: dict, words: dict) -> list[str]:
    code = str(answer.get("why_code") or "")
    head = f"body place {words['op']}: {answer.get('status') or 'unknown'}" + (f" ({code})" if code else "")
    said = answer.get("lines") if isinstance(answer.get("lines"), list) else [answer.get("detail")]
    return [head, *(str(x) for x in said if x)]


__all__ = ["BodyPlaceError", "PLACE_PATH", "USAGE", "act", "parse", "parse_n", "read", "render", "render_places"]
