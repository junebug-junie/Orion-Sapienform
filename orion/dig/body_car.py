"""`dig body car [<n>]`: the body car's recent drives and body changes, read-only (issue #4789).

Two tables orion-sql-writer keeps (body car Phase 4): embodied_action (one row per drive) and embodied_body_event
(link_lost / link_restored / session_opened / control_changed / fault / session_ended). Temporal Self feels only the
consequential rows; this prints every row, so an unfelt drive, a clean power-on, a refused request (admission: or
gate:) or the end of a session is still readable.

Phase 6 (docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md): a drive line also says whose it was
(Orion's own move, an RC demonstration, an attended nudge), Orion's why, the session lease, and for a demonstration
its kind, trace length and the label a person gave. A session_ended row prints its ended reason (to_value) and its
detail (lease id, who, moves used, moves max). why is printed here for Orion and Juniper only; no code copies it out.

Reads run through ReadOnlyPsql as orion_readonly (grant: scripts/sql/2026-12-08_grant_orion_readonly_embodied_body.sql).
"""

from __future__ import annotations

DEFAULT_N = 20
MAX_N = 200

ACTIONS_SQL = """
SELECT action_id, status, reason, witness_reason, motion_observed, source, who, ended_at, stored_at,
  why, orion_session_id, demo_kind, human_label, trace_truncated,
  CASE WHEN jsonb_typeof(applied_trace) = 'array' THEN jsonb_array_length(applied_trace) END AS trace_samples,
  count(*) FILTER (WHERE source = 'orion') OVER () AS orion_asks_ever,
  count(*) FILTER (WHERE source = 'orion' AND status <> 'rejected') OVER () AS orion_moves_ever
FROM embodied_action
ORDER BY stored_at DESC, action_id
LIMIT {n}
"""

EVENTS_SQL = """
SELECT event_id, kind, from_value, to_value, observed_at, stored_at, detail
FROM embodied_body_event
ORDER BY stored_at DESC, event_id
LIMIT {n}
"""


# The felt side (PR #4797 review, question 8): the words Orion was shown, from the experience row, with how often the
# store revised them (payload.supersedes, issue #4788) and the words the latest revision replaced. The tables above
# show the source rows' current fields; this shows what reached Orion's now and could be cited.
FELT_SQL = """
SELECT event_id, source_kind, ingested_at, label, verdict,
  jsonb_array_length(COALESCE(payload_json->'supersedes', '[]'::jsonb)) AS revisions,
  payload_json->'supersedes'->-1->>'label' AS replaced_label
FROM temporal_self_event
WHERE source_kind IN ('embodied_action', 'embodied_body_event', 'embodied_roam')
ORDER BY ingested_at DESC, event_id
LIMIT {n}
"""


class BodyCarError(Exception):
    pass


def parse_n(args: list[str]) -> int:
    """`body car` or `body car <n>` (1-MAX_N rows per table)."""
    if not args:
        return DEFAULT_N
    if len(args) == 1 and args[0].isascii() and args[0].isdigit() and 1 <= int(args[0]) <= MAX_N:
        return int(args[0])
    raise BodyCarError(f"usage: body car [<n>]   (<n> rows per table, 1-{MAX_N}, default {DEFAULT_N})")


def _motion(v: str | None) -> str:
    # psql --csv prints booleans as t / f and NULL as empty. NULL is no verdict, never "did not move".
    return {"t": "true", "f": "false"}.get((v or "").strip(), "null")


def _who(source: str, who: str) -> str:
    if source == "attended_operator":
        return f"attended nudge; operator claimed: {who} (not verified, issue #4511)" if who \
            else "attended nudge; operator not stated"
    if source == "orion":
        return "Orion's own move"
    if source == "rc":
        return "RC demonstration" + (f"; operator claimed: {who} (not verified, issue #4511)" if who else "")
    return source or "unknown source"


def _phase6(r: dict) -> str:
    """The Phase 6 fields of one drive, only the ones the row has."""
    get = lambda k: (r.get(k) or "").strip()  # noqa: E731
    parts = []
    if get("demo_kind"):
        samples = get("trace_samples")
        cut = ", truncated" if get("trace_truncated") == "t" else ""
        parts.append(f"demo: {get('demo_kind')}" + (f", {samples} samples{cut}" if samples else ""))
    if get("human_label"):
        parts.append(f"label: {get('human_label')}")
    if get("orion_session_id"):
        parts.append(f"session: {get('orion_session_id')}")
    if get("why"):
        parts.append(f"why: {get('why')}")
    return "".join(f"  {p}" for p in parts)


# Newest first by stored_at (indexed; Athena's clock, as Temporal Self reads them). Each line prints the Pi's time.


def _ask_path_line(actions: list[dict]) -> str:
    """Whether Orion has EVER asked the car to move, over the whole table (not only the rows shown). A built
    path that nothing calls must not read as a working one (Orion's review of PR #4941, questions 2 and 10)."""
    if not actions:
        asks = moves = 0
    else:
        try:
            asks = int((actions[0].get("orion_asks_ever") or "").strip())
            moves = int((actions[0].get("orion_moves_ever") or "").strip())
        except ValueError:
            return "Orion-asked moves ever stored: not counted (the read gave no count)"
    if asks == 0:
        return ("Orion-asked moves ever stored: 0. Orion has never asked this car to move: every drive below is "
                "Juniper's.")
    return f"Orion-asked moves ever stored: {asks} asked, {moves} admitted (the rest were refused)."


def render(actions: list[dict], events: list[dict], n: int, felt: list[dict] | None = None) -> list[str]:
    lines = [f"drives (embodied_action), newest first, {len(actions)} shown (max {n}):"]
    if not actions:
        lines.append("  none stored")
    lines.insert(0, _ask_path_line(actions))
    for r in actions:
        reason = (r.get("reason") or "").strip()
        lines.append(
            f"  {r.get('ended_at') or '(not ended)'}  {r.get('action_id')}  {r.get('status')}"
            + (f" ({reason})" if reason else "")
            + f"  witness: {r.get('witness_reason') or 'none'}, motion_observed={_motion(r.get('motion_observed'))}"
            + f"  who: {_who(r.get('source') or '', (r.get('who') or '').strip())}"
            + _phase6(r))
    lines.append(f"body changes (embodied_body_event), newest first, {len(events)} shown (max {n}):")
    if not events:
        lines.append("  none stored")
    for r in events:
        detail = (r.get("detail") or "").strip()
        lines.append(f"  {r.get('observed_at')}  {r.get('kind')}  {r.get('from_value') or '-'} -> "
                     f"{r.get('to_value') or '-'}  ({r.get('event_id')})"
                     + (f"  detail: {detail}" if detail and detail not in ("{}", "null") else ""))
    felt = felt or []
    lines.append(f"felt by Orion (temporal_self_event), newest first, {len(felt)} shown (max {n}):")
    if not felt:
        lines.append("  none felt")
    for r in felt:
        revs = int((r.get("revisions") or "0").strip() or 0)
        lines.append(f"  {r.get('ingested_at')}  {r.get('event_id')}  {r.get('label')}"
                     + (f"  [revised {revs}x; last replaced: {r.get('replaced_label') or '?'}]" if revs else ""))
    lines.append("motion_observed null = no camera verdict, never 'did not move'. who is self-declared.")
    return lines


def read(n: int, rows) -> tuple[list[dict], list[dict], list[dict]]:
    """rows(sql) -> list of dicts (psql_rows over ReadOnlyPsql). A missing table or grant raises BodyCarError."""
    try:
        return (rows(ACTIONS_SQL.format(n=int(n))), rows(EVENTS_SQL.format(n=int(n))),
                rows(FELT_SQL.format(n=int(n))))
    except RuntimeError as exc:
        msg = str(exc)
        if "does not exist" in msg:
            msg += (" (the body tables come from services/orion-sql-db/manual_migration_embodied_body_v1.sql; the"
                    " Phase 6 columns from manual_migration_embodied_body_v2.sql)")
        raise BodyCarError(msg) from exc
