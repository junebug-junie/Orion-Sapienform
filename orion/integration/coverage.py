"""The integration metric's reads, shared by orion-durable-runs ``GET /temporal-self/integration`` and
``scripts/report_integration_coverage.py`` (and the daily roundup, integration patch 4), so the number
has one definition. SQL strings (psycopg ``%(name)s`` params, bounds ``lo``/``hi``); the arithmetic is
``orion.temporal_self.now.use_rate``. ``use_rate_summary`` is the shared last lines of the report and the roundup.

Spec: docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, "The integration metric".
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime
from typing import Any

from orion.schemas.temporal_self import ARC_CITE_MARK, SEED_CITE_MARK, sql_model_cite

# Headline integration rate excludes code-expanded |arc:| cites (issue #4186, PR #4456). Days before this use the
# old headline (arc counted in the rate); dig/report footnote this from the roundup day forward.
INTEGRATION_HEADLINE_MODEL_ONLY_SINCE = date(2026, 12, 6)


def integration_rate_footnote(*, as_of: date) -> str | None:
    """One-line reminder when ``as_of`` is on or after the definition change (None when still the old headline)."""
    if as_of < INTEGRATION_HEADLINE_MODEL_ONLY_SINCE:
        return None
    return (f"headline rate is model-named cites only since {INTEGRATION_HEADLINE_MODEL_ONLY_SINCE} (PR #4456); "
            "via-arc / via-seed lines carry code-expanded cites")


# Display cut only. An organ is named when it wrote at least FLOOD_NUMERATOR in FLOOD_DENOMINATOR
# of this window's registered rows, so a few high-volume writers cannot be the only story the last
# line tells. Not a new sensor: both groups are a partition of the same use_rate counts. The sentence
# is built from these two ints, so the words and the compare stay the same cut.
FLOOD_NUMERATOR = 1
FLOOD_DENOMINATOR = 10


def flood_cut_phrase() -> str:
    """The cut in the same words the compare uses."""
    return (f"{FLOOD_NUMERATOR} in {FLOOD_DENOMINATOR} of this window's registered rows")


def _at_least_flood(experiences: int, total: int) -> bool:
    """True when ``experiences`` is at least ``FLOOD_NUMERATOR`` in ``FLOOD_DENOMINATOR`` of ``total``."""
    return experiences * FLOOD_DENOMINATOR >= total * FLOOD_NUMERATOR


def _used_count(organ: dict) -> int:
    """The used count on a report dict. The letter passes objects, which never reach this.

    A dict with neither key is a bookkeeping gap, not a real zero. A dict with both keys at
    different numbers is two stories, and neither is chosen.
    """
    has_used = "used_by_other" in organ
    has_cites = "cites_received" in organ
    if has_used and has_cites and int(organ["used_by_other"]) != int(organ["cites_received"]):
        raise ValueError(
            f"organ {organ.get('organ')!r} has used_by_other {organ['used_by_other']!r} "
            f"and cites_received {organ['cites_received']!r}"
        )
    if has_used:
        return int(organ["used_by_other"])
    if has_cites:
        return int(organ["cites_received"])
    raise ValueError(f"organ {organ.get('organ')!r} has no used count")


def _organ_counts(organs) -> list[tuple[str, int, int]]:
    """(name, experiences, used by another organ), one row per organ the caller already counted."""
    rows: list[tuple[str, int, int]] = []
    for organ in organs:
        if isinstance(organ, dict):
            if "organ" not in organ or "experiences" not in organ:
                raise ValueError(f"organ row is missing organ or experiences: {sorted(organ)}")
            rows.append((str(organ["organ"]), int(organ["experiences"]), _used_count(organ)))
        else:
            rows.append((str(organ.organ), int(organ.experiences), int(organ.used_by_other)))
    return rows


def _pct(used: int, experiences: int) -> str:
    if experiences <= 0:
        return "n/a"
    return f"{used / experiences:.2%}"


def use_rate_summary(*, used: int, experiences: int, closed: list[str], registered: int, organs,
                     read_at: datetime | None = None) -> list[str]:
    """The summary lines shared by the daily roundup and the coverage report.

    Line 1 is the headline rate, then how many organs were cited at least once. Those words are
    the print name for the field ``closed_organs``. The spec, the JSON, and eval E4 still say
    closed organs. They count the same set. Line 2 names every organ that wrote at least 1 in 10
    of this window's registered rows, that group's rate, and the rate for the other rows.

    The two groups have to add up to the headline counts. When they do not, line 2 says the flood
    line was withheld and prints both totals. That withhold is insurance for a caller that passes
    two different totals. Both live callers pass one ``use_rate`` result, whose organ rows already
    sum to the headline, so the withheld line does not fire on them and it is not a cross-check of
    the letter against the report.     When no organ is that large, line 2 says so. A window with fewer than 10 registered
    rows does not call every writer a flood: one row is already 1 in 10 of a total that small,
    and a letter day is far above that. A window with no experiences has line 1 only.

    ``read_at`` is the clock of this read. The rate is the rows and cites stored by then. A cite
    or a row written later is absent, so a stored letter is that read, not a later settled count.
    A naive ``read_at`` is refused.

    Arguments are keyword-only. A swapped count would otherwise print a sentence that looks finished.
    """
    if read_at is not None and read_at.tzinfo is None:
        raise ValueError("read_at needs a timezone")
    phrase = flood_cut_phrase()
    names = ", ".join(closed) or "none"
    headline = (
        f"experience use rate: {used} / {experiences} = {_pct(used, experiences)} "
        f"(cited by another organ within 24 h). "
        f"Cited at least once: {len(closed)} of {registered} ({names})."
    )
    if read_at is not None:
        headline += f" Read at {read_at.isoformat(timespec='seconds')}."
    lines = [headline]
    if experiences <= 0:
        return lines
    rows = sorted(_organ_counts(organs), key=lambda row: (-row[1], row[0]))
    flood = [row for row in rows if _at_least_flood(row[1], experiences)]
    rest = [row for row in rows if not _at_least_flood(row[1], experiences)]
    flood_used = sum(u for _, _, u in flood)
    flood_n = sum(n for _, n, _ in flood)
    rest_used = sum(u for _, _, u in rest)
    rest_n = sum(n for _, n, _ in rest)
    if flood_used + rest_used != used or flood_n + rest_n != experiences:
        lines.append(
            f"flood line withheld: organ rows {flood_used + rest_used}/{flood_n + rest_n}, "
            f"headline {used}/{experiences}."
        )
        return lines
    if experiences < FLOOD_DENOMINATOR:
        lines.append(
            f"this window has {experiences} registered rows, under {FLOOD_DENOMINATOR}, "
            f"so the cut of {phrase} is not applied."
        )
        return lines
    if not flood:
        lines.append(f"no organ wrote {phrase}.")
        return lines
    parts = ", ".join(f"{name} {u}/{n}" for name, n, u in flood)
    rest_txt = f"{rest_used}/{rest_n}" if rest_n <= 0 else f"{rest_used}/{rest_n} = {_pct(rest_used, rest_n)}"
    lines.append(
        f"flood, each wrote at least {phrase}: "
        f"{parts} (together {flood_used}/{flood_n} = {_pct(flood_used, flood_n)}). "
        f"The rest: {rest_txt}."
    )
    return lines


# Code-expanded cites (seed #4090, arc #4097) are not a reader's model-named use (#4186): the metric, the
# cites-made count and the reads split leave them out and show them on their own via lines. Prime hunger uses
# the same helper (sql_model_cite). output_used refuses seed only and accepts arc (#4120).
_MODEL_CITE = sql_model_cite("u.citing_ref")

# Experiences recorded in the window (by when they happened), per source kind.
RATE_KINDS_SQL = """
SELECT source_kind, count(*) AS n FROM temporal_self_event
WHERE occurred_at >= %(lo)s AND occurred_at < %(hi)s GROUP BY source_kind
"""
# Valid uses of those experiences made within 24 h of when they could first be read (ended_at, else
# occurred_at; experience_use holds only valid cites).
RATE_USES_SQL = f"""
SELECT DISTINCT u.event_id, e.source_kind, u.citing_organ
FROM experience_use u JOIN temporal_self_event e ON e.event_id = u.event_id
WHERE e.occurred_at >= %(lo)s AND e.occurred_at < %(hi)s AND {_MODEL_CITE}
  AND u.cited_at < COALESCE((e.payload_json->>'ended_at')::timestamptz, e.occurred_at) + interval '24 hours'
"""
# Valid cites each organ made in the window.
RATE_CITES_MADE_SQL = f"""
SELECT u.citing_organ, count(*) AS n FROM experience_use u
WHERE u.cited_at >= %(lo)s AND u.cited_at < %(hi)s AND {_MODEL_CITE} GROUP BY u.citing_organ
"""
# Cites code wrote via a seed ref (reverie, #4090), per citing organ: shown beside the metric, never in it.
# ``experiences`` = distinct event_ids (#4242): one experience cited twice is uses=2, experiences=1.
VIA_SEED_SQL = f"""
SELECT u.citing_organ, count(*) AS uses,
  count(DISTINCT split_part(u.citing_ref, '{SEED_CITE_MARK}', 1)) AS runs,
  count(DISTINCT u.event_id) AS experiences
FROM experience_use u
WHERE u.cited_at >= %(lo)s AND u.cited_at < %(hi)s AND position('{SEED_CITE_MARK}' IN u.citing_ref) > 0
GROUP BY u.citing_organ
"""
# Integration patch 7d: uses that came through an arc cite (the stance of any turn, POST /temporal-self/arcs/use; citing_ref
# "<decision ref>|arc:<id>"). Shown as its own line so one arc cite reads as one decision, not up to 12 uses.
VIA_ARC_SQL = f"""
SELECT citing_organ, count(*) AS uses,
  count(DISTINCT split_part(citing_ref, '{ARC_CITE_MARK}', 1)) AS decisions,
  count(DISTINCT split_part(citing_ref, '{ARC_CITE_MARK}', 2)) AS arcs,
  count(DISTINCT event_id) AS experiences
FROM experience_use
WHERE cited_at >= %(lo)s AND cited_at < %(hi)s AND position('{ARC_CITE_MARK}' IN citing_ref) > 0
GROUP BY citing_organ
"""
# Stance arc reads (integration patch 7d): one closed shown row per stance decision whose shown arcs held an
# experience, under the turn's own organ (run ref "thought_decision:<corr>", ARC_RUN_REF_PREFIX). Not now reads:
# counted next to the via-arc line. capped: reads that reached ARC_USE_MAX_EVENTS (12) uses, so events may have been
# dropped (exactly 12 events behind the cited arcs also counts; rejected_over_cap is logged, not stored, and this
# count survives the log).
ARC_READS_SQL = """
SELECT s.reader_organ, count(*) AS reads,
  count(*) FILTER (WHERE NOT EXISTS (SELECT 1 FROM experience_use u WHERE u.shown_id = s.shown_id)) AS reads_no_use,
  count(*) FILTER (WHERE (SELECT count(*) FROM experience_use u WHERE u.shown_id = s.shown_id) >= 12) AS reads_capped
FROM experience_shown s WHERE s.shown_at >= %(lo)s AND s.shown_at < %(hi)s
  AND COALESCE(s.reader_run_ref, '') LIKE 'thought_decision:%%'
GROUP BY s.reader_organ
"""
# Broken vs quiet, per organ (patch 7d; Orion's review rounds 1 and 2 of #4097): stance decisions whose day cue
# showed arcs, grouped by the turn's workflow label (harness_turn_trace.workflow, the value Hub sends as
# StanceReactRequestV1.turn_workflow), whether the stance cited an arc, and whether an arc read was stored for it.
# The report maps each label to its organ with the same rule the route uses (stance_reader_organ), so it shows per
# organ decisions vs stored reads, and the decisions the route would refuse: no label, or a label no organ claims.
# That last list is the live re-check of the label map after merge. thought_decision.created_at is UTC without a
# zone. A decision shown only arcs with no experience stores nothing by design. orion_readonly reads the narrow
# view orion_scope.thought_decision (issue #4318 grant); postgres/sql-writer keep public.thought_decision.
STANCE_DECISIONS_BY_TURN_SQL = """
SELECT t.workflow,
  (jsonb_typeof(d.day_citations->'cited_valid') = 'array'
   AND jsonb_array_length(d.day_citations->'cited_valid') > 0) AS citing,
  -- reader_run_ref has no index: bound by shown_at (an arc read is written at decision time) to use the time index
  EXISTS (SELECT 1 FROM experience_shown s WHERE s.shown_at >= %(lo)s::timestamptz - interval '1 hour'
          AND s.reader_run_ref = 'thought_decision:' || d.correlation_id) AS stored,
  count(*) AS n
FROM thought_decision d
LEFT JOIN harness_turn_trace t ON t.correlation_id = d.correlation_id  -- correlation_id is its primary key
WHERE d.created_at >= (%(lo)s::timestamptz AT TIME ZONE 'UTC') AND d.created_at < (%(hi)s::timestamptz AT TIME ZONE 'UTC')
  AND COALESCE((d.day_citations->>'shown')::int, 0) > 0
GROUP BY 1, 2, 3
"""
# Now reads per reader organ in the window (stance arc reads excluded), split three ways (#3498): cited (a valid use), closed with no cite
# ("read the now and cited nothing": the reader's model ran and used none of it), and not closed (the model never
# saw it: a refusal, a timeout, a preempted turn; a reader that does not close; or a turn still running at report
# time). A row with a use counts as cited even if it predates closed_at. Reads stored before closed_at existed
# (deployed 2026-11-24) read as not closed, so the first day's reports overstate that column.
# A read that showed nothing (zero items) has nothing to cite: it is neither "cited nothing" nor "never closed", and
# counts only as reads_empty (#4191: dream.carry leaves an empty read open on purpose, the day dream closes its own).
# A read whose only uses are code-expanded cites (#4090 seed / #4097 arc) counts as "cited nothing": its model cited none.
NOW_READS_SQL = f"""
SELECT s.reader_organ, count(*) AS reads,
  count(*) FILTER (WHERE s.closed_at IS NOT NULL AND COALESCE(cardinality(s.event_ids), 0) > 0
                     AND NOT EXISTS (SELECT 1 FROM experience_use u WHERE u.shown_id = s.shown_id
                                     AND {_MODEL_CITE})) AS reads_no_cite,
  count(*) FILTER (WHERE s.closed_at IS NULL AND COALESCE(cardinality(s.event_ids), 0) > 0
                     AND NOT EXISTS (SELECT 1 FROM experience_use u WHERE u.shown_id = s.shown_id
                                     AND {_MODEL_CITE})) AS reads_unclosed,
  count(*) FILTER (WHERE COALESCE(cardinality(s.event_ids), 0) = 0) AS reads_empty
FROM experience_shown s WHERE s.shown_at >= %(lo)s AND s.shown_at < %(hi)s
  AND COALESCE(s.reader_run_ref, '') NOT LIKE 'thought_decision:%%'
GROUP BY s.reader_organ
"""


# --- who uses whose work (design 2026-12-24-integration-pairs-and-triples, epic #5159) -------------------------------
# A part is a group of organs. This is the only list of who is in which part: the SQL below and the printed table are both
# built from it. ``readers`` are experience_shown.reader_organ values, ``kinds`` are temporal_self_event.source_kind values.
# Seeing has no readers: the cameras are shown nothing. The definitions are the ones the published counts used
# (docs/superpowers/evidence/2026-12-24-integration-pairs-probe/used_by_part.sql), and one kind that came after them: camera_answer, what a
# camera answered when Prime asked. It had no rows in the published window, so those nine counts stay as they are.
PARTS: dict[str, dict[str, tuple[str, ...]]] = {
    "prime": {"readers": ("prime", "prime_catchup"), "kinds": ("prime_thought",)},
    "inquiry": {"readers": ("curiosity", "reading"), "kinds": ("curiosity_run", "reading_turn")},
    "imagining": {"readers": ("reverie", "painting", "dream"),
                  "kinds": ("reverie_question", "visual_run", "dream_cycle", "dream_day", "dream_hypothesis")},
    "seeing": {"readers": (), "kinds": ("vision_percept", "presence_transition", "street_event", "office_session", "camera_answer")},
}
# Made because another part asked for it. The table always shows these apart from the rest of their part: ``seeing`` without them is the number
# PR #5902 published (2 of 788 for prime), and it must stay comparable once Prime can look.
# kind -> the part that asked.
ASKED_FOR_KINDS = {"camera_answer": "prime"}
# Under this many offers no rate is given: a handful of uses either way would swing it.
WHO_USES_MIN_OFFERS = 200


def _part_case(column: str, member: str) -> str:
    """SQL CASE: the part ``column`` belongs to, NULL when it is in none."""
    whens = " ".join(f"WHEN {column} IN ({', '.join(repr(m) for m in p[member])}) THEN '{name}'"
                     for name, p in PARTS.items() if p[member])
    return f"CASE {whens} END"


# One row per (part that made it, part it was offered to, source kind). An offer is one experience in one stored read, so
# the same experience offered twice counts twice. ``used`` is out of those same offers: the reader named the item itself.
# Uses code adds (an arc, a seed) are left out, and so are the reads a stance decision stores to hold its arc uses.
WHO_USES_SQL = f"""
WITH offers AS (
  SELECT s.shown_id, i.event_id, {_part_case('s.reader_organ', 'readers')} AS offered_to
  FROM experience_shown s CROSS JOIN LATERAL unnest(s.event_ids) AS i(event_id)
  WHERE s.shown_at >= %(lo)s AND s.shown_at < %(hi)s AND COALESCE(s.reader_run_ref, '') NOT LIKE 'thought_decision:%%'
), placed AS (
  SELECT o.shown_id, o.event_id, o.offered_to, e.source_kind, {_part_case('e.source_kind', 'kinds')} AS made_by
  FROM offers o JOIN temporal_self_event e ON e.event_id = o.event_id
  WHERE o.offered_to IS NOT NULL
)
SELECT p.made_by, p.offered_to, p.source_kind, count(*) AS offered,
  count(*) FILTER (WHERE EXISTS (SELECT 1 FROM experience_use u WHERE u.shown_id = p.shown_id AND u.event_id = p.event_id
                                 AND {_MODEL_CITE})) AS used
FROM placed p WHERE p.made_by IS NOT NULL AND p.made_by <> p.offered_to
GROUP BY 1, 2, 3
"""


# What a part asked for, and whether it was ever offered to that part. An answer nobody was shown can not be used, and "0 used" would hide it.
# Counted when it was stored, and shown at any time since: one stored at the very end of the window can still be waiting.
ASKED_FOR_SQL = f"""
SELECT e.source_kind, count(*) AS stored,
  count(*) FILTER (WHERE NOT EXISTS (
    SELECT 1 FROM experience_shown s WHERE s.shown_at >= e.ingested_at AND e.event_id = ANY(s.event_ids)
      AND COALESCE(s.reader_run_ref, '') NOT LIKE 'thought_decision:%%'
      AND {_part_case('s.reader_organ', 'readers')} = CASE {' '.join(f"WHEN e.source_kind = '{k}' THEN '{p}'" for k, p in ASKED_FOR_KINDS.items())} END
  )) AS never_offered
FROM temporal_self_event e
WHERE e.source_kind IN ({', '.join(repr(k) for k in ASKED_FOR_KINDS)}) AND e.ingested_at >= %(lo)s AND e.ingested_at < %(hi)s
GROUP BY 1
"""


def asked_for_lines(asked_for: Mapping[str, tuple[int, int]]) -> list[str]:
    """One line per kind a part asks for. ``asked_for``: kind -> (stored, never offered to the part that asked)."""
    return [f"{kind}, asked for by {part}: {(got := asked_for.get(kind, (0, 0)))[0]} stored, {got[1]} of them not offered to {part} so far"
            for kind, part in ASKED_FOR_KINDS.items()]


def _who_uses_cell(offered: int, used: int) -> dict[str, Any]:
    enough = offered >= WHO_USES_MIN_OFFERS
    return {"offered": offered, "used": used, "rate": used / offered if enough else None, "too_few": not enough}


def who_uses_table(rows: Iterable[tuple[str, str, str, int, int]]) -> dict[str, Any]:
    """Pure. ``rows``: (made by, offered to, source kind, offered, used), as WHO_USES_SQL returns them. Every pair of two
    different parts is in the result, at 0 offered when nothing was. ``kinds`` splits each pair by source kind, and lists
    every kind of the part that made it."""
    counts: dict[tuple[str, str, str], tuple[int, int]] = {}
    for made_by, offered_to, kind, offered, used in rows:
        if kind not in PARTS[made_by]["kinds"]:
            raise ValueError(f"{kind!r} is not a kind of part {made_by!r}")
        counts[made_by, offered_to, kind] = (int(offered), int(used))
    pairs = []
    for made_by, part in PARTS.items():
        for offered_to, reader in PARTS.items():
            if made_by == offered_to or not reader["readers"]:
                continue
            by_kind = {k: counts.get((made_by, offered_to, k), (0, 0)) for k in part["kinds"]}
            total = _who_uses_cell(sum(o for o, _ in by_kind.values()), sum(u for _, u in by_kind.values()))
            pairs.append({"made_by": made_by, "offered_to": offered_to, **total,
                          "kinds": {k: _who_uses_cell(*v) for k, v in by_kind.items()}})
    return {"min_offers": WHO_USES_MIN_OFFERS, "pairs": pairs}


def _who_uses_words(cell: Mapping[str, Any]) -> str:
    rate = "too few" if cell["too_few"] else f"{cell['rate']:.1%}"
    return f"{cell['used']} of {cell['offered']} ({rate})"


def who_uses_lines(table: Mapping[str, Any], *, by_kind: bool = False) -> list[str]:
    """The table as text. Used and offered are always in the same cell. ``by_kind``: one more row per source kind."""
    readers = [name for name, p in PARTS.items() if p["readers"]]
    cells = {(p["made_by"], p["offered_to"]): p for p in table["pairs"]}

    def row(name: str, texts: Iterable[str]) -> str:
        return (f"{name:<24}" + "".join(f"{t:<24}" for t in texts)).rstrip()

    lines = [f"who uses whose work: used of offered. No rate under {table['min_offers']} offers (too few to say)",
             row("made by", [f"offered to {r}" for r in readers])]
    for made_by, part in PARTS.items():
        got = [cells.get((made_by, r)) for r in readers]
        lines.append(row(made_by, [_who_uses_words(c) if c else "-" for c in got]))
        asked = [k for k in part["kinds"] if k in ASKED_FOR_KINDS]
        if asked:   # always shown apart: what a part asked for says nothing about what it makes of what it is merely offered
            rest = [[c["kinds"][k] for k in part["kinds"] if k not in asked] if c else None for c in got]
            lines.append(row("  nobody asked for", [_who_uses_words(_who_uses_cell(sum(x["offered"] for x in r), sum(x["used"] for x in r)))
                                                    if r is not None else "-" for r in rest]))
        for k in part["kinds"] if by_kind and len(part["kinds"]) > 1 else asked:
            lines.append(row(f"  {k}", [_who_uses_words(c["kinds"][k]) if c else "-" for c in got]))
    lines.append("used means the reader named the item itself; uses that code adds (arc, seed) are left out")
    return lines
