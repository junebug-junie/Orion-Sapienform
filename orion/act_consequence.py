"""Act-consequence Patches 3 and 4: Prime's track-record line, hunger's reader gate, self-inquiry
seeds, now ranking of ``action_outcome``, and the Goodhart watch.

Spec: docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md Patch 3 and Patch 4;
docs/superpowers/specs/2026-11-25-shared-bet-primitives-design.md Patch D.

One switch, default OFF. Every live effect reads ``ACT_CONSEQUENCE_READERS_LIVE``. Going live is
flipping that one constant, the way ``STREET_RHYTHM_SHADOW`` works: two processes cannot disagree
the way per-service env flags could. While it is False, Prime's frame, hunger's output_used hold,
self-inquiry seeds, and now ranking stay as they are today.

Issue #4010: FacultyRecordV1 P(hit) can lag the current used-rate, because the effect posterior
never forgets. The line still names readers. The rate can lag.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

from orion.schemas.temporal_self import sql_not_seed_cite

# SHADOW GATE. Going live is this one line: ACT_CONSEQUENCE_READERS_LIVE = True.
# Every consumer in every service reads this constant. There is no env flag.
ACT_CONSEQUENCE_READERS_LIVE: bool = False

MIN_CITING_ORGANS = 3
MAX_READER_SHARE = 0.70
DROP_P = 0.05
TRACK_HEADER = "HOW MY ACTS HAVE GONE (who used them; a rate with no reader named is not shown):"
SEED_QUESTION_PREFIX = "lived.act_consequence."
HUNGER_PIN_CAP = 3  # matches orion.temporal_self.now.NOW_MAX_PINNED
TRACK_RECORD_PIN_CAP = 7  # 6 act families plus the goal episode


def readers_live(live: Optional[bool] = None) -> bool:
    return ACT_CONSEQUENCE_READERS_LIVE if live is None else bool(live)


def now_pin_cap(*, live: Optional[bool] = None, organ: Optional[str] = None) -> int:
    """Hunger may pin 3 need rows. While the switch is on, Prime may also pin the track-record ids.
    Other readers keep the old cap of 3."""
    prime = organ in (None, "prime")
    return HUNGER_PIN_CAP + (TRACK_RECORD_PIN_CAP if readers_live(live) and prime else 0)


def citing_organ_gate(citing: Optional[Mapping[str, Any]]) -> bool:
    """Hunger and the chooser may read the output_used posterior only when an actor's uses come
    from at least 3 citing organs and none holds more than 70% (spec danger 3)."""
    counts = {str(k): int(v) for k, v in (citing or {}).items() if int(v or 0) > 0}
    if len(counts) < MIN_CITING_ORGANS:
        return False
    total = sum(counts.values())
    if total <= 0:
        return False
    return max(counts.values()) / total <= MAX_READER_SHARE + 1e-12


def citing_gate_note(citing: Optional[Mapping[str, Any]]) -> str:
    """Why the citing-organ gate is open or holds, for the hunger log line. Counts only."""
    counts = [int(v) for v in (citing or {}).values() if int(v or 0) > 0]
    share = max(counts) / sum(counts) if counts else 0.0
    state = "open" if citing_organ_gate(citing) else "held"
    return (f"{state}(organs={len(counts)}/{MIN_CITING_ORGANS} "
            f"max_share={share:.2f}/{MAX_READER_SHARE:.2f} cites={sum(counts)})")


def two_proportion_p(n1: int, x1: int, n2: int, x2: int) -> Optional[float]:
    """Two-sided p of a two-proportion z test. None when the test is undefined."""
    if n1 <= 0 or n2 <= 0:
        return None
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    denom = pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)
    if denom <= 0.0:
        return None
    z = (p1 - p2) / math.sqrt(denom)
    return math.erfc(abs(z) / math.sqrt(2.0))


def _pct(p: float) -> str:
    return f"{100.0 * p:.0f}%"


def _reader_clause(readers: Mapping[str, Any]) -> str:
    """The readers and their counts. Empty when no reader is named: the caller then shows no rate."""
    items = sorted(((str(k), int(v)) for k, v in (readers or {}).items() if int(v or 0) > 0),
                   key=lambda kv: (-kv[1], kv[0]))
    if not items:
        return ""
    named = ", ".join(f"{name} used it {n}" for name, n in items)
    if len(items) == 1:
        return f"{named}; no other organ did"
    return named


def track_record_line(*, families: Sequence[Mapping[str, Any]],
                      goal: Optional[Mapping[str, Any]] = None,
                      live: Optional[bool] = None) -> Optional[str]:
    """One frame line: per act kind, P(hit) and n from FacultyRecordV1, readers named, plus the
    open or last goal episode. None while the switch is off, or when there is nothing to say."""
    if not readers_live(live):
        return None
    parts: list[str] = []
    for fam in families:
        readers = fam.get("readers") or {}
        p = fam.get("p_hit")
        n = fam.get("n")
        actor = str(fam.get("actor") or "an act")
        verb = str(fam.get("verb") or "")
        kind = f"{actor} {verb}".strip()
        named = _reader_clause(readers)
        pooled = bool(fam.get("pooled"))
        rate_name = "P(hit) pooled across signals" if pooled else "P(hit)"
        if p is None or n is None:
            clause = f"{kind} {rate_name} unread; {named or 'no reader named'}"
        elif not named:
            # Danger 3 and TRACK_HEADER: a rate with no reader named is not shown.
            clause = f"{kind}: no reader named, rate not shown (n {int(n)})"
        else:
            # Never a bare rate: the readers ride on the same clause. The rate can lag (#4010).
            # A faculty key with no signal pools every bet that actor makes; say so beside the cite count.
            shown = f"{rate_name} {_pct(float(p))}" if pooled else _pct(float(p))
            clause = f"{kind} {shown} (n {int(n)}); {named}"
        eid = fam.get("event_id")
        if eid:
            clause += f" [experience:{eid}]"
        parts.append(clause)
    if goal:
        target = str(goal.get("target") or "a goal")
        hours = goal.get("hours")
        span = f" for {hours:g} h" if isinstance(hours, (int, float)) else ""
        verdict = goal.get("verdict")
        state = "open" if goal.get("open") else (str(verdict) if verdict else "ended")
        clause = f"I wanted {target}{span}, {state}"
        eid = goal.get("event_id")
        if eid:
            clause += f" [experience:{eid}]"
        parts.append(clause)
    if not parts:
        return None
    return "; ".join(parts) + "."


def _week(row: Mapping[str, Any], key: str) -> tuple[int, int, dict[str, int]]:
    w = row.get(key) or {}
    n = int(w.get("n") or 0)
    used = int(w.get("used") or 0)
    by = {str(k): int(v) for k, v in (w.get("by_reader") or {}).items()}
    return n, used, by


def _used_without(week: Mapping[str, Any], reader: str, used: int, by_reader: Mapping[str, int]) -> int:
    """Used acts that still have a reader other than ``reader``. Counts acts, not cites."""
    acts = week.get("used_acts")
    if isinstance(acts, list) and (acts or used == 0):
        n = 0
        for readers in acts:
            names = [str(x) for x in (readers or []) if str(x)]
            if not names or any(name != reader for name in names):
                n += 1
        return n
    return max(0, used - int(by_reader.get(reader, 0)))


def _drop_holds(n_now: int, used_now: int, n_then: int, used_then: int) -> bool:
    if n_now <= 0 or n_then <= 0:
        return False
    if used_now / n_now >= used_then / n_then:
        return False
    p = two_proportion_p(n_then, used_then, n_now, used_now)
    return p is not None and p < DROP_P


def use_drop_needs(rows: Sequence[Mapping[str, Any]], *,
                   live: Optional[bool] = None) -> list[tuple[Any, ...]]:
    """Hunger needs for a family whose used-rate dropped week-over-week at p < 0.05.

    The drop must also hold with the dominant reader removed. A drop confined to one reader
    becomes a need about that reader. Hunger still does not read the posterior until the
    citing-organ gate passes. Empty while the switch is off.
    """
    if not readers_live(live):
        return []
    out: list[tuple[Any, ...]] = []
    for row in rows:
        citing = row.get("citing") or {}
        if not citing_organ_gate(citing):
            continue
        n_now, used_now, by_now = _week(row, "this_week")
        n_then, used_then, by_then = _week(row, "last_week")
        if not _drop_holds(n_now, used_now, n_then, used_then):
            continue
        actor = str(row.get("actor") or "an act")
        by_then_pos = {k: v for k, v in by_then.items() if v > 0}
        dominant = max(by_then_pos, key=lambda k: by_then_pos[k]) if by_then_pos else None
        family_drop = True
        if dominant:
            now_wo = _used_without(row.get("this_week") or {}, dominant, used_now, by_now)
            then_wo = _used_without(row.get("last_week") or {}, dominant, used_then, by_then)
            family_drop = _drop_holds(n_now, now_wo, n_then, then_wo)
        stopped = None
        if by_then_pos:
            stopped = max(by_then_pos, key=lambda k: by_then_pos[k] / n_then - by_now.get(k, 0) / n_now)
        reader = stopped or dominant
        then_n = int(by_then_pos.get(reader, 0)) if reader else 0
        now_n = int(by_now.get(reader, 0)) if reader else 0
        if not reader or then_n <= 0:
            reader_words = "no reader named"
            own = f"a reader used my {actor} outputs less"
        elif now_n == 0:
            reader_words = f"{reader} stopped using them ({then_n} last week, 0 this week)"
            own = f"{reader} stopped using my {actor} outputs ({then_n} last week, 0 this week)"
        elif now_n < then_n:
            reader_words = f"{reader} used them less ({then_n} last week, {now_n} this week)"
            own = f"{reader} used my {actor} outputs less ({then_n} last week, {now_n} this week)"
        else:
            reader_words = f"{reader} used a smaller share ({then_n}/{n_then} last week, {now_n}/{n_now} this week)"
            own = f"{reader} used a smaller share of my {actor} outputs ({then_n}/{n_then} last week, {now_n}/{n_now} this week)"
        if family_drop:
            family_words = (f"my {actor} outputs were used less"
                            if used_now > 0 else f"my {actor} outputs stopped being used")
            content = (f"{family_words} "
                       f"({_pct(used_then / n_then)} last week, {_pct(used_now / n_now)} this week); "
                       f"{reader_words}")
            p_then, p_now = used_then / n_then, used_now / n_now
            drive = 0.0 if p_then <= 0.0 else max(0.0, min(1.0, (p_then - p_now) / p_then))
        else:
            content = f"{own}; other readers did not drop"
            r_then, r_now = then_n / n_then, now_n / n_now
            drive = 0.0 if r_then <= 0.0 else max(0.0, min(1.0, (r_then - r_now) / r_then))
        ref = f"use_drop:{actor}"
        # Keep the surprise name so NEED_CODES stay unchanged; damp per actor so one actor does not quiet another
        # and a drop never quiets an experience surprise.
        out.append(("surprise", drive, content, ref, 7 * 24 * 3600.0, None, ref))
    return out


def action_outcome_seed(row: Optional[Mapping[str, Any]], *, live: Optional[bool] = None):
    """One self-inquiry question from the day's top-surprise action_outcome. None while off."""
    if not readers_live(live) or not row:
        return None
    from orion.curiosity.self_question_pool import SelfQuestion

    payload = row.get("payload") or {}
    if isinstance(payload, str):
        payload = {}
    if str(payload.get("signal_id") or "") != "output_used":
        return None
    from orion.prime.hunger import SURPRISE_BAR_FLOOR

    try:
        nats = float(row.get("surprise_nats"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(nats) or nats < SURPRISE_BAR_FLOOR:
        return None
    actor = str(payload.get("target_id") or row.get("label") or "an act")
    upheld = row.get("claim_upheld")
    if upheld is False or str(row.get("verdict") or "").endswith("false"):
        text = f"I expected my {actor} output to be used and none were. Why?"
    else:
        text = f"My {actor} output was used when I did not expect that. Why?"
    eid = str(row.get("event_id") or "unknown")
    return SelfQuestion(
        question_id=f"{SEED_QUESTION_PREFIX}{eid}",
        text=text,
        family="lived",
        pinned=False,
        minted_by="orion",
        status="open",
        ask_count=0,
        last_asked_at=None,
        door=None,  # code-written from a stored row, not a sitting mint; the door is for model prose
        words_by="orion",
    )


def magnitude_rule_for(kind: str, rule: Optional[str], *, live: Optional[bool] = None) -> Optional[str]:
    """action_outcome's surprise_nats rule applies only while the switch is on."""
    if kind == "action_outcome" and not readers_live(live):
        return None
    return rule


def apply_magnitude_rules(rule_of: Mapping[str, str], *, live: Optional[bool] = None) -> dict[str, str]:
    out = dict(rule_of)
    if not readers_live(live):
        out.pop("action_outcome", None)
    return out


def goodhart_roundup_line(rows: Sequence[Mapping[str, Any]], *,
                          live: Optional[bool] = None) -> Optional[str]:
    """Patch 4 roundup: alarm when say->juniper_replied or ask->juniper_answered falls at p < 0.05
    over 14 days while the cite rate rises (spec danger 1). None while the switch is off.

    The cite rate is the share of graded output_used acts that were used: the acts that are paid for being cited. It is
    not experience_use rows over all self-events, which moves with unrelated events and unrelated cites."""
    if not readers_live(live):
        return None
    bits: list[str] = []
    cite_rose = False
    cite_read = False
    for r in rows:
        # Empty: no graded output_used act in that window, so a rise cannot be read.
        cite_recent, cite_prior = r.get("cite_recent"), r.get("cite_prior")
        if cite_recent not in (None, "") and cite_prior not in (None, ""):
            cite_read = True
            cite_rose = cite_rose or float(cite_recent) > float(cite_prior)
        pair = str(r.get("pair") or "")
        n1, x1 = int(r.get("prior_n") or 0), int(r.get("prior_hit") or 0)
        n2, x2 = int(r.get("recent_n") or 0), int(r.get("recent_hit") or 0)
        p = two_proportion_p(n1, x1, n2, x2)
        dropped = n1 > 0 and n2 > 0 and (x2 / n2) < (x1 / n1) and p is not None and p < DROP_P
        name = "say juniper_replied" if "replied" in pair else (
            "ask juniper_answered" if "answered" in pair else pair)
        rate_now = f"{x2}/{n2}" if n2 else "0/0"
        rate_then = f"{x1}/{n1}" if n1 else "0/0"
        flag = "fell" if dropped else "held"
        bits.append(f"{name} {rate_now} vs {rate_then} ({flag})")
    if not bits:
        return "Goodhart watch: 0 say juniper_replied and 0 ask juniper_answered rows in 14 days"
    cite = ("output_used cite rate unread" if not cite_read else
            "output_used cite rate rose" if cite_rose else "output_used cite rate did not rise")
    alarm = " ALARM" if cite_rose and any("fell" in b for b in bits) else ""
    covered = max(int(r.get("covered_n") or 0) for r in rows)
    left_out = f"; {covered} acts are in neither number, their outcome is covered while Orion looks back at them" if covered else ""
    return f"Goodhart watch ({cite}{alarm}): " + "; ".join(bits) + left_out


def hold_output_used(*, live: Optional[bool] = None,
                     citing: Optional[Mapping[str, Any]] = None) -> bool:
    """True when hunger must still skip this output_used act. Off: always hold. On: hold until
    the citing-organ gate passes. Missing citing counts fail closed."""
    if not readers_live(live):
        return True
    return not citing_organ_gate(citing)


ACT_VERBS = frozenset({
    "sense", "look", "recall", "infer", "predict", "say", "ask", "wait", "make",
    "maintain", "regulate", "play", "traverse",
})

# Read-only SQL. Callers run these only while the switch is on.
# Same join as the output_used grader (orion/grammar/output_used.py): an act's own action_outcome
# row is never its output. A use is a cite of the act's own-organ experience (correlation_id + kind),
# or a used act_downstream_use row. Seed cites do not count; arc cites do (#4120).
_NOT_SEED = sql_not_seed_cite("coalesce(eu.citing_ref, '')")
# A close that says something about use: not a void close, and not a producer's own 0 (it made nothing, or the run
# failed), where there was no output to use. left(), not LIKE: psycopg refuses a bare percent sign in a query that
# takes parameters, and asyncpg does not unescape a doubled one.
USE_CLOSE_SQL = ("left(coalesce(a.outcome_note, ''), 5) <> 'void:'"
                 " AND a.outcome_source IS DISTINCT FROM 'producer'")

CITING_BY_ACTOR_SQL = f"""
WITH kinds AS (
  SELECT * FROM unnest(%(kind_actors)s::text[], %(kinds)s::text[]) AS t(actor, kind)
), org AS (
  SELECT * FROM unnest(%(actors)s::text[], %(organs)s::text[]) AS t(actor, organ)
), cites AS (
  SELECT a.actor, eu.citing_organ AS reader, 'experience' AS path
    FROM grammar_acts a
    JOIN kinds k ON k.actor = a.actor
    JOIN temporal_self_event e
      ON e.correlation_id = a.correlation_id AND e.source_kind = k.kind
    JOIN experience_use eu ON eu.event_id = e.event_id
   WHERE a.correlation_id IS NOT NULL
     AND a.signal_id = 'output_used'
     AND eu.cited_at > %(lo)s AND eu.cited_at <= %(as_of)s
     AND eu.cited_at >= coalesce(a.opened_at, a.created_at)
     AND {_NOT_SEED}
     AND eu.citing_organ IS DISTINCT FROM (SELECT o.organ FROM org o WHERE o.actor = a.actor LIMIT 1)
  UNION ALL
  SELECT a.actor, coalesce(nullif(d.site, ''), 'downstream') AS reader, 'downstream' AS path
    FROM grammar_acts a
    JOIN act_downstream_use d ON d.act_id = a.act_id
   WHERE a.signal_id = 'output_used'
     AND d.used AND d.first_use_at IS NOT NULL
     AND d.first_use_at > %(lo)s AND d.first_use_at <= %(as_of)s
     AND d.first_use_at >= coalesce(a.opened_at, a.created_at)
)
SELECT actor, reader AS citing_organ, path, count(*) AS n
  FROM cites
 GROUP BY 1, 2, 3
"""

USE_DROP_CLOSES_SQL = f"""
WITH kinds AS (
  SELECT * FROM unnest(%(kind_actors)s::text[], %(kinds)s::text[]) AS t(actor, kind)
), org AS (
  SELECT * FROM unnest(%(actors)s::text[], %(organs)s::text[]) AS t(actor, organ)
), uses AS (
  SELECT a.actor, a.act_id, a.closed_at, a.outcome_value, a.outcome_note, eu.citing_organ
    FROM grammar_acts a
    LEFT JOIN kinds k ON k.actor = a.actor
    LEFT JOIN temporal_self_event e
      ON a.correlation_id IS NOT NULL AND e.correlation_id = a.correlation_id AND e.source_kind = k.kind
    LEFT JOIN experience_use eu ON eu.event_id = e.event_id
     AND {_NOT_SEED}
     AND eu.cited_at >= coalesce(a.opened_at, a.created_at)
     AND eu.citing_organ IS DISTINCT FROM (SELECT o.organ FROM org o WHERE o.actor = a.actor LIMIT 1)
   WHERE a.signal_id = 'output_used'
     AND a.closed_at IS NOT NULL
     AND a.closed_at > %(lo)s AND a.closed_at <= %(as_of)s
     AND {USE_CLOSE_SQL}
  UNION ALL
  SELECT a.actor, a.act_id, a.closed_at, a.outcome_value, a.outcome_note,
         coalesce(nullif(d.site, ''), 'downstream') AS citing_organ
    FROM grammar_acts a
    JOIN act_downstream_use d ON d.act_id = a.act_id
   WHERE a.signal_id = 'output_used'
     AND a.closed_at IS NOT NULL
     AND a.closed_at > %(lo)s AND a.closed_at <= %(as_of)s
     AND {USE_CLOSE_SQL}
     AND d.used AND d.first_use_at IS NOT NULL
     AND d.first_use_at >= coalesce(a.opened_at, a.created_at)
)
SELECT actor, act_id, closed_at, outcome_value, outcome_note, citing_organ FROM uses
"""


def citing_sql_params(registry: Any, *, lo: Any, as_of: Any) -> dict[str, Any]:
    """Bind the grader's actor/kind arrays for CITING_BY_ACTOR_SQL and USE_DROP_CLOSES_SQL."""
    from orion.grammar.output_used_families import act_output_kinds

    kinds = act_output_kinds(getattr(registry, "raw", {}) or {}, getattr(registry, "organ_of", {}) or {})
    return {**kinds.params(), "lo": lo, "as_of": as_of}

GOAL_EPISODE_SQL = """
SELECT episode_id, field_target_id, first_ts, last_ts, verdict, verdict_at
  FROM field_goal_episode
 ORDER BY coalesce(verdict_at, last_ts, first_ts) DESC NULLS LAST
 LIMIT 1
"""

TRACK_EVENTS_SQL = """
SELECT event_id, source_kind, payload_json, occurred_at
  FROM temporal_self_event
 WHERE source_kind IN ('action_outcome', 'goal_episode')
   AND occurred_at > %(lo)s AND occurred_at <= %(as_of)s
 ORDER BY occurred_at DESC
 LIMIT 40
"""

TOP_SURPRISE_ACTION_OUTCOME_SQL = f"""
SELECT e.event_id, e.label, e.surprise_nats, e.payload_json, e.verdict, e.occurred_at
  FROM temporal_self_event e
  JOIN grammar_acts a ON a.act_id = e.payload_json->>'act_id'
 WHERE e.source_kind = 'action_outcome'
   AND e.occurred_at >= %(lo)s AND e.occurred_at < %(hi)s
   AND e.surprise_nats IS NOT NULL
   AND e.surprise_nats >= ln(10)
   AND e.surprise_nats < 'Infinity'::double precision
   AND coalesce(e.payload_json->>'signal_id', '') = 'output_used'
   AND {USE_CLOSE_SQL}
 ORDER BY e.surprise_nats DESC, e.occurred_at DESC, e.event_id
 LIMIT 1
"""


def _faculty_rate_is_pooled(name: str, actor: str, verb: str) -> bool:
    """True when this faculty key is not split by signal, so P(hit) mixes every bet the actor makes."""
    from orion.self_monitor.adapters import SIGNAL_FACULTY_NAMES

    suffixes = {suffix for (a, v, _), suffix in SIGNAL_FACULTY_NAMES.items() if a == actor and v == verb}
    return not any(str(name).endswith("." + suffix) for suffix in suffixes)


def parse_act_faculty(name: str) -> tuple[str, str]:
    """``act.<actor>.<verb>[.<name>]`` -> (actor, verb). Actor may contain dots."""
    raw = str(name or "")
    if not raw.startswith("act."):
        return raw, ""
    parts = raw.split(".")
    for i, part in enumerate(parts[1:], start=1):
        if part in ACT_VERBS:
            actor = ".".join(parts[1:i])
            return actor or part, part
    return ".".join(parts[1:]), ""


def families_from_faculties(faculties: Mapping[str, Any],
                            readers_by_actor: Mapping[str, Mapping[str, int]],
                            *, limit: int = 6,
                            prefer_actors: Optional[Sequence[str]] = None) -> list[dict[str, Any]]:
    """FacultyRecordV1 P(hit) plus readers, one row per act faculty. Switched output_used actors first."""
    prefer = set(prefer_actors or ())
    rows: list[dict[str, Any]] = []
    for name, rec in (faculties or {}).items():
        if not str(name).startswith("act."):
            continue
        actor, verb = parse_act_faculty(str(name))
        if not actor:
            continue
        p = getattr(rec, "reliability", None)
        n = getattr(rec, "n_graded", None)
        if isinstance(rec, Mapping):
            p = rec.get("reliability", rec.get("p_hit"))
            n = rec.get("n_graded", rec.get("n"))
        if p is None or n is None:
            continue
        # Only output_used acts have their readers counted, so another actor would always read "no reader named".
        if prefer and actor not in prefer and not readers_by_actor.get(actor):
            continue
        rows.append({
            "actor": actor,
            "verb": verb,
            "p_hit": float(p),
            "n": int(n),
            "readers": dict(readers_by_actor.get(actor) or {}),
            "pooled": _faculty_rate_is_pooled(str(name), actor, verb),
        })
    rows.sort(key=lambda r: (0 if r["actor"] in prefer else 1, -int(r["n"]), str(r["actor"]), str(r["verb"])))
    return rows[:limit]


def readers_by_actor(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        actor = str(r.get("actor") or "")
        organ = str(r.get("citing_organ") or "")
        n = int(r.get("n") or 0)
        if not actor or not organ or n <= 0:
            continue
        bucket = out.setdefault(actor, {})
        bucket[organ] = bucket.get(organ, 0) + n
    return out


def citing_organs_by_actor(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Citing-organ counts for danger 3. Downstream sites are uses, not organs."""
    return readers_by_actor([r for r in rows if str(r.get("path") or "experience") != "downstream"])


def citing_for_actor(by_actor: Mapping[str, Mapping[str, int]], actor: str) -> dict[str, int]:
    return {str(k): int(v) for k, v in (by_actor.get(actor) or {}).items() if int(v or 0) > 0}


def goal_from_row(row: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    if not row:
        return None
    target = str(row.get("field_target_id") or row.get("target") or "a goal")
    first, last = row.get("first_ts"), row.get("last_ts")
    hours = None
    try:
        if first is not None and last is not None:
            hours = max(0.0, (last - first).total_seconds() / 3600.0)
    except Exception:  # noqa: BLE001 -- a bad timestamp leaves hours unread
        hours = None
    verdict = row.get("verdict")
    return {
        "target": target,
        "hours": hours,
        "verdict": verdict,
        "open": verdict in (None, ""),
    }


def use_drop_rows_from_closes(rows: Sequence[Mapping[str, Any]], *,
                              as_of: Any,
                              citing: Mapping[str, Mapping[str, int]]) -> list[dict[str, Any]]:
    """Week-over-week used-rate rows, one per actor, from grammar_acts closes plus readers."""
    from datetime import datetime, timedelta, timezone

    def _utc(v: Any) -> Optional[datetime]:
        if isinstance(v, datetime):
            return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
        return None

    from orion.grammar.promise_acts import is_void_note

    now = _utc(as_of) or datetime.now(timezone.utc)
    week = timedelta(days=7)
    by: dict[str, dict[str, Any]] = {}
    seen_act: set[tuple[str, str, str]] = set()
    for r in rows:
        actor = str(r.get("actor") or "")
        act_id = str(r.get("act_id") or "")
        closed = _utc(r.get("closed_at"))
        if not actor or closed is None:
            continue
        if is_void_note(r.get("outcome_note")):
            continue
        bucket = by.setdefault(actor, {
            "actor": actor,
            "this_week": {"n": 0, "used": 0, "by_reader": {}, "used_acts": []},
            "last_week": {"n": 0, "used": 0, "by_reader": {}, "used_acts": []},
            "citing": dict(citing.get(actor) or {}),
            "_acts_now": set(),
            "_acts_then": set(),
            "_readers_now": {},
            "_readers_then": {},
        })
        used = float(r.get("outcome_value") or 0.0) >= 0.5
        if closed > now - week:
            key = "this_week"
            acts = bucket["_acts_now"]
            readers_of = bucket["_readers_now"]
        elif closed > now - 2 * week:
            key = "last_week"
            acts = bucket["_acts_then"]
            readers_of = bucket["_readers_then"]
        else:
            continue
        if act_id not in acts:
            acts.add(act_id)
            bucket[key]["n"] += 1
            if used:
                bucket[key]["used"] += 1
                readers_of[act_id] = []
        organ = str(r.get("citing_organ") or "")
        if organ and used:
            mark = (actor, act_id, organ)
            if mark not in seen_act:
                seen_act.add(mark)
                br = bucket[key]["by_reader"]
                br[organ] = br.get(organ, 0) + 1
                readers_of.setdefault(act_id, []).append(organ)
    out = []
    for bucket in by.values():
        bucket["this_week"]["used_acts"] = list(bucket.pop("_readers_now").values())
        bucket["last_week"]["used_acts"] = list(bucket.pop("_readers_then").values())
        bucket.pop("_acts_now", None)
        bucket.pop("_acts_then", None)
        out.append(bucket)
    return out


def denver_day_bounds(now: Any) -> tuple[Any, Any]:
    from datetime import datetime, time as dtime, timedelta, timezone
    from zoneinfo import ZoneInfo

    zone = ZoneInfo("America/Denver")
    if isinstance(now, datetime):
        local = now.astimezone(zone) if now.tzinfo else now.replace(tzinfo=timezone.utc).astimezone(zone)
    else:
        local = datetime.now(zone)
    start = datetime.combine(local.date(), dtime(0), tzinfo=zone)
    end = start + timedelta(days=1)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)
