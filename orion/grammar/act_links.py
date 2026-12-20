"""Act-to-act causal and citation links (December 2 design, Layer A4 / R13).

Stores typed links between acts in ``act_links`` (90+ day retention):
  * ``caused``: parent act -> closed child act with ``parent_act_id`` set across two distinct
    organs (resolved via ``actor_to_organ`` against ``config/integration/organs.yaml``).
    Cross-organ handoffs on a shared work item (such as ``prime`` -> ``curiosity.replica.answer``
    both operating on ``curiosity_focus:<uuid>``) remain ``caused``; same-organ bookkeeping
    pairs (such as ``hub.chat_reply`` -> ``hub.promise`` inside ``chat``) are gated out by the
    organ check.
    Per R13, a funded/opened act that never closed writes NO edge. An emitted ``caused`` edge
    counts toward episode size; it counts toward depth / band-reached only once taken up by a
    later act or cite from another organ.
  * ``caused_candidate``: same-organ parent->child links (e.g. ``hub.chat_reply -> hub.promise``,
    ``prime -> prime``, ``orion.look -> orion.look_check``) or links where either endpoint's
    organ is unknown.
  * ``cites``: citing act -> cited act derived from ``experience_use``, accepting only real
    ``grammar_acts.act_id`` identifiers (``^act_[0-9a-f]{8,}$``).

All SQL uses plain SQLAlchemy ``text()`` with caller-owned connection/transaction, matching
``orion/grammar/act_ledger.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import text

from orion.integration.organs import load_organs
from orion.temporal_self.now import CODE_CITED_ORGANS

ActLinkKind = Literal["caused", "cites", "caused_candidate"]
ACT_LINK_KINDS: frozenset[str] = frozenset({"caused", "cites", "caused_candidate"})

# Layer A4 spec: act_links kept 90 days or more.
ACT_LINKS_RETENTION_DAYS = 90
EVIDENCE_REF_MAX = 600
WRITTEN_BY_MAX = 120

# Real grammar_acts.act_id shape (100% of live rows match ^act_[0-9a-f]{8,}$; mirrors orion/refs.py).
ACT_ID_RE = re.compile(r"^act_[0-9a-f]{8,}$")

# Experience-ref prefixes whose suffix MAY be a grammar_acts.act_id (validated against ACT_ID_RE).
ACT_ID_REF_PREFIXES: tuple[str, ...] = (
    "act:",
    "reading_turn:",
    "prime_thought:",
    "replica_thought:",
    "intention_close:",
)

# Blind-gate predicates mirroring scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql
# and scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql (issue #4858 / #5567).
BLIND_GATE_REPLICA_PLAN_PREFIX = "curiosity_replica_plan:"
BLIND_GATE_EVIDENCE_ARM_WORD_RE = re.compile(
    r"\b(?:treated|control|holdback|replica_order)\b|\barm\s*[=:]",
    re.IGNORECASE,
)

# Live grammar_acts.actor values not listed verbatim under config/integration/organs.yaml families.
ACTOR_ORGAN_OVERRIDES: dict[str, str] = {
    "hub.promise": "chat",
    "curiosity.replica.answer": "curiosity",
    "orion-body-runtime": "physical_body",
}


def is_valid_act_id(value: Any) -> bool:
    """True iff ``value`` matches a real ``grammar_acts.act_id`` identifier (``act_<hex>``)."""
    return bool(ACT_ID_RE.fullmatch(str(value or "").strip()))


@lru_cache(maxsize=1)
def default_actor_organ_map() -> Mapping[str, str]:
    """Build ``actor -> organ`` map from ``config/integration/organs.yaml`` plus live actor overrides."""
    reg = load_organs()
    mapping: dict[str, str] = {}
    for organ, spec in sorted((reg.raw or {}).items()):
        organ_name = str(organ).strip()
        if not organ_name:
            continue
        mapping[organ_name] = organ_name
        for family in (spec or {}).get("families") or []:
            fam = str(family).strip()
            if fam:
                mapping[fam] = organ_name
    for actor, organ in ACTOR_ORGAN_OVERRIDES.items():
        mapping[actor] = organ
    return mapping


def actor_to_organ(
    actor: Any,
    *,
    actor_organ_map: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Resolve a ``grammar_acts.actor`` action name to its canonical organ in ``organs.yaml``.

    Tries exact match first, then longest dot-separated prefix match (so sub-actors like
    ``curiosity.replica.answer`` resolve to ``curiosity`` even without an override). Returns
    ``None`` when an actor cannot be mapped (fail closed — never guesses an organ).
    """
    raw = str(actor or "").strip()
    if not raw:
        return None
    mapping = default_actor_organ_map() if actor_organ_map is None else actor_organ_map
    if raw in mapping:
        return mapping[raw]
    parts = raw.split(".")
    for n in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:n])
        if prefix in mapping:
            return mapping[prefix]
    return None


def _aware_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _parse_dt(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return _aware_utc(value)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            return _aware_utc(datetime.fromisoformat(raw.replace("Z", "+00:00")))
        except ValueError:
            return None
    return None


class ActLinkV1(BaseModel):
    """Typed contract for one row in ``act_links``."""

    model_config = ConfigDict(extra="forbid")

    from_act_id: str = Field(min_length=1, max_length=200)
    to_act_id: str = Field(min_length=1, max_length=200)
    kind: ActLinkKind
    evidence_ref: str = Field(min_length=1, max_length=EVIDENCE_REF_MAX)
    written_by: str = Field(min_length=1, max_length=WRITTEN_BY_MAX)
    observed_at: datetime

    @field_validator("from_act_id", "to_act_id", "evidence_ref", "written_by", mode="before")
    @classmethod
    def _strip_text(cls, v: Any) -> str:
        return str(v or "").strip()

    @field_validator("observed_at")
    @classmethod
    def _norm_utc(cls, v: datetime) -> datetime:
        return _aware_utc(v)

    @model_validator(mode="after")
    def _no_self_loop(self) -> "ActLinkV1":
        if self.from_act_id == self.to_act_id:
            raise ValueError(f"act link cannot be a self-loop ({self.from_act_id!r})")
        return self


_UPSERT_ACT_LINK_SQL = text(
    """
    INSERT INTO act_links (
        from_act_id, to_act_id, kind, evidence_ref, written_by, observed_at
    ) VALUES (
        :from_act_id, :to_act_id, :kind, :evidence_ref, :written_by, :observed_at
    )
    ON CONFLICT (from_act_id, to_act_id, kind, evidence_ref) DO NOTHING
    """
)

_QUERY_ACT_LINKS_SQL = text(
    """
    SELECT from_act_id, to_act_id, kind, evidence_ref, written_by, observed_at
      FROM act_links
     WHERE (:from_act_id IS NULL OR from_act_id = :from_act_id)
       AND (:to_act_id IS NULL OR to_act_id = :to_act_id)
       AND (:kind IS NULL OR kind = :kind)
       AND (:since IS NULL OR observed_at >= :since)
       AND (:until IS NULL OR observed_at <= :until)
     ORDER BY observed_at DESC
     LIMIT :limit
    """
)

_PRUNE_ACT_LINKS_SQL = text(
    """
    DELETE FROM act_links
     WHERE observed_at < :cutoff
    """
)

# Psycopg async SQL equivalents (Postgres-only, schema-qualified to public.act_links so a
# search_path change can never redirect the writer onto orion_scope.act_links).
UPSERT_ACT_LINK_PG_SQL = """
INSERT INTO public.act_links (
    from_act_id, to_act_id, kind, evidence_ref, written_by, observed_at
) VALUES (
    %(from_act_id)s, %(to_act_id)s, %(kind)s, %(evidence_ref)s, %(written_by)s, %(observed_at)s
)
ON CONFLICT (from_act_id, to_act_id, kind, evidence_ref) DO NOTHING
"""

PRUNE_ACT_LINKS_PG_SQL = """
DELETE FROM public.act_links
 WHERE observed_at < %(cutoff)s
"""

# Aggregate blind-gate drop counts over public.act_links + public.grammar_acts (issue #5567).
# Mirrors orion_scope.act_links and orion_scope.grammar_acts 1-for-1 without requiring USAGE on
# orion_scope. Returns aggregate integer counts ONLY — never hidden act IDs or arm words.
BLIND_GATE_DROP_COUNTS_SQL = """
WITH evaluated AS (
    SELECT
        (g_from.act_id IS NULL OR g_to.act_id IS NULL) AS missing_endpoint,
        (
            g_from.act_id IS NOT NULL
            AND coalesce(g_from.object_ref, '') LIKE 'curiosity_replica_plan:' || chr(37)
        ) AS from_hidden,
        (
            g_to.act_id IS NOT NULL
            AND coalesce(g_to.object_ref, '') LIKE 'curiosity_replica_plan:' || chr(37)
        ) AS to_hidden,
        (
            coalesce(l.evidence_ref, '') LIKE 'curiosity_replica_plan:' || chr(37)
            OR coalesce(l.evidence_ref, '') ~* '\\ytreated\\y|\\ycontrol\\y|\\yholdback\\y|\\yreplica_order\\y|\\yarm[[:space:]]*[=:]'
        ) AS evidence_arm
    FROM public.act_links l
    LEFT JOIN public.grammar_acts g_from ON g_from.act_id = l.from_act_id
    LEFT JOIN public.grammar_acts g_to ON g_to.act_id = l.to_act_id
)
SELECT
    count(*)::int AS public_count,
    count(*) FILTER (
        WHERE NOT missing_endpoint AND NOT from_hidden AND NOT to_hidden AND NOT evidence_arm
    )::int AS view_visible_count,
    count(*) FILTER (WHERE from_hidden)::int AS from_hidden_in_grammar_acts,
    count(*) FILTER (WHERE to_hidden)::int AS to_hidden_in_grammar_acts,
    count(*) FILTER (WHERE evidence_arm)::int AS evidence_ref_arm_word,
    count(*) FILTER (WHERE missing_endpoint)::int AS missing_endpoint_in_grammar_acts
FROM evaluated
"""


@dataclass(frozen=True)
class BlindGateDropCounts:
    """Aggregate blind-gate drop counts for ``act_links`` vs ``orion_scope.act_links`` (issue #5567).

    Carries integer counts ONLY — never hidden act IDs, evidence_ref strings, or arm words.
    """

    public_count: int
    view_visible_count: int
    from_hidden_in_grammar_acts: int
    to_hidden_in_grammar_acts: int
    evidence_ref_arm_word: int
    missing_endpoint_in_grammar_acts: int

    @property
    def total(self) -> int:
        return max(0, self.public_count - self.view_visible_count)

    def as_log_dict(self) -> dict[str, int]:
        return {
            "total": self.total,
            "public_count": self.public_count,
            "view_visible_count": self.view_visible_count,
            "from_hidden_in_grammar_acts": self.from_hidden_in_grammar_acts,
            "to_hidden_in_grammar_acts": self.to_hidden_in_grammar_acts,
            "evidence_ref_arm_word": self.evidence_ref_arm_word,
            "missing_endpoint_in_grammar_acts": self.missing_endpoint_in_grammar_acts,
        }


def _is_hidden_grammar_act(object_ref: Any) -> bool:
    return str(object_ref or "").startswith(BLIND_GATE_REPLICA_PLAN_PREFIX)


def _has_blind_gate_evidence_arm_word(evidence_ref: Any) -> bool:
    text_val = str(evidence_ref or "")
    return text_val.startswith(BLIND_GATE_REPLICA_PLAN_PREFIX) or bool(
        BLIND_GATE_EVIDENCE_ARM_WORD_RE.search(text_val)
    )


def compute_blind_gate_drop_counts(
    act_link_rows: Iterable[Mapping[str, Any]],
    grammar_act_rows: Iterable[Mapping[str, Any]],
) -> BlindGateDropCounts:
    """Pure Python equivalent of ``BLIND_GATE_DROP_COUNTS_SQL`` matching ``orion_scope.act_links``.

    Counts aggregate drops only — never stores or returns hidden act IDs or arm words.
    """
    acts_by_id: dict[str, Optional[str]] = {}
    for row in grammar_act_rows:
        aid = str(row.get("act_id") or "").strip()
        if aid:
            acts_by_id[aid] = None if row.get("object_ref") is None else str(row.get("object_ref"))

    public_count = 0
    view_visible_count = 0
    from_hidden = 0
    to_hidden = 0
    evidence_arm = 0
    missing_endpoint = 0

    for link in act_link_rows:
        public_count += 1
        from_id = str(link.get("from_act_id") or "").strip()
        to_id = str(link.get("to_act_id") or "").strip()
        ev_ref = link.get("evidence_ref")

        from_present = from_id in acts_by_id
        to_present = to_id in acts_by_id
        is_missing = not (from_present and to_present)
        is_from_hidden = from_present and _is_hidden_grammar_act(acts_by_id[from_id])
        is_to_hidden = to_present and _is_hidden_grammar_act(acts_by_id[to_id])
        is_evidence_arm = _has_blind_gate_evidence_arm_word(ev_ref)

        if is_missing:
            missing_endpoint += 1
        if is_from_hidden:
            from_hidden += 1
        if is_to_hidden:
            to_hidden += 1
        if is_evidence_arm:
            evidence_arm += 1
        if not (is_missing or is_from_hidden or is_to_hidden or is_evidence_arm):
            view_visible_count += 1

    return BlindGateDropCounts(
        public_count=public_count,
        view_visible_count=view_visible_count,
        from_hidden_in_grammar_acts=from_hidden,
        to_hidden_in_grammar_acts=to_hidden,
        evidence_ref_arm_word=evidence_arm,
        missing_endpoint_in_grammar_acts=missing_endpoint,
    )


async def async_upsert_act_links(conn: Any, links: Iterable[ActLinkV1]) -> int:
    """Async psycopg companion to ``upsert_act_links``. Returns number of newly inserted rows."""
    inserted = 0
    for link in links:
        cur = await conn.execute(
            UPSERT_ACT_LINK_PG_SQL,
            {
                "from_act_id": link.from_act_id,
                "to_act_id": link.to_act_id,
                "kind": link.kind,
                "evidence_ref": link.evidence_ref,
                "written_by": link.written_by,
                "observed_at": link.observed_at,
            },
        )
        rc = getattr(cur, "rowcount", 0)
        if isinstance(rc, int) and rc > 0:
            inserted += rc
    return inserted


async def async_prune_act_links(
    conn: Any,
    *,
    now: Optional[datetime] = None,
    retention_days: int = ACT_LINKS_RETENTION_DAYS,
) -> int:
    """Async psycopg companion to ``prune_act_links`` enforcing >= 90 day retention."""
    anchor = datetime.now(timezone.utc) if now is None else now
    cutoff = retention_cutoff(anchor, retention_days=retention_days)
    cur = await conn.execute(PRUNE_ACT_LINKS_PG_SQL, {"cutoff": cutoff})
    rc = getattr(cur, "rowcount", 0)
    return rc if isinstance(rc, int) and rc > 0 else 0


def upsert_act_links(conn: Any, links: Iterable[ActLinkV1]) -> int:
    """Idempotently insert ``act_links`` rows. Returns number of newly inserted rows."""
    inserted = 0
    for link in links:
        res = conn.execute(
            _UPSERT_ACT_LINK_SQL,
            {
                "from_act_id": link.from_act_id,
                "to_act_id": link.to_act_id,
                "kind": link.kind,
                "evidence_ref": link.evidence_ref,
                "written_by": link.written_by,
                "observed_at": link.observed_at,
            },
        )
        rc = getattr(res, "rowcount", 0)
        if isinstance(rc, int) and rc > 0:
            inserted += rc
    return inserted


def query_act_links(
    conn: Any,
    *,
    from_act_id: Optional[str] = None,
    to_act_id: Optional[str] = None,
    kind: Optional[ActLinkKind] = None,
    since: Optional[datetime] = None,
    until: Optional[datetime] = None,
    limit: int = 500,
) -> list[ActLinkV1]:
    """Read ``act_links`` rows matching the optional filters, newest first."""
    if kind is not None and kind not in ACT_LINK_KINDS:
        raise ValueError(f"invalid act link kind {kind!r}")
    if limit <= 0:
        raise ValueError("limit must be positive")
    rows = conn.execute(
        _QUERY_ACT_LINKS_SQL,
        {
            "from_act_id": from_act_id,
            "to_act_id": to_act_id,
            "kind": kind,
            "since": _aware_utc(since) if since is not None else None,
            "until": _aware_utc(until) if until is not None else None,
            "limit": int(limit),
        },
    ).mappings().all()
    return [
        ActLinkV1(
            from_act_id=r["from_act_id"],
            to_act_id=r["to_act_id"],
            kind=r["kind"],
            evidence_ref=r["evidence_ref"],
            written_by=r["written_by"],
            observed_at=r["observed_at"],
        )
        for r in rows
    ]


def retention_cutoff(now: datetime, *, retention_days: int = ACT_LINKS_RETENTION_DAYS) -> datetime:
    """Compute the deletion cutoff, enforcing Layer A4's >= 90 day retention floor."""
    if retention_days < ACT_LINKS_RETENTION_DAYS:
        raise ValueError(
            f"act_links retention must be >= {ACT_LINKS_RETENTION_DAYS} days (got {retention_days})"
        )
    return _aware_utc(now) - timedelta(days=int(retention_days))


def prune_act_links(
    conn: Any,
    *,
    now: Optional[datetime] = None,
    retention_days: int = ACT_LINKS_RETENTION_DAYS,
) -> int:
    """Delete ``act_links`` rows older than ``retention_days`` (>= 90 days). Returns rows deleted."""
    anchor = datetime.now(timezone.utc) if now is None else now
    cutoff = retention_cutoff(anchor, retention_days=retention_days)
    res = conn.execute(_PRUNE_ACT_LINKS_SQL, {"cutoff": cutoff})
    rc = getattr(res, "rowcount", 0)
    return rc if isinstance(rc, int) and rc > 0 else 0


def _extract_act_id(ref: Any, event_to_act_id: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Extract and validate a real ``grammar_acts.act_id`` (``act_<hex>``) from a ref or lookup map.

    Rejects non-act identifiers (such as raw ``temporal_self_event`` IDs, seed IDs, or replica plan
    slugs) so non-``grammar_acts`` endpoints cannot enter ``act_links``.
    """
    raw = str(ref or "").strip()
    if not raw or "|" in raw:
        return None
    if raw.startswith("experience:"):
        raw = raw[len("experience:") :]
    if event_to_act_id and raw in event_to_act_id:
        mapped = str(event_to_act_id[raw] or "").strip()
        return mapped if is_valid_act_id(mapped) else None
    for prefix in ACT_ID_REF_PREFIXES:
        if raw.startswith(prefix):
            ident = raw[len(prefix) :].strip()
            return ident if is_valid_act_id(ident) else None
    if is_valid_act_id(raw):
        return raw
    return None


def build_ref_to_act_id_map(
    act_rows: Iterable[Mapping[str, Any]],
    temporal_self_events: Iterable[Mapping[str, Any]] = (),
) -> dict[str, str]:
    """Build a collision-safe ``ref -> grammar_acts.act_id`` map for ``derive_cites_links``.

    Resolves:
      * ``grammar_acts.act_id`` (bare and ``act:<act_id>``),
      * ``grammar_acts.open_event_id`` and ``close_event_id``,
      * ``grammar_acts.object_ref`` and ``correlation_id`` (plus ``correlation:<id>``),
      * ``temporal_self_event`` rows with ``source_table == 'grammar_acts'`` (``event_id``,
        ``source_ref``, and non-code ``related_refs`` such as ``prime_thought:<short>``).

    Fail-closed on ambiguity: any non-direct key shared by two distinct ``act_id`` rows (for
    example ``object_ref='juniper'`` or a shared ``curiosity_focus:<uuid>``) is dropped so
    ``cites`` links never guess an arbitrary act.
    """
    direct: dict[str, str] = {}
    candidates: dict[str, str] = {}
    ambiguous: set[str] = set()

    def _add_candidate(key: Any, aid: str) -> None:
        k = str(key or "").strip()
        if not k or "|" in k or k in ambiguous:
            return
        if k.startswith("experience:"):
            k = k[len("experience:") :]
        if not k or k in ambiguous:
            return
        prev = candidates.get(k)
        if prev is None:
            candidates[k] = aid
        elif prev != aid:
            ambiguous.add(k)
            candidates.pop(k, None)

    for row in act_rows:
        aid = str(row.get("act_id") or "").strip()
        if not is_valid_act_id(aid):
            continue
        direct[aid] = aid
        direct[f"act:{aid}"] = aid
        for col in ("open_event_id", "close_event_id", "object_ref"):
            _add_candidate(row.get(col), aid)
        corr = str(row.get("correlation_id") or "").strip()
        if corr:
            _add_candidate(corr, aid)
            _add_candidate(f"correlation:{corr}", aid)

    for ev in temporal_self_events:
        if str(ev.get("source_table") or "").strip() != "grammar_acts":
            continue
        aid = str(ev.get("source_ref") or "").strip()
        if not is_valid_act_id(aid):
            continue
        direct[aid] = aid
        direct[f"act:{aid}"] = aid
        _add_candidate(ev.get("event_id"), aid)
        for rel in ev.get("related_refs") or ():
            _add_candidate(rel, aid)

    resolved = dict(candidates)
    resolved.update(direct)
    return resolved


def find_taken_up_act_ids(
    act_rows: Sequence[Mapping[str, Any]],
    cites_links: Sequence[ActLinkV1] = (),
    *,
    act_actors: Optional[Mapping[str, str]] = None,
    actor_organ_map: Optional[Mapping[str, str]] = None,
) -> frozenset[str]:
    """Return act_ids that were taken up by a later act or cite from another ORGAN (R13).

    Compares canonical organs via ``actor_to_organ`` (not raw actor strings, so e.g.
    ``hub.chat_reply -> hub.promise`` inside ``chat`` does NOT count as cross-organ uptake).

    An act ``A`` (by organ ``X``) is taken up when:
      1. A later closed non-expired act ``B`` (by known organ ``Y != X``) has ``parent_act_id == A``, OR
      2. A ``cites`` link has ``to_act_id == A`` from an act ``C`` whose known organ ``Y != X``.
    """
    actors: dict[str, str] = dict(act_actors or {})
    anchor_times: dict[str, datetime] = {}
    for row in act_rows:
        aid = str(row.get("act_id") or "").strip()
        if not aid:
            continue
        actor = str(row.get("actor") or "").strip()
        if actor:
            actors[aid] = actor
        opened = _parse_dt(row.get("opened_at"))
        closed = _parse_dt(row.get("closed_at"))
        if opened is not None:
            anchor_times[aid] = opened
        elif closed is not None:
            anchor_times[aid] = closed

    taken_up: set[str] = set()
    for row in act_rows:
        child_id = str(row.get("act_id") or "").strip()
        parent_id = str(row.get("parent_act_id") or "").strip()
        closed = _parse_dt(row.get("closed_at"))
        source = str(row.get("outcome_source") or "").strip()
        if not child_id or not parent_id or child_id == parent_id:
            continue
        if closed is None or source == "expired":
            continue
        parent_organ = actor_to_organ(actors.get(parent_id), actor_organ_map=actor_organ_map)
        child_organ = actor_to_organ(actors.get(child_id), actor_organ_map=actor_organ_map)
        if parent_organ and child_organ and parent_organ != child_organ:
            parent_anchor = anchor_times.get(parent_id)
            if parent_anchor is None or closed >= parent_anchor:
                taken_up.add(parent_id)

    for link in cites_links:
        if link.kind != "cites":
            continue
        from_organ = actor_to_organ(actors.get(link.from_act_id), actor_organ_map=actor_organ_map)
        to_organ = actor_to_organ(actors.get(link.to_act_id), actor_organ_map=actor_organ_map)
        if from_organ and to_organ and from_organ != to_organ:
            to_anchor = anchor_times.get(link.to_act_id)
            if to_anchor is None or link.observed_at >= to_anchor:
                taken_up.add(link.to_act_id)

    return frozenset(taken_up)


def derive_caused_links(
    act_rows: Iterable[Mapping[str, Any]],
    *,
    written_by: str = "act_links.parent_act",
    taken_up_only: bool = False,
    taken_up_act_ids: Optional[frozenset[str]] = None,
    act_actors: Optional[Mapping[str, str]] = None,
    actor_organ_map: Optional[Mapping[str, str]] = None,
) -> list[ActLinkV1]:
    """Derive ``caused`` and ``caused_candidate`` links from ``grammar_acts`` rows (R13).

    Rules enforced:
      * Funded / opened acts with ``closed_at is None`` write NO edge (R13).
      * Clock-expired acts (``outcome_source == "expired"``) write NO edge (never completed).
      * Self-links (``parent_act_id == act_id``) are skipped.
      * Emits ``kind="caused"`` ONLY when parent and child resolve to **distinct known organs**
        (via ``actor_to_organ``). Cross-organ handoffs sharing a focus/work ``object_ref`` (such as
        ``prime`` -> ``curiosity.replica.answer`` on ``curiosity_focus:<uuid>``) remain ``caused``.
      * Emits ``kind="caused_candidate"`` for same-organ pairs (e.g. ``hub.chat_reply -> hub.promise``,
        ``prime -> prime``, ``orion.look -> orion.look_check``) or pairs with an unknown organ.
      * When ``taken_up_only=True``, only ``kind == "caused"`` edges whose child ``act_id`` is in
        ``taken_up_act_ids`` are returned (R13 depth / band-reached gate).
    """
    rows = list(act_rows)
    actors: dict[str, str] = dict(act_actors or {})
    for row in rows:
        aid = str(row.get("act_id") or "").strip()
        if not aid:
            continue
        actor = str(row.get("actor") or "").strip()
        if actor:
            actors[aid] = actor

    out: list[ActLinkV1] = []
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        child_id = str(row.get("act_id") or "").strip()
        parent_id = str(row.get("parent_act_id") or "").strip()
        closed_at = _parse_dt(row.get("closed_at"))
        outcome_source = str(row.get("outcome_source") or "").strip()
        if not child_id or not parent_id or child_id == parent_id:
            continue
        if closed_at is None:
            continue
        if outcome_source == "expired":
            continue

        parent_organ = actor_to_organ(actors.get(parent_id), actor_organ_map=actor_organ_map)
        child_organ = actor_to_organ(actors.get(child_id), actor_organ_map=actor_organ_map)
        cross_organ = bool(parent_organ and child_organ and parent_organ != child_organ)

        link_kind: ActLinkKind = "caused" if cross_organ else "caused_candidate"

        if taken_up_only:
            if link_kind != "caused":
                continue
            if taken_up_act_ids is None or child_id not in taken_up_act_ids:
                continue

        evidence_ref = f"grammar_acts:{child_id}"
        key = (parent_id, child_id, evidence_ref)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            ActLinkV1(
                from_act_id=parent_id,
                to_act_id=child_id,
                kind=link_kind,
                evidence_ref=evidence_ref,
                written_by=written_by,
                observed_at=closed_at,
            )
        )
    return out


def derive_cites_links(
    use_rows: Iterable[Mapping[str, Any]],
    *,
    event_to_act_id: Optional[Mapping[str, str]] = None,
    written_by: str = "act_links.experience_use",
    exclude_code_cited_organs: bool = True,
) -> list[ActLinkV1]:
    """Derive ``cites`` links from ``experience_use`` rows whose endpoints resolve to valid act ids.

    Excludes pipe-marked code cites (``|`` in ``citing_ref``), ``CODE_CITED_ORGANS`` by default,
    and any endpoint that does not validate as a real ``grammar_acts.act_id`` (``^act_[0-9a-f]{8,}$``).
    Accepts an optional ``citing_act_id`` field on a row (ignored if ``citing_ref`` carries a pipe
    code-cite mark), falling back to resolving ``citing_ref`` through ``event_to_act_id`` and
    act-id prefixes.
    """
    out: list[ActLinkV1] = []
    seen: set[tuple[str, str, str]] = set()
    for row in use_rows:
        citing_organ = str(row.get("citing_organ") or "").strip()
        if exclude_code_cited_organs and citing_organ in CODE_CITED_ORGANS:
            continue
        citing_ref = str(row.get("citing_ref") or "").strip()
        if "|" in citing_ref:
            continue
        event_id = str(row.get("event_id") or "").strip()
        use_id = str(row.get("use_id") or "").strip()
        cited_at = _parse_dt(row.get("cited_at"))
        if not use_id or cited_at is None:
            continue
        explicit_citing_act = row.get("citing_act_id")
        from_act = (
            _extract_act_id(explicit_citing_act, event_to_act_id)
            if explicit_citing_act
            else None
        ) or _extract_act_id(citing_ref, event_to_act_id)
        to_act = _extract_act_id(event_id, event_to_act_id)
        if not from_act or not to_act or from_act == to_act:
            continue
        evidence_ref = f"experience_use:{use_id}"
        key = (from_act, to_act, evidence_ref)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            ActLinkV1(
                from_act_id=from_act,
                to_act_id=to_act,
                kind="cites",
                evidence_ref=evidence_ref,
                written_by=written_by,
                observed_at=cited_at,
            )
        )
    return out


__all__ = [
    "ACT_ID_RE",
    "ACT_ID_REF_PREFIXES",
    "ACT_LINK_KINDS",
    "ACT_LINKS_RETENTION_DAYS",
    "ACTOR_ORGAN_OVERRIDES",
    "BLIND_GATE_DROP_COUNTS_SQL",
    "BLIND_GATE_EVIDENCE_ARM_WORD_RE",
    "BLIND_GATE_REPLICA_PLAN_PREFIX",
    "ActLinkKind",
    "ActLinkV1",
    "BlindGateDropCounts",
    "PRUNE_ACT_LINKS_PG_SQL",
    "UPSERT_ACT_LINK_PG_SQL",
    "actor_to_organ",
    "async_prune_act_links",
    "async_upsert_act_links",
    "build_ref_to_act_id_map",
    "compute_blind_gate_drop_counts",
    "default_actor_organ_map",
    "derive_caused_links",
    "derive_cites_links",
    "find_taken_up_act_ids",
    "is_valid_act_id",
    "prune_act_links",
    "query_act_links",
    "retention_cutoff",
    "upsert_act_links",
]
