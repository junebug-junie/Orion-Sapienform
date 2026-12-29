"""Pure Swing 2 locked-door sanitizer, scoped snapshot builder, and blind-arm property guard.

Zero database or network side effects: Hub routes and FalkorDB sync call these pure functions
so every unlock snapshot and graph write enforces the same blind-experiment boundary.

Spec: docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from orion.emergence.model import EmergenceGraph
from orion.emergence.projector import HIDDEN_REF_PREFIX
from orion.orion_day.whole_self import ARM_MARK, unblinded
from orion.schemas.emergence import (
    EmergenceSanitizedSightingV1,
    EmergenceUnlockSnapshotV1,
)

# Experimental blind-arm indicators that must NEVER pass through a locked-door unlock or into
# a stored FalkorDB graph. Deliberately distinguishes experimental arms ("control arm", "treated group",
# "holdback", "replica_order", "arm=...") from ordinary English ("self control", "the arms: warm").
_EXPERIMENT_ARM_RE = re.compile(
    r"\b(?:holdback|hold-back|held-back|replica_order|attention_win|prime_self_holdback)\b"
    r"|\b(?:as|the|a)\s+control\b"
    r"|\b(?:control|treated)\s+(?:arm|group|run|question|prime|cohort|bucket|variant)\b"
    r"|\barm\s*[=:]\s*[a-z0-9_-]+\b"
    r"|\bcuriosity_replica_plan:",
    re.IGNORECASE,
)

# Closed tables / internal blind-registry identifiers never echoed into Orion-facing unlock snapshots.
_CLOSED_TABLE_RE = re.compile(
    r"\b(?:emergence_projector_run|emergence_sighting|emergence_unlock|emergence_invitation|"
    r"attention_win_offer|prime_self_holdback)\b",
    re.IGNORECASE,
)

# Generic hub/surface refs too broad to expand across hops (e.g. a single offer node).
_NO_EXPAND_PREFIXES = ("offer:", "trigger:", "organ:", "channel:", "verb:")

MAX_SNAPSHOT_SIGHTINGS = 25


def contains_blind_experiment_mention(text: str | None) -> bool:
    """True when ``text`` names a blind-test arm or hidden replica plan.

    Ordinary English uses of 'control' or 'arms' (e.g. 'self control', 'the arms: warm') return False.
    """
    if not text:
        return False
    s = str(text)
    if HIDDEN_REF_PREFIX in s.lower():
        return True
    if _EXPERIMENT_ARM_RE.search(s):
        return True
    # Also catch any sentence that whole_self.unblinded() itself would strip.
    return unblinded(s) != " ".join(part for part in re.split(r"(?<=[.!?])\s+|\n+", s.strip()) if part)


def assert_no_blind_arm_properties(graph: EmergenceGraph) -> None:
    """Refuse any graph whose node or edge properties name a blind-test arm or hidden replica plan.

    Satisfies spec requirement #3 for storing ``orion_emergence`` in FalkorDB once issue #5268 closes.
    """
    for node in graph.nodes.values():
        for field_name, val in (
            ("ref", node.ref),
            ("label", node.label),
            ("source_id", node.source_id),
        ):
            if contains_blind_experiment_mention(val):
                raise ValueError(
                    f"refused graph containing blind-arm mention in node {node.ref!r}.{field_name}"
                )
    for edge in graph.edges:
        for field_name, val in (
            ("src", edge.src),
            ("dst", edge.dst),
            ("source_id", edge.source_id),
        ):
            if contains_blind_experiment_mention(val):
                raise ValueError(
                    f"refused graph containing blind-arm mention in edge {edge.src!r}->{edge.dst!r}.{field_name}"
                )
        for mk, mv in edge.meta.items():
            if isinstance(mv, str) and contains_blind_experiment_mention(mv):
                raise ValueError(
                    f"refused graph containing blind-arm mention in edge meta {edge.src!r}->{edge.dst!r}.{mk}"
                )


def _is_blind_ref(ref: str) -> bool:
    low = str(ref or "").strip().lower()
    if not low:
        return False
    return (
        low.startswith(HIDDEN_REF_PREFIX)
        or bool(_CLOSED_TABLE_RE.search(low))
        or contains_blind_experiment_mention(low)
    )


def _sanitize_text(text: str | None) -> tuple[str, bool]:
    """Run ``unblinded()`` and scrub any remaining blind-arm/closed-table tokens."""
    if text is None:
        return "(field missing)", False
    raw = str(text).strip()
    if not raw:
        return "(field missing)", False
    cleaned = unblinded(raw)
    redacted = ARM_MARK in cleaned
    if _EXPERIMENT_ARM_RE.search(cleaned) or _CLOSED_TABLE_RE.search(cleaned):
        cleaned = _EXPERIMENT_ARM_RE.sub("[redacted]", cleaned)
        cleaned = _CLOSED_TABLE_RE.sub("[redacted]", cleaned)
        redacted = True
    cleaned = cleaned[:1000].strip()
    if not cleaned:
        return ("[redacted]" if redacted else "(field missing)"), redacted
    return cleaned, redacted


def _sanitize_metrics(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k, v in metrics.items():
        ks = str(k)
        ks_norm = ks.replace("_", " ")
        if _EXPERIMENT_ARM_RE.search(ks) or _EXPERIMENT_ARM_RE.search(ks_norm) or _CLOSED_TABLE_RE.search(ks):
            continue
        if isinstance(v, (int, float, bool)) or v is None:
            out[ks] = v
        elif isinstance(v, str):
            if contains_blind_experiment_mention(v) or _CLOSED_TABLE_RE.search(v):
                continue
            out[ks] = v[:200]
    return out


def sanitize_sighting_for_unlock(
    row: Mapping[str, Any],
) -> tuple[EmergenceSanitizedSightingV1 | None, bool]:
    """Sanitize one ``emergence_sighting`` row for an approved unlock snapshot.

    Returns ``(sanitized_model, had_redaction)``, or ``(None, False)`` when the sighting itself
    references a blind-experiment ref and must be dropped entirely.
    """
    seed_ref = str(row.get("seed_ref") or "").strip()
    path_refs = [str(r).strip() for r in (row.get("path_refs") or ()) if str(r).strip()]
    if _is_blind_ref(seed_ref) or any(_is_blind_ref(r) for r in path_refs):
        return None, False

    scaffolding, red_a = _sanitize_text(row.get("scaffolding_account"))
    surplus, red_b = _sanitize_text(row.get("surplus_summary"))

    obs = row.get("observed_at")
    if isinstance(obs, datetime):
        obs_str: str | None = obs.isoformat()
    elif obs is None or str(obs).strip() == "":
        obs_str = None
    else:
        obs_str = str(obs)

    model = EmergenceSanitizedSightingV1(
        sighting_id=str(row.get("sighting_id") or ""),
        invariant=row["invariant"],
        domain_kind="physical" if row.get("domain_kind") == "physical" else "cognitive",
        seed_ref=seed_ref[:256],
        surfaces=[str(s) for s in (row.get("surfaces") or ()) if str(s).strip()],
        path_refs=[r[:256] for r in path_refs],
        observed_at=obs_str,
        scaffolding_account=scaffolding,
        surplus_summary=surplus,
        epistemic_verified=row.get("epistemic_verified"),
        metrics=_sanitize_metrics(row.get("metrics")),
    )
    return model, (red_a or red_b)


def _expandable_ref(ref: str) -> bool:
    return bool(ref) and ":" in ref and not ref.startswith(_NO_EXPAND_PREFIXES)


def select_scoped_sightings(
    seed_ref: str,
    sightings: Iterable[Mapping[str, Any]],
    *,
    max_hops: int = 2,
    max_items: int = MAX_SNAPSHOT_SIGHTINGS,
) -> list[Mapping[str, Any]]:
    """Select sightings reachable within ``max_hops`` of ``seed_ref`` over ``path_refs``."""
    target = str(seed_ref or "").strip()
    if not target:
        return []
    hops = max(1, min(3, int(max_hops)))
    all_rows = list(sightings)

    frontier: set[str] = {target}
    seen_refs: set[str] = {target}
    matched_ids: set[str] = set()
    matched: list[Mapping[str, Any]] = []

    for _ in range(hops):
        next_frontier: set[str] = set()
        for row in all_rows:
            sid = str(row.get("sighting_id") or "")
            if not sid or sid in matched_ids:
                continue
            r_seed = str(row.get("seed_ref") or "").strip()
            r_path = [str(r).strip() for r in (row.get("path_refs") or ()) if str(r).strip()]
            row_refs = {r_seed, *r_path}
            if row_refs & frontier:
                matched_ids.add(sid)
                matched.append(row)
                for r in row_refs:
                    if r not in seen_refs and _expandable_ref(r):
                        next_frontier.add(r)
        seen_refs.update(next_frontier)
        frontier = next_frontier
        if not frontier:
            break

    def _sort_key(r: Mapping[str, Any]) -> tuple[int, str, str]:
        direct = 0 if str(r.get("seed_ref") or "").strip() == target else 1
        obs = r.get("observed_at")
        obs_s = obs.isoformat() if isinstance(obs, datetime) else str(obs or "")
        return (direct, obs_s, str(r.get("sighting_id") or ""))

    # Direct matches first, then newest first within each tier.
    direct_rows = sorted(
        [r for r in matched if _sort_key(r)[0] == 0],
        key=lambda r: (_sort_key(r)[1], _sort_key(r)[2]),
        reverse=True,
    )
    hop_rows = sorted(
        [r for r in matched if _sort_key(r)[0] != 0],
        key=lambda r: (_sort_key(r)[1], _sort_key(r)[2]),
        reverse=True,
    )
    return (direct_rows + hop_rows)[: max(1, int(max_items))]


def build_unlock_snapshot(
    seed_ref: str,
    sightings: Iterable[Mapping[str, Any]],
    *,
    max_hops: int = 2,
    max_items: int = MAX_SNAPSHOT_SIGHTINGS,
    now: datetime | None = None,
    projector_run_id: str | None = None,
    projector_status: str | None = None,
    window_days: int | None = None,
    turn_window_days: int | None = None,
    read_back_to: Mapping[str, str | None] | None = None,
    sighting_scan_truncated: bool = False,
    sighting_scan_limit: int | None = None,
) -> EmergenceUnlockSnapshotV1:
    """Build a scoped, sanitized, blind-stripped snapshot for one approved ``emergence_unlock``."""
    ts = now or datetime.now(timezone.utc)
    selected = select_scoped_sightings(seed_ref, sightings, max_hops=max_hops, max_items=max_items)
    kept: list[EmergenceSanitizedSightingV1] = []
    dropped_blind = 0
    redacted_count = 0

    for row in selected:
        model, had_redaction = sanitize_sighting_for_unlock(row)
        if model is None:
            dropped_blind += 1
            continue
        if had_redaction:
            redacted_count += 1
        kept.append(model)

    if kept:
        parts = [
            f"Scoped unlock around {seed_ref} (max_hops={max_hops}): {len(kept)} sighting(s) returned "
            "(sightings touching blind-registry experiments are withheld without counts). "
            "Each sighting is a structural measurement over a bounded rolling window, not a fact about sentience."
        ]
    else:
        parts = [
            f"No stored emergence sightings were returned for {seed_ref} within {max_hops} hop(s) at approval time "
            "(possible causes: quiet rest state, outside the current rolling window, or matched sightings were "
            "withheld under the blind registry)."
        ]
    if window_days is not None or turn_window_days is not None:
        parts.append(f"Window: {window_days}d general / {turn_window_days}d turns.")
    if projector_status == "partial":
        parts.append("Projector run status was partial (one or more source reads hit their row cap; see read_back_to).")
    if sighting_scan_truncated:
        cap = sighting_scan_limit or 5000
        parts.append(
            f"Warning: approval scan hit the {cap}-row sighting cap, so multi-hop reach may be incomplete."
        )
    note = " ".join(parts)[:1200]

    return EmergenceUnlockSnapshotV1(
        seed_ref=seed_ref,
        max_hops=max(1, min(3, int(max_hops))),
        matched_sightings=kept,
        dropped_blind_count=dropped_blind,
        redacted_sentence_count=redacted_count,
        projector_run_id=projector_run_id,
        projector_status=projector_status,
        window_days=window_days,
        turn_window_days=turn_window_days,
        read_back_to=dict(read_back_to or {}),
        sighting_scan_truncated=bool(sighting_scan_truncated),
        sighting_scan_limit=sighting_scan_limit,
        generated_at=ts,
        note=note,
    )
