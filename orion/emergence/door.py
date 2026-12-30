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
    r"emergence_moment_hidden|"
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

    run_id_raw = str(row.get("run_id") or "").strip()
    model = EmergenceSanitizedSightingV1(
        sighting_id=str(row.get("sighting_id") or ""),
        run_id=run_id_raw[:80] if run_id_raw else None,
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


def _row_refs(row: Mapping[str, Any]) -> set[str]:
    refs = {str(row.get("seed_ref") or "").strip()}
    refs.update(str(r).strip() for r in (row.get("path_refs") or ()))
    refs.discard("")
    return refs


def is_blind_row(row: Mapping[str, Any]) -> bool:
    return any(_is_blind_ref(r) for r in _row_refs(row))


def _expandable_ref(ref: str) -> bool:
    return bool(ref) and ":" in ref and not ref.startswith(_NO_EXPAND_PREFIXES)


def next_hop_refs(rows: Iterable[Mapping[str, Any]], seen_refs: set[str]) -> set[str]:
    """Refs one hop further out. A blind row is never a bridge: what lies only behind it stays unseen."""
    out: set[str] = set()
    for row in rows:
        if is_blind_row(row):
            continue
        out.update(r for r in _row_refs(row) if r not in seen_refs and _expandable_ref(r))
    return out


def scope_sightings(
    seed_ref: str,
    sightings: Iterable[Mapping[str, Any]],
    *,
    max_hops: int = 2,
) -> tuple[list[tuple[int, Mapping[str, Any]]], int]:
    """Return ``([(hop, row), ...], blind_rows_met)`` around ``seed_ref``, nearest hop first, then newest.

    Hop 1 names the seed itself. Hop 2 and 3 share a ref with a nearer row, ``table:`` refs included, so they
    can belong to another episode. Blind rows are left out BEFORE any cap or count: otherwise a gap between the
    count and the list, or a row with no visible link to the seed, would show that a blind row was there.
    """
    target = str(seed_ref or "").strip()
    if not target:
        return [], 0
    remaining = {str(r.get("sighting_id") or ""): r for r in sightings}
    remaining.pop("", None)
    frontier = {target}
    seen_refs = {target}
    scoped: list[tuple[int, Mapping[str, Any]]] = []
    blind_met = 0

    def _newest(row: Mapping[str, Any]) -> tuple[str, str]:
        obs = row.get("observed_at")
        return (obs.isoformat() if isinstance(obs, datetime) else str(obs or ""), str(row.get("sighting_id")))

    for hop in range(1, max(1, min(3, int(max_hops))) + 1):
        hit = [r for r in remaining.values() if _row_refs(r) & frontier]
        for row in hit:
            del remaining[str(row["sighting_id"])]
        visible = [r for r in hit if not is_blind_row(r)]
        blind_met += len(hit) - len(visible)
        scoped.extend((hop, r) for r in sorted(visible, key=_newest, reverse=True))
        frontier = next_hop_refs(visible, seen_refs)
        seen_refs |= frontier
        if not frontier:
            break
    return scoped, blind_met


_BLANK_TOKENS = frozenset({"(field missing)", "[redacted]", ARM_MARK})


def _is_blanked_text(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped or stripped in _BLANK_TOKENS:
        return True
    residual = stripped.replace("[redacted]", "").replace(ARM_MARK, "").replace("(field missing)", "").strip(" .,:;-")
    return not residual


def _why_partial(problem: Any) -> str:
    """The run's own reason, in the words ``run_problems`` stored: names of surfaces, never a count."""
    text = str(problem or "").strip()
    return (text if len(text) <= 200 else text[:197] + "...") or "its reason was not stored"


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
    projector_problem: str | None = None,
    runs_used: Iterable[Mapping[str, Any]] | None = None,
    sighting_scan_truncated: bool = False,
    seed_scan_truncated: bool = False,
    sighting_scan_limit: int | None = None,
) -> EmergenceUnlockSnapshotV1:
    """Build a scoped, sanitized, blind-stripped snapshot for one approved ``emergence_unlock``."""
    ts = now or datetime.now(timezone.utc)
    scoped, dropped_blind = scope_sightings(seed_ref, sightings, max_hops=max_hops)
    selected = scoped[: max(1, int(max_items))]
    kept: list[EmergenceSanitizedSightingV1] = []
    redacted_sighting_count = 0

    for hop, row in selected:
        model, had_redaction = sanitize_sighting_for_unlock(row)
        if model is None:  # scope_sightings already left blind rows out; same rule, second lock
            continue
        model.hop = hop
        if had_redaction:
            redacted_sighting_count += 1
        kept.append(model)

    direct_count = sum(1 for m in kept if m.hop == 1)
    any_scan_cut = bool(sighting_scan_truncated or seed_scan_truncated)

    sighting_run_ids = sorted({m.run_id for m in kept if m.run_id})
    runs_list = [dict(r) for r in (runs_used or ())]

    # Warnings are built first and never truncated by the 1200-char note cap.
    warnings: list[str] = []
    if kept and all(_is_blanked_text(m.scaffolding_account) and _is_blanked_text(m.surplus_summary) for m in kept):
        warnings.append(f"Warning: all {len(kept)} returned sighting(s) are blanked under redaction or missing text.")
    if runs_list:
        partial_runs = [r for r in runs_list if r.get("status") == "partial"]
        if partial_runs:
            named = "; ".join(f"{r.get('run_id') or '?'}: {_why_partial(r.get('problem'))}" for r in partial_runs[:2])
            if len(partial_runs) > 2:
                named += f"; and {len(partial_runs) - 2} more, see runs_used"
            warnings.append(f"Warning: contributing projector run(s) had status=partial. {named}.")
    elif projector_status == "partial":
        warnings.append(f"Warning: latest projector run status was partial: {_why_partial(projector_problem)}.")
    if len(scoped) > len(selected):
        warnings.append(
            f"Warning: {'at least ' if any_scan_cut else ''}{len(scoped)} sighting(s) matched; only the nearest, "
            f"then newest, {len(selected)} are shown."
        )
    cap = sighting_scan_limit or 5000
    if seed_scan_truncated:
        warnings.append(
            f"Warning: more rows name the seed than the {cap}-row sighting cap, so older direct matches are missing "
            "and multi-hop reach may be incomplete."
        )
    elif sighting_scan_truncated:
        warnings.append(
            f"Warning: a hop beyond the seed hit the {cap}-row sighting cap (every direct seed match was read, "
            "but multi-hop reach may be incomplete)."
        )
    if window_days is not None or turn_window_days is not None:
        warnings.append(f"Window: {window_days}d general / {turn_window_days}d turns.")

    seed_disp = seed_ref if len(seed_ref) <= 120 else (seed_ref[:117] + "...")
    if kept:
        body = (
            f"Scoped unlock around {seed_disp} (max_hops={max_hops}): {len(kept)} sighting(s) returned: "
            f"{direct_count} direct (name the seed) / {len(kept) - direct_count} further out within {max_hops} hop(s). "
            "Further-out ones only share a ref with a nearer one, such as a table both read, and can belong to another "
            "episode. "
            "The door cannot tell you whether a specific seed had sightings withheld under the blind registry. "
            "Each sighting is a structural measurement over a bounded rolling window, not a fact about sentience."
        )
    else:
        body = (
            f"No stored emergence sightings were returned for {seed_disp} within {max_hops} hop(s) at approval time "
            "(possible causes: quiet rest state, outside the current rolling window, or matched sightings withheld "
            "under the blind registry; the door cannot tell you whether a specific seed had sightings withheld)."
        )

    suffix = (" " + " ".join(warnings)) if warnings else ""
    budget = max(80, 1200 - len(suffix))
    if len(body) > budget:
        body = body[: budget - 3].rstrip() + "..."
    note = (body + suffix)[:1200]

    return EmergenceUnlockSnapshotV1(
        seed_ref=seed_ref,
        max_hops=max(1, min(3, int(max_hops))),
        matched_sightings=kept,
        direct_count=direct_count,
        matched_before_cap=len(scoped),
        dropped_blind_count=dropped_blind,
        redacted_sighting_count=redacted_sighting_count,
        projector_run_id=projector_run_id,
        projector_status=projector_status,
        window_days=window_days,
        turn_window_days=turn_window_days,
        read_back_to=dict(read_back_to or {}),
        sighting_run_ids=sighting_run_ids,
        runs_used=runs_list,
        sighting_scan_truncated=any_scan_cut,
        seed_scan_truncated=bool(seed_scan_truncated),
        sighting_scan_limit=sighting_scan_limit,
        generated_at=ts,
        note=note,
    )
