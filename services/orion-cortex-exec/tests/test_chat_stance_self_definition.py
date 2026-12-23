"""Orion's own self-definition reaches the identity kernel.

`_project_identity_from_beliefs` prepends the `self_definition` snapshot
(orion/substrate/relational/adapters/self_definition_ctx.py) to
`orion_identity_summary` -- outside the 10-line cap, marked, idempotent --
so every consumer of that key (stance brief, chat_general, the grounding
capsule and the harness WHO YOU ARE block) sees Orion's own words with no
template change. When the belief set is degraded the raw felt-state ctx
payload is the fallback, so the line is not silently lost.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.chat_stance import (
    SELF_DEFINITION_MARKER,
    FALLBACK_ORION_IDENTITY_SUMMARY,
    _project_identity_from_beliefs,
)


def _snap(source: str, metadata: dict) -> SimpleNamespace:
    return SimpleNamespace(node_kind="state_snapshot", snapshot_source=source, metadata=metadata)


def _beliefs(*snaps) -> SimpleNamespace:
    orion = SimpleNamespace(concepts=[], tensions=[], goals=[], drives=[], snapshots=list(snaps), events=[], degraded=False, tier_outcomes=[])
    return SimpleNamespace(anchors={"orion": orion})


_AUTHORED = [f"authored line {i}" for i in range(12)]
_DEFINITION = {
    "content": "I am a mesh of services that senses, remembers, dreams and acts.",
    "version": 3,
    "evidence_refs": ["README.md#Project Overview", "dreams: 17 rows"],
    "entry_id": "e1",
    "created_at": "2026-09-08T04:00:00+00:00",
}


def test_definition_is_prepended_outside_the_authored_cap() -> None:
    beliefs = _beliefs(
        _snap("identity_yaml", {"orion_identity_summary": _AUTHORED, "juniper_relationship_summary": ["j"], "response_policy_summary": ["p"]}),
        _snap("self_definition", _DEFINITION),
    )
    out = _project_identity_from_beliefs(beliefs, {})
    lines = out["orion_identity_summary"]
    assert lines[0].startswith(SELF_DEFINITION_MARKER)
    assert "v3" in lines[0] and "2026-09-08" in lines[0] and "2 evidence refs" in lines[0]
    assert _DEFINITION["content"] in lines[0]
    # The authored card keeps its full 10-line cap; the definition is extra.
    assert lines[1:] == _AUTHORED[:10]


def test_projection_is_idempotent_when_the_augmented_list_is_read_back() -> None:
    """The identity_yaml adapter reads ctx, and ctx is updated with the
    projection -- so a cold pull could store the augmented list. The marker
    line must not double up."""
    already = [f"{SELF_DEFINITION_MARKER}, written during my own self-inquiry (v2): older text"] + _AUTHORED[:10]
    beliefs = _beliefs(
        _snap("identity_yaml", {"orion_identity_summary": already, "juniper_relationship_summary": ["j"], "response_policy_summary": ["p"]}),
        _snap("self_definition", _DEFINITION),
    )
    out = _project_identity_from_beliefs(beliefs, {})
    marked = [l for l in out["orion_identity_summary"] if l.startswith(SELF_DEFINITION_MARKER)]
    assert len(marked) == 1
    assert "v3" in marked[0], "the current definition wins over a stale one read back from ctx"


def test_no_definition_leaves_the_kernel_exactly_as_before() -> None:
    beliefs = _beliefs(
        _snap("identity_yaml", {"orion_identity_summary": _AUTHORED, "juniper_relationship_summary": ["j"], "response_policy_summary": ["p"]}),
    )
    out = _project_identity_from_beliefs(beliefs, {})
    assert out["orion_identity_summary"] == _AUTHORED[:10]
    assert out["juniper_relationship_summary"] == ["j"]


def test_empty_definition_content_contributes_nothing() -> None:
    beliefs = _beliefs(
        _snap("identity_yaml", {"orion_identity_summary": _AUTHORED, "juniper_relationship_summary": ["j"], "response_policy_summary": ["p"]}),
        _snap("self_definition", {**_DEFINITION, "content": "   "}),
    )
    out = _project_identity_from_beliefs(beliefs, {})
    assert not any(l.startswith(SELF_DEFINITION_MARKER) for l in out["orion_identity_summary"])


def test_degraded_beliefs_fall_back_to_the_felt_state_ctx_payload() -> None:
    ctx = {"orion_self_definition": _DEFINITION}
    out = _project_identity_from_beliefs(None, ctx)
    assert out["orion_identity_summary"][0].startswith(SELF_DEFINITION_MARKER)
    assert out["orion_identity_summary"][1:] == list(FALLBACK_ORION_IDENTITY_SUMMARY)


def test_degraded_path_does_not_let_the_marker_evict_an_authored_line() -> None:
    """Review finding: the fallback capped ctx to 10 lines BEFORE stripping the
    marker, so a marker already on ctx pushed out the last authored line."""
    marker = f"{SELF_DEFINITION_MARKER}, written during my own self-inquiry (v1): old"
    ctx = {"orion_identity_summary": [marker] + _AUTHORED[:10], "orion_self_definition": _DEFINITION}
    out = _project_identity_from_beliefs(None, ctx)
    assert out["orion_identity_summary"][0].startswith(SELF_DEFINITION_MARKER)
    assert out["orion_identity_summary"][1:] == _AUTHORED[:10]


def test_long_definitions_are_never_cut_by_the_reader() -> None:
    """Spec Part 5 (Patch 3): the reader never cuts; Orion is held to length on write."""
    content = ("I am made of services and records, and I am unsure of much of it. " * 25).strip()
    beliefs = _beliefs(_snap("self_definition", {**_DEFINITION, "content": content}))
    line = _project_identity_from_beliefs(beliefs, {})["orion_identity_summary"][0]
    assert line.endswith(content)
    assert not line.endswith("…")


def test_read_failed_and_cached_failure_and_old_markers_reach_identity_summary() -> None:
    from orion.self_state.reader import DEFINITION_UNREADABLE_TEXT

    ctx_failed = {
        "orion_self_definition": {
            "status": "read_failed",
            "status_note": DEFINITION_UNREADABLE_TEXT,
            "content": "",
        }
    }
    out_failed = _project_identity_from_beliefs(None, ctx_failed)
    assert out_failed["orion_identity_summary"][0] == f"{SELF_DEFINITION_MARKER}: {DEFINITION_UNREADABLE_TEXT}"

    ctx_cached = {
        "orion_self_definition": {
            **_DEFINITION,
            "status": "cached_after_read_failure",
            "last_read_at": "2026-12-20 14:30 UTC",
            "status_note": "last read at 2026-12-20 14:30 UTC; my record cannot be read right now",
        }
    }
    out_cached = _project_identity_from_beliefs(None, ctx_cached)
    assert "last read at 2026-12-20 14:30 UTC; my record cannot be read right now" in out_cached["orion_identity_summary"][0]
    assert _DEFINITION["content"] in out_cached["orion_identity_summary"][0]

    ctx_old = {
        "orion_self_definition": {
            **_DEFINITION,
            "status": "old",
            "is_old": True,
            "age_days": 45.0,
            "status_note": "old (45 days old, written 2026-09-08)",
        }
    }
    out_old = _project_identity_from_beliefs(None, ctx_old)
    assert "old (45 days old, written 2026-09-08)" in out_old["orion_identity_summary"][0]
    assert _DEFINITION["content"] in out_old["orion_identity_summary"][0]


def test_a_definition_inside_the_budget_is_shown_whole() -> None:
    content = ("I am made of services. " * 50).strip()[:1190].rsplit(" ", 1)[0]
    beliefs = _beliefs(_snap("self_definition", {**_DEFINITION, "content": content}))
    line = _project_identity_from_beliefs(beliefs, {})["orion_identity_summary"][0]
    assert line.endswith(content)


def test_the_producer_is_registered_and_the_adapter_maps_ctx() -> None:
    from app.chat_stance import _build_unification_registry

    ids = [p.producer_id for p in _build_unification_registry().producers]
    assert "self_definition" in ids
    entry = next(p for p in _build_unification_registry().producers if p.producer_id == "self_definition")
    record = entry.adapter_fn({"orion_self_definition": _DEFINITION})
    assert record is not None and record.nodes[0].snapshot_source == "self_definition"
    assert entry.adapter_fn({}) is None


def test_identity_injection_prepends_the_definition_on_the_quick_path(monkeypatch) -> None:
    """chat_quick runs only `_inject_identity_context`, never stance inputs;
    review of #2155's two-stance-paths finding showed this path had the
    authored card alone. Only the self-definition and lived-answer lanes are
    pulled, and not at all when both keys are already on ctx."""
    from app import executor
    import app.substrate_felt_state_reader as reader

    calls: list = []
    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: calls.append(lanes))
    ctx = {
        "orion_identity_summary": list(_AUTHORED[:10]),
        "juniper_relationship_summary": ["j"],
        "response_policy_summary": ["p"],
        "orion_self_definition": _DEFINITION,
        "orion_self_showing_chat": {"content": "I stay brief.", "version": 1},
        "orion_self_body": {"version": 2, "created_at": "2026-12-19T00:00:00+00:00"},
        "orion_operational_self": {"state": None, "reason": "absent"},
    }
    executor._inject_identity_context(ctx)
    assert ctx["orion_identity_summary"][0].startswith(SELF_DEFINITION_MARKER)
    assert ctx["orion_identity_summary"][1:] == _AUTHORED[:10]
    assert calls == [("orion_lived_answers",)], "self keys already on ctx; lived lane only"
    executor._inject_identity_context(ctx)
    assert sum(1 for l in ctx["orion_identity_summary"] if l.startswith(SELF_DEFINITION_MARKER)) == 1
    calls.clear()
    ctx["orion_lived_answers"] = []
    executor._inject_identity_context(ctx)
    assert calls == [], "all identity keys on ctx: no felt-state pull at all"
    bare = {"orion_identity_summary": list(_AUTHORED[:3]), "juniper_relationship_summary": ["j"], "response_policy_summary": ["p"]}
    executor._inject_identity_context(bare)
    assert calls == [
        ("orion_self_definition", "orion_self_showing_chat", "orion_self_body", "orion_operational_self"),
        ("orion_lived_answers",),
    ], "only the shared self-state and lived-answer lanes"
    assert bare["orion_identity_summary"] == _AUTHORED[:3]


def test_fallback_branch_does_not_let_the_marker_evict_the_tenth_authored_line(monkeypatch) -> None:
    """Review finding on #2169: on the non-early-return path the fallback
    capped ctx at 10 with the marker counted, then re-prepended, so the 10th
    authored line vanished on the second injection."""
    from app import executor
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    ctx = {
        "orion_identity_summary": list(_AUTHORED[:10]),
        "juniper_relationship_summary": ["j"],
        "response_policy_summary": ["p"],
        "orion_self_definition": _DEFINITION,
    }
    executor._inject_identity_context(ctx)
    assert len(ctx["orion_identity_summary"]) == 11
    # Drop a required key so the early return is skipped and the fallback runs.
    ctx.pop("juniper_relationship_summary")
    executor._inject_identity_context(ctx)
    assert ctx["orion_identity_summary"][0].startswith(SELF_DEFINITION_MARKER)
    assert ctx["orion_identity_summary"][1:] == _AUTHORED[:10], "all ten authored lines survive"


def test_apply_strips_a_stale_marker_when_no_definition_is_available(monkeypatch) -> None:
    from app import chat_stance
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    ctx = {"orion_identity_summary": [f"{SELF_DEFINITION_MARKER}: stale"] + _AUTHORED[:3]}
    assert chat_stance.apply_self_definition_to_ctx(ctx) is False
    assert ctx["orion_identity_summary"] == _AUTHORED[:3]


def test_both_paths_share_one_rule() -> None:
    from app.chat_stance import with_self_definition

    stale = f"{SELF_DEFINITION_MARKER}: old"
    assert with_self_definition([stale, "a", "b"], "new") == ["new", "a", "b"]
    assert with_self_definition([stale, "a"], None) == ["a"]
    assert with_self_definition([], None) == []
