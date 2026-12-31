"""The 9B on typed turns nests its claims under ``semantic_synthesis``; Mind used to read that as empty.

The fixture holds verbatim replies captured 2026-12-16 with the production prompt and made-up user
messages. On origin/main the wrapped ones gave ``claims=[]``, ``semantic_synthesis_empty``, no error.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "wrapped_semantic_replies_2026-12-16.json"


_LONE_SURROGATE = chr(0xD83D)  # json.loads accepts half an emoji escape as a key


def _replies() -> list[dict[str, Any]]:
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))["replies"]


def _real_claims() -> list[dict[str, Any]]:
    flat = next(r for r in _replies() if r["shape"] == "flat")
    return json.loads(flat["content"])["claims"]


def _run(raw: Any, user_text: str = "a made-up message"):  # type: ignore[no-untyped-def]
    from app.evidence import build_evidence_pack
    from app.synthesis import run_semantic_synthesis

    class _Client:
        def request_json(self, **kwargs):  # type: ignore[no-untyped-def]
            return raw, None, {"model_used": "metacog_turn"}

    return run_semantic_synthesis(
        build_evidence_pack({"user_text": user_text}),
        client=_Client(),  # type: ignore[arg-type]
        route="metacog_turn",
        model_id="metacog_turn",
        max_tokens=2048,
    )


def test_fixture_has_both_captured_wrappers_and_a_flat_reply() -> None:
    assert {r["shape"] for r in _replies()} == {"flat", "semantic_synthesis:list", "mind>semantic_synthesis:list"}


@pytest.mark.parametrize("reply", _replies(), ids=lambda r: r["shape"])
def test_captured_reply_keeps_every_claim_it_wrote(reply: dict[str, Any]) -> None:
    from app.llm_client import extract_json
    from app.synthesis import WRAPPED_ROOT_NOTE

    result, err, telemetry = _run(extract_json(reply["content"]), reply["user_text"])

    assert err is None
    assert telemetry.status == "ok" and telemetry.error is None
    assert reply["claims_written"] >= 5
    assert telemetry.raw_claim_count == telemetry.retained_claim_count == reply["claims_written"]
    assert len(result.claims) == reply["claims_written"]
    assert all(c.summary.strip() for c in result.claims)
    assert (WRAPPED_ROOT_NOTE in result.diagnostics.notes) is (reply["shape"] != "flat")


@pytest.mark.parametrize(
    "wrap",
    [
        lambda claims: {"semantic_synthesis": claims},
        lambda claims: {"semantic_synthesis": {"schema_version": "mind.semantic_synthesis.v1", "claims": claims}},
        lambda claims: {"mind": {"semantic_synthesis": claims}},
        lambda claims: {"mind": {"semantic_synthesis": {"claims": claims}}},
        lambda claims: {"claims": [], "semantic_synthesis": claims},
    ],
    ids=["list", "object", "mind-list", "mind-object", "empty-claims-beside-wrapper"],
)
def test_wrapped_reply_gives_the_same_claims_as_the_flat_one(wrap: Any) -> None:
    claims = _real_claims()
    flat, _, _ = _run({"schema_version": "mind.semantic_synthesis.v1", "claims": claims})
    wrapped, err, _ = _run(wrap(claims))
    assert err is None
    assert len(flat.claims) == len(claims)
    assert [c.model_dump() for c in wrapped.claims] == [c.model_dump() for c in flat.claims]


def test_claims_at_the_root_win_over_a_wrapper() -> None:
    first, *rest = _real_claims()
    result, err, _ = _run({"claims": [first], "semantic_synthesis": rest})
    assert err is None
    assert [c.claim_id for c in result.claims] == [first["claim_id"]]


@pytest.mark.parametrize(
    "beside",
    [{"semantic_synthesis": {}}, {"semantic_synthesis": ["x"]}, {"mind": {"semantic_synthesis": []}}],
)
def test_bare_claim_survives_a_junk_wrapper_beside_it(beside: dict[str, Any]) -> None:
    result, err, _ = _run({**_real_claims()[0], **beside})
    assert err is None and len(result.claims) == 1


def test_unwrapping_keeps_the_notes_the_reply_already_had() -> None:
    from app.synthesis import WRAPPED_ROOT_NOTE

    raw = {"semantic_synthesis": _real_claims(), "diagnostics": {"notes": ["from the model"]}}
    result, _, _ = _run(raw)
    assert result.diagnostics.notes == ["from the model", WRAPPED_ROOT_NOTE]


_SUPPRESSED = {"label": "chit-chat", "source_kind": "current_turn", "reason": "too_generic"}
_BESIDE = {"diagnostics": {"notes": ["said beside it"]}, "suppressed": [_SUPPRESSED]}


@pytest.mark.parametrize(
    "wrap",
    [
        lambda claims: {"semantic_synthesis": claims, **_BESIDE},
        lambda claims: {"semantic_synthesis": {"claims": claims}, **_BESIDE},
        lambda claims: {"mind": {"semantic_synthesis": claims, **_BESIDE}},
        lambda claims: {"mind": {"semantic_synthesis": claims}, **_BESIDE},
        lambda claims: {"mind": {"semantic_synthesis": {"claims": claims}}, **_BESIDE},
    ],
    ids=["list", "object", "inside-mind", "beside-mind", "object-beside-mind"],
)
def test_notes_and_suppressed_beside_the_wrapper_are_kept(wrap: Any) -> None:
    from app.synthesis import WRAPPED_ROOT_NOTE

    claims = _real_claims()
    result, err, _ = _run(wrap(claims))
    assert err is None and len(result.claims) == len(claims)
    assert result.diagnostics.notes == ["said beside it", WRAPPED_ROOT_NOTE]
    assert [s.label for s in result.suppressed] == ["chit-chat"]


def test_inner_and_outer_fields_are_joined_not_replaced() -> None:
    from app.synthesis import WRAPPED_ROOT_NOTE

    inner = {"claims": _real_claims(), "diagnostics": {"notes": ["inside"]}, "suppressed": [{**_SUPPRESSED, "label": "in"}]}
    result, err, _ = _run({"semantic_synthesis": inner, **_BESIDE})
    assert err is None
    assert result.diagnostics.notes == ["inside", "said beside it", WRAPPED_ROOT_NOTE]
    assert [s.label for s in result.suppressed] == ["in", "chit-chat"]


@pytest.mark.parametrize(
    "junk",
    [
        {"diagnostics": "fine"},
        {"diagnostics": {"notes": "fine"}},
        {"diagnostics": {"notes": [1, None]}},
        {"suppressed": "none"},
        {"suppressed": ["x", {"label": "no reason given"}]},
        {"schema_version": "something.else"},
        {"diagnostics": {"notes": ["cut " + _LONE_SURROGATE, "nul " + chr(0)]}},
        {"suppressed": [{**_SUPPRESSED, "label": _LONE_SURROGATE}, {**_SUPPRESSED, "label": chr(0)}]},
    ],
)
def test_junk_beside_the_wrapper_does_not_sink_the_claims(junk: dict[str, Any]) -> None:
    claims = _real_claims()
    result, err, _ = _run({"semantic_synthesis": claims, **junk})
    assert err is None and len(result.claims) == len(claims)
    assert result.suppressed == []
    assert chr(0) not in "".join(result.diagnostics.notes)
    result.model_dump_json()  # the HTTP route answers 500 if this raises


def test_the_same_note_inside_and_beside_the_wrapper_is_kept_once() -> None:
    from app.synthesis import WRAPPED_ROOT_NOTE

    result, _, _ = _run({"semantic_synthesis": {"claims": _real_claims(), **_BESIDE}, **_BESIDE})
    assert result.diagnostics.notes == ["said beside it", WRAPPED_ROOT_NOTE]
    assert len(result.suppressed) == 1


def test_malformed_suppressed_inside_the_wrapper_fails_as_on_a_flat_reply() -> None:
    inner = {"claims": _real_claims(), "suppressed": "none"}
    assert _run({"semantic_synthesis": inner, **_BESIDE})[:2] == _run(inner)[:2] == (None, "semantic_schema_invalid")


@pytest.mark.parametrize("empty", [[], {}, {"claims": []}], ids=["list", "object", "empty-claims"])
def test_claims_beside_an_empty_wrapper_under_mind_are_kept(empty: Any) -> None:
    claims = _real_claims()
    result, err, _ = _run({"mind": {"semantic_synthesis": empty, "claims": claims}})
    assert err is None and len(result.claims) == len(claims)
    result, err, _ = _run({"mind": {"semantic_synthesis": empty, **claims[0]}})
    assert err is None and len(result.claims) == 1


@pytest.mark.parametrize(
    "shape, keys",
    [
        (lambda c: {"semantic_synthesis": [], "semantic_claims": c}, "semantic_synthesis,semantic_claims"),
        (lambda c: {"claims": [], "semantic_claims": c}, "claims,semantic_claims"),
        (
            lambda c: {"semantic_synthesis": {"claims": [], "semantic_claims": c}},
            "semantic_synthesis>claims,semantic_synthesis>semantic_claims",
        ),
        (lambda c: {"mind": {"semantic_synthesis": [], "ideas": c}}, "mind>semantic_synthesis,mind>ideas"),
    ],
    ids=["beside-wrapper", "beside-claims", "inside-wrapper", "inside-mind"],
)
def test_claims_under_an_unknown_key_are_an_error_not_an_honest_empty(shape: Any, keys: str) -> None:
    result, err, telemetry = _run(shape(_real_claims()))
    assert result is None and err == "semantic_schema_invalid"
    assert telemetry.status == "schema_invalid"
    assert telemetry.error == f"semantic_schema_invalid:claims_missing:root_keys={keys}"


def test_an_honest_empty_with_suppressed_or_other_lists_stays_an_empty() -> None:
    result, err, telemetry = _run({"claims": [], "suppressed": [_SUPPRESSED], "tags": ["a", {"label": "x"}]}, "ok!")
    assert err is None and result.claims == [] and telemetry.status == "filtered"


def test_the_unwrap_can_be_counted_from_the_stored_telemetry() -> None:
    claims = _real_claims()
    assert _run({"semantic_synthesis": claims})[2].to_dict()["normalized_from_wrapped_root"] is True
    assert _run({"claims": claims})[2].to_dict()["normalized_from_wrapped_root"] is False
    assert _run({"claims": []}, "ok!")[2].to_dict()["normalized_from_wrapped_root"] is False


def test_single_claim_inside_the_wrapper_is_kept() -> None:
    result, err, _ = _run({"semantic_synthesis": _real_claims()[0]})
    assert err is None and len(result.claims) == 1


@pytest.mark.parametrize(
    "raw, keys",
    [
        ({"schema_version": "mind.semantic_synthesis.v1"}, "schema_version"),
        ({"semantic_claims": [{"label": "x"}]}, "semantic_claims"),
        ({"semantic_synthesis": {"schema_version": "mind.semantic_synthesis.v1"}}, "semantic_synthesis>schema_version"),
        ({"semantic_synthesis": {"semantic_claims": []}}, "semantic_synthesis>semantic_claims"),
        ({"semantic_synthesis": "nothing"}, "semantic_synthesis"),
        ({"mind": {"thoughts": []}}, "mind>thoughts"),
        ({_LONE_SURROGATE: 1, chr(0): 2}, ascii(_LONE_SURROGATE)[1:-1] + "," + ascii(chr(0))[1:-1]),
        ({}, "none"),
    ],
)
def test_reply_without_claims_is_an_error_not_an_empty_success(raw: dict[str, Any], keys: str) -> None:
    result, err, telemetry = _run(raw)
    assert result is None
    assert err == "semantic_schema_invalid"
    assert telemetry.ok is False and telemetry.validation_ok is False
    assert telemetry.status == "schema_invalid"
    assert telemetry.error == f"semantic_schema_invalid:claims_missing:root_keys={keys}"


@pytest.mark.parametrize(
    "raw",
    [
        {"schema_version": "mind.semantic_synthesis.v1", "claims": []},
        {"semantic_synthesis": []},
        {"semantic_synthesis": {"claims": []}},
        {"claims": [], "semantic_synthesis": {"schema_version": "mind.semantic_synthesis.v1"}},
    ],
)
def test_nothing_to_claim_stays_an_allowed_empty(raw: dict[str, Any]) -> None:
    """Seen live: a 3-character message came back with an explicit empty list."""
    result, err, telemetry = _run(raw, "ok!")
    assert err is None
    assert result is not None and result.claims == []
    assert telemetry.ok is True
    assert telemetry.status == "filtered"
    assert telemetry.error == "semantic_synthesis_empty"


def test_wrapped_claim_without_content_still_fails() -> None:
    result, err, _ = _run({"semantic_synthesis": [{"foo": "bar"}]})
    assert result is None and err == "semantic_schema_invalid"


def test_wrapped_claim_citing_unknown_evidence_is_still_filtered() -> None:
    claim = {**_real_claims()[0], "evidence_refs": ["made_up:9"]}
    result, err, telemetry = _run({"semantic_synthesis": [claim]})
    assert err is None and result.claims == []
    assert telemetry.raw_claim_count == 1 and telemetry.filtered_claim_count == 1


def test_run_mind_reports_missing_claims_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    from uuid import uuid4

    from app.engine import run_mind
    from app.llm_client import FakeMindLLMClient, set_llm_client_override
    from app.settings import settings
    from orion.mind.v1 import MindRunPolicyV1, MindRunRequestV1

    monkeypatch.setattr(settings, "MIND_LLM_SYNTHESIS_ENABLED", True)
    set_llm_client_override(FakeMindLLMClient([{"semantic_claims": _real_claims(), _LONE_SURROGATE: 1}]))
    try:
        result = run_mind(
            MindRunRequestV1(
                correlation_id=str(uuid4()),
                snapshot_inputs={"user_text": "hello"},
                policy=MindRunPolicyV1(n_loops_max=1, wall_time_ms_max=60_000),
            ),
            router_profiles_dir=Path(__file__).resolve().parents[1] / "app" / "config",
            snapshot_max_bytes=512_000,
            mind_settings=settings,
        )
    finally:
        set_llm_client_override(None)
    machine = result.brief.machine_contract
    assert machine["mind.llm_synthesis_error_code"] == "semantic_schema_invalid"
    sem = next(t for t in machine["mind.phase_telemetry"] if t["phase_name"] == "semantic_synthesis")
    assert "claims_missing:root_keys=semantic_claims," in sem["error"]
    result.model_dump_json()  # a raw surrogate in the error would make the HTTP route answer 500
