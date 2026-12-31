from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock

import pytest

from orion.harness.reading_receipts import (
    ReadingReceiptTracker,
    enforce_reading_receipt_grounding,
)
from orion.harness.runner import HarnessRunner
from orion.harness.tests.fixtures import make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.schemas.reading import ReadingToolBindingV1
from orion.world_pulse_read.tools import deterministic_reading_request_id
from orion.world_pulse_read.urls import normalize_source_url

URL = "https://example.org/papers/agent-systems"
WHY = "Compare this source with our runtime evidence"
BINDING = ReadingToolBindingV1(
    invocation_context="unified_chat",
    parent_run_id="turn-17",
    parent_trace_id="trace-17",
)


def _tool_use(tool_use_id: str, *, name: str = "mcp__orion-reading__recommend_reading", url: str = URL):
    arguments = {"url": url, "why_now": WHY} if "recommend_reading" in name else {"url": url}
    return {
        "type": "assistant",
        "raw": {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": tool_use_id,
                        "name": name,
                        "input": arguments,
                    }
                ]
            },
        },
    }


def _tool_result(tool_use_id: str, body: object, *, is_error: bool = False):
    text = body if isinstance(body, str) else json.dumps(body)
    return {
        "type": "user",
        "raw": {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "is_error": is_error,
                        "content": [{"type": "text", "text": text}],
                    }
                ]
            },
        },
    }


def _request_id():
    return deterministic_reading_request_id(
        BINDING, url=normalize_source_url(URL), why_now=WHY
    )


def _accepted_payload(*, request_id: object | None = None, status: str = "queued"):
    return {
        "ok": True,
        "result": {
            "request_id": str(request_id or _request_id()),
            "status": status,
            "seed_id": f"reading:{request_id or _request_id()}",
        },
        "error": None,
    }


def test_success_requires_explicit_ok_and_matching_durable_request_id():
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("tool-1"))
    tracker.observe(_tool_result("tool-1", _accepted_payload()))

    [outcome] = tracker.outcomes()
    assert outcome.acceptance == "accepted"
    assert outcome.request_id == _request_id()
    assert outcome.status == "queued"
    assert outcome.attempt_count == 1

    final = enforce_reading_receipt_grounding("Done.", [outcome])
    assert str(_request_id()) in final
    assert "current status: `queued`" in final
    assert enforce_reading_receipt_grounding(final, [outcome]) == final


def test_already_read_receipt_footer_says_blocked_not_accepted():
    """Juniper asked for a URL Orion already read: the deterministic footer
    must say it was blocked as a duplicate, never that it was accepted."""
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("tool-1"))
    payload = _accepted_payload(status="completed")
    payload["result"].update(duplicate="already_read", duplicate_of="finding:earlier")
    tracker.observe(_tool_result("tool-1", payload))

    [outcome] = tracker.outcomes()
    assert outcome.duplicate == "already_read"
    final = enforce_reading_receipt_grounding("I already read that one.", [outcome])
    assert "blocked as a duplicate by design" in final
    assert "Reading recommendation accepted" not in final
    assert str(_request_id()) in final
    assert "earlier read status: `completed`" in final
    assert enforce_reading_receipt_grounding(final, [outcome]) == final


def test_accepted_recommendation_without_a_read_source_flags_unread_content():
    """An accepted queue write proves the save happened, not that the model
    read the source. Repro of a live Orion turn: it fabricated a paper's
    title/content, then successfully queued the URL, and the old grounding
    code appended a receipt footer without ever checking source_read."""
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("tool-1"))
    tracker.observe(_tool_result("tool-1", _accepted_payload()))

    [outcome] = tracker.outcomes()
    assert outcome.acceptance == "accepted"
    assert outcome.source_read is False

    fabricated = "The Orca paper is about distilling reasoning into small models."
    final = enforce_reading_receipt_grounding(fabricated, [outcome])
    assert fabricated in final
    assert "I did not read that source during this turn." in final
    assert enforce_reading_receipt_grounding(final, [outcome]) == final


def test_mixed_accepted_sources_name_only_the_unread_one():
    read_url = "https://example.org/papers/read-source"
    read_request_id = deterministic_reading_request_id(
        BINDING, url=normalize_source_url(read_url), why_now=WHY
    )
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("fetch-1", name="WebFetch", url=read_url))
    tracker.observe(_tool_result("fetch-1", "source contents"))
    tracker.observe(_tool_use("tool-read", url=read_url))
    tracker.observe(
        _tool_result("tool-read", _accepted_payload(request_id=read_request_id))
    )
    tracker.observe(_tool_use("tool-unread"))
    tracker.observe(_tool_result("tool-unread", _accepted_payload()))

    outcomes = tracker.outcomes()
    assert {o.source_read for o in outcomes} == {True, False}

    final = enforce_reading_receipt_grounding("Two sources queued.", outcomes)
    unread_outcome = next(o for o in outcomes if not o.source_read)
    read_outcome = next(o for o in outcomes if o.source_read)
    assert f"I did not read that source during this turn. (`{unread_outcome.url}`)" in final
    assert f"I did not read that source during this turn. (`{read_outcome.url}`)" not in final


def test_accepted_recommendation_with_a_read_source_has_no_unread_caveat():
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("fetch-1", name="WebFetch"))
    tracker.observe(_tool_result("fetch-1", "source contents"))
    tracker.observe(_tool_use("tool-1"))
    tracker.observe(_tool_result("tool-1", _accepted_payload()))

    [outcome] = tracker.outcomes()
    assert outcome.source_read is True

    final = enforce_reading_receipt_grounding("Summarized the real source.", [outcome])
    assert "I did not read that source during this turn." not in final


@pytest.mark.parametrize("content", [None, 1, {"type": "tool_use"}, "not-blocks"])
def test_malformed_step_content_is_ignored(content):
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe({"raw": {"message": {"content": content}}})
    assert tracker.outcomes() == []


@pytest.mark.parametrize(
    "body",
    [
        {"status": "queued", "request_id": "unwrapped-is-not-authority"},
        {"ok": True, "result": {"status": "queued"}},
        {"ok": True, "result": {"request_id": "not-a-uuid", "status": "queued", "seed_id": "s"}},
        {"ok": True, "result": {"request_id": "00000000-0000-0000-0000-000000000000", "status": "queued", "seed_id": "s"}},
        {"ok": True, "result": _accepted_payload()["result"], "error": "contradiction"},
        "not json",
    ],
)
def test_malformed_or_mismatched_receipt_is_acceptance_unknown(body):
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("tool-1"))
    tracker.observe(_tool_result("tool-1", body))

    [outcome] = tracker.outcomes()
    assert outcome.acceptance == "unknown"
    assert outcome.failure_kind == "malformed_receipt"
    assert outcome.request_id is None


def test_rpc_timeout_is_acceptance_unknown():
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("tool-timeout"))
    tracker.observe(
        _tool_result("tool-timeout", "RPC timed out while waiting for Hub", is_error=True)
    )

    [outcome] = tracker.outcomes()
    assert outcome.acceptance == "unknown"
    assert outcome.failure_kind == "rpc_timeout"


def test_two_failed_retries_preserve_one_request_identity_and_remain_failure():
    tracker = ReadingReceiptTracker(BINDING)
    for tool_use_id in ("tool-1", "tool-2"):
        tracker.observe(_tool_use(tool_use_id))
        tracker.observe(
            _tool_result(tool_use_id, "queue unavailable", is_error=True)
        )

    [outcome] = tracker.outcomes()
    assert outcome.acceptance == "unknown"
    assert outcome.attempt_count == 2
    assert outcome.tool_use_ids == ["tool-1", "tool-2"]
    assert outcome.request_id is None
    final = enforce_reading_receipt_grounding("I saved it for later.", [outcome])
    assert "after 2 attempts" in final
    assert "acceptance is unknown" in final


def test_failed_then_successful_idempotent_retry_is_confirmed_by_later_receipt():
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("tool-1"))
    tracker.observe(_tool_result("tool-1", "timeout", is_error=True))
    tracker.observe(_tool_use("tool-2"))
    tracker.observe(_tool_result("tool-2", _accepted_payload(status="started")))

    [outcome] = tracker.outcomes()
    assert outcome.acceptance == "accepted"
    assert outcome.attempt_count == 2
    assert outcome.request_id == _request_id()
    assert outcome.status == "started"


def test_more_than_twenty_retries_cannot_abort_receipt_grounding():
    tracker = ReadingReceiptTracker(BINDING)
    for index in range(21):
        tool_use_id = f"tool-{index}"
        tracker.observe(_tool_use(tool_use_id))
        tracker.observe(_tool_result(tool_use_id, "timeout", is_error=True))

    [outcome] = tracker.outcomes()
    assert outcome.acceptance == "unknown"
    assert outcome.attempt_count == 21
    assert len(outcome.tool_use_ids) == 21


@pytest.mark.parametrize(
    "false_response",
    [
        "I queued it and will process it later.",
        "The source is saved; my future self will digest it.",
        "I recorded a persistent intention to revisit this source.",
        "Submission succeeded, and it is waiting in the pipeline.",
    ],
)
def test_unknown_acceptance_replaces_semantically_equivalent_persistence_claims(false_response):
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("tool-1"))
    tracker.observe(_tool_result("tool-1", "service error", is_error=True))

    final = enforce_reading_receipt_grounding(false_response, tracker.outcomes())
    assert false_response not in final
    assert "acceptance is unknown" in final
    assert "I did not read that source during this turn." in final


def test_failed_recommendation_cannot_preserve_an_invented_source_summary():
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("tool-1"))
    tracker.observe(_tool_result("tool-1", "service error", is_error=True))
    fabricated = "The unread paper proves FABRICATED_BENCHMARK_CLAIM across five agents."

    final = enforce_reading_receipt_grounding(fabricated, tracker.outcomes())
    assert "FABRICATED_BENCHMARK_CLAIM" not in final
    assert "did not read" in final


def test_successful_fetch_of_same_source_avoids_false_not_read_statement():
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("fetch-1", name="WebFetch"))
    tracker.observe(_tool_result("fetch-1", "source contents"))
    tracker.observe(_tool_use("tool-1"))
    tracker.observe(_tool_result("tool-1", "service error", is_error=True))

    final = enforce_reading_receipt_grounding("I queued it.", tracker.outcomes())
    assert "acceptance is unknown" in final
    assert "did not read" not in final


def test_successful_context_mode_fetch_of_same_source_counts_as_read():
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(
        _tool_use(
            "fetch-1",
            name="mcp__plugin_context-mode_context-mode__ctx_fetch_and_index",
        )
    )
    tracker.observe(_tool_result("fetch-1", "source fetched and indexed"))
    tracker.observe(_tool_use("tool-1"))
    tracker.observe(_tool_result("tool-1", "service error", is_error=True))

    final = enforce_reading_receipt_grounding("I queued it.", tracker.outcomes())
    assert "acceptance is unknown" in final
    assert "did not read" not in final


@pytest.mark.parametrize(
    "tool_name,body",
    [
        ("WebFetch", ""),
        ("mcp__firecrawl__scrape", {"success": False, "error": "blocked"}),
        ("mcp__firecrawl__scrape", {"success": True, "data": {}}),
        (
            "mcp__plugin_context-mode_context-mode__ctx_fetch_and_index",
            "Cached: **paper** — 12 sections. Use ctx_search to read it.",
        ),
    ],
)
def test_empty_or_failed_fetch_does_not_count_as_read(tool_name, body):
    tracker = ReadingReceiptTracker(BINDING)
    tracker.observe(_tool_use("fetch-1", name=tool_name))
    tracker.observe(_tool_result("fetch-1", body))
    tracker.observe(_tool_use("tool-1"))
    tracker.observe(_tool_result("tool-1", "service error", is_error=True))

    final = enforce_reading_receipt_grounding("I queued it.", tracker.outcomes())
    assert "I did not read that source during this turn." in final


@pytest.mark.asyncio
async def test_harness_runner_replaces_false_success_transcript_after_two_failures():
    async def failed_reading_turn(**_: Any) -> AsyncIterator[dict[str, Any]]:
        for tool_use_id in ("tool-1", "tool-2"):
            yield {"type": "step", "step": _tool_use(tool_use_id)}
            yield {
                "type": "step",
                "step": _tool_result(
                    tool_use_id, "reading service unavailable", is_error=True
                ),
            }
        yield {
            "type": "final",
            "llm_response": (
                "I saved the source for later. It is an imaginary benchmark "
                "with FABRICATED_RESULTS."
            ),
            "metadata": {"exit_code": 0},
        }

    request = HarnessRunRequestV1(
        correlation_id="reading-turn",
        thought_event=make_thought(),
        user_message=f"Read {URL} asynchronously",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        reading_binding=BINDING,
    )
    result = await HarnessRunner(
        AsyncMock(), fcc_runner=failed_reading_turn
    ).run(request)

    assert "FABRICATED_RESULTS" not in result.draft_text
    assert "acceptance is unknown" in result.draft_text
    assert "did not read" in result.draft_text
    assert len(result.reading_receipts) == 1
    assert result.reading_receipts[0].attempt_count == 2


# --- source_fetches: tool-trace evidence that a turn read a source ---------
# Consumed by world-pulse Stage 1 (orion/world_pulse_read/read_evidence.py) to
# refuse a `done` for a turn that never fetched (live 2026-09-25 hollow read).


def test_source_fetches_records_only_usable_fetch_results():
    tracker = ReadingReceiptTracker(None)
    tracker.observe(_tool_use("ok-1", name="WebFetch", url=URL))
    tracker.observe(_tool_result("ok-1", "The paper describes three agent systems. " * 10))
    tracker.observe(_tool_use("err-1", name="WebFetch", url="https://example.org/blocked"))
    tracker.observe(_tool_result("err-1", "Request failed with status code 403", is_error=True))
    tracker.observe(_tool_use("empty-1", name="WebFetch", url="https://example.org/empty"))
    tracker.observe(_tool_result("empty-1", "   "))

    fetches = tracker.source_fetches()

    assert [(f.url, f.tool_name) for f in fetches] == [(URL, "WebFetch")]
    assert fetches[0].content_chars == len(("The paper describes three agent systems. " * 10).strip())


def test_source_fetches_carry_the_raw_tool_result_text_for_retention():
    # #2497 evidence: Hub retains exactly what the fetch tool returned, never model prose.
    from orion.harness.reading_receipts import MAX_RETAINED_FETCH_CHARS

    body = "  A heat pump transfers heat using a refrigeration cycle. " * 5
    tracker = ReadingReceiptTracker(None, retain_text=True)
    tracker.observe(_tool_use("f-1", name="WebFetch", url=URL))
    tracker.observe(_tool_result("f-1", body))
    tracker.observe(_tool_use("big-1", name="WebFetch", url="https://example.org/huge"))
    tracker.observe(_tool_result("big-1", "x" * (MAX_RETAINED_FETCH_CHARS + 1)))
    small, big = tracker.source_fetches()
    assert small.content_text == body.strip() and small.content_chars == len(body.strip())
    # Over the cap: the read still counts, but nothing truncated is retained as evidence.
    assert big.content_text is None and big.content_chars == MAX_RETAINED_FETCH_CHARS + 1


def test_non_reading_turns_never_carry_fetched_text():
    tracker = ReadingReceiptTracker(None)  # chat / outreach / curiosity turns
    tracker.observe(_tool_use("f-1", name="WebFetch", url=URL))
    tracker.observe(_tool_result("f-1", "Body of the source. " * 20))
    (fetch,) = tracker.source_fetches()
    assert fetch.content_text is None and fetch.content_chars > 0


def test_source_fetches_empty_when_turn_made_no_tool_calls():
    tracker = ReadingReceiptTracker(None)
    tracker.observe({"type": "system", "raw": {"type": "system", "subtype": "init"}})
    assert tracker.source_fetches() == []


@pytest.mark.asyncio
async def test_harness_runner_reports_source_fetches_on_the_motor_result():
    async def reading_turn(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "step", "step": _tool_use("f-1", name="WebFetch", url=URL)}
        yield {"type": "step", "step": _tool_result("f-1", "Body of the source. " * 20)}
        yield {"type": "final", "llm_response": '{"what_i_learned": "x"}', "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="wp-read-turn",
        thought_event=make_thought(),
        user_message=f"Read {URL}",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=reading_turn).run(request)

    assert [(f.url, f.tool_name) for f in result.source_fetches] == [(URL, "WebFetch")]
    assert result.source_fetches[0].content_chars > 200


def test_webfetch_redirect_notice_is_not_source_content():
    tracker = ReadingReceiptTracker(None)
    tracker.observe(_tool_use("r-1", name="WebFetch", url=URL))
    tracker.observe(_tool_result(
        "r-1",
        "REDIRECT DETECTED: The URL redirects to a different host.\n\n"
        "Original URL: https://example.org/papers/agent-systems\n"
        "Redirect URL: https://consent.example.net/?continue=... Please use WebFetch again "
        "with these parameters to fetch the content from the redirect URL.",
    ))
    assert tracker.source_fetches() == []



def test_webfetch_http_error_notice_is_reported_but_not_a_source_read():
    from orion.harness.reading_receipts import ReadingReceiptTracker, _RECOMMEND_TOOL

    notice = ("The server returned HTTP 404 Not Found.\n\nThe response body was not retrieved. "
              "If this URL requires authentication, use an authenticated tool (e.g. `gh` for "
              "GitHub, or an MCP-provided fetch tool) instead of WebFetch.")

    def run(body):
        url = "https://www.coreweave.com/architecture"
        tracker = ReadingReceiptTracker(None, retain_text=True)
        tracker.observe({"message": {"content": [
            {"type": "tool_use", "id": "f1", "name": "WebFetch", "input": {"url": url, "prompt": "p"}},
            {"type": "tool_use", "id": "r1", "name": _RECOMMEND_TOOL,
             "input": {"url": url, "why_now": "follow up"}},
        ]}})
        tracker.observe({"message": {"content": [
            {"type": "tool_result", "tool_use_id": "f1", "content": body},
        ]}})
        return tracker

    dead = run(notice)
    (fetch,) = dead.source_fetches()
    assert fetch.content_text == notice  # Hub sees it and rejects it (read_evidence.py)
    assert [o.source_read for o in dead.outcomes()] == [False]
    assert [o.source_read for o in run("CoreWeave architecture overview. " * 8).outcomes()] == [True]


# --- Epic 0b: dig / self-model reads land in source_fetches ------------------


def _bash_use(tool_use_id: str, command: str) -> dict[str, Any]:
    return {
        "type": "assistant",
        "raw": {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": tool_use_id,
                        "name": "Bash",
                        "input": {"command": command},
                    }
                ]
            },
        },
    }


def test_source_fetches_records_dig_bash_with_named_query():
    """Cognition-walls Epic 0b: dig know appears in source_fetches (not step_count alone)."""
    from orion.schemas.reading import is_outside_source_fetch

    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    cmd = "python -P -m orion.dig know ruperto"
    tracker.observe(_bash_use("dig-1", cmd))
    tracker.observe(
        _tool_result(
            "dig-1",
            # Example text: made up.
            "know: ruperto\n- episode_memory:bf26841e… rename Ruperto Luz → el Pomo\n",
        )
    )

    (fetch,) = tracker.source_fetches()
    assert fetch.kind == "dig"
    assert fetch.tool_name == "Bash"
    assert "orion.dig" in fetch.url and "know" in fetch.url and "ruperto" in fetch.url
    # One Bash output cannot be split by command (Orion r1, PR #4665).
    assert fetch.content_chars == 0
    assert is_outside_source_fetch(fetch) is False
    # Dig must not count as a reading recommendation source_read URL.
    assert tracker.outcomes() == []


def test_source_fetches_ignores_quoted_dig_prose_in_bash():
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    tracker.observe(
        _bash_use("note-1", "printf '... python -P -m orion.dig help ...'")
    )
    tracker.observe(_tool_result("note-1", "... python -P -m orion.dig help ..."))
    assert tracker.source_fetches() == []


def test_source_fetches_records_self_model_psql_and_introspect():
    from orion.fcc.mcp_names import ORION_INTROSPECT, mcp_tool
    from orion.schemas.reading import is_outside_source_fetch

    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    psql = (
        'psql "$ORION_CURIOSITY_PG_DSN" -c '
        '"SELECT concept_id FROM self_concept_history LIMIT 3"'
    )
    tracker.observe(_bash_use("sm-1", psql))
    tracker.observe(_tool_result("sm-1", " concept_id\n------------\n self:definition\n"))

    introspect = mcp_tool(ORION_INTROSPECT, "curiosity")
    tracker.observe(
        {
            "type": "assistant",
            "raw": {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "sm-2",
                            "name": introspect,
                            "input": {"query": "current heat"},
                        }
                    ]
                },
            },
        }
    )
    tracker.observe(_tool_result("sm-2", '{"ok": true, "items": []}'))

    fetches = tracker.source_fetches()
    assert [f.kind for f in fetches] == ["self_model", "self_model"]
    assert fetches[0].tool_name == "Bash" and "ORION_CURIOSITY_PG_DSN" in fetches[0].url
    assert fetches[1].tool_name == introspect and "current heat" in fetches[1].url
    assert all(is_outside_source_fetch(f) is False for f in fetches)


def test_source_fetches_ignores_echo_of_curiosity_dsn():
    """echo $ORION_CURIOSITY_PG_DSN is not a self-model read (review finding)."""
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    tracker.observe(_bash_use("echo-1", 'echo "$ORION_CURIOSITY_PG_DSN"'))
    tracker.observe(_tool_result("echo-1", "postgresql://orion_readonly@…/orion"))
    assert tracker.source_fetches() == []


def test_source_fetches_ignores_heredoc_that_only_mentions_dsn():
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    cmd = (
        "cat <<'EOF'\n"
        'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1"\n'
        "EOF"
    )
    tracker.observe(_bash_use("note-dsn", cmd))
    tracker.observe(_tool_result("note-dsn", "wrote note"))
    assert tracker.source_fetches() == []


def test_internal_reads_never_retain_content_text_even_when_retain_flag_on():
    tracker = ReadingReceiptTracker(None, retain_text=True, record_internal_reads=True)
    tracker.observe(_bash_use("d-1", "python -P -m orion.dig know ruperto"))
    tracker.observe(_tool_result("d-1", "know: no matches for ruperto\n"))
    (fetch,) = tracker.source_fetches()
    assert fetch.kind == "dig"
    assert fetch.content_text is None
    assert fetch.content_chars == 0  # dig-with-no-matches still mints; size is not split per command


def test_self_model_url_scrubs_literal_dsn():
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    cmd = (
        'psql "postgresql://orion_readonly:secret@db:5432/orion" -c '
        '"SELECT 1 FROM self_concept_history"'
    )
    # Without the env token this is not Patch A's door — require the token.
    cmd_token = (
        'psql "$ORION_CURIOSITY_PG_DSN" -c '
        "\"SELECT 'postgresql://orion_readonly:secret@db:5432/orion'\" "
    )
    tracker.observe(_bash_use("sm-scrub", cmd_token))
    tracker.observe(_tool_result("sm-scrub", " ?column?\n----------\n"))
    (fetch,) = tracker.source_fetches()
    assert fetch.kind == "self_model"
    assert "secret" not in fetch.url
    assert "postgresql://***" in fetch.url or "ORION_CURIOSITY_PG_DSN" in fetch.url
    # Bare literal DSN without the env token is not Patch A self-model.
    dead = ReadingReceiptTracker(None, record_internal_reads=True)
    dead.observe(_bash_use("sm-lit", cmd))
    dead.observe(_tool_result("sm-lit", "ok"))
    assert dead.source_fetches() == []


@pytest.mark.asyncio
async def test_harness_runner_reports_dig_in_source_fetches_on_motor_result(
    monkeypatch,
):
    """Path proof: ReadingReceiptTracker → HarnessMotorResult.source_fetches."""
    from orion.harness.reading_receipts import INTERNAL_SOURCE_FETCHES_ENV

    monkeypatch.setenv(INTERNAL_SOURCE_FETCHES_ENV, "true")

    async def dig_turn(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {
            "type": "step",
            "step": _bash_use("d-1", "python -P -m orion.dig capacities"),
        }
        yield {
            "type": "step",
            "step": _tool_result("d-1", "capacities: speech, dig, look\n"),
        }
        yield {
            "type": "final",
            "llm_response": "I can dig my capacities.",
            "metadata": {"exit_code": 0},
        }

    request = HarnessRunRequestV1(
        correlation_id="epic-0b-dig",
        thought_event=make_thought(),
        user_message="what can't you do right now",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=dig_turn).run(request)

    assert len(result.source_fetches) == 1
    fetch = result.source_fetches[0]
    assert fetch.kind == "dig"
    assert "capacities" in fetch.url
    # Do not treat grounding_status as dig proof (spec).
    assert result.grounding_status == "grounded"
    assert result.step_count >= 1


def test_self_model_requires_dsn_token_on_same_psql_argv():
    """Orion r2: token anywhere in the compound command is not enough."""
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    for i, cmd in enumerate((
        'psql -c "SELECT 1" ; echo "$ORION_CURIOSITY_PG_DSN"',
        "psql --version; grep -r ORION_CURIOSITY_PG_DSN .env",
    )):
        tracker.observe(_bash_use(f"fp-{i}", cmd))
        tracker.observe(_tool_result(f"fp-{i}", "ok\n"))
    assert tracker.source_fetches() == []


def test_internal_reads_off_when_env_switch_false(monkeypatch):
    from orion.harness.reading_receipts import INTERNAL_SOURCE_FETCHES_ENV

    monkeypatch.setenv(INTERNAL_SOURCE_FETCHES_ENV, "false")
    tracker = ReadingReceiptTracker(None)  # record_internal_reads=None → env switch
    tracker.observe(_bash_use("d-1", "python -P -m orion.dig know ruperto"))
    tracker.observe(_tool_result("d-1", "know: ruperto\n"))
    assert tracker.source_fetches() == []


def test_reading_results_introspect_is_not_self_model():
    from orion.fcc.mcp_names import ORION_INTROSPECT, mcp_tool

    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    name = mcp_tool(ORION_INTROSPECT, "reading_results")
    tracker.observe(
        {
            "type": "assistant",
            "raw": {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "rr-1",
                            "name": name,
                            "input": {"query": "cabinet"},
                        }
                    ]
                },
            },
        }
    )
    tracker.observe(_tool_result("rr-1", '{"ok": true, "items": []}'))
    assert tracker.source_fetches() == []


def _internal_rows(cmd: str, body: str = "ok\n", tool_use_id: str = "inv-1"):
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    tracker.observe(_bash_use(tool_use_id, cmd))
    tracker.observe(_tool_result(tool_use_id, body))
    return tracker.source_fetches()


def test_one_bash_with_dig_and_psql_yields_one_row_per_invocation():
    """Issue #4506: dig + self-model psql on one line are two invocations."""
    cmd = (
        'python -P -m orion.dig look office; '
        'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1"'
    )
    body = "look: …\n ?column?\n"
    dig, self_model = _internal_rows(cmd, body, "mix-1")
    assert (dig.kind, self_model.kind) == ("dig", "self_model")
    assert "orion.dig look office" in dig.url
    assert self_model.url.startswith("psql ") and "SELECT 1" in self_model.url
    assert {dig.tool_use_id, self_model.tool_use_id} == {"mix-1"}
    assert (dig.invocation_index, self_model.invocation_index) == (0, 1)
    # Neither row claims bytes another command may have produced.
    assert dig.content_chars == self_model.content_chars == 0


def test_one_bash_with_two_digs_yields_two_dig_rows_with_distinct_identity():
    rows = _internal_rows(
        "python -P -m orion.dig know ruperto && python -P -m orion.dig look office"
    )
    assert [r.kind for r in rows] == ["dig", "dig"]
    assert [r.url for r in rows] == [
        "python -P -m orion.dig know ruperto",
        "python -P -m orion.dig look office",
    ]
    assert [(r.tool_use_id, r.invocation_index) for r in rows] == [("inv-1", 0), ("inv-1", 1)]


def test_psql_before_dig_keeps_line_order():
    rows = _internal_rows(
        'psql "$ORION_CURIOSITY_PG_DSN" -At -c "SELECT 1"\n'
        "python -P -m orion.dig know ruperto"
    )
    assert [r.kind for r in rows] == ["self_model", "dig"]
    assert [r.invocation_index for r in rows] == [0, 1]


def test_same_dig_twice_on_one_line_is_two_rows_keyed_by_invocation_index():
    rows = _internal_rows("python -P -m orion.dig know ruperto; python -P -m orion.dig know ruperto")
    assert len(rows) == 2
    assert rows[0].url == rows[1].url
    assert {(r.tool_use_id, r.invocation_index) for r in rows} == {("inv-1", 0), ("inv-1", 1)}


def test_pipe_between_two_digs_counts_both_and_a_pipe_filter_counts_none():
    rows = _internal_rows(
        "python -P -m orion.dig know ruperto 2>&1 | head -40 | python -P -m orion.dig look office | tail -5"
    )
    assert [r.url for r in rows] == [
        "python -P -m orion.dig know ruperto",
        "python -P -m orion.dig look office",
    ]


def test_dig_and_psql_in_a_pipeline_are_two_rows():
    rows = _internal_rows(
        'psql "$ORION_CURIOSITY_PG_DSN" -At -c "SELECT 1" | python -P -m orion.dig know ruperto'
    )
    assert [r.kind for r in rows] == ["self_model", "dig"]


def test_loop_body_counts_each_invocation_site_once():
    """The line is read, not run: a loop's dig is one invocation site."""
    rows = _internal_rows(
        "for p in ruperto juniper; do python -P -m orion.dig know \"$p\"; done; "
        'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1"'
    )
    assert [r.kind for r in rows] == ["dig", "self_model"]
    assert rows[0].url == "python -P -m orion.dig know '$p'"


def test_two_digs_inside_bash_c_are_two_rows():
    rows = _internal_rows(
        "bash -lc 'python -P -m orion.dig know ruperto; python -P -m orion.dig look office'"
    )
    assert [r.url for r in rows] == [
        "python -P -m orion.dig know ruperto",
        "python -P -m orion.dig look office",
    ]


def test_quoted_dig_words_still_do_not_count_per_invocation():
    rows = _internal_rows(
        "printf 'python -P -m orion.dig know x\\n'; python -P -m orion.dig look office"
    )
    assert [r.url for r in rows] == ["python -P -m orion.dig look office"]


def test_failed_bash_with_two_digs_yields_no_rows():
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    tracker.observe(_bash_use("err-1", "python -P -m orion.dig a; python -P -m orion.dig b"))
    tracker.observe(_tool_result("err-1", "boom", is_error=True))
    assert tracker.source_fetches() == []


def test_internal_reads_per_invocation_still_off_when_switch_false(monkeypatch):
    from orion.harness.reading_receipts import INTERNAL_SOURCE_FETCHES_ENV

    monkeypatch.setenv(INTERNAL_SOURCE_FETCHES_ENV, "false")
    tracker = ReadingReceiptTracker(None)
    tracker.observe(_bash_use("off-1", "python -P -m orion.dig a; python -P -m orion.dig b"))
    tracker.observe(_tool_result("off-1", "ok\n"))
    assert tracker.source_fetches() == []


def test_web_fetch_row_serializes_without_invocation_fields():
    """Web-fetch evidence stays byte-identical to before #4506."""
    from orion.schemas.reading import SourceFetchEvidenceV1

    row = SourceFetchEvidenceV1(url="https://example.com/a", tool_name="WebFetch", content_chars=10)
    assert row.model_dump(mode="json") == {
        "url": "https://example.com/a", "tool_name": "WebFetch", "content_chars": 10,
    }


def test_introspect_self_model_row_carries_tool_use_id():
    from orion.fcc.mcp_names import ORION_INTROSPECT, mcp_tool

    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    name = mcp_tool(ORION_INTROSPECT, "curiosity")
    tracker.observe({"type": "assistant", "raw": {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "cur-1", "name": name, "input": {"kind": "focus"}},
    ]}}})
    tracker.observe(_tool_result("cur-1", '{"ok": true}'))
    (row,) = tracker.source_fetches()
    assert (row.kind, row.tool_use_id, row.invocation_index) == ("self_model", "cur-1", 0)


def test_argumentless_introspect_does_not_mint_self_model():
    """Orion r3: bare tool name is not a named query for Epic 1."""
    from orion.fcc.mcp_names import ORION_INTROSPECT, mcp_tool

    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    name = mcp_tool(ORION_INTROSPECT, "curiosity")
    tracker.observe(
        {
            "type": "assistant",
            "raw": {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "tool_use", "id": "bare-1", "name": name, "input": {}}
                    ]
                },
            },
        }
    )
    tracker.observe(_tool_result("bare-1", '{"ok": true, "items": []}'))
    assert tracker.source_fetches() == []


def test_self_model_and_dig_share_invocation_lexing_helpers():
    """Orion r3: one Python truth for command-position (no second lexer copy)."""
    from orion.dig import invocation as inv
    from orion.harness import reading_receipts as rr

    assert rr.shell_tokens is inv.shell_tokens
    assert rr.command_position is inv.command_position


def test_internal_source_fetches_default_is_on_when_env_unset():
    """PR #4665 r2: live runs with the switch on; a recreate without the key
    must not silently close the Epic 1 self-model receipt lane."""
    from orion.harness.reading_receipts import internal_source_fetches_enabled

    assert internal_source_fetches_enabled({}) is True
    assert internal_source_fetches_enabled({"HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED": "false"}) is False


def test_result_chars_is_the_whole_output_of_a_dig_that_ran_alone():
    [row] = _internal_rows("python -P -m orion.dig day-letter 2026-12-19 2", body="part 2 of 3\nwords\n")
    assert row.result_chars == len("part 2 of 3\nwords") and row.content_chars == 0
    assert row.model_dump(mode="json")["result_chars"] == 17


@pytest.mark.parametrize("how", ["sub-agent", "background"])
def test_result_chars_is_left_out_when_the_turn_did_not_receive_the_output(how):
    """A sub-agent's output went to the sub-agent; a background call answers with a notice."""
    use = _bash_use("inv-1", "python -P -m orion.dig day-letter 2026-12-19 2")
    if how == "sub-agent":
        use["raw"]["parent_tool_use_id"] = "task-1"
    else:
        use["raw"]["message"]["content"][0]["input"]["run_in_background"] = True
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    tracker.observe(use)
    tracker.observe(_tool_result("inv-1", "x" * 5000))
    [row] = tracker.source_fetches()
    assert row.result_chars is None


@pytest.mark.parametrize("command", [
    "python -P -m orion.dig day-letter 2026-12-19 2 | head -5",
    "python -P -m orion.dig day-letter 2026-12-19 2 | cat",
    "python -P -m orion.dig day-letter 2026-12-19 1; python -P -m orion.dig day-letter 2026-12-19 2",
    "python -P -m orion.dig day-letter 2026-12-19 2 && cat /tmp/other",
    "python -P -m orion.dig day-letter 2026-12-19 2 &",
    "cd /tmp && python -P -m orion.dig day-letter 2026-12-19 2",
    "python -P -m orion.dig day-letter 2026-12-19 2 > /tmp/x",
    "python -P -m orion.dig day-letter 2026-12-19 2 2>&1",
    "python -P -m orion.dig day-letter 2026-12-19 2\ncat /tmp/other",
    "bash -c 'python -P -m orion.dig day-letter 2026-12-19 2'",
    "python -P -m orion.dig day-letter 2026-12-19 $(echo 2)",
])
def test_result_chars_is_left_out_when_the_output_may_not_be_the_digs_own(command):
    rows = _internal_rows(command, body="x" * 5000)
    assert rows and all(r.result_chars is None and "result_chars" not in r.model_dump(mode="json") for r in rows)


_SQL = 'psql "$ORION_CURIOSITY_PG_DSN" -At -c "SELECT count(*) FROM grammar_acts WHERE a > 1; "'


def test_result_chars_is_the_whole_output_of_one_plain_query():
    """The live check of a merged fix (orion/chores/letter_verify.py) may name a query as its evidence."""
    for command in (_SQL, "PGOPTIONS='-c statement_timeout=5s' " + _SQL):  # the second is the self-report brief's form
        [row] = _internal_rows(command, body="42\n")
        assert (row.kind, row.result_chars) == ("self_model", 2)


@pytest.mark.parametrize("command", [
    _SQL + " | head -1", _SQL + " > /tmp/x", _SQL + "; echo 42", _SQL + " &", "PGOPTIONS=x " + _SQL,
    "PGOPTIONS='-c statement_timeout=5s -c search_path=x' " + _SQL,
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1$(echo 2)"', _SQL + "\n" + _SQL])
def test_result_chars_is_left_out_when_the_output_may_not_be_the_querys_own(command):
    rows = _internal_rows(command, body="42")
    assert rows and all(r.result_chars is None for r in rows)


# --- a sub-agent's reads are not the turn's own ---

SUB_AGENT_STEPS = Path(__file__).parent / "fixtures" / "sub_agent_real_steps_2026-12-23.jsonl"


def _real_sub_agent_steps(*, marked: bool = True):
    """Claude Code 2.1.357's own stream (captured 2026-12-23, the version the governor runs): the turn starts a
    sub-agent, then each runs one Bash command. Only the two commands are swapped for a part of a letter."""
    part = {"echo own-ran": 1, "echo sub-agent-ran": 2}
    for line in SUB_AGENT_STEPS.read_text().splitlines():
        raw = json.loads(line)
        for block in raw["message"]["content"]:
            command = (block.get("input") or {}).get("command")
            if command:
                block["input"]["command"] = f"python -P -m orion.dig day-letter 2026-12-19 {part[command]}"
        if not marked:
            raw.pop("parent_tool_use_id")
        yield {"type": raw["type"], "raw": raw}


def _received(steps):
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    for step in steps:
        tracker.observe(step)
    return {row.url.split()[-1]: row.result_chars for row in tracker.source_fetches()}


def test_a_real_sub_agents_call_is_marked_and_does_not_count_as_the_turns_own():
    steps = list(_real_sub_agent_steps())
    assert [bool(s["raw"]["parent_tool_use_id"]) for s in steps] == [False] * 4 + [True] * 4
    # The turn's own call came before the first mark. The mark seen later still proves whose it was.
    assert _received(steps) == {"1": len("own-ran"), "2": None}


def test_without_claude_codes_mark_no_call_after_a_sub_agent_starts_counts():
    """If Claude Code stops marking a sub-agent's messages, its reads must not turn into the turn's own."""
    assert _received(_real_sub_agent_steps(marked=False)) == {"1": None, "2": None}


def test_an_unmarked_sub_agent_does_not_undo_what_was_read_before_it_started():
    before = [_bash_use("b", "python -P -m orion.dig day-letter 2026-12-19 3"), _tool_result("b", "before")]
    assert _received([*before, *_real_sub_agent_steps(marked=False)]) == {"3": len("before"), "1": None, "2": None}


def test_the_turns_own_reads_count_before_and_after_a_marked_sub_agent():
    dig = "python -P -m orion.dig day-letter 2026-12-19 "
    before = [_bash_use("b", dig + "3"), _tool_result("b", "before")]
    after = [_bash_use("a", dig + "4"), _tool_result("a", "after")]
    got = _received([*before, *_real_sub_agent_steps(), *after])
    assert (got["3"], got["2"], got["4"]) == (len("before"), None, len("after"))
