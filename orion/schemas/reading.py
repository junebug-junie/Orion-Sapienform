"""Reading ingress contracts. Provenance is supplied by runtime bindings."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, TypeAdapter, field_validator, model_serializer, model_validator

from orion.schemas.introspect import MAX_ITEMS, QUERY_CAP, normalize_query

_HTTP_URL = TypeAdapter(HttpUrl)

ReadingContext = Literal["unified_chat", "curiosity", "world_pulse", "operator"]
ReadingStatus = Literal[
    "queued",
    "started",
    "stage1_completed",
    "stage2_started",
    "landing_pending",
    "completed",
    "failed",
    "skipped",
    "not_found",
]


class ReadingRequestedV1(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID = Field(default_factory=uuid4)
    # An HTTP(S) URL, or an internal document ``file:///abs/path[?sha256=<hex>]``
    # (orion/world_pulse_read/documents.py). Hub pins the sha256 at acceptance.
    url: str = Field(min_length=1, max_length=8192)
    requested_by: Literal["juniper", "orion", "world_pulse"]
    invocation_context: ReadingContext
    why_now: str = Field(default="", max_length=4000)
    title: str = Field(default="", max_length=1000)
    parent_run_id: str | None = None
    parent_trace_id: str | None = None
    requested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    root_request_id: UUID | None = None
    parent_request_id: UUID | None = None

    @field_validator("url", mode="before")
    @classmethod
    def _source(cls, value: Any) -> str:
        raw = str(value).strip()
        if raw.lower().startswith("file:"):
            if not raw.startswith("file:///") or any(ord(c) < 32 or c.isspace() for c in raw):
                raise ValueError("document source must be file:///<absolute path>")
            return raw
        return str(_HTTP_URL.validate_python(raw))

    @model_validator(mode="after")
    def coherent_provenance(self):
        expected = {
            "unified_chat": "juniper", "curiosity": "orion",
            "world_pulse": "world_pulse", "operator": "juniper",
        }
        if self.requested_by != expected[self.invocation_context]:
            raise ValueError("requester does not match the runtime binding")
        if self.requested_at.tzinfo is None:
            raise ValueError("requested_at must include a timezone")
        return self


class ReadingToolBindingV1(BaseModel):
    """Server-authored turn context; never part of model tool arguments."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    invocation_context: Literal["unified_chat", "curiosity"]
    parent_run_id: str
    parent_trace_id: str


class RecommendReadingArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(min_length=1, max_length=8192)
    why_now: str = Field(min_length=1, max_length=4000)


class ReadingStatusArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID | None = None
    url: str | None = Field(default=None, min_length=1, max_length=8192)

    @model_validator(mode="after")
    def one_selector(self):
        if (self.request_id is None) == (self.url is None):
            raise ValueError("reading_status requires exactly one of request_id or url")
        return self


class ReadingToolRequestV1(BaseModel):
    """Internal ephemeral RPC. Only its post-commit reply proves acceptance."""
    model_config = ConfigDict(extra="forbid")
    operation: Literal["recommend_reading", "reading_status", "reading_result"]
    request: ReadingRequestedV1 | None = None
    request_id: UUID | None = None
    url: str | None = Field(default=None, min_length=1, max_length=8192)
    query: str | None = Field(default=None, min_length=1, max_length=QUERY_CAP)
    limit: int | None = Field(default=None, ge=1, le=MAX_ITEMS)
    since: datetime | None = None

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: Any) -> Any:
        return normalize_query(value)

    @model_validator(mode="after")
    def operation_arguments(self):
        if self.operation == "recommend_reading":
            if self.request is None or self.request_id is not None or self.url is not None:
                raise ValueError("recommend_reading requires only request")
        elif self.operation == "reading_status":
            if self.request is not None or (self.request_id is None) == (self.url is None):
                raise ValueError("reading_status requires exactly one of request_id or url")
        else:
            if self.request is not None:
                raise ValueError("reading_result never carries a reading request")
            if self.request_id is not None and self.url is not None:
                raise ValueError("reading_result takes at most one of request_id or url")
            if self.query is not None and (self.request_id is not None or self.url is not None):
                raise ValueError("reading_result query cannot be combined with request_id or url")
            if self.since is not None:
                if self.since.tzinfo is None:
                    raise ValueError("since must include a timezone")
                if self.request_id is not None or self.url is not None:
                    raise ValueError("since applies only to recent reads")
        if self.operation != "reading_result" and (
            self.limit is not None or self.since is not None or self.query is not None
        ):
            raise ValueError(f"{self.operation} takes no limit, since, or query")
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_result_selectors(self, handler):
        # A Hub predating reading_result forbids unknown keys, even null ones;
        # keep recommend/status payloads byte-compatible with it.
        data = handler(self)
        for key in ("limit", "since", "query"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ReadingToolResultV1(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class ReadingStatusReceiptV1(BaseModel):
    """Minimum typed status returned by the server-owned Postgres queue."""

    model_config = ConfigDict(extra="allow")
    request_id: UUID | None
    status: ReadingStatus
    seed_id: str | None = Field(default=None, min_length=1)
    # Set when this request was folded into another read of the same URL.
    # already_read: that read already finished, so the URL is not read again.
    duplicate: Literal["already_read", "already_queued"] | None = None

    @model_validator(mode="after")
    def found_request_id(self):
        if self.request_id is None and self.status != "not_found" and self.seed_id is None:
            raise ValueError("found reading status requires request_id or legacy seed_id")
        return self


class DurableReadingReceiptV1(ReadingStatusReceiptV1):
    """A row-backed receipt. ``not_found`` can never prove acceptance."""

    request_id: UUID
    status: Literal[
        "queued",
        "started",
        "stage1_completed",
        "stage2_started",
        "landing_pending",
        "completed",
        "failed",
        "skipped",
    ]
    seed_id: str = Field(min_length=1)


class ReadingRecommendationOutcomeV1(BaseModel):
    """Deterministic FCC grounding derived from one recommendation tool round-trip."""

    model_config = ConfigDict(extra="forbid")
    tool_use_ids: list[str] = Field(min_length=1)
    attempt_count: int = Field(ge=1)
    url: str
    acceptance: Literal["accepted", "unknown"]
    request_id: UUID | None = None
    status: ReadingStatus | None = None
    duplicate: Literal["already_read", "already_queued"] | None = None
    source_read: bool = False
    failure_kind: Literal[
        "tool_error", "rpc_timeout", "malformed_receipt", "missing_result"
    ] | None = None

    @model_validator(mode="after")
    def coherent_outcome(self):
        if self.attempt_count != len(self.tool_use_ids):
            raise ValueError("reading attempt count must match tool use IDs")
        if self.acceptance == "accepted":
            if self.request_id is None or self.status in (None, "not_found"):
                raise ValueError("accepted reading outcome requires a durable receipt")
            if self.failure_kind is not None:
                raise ValueError("accepted reading outcome cannot carry a failure kind")
        elif self.request_id is not None or self.status is not None or self.failure_kind is None:
            raise ValueError("unknown reading outcome requires only a failure kind")
        return self


SourceFetchKind = Literal["web_fetch", "dig", "self_model"]


class SourceFetchEvidenceV1(BaseModel):
    """One tool-trace read in an FCC turn that returned usable content.

    Derived by the harness from raw tool_use/tool_result pairs
    (orion/harness/reading_receipts.py), never from model prose: a model can
    write "I fetched the page" without having done so (live 2026-09-25,
    world-pulse seed finding:60d59b10...:9b084fc0f1583da0 -- zero tool calls,
    marked done). ``content_chars`` is the length of the tool_result text the
    model actually received (for WebFetch that is the fetch tool's own digest
    of the page, not raw HTML bytes).

    ``kind`` separates outside web reads from internal dig / self-model reads
    (cognition-walls Epic 0b). World-pulse Stage 1 still filters by host on
    ``url``; ``turn.self.fetches_outside`` settles only ``web_fetch``. For dig
    rows, ``url`` holds the normalized ``python -m orion.dig ...`` command. For
    self-model rows it holds a query identity: a ``psql`` argv that itself
    carries ``$ORION_CURIOSITY_PG_DSN``, or an allowlisted self-facing
    ``mcp__orion-introspect__*`` tool (not ``reading_results``, which is
    world-facing). Emission is gated by
    ``HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED`` (default off).

    Internal rows are one per static command site (issue #4506), read from the
    command text, not counted at run time: a Bash call that runs two digs, or
    a dig and a self-model psql, gives two rows. They share ``tool_use_id``
    and differ by ``invocation_index`` (0-based, line order), so
    (``tool_use_id``, ``invocation_index``) is the row identity even when two
    sites have the same text. Known asymmetries of the command-site unit: a
    loop body counts once however many times it runs; one ``psql`` with several
    ``-c`` queries counts once; a dig inside ``bash -c`` counts, a psql inside
    ``bash -c`` does not. A row means the site ran inside a Bash call whose
    tool_result was non-empty and not ``is_error``; it does not prove that
    command succeeded (a failed psql piped through ``head`` exits 0).
    Internal rows carry ``content_chars=0``: one Bash output cannot be split
    by command. Web-fetch rows leave both identity fields unset.

    Nested inside HarnessRunV1, which Hub parses on every unified turn, so this
    stays default ``extra`` (ignore) on purpose: a later producer-side field
    must never make an older Hub reject the whole run.
    """

    url: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    content_chars: int = Field(ge=0)
    kind: SourceFetchKind = "web_fetch"
    # sha256 of the exact text Hub retained for this read, a key into
    # ``reading_document_snapshot``. A Hub-captured document snapshot (source
    # text) since documents shipped; a web fetch's tool_result text (the fetch
    # tool's digest, never the verbatim page) since 2026-10-10 -- see
    # ``fetch_representation`` for which is which. Always computed by Hub.
    content_sha256: str | None = None
    # TRANSPORT ONLY, harness -> Hub: the tool_result text the model received
    # (orion/harness/reading_receipts.py), so Hub can retain it. Hub stores it
    # content-addressed and drops it before persisting the handoff
    # (orion/world_pulse_read/fetch_text.py); it never rides in a stored
    # handoff or a Stage 2 prompt's handoff JSON.
    content_text: str | None = None
    # Internal (dig / self_model) rows only, issue #4506: the Claude tool_use
    # this invocation ran in, and its 0-based position on that command line.
    tool_use_id: str | None = None
    invocation_index: int | None = Field(default=None, ge=0)
    # Internal rows only (PR #4665 Orion r3): how many lines of the whole Bash
    # call's output read as an error by the repo's one error-text check
    # (looks_like_error_text). Shared by every row of that call, like
    # content_chars. A coarse signal until issue #4686: 0 does not prove each
    # site succeeded (argparse "usage: ... error:" lines are not matched), and
    # a positive count does not say which site failed.
    result_error_lines: int | None = Field(default=None, ge=0)
    # Internal rows only: how many characters of output came back, blank space at both ends left out. Set only
    # when this command was the whole Bash call (no pipe, redirect or second command), so the output is its own.
    # Hub's letter chore checks it against the length of the part it asked for (orion/chores/letter_chore.py).
    result_chars: int | None = Field(default=None, ge=0)

    @model_serializer(mode="wrap")
    def _omit_unset_sha(self, handler):
        # Web-fetch evidence stays byte-identical to what it was before documents
        # and before Epic 0b's ``kind`` field (default omitted).
        data = handler(self)
        for key in (
            "content_sha256", "content_text", "tool_use_id", "invocation_index",
            "result_error_lines", "result_chars",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        if data.get("kind") == "web_fetch":
            data.pop("kind", None)
        return data


def is_outside_source_fetch(item: SourceFetchEvidenceV1 | dict[str, Any] | Any) -> bool:
    """True when this evidence row is an outside web fetch (not dig/self-model).

    Missing ``kind`` (pre-Epic-0b rows) counts as outside. Used by
    ``turn.self.fetches_outside`` settle so digs do not fake an outside lookup.
    """
    if isinstance(item, dict):
        kind = item.get("kind")
    else:
        kind = getattr(item, "kind", None)
    return kind in (None, "", "web_fetch")


class ReadingLifecycleV1(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request: ReadingRequestedV1
    seed_id: str
    stage: Literal["started", "stage1_completed", "stage1_failed", "stage2_started", "stage2_completed", "stage2_failed", "landing_completed", "resonance_started", "resonance_completed", "resonance_failed"]
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    trace_id: str | None = None
    error: str | None = None
