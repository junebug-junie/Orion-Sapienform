"""Deterministic grounding for FCC reading recommendation receipts.

The model sees tool results while composing its draft, but that does not make
its persistence claims authoritative. This module follows the standard Claude
tool_use/tool_result IDs, validates the server-owned receipt, and supplies the
last gate before draft/final text leaves the harness.
"""
from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlsplit
from uuid import UUID

from orion.cognition.cortex_payload_extract import looks_like_error_text
from orion.dig.invocation import command_position, dig_invocations, is_direct_dig_argv, shell_tokens
from orion.schemas.reading import (
    DurableReadingReceiptV1,
    ReadingRecommendationOutcomeV1,
    ReadingToolBindingV1,
    ReadingToolResultV1,
    SourceFetchEvidenceV1,
    SourceFetchKind,
)
from orion.fcc.mcp_names import CONTEXT_MODE_PLUGIN, ORION_INTROSPECT, ORION_READING, mcp_tool
from orion.introspect.brief import (
    CURIOSITY,
    DREAMS,
    NODE_HISTORY,
    ORION_DAY,
    POWER_ATTRIBUTION,
    QUEUE_CURIOSITY_FOCUS,
    RECORD_CORRECTION,
)
from orion.world_pulse_read.fetch_provenance import fetch_http_error_status
from orion.world_pulse_read.tools import deterministic_reading_request_id
from orion.world_pulse_read.urls import normalize_reading_source

_RECOMMEND_TOOL = mcp_tool(ORION_READING, "recommend_reading")
_CONTEXT_FETCH_TOOL = mcp_tool(CONTEXT_MODE_PLUGIN, "ctx_fetch_and_index")
_INTROSPECT_TOOL_PREFIX = f"mcp__{ORION_INTROSPECT}__"
# Patch A's self-model door: the harness brief names this env var for psql.
_SELF_MODEL_PG_DSN_TOKEN = "ORION_CURIOSITY_PG_DSN"
# Epic 0b emission gate (Orion r2 on PR #4453). It defaulted off until
# prediction's outside_web_fetch.v1 settle was live. That settle is live, and
# the protection for fetches_outside bets now lives in the consumer:
# orion.schemas.reading.is_outside_source_fetch keeps only kind=web_fetch rows
# (prediction turn_self_bets.py). So the default is on (PR #4665); "false"
# still turns internal rows off.
INTERNAL_SOURCE_FETCHES_ENV = "HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED"
# Introspect tools that count as self_model. reading_results is world-facing
# (outside reading corpus) and must not inflate a self_model census.
_SELF_MODEL_INTROSPECT_TOOLS = frozenset({
    CURIOSITY, DREAMS, ORION_DAY, NODE_HISTORY, POWER_ATTRIBUTION,
    RECORD_CORRECTION, QUEUE_CURIOSITY_FOCUS,
})
# Epic 0b receipt census (includes write tools). Do not shrink this for Epic 1.
SELF_MODEL_INTROSPECT_TOOLS = _SELF_MODEL_INTROSPECT_TOOLS


def internal_source_fetches_enabled(environ: Optional[dict] = None) -> bool:
    """Whether dig/self_model rows are recorded into source_fetches."""
    env = environ if environ is not None else os.environ
    return str(env.get(INTERNAL_SOURCE_FETCHES_ENV, "true")).strip().lower() in (
        "1", "true", "yes", "on",
    )
_FETCH_TOOLS = {
    "WebFetch",
    "mcp__firecrawl__scrape",
    "mcp__firecrawl__firecrawl_scrape",
    # Context Mode's URL-bound fetch was observed on the live Unified Chat
    # rail. Its successful result is also direct evidence that this turn
    # contacted the source rather than merely seeing a URL in the prompt.
    _CONTEXT_FETCH_TOOL,
}
# Cap dig/self-model identity strings stored in SourceFetchEvidenceV1.url.
_INTERNAL_QUERY_CHARS = 500


@dataclass
class _Recommendation:
    key: str
    url: str
    expected_request_id: UUID | None
    tool_use_ids: list[str] = field(default_factory=list)
    failure_kind: str = "missing_result"
    receipt: DurableReadingReceiptV1 | None = None


@dataclass
class _PendingCall:
    kind: str
    key: str
    url: str
    tool_name: str = ""
    fetch_kind: SourceFetchKind = "web_fetch"
    # internal_read only: every (kind, query identity) this tool_use ran. For
    # internal_read, url/fetch_kind above only mirror invocations[0]; rows are
    # built from this list.
    invocations: list[tuple[SourceFetchKind, str]] = field(default_factory=list)


def _content_blocks(step: dict[str, Any]) -> list[dict[str, Any]]:
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    if not isinstance(raw, dict):
        return []
    message = raw.get("message") if isinstance(raw.get("message"), dict) else raw
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict)]


def _body_text(body: Any) -> str:
    if isinstance(body, str):
        return body
    if isinstance(body, list):
        return "\n".join(
            str(block.get("text"))
            for block in body
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    return ""


def _failure_kind(text: str) -> str:
    lowered = text.lower()
    return "rpc_timeout" if "timeout" in lowered or "timed out" in lowered else "tool_error"


def _fetch_url(name: str, arguments: Any) -> str | None:
    if not isinstance(arguments, dict):
        return None
    if name not in _FETCH_TOOLS:
        return None
    raw = arguments.get("url")
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else None


# Literal DSNs must not ride in harness_turn_trace as query identity.
_DSN_LITERAL_RE = re.compile(r"postgres(?:ql)?://\S+", re.I)
_PSQL_RE = re.compile(r"(?:.*/)?psql(?:\d+(?:\.\d+)*)?")
# Hook allow: the connection token after quote-stripping, not a longer name
# that merely contains this string (ORION_CURIOSITY_PG_DSN_SUPERUSER).
_EXACT_DSN_TOKEN = "$ORION_CURIOSITY_PG_DSN"
_EXACT_DSN_RE = re.compile(
    r"(?<![A-Za-z0-9_])\$ORION_CURIOSITY_PG_DSN(?![A-Za-z0-9_])"
)
_LONGER_DSN_RE = re.compile(r"\$ORION_CURIOSITY_PG_DSN[A-Za-z0-9_]")
# Read-only formatting. Anything else (connection, file, output) is refused.
_ALLOWED_PSQL_FLAGS = frozenset({
    "-X", "--no-psqlrc",
    "-t", "--tuples-only",
    "-A", "--no-align",
    "-q", "--quiet",
    "--csv",
    # Stall bound on a live chat turn (Orion PR #4533 r3). Exact token only.
    "--set=statement_timeout=5s",
})
_QUERY_FLAGS = frozenset({"-c", "--command"})
_CONN_LONG = frozenset({"--host", "--port", "--dbname", "--username"})
_CONN_SHORT = frozenset({"-h", "-H", "-p", "-d", "-U"})
# Short flags that may be bundled: -At, -XAtq. -c may sit at the end (-Atc).
_ALLOWED_SHORT_LETTERS = frozenset("XtAq")
_SQL_LEAD = re.compile(r"(?is)\A(?:select|with)\b")
# Keyword gate, not a full SQL parser. orion_readonly still enforces real
# writes. These refuse the forms Orion showed still ALLOWing on r3.
_SQL_BLOCKED = re.compile(
    r"(?i)\b(?:"
    r"pg_sleep|pg_cancel_backend|pg_terminate_backend|set_config|"
    r"pg_read_file|pg_read_binary_file|pg_ls_dir|lo_import|lo_export|"
    r"delete|insert|update|truncate|into"
    r")\b"
)
# Epic 0b receipt set (includes write tools). Self-report spawn uses the
# read-only subset below so a scoped turn cannot mint a correction or focus.
_SELF_REPORT_INTROSPECT_TOOLS = frozenset({
    CURIOSITY, DREAMS, ORION_DAY, NODE_HISTORY, POWER_ATTRIBUTION,
})
SELF_REPORT_INTROSPECT_TOOLS = _SELF_REPORT_INTROSPECT_TOOLS


def _clip_query(raw: str) -> str:
    text = " ".join(raw.split())
    if len(text) <= _INTERNAL_QUERY_CHARS:
        return text
    return text[: _INTERNAL_QUERY_CHARS - 1] + "…"


def _scrub_query_identity(raw: str) -> str:
    """Keep the query shape; never persist a literal Postgres URL."""
    return _clip_query(_DSN_LITERAL_RE.sub("postgresql://***", raw))


def _argv_end(tokens: list[str], start: int) -> int:
    """Index just past the argv of the command that starts at ``start``.

    Same span ``_self_model_bash_query`` has always used: stop at a shell
    operator, and keep a ``2>`` file-descriptor digit out of the argv.
    """
    end = start + 1
    while end < len(tokens) and not set(tokens[end]) <= set(";&|()<>"):
        end += 1
    if end < len(tokens) and set(tokens[end]) & set("<>") and tokens[end - 1].isdigit() and end - 1 > start:
        end -= 1
    return end


def _self_model_bash_queries(command: Any) -> list[tuple[int, str]]:
    """Every Bash command that opens the Patch A self-model Postgres door.

    Returns (token index, scrubbed query identity) in line order. Requires a
    ``psql`` in command position whose *own argv* carries the
    ``ORION_CURIOSITY_PG_DSN`` token (Orion r2): ``psql -c "SELECT 1"; echo
    "$ORION_CURIOSITY_PG_DSN"`` must not mint a receipt. One ``psql`` process
    is one entry, even with several ``-c`` queries (one door opening).

    Lexing is ``orion.dig.invocation.shell_tokens`` / ``command_position`` —
    same helpers as dig (Orion r3), so token indexes line up with
    ``dig_invocations``.
    """
    if not isinstance(command, str) or _SELF_MODEL_PG_DSN_TOKEN not in command:
        return []
    tokens = shell_tokens(command)
    if tokens is None:
        return []
    out: list[tuple[int, str]] = []
    for i, tok in enumerate(tokens):
        if not command_position(tokens, i) or not _PSQL_RE.fullmatch(tok):
            continue
        argv = tokens[i:_argv_end(tokens, i)]
        if any(_SELF_MODEL_PG_DSN_TOKEN in part for part in argv):
            out.append((i, _scrub_query_identity(shlex.join(argv))))
    return out


def _self_model_bash_query(command: Any) -> str | None:
    """First self-model ``psql`` on the line (see ``_self_model_bash_queries``)."""
    found = _self_model_bash_queries(command)
    return found[0][1] if found else None


def internal_bash_reads(command: Any) -> list[tuple[SourceFetchKind, str]]:
    """Every dig and self-model invocation one Bash command runs, in line order.

    Issue #4506: one entry per invocation, not one per Bash tool_use. A line
    with two digs, or a dig and a self-model ``psql``, yields two entries. Each
    command word is classified on its own, so a dig is never hidden by a psql
    on the same line, nor the reverse. A loop body counts once (the line is
    read, not run). A dig inside ``bash -c`` counts; a psql inside one does not
    (unchanged from Epic 0b).
    """
    found: list[tuple[int, int, SourceFetchKind, str]] = []
    for order, (pos, invocation) in enumerate(dig_invocations(command)):
        found.append((pos, order, "dig", _scrub_query_identity(invocation)))
    for pos, identity in _self_model_bash_queries(command):
        found.append((pos, 0, "self_model", identity))
    found.sort(key=lambda item: (item[0], item[1]))
    return [(kind, identity) for _, _, kind, identity in found]


def self_model_bash_query(command: Any) -> str | None:
    """Public name for the Epic 0b self-model Bash lex. Same function."""
    return _self_model_bash_query(command)


def _backslash_outside_quotes(command: str) -> bool:
    """True when ``\\`` sits outside quotes, or a quote never closes.

    A backslash inside a double-quoted dig argument is the argument. One
    outside quotes is a shell escape, and the self-report dig allow refuses it.
    """
    i = 0
    n = len(command)
    while i < n:
        c = command[i]
        if c == "\\":
            return True
        if c in "'\"":
            quote = c
            i += 1
            closed = False
            while i < n:
                if quote == '"' and command[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if command[i] == quote:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return True
            continue
        i += 1
    return False


def _dollar_expands(command: str) -> bool:
    """True when ``$`` sits where the shell would expand it.

    Inside single quotes ``$`` is literal, so a quoted want may carry one.
    Outside quotes, or inside double quotes, the shell expands it. An
    unclosed quote refuses.
    """
    i = 0
    n = len(command)
    while i < n:
        c = command[i]
        if c == "\\":
            i += 2
            if i > n:
                return True
            continue
        if c == "'":
            i += 1
            closed = False
            while i < n:
                if command[i] == "'":
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return True
            continue
        if c == '"':
            i += 1
            closed = False
            while i < n:
                if command[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if command[i] == '"':
                    i += 1
                    closed = True
                    break
                if command[i] == "$":
                    return True
                i += 1
            if not closed:
                return True
            continue
        if c == "$":
            return True
        i += 1
    return False


def _unquoted_shell_metachar(command: str) -> bool:
    """True when ``>``, ``<``, or ``|`` sits outside quotes.

    Those are shell redirects and pipes. The same characters inside a quoted
    ``-c`` query are the SQL, not a redirect. An unclosed quote refuses.
    """
    i = 0
    n = len(command)
    while i < n:
        c = command[i]
        if c == "\\":
            i += 2
            if i > n:
                return True
            continue
        if c in "'\"":
            quote = c
            i += 1
            closed = False
            while i < n:
                if quote == '"' and command[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if command[i] == quote:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return True
            continue
        if c in ">|<":
            return True
        i += 1
    return False


def _forbidden_conn_flag(token: str) -> bool:
    """Host, port, database, or user overrides, including attached forms."""
    base = token.split("=", 1)[0]
    if base in _CONN_LONG or base in _CONN_SHORT:
        return True
    return (
        len(token) > 2
        and token.startswith("-")
        and not token.startswith("--")
        and token[1] in "hHpdU"
    )


def _psql_flag_kind(tok: str) -> str | None:
    """``query`` takes the next argv as SQL. ``plain`` is a format flag.

    Bundled shorts are allowed only from ``-X -t -A -q``. ``-c`` may be the
    last letter of that bundle (``-Atc``), because it consumes the next argv.
    """
    if tok in _QUERY_FLAGS:
        return "query"
    if tok in _ALLOWED_PSQL_FLAGS:
        return "plain"
    if len(tok) < 2 or not tok.startswith("-") or tok.startswith("--"):
        return None
    letters = tok[1:]
    if not letters.isalpha():
        return None
    if letters[-1] == "c" and all(ch in _ALLOWED_SHORT_LETTERS for ch in letters[:-1]):
        return "query"
    if all(ch in _ALLOWED_SHORT_LETTERS for ch in letters):
        return "plain"
    return None


def _sql_without_literals(text: str) -> str:
    """Blank out quoted spans so a semicolon inside a string is not a second statement."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in "'\"":
            quote = c
            i += 1
            while i < n:
                if quote == "'" and text[i] == "'" and i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _sql_is_readonly(query: str) -> bool:
    """One SELECT or WITH. No second statement. No session-control functions."""
    text = query.strip()
    if text.endswith(";"):
        text = text[:-1].rstrip()
    if not text or _SQL_LEAD.match(text) is None:
        return False
    body = _sql_without_literals(text)
    if ";" in body or "$$" in body:
        return False
    if _SQL_BLOCKED.search(text):
        return False
    return True


def _backslash_outside_sql(command: str) -> bool:
    """True when ``\\`` sits outside a quoted ``-c`` / ``--command`` argument.

    ``\\y`` and ``E'\\n'`` inside that SQL string are the query. A backslash
    anywhere else is a shell escape or a psql meta-command, and refuses.
    An unclosed quote refuses.
    """
    i = 0
    n = len(command)
    expect_query = False
    while i < n:
        c = command[i]
        if c.isspace():
            i += 1
            continue
        if c in "'\"":
            quote = c
            in_query = expect_query
            expect_query = False
            i += 1
            closed = False
            while i < n:
                if command[i] == "\\":
                    if not in_query:
                        return True
                    i += 2 if quote == '"' and i + 1 < n else 1
                    continue
                if command[i] == quote:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return True
            continue
        start = i
        while i < n and not command[i].isspace() and command[i] not in "'\"":
            if command[i] == "\\":
                return True
            i += 1
        token = command[start:i]
        expect_query = _psql_flag_kind(token) == "query"
    return False


def _psql_argv_ok(argv: list[str]) -> bool:
    """One psql argv: exact DSN token, one or more ``-c`` queries, read-only flags."""
    if not argv or not _PSQL_RE.fullmatch(argv[0]):
        return False
    saw_dsn = False
    saw_query = False
    i = 1
    while i < len(argv):
        tok = argv[i]
        if _forbidden_conn_flag(tok):
            return False
        if tok == _EXACT_DSN_TOKEN:
            if saw_dsn:
                return False
            saw_dsn = True
            i += 1
            continue
        # ``--command=SELECT 1`` is the same contract as ``-c`` / ``--command``
        # plus the next argv (Orion PR #4533 r3).
        if tok.startswith("--command="):
            query = tok.split("=", 1)[1]
            if not query.strip() or not _sql_is_readonly(query):
                return False
            if "`" in query or "$(" in query or "${" in query:
                return False
            saw_query = True
            i += 1
            continue
        kind = _psql_flag_kind(tok)
        if kind == "query":
            if i + 1 >= len(argv):
                return False
            query = argv[i + 1]
            if not query.strip() or query.startswith("-") or query == _EXACT_DSN_TOKEN:
                return False
            if "`" in query or "$(" in query or "${" in query or not _sql_is_readonly(query):
                return False
            saw_query = True
            i += 2
            continue
        if kind == "plain":
            i += 1
            continue
        return False
    return saw_dsn and saw_query


def self_model_bash_only(command: Any) -> bool:
    """Strict Bash allow for the self-report hook. Fail closed.

    The receipt lex (``self_model_bash_query``) is unchanged: it can still
    record a ``psql`` that shares a line with something else. This predicate
    is only the hook. A line is allowed only when every command is ``psql``
    against exactly ``$ORION_CURIOSITY_PG_DSN`` (bare, or single- or
    double-quoted — the shell lex strips the quotes).

    Refused anywhere in the raw text: a backtick, ``$(``, ``${``, or a
    longer env name that merely contains the DSN token. A backslash is
    refused outside the quoted ``-c`` / ``--command`` SQL. Inside that SQL,
    ``\\y`` and ``E'\\n'`` are allowed. The SQL, after trim, must start with
    SELECT or WITH. A second statement (a ``;`` that is not only trailing)
    is refused, as are ``pg_sleep``, ``pg_cancel_backend``,
    ``pg_terminate_backend``, and ``set_config``. Refused outside quotes:
    ``>``, ``>>``, ``<``, and ``|``. Also refused: ``-h`` ``-H`` ``-p``
    ``-d`` ``-U`` and ``--host`` ``--port`` ``--dbname`` ``--username``,
    attached or with ``=``. Bundled shorts are allowed only from
    ``-X -t -A -q``, including ``-At`` and ``-Atc``. Unbalanced quotes refuse.
    """
    if not isinstance(command, str) or not command.strip():
        return False
    if (
        "`" in command
        or "$(" in command
        or "${" in command
        or _backslash_outside_sql(command)
        or _LONGER_DSN_RE.search(command) is not None
        or _EXACT_DSN_RE.search(command) is None
        or _unquoted_shell_metachar(command)
    ):
        return False
    tokens = shell_tokens(command)
    if not tokens:
        return False
    saw = False
    i = 0
    while i < len(tokens):
        if tokens[i] == ";":
            i += 1
            continue
        if not command_position(tokens, i) or not _PSQL_RE.fullmatch(tokens[i]):
            return False
        end = _argv_end(tokens, i)
        if end <= i or not _psql_argv_ok(tokens[i:end]):
            return False
        saw = True
        i = end
        if i < len(tokens) and tokens[i] != ";":
            return False
    return saw


def dig_bash_only(command: Any) -> bool:
    """Strict Bash allow for a line that is one ``python -P -m orion.dig``.

    Fail closed: a backtick, a ``$`` the shell would expand, a backslash
    outside quotes, or an unquoted ``>`` ``<`` or ``|``. The line must be
    one direct dig argv. ``-P`` is required. A second command, including a
    second dig after ``;``, does not pass: ``result_error_lines`` is for
    the whole Bash call, so a compound line cannot say which dig failed
    (issue #4686). ``&&``, a pipe, ``bash -c``, ``python -c``, a missing
    ``-P``, and an env assignment in front do not pass. A ``$`` outside
    single quotes refuses: the shell would expand it before the dig sees
    argv, including ``$ORION_CURIOSITY_PG_DSN``. A ``$`` inside single
    quotes is literal, so a quoted want may carry one.
    """
    if not isinstance(command, str) or not command.strip():
        return False
    if (
        "`" in command
        or _dollar_expands(command)
        or _backslash_outside_quotes(command)
        or _unquoted_shell_metachar(command)
    ):
        return False
    tokens = shell_tokens(command)
    if not tokens or ";" in tokens:
        return False
    if not command_position(tokens, 0):
        return False
    end = _argv_end(tokens, 0)
    return end == len(tokens) and is_direct_dig_argv(tokens)


def self_report_bash_allowed(command: Any) -> bool:
    """Bash the self-report hook allows: strict self-model psql, or dig only."""
    return self_model_bash_only(command) or dig_bash_only(command)


def _introspect_query(name: str, arguments: Any) -> str | None:
    """Named query identity for a self-facing introspect call, or None.

    Epic 1 wants a named dig/query. A bare tool name with empty arguments is
    not a named query (Orion r3) — do not mint a self_model row for it.
    """
    if not isinstance(arguments, dict) or not arguments:
        return None
    try:
        payload = json.dumps(arguments, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = str(arguments)
    if not str(payload).strip() or payload in ("{}", "null"):
        return None
    return _clip_query(f"{name} {payload}")


def _is_self_model_introspect(name: str) -> bool:
    """True for allowlisted self-facing introspect tools (not reading_results)."""
    return name in _SELF_MODEL_INTROSPECT_TOOLS
def _url_identity(raw: str) -> tuple[str, str, str, str] | None:
    try:
        parts = urlsplit(raw)
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return None
    if not parts.scheme or not parts.hostname:
        return None
    path = parts.path.rstrip("/") or "/"
    return parts.scheme.lower(), f"{parts.hostname.lower()}{port}", path, parts.query


def _same_source(left: str, right: str) -> bool:
    return _url_identity(left) == _url_identity(right)


def _has_source_content(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(_has_source_content(item) for item in value)
    if isinstance(value, dict):
        return any(
            _has_source_content(value.get(key))
            for key in ("markdown", "content", "html", "text", "data")
        )
    return False


# Claude Code's WebFetch answers a cross-host redirect with a notice telling
# the model to fetch the new URL; it is not is_error, and it carries none of
# the page. It must not count as having read the source.
_WEBFETCH_NON_CONTENT_PREFIXES = ("redirect detected",)

# Largest tool_result text carried to Hub for retention (Python chars). A
# longer body is not retained at all rather than cut: a truncated text would
# hash and quote-check as if it were what the model saw. WebFetch digests are
# a few KB; this bounds a large firecrawl scrape on the bus and in the durable
# run state.
MAX_RETAINED_FETCH_CHARS = 65536


def retained_fetch_text(body: str) -> str | None:
    """The exact text to retain for a usable fetch, or None when over the cap."""
    text = body.strip()
    return text if 0 < len(text) <= MAX_RETAINED_FETCH_CHARS else None


def _usable_fetch_result(tool_name: str, body: str) -> bool:
    if not body.strip():
        return False
    if tool_name == "WebFetch" and body.lstrip().lower().startswith(
        _WEBFETCH_NON_CONTENT_PREFIXES
    ):
        return False
    if tool_name == _CONTEXT_FETCH_TOOL:
        # A cache hit explicitly tells the model to use ctx_search and does
        # not contact or reveal the source in this turn.
        return not body.lstrip().lower().startswith("cached:")
    if not tool_name.startswith("mcp__firecrawl__"):
        return True
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return True
    if not isinstance(payload, dict):
        return False
    if "success" in payload and payload["success"] is not True:
        return False
    return _has_source_content(payload)


class ReadingReceiptTracker:
    """Collect and aggregate recommendation attempts from raw FCC steps."""

    def __init__(
        self,
        binding: ReadingToolBindingV1 | None,
        *,
        retain_text: bool = False,
        record_internal_reads: bool | None = None,
    ) -> None:
        self.binding = binding
        self.retain_text = retain_text
        # None → env gate (default on). Tests pass True explicitly.
        self.record_internal_reads = (
            internal_source_fetches_enabled()
            if record_internal_reads is None
            else bool(record_internal_reads)
        )
        self._pending: dict[str, _PendingCall] = {}
        self._recommendations: dict[str, _Recommendation] = {}
        self._successful_fetch_urls: list[str] = []
        self._successful_fetches: list[SourceFetchEvidenceV1] = []
        self._anonymous_id = 0

    def observe(self, step: dict[str, Any]) -> None:
        for block in _content_blocks(step):
            block_type = str(block.get("type") or "")
            if block_type == "tool_use":
                self._observe_tool_use(block)
            elif block_type == "tool_result":
                self._observe_tool_result(block)

    def _tool_use_id(self, block: dict[str, Any]) -> str:
        raw = block.get("id")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        self._anonymous_id += 1
        return f"missing-tool-use-id-{self._anonymous_id}"

    def _observe_tool_use(self, block: dict[str, Any]) -> None:
        name = str(block.get("name") or "")
        arguments = block.get("input")
        tool_use_id = self._tool_use_id(block)
        if name == _RECOMMEND_TOOL:
            args = arguments if isinstance(arguments, dict) else {}
            raw_url = str(args.get("url") or "").strip()
            why_now = str(args.get("why_now") or "")
            try:
                url = normalize_reading_source(raw_url)
            except ValueError:
                url = raw_url
            expected: UUID | None = None
            if self.binding is not None and url and why_now:
                expected = deterministic_reading_request_id(
                    self.binding, url=url, why_now=why_now
                )
            key = str(expected) if expected is not None else f"{url}\n{why_now}"
            recommendation = self._recommendations.setdefault(
                key,
                _Recommendation(key=key, url=url, expected_request_id=expected),
            )
            recommendation.tool_use_ids.append(tool_use_id)
            self._pending[tool_use_id] = _PendingCall("recommend", key, url)
            return
        fetch_url = _fetch_url(name, arguments)
        if fetch_url:
            self._pending[tool_use_id] = _PendingCall(
                "fetch", tool_use_id, fetch_url, tool_name=name, fetch_kind="web_fetch"
            )
            return
        # Epic 0b: dig / self-model reads share source_fetches with web fetches.
        # Gated by HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED (default on). The
        # kind filter in is_outside_source_fetch keeps these rows out of
        # prediction's fetches_outside grades.
        # Issue #4506: one internal row per invocation. A Bash tool_use with
        # two digs, or a dig and a self-model psql, yields two rows that share
        # tool_use_id and differ by invocation_index (and usually by url).
        if not self.record_internal_reads:
            return
        if name == "Bash":
            args = arguments if isinstance(arguments, dict) else {}
            reads = internal_bash_reads(args.get("command"))
            if reads:
                self._pending[tool_use_id] = _PendingCall(
                    "internal_read",
                    tool_use_id,
                    reads[0][1],
                    tool_name=name,
                    fetch_kind=reads[0][0],
                    invocations=reads,
                )
                return
        if _is_self_model_introspect(name):
            identity = _introspect_query(name, arguments)
            if identity is None:
                return
            query = _scrub_query_identity(identity)
            self._pending[tool_use_id] = _PendingCall(
                "internal_read",
                tool_use_id,
                query,
                tool_name=name,
                fetch_kind="self_model",
                invocations=[("self_model", query)],
            )

    def _observe_tool_result(self, block: dict[str, Any]) -> None:
        raw_id = block.get("tool_use_id")
        if not isinstance(raw_id, str):
            return
        pending = self._pending.pop(raw_id, None)
        if pending is None:
            return
        body = _body_text(block.get("content"))
        if pending.kind == "fetch":
            if not block.get("is_error") and _usable_fetch_result(
                pending.tool_name, body
            ):
                # An HTTP error notice is still reported (Hub judges it, and the
                # trace keeps the record), but it is not a read of the source.
                if fetch_http_error_status(pending.tool_name, body.strip()) is None:
                    self._successful_fetch_urls.append(pending.url)
                self._successful_fetches.append(
                    SourceFetchEvidenceV1(
                        url=pending.url,
                        tool_name=pending.tool_name,
                        content_chars=len(body.strip()),
                        kind="web_fetch",
                        # The raw tool_result, never model prose (#2497 evidence).
                        content_text=retained_fetch_text(body) if self.retain_text else None,
                    )
                )
            return
        if pending.kind == "internal_read":
            # Epic 0b: a successful *invocation* receipt — tool ran (not
            # is_error) and returned a body. Dig "no matches" / zero-row psql
            # still count: Epic 1 asks whether a named dig/query appeared, not
            # whether rows were rich. Never retain content_text (result rows
            # can name people; command identity is scrubbed separately).
            # Do not put these in _successful_fetch_urls (reading source_read).
            # One row per command site (#4506). The tool_result is one body for
            # the whole Bash call and cannot be split by command, so internal
            # rows carry content_chars=0 rather than bytes another command may
            # have produced (Orion r1 on PR #4665). Not None: an older Hub
            # validates content_chars as a required int inside HarnessRunV1.
            # A row means "this command site ran in a Bash call that returned
            # output without is_error", not "this command succeeded": a failed
            # psql piped through head exits 0 and still mints its row.
            if not block.get("is_error") and body.strip():
                error_lines = sum(
                    1 for line in body.splitlines() if looks_like_error_text(line)
                )
                for index, (fetch_kind, query) in enumerate(pending.invocations):
                    self._successful_fetches.append(
                        SourceFetchEvidenceV1(
                            url=query,
                            tool_name=pending.tool_name,
                            content_chars=0,
                            kind=fetch_kind,
                            content_text=None,
                            tool_use_id=raw_id,
                            invocation_index=index,
                            result_error_lines=error_lines,
                        )
                    )
            return

        recommendation = self._recommendations[pending.key]
        if block.get("is_error"):
            recommendation.failure_kind = _failure_kind(body)
            return
        try:
            payload = json.loads(body)
            response = ReadingToolResultV1.model_validate(payload)
            if not response.ok:
                recommendation.failure_kind = _failure_kind(response.error or body)
                return
            if response.error is not None:
                raise ValueError("successful receipt cannot also contain an error")
            receipt = DurableReadingReceiptV1.model_validate(response.result)
            if (
                recommendation.expected_request_id is None
                or receipt.request_id != recommendation.expected_request_id
            ):
                raise ValueError("receipt request ID does not match the bound call")
        except (ValueError, TypeError, json.JSONDecodeError):
            recommendation.failure_kind = "malformed_receipt"
            return
        recommendation.receipt = receipt

    def source_fetches(self) -> list[SourceFetchEvidenceV1]:
        """Every web-fetch, dig, or self-model tool call this turn whose
        tool_result carried a body (same rule ``outcomes()`` uses for
        ``source_read`` on web fetches, except that a WebFetch HTTP error
        notice is reported here but is not ``source_read``; Hub's
        read_evidence.py rejects it from the text). Dig / self-model rows use
        ``kind`` so Epic 1 can query them without treating them as outside
        fetches. Tool-trace evidence, not model prose -- see
        SourceFetchEvidenceV1."""
        return list(self._successful_fetches)

    def outcomes(self) -> list[ReadingRecommendationOutcomeV1]:
        outcomes: list[ReadingRecommendationOutcomeV1] = []
        for recommendation in self._recommendations.values():
            source_read = any(
                _same_source(recommendation.url, fetched)
                for fetched in self._successful_fetch_urls
            )
            if recommendation.receipt is not None:
                outcomes.append(
                    ReadingRecommendationOutcomeV1(
                        tool_use_ids=recommendation.tool_use_ids,
                        attempt_count=len(recommendation.tool_use_ids),
                        url=recommendation.url,
                        acceptance="accepted",
                        request_id=recommendation.receipt.request_id,
                        status=recommendation.receipt.status,
                        duplicate=recommendation.receipt.duplicate,
                        source_read=source_read,
                    )
                )
            else:
                outcomes.append(
                    ReadingRecommendationOutcomeV1(
                        tool_use_ids=recommendation.tool_use_ids,
                        attempt_count=len(recommendation.tool_use_ids),
                        url=recommendation.url,
                        acceptance="unknown",
                        source_read=source_read,
                        failure_kind=recommendation.failure_kind,
                    )
                )
        return outcomes


def _receipt_line(item: ReadingRecommendationOutcomeV1) -> str:
    if item.duplicate == "already_read":
        return (
            f"Not read again: `{item.url}` was already read, so this request was blocked "
            f"as a duplicate by design (request_id `{item.request_id}`; earlier read "
            f"status: `{item.status}`)."
        )
    return (
        "Reading recommendation accepted with durable request_id "
        f"`{item.request_id}`; current status: `{item.status}`."
    )


def _unread_caveat(url: str) -> str:
    return f"I did not read that source during this turn. (`{url}`)"


def enforce_reading_receipt_grounding(
    text: str, outcomes: list[ReadingRecommendationOutcomeV1]
) -> str:
    """Return text whose persistence and content claims cannot exceed evidence.

    Any unresolved recommendation causes a deterministic receipt-only response.
    This makes semantically novel false-success wording harmless without trying
    to maintain an ever-growing phrase blacklist. An accepted recommendation
    proves only that the queue write happened -- it says nothing about whether
    the model actually read the source this turn, so an accepted-but-unread
    recommendation still gets the same "did not read" caveat a failed one does.
    """

    if not outcomes:
        return text
    unknown = [item for item in outcomes if item.acceptance == "unknown"]
    receipts = [item for item in outcomes if item.acceptance == "accepted"]
    receipt_lines = [_receipt_line(item) for item in receipts]
    if not unknown:
        footer_lines = [line for line in receipt_lines if line not in text]
        for item in receipts:
            if item.source_read:
                continue
            caveat = _unread_caveat(item.url)
            if caveat not in text and caveat not in footer_lines:
                footer_lines.append(caveat)
        footer = "\n".join(footer_lines)
        return f"{text.strip()}\n\n{footer}".strip() if footer else text.strip()

    failure_lines: list[str] = []
    for item in unknown:
        attempts = f" after {item.attempt_count} attempts" if item.attempt_count > 1 else ""
        failure_lines.append(
            f"The reading recommendation for `{item.url}` was not confirmed by a "
            f"durable receipt{attempts}; acceptance is unknown."
        )
        if not item.source_read:
            failure_lines.append(_unread_caveat(item.url))
    return "\n".join([*receipt_lines, *failure_lines])
