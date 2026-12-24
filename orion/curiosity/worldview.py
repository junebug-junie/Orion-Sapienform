"""Read side of `orion_worldview` -- Orion's own graph, which Hub never writes.

THE ASYMMETRY IS THE DESIGN, not an accident of who got there first. Orion
writes this graph directly, in-turn, with real Cypher over a FalkorDB ACL that
grants it `GRAPH.QUERY` on `orion_worldview` and only `GRAPH.RO_QUERY` on the
Juniper-curated Atlas (`orion_substrate`). Hub reads it back and never writes a
node: every query in this module goes out as `GRAPH.RO_QUERY`, so a bug here
cannot corrupt Orion's space even though Hub connects as the unrestricted
`default` user. The one write Hub does make is `ACL SETUSER`, which grants that
access rather than using it -- see `assert_orion_acl`.

WHY HUB CONNECTS AS `default` AND ORION DOES NOT. FalkorDB's `default` user is
`nopass ~* &* +@all` on this host, so Hub needs no credential and Orion's
credential is the whole boundary. Confirmed live 2026-08-26 as `orion_curiosity`:
`GRAPH.QUERY orion_substrate "CREATE (:Tmp)"` -> `NOPERM No permissions to
access a key`, and `GRAPH.RO_QUERY orion_substrate "CREATE (:Tmp)"` -> refused
as a read-only command. Two independent refusals on the one graph Orion must
not corrupt.

WHAT HUB READS, AND WHY EACH ONE EARNS ITS QUERY.

  open priors      what orders the next run's presentation. Uncertainty
                   orders it; Orion still chooses. See `read_priors`.
  last TurnOutcome how a decision made INSIDE the turn crosses the boundary.
                   Absence is a safe default: no node means no continuation
                   and no outreach. See `read_turn_outcome`.
  recently settled priors Orion has CLOSED. This replaces a hint that used to
                   read the journal's title column and was dead from the day it
                   shipped -- see `study_material.py` where it used to live for
                   the full account of why a prose heuristic was the wrong
                   source and structure Orion authored is the right one.
  own concepts     the `:Concept` nodes Orion coined, most-linked first, so a
                   run reuses one instead of coining it again. See
                   `CONCEPTS_CYPHER`.
  run footprint    what Orion actually wrote this run, counted by label. This
                   is the inspectable evidence behind the journal's claim that
                   a run formed structure -- AGENTS.md 0A's no-empty-shell
                   clause applied to a graph instead of to prose. See
                   `read_run_footprint`.

NO PARAMETERS, DELIBERATELY. FalkorDB takes query parameters through a `CYPHER
k=v ` prefix string, which is string interpolation with extra steps. Every
query here is static except for a `run_id`, which is validated against
`_RUN_ID_RE` before it is ever put in a query string -- so there is no
injection surface to route around rather than a sanitiser to trust.

FLOATS COME BACK AS STRINGS. With `decode_responses=True`, FalkorDB returns
doubles as decimal strings (`'0.55'`, not `0.55`) -- confirmed live against
this deployment. Every numeric read goes through `_as_float`/`_as_int`, which
is why a prior whose confidence Orion wrote as a string still reads correctly.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timezone
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional, Sequence

from orion.curiosity.returned_bets import BeliefBets
from orion.curiosity.value import valid_confidence

logger = logging.getLogger("orion.curiosity.worldview")

# Orion's runs are named by `uuid4().hex[:12]` in the Hub loop. Anything else
# never reaches a query string.
_RUN_ID_RE = re.compile(r"^[0-9a-f]{6,32}$")

# Node labels Orion is asked to use. Named here, in the prompt, and in the
# reader -- three places, one contract, stated once in `PROMPT_SCHEMA` below so
# the prompt cannot drift away from what this module can actually read back.
LABEL_PRIOR = "Prior"
LABEL_CONCEPT = "Concept"
LABEL_FINDING = "Finding"
LABEL_HOP = "Hop"
LABEL_TURN_OUTCOME = "TurnOutcome"
LABEL_INVESTIGATION_ROLE = "InvestigationRole"
LABEL_REVIEW_ROLE = "ReviewRole"

STATUS_OPEN = "open"
STATUS_SUPPORTED = "supported"
STATUS_REVISED = "revised"
STATUS_REFUTED = "refuted"
STATUS_RETIRED = "retired_unresolvable"

# A PRIOR IS LIVE UNTIL ORION EXPLICITLY CLOSES IT.
#
# `supported` and `revised` are what a TEST returned, not a decision to stop
# holding the belief -- a claim at confidence 0.85 after one test is not
# settled, and `revised` means the claim itself just changed, which is the most
# live a prior can be. Only `refuted` ("this is wrong") and
# `retired_unresolvable` ("I cannot answer this with what I can reach") are
# Orion saying it is done.
#
# This was a real outage of the accumulation loop, not a hypothetical: on
# 2026-08-27 run `7736d5271d97` tested its one inherited prior and revised it,
# and run `0a14e9531089` four hours later was offered `priors=0/0` because the
# reader asked for `status = 'open'` only. Every prior Orion had ever formed
# was invisible to it, and its own new prior was written `supported` on
# formation -- born already deleted from its future. Confidence could not move
# a second time because nothing came back to be tested twice.
#
# Defined as the COMPLEMENT of closed, not as a list of live statuses, so a
# status Orion typos reads as live. Losing a belief to a spelling mistake is
# the worse failure: re-litigation is already bounded by `stale_after`, and a
# stale prior is still shown with an explicit retire option.
CLOSED_STATUSES = (STATUS_REFUTED, STATUS_RETIRED)


class WorldviewUnavailable(RuntimeError):
    """The graph could not be reached or answered. Distinct from empty."""


def _as_float(value: Any) -> Optional[float]:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value)) if value is not None else default
    except (TypeError, ValueError, OverflowError):  # "inf" is a float, not an int
        return default


def _stamp_ms(value: Any) -> Optional[int]:
    """Epoch ms from an int, a numeric string, or an ISO timestamp.

    Orion hand-writes `written_at` and the prompt asks for `timestamp()`, but
    run `32b42392f495` wrote ISO. Reading that as missing is what let a run that
    HAD written an outcome be labelled as having died before writing one.
    """
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):  # "inf" is a float, not an int
        pass
    try:
        parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def _as_bool(value: Any) -> bool:
    """FalkorDB booleans survive as real bools; strings are Orion's mistake.

    Accepting `"true"` here is not laxity -- Orion writes this Cypher by hand
    and a quoted boolean is the single likeliest typo. What is NOT accepted is
    anything unrecognised: it reads as False, so a malformed decision fails
    closed (no continuation, no outreach) rather than opening a turn or
    interrupting Juniper on a value nobody can interpret.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _clip(text: Any, limit: int = 240) -> str:
    value = str(text or "").strip().replace("\n", " ")
    return value[:limit].rstrip() + "…" if len(value) > limit else value


@dataclass(frozen=True)
class Prior:
    """A claim Orion holds about its world that could turn out to be wrong."""

    prior_id: str
    claim: str
    confidence: Optional[float]
    status: str
    times_tested: int
    formed_from: str = ""
    last_tested_at: str = ""
    # True when the pick came from a coverage slot, not from the uncertainty order. Recorded in
    # the offer log so the order experiment can tell the two apart.
    coverage: bool = False
    strain_note: str = ""
    # Graded bets that named this belief ("3 held, 1 missed"), and the note of a lost one that brought it back
    # with the run that placed it (orion/curiosity/returned_bets.py).
    bets: str = ""
    lost_bet_note: str = ""
    lost_bet_run_id: str = ""

    @property
    def uncertainty(self) -> float:
        """0.0 = maximally uncertain. Used only to ORDER the presentation.

        A prior with no usable confidence sorts as maximally uncertain, the
        honest reading of "Orion never said how sure it was". Usable is
        `valid_confidence`'s rule -- the one the spend log scores with -- so a
        1.7 or a NaN is re-offered for testing instead of buried as Orion's
        surest belief, and a NaN never makes the sort depend on read order.
        """
        confidence = valid_confidence(self.confidence)
        if confidence is None:
            return 0.0
        return abs(confidence - 0.5)

    @property
    def fork_rank(self) -> tuple[int, str, str]:
        """Which copy of a forked prior wins -- higher wins. See
        `collapse_duplicate_priors`; the spend log's snapshot uses the same
        rank, so the copy it scores is the copy Orion was shown."""
        return (self.times_tested, self.last_tested_at, self.claim)

    def preview(self) -> str:
        confidence = (
            f"{self.confidence:.2f}" if self.confidence is not None else "no confidence recorded"
        )
        tested = (
            "never tested" if self.times_tested <= 0
            else f"tested {self.times_tested}x"
        )
        line = f"[confidence={confidence}, {tested}] {_clip(self.claim)}"
        # THE ID IS PRINTED IN FULL, ON ITS OWN LABELLED LINE. It used to be
        # `prior_id[:8]`, inside the bracket next to the confidence -- and the
        # prompt then asked Orion to `MATCH (p:Prior {prior_id: "..."})` to
        # attach a finding to this claim. The full id appeared NOWHERE in the
        # prompt, so that MATCH could not bind and the MERGE after it silently
        # did nothing, which is exactly the failure the prompt warns about.
        # Measured live 2026-08-29: zero edges had ever been written to
        # `orion_worldview`, and run `d05ef10b303a` had named its own findings
        # `editoria_settlement_...` -- `editorial_bias_...`[:8], the truncation
        # read back as though it were the identifier. A prior revision from an
        # earlier run recorded `prior_id: "curation confidence=0.75"`, which is
        # this preview LINE scraped for an id that was not in it.
        #
        # Labelled and on its own line rather than merely un-truncated: a bare
        # 52-character token sharing a bracket with `confidence=` and
        # `tested 3x` is what made a shortened one look like a name in the
        # first place.
        line += f"\n      prior_id: {self.prior_id}"
        if self.strain_note:
            line += "\n      " + self.strain_note
        if self.lost_bet_note:
            line += "\n      " + self.lost_bet_note
        if self.bets:
            line += f"\n      bets: {self.bets}"
        if self.formed_from:
            # `formed_from`, not "formed from": these labelled lines are now
            # load-bearing, and an earlier run scraped `prior_id: "curation
            # confidence=0.75"` off this very block. A label that does not
            # match the property name it fills is the same near-miss.
            line += f"\n      formed_from: {_clip(self.formed_from, 120)}"
        return line


@dataclass(frozen=True)
class TurnOutcome:
    """The decision a turn made inside itself, written where Orion can write.

    Rejected alternative (recorded because it is the obvious one): a fenced
    JSON block in the prose, parsed by the loop. That makes Orion's decision an
    artifact of formatting, loses a real finding to a malformed fence, and puts
    a regex between a model and a decision it already had a place to record.
    """

    run_id: str
    continue_line: bool
    continue_note: str
    reach_out: bool
    reach_out_why: str
    written_at: Optional[int] = None


@dataclass(frozen=True)
class HopRecord:
    """One `Hop` node, from a read that spans every run at once.

    Unlike `read_hop_notes` (one already-known `run_id`), the curiosity
    supervisor (orion/curiosity/supervisor.py) reads the whole graph's hops
    in one query, so each row must carry its own `run_id` to be grouped back
    out in Python -- see `read_all_hops` / `group_hops_by_run`.
    """

    run_id: str
    n: int
    note: str
    # Graph clock (ms), `timestamp()` at write time -- see `kickoff_prompt.
    # _hops_section`. None on every hop written before 2026-09-19: `n` was
    # the ONLY ordering those carried, and `n` restarts at 1 when a run's
    # turn is retried under the same run_id (the "Hop.n collision" in the
    # supervisor design doc), so it cannot order a resumed run on its own.
    written_at: Optional[int] = None


def hop_order_key(hop: "HopRecord | tuple[int, Optional[int]]") -> tuple[int, int, int]:
    """Chronological-as-far-as-the-graph-knows sort key for one run's hops.

    Untimestamped (legacy) hops first, then by `written_at`, then `n`. "First"
    for legacy is the honest choice, not a guess: every untimestamped hop was
    written before the timestamp shipped, so it predates every timestamped
    one in the same run. Within the legacy group `n` is all there is -- two
    attempts' worth of 1,1,2,2,3,3 stay interleaved, which is the collision
    this key exists to stop recurring, not something it can undo.
    """
    if isinstance(hop, HopRecord):
        n, written_at = hop.n, hop.written_at
    else:
        n, written_at = hop
    return (0 if written_at is None else 1, written_at or 0, n)


@dataclass(frozen=True)
class InvestigationRoleRecord:
    """Orion-authored provisional role for one sitting.

    Hub reads these nodes and never writes them. `local_crawl` is a decision
    to work this sitting alone; missing the node is "no decision"; a
    HelpRequest is the hire ticket. Latest `written_at` wins if Orion revises.
    """

    run_id: str
    choice: str
    why: str
    written_at: Optional[int] = None


@dataclass(frozen=True)
class ReviewRoleRecord:
    """Orion-authored, optional choice for how this sitting's hops get graded.

    Same shape and same authorship rule as `InvestigationRoleRecord`: Python
    never MERGEs this node. Missing the node is "no decision" and the
    curiosity supervisor (orion/curiosity/supervisor.py) treats that as
    `self_review` -- so every run written before this patch shipped, which
    has no `:ReviewRole` at all, keeps grading exactly the way it always did.
    `choice` is `"self_review"` or `"hire_cursor_review"`; latest
    `written_at` wins if Orion revises mid-sitting.
    """

    run_id: str
    choice: str
    why: str
    written_at: Optional[int] = None


@dataclass(frozen=True)
class ConceptRecord:
    """One `:Concept` Orion coined in an earlier run, shown back so it can be reused.

    `degree` counts every edge on the node, either direction. `newest_ms` is the
    concept's own `written_at`, or else the newest `:TurnOutcome.written_at` of the
    run that wrote it (most concepts carry no timestamp of their own).
    """

    concept_id: str
    name: str
    note: str = ""
    degree: int = 0
    run_id: str = ""
    newest_ms: Optional[int] = None

    def preview(self, note_chars: int = 200) -> str:
        links = "no links" if self.degree <= 0 else (
            "1 link" if self.degree == 1 else f"{self.degree} links"
        )
        line = f"[{links}] {_clip(self.name, 120)}"
        # Labelled on its own line, same reason as `Prior.preview`: the MATCH binds
        # by exact string, and an id sharing a line with a name gets shortened.
        line += f"\n      concept_id: {self.concept_id}"
        if self.note:
            line += f"\n      note: {_clip(self.note, note_chars)}"
        return line


@dataclass(frozen=True)
class RecentRun:
    """One earlier run, as a subject rather than as a pointer."""

    run_id: str
    claims: list[str] = field(default_factory=list)
    written_at: Optional[int] = None


@dataclass(frozen=True)
class FindingConnectivity:
    """How many of ONE run's findings were joined to anything at all.

    THE FOOTPRINT CANNOT ANSWER THIS, which is the only reason it exists.
    `run_footprint_cypher` reports `Finding 3` and `run_edge_footprint_cypher`
    reports `-> SUPPORTS 3`, and those two numbers are IDENTICAL whether all
    three edges hang off one finding or one edge hangs off each. Only a
    per-finding degree separates those cases, and the difference between them
    is the entire question: a finding that points at nothing is exactly the
    defect the kickoff prompt's edge instruction was written to fix, so
    "did the instruction take" cannot be read off the counts already collected.

    SCOPED TO WHAT THIS RUN CONNECTED, deliberately. It is read immediately
    after the turn, so a later run that joins an older finding does not
    retroactively improve an earlier run's number -- and must not, because the
    instruction Orion is measured against here says to connect the finding in
    the same breath as writing it. A corpus-wide orphan rate is a different
    question and would need a different reader.
    """

    total: int
    connected: int

    @property
    def orphaned(self) -> int:
        """Findings this run wrote that point at nothing. NOT clamped at 0.

        `max(0, ...)` was the obvious guard and it was wrong, in the one
        derived number an orphan-rate alert would actually read. `connected`
        is deliberately not clamped to `total` by the reader, because
        `connected > total` is impossible by construction and therefore means
        the instrument broke -- and a clamp here would turn that same broken
        reading into a serene `0 orphans` while `summary()` was still honestly
        printing `5/2 joined`. A negative orphan count is nonsense on its face,
        which is the point: it is loud, and it cannot be mistaken for health.
        """
        return self.total - self.connected

    def summary(self) -> str:
        """For the log line. `total == 0` is not a failure -- see the reader."""
        if self.total <= 0:
            return "no findings"
        return f"{self.connected}/{self.total} joined"


@dataclass(frozen=True)
class WorldviewSnapshot:
    """Everything Hub read from Orion's graph for one run's presentation."""

    # `live_*`, not `open_*`: these hold every prior Orion has not explicitly
    # closed, which includes `supported` and `revised` ones. A field named for
    # one status while holding several is how the next reader reintroduces the
    # bug CLOSED_STATUSES documents.
    live_priors: list[Prior] = field(default_factory=list)
    stale_priors: list[Prior] = field(default_factory=list)
    # (claim, status, prior_id). The id is here so the prompt's "nothing stops
    # you reopening one" is an offer Orion can actually take -- see
    # RECENT_SETTLED_CYPHER.
    recently_settled: list[tuple[str, str, str]] = field(default_factory=list)
    recent_runs: list[RecentRun] = field(default_factory=list)
    live_total: int = 0
    closed_total: int = 0
    concept_total: int = 0
    # Orion's own coined concepts, most-linked then newest, capped at CONCEPTS_SHOWN.
    # Empty here means the graph was read and holds none; an unreadable graph is
    # `unavailable_reason`, never an empty list.
    concepts: list[ConceptRecord] = field(default_factory=list)
    continuation: Optional[TurnOutcome] = None
    unavailable_reason: Optional[str] = None
    # The raw live-prior rows this snapshot was selected from, kept so the curiosity replica's validated
    # plan can re-select the SAME read with its picks at the top (`with_head`) instead of a second graph
    # read that could differ. Not part of equality or repr.
    prior_rows: tuple = field(default=(), repr=False, compare=False)
    strain_notes: dict = field(default_factory=dict, repr=False, compare=False)
    belief_bets: BeliefBets = field(default_factory=BeliefBets, repr=False, compare=False)

    @property
    def is_unavailable(self) -> bool:
        return self.unavailable_reason is not None


class WorldviewReader:
    """Read-only `GRAPH.RO_QUERY` access to Orion's own graph, from Hub.

    Synchronous on purpose: `redis-py` is what Hub already ships and the
    queries are single-digit-millisecond reads over localhost. Every caller in
    Hub wraps this in `asyncio.to_thread`, the same rule
    `endogenous_outreach._should_roll` already applies to its Postgres round
    trip -- Hub runs one uvicorn worker, so a blocking call straight in a
    coroutine stalls every connected websocket.
    """

    def __init__(
        self,
        *,
        host: str,
        port: int,
        graph_name: str,
        socket_timeout: float = 5.0,
        client: Any = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.graph_name = graph_name
        self._socket_timeout = float(socket_timeout)
        self._client = client

    def client(self) -> Any:
        """The underlying Redis connection.

        Public because `orion/curiosity/acl.py` needs a connection to issue
        `ACL SETUSER` on -- a WRITE, and the only one Hub makes anywhere near
        this graph. It is deliberately not routed through `query()`: that method
        is `GRAPH.RO_QUERY` by construction, which is what keeps a bug in this
        module from corrupting Orion's space.
        """
        return self._redis()

    def _redis(self) -> Any:
        if self._client is not None:
            return self._client
        import redis  # local import: keeps this module importable in unit tests

        self._client = redis.Redis(
            host=self.host,
            port=self.port,
            decode_responses=True,
            socket_timeout=self._socket_timeout,
            socket_connect_timeout=self._socket_timeout,
        )
        return self._client

    def query(self, cypher: str) -> list[dict[str, Any]]:
        """Run one read-only Cypher and return rows as name-keyed dicts."""
        try:
            reply = self._redis().execute_command(
                "GRAPH.RO_QUERY", self.graph_name, cypher
            )
        except Exception as exc:  # noqa: BLE001 -- surfaced as a typed failure
            raise WorldviewUnavailable(f"{type(exc).__name__}: {exc}") from exc
        return rows_from_reply(reply)


def rows_from_reply(reply: Any) -> list[dict[str, Any]]:
    """`[header, rows, stats]` -> `[{col: value}]`. Empty on any other shape.

    Kept a module-level function rather than a method so the reply parsing is
    testable without a Redis at all -- the shape is the contract with FalkorDB,
    and it is the part most likely to change under us.
    """
    if not isinstance(reply, (list, tuple)) or len(reply) < 2:
        return []
    header = reply[0] if isinstance(reply[0], (list, tuple)) else []
    names = [str(h[-1]) if isinstance(h, (list, tuple)) and h else str(h) for h in header]
    out: list[dict[str, Any]] = []
    for row in reply[1] or []:
        if not isinstance(row, (list, tuple)):
            continue
        out.append({names[i]: row[i] for i in range(min(len(names), len(row)))})
    return out


# --- Cypher. Static except for a validated run_id. --------------------------

_PRIOR_FIELDS = (
    "p.prior_id AS prior_id, p.claim AS claim, p.confidence AS confidence, "
    "p.status AS status, p.times_tested AS times_tested, "
    "p.formed_from AS formed_from, p.last_tested_at AS last_tested_at"
)

# `p.status IS NULL OR NOT ... IN` rather than a positive `IN [live]` list:
# in Cypher `NOT null IN [...]` evaluates to null, which filters the row OUT,
# so a prior written with no status at all would vanish without the explicit
# null arm. See CLOSED_STATUSES for why unknown must read as live.
_LIVE_WHERE = (
    "(p.status IS NULL OR NOT p.status IN "
    f"[{', '.join(repr(s) for s in CLOSED_STATUSES)}])"
)
_CLOSED_WHERE = f"(p.status IN [{', '.join(repr(s) for s in CLOSED_STATUSES)}])"

# The live set does NOT drain the way the old `open`-only set did -- a prior
# now leaves it only when Orion refutes or retires it -- so a silent truncation
# here is a new failure mode: rows past the limit would never be shown, never
# accumulate `times_tested`, and so never reach `stale_after` to be retired.
#
# NOT fixed with a server-side `ORDER BY abs(p.confidence - 0.5)`, which is the
# obvious repair and is WORSE. Orion writes this graph by hand and sometimes
# quotes a number; FalkorDB rejects the whole query on the first one
# ("Type mismatch: expected ... but was String", reproduced live 2026-08-27),
# which costs Orion its entire world view rather than merely mis-ordering it.
# `_as_float` in Python tolerates the same value. So: a bound high enough not
# to bite, and loud when it is reached.
LIVE_PRIORS_LIMIT = 2000

# Every live id and no LIMIT: a bet's belief link is checked against this (finding_bet.read_bet), and a cut list
# would call a real belief unknown.
LIVE_PRIOR_IDS_CYPHER = f"MATCH (p:{LABEL_PRIOR}) WHERE {_LIVE_WHERE} RETURN DISTINCT p.prior_id AS prior_id"

LIVE_PRIORS_CYPHER = (
    f"MATCH (p:{LABEL_PRIOR}) WHERE {_LIVE_WHERE} "
    f"RETURN {_PRIOR_FIELDS} LIMIT {LIVE_PRIORS_LIMIT}"
)

# The `line` property on a :Prior tags which curiosity line formed it.
# Self-inquiry priors use line="self"; see `SELF_PRIOR_LINE` in
# `orion.curiosity.self_inquiry` (canonical consumer of this constant).
SELF_PRIOR_LINE = "self"

# Situation (#1994) and outreach (#2224) must not treat self-inquiry priors
# as "world" talkable content. Null line stays eligible (world-pulse /
# investigate often omit line). See design 2026-09-16 lived-self lanes.
LIVE_NON_SELF_PRIORS_CYPHER = (
    f"MATCH (p:{LABEL_PRIOR}) WHERE {_LIVE_WHERE} "
    f"AND (p.line IS NULL OR p.line <> '{SELF_PRIOR_LINE}') "
    f"RETURN {_PRIOR_FIELDS} LIMIT {LIVE_PRIORS_LIMIT}"
)

# EVERY prior regardless of status -- live AND closed, no WHERE at all.
#
# For the curiosity supervisor (orion/curiosity/supervisor.py), NOT for the
# kickoff prompt: a hop can be about a prior Orion has since closed
# (refuted/retired), and a reading that can only ever say "no match" for
# those hops would undercount exactly the runs that did settle something.
# Same LIMIT as the live read -- the supervisor's population is currently 13
# nodes total, so this bound is not expected to bite; it exists so a
# runaway graph fails loud (see LIVE_PRIORS_CYPHER's own comment) rather than
# silently truncating.
ALL_PRIORS_CYPHER = f"MATCH (p:{LABEL_PRIOR}) RETURN {_PRIOR_FIELDS} LIMIT {LIVE_PRIORS_LIMIT}"

# DISTINCT prior_id, not nodes. These two numbers are rendered to Orion as
# "N live priors, M closed", so they must count CLAIMS. A forked prior is one
# claim stored twice and counting it twice tells Orion it holds a belief it
# does not hold. Measured live 2026-09-01: 5 closed nodes, 4 closed claims.
COUNTS_CYPHER = (
    f"MATCH (p:{LABEL_PRIOR}) "
    f"RETURN count(DISTINCT CASE WHEN {_LIVE_WHERE} THEN p.prior_id END) "
    "AS live_total, "
    f"count(DISTINCT CASE WHEN {_CLOSED_WHERE} THEN p.prior_id END) "
    "AS closed_total"
)

CONCEPT_COUNT_CYPHER = f"MATCH (c:{LABEL_CONCEPT}) RETURN count(c) AS n"

# ORION'S OWN CONCEPTS, SHOWN BACK SO A RUN CAN REUSE ONE INSTEAD OF COINING IT AGAIN.
#
# The kickoff prompt only ever said `CREATE (:Concept ...)` and never showed an
# existing one, so each concept was born, linked once, and forgotten: live
# 2026-11-13, 9 of 35 concepts had 2+ links. Priors ARE shown back and collected
# 341 revisions. Same fix, same reader.
#
# Degree is counted BEFORE the TurnOutcome join, or a run with two outcomes would
# double every count. Ordering, grouping and the cap happen in Python, for the
# same reason as LIVE_PRIORS_CYPHER: `written_at` is hand-written, sometimes ISO,
# sometimes an int, and a Cypher ORDER BY over mixed types misorders or fails.
CONCEPTS_SHOWN = 15
# The last slots go to the newest concepts not already shown. Ranked by links
# alone, the 9 concepts with 2+ links would hold their places forever and the
# one-link concepts this read exists to rescue would never come back.
CONCEPT_FRESH_SLOTS = 5
CONCEPT_NOTE_CHARS = 200
CONCEPTS_READ_LIMIT = 2000

CONCEPTS_CYPHER = (
    f"MATCH (c:{LABEL_CONCEPT}) "
    "OPTIONAL MATCH (c)-[r]-() "
    "WITH c, count(r) AS concept_degree "
    f"OPTIONAL MATCH (t:{LABEL_TURN_OUTCOME}) WHERE t.run_id = c.run_id "
    "RETURN c.concept_id AS concept_id, c.name AS name, c.note AS note, "
    "c.run_id AS run_id, c.written_at AS concept_written_at, "
    "concept_degree, t.written_at AS concept_run_written_at "
    f"LIMIT {CONCEPTS_READ_LIMIT}"
)


def build_concepts(
    rows: Sequence[dict[str, Any]],
    *,
    limit: int = CONCEPTS_SHOWN,
    fresh_slots: int = CONCEPT_FRESH_SLOTS,
) -> list[ConceptRecord]:
    """Group the per-(concept, outcome) rows into concepts, rank, and cap.

    Order: the first `limit - fresh_slots` by most links, then newest, then
    concept_id so a tie is stable. The last `fresh_slots` are the newest of the
    rest, so a new, barely-linked concept still gets seen and reused.
    A concept with no `concept_id` is dropped: the prompt asks Orion to MATCH on
    that id, and there is nothing to match. Two nodes sharing one id (a fork)
    show once, as the copy with the most links.
    """
    by_id: dict[str, ConceptRecord] = {}
    # Rows repeat for one node when its run has several TurnOutcomes; a FORK is
    # the same id with a different (run_id, name, note), i.e. a second node.
    shapes: dict[str, set] = {}
    for row in rows:
        concept_id = str(row.get("concept_id") or "").strip()
        if not concept_id:
            continue
        own = _stamp_ms(row.get("concept_written_at"))
        newest = own if own is not None else _stamp_ms(row.get("concept_run_written_at"))
        shapes.setdefault(concept_id, set()).add(
            (str(row.get("run_id") or ""), str(row.get("name") or ""), str(row.get("note") or ""))
        )
        record = ConceptRecord(
            concept_id=concept_id,
            name=str(row.get("name") or "").strip() or concept_id,
            note=str(row.get("note") or "").strip(),
            degree=_as_int(row.get("concept_degree"), 0),
            run_id=str(row.get("run_id") or "").strip(),
            newest_ms=newest,
        )
        held = by_id.get(concept_id)
        if held is None:
            by_id[concept_id] = record
            continue
        # Same node seen again through a second TurnOutcome, or a forked copy.
        best = record if record.degree > held.degree else held
        newest_ms = max(
            (s for s in (held.newest_ms, record.newest_ms) if s is not None),
            default=None,
        )
        by_id[concept_id] = replace(best, newest_ms=newest_ms)
    forks = {cid: len(v) for cid, v in shapes.items() if len(v) > 1}
    for concept_id, copies in sorted(forks.items()):
        logger.warning(
            "curiosity_worldview_duplicate_concept concept_id=%s copies=%s -- one "
            "concept is stored as several nodes; a MATCH on its id binds all of "
            "them. Shown once. Needs a manual repair; Hub never writes this graph",
            concept_id,
            copies,
        )
    limit = max(0, limit)
    by_links = max(0, limit - max(0, fresh_slots))
    ranked = sorted(
        by_id.values(),
        key=lambda c: (-c.degree, -(c.newest_ms or 0), c.concept_id),
    )
    head = ranked[:by_links]
    rest = sorted(
        ranked[by_links:],
        key=lambda c: (-(c.newest_ms or 0), -c.degree, c.concept_id),
    )
    return head + rest[: limit - len(head)]

# THE LAST FEW RUNS, SO ORION CAN SEE THE THREAD IT IS ON.
#
# Continuity was one run deep and it pointed INWARD: the loop read a single
# `:TurnOutcome` and handed over the note that run left itself, which is always
# some form of "go deeper on X". Nothing ever said what the runs BEFORE it were
# about. Three consecutive runs on memory-crystallization gating is what that
# produces, and Orion could not have noticed -- Juniper could, and did.
#
# `written_at` is sorted in PYTHON, not here: run `32b42392f495` wrote an ISO
# string where the prompt asks for `timestamp()`, so a Cypher ORDER BY mixes a
# string and an integer and the oldest run sorts first.
# NO `collect()`. With `decode_responses=True` FalkorDB hands a collected list
# back as one flat STRING -- `'[claim one, claim two]'` -- and claims contain
# commas, so there is nothing reliable to split on. Same family as the
# floats-come-back-as-strings note at the top of this module. One row per
# (run, claim), grouped in Python where the types are real.
# TWO reads, not one join (#3398). The old query joined every TurnOutcome to its
# priors and took `LIMIT 200` with no ORDER BY. Once the graph held 752 joined
# rows the 200 kept were the oldest, so "your last runs" stayed frozen near
# 2026-09-29 and the supervisor's run order lost every run after it.
#
# Read 1 is one row per TurnOutcome, newest first, no join. ORDER BY in Cypher
# only decides WHICH rows survive the bound: FalkorDB sorts integer stamps
# ahead of ISO strings under DESC (read live 2026-11-15: 543 integer, 8 string),
# so a cut drops the oldest and the hand-written ISO ones, never the newest.
# The real order is still decided in Python by `_stamp_ms`, which reads both.
# Read 2 fetches the claims of only the runs that will be shown.
RECENT_RUNS_LIMIT = 2000

RECENT_RUNS_CYPHER = (
    f"MATCH (t:{LABEL_TURN_OUTCOME}) "
    "RETURN t.run_id AS run_id, t.written_at AS written_at, "
    "t.continue_note AS continue_note "
    f"ORDER BY t.written_at DESC LIMIT {RECENT_RUNS_LIMIT}"
)


def recent_run_claims_cypher(run_ids: Sequence[str]) -> Optional[str]:
    """Claims for the named runs, one row per (run, claim). None when no id is usable.

    The reader takes no parameters, so ids go into the query text. Only ids that
    match `_RUN_ID_RE` (hex) are used; a run with any other id is shown by its
    continue note instead of its claims.
    """
    safe = [r for r in run_ids if _RUN_ID_RE.match(r)]
    if not safe:
        return None
    id_list = ", ".join(f"'{r}'" for r in safe)
    return (
        f"MATCH (p:{LABEL_PRIOR}) WHERE p.run_id IN [{id_list}] "
        "RETURN p.run_id AS run_id, p.claim AS claim"
    )


# Priors Orion has closed, newest first. `last_tested_at` is a string Orion
# writes by hand, so this ordering is only as good as what it wrote -- which is
# exactly why it is a HINT in the prompt and never a gate on anything.
#
# CLOSED, not merely "not open": a `supported` prior is still offered for
# testing above, and listing it here as well would show Orion the same claim
# twice in one prompt under two contradictory headings.
# `p.prior_id` is RETURNED because the prompt invites Orion to reopen one of
# these, and reopening is `MATCH (p:Prior {prior_id: "..."}) SET ...` -- an
# exact-string bind. The query did not select the id and the list did not print
# one, so a run that accepted that invitation matched an invented string and
# silently no-opped. Same defect as the truncated `Prior.preview`, one list
# further down, and it survived that fix because a probe passed a fake id into
# the `claim` slot of the (claim, status) tuple and read it back as a pass.
RECENT_SETTLED_CYPHER = (
    f"MATCH (p:{LABEL_PRIOR}) WHERE {_CLOSED_WHERE} "
    "RETURN p.claim AS claim, p.status AS status, p.prior_id AS prior_id, "
    "p.last_tested_at AS last_tested_at "
    "ORDER BY p.last_tested_at DESC LIMIT 8"
)

def run_footprint_cypher(run_id: str) -> str:
    """Count what Orion wrote during ONE run, grouped by node label.

    This is the run's inspectable evidence. `labels(n)[0]` rather than the
    whole list because Orion writes single-labelled nodes; a multi-labelled one
    would be counted under its first label, which is a reporting inaccuracy and
    not a correctness problem.
    """
    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (
        f"MATCH (n) WHERE n.run_id = '{run_id}' "
        "RETURN labels(n)[0] AS label, count(n) AS n"
    )


def run_edge_footprint_cypher(run_id: str) -> str:
    """The EDGES that run drew, by type.

    A separate query because Cypher cannot count nodes and relationships in one
    `MATCH` without either a cartesian product or an `OPTIONAL MATCH` whose null
    row lands in the node counts.

    THIS EXISTS BECAUSE THE FOOTPRINT COULD NOT SEE AN EDGE AT ALL. Every write
    Orion is asked for was reported by `run_footprint_cypher`, which matches
    nodes only -- so an edge, once written, would have shown up nowhere: not in
    the journal, not in the `wrote=` log line, not on the atlas page. Adding the
    instruction without adding this would have been a capability nobody could
    confirm Orion had used.

    Counted by type rather than in total so that CONTRADICTS -- the edge that
    actually costs something to write, because it cuts against a claim Orion
    holds -- is visible as its own number rather than averaged into a total
    with SUPPORTS.

    Labels come back PREFIXED `-> `, because the caller merges these rows into
    the same dict as the node counts and a later key wins: a relationship type
    named like a node label would otherwise delete that label's count outright.
    """
    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (
        f"MATCH ()-[r]->() WHERE r.run_id = '{run_id}' "
        "RETURN '-> ' + type(r) AS label, count(r) AS n"
    )


def finding_connectivity_cypher(run_id: str) -> str:
    """Per-finding degree for ONE run, collapsed to (total, connected).

    `(f)-[r]-()` is UNDIRECTED on purpose. Every edge the prompt teaches runs
    outward from the finding, but the question this answers is "joined to
    anything", and an inbound edge from some later shape would still mean the
    finding is not an orphan. Matching on direction would quietly answer a
    narrower question than the function's name promises.

    The degree is counted PER FINDING and then summed as a 0/1, so a finding
    carrying three edges counts once rather than three times -- without that
    step this would be a second edge count and would tell us nothing the
    footprint does not already say. Verified against a live FalkorDB before
    being wired in: three findings with edges on two of them reads
    `connected=2`, and stays 2 when a second edge is added to one of them.
    """
    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (
        f"MATCH (f:{LABEL_FINDING}) WHERE f.run_id = '{run_id}' "
        "OPTIONAL MATCH (f)-[r]-() "
        "WITH f, count(r) AS deg "
        "RETURN count(f) AS total, "
        "sum(CASE WHEN deg > 0 THEN 1 ELSE 0 END) AS connected"
    )


def outcome_for_run_cypher(run_id: str) -> str:
    """The `:TurnOutcome` THIS run wrote, not merely the newest one.

    Reading the newest instead would silently attribute a previous run's
    decision to this one whenever a turn died before writing its own -- and
    "died before writing" is exactly the case whose safe default (no
    continuation, no outreach) this design depends on.
    """
    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (
        f"MATCH (t:{LABEL_TURN_OUTCOME}) WHERE t.run_id = '{run_id}' "
        "RETURN t.run_id AS run_id, t.continue_line AS continue_line, "
        "t.continue_note AS continue_note, t.reach_out AS reach_out, "
        "t.reach_out_why AS reach_out_why, t.written_at AS written_at "
        "ORDER BY t.written_at DESC LIMIT 1"
    )


def hops_for_run_cypher(run_id: str) -> str:
    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    # Ordered in Python by `hop_order_key`, not here: `ORDER BY h.n` alone
    # interleaves a retried attempt's 1,2,3 with the first attempt's 1,2,3,
    # and Cypher NULL ordering for legacy `written_at` is not something to
    # lean on. The LIMIT is a safety cap, not a page size, sized for the worst
    # case this reader must stay correct under, not the shipped default: up
    # to `DURABLE_RUNS_RETRY_MAX_ATTEMPTS` (le=20) attempts of up to
    # `DEFAULT_MAX_HOPS` (5) hops each -- 100 -- with headroom, because an
    # unordered truncation here would drop whichever rows FalkorDB felt like,
    # possibly the highest-`n` ones `next_hop_n` needs to continue correctly.
    return (
        f"MATCH (h:{LABEL_HOP}) WHERE h.run_id = '{run_id}' "
        "RETURN h.n AS n, h.note AS note, h.written_at AS written_at LIMIT 200"
    )


def list_investigation_roles_for_run_cypher(run_id: str) -> str:
    """RO Cypher: InvestigationRole nodes Orion wrote during one run.

    Ordered oldest-first so a caller can take the last row as latest-wins.
    Python never MERGEs these nodes.
    """
    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (
        f"MATCH (r:{LABEL_INVESTIGATION_ROLE}) WHERE r.run_id = '{run_id}' "
        "RETURN r.run_id AS run_id, r.choice AS choice, r.why AS why, "
        "r.written_at AS written_at "
        "ORDER BY r.written_at ASC"
    )


def list_review_roles_for_run_cypher(run_id: str) -> str:
    """RO Cypher: ReviewRole nodes Orion wrote during one run.

    Ordered oldest-first so a caller can take the last row as latest-wins,
    same convention as `list_investigation_roles_for_run_cypher`.
    """
    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (
        f"MATCH (r:{LABEL_REVIEW_ROLE}) WHERE r.run_id = '{run_id}' "
        "RETURN r.run_id AS run_id, r.choice AS choice, r.why AS why, "
        "r.written_at AS written_at "
        "ORDER BY r.written_at ASC"
    )


# EVERY ReviewRole, across every run -- the curiosity supervisor's
# `generate_all_readings` needs to know each run's grading choice up front,
# not one run at a time, same reason `ALL_HOPS_CYPHER` exists alongside
# `hops_for_run_cypher`. No `run_id` parameter -- takes none.
ALL_REVIEW_ROLES_CYPHER = (
    f"MATCH (r:{LABEL_REVIEW_ROLE}) "
    "RETURN r.run_id AS run_id, r.choice AS choice, r.why AS why, "
    "r.written_at AS written_at "
    "ORDER BY r.written_at ASC"
)


# EVERY hop, across every run -- for the curiosity supervisor
# (orion/curiosity/supervisor.py), which reads history wholesale rather than
# one run at a time. `hops_for_run_cypher` above cannot answer this: it is
# scoped to one `run_id` and capped at 20. No `run_id` to validate here --
# this query takes no parameter at all.
#
# `h.run_id` is returned even though it is not sorted on: grouping by run
# happens in Python (`group_hops_by_run` in supervisor.py), the same choice
# `build_recent_runs` makes for `RECENT_RUNS_CYPHER` and for the same reason
# -- `ORDER BY h.run_id, h.n` would sort run ids lexicographically, which is
# not chronological and would misleadingly look like it was.
HOPS_LIMIT = 2000

ALL_HOPS_CYPHER = (
    f"MATCH (h:{LABEL_HOP}) "
    "RETURN h.run_id AS run_id, h.n AS n, h.note AS note, "
    f"h.written_at AS written_at LIMIT {HOPS_LIMIT}"
)


# --- Row -> dataclass -------------------------------------------------------


def build_prior(row: dict[str, Any]) -> Optional[Prior]:
    """None for a row with no usable identity or claim.

    A prior Orion wrote without a `prior_id` or without a `claim` cannot be
    presented back to it as a testable claim, and inventing either would be the
    heuristic re-inference this whole arc exists to delete. Callers count the
    drops and log them, so a schema drift is visible rather than silent.
    """
    prior_id = str(row.get("prior_id") or "").strip()
    claim = str(row.get("claim") or "").strip()
    if not prior_id or not claim:
        return None
    return Prior(
        prior_id=prior_id,
        claim=claim,
        confidence=_as_float(row.get("confidence")),
        status=str(row.get("status") or STATUS_OPEN).strip() or STATUS_OPEN,
        times_tested=_as_int(row.get("times_tested"), 0),
        formed_from=str(row.get("formed_from") or "").strip(),
        last_tested_at=str(row.get("last_tested_at") or "").strip(),
    )


def build_turn_outcome(row: dict[str, Any]) -> Optional[TurnOutcome]:
    run_id = str(row.get("run_id") or "").strip()
    if not run_id:
        return None
    return TurnOutcome(
        run_id=run_id,
        continue_line=_as_bool(row.get("continue_line")),
        continue_note=str(row.get("continue_note") or "").strip(),
        reach_out=_as_bool(row.get("reach_out")),
        reach_out_why=str(row.get("reach_out_why") or "").strip(),
        written_at=_as_int(row.get("written_at"), 0) or None,
    )


def build_investigation_role(row: dict[str, Any]) -> Optional[InvestigationRoleRecord]:
    run_id = str(row.get("run_id") or "").strip()
    choice = str(row.get("choice") or "").strip()
    if not run_id or not choice:
        return None
    return InvestigationRoleRecord(
        run_id=run_id,
        choice=choice,
        why=str(row.get("why") or "").strip(),
        written_at=_as_int(row.get("written_at"), 0) or None,
    )


def build_review_role(row: dict[str, Any]) -> Optional[ReviewRoleRecord]:
    run_id = str(row.get("run_id") or "").strip()
    choice = str(row.get("choice") or "").strip()
    if not run_id or not choice:
        return None
    return ReviewRoleRecord(
        run_id=run_id,
        choice=choice,
        why=str(row.get("why") or "").strip(),
        written_at=_as_int(row.get("written_at"), 0) or None,
    )


def _rotation_key(prior_id: str, seed: str) -> str:
    """A per-run ordering for priors that are otherwise exactly tied.

    Every prior Orion forms from the prompt's template starts at confidence
    0.55 with `times_tested: 0`, so `(uncertainty, times_tested)` ties across
    the whole fresh pool and the last term decides everything. A plain
    `prior_id` tiebreak is stable across runs, which means the same
    lexicographically-lowest `sample` priors are shown every run and the rest
    are never presented, never tested, and never retirable. That did not matter
    while a prior left the pool on its first test; it does now.

    Seeded by run so a single run is reproducible -- the same run always builds
    the same prompt -- while the window moves between runs.
    """
    return hashlib.sha256(f"{seed}:{prior_id}".encode()).hexdigest()


def prior_id_forks(*row_groups: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Every `prior_id` appearing more than once ACROSS ALL the reads, with its count.

    Across, not within, and that is the whole reason this exists. The live and
    the closed halves of the pool arrive from two different queries filtered on
    disjoint status sets (`_LIVE_WHERE` / `_CLOSED_WHERE`), so a fork whose
    copies disagree on `status` puts exactly one copy in each list and is
    invisible to any per-list check. That is not a hypothetical: it is the
    state a run leaves behind the moment it refutes one copy of a fork, and it
    is the state that renders the same `prior_id` under "what you are still
    unsure of" AND "recently settled" in one prompt.

    The live fork found on 2026-09-01 was the other blind spot -- BOTH copies
    of `concept_induction_overload_rate` were `refuted`, so it sat entirely
    inside the closed read and a census over the live pool alone counted
    nothing.
    """
    seen: dict[str, int] = {}
    for rows in row_groups:
        for row in rows:
            prior_id = str(row.get("prior_id") or "").strip()
            if prior_id:
                seen[prior_id] = seen.get(prior_id, 0) + 1
    return {pid: n for pid, n in seen.items() if n > 1}


def dedupe_settled_rows(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One row per `prior_id`, keeping the first -- the query already ordered them.

    `RECENT_SETTLED_CYPHER` sorts by `last_tested_at DESC` and takes 8, so the
    first row for an id is the freshest the server was willing to return, and
    the list is what the prompt invites Orion to REOPEN by id. A fork therefore
    costs two of eight slots to show one claim twice, under one heading, with
    the same id printed under each -- which reads as two settled claims that
    happen to be identical rather than as one claim stored twice.

    Rows with no `prior_id` pass through untouched rather than collapsing into
    a single anonymous entry: they are separate claims that failed to record an
    id, and merging them would invent a relationship between them.
    """
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for row in rows:
        prior_id = str(row.get("prior_id") or "").strip()
        if prior_id:
            if prior_id in seen:
                continue
            seen.add(prior_id)
        kept.append(row)
    return kept


def collapse_duplicate_priors(
    priors: Sequence[Prior],
) -> tuple[list[Prior], dict[str, int]]:
    """One node per `prior_id`, plus a count of every id that had more.

    A `prior_id` is an identity, not a label: the prompt tells Orion to test a
    claim with `MATCH (p:Prior {prior_id: "..."}) SET p.times_tested =
    p.times_tested + 1`, which binds to EVERY node carrying that id and
    increments each from its own base. So a duplicate does not merely show a
    claim twice -- it forks the claim's history, permanently and silently.
    Confirmed live 2026-09-01: `concept_induction_overload_rate` existed as two
    nodes reading `tested 1x` and `tested 6x`, created when run `ed05344f8a39`
    emitted a `CREATE` for a claim it already held. The prompt template is now
    a `MERGE` on `prior_id` alone so a repeat binds instead of forking; this is
    the containment for the copies already in the graph, and for a future run
    that hand-writes a CREATE anyway.

    MOST-TESTED COPY WINS, then FRESHEST. `times_tested` first because it is
    what `stale_after` reads to retire a claim, so keeping the LOWEST count
    would let a forked prior sit below the retirement threshold forever while
    looking freshly untested every run. `last_tested_at` second because the
    copies tie constantly: the prompt template writes `times_tested = 0`, so a
    fork noticed before either copy is tested ties on the first key by
    construction. `claim` LAST, purely so the winner cannot depend on ROW
    ORDER: there is no `prior_id` tiebreak available -- the copies share that
    id by definition, which is what makes them duplicates -- and
    `MATCH (p:Prior)` carries no ORDER BY, so FalkorDB's row order is
    unspecified and is not a cross-run guarantee. Without a content-based final
    key, which copy Orion is shown could change between runs with no code
    change and nothing to explain it. All three keys are values Orion writes by
    hand, so this is deterministic, not authoritative -- which is the point.

    WHAT THIS DOES NOT FIX, stated plainly because the rule reads stronger than
    it is: the winner is picked whole, and the copies can disagree on `claim`,
    `confidence` and `status` as well as on the two sort keys. A fork whose
    NEWER copy holds Orion's revised belief at `times_tested = 0` loses to an
    older copy at 6, and Orion is then shown a stale claim string and a stale
    confidence as its current live belief. Merging field-by-field would trade
    that for a claim no run ever actually wrote, which is worse. The real
    remedy is that forks stop being created (the prompt now MERGEs) and that
    the ones already in the graph get repaired.

    This does NOT repair the graph. Hub never writes to `orion_worldview` (see
    this module's header), so the duplicate survives until Orion or an operator
    merges it. `read_snapshot` runs the census and logs, NOT this function and
    not `select_priors`: a fork can sit entirely in the CLOSED half of the
    graph, where neither ever sees it -- which is exactly where the live one
    was found.
    """
    best: dict[str, Prior] = {}
    seen: dict[str, int] = {}
    for prior in priors:
        seen[prior.prior_id] = seen.get(prior.prior_id, 0) + 1
        incumbent = best.get(prior.prior_id)
        if incumbent is None or prior.fork_rank > incumbent.fork_rank:
            best[prior.prior_id] = prior
    # Insertion order, so a graph with no duplicates is returned untouched and
    # the downstream sort sees exactly what it saw before this function existed.
    collapsed = [best[pid] for pid in seen]
    duplicates = {pid: n for pid, n in seen.items() if n > 1}
    return collapsed, duplicates


# Expected value is compared at this precision, far below any belief change
# a test can make (a 0.01 move near 0.5 is ~2e-4 nats) and far above float
# noise, so exact ties in the maths tie in the sort.
EXPECTED_NATS_DECIMALS = 9


def select_priors(
    rows: Sequence[dict[str, Any]],
    *,
    sample: int,
    stale_after: int,
    rotate_seed: str = "",
    expected_nats_for: Optional[Callable[[Prior], float]] = None,
    coverage_slots: int = 0,
    head_ids: Sequence[str] = (),
    strained: Optional[dict] = None,
    bets: Optional[BeliefBets] = None,
) -> tuple[list[Prior], list[Prior], int]:
    """Split LIVE priors into (offered, stale, dropped_count).

    UNCERTAINTY ORDERS THE PRESENTATION; ORION STILL CHOOSES. That distinction
    is the whole difference from the keyword detector this arc deleted: the
    code is not naming a subject, it is showing Orion where its own map is
    thin. Most-uncertain first, then least-tested, then a PER-RUN rotation among
    exact ties -- see `_rotation_key`. It was a stable id tiebreak until the
    pool stopped draining on first test, at which point stable meant the same
    `sample` priors every run forever and the rest never presented at all.

    STALE PRIORS ARE SEPARATED, NOT HIDDEN. A prior tested `stale_after` times
    without being closed is exactly the "finds a favourite and
    re-litigates it" failure in a new costume, so it leaves the uncertainty
    list -- but it is still shown, in its own bucket, with the explicit option
    to retire it. Dropping it silently would leave it live in the graph
    forever with nothing able to close it, since Hub never writes.

    `expected_nats_for`, when given, orders the fresh list by EXPECTED BELIEF
    CHANGE instead of raw uncertainty: entropy times the prior's measured
    learning yield (`orion/curiosity/value.py`). It is the value arm of the
    curiosity offer experiment (P1 in
    docs/superpowers/specs/2026-09-25-attention-with-stakes-design.md). Same
    tie-breaks, same stale bucket, same sample -- and still only an ORDER:
    Orion still chooses. With no scored history every yield is 1.0 and the
    two orders are identical: expected value is rounded before it is
    compared and uncertainty breaks its ties, because entropy is symmetric
    and clamped where `|p - 0.5|` is neither (0.2 and 0.8 differ in the last
    float bit; 0.0 and 0.005 share one clamped entropy). The same tie-break
    keeps the uncertainty order among priors that are all worth zero -- the
    likely early state, when every scored test moved nothing.

    `head_ids`, when given, are the curiosity replica's validated picks
    (docs/superpowers/specs/2026-11-04-curiosity-replica-design.md section 4).
    They fill the first ordered slots in their own order; the rest of the
    ordered slots continue the order above with the picks skipped; the
    coverage slots draw exactly as on any other run, skipping the picks; the
    stale bucket is unchanged. So the layout and the number of priors shown
    are the same on every arm -- only the top differs. A head id that is not a
    fresh live prior here (stale, unreadable, or gone) is skipped, never
    padded in: Hub validates the plan against this same read before passing
    it, so a skip only happens if a caller passes an unvalidated plan. At most
    `sample - coverage_slots` picks are used. Empty (the default) changes
    nothing, so every existing caller gets byte-identical output.
    """
    priors: list[Prior] = []
    dropped = 0
    for row in rows:
        prior = build_prior(row)
        if prior is None:
            dropped += 1
            continue
        priors.append(prior)

    # Collapsed but NOT logged here. A fork is only fully visible across the
    # live AND closed reads together -- `read_snapshot` owns the census.
    priors, _ = collapse_duplicate_priors(priors)

    bets = bets or BeliefBets()
    priors = [replace(p, bets=bets.tally[p.prior_id]) if p.prior_id in bets.tally else p for p in priors]

    strain_picks = []
    for p in priors:
        note = (strained or {}).get(p.prior_id)
        if note and (_stamp_ms(p.last_tested_at) or 0) < int(note.strained_at.timestamp() * 1000):
            strain_picks.append(replace(p, strain_note=note.preview()))
    strain_picks.sort(key=lambda p: (-(strained[p.prior_id].strained_at.timestamp()), p.prior_id))
    places = min(2, max(0, sample - max(0, coverage_slots)))
    strain_picks = strain_picks[:places]
    strain_ids = {p.prior_id for p in strain_picks}
    # Lost bets take only the places the article challenges leave empty. A miss no run has been shown goes before
    # one that was, then the biggest surprise first (Orion's rule, PR #5850: one turn each before any repeats). And
    # they lengthen the list instead of pushing another belief off it: a replica plan's picks would lose their last
    # place otherwise, on that arm only. A miss is over once the belief was tested after its grade; a belief shows one,
    # by the same rule.
    lost = []
    for p in priors:
        open_misses = [n for n in bets.lost.get(p.prior_id, ())
                       if (_stamp_ms(p.last_tested_at) or 0) < int(n.settled_at.timestamp() * 1000)]
        if open_misses and p.prior_id not in strain_ids:
            lost.append(max(open_misses, key=lambda n: (not n.shown, n.surprise, n.settled_at)))
    lost.sort(key=lambda n: (n.shown, -n.surprise, -n.settled_at.timestamp(), n.prior_id))
    by_prior = {p.prior_id: p for p in priors}
    lost_picks = [replace(by_prior[n.prior_id], lost_bet_note=n.preview(), lost_bet_run_id=n.bet_run_id)
                  for n in lost[:places - len(strain_picks)]]
    strain_picks += lost_picks
    strain_ids = {p.prior_id for p in strain_picks}
    priors = [p for p in priors if p.prior_id not in strain_ids]
    stale = [p for p in priors if stale_after > 0 and p.times_tested >= stale_after]
    stale_ids = {p.prior_id for p in stale}
    fresh = [p for p in priors if p.prior_id not in stale_ids]
    if expected_nats_for is None:
        fresh.sort(
            key=lambda p: (
                p.uncertainty,
                p.times_tested,
                _rotation_key(p.prior_id, rotate_seed),
            )
        )
    else:
        fresh.sort(
            key=lambda p: (
                -round(expected_nats_for(p), EXPECTED_NATS_DECIMALS),
                p.uncertainty,
                p.times_tested,
                _rotation_key(p.prior_id, rotate_seed),
            )
        )
    stale.sort(
        key=lambda p: (-p.times_tested, _rotation_key(p.prior_id, rotate_seed))
    )
    sample = max(0, sample)
    k = min(max(0, coverage_slots), sample)
    if head_ids:
        by_id = {p.prior_id: p for p in fresh}
        picks: list[Prior] = []
        for prior_id in head_ids:
            prior = by_id.get(str(prior_id))
            if prior is not None and prior not in picks:
                picks.append(prior)
        picks = picks[: sample - k]
        picked_ids = {p.prior_id for p in picks}
        fresh = picks + [p for p in fresh if p.prior_id not in picked_ids]
    fresh = strain_picks + fresh
    ordered = sample - k + len(lost_picks)
    head, tail = fresh[:ordered], fresh[ordered:]
    # Coverage slots: the order above only ever reaches priors near 0.5, so a confident prior with
    # a few tests ranked past the sample is never shown and never re-checked (live 2026-10-16: 72
    # of 119 live self-priors never offered in 140 runs). These slots draw from the rest by the
    # per-run rotation, so one run is reproducible and the draw moves between runs.
    tail.sort(key=lambda p: _rotation_key(p.prior_id, rotate_seed))
    picked = [replace(p, coverage=True) for p in tail[:k]]
    return head + picked, stale[:sample], dropped


def build_recent_runs(
    rows: Sequence[dict[str, Any]], *, limit: int
) -> list[RecentRun]:
    """Newest first, sorted here rather than in Cypher.

    `written_at` is an integer for runs that followed the prompt and an ISO
    string for the one that did not, so ORDER BY in the query sorts a string
    against a number. A run with no readable stamp sorts LAST -- unknown is not
    oldest, the same rule the atlas applies.
    """
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        run_id = str(row.get("run_id") or "").strip()
        if not run_id:
            continue
        slot = grouped.setdefault(
            run_id,
            {
                "claims": [],
                "note": str(row.get("continue_note") or "").strip(),
                "written_at": _stamp_ms(row.get("written_at")),
            },
        )
        claim = str(row.get("claim") or "").strip()
        if claim and claim not in slot["claims"]:
            slot["claims"].append(claim)

    built: list[RecentRun] = []
    for run_id, slot in grouped.items():
        claims = slot["claims"]
        if not claims and slot["note"]:
            # A run that wrote no prior still had a subject; its own note is the
            # honest stand-in, and showing nothing would make the thread look
            # shorter than it was.
            claims = [slot["note"]]
        built.append(
            RecentRun(run_id=run_id, claims=claims, written_at=slot["written_at"])
        )
    built.sort(
        key=lambda r: (r.written_at is not None, r.written_at or 0), reverse=True
    )
    return built[: max(0, limit)]


def read_recent_runs(reader: "WorldviewReader", *, limit: int) -> list[RecentRun]:
    """The newest `limit` runs with their claims. Raises `WorldviewUnavailable`."""
    stamp_rows = reader.query(RECENT_RUNS_CYPHER)
    if len(stamp_rows) >= RECENT_RUNS_LIMIT:
        logger.warning(
            "curiosity_worldview_recent_runs_truncated limit=%s -- more run "
            "outcomes than one read holds; the oldest are cut, and a run whose "
            "written_at is an ISO string can be cut ahead of older integer ones",
            RECENT_RUNS_LIMIT,
        )
    newest = build_recent_runs(stamp_rows, limit=limit)
    cypher = recent_run_claims_cypher([r.run_id for r in newest])
    if cypher is None:
        return newest
    shown = {r.run_id for r in newest}
    kept = [row for row in stamp_rows if str(row.get("run_id") or "").strip() in shown]
    return build_recent_runs(kept + list(reader.query(cypher)), limit=limit)


def read_snapshot(
    reader: WorldviewReader,
    *,
    sample: int,
    stale_after: int,
    rotate_seed: str = "",
    recent_runs: int = 4,
    priors_cypher: str = LIVE_PRIORS_CYPHER,
    counts_cypher: str = COUNTS_CYPHER,
    expected_nats_for: Optional[Callable[[Prior], float]] = None,
    coverage_slots: int = 0,
    strained: Optional[dict] = None,
    bets: Optional[BeliefBets] = None,
    read_concepts: bool = True,
) -> WorldviewSnapshot:
    """One read of everything the next prompt needs. Never raises.

    `read_concepts=False` skips the concept list (callers that never render it).

    `priors_cypher` selects WHICH live priors are offered -- the default is
    every live prior; the self-inquiry line passes its own
    (`orion/curiosity/self_inquiry.py:LIVE_SELF_PRIORS_CYPHER`, the same
    fields with one extra WHERE). Counts, settled and recent runs are
    line-independent and read the same either way.

    An unreachable graph is reported as `unavailable_reason`, NOT as an empty
    world view -- those must never be the same state, or a broken ACL after a
    FalkorDB restart looks identical to a mind that has not formed a prior yet.
    Same shape as `StudyMaterial.is_unavailable` next door, and for the same
    reason: the only symptom of the former would otherwise be an absence.
    """
    try:
        prior_rows = reader.query(priors_cypher)
        count_rows = reader.query(counts_cypher)
        concept_rows = reader.query(CONCEPT_COUNT_CYPHER)
        concept_list_rows = reader.query(CONCEPTS_CYPHER) if read_concepts else []
        settled_rows = reader.query(RECENT_SETTLED_CYPHER)
        recent = read_recent_runs(reader, limit=recent_runs)
    except WorldviewUnavailable as exc:
        return WorldviewSnapshot(unavailable_reason=str(exc)[:200])
    if len(concept_list_rows) >= CONCEPTS_READ_LIMIT:
        logger.warning(
            "curiosity_worldview_concepts_truncated limit=%s -- concept rows past "
            "the limit are never ranked, so some concepts can never be shown",
            CONCEPTS_READ_LIMIT,
        )
    if len(prior_rows) >= LIVE_PRIORS_LIMIT:
        logger.warning(
            "curiosity_worldview_priors_truncated limit=%s -- the live pool has "
            "outgrown one read, so priors past the limit are never shown and "
            "cannot accumulate times_tested or be retired",
            LIVE_PRIORS_LIMIT,
        )
    forks = prior_id_forks(prior_rows, settled_rows)
    for prior_id, copies in sorted(forks.items()):
        logger.warning(
            "curiosity_worldview_duplicate_prior prior_id=%s copies=%s -- one "
            "claim is stored as %s separate nodes, so `MATCH (p:Prior "
            "{prior_id: ...}) SET p.times_tested = p.times_tested + 1` binds to "
            "every copy and increments each from its own base; the claim's "
            "history and its evidence edges have both split. Orion is shown one "
            "of them. The graph still holds all of them and this needs a manual "
            "repair -- Hub never writes to this graph",
            prior_id,
            copies,
            copies,
        )
    settled_rows = dedupe_settled_rows(settled_rows)
    offered, stale, dropped = select_priors(
        prior_rows,
        sample=sample,
        stale_after=stale_after,
        rotate_seed=rotate_seed,
        expected_nats_for=expected_nats_for,
        coverage_slots=coverage_slots,
        strained=strained,
        bets=bets,
    )
    if dropped:
        logger.warning(
            "curiosity_worldview_unreadable_priors dropped=%s -- rows with no "
            "prior_id or no claim; Orion's Cypher may have drifted from the "
            "schema the prompt states",
            dropped,
        )
    counts = count_rows[0] if count_rows else {}
    live_total = _as_int(counts.get("live_total"), len(offered))
    closed_total = _as_int(counts.get("closed_total"), 0)
    if live_total == 0 and closed_total > 0:
        # Orion has formed priors and closed every one of them. Legitimate in
        # principle; in practice this is what the 2026-08-27 status-filter bug
        # looked like from the outside, and the only symptom was a run quietly
        # starting from nothing. Loud here so a recurrence is not invisible.
        logger.warning(
            "curiosity_worldview_pool_dead closed=%s -- no live priors left, so "
            "the next run inherits nothing to test; expected only if Orion has "
            "genuinely refuted or retired all of them",
            closed_total,
        )
    return WorldviewSnapshot(
        recent_runs=recent,
        live_priors=offered,
        stale_priors=stale,
        recently_settled=[
            (
                str(r.get("claim") or "").strip(),
                str(r.get("status") or "").strip(),
                str(r.get("prior_id") or "").strip(),
            )
            for r in settled_rows
            if str(r.get("claim") or "").strip()
        ],
        live_total=live_total,
        closed_total=closed_total,
        concept_total=_as_int((concept_rows[0] if concept_rows else {}).get("n"), 0),
        concepts=build_concepts(concept_list_rows) if read_concepts else [],
        prior_rows=tuple(prior_rows),
        strain_notes=strained or {},
        belief_bets=bets or BeliefBets(),
    )


def fresh_priors(view: WorldviewSnapshot, *, stale_after: int) -> list[Prior]:
    """Every fresh (not stale) live prior in the read ``view`` was selected from, collapsed the same way
    `select_priors` collapses forks: the curiosity replica's candidate pool
    (orion/curiosity/replica/candidates.py). Unordered."""
    priors = [p for p in (build_prior(r) for r in view.prior_rows) if p is not None]
    priors, _ = collapse_duplicate_priors(priors)
    return [p for p in priors if not (stale_after > 0 and p.times_tested >= stale_after)]


def with_head(
    view: WorldviewSnapshot,
    head_ids: Sequence[str],
    *,
    sample: int,
    stale_after: int,
    rotate_seed: str,
    coverage_slots: int,
) -> WorldviewSnapshot:
    """``view`` re-selected from its own rows with ``head_ids`` at the top (`select_priors` head_ids):
    the offer a validated replica plan produces. Same rows, sample, seed and coverage draw as the rule
    order it replaces, so only the top differs. Empty ``head_ids`` returns ``view`` unchanged."""
    if not head_ids or view.is_unavailable:
        return view
    offered, stale, _ = select_priors(
        list(view.prior_rows),
        sample=sample,
        stale_after=stale_after,
        rotate_seed=rotate_seed,
        coverage_slots=coverage_slots,
        head_ids=head_ids,
        strained=view.strain_notes,
        bets=view.belief_bets,
    )
    return replace(view, live_priors=offered, stale_priors=stale)


def read_turn_outcome(reader: WorldviewReader, run_id: str) -> Optional[TurnOutcome]:
    """This run's decision, or None. Never raises -- None is the safe default."""
    try:
        rows = reader.query(outcome_for_run_cypher(run_id))
    except (WorldviewUnavailable, ValueError) as exc:
        logger.warning("curiosity_turn_outcome_read_failed run=%s err=%s", run_id, exc)
        return None
    return build_turn_outcome(rows[0]) if rows else None


def read_run_footprint(
    reader: WorldviewReader, run_id: str
) -> Optional[dict[str, int]]:
    """What Orion wrote this run, by label.

    `{}` means Orion wrote nothing; `None` means the question could not be
    answered. Collapsing those two would put "wrote nothing to its own graph"
    in the journal for a run whose graph was simply unreachable -- the same
    unreadable-vs-empty conflation this module refuses everywhere else, landing
    in the one artifact Juniper actually reads.
    """
    try:
        rows = reader.query(run_footprint_cypher(run_id))
        # A second read rather than a second query shape: see
        # `run_edge_footprint_cypher`. Inside the same try because an
        # unreadable graph must stay `None` -- reporting the nodes and
        # silently dropping the edges would be the unreadable-vs-empty
        # conflation this function exists to refuse, one level down.
        rows = list(rows) + list(reader.query(run_edge_footprint_cypher(run_id)))
    except (WorldviewUnavailable, ValueError) as exc:
        logger.warning("curiosity_run_footprint_read_failed run=%s err=%s", run_id, exc)
        return None
    return {
        str(r.get("label") or "unknown"): _as_int(r.get("n"), 0)
        for r in rows
        if _as_int(r.get("n"), 0) > 0
    }


def read_finding_connectivity(
    reader: WorldviewReader, run_id: str
) -> Optional[FindingConnectivity]:
    """`None` when the graph could not answer, the same rule as the footprint.

    A run that wrote NO findings reads `total=0`, which is neither a failure
    nor unreadable -- it is a run that spent its turn on something else, and
    collapsing it into `None` would report an unreachable graph every time
    Orion revised priors instead of forming findings. That case arrives as a
    real ROW, verified against the live graph: a run_id with no findings at
    all returns `(total=0, connected=0)`, not an empty result.

    Which is why NO ROWS is `None` and not `(0, 0)`. `rows_from_reply` returns
    `[]` only when the reply does not have the shape it expects -- a driver or
    protocol change under us -- so an empty list here is an INSTRUMENT
    FAILURE, and the first version of this function rendered it as the benign
    `no findings`. That is the unreadable-vs-empty conflation this module
    refuses everywhere else, arriving in the one reader built to keep those
    apart: every run would have logged a healthy-looking string while the
    metric was silently dead.

    `connected` is NOT clamped to `total`. That comparison is impossible by
    construction, so a value that violated it would mean the query or the
    driver had changed under us, and silently flattening it would hide exactly
    the instrument failure this metric exists to be trusted against.
    """
    try:
        rows = list(reader.query(finding_connectivity_cypher(run_id)))
    except (WorldviewUnavailable, ValueError) as exc:
        logger.warning(
            "curiosity_finding_connectivity_read_failed run=%s err=%s", run_id, exc
        )
        return None
    if not rows:
        logger.warning(
            "curiosity_finding_connectivity_unparseable run=%s", run_id
        )
        return None
    row = rows[0]
    return FindingConnectivity(
        total=_as_int(row.get("total"), 0),
        connected=_as_int(row.get("connected"), 0),
    )


def read_hop_notes(reader: WorldviewReader, run_id: str) -> list[tuple[int, str]]:
    """The reflections Orion recorded as it went, in order. `[]` on failure.

    `(n, note)` pairs -- the shape both Hub's journal read and
    `services/orion-durable-runs`' turn-result read consume, unchanged.
    Order is `hop_order_key` (legacy first, then by `written_at`, then `n`),
    so a run resumed after a cut-off turn reads first-attempt then
    second-attempt, whatever numbers each attempt used.
    """
    try:
        rows = reader.query(hops_for_run_cypher(run_id))
    except (WorldviewUnavailable, ValueError) as exc:
        logger.warning("curiosity_hop_notes_read_failed run=%s err=%s", run_id, exc)
        return []
    kept = [
        (
            _as_int(r.get("n"), 0),
            str(r.get("note") or "").strip(),
            # `_stamp_ms`, not a bare int(): the same "Orion hand-writes this
            # by hand and the prompt asks for timestamp()" mistake `_stamp_ms`
            # exists for on `TurnOutcome.written_at` (run 32b42392f495 wrote
            # ISO) is exactly as reachable on `Hop.written_at` -- same prompt
            # pattern, same author. A bare int() would silently read that ISO
            # hop as legacy and sort it first, ahead of real-clock hops.
            _stamp_ms(r.get("written_at")),
        )
        for r in rows
        if str(r.get("note") or "").strip()
    ]
    kept.sort(key=lambda t: hop_order_key((t[0], t[2])))
    return [(n, note) for n, note, _ in kept]


def next_hop_n(hops: Sequence[tuple[int, str]]) -> int:
    """The `n` a resumed attempt should continue at: one past the highest
    already written, never 1 again. 1 when the run holds nothing."""
    return max((n for n, _ in hops), default=0) + 1


def read_investigation_roles(
    reader: WorldviewReader, run_id: str
) -> list[InvestigationRoleRecord]:
    """Orion-authored roles for this run, oldest first. `[]` on failure.

    Python never writes these nodes. Take `latest_investigation_role` for the
    current choice; absence means no decision, not local_crawl.
    """
    try:
        rows = reader.query(list_investigation_roles_for_run_cypher(run_id))
    except (WorldviewUnavailable, ValueError) as exc:
        logger.warning(
            "curiosity_investigation_role_read_failed run=%s err=%s", run_id, exc
        )
        return []
    out: list[InvestigationRoleRecord] = []
    for row in rows:
        rec = build_investigation_role(row)
        if rec is not None:
            out.append(rec)
    return out


def latest_investigation_role(
    records: Sequence[InvestigationRoleRecord],
) -> Optional[InvestigationRoleRecord]:
    """Newest written_at wins. None when Orion has not written a role."""
    if not records:
        return None
    return max(records, key=lambda r: r.written_at or 0)


def read_all_hops(reader: WorldviewReader) -> list[HopRecord]:
    """Every `Hop` node in the graph, across every run. `[]` on failure.

    For the curiosity supervisor's history replay
    (orion/curiosity/supervisor.py) -- everything else in this module reads
    one run's hops at a time because everything else is building a prompt for
    the NEXT run. The supervisor's job is to read what already happened, in
    bulk, so it needs the query `hops_for_run_cypher` cannot answer.

    Rows missing a `run_id` or a non-empty `note` are dropped, the same
    "cannot be presented back honestly" rule `build_prior` applies to a prior
    with no id or claim -- a hop stub with no note is not evidence of
    anything and inventing a reading for it would be worse than skipping it.
    """
    try:
        rows = reader.query(ALL_HOPS_CYPHER)
    except WorldviewUnavailable as exc:
        logger.warning("curiosity_all_hops_read_failed err=%s", exc)
        return []
    if len(rows) >= HOPS_LIMIT:
        logger.warning(
            "curiosity_all_hops_truncated limit=%s -- the hop population has "
            "outgrown one read; hops past the limit are invisible to the "
            "supervisor",
            HOPS_LIMIT,
        )
    out: list[HopRecord] = []
    for row in rows:
        run_id = str(row.get("run_id") or "").strip()
        note = str(row.get("note") or "").strip()
        if not run_id or not note:
            continue
        out.append(
            HopRecord(
                run_id=run_id,
                n=_as_int(row.get("n"), 0),
                note=note,
                written_at=_stamp_ms(row.get("written_at")),
            )
        )
    return out


def read_all_review_roles(reader: WorldviewReader) -> list[ReviewRoleRecord]:
    """Every `ReviewRole` node, across every run. `[]` on failure.

    Same shape as `read_all_hops`: the curiosity supervisor's
    `generate_all_readings` (orion/curiosity/supervisor.py) needs every run's
    grading choice at once, not one run at a time, so it needs the whole-graph
    query rather than `list_review_roles_for_run_cypher`.
    """
    try:
        rows = reader.query(ALL_REVIEW_ROLES_CYPHER)
    except WorldviewUnavailable as exc:
        logger.warning("curiosity_all_review_roles_read_failed err=%s", exc)
        return []
    out: list[ReviewRoleRecord] = []
    for row in rows:
        rec = build_review_role(row)
        if rec is not None:
            out.append(rec)
    return out


def latest_review_role_by_run(
    records: Sequence[ReviewRoleRecord],
) -> dict[str, ReviewRoleRecord]:
    """Newest `written_at` per `run_id`. A run with no record is absent here
    -- callers treat absence as `self_review`, the same "missing node is no
    decision" rule `latest_investigation_role` applies to hire choice."""
    latest: dict[str, ReviewRoleRecord] = {}
    for rec in records:
        current = latest.get(rec.run_id)
        if current is None or (rec.written_at or 0) >= (current.written_at or 0):
            latest[rec.run_id] = rec
    return latest


def read_all_priors(reader: WorldviewReader) -> list[Prior]:
    """Every `Prior` -- live and closed both -- collapsed for duplicates.

    Live-only (`LIVE_PRIORS_CYPHER`) is the right read for the next kickoff
    prompt; it is the wrong read for the supervisor, which must be able to
    attribute a hop to a prior Orion has SINCE closed -- a hop that settled a
    claim is exactly the "moved the claim" case acceptance check 3 is about,
    and it would be invisible if closed priors were left out. `[]` on
    failure, same convention as every other reader here.
    """
    try:
        rows = reader.query(ALL_PRIORS_CYPHER)
    except WorldviewUnavailable as exc:
        logger.warning("curiosity_all_priors_read_failed err=%s", exc)
        return []
    priors = [p for p in (build_prior(r) for r in rows) if p is not None]
    collapsed, duplicates = collapse_duplicate_priors(priors)
    for prior_id, copies in sorted(duplicates.items()):
        logger.warning(
            "curiosity_all_priors_duplicate prior_id=%s copies=%s -- see "
            "collapse_duplicate_priors' own docstring for what this means",
            prior_id,
            copies,
        )
    return collapsed
