"""Finding bets: a curiosity run ends a finding in a bet on a measurement it did not write (swing A).

Design: docs/superpowers/specs/2026-12-07-motive-from-the-mesh-design.md, section A (PR #4603). Juniper accepted
its default decisions on 2026-12-08.

The rule: a need may start only from a gap on something Orion did not write. A finding that predicts nothing
moves nothing. A confident finding that turns out wrong becomes an outcome surprisal, and hunger already reads
those (orion.prime.hunger.is_outcome_surprisal), so no hunger code changes.

How a bet moves:

1. The run writes the clause as properties on its own ``:TurnOutcome`` (orion/curiosity/kickoff_prompt.py,
   ``_outcome_section``), or an explicit ``no_bet``.
2. Hub reads those properties after the run (``bet_cypher``) and calls ``parse_clause``. A clause that does not
   parse places nothing and is stored as no_bet with the reason. Nothing is ever inferred from prose.
3. orion-prediction grades it at the deadline (services/orion-prediction/app/finding_bets.py): it runs the SQL
   read-only as orion_readonly, and ``settle_row`` writes one prediction_turn_self_bet row (faculty
   ``curiosity.finding``, caller ``curiosity``).
4. That row becomes one temporal_self_event of kind ``finding_bet`` (orion/temporal_self/sources.py) with
   surprise_nats = outcome_surprisal(stated_p, hit) and surprise_kind 'surprisal'.

Pure and stdlib only: Hub, orion-prediction and the chronicle all import it.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Callable, Iterable, Mapping, Optional, TypeVar

T = TypeVar("T")

FACULTY = "curiosity.finding"
CALLER = "curiosity"
CLAIM_KIND = "probability"
# prediction_turn_self_bet.coverage is NOT NULL and only means something for interval bets. A probability bet's
# stated number is stated_p; the self-monitor reads coverage only when claim_kind = 'interval'.
COVERAGE_UNUSED = 0.8

MIN_DEADLINE = timedelta(hours=1)
MAX_DEADLINE = timedelta(days=14)
P_MIN, P_MAX = 0.02, 0.98            # the clamp the other bets use (grammar act ledger, concern bets)
MAX_SQL_CHARS = 2000
STATEMENT_TIMEOUT_MS = 10_000        # the grader's statement_timeout for one observable
# A placed bet whose read never succeeds (no read role, database down) settles void this long after its deadline.
EXPIRY_AFTER_DEADLINE = timedelta(days=7)
# Its void reason. Not 'expired_unsettled' (the turn bets' word, which the self-monitor grades as a miss): a grader
# that could not read is not Orion being wrong, so the self-monitor drops this reason.
VOID_EXPIRED_UNREAD = "expired_unread"
VOID_TIMEOUT = "timeout"   # the statement timeout cancelled the read (QueryCanceled); kept apart from query_error
CAP_TEXT = 300

STATUS_PLACED = "placed"
STATUS_NO_BET = "no_bet"

# --- the self-grading deny set ----------------------------------------------------------------------------
# A bet is VOID when its SQL reads any table the curiosity lane or the intention/project lane writes: Orion may
# not grade its own homework. orion/curiosity/tests/test_finding_bet_deny_set.py derives the writers from the
# code (direct INSERT/UPDATE/DELETE in the lane's files, and the sql-writer table behind every envelope kind
# the lane publishes) and fails when a writer gains a table that is not here.
CURIOSITY_LANE_TABLES = frozenset({
    # direct SQL writers (Hub curiosity_*.py, orion/curiosity, the self-question door)
    "curiosity_compaction", "curiosity_finding_register", "curiosity_focus_request", "curiosity_novelty_corpus",
    "curiosity_offer_decisions", "curiosity_offer_plans", "curiosity_run_outcomes", "curiosity_self_questions",
    "curiosity_finding_bet", "self_now_sitting", "self_answer_check",
    "wonder_thread", "wonder_sitting", "wonder_turn", "wonder_page", "wonder_stand", "wonder_meeting", "wonder_line_state",
    # a run's question for Juniper (Hub curiosity_ask_juniper.py). The table also holds the camera and memory
    # cards, so a bet on orion_scope.vision_naming_answer is refused with it: a plan names the table, not the kind
    # of card. None of the 227 bets on 2026-12-25 read either one.
    "orion_ask",
    # bus-mediated (sql-writer writes them from envelopes the curiosity lane publishes)
    "journal_entries", "substrate_attention_schema", "self_concept_history", "orion_disposition_naming",
    "self_sense_eval_log",
    "curiosity_peer_brief", "curiosity_hop_reading",
    # what Orion said when a bet or a strain came back to them (Hub curiosity_answers.py). It also holds the picture run's answers
    "mind_answer",
    # what Orion changed their mind about, and the last known words it is worked out from (Hub mind_changes.py)
    "mind_change", "worldview_last_words",
})
INTENTION_LANE_TABLES = frozenset({
    # orion/dig/project.py and sql-writer's orion.project.v1 route
    "orion_project", "orion_project_step", "orion_project_session",
    # Prime's intentions and concerns are acts on the act ledger (intention_close reads grammar_acts)
    "grammar_acts", "substrate_action_outcomes",
    # was an act used later: worked out from the act ledger and experience_use, both on these lists. Its rows are also covered while Orion
    # looks back at an act (orion_scope.act_downstream_use), and a covered act must not decide a bet
    "act_downstream_use",
})
# The bet's own record and the rows it becomes, and Orion's own turn records: a bet on them is self-reference.
# Known gap: chat_history_log holds Juniper's messages (the world) AND Orion's replies in the same rows, so it is
# not denied; a bet on Orion's own reply count there is not caught (PR report, Risks).
SELF_REFERENCE_TABLES = frozenset({"prediction_turn_self_bet", "temporal_self_event", "experience_use",
                                   "thought_decision", "harness_turn_trace", "self_answer_check_reading"})
SELF_GRADING_TABLES = CURIOSITY_LANE_TABLES | INTENTION_LANE_TABLES | SELF_REFERENCE_TABLES

# --- the observable ---------------------------------------------------------------------------------------
_START = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
# Words that write, lock, or change the session. Checked as whole words outside string literals and quoted
# identifiers. INTO catches SELECT ... INTO (which creates a table). FOR UPDATE / FOR SHARE lock rows.
_WRITE_WORDS = re.compile(
    r"\b(insert|update|delete|merge|upsert|create|drop|alter|truncate|grant|revoke|copy|call|do|lock|vacuum|"
    r"analyze|cluster|reindex|refresh|comment|set|reset|notify|listen|unlisten|execute|prepare|deallocate|"
    r"discard|checkpoint|load|import|security|into|begin|commit|rollback|savepoint|release)\b",
    re.IGNORECASE)
# Calls that change the session or role, write, or run SQL handed to them as text (whose tables neither the word
# check nor the EXPLAIN plan can see: ts_stat('SELECT ... FROM curiosity_finding_bet') shows only a Function Scan).
_DENY_FUNCTIONS = (r"pg_\w+|set_config|current_setting|dblink\w*|lo_\w+|nextval|setval|currval|txid_\w+|"
                   r"ts_stat|ts_rewrite|\w*_to_xml\w*|xmlparse|\w*_to_xmlschema|json_populate\w*|"
                   r"jsonb_populate\w*|binary_upgrade\w*")
_SIDE_EFFECT_CALLS = re.compile(rf"\b({_DENY_FUNCTIONS})\s*\(", re.IGNORECASE)
_DENY_FUNCTION_NAME = re.compile(rf"^(?:\w+\.)?({_DENY_FUNCTIONS})$", re.IGNORECASE)
# Postgres escape strings (E'\''), Unicode escapes (U&'...') and any backslash: the literal stripper below reads
# standard strings only, so anything that changes how a quote is read is refused before it can hide code.
_ESCAPE_PREFIX = re.compile(r"(?<![A-Za-z0-9_$])(e|u&)'", re.IGNORECASE)
_STRING = re.compile(r"'(?:[^']|'')*'")
_QUOTED_IDENT = re.compile(r'"(?:[^"]|"")*"')
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")


def _strip_literals(sql: str) -> str:
    """The SQL with string literals blanked, so a word inside a literal is never a keyword or a table."""
    return _STRING.sub("''", sql)


def check_observable(sql: Any) -> str:
    """The observable SQL, normalised (one trailing semicolon dropped), or ValueError naming why it is refused.

    v1 supports one form only: a single read-only SELECT (or WITH ... SELECT) that returns one numeric scalar.
    The scalar shape is checked at grading time (the query runs); here only the statement's shape is checked.
    The real boundary is the grader's session: READ ONLY, statement_timeout, and SET ROLE orion_readonly."""
    q = " ".join(str(sql or "").split())
    if q.endswith(";"):
        q = q[:-1].rstrip()
    if not q:
        raise ValueError("empty observable")
    if len(q) > MAX_SQL_CHARS:
        raise ValueError(f"observable longer than {MAX_SQL_CHARS} characters")
    if "--" in q or "/*" in q:
        raise ValueError("no comments in the observable")
    if "\\" in q or _ESCAPE_PREFIX.search(q):
        raise ValueError("no backslashes or E'' / U&'' strings in the observable")
    bare = _strip_literals(q)
    if "'" in bare.replace("''", ""):
        raise ValueError("unbalanced string literal")
    if ";" in bare:
        raise ValueError("one statement only: no semicolon inside the observable")
    if "$" in bare:
        raise ValueError("no dollar quoting or parameters in the observable")
    if not _START.match(q):
        raise ValueError("read only: the observable must start with SELECT or WITH")
    words = _QUOTED_IDENT.sub('""', bare)
    found = _WRITE_WORDS.search(words)
    if found:
        raise ValueError(f"read only: '{found.group(1).lower()}' is not allowed in the observable")
    # Quoted identifiers keep their text here ("set_config"( is still a call to set_config).
    found = _SIDE_EFFECT_CALLS.search(bare.replace('"', ""))
    if found:
        raise ValueError(f"{found.group(1).lower()}() is not allowed in the observable")
    return q


def lexical_tables(sql: str) -> set[str]:
    """Every identifier in the SQL (outside string literals) that names a self-grading table, unquoted and
    lower-cased, schema prefix ignored. A lexical net under the grader's plan check (``plan_relations``)."""
    bare = _strip_literals(sql)
    names = {m.group(0).lower() for m in _IDENT.finditer(bare.replace('"', " "))}
    return names & SELF_GRADING_TABLES


def wrapped(sql: str) -> str:
    """The form the grader runs: a subquery capped at two rows. A second statement inside it is a syntax error, and
    Postgres parses the whole string before running any of it, so a chain never runs; LIMIT 2 is enough to tell
    one row from many without pulling a huge result."""
    return f"SELECT * FROM ({sql}) AS observable LIMIT 2"


def plan_functions(plan: Any) -> list[str]:
    """Denied functions a plan scans ("Function Name" of a Function Scan), sorted."""
    out: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            name = node.get("Function Name")
            if isinstance(name, str) and _DENY_FUNCTION_NAME.match(name):
                out.add(name.lower())
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(plan)
    return sorted(out)


def plan_relations(plan: Any) -> set[str]:
    """Every "Relation Name" in an EXPLAIN (FORMAT JSON) plan, so a view is checked by the tables it reads."""
    out: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            name = node.get("Relation Name")
            if isinstance(name, str):
                out.add(name.lower())
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(plan)
    return out


def self_graded_tables(sql: str, plan: Any = None) -> list[str]:
    """Sorted self-grading tables the bet reads: lexically, and in its plan when one is given."""
    return sorted(lexical_tables(sql) | (plan_relations(plan) & SELF_GRADING_TABLES))


# --- expected, deadline, stated_p ----------------------------------------------------------------------------
_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_CMP = re.compile(rf"^\s*(>|<|==)\s*({_NUM})\s*$")
_BETWEEN = re.compile(rf"^\s*between\s+({_NUM})\s+(?:and\s+)?({_NUM})\s*$", re.IGNORECASE)
_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(m|min|mins|minutes?|h|hrs?|hours?|d|days?|w|weeks?)\s*$",
                       re.IGNORECASE)


@dataclass(frozen=True)
class Expected:
    op: str                   # '>', '<', '==', 'between'
    a: float
    b: Optional[float] = None

    def text(self) -> str:
        if self.op == "between":
            return f"between {_fmt(self.a)} {_fmt(self.b)}"
        return f"{self.op} {_fmt(self.a)}"

    def holds(self, value: float) -> bool:
        if self.op == ">":
            return value > self.a
        if self.op == "<":
            return value < self.a
        if self.op == "==":
            return math.isclose(value, self.a, rel_tol=1e-9, abs_tol=1e-9)
        lo, hi = sorted((self.a, float(self.b)))
        return lo <= value <= hi


def _fmt(x: Optional[float]) -> str:
    return "" if x is None else (str(int(x)) if float(x).is_integer() and abs(x) < 1e15 else repr(float(x)))


def _finite(text: str) -> float:
    v = float(text)
    if not math.isfinite(v):
        raise ValueError("not a finite number")
    return v


def parse_expected(raw: Any) -> Expected:
    """One of "> x", "< x", "== x", "between a b" (x, a, b numbers). ValueError otherwise."""
    text = " ".join(str(raw or "").split())
    m = _CMP.match(text)
    if m:
        return Expected(m.group(1), _finite(m.group(2)))
    m = _BETWEEN.match(text)
    if m:
        return Expected("between", _finite(m.group(1)), _finite(m.group(2)))
    raise ValueError("expected must be one of '> x', '< x', '== x', 'between a b'")


def _aware(at: datetime) -> datetime:
    return at if at.tzinfo is not None else at.replace(tzinfo=timezone.utc)


def parse_deadline(raw: Any, placed_at: datetime) -> tuple[datetime, bool]:
    """(deadline, clamped). An ISO time or a duration ("6h", "3 days", "90m", "2w"), clamped to [1 h, 14 d]
    after placement. ValueError when it is neither."""
    placed = _aware(placed_at)
    text = str(raw or "").strip()
    if not text:
        raise ValueError("no deadline")
    m = _DURATION.match(text)
    if m:
        n, unit = float(m.group(1)), m.group(2).lower()[0]
        span = {"m": timedelta(minutes=n), "h": timedelta(hours=n), "d": timedelta(days=n),
                "w": timedelta(weeks=n)}[unit]
        at = placed + span
    else:
        try:
            at = _aware(datetime.fromisoformat(text.replace("Z", "+00:00")))
        except ValueError:
            raise ValueError("deadline must be an ISO time or a duration like '6h' or '3d'") from None
    lo, hi = placed + MIN_DEADLINE, placed + MAX_DEADLINE
    clamped = min(max(at, lo), hi)
    return clamped, clamped != at


def parse_stated_p(raw: Any) -> tuple[float, bool]:
    """(p, clamped). Must be a number strictly inside (0, 1); a percent like "95%" is read as 0.95. Clamped to
    [0.02, 0.98] like the other bets."""
    text = str(raw if raw is not None else "").strip()
    pct = text.endswith("%")
    try:
        p = float(text[:-1] if pct else text) if not isinstance(raw, (int, float)) or isinstance(raw, bool) \
            else float(raw)
    except ValueError:
        raise ValueError("stated_p must be a number in (0, 1)") from None
    if isinstance(raw, bool):
        raise ValueError("stated_p must be a number in (0, 1)")
    if pct:
        p /= 100.0
    if not math.isfinite(p) or not 0.0 < p < 1.0:
        raise ValueError("stated_p must be strictly between 0 and 1")
    c = min(P_MAX, max(P_MIN, p))
    return c, c != p


# --- the clause on the :TurnOutcome -------------------------------------------------------------------------
# Property names on the run's :TurnOutcome. Prefixed, so they never collide with the node's other fields.
# bet_prior_ids is last: it is a link, not part of the bet, so it never makes a clause (parse_clause has_bet).
PROPS = ("bet_observable", "bet_expected", "bet_deadline", "bet_stated_p", "bet_why", "no_bet", "bet_prior_ids")
MAX_PRIOR_LINKS = 2


@dataclass(frozen=True)
class FindingBetDecision:
    """What the run said, parsed. status 'placed' carries every bet field; 'no_bet' carries reason only.

    no_bet reasons: ``stated: <why>`` (the run wrote no_bet), ``absent`` (nothing written),
    ``unparsed: <what failed>`` (a clause was written and did not parse), ``graph_unread``."""
    status: str
    reason: Optional[str] = None
    observable: Optional[str] = None
    expected: Optional[Expected] = None
    deadline: Optional[datetime] = None
    stated_p: Optional[float] = None
    why: Optional[str] = None
    clamped: tuple[str, ...] = ()
    # The live beliefs the run said this bet tests (t.bet_prior_ids), and why a named one was not linked.
    prior_ids: tuple[str, ...] = ()
    prior_link_reason: Optional[str] = None

    @property
    def placed(self) -> bool:
        return self.status == STATUS_PLACED


def _clip(text: Any, cap: int = CAP_TEXT) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= cap else s[: cap - 1] + "…"


def _present(v: Any) -> bool:
    return v is not None and not (isinstance(v, str) and not v.strip()) and v is not False


def parse_clause(props: Optional[Mapping[str, Any]], placed_at: datetime) -> FindingBetDecision:
    """The run's bet, or no_bet with the reason. Pure. Any malformed field places nothing."""
    props = props or {}
    has_bet = any(_present(props.get(k)) for k in PROPS[:5])
    no_bet = props.get("no_bet")
    if not has_bet:
        if _present(no_bet):
            why = "" if no_bet is True else _clip(no_bet)
            return FindingBetDecision(STATUS_NO_BET, f"stated: {why}" if why else "stated")
        return FindingBetDecision(STATUS_NO_BET, "absent")
    if _present(no_bet):
        return FindingBetDecision(STATUS_NO_BET, "unparsed: both a bet and no_bet were written")
    try:
        observable = check_observable(props.get("bet_observable"))
        expected = parse_expected(props.get("bet_expected"))
        deadline, d_clamped = parse_deadline(props.get("bet_deadline"), placed_at)
        p, p_clamped = parse_stated_p(props.get("bet_stated_p"))
    except ValueError as exc:
        return FindingBetDecision(STATUS_NO_BET, _clip(f"unparsed: {exc}"))
    why = _clip(props.get("bet_why"))
    if not why:
        return FindingBetDecision(STATUS_NO_BET, "unparsed: no why tying the bet to the finding")
    return FindingBetDecision(
        STATUS_PLACED, None, observable=observable, expected=expected, deadline=deadline, stated_p=p, why=why,
        clamped=tuple(k for k, c in (("deadline", d_clamped), ("stated_p", p_clamped)) if c))


def bet_cypher(run_id: str) -> str:
    """The bet properties THIS run wrote on its :TurnOutcome (the run-id shape outcome_for_run_cypher accepts)."""
    from orion.curiosity.worldview import _RUN_ID_RE, LABEL_TURN_OUTCOME

    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    fields = ", ".join(f"t.{p} AS {p}" for p in PROPS)
    return (f"MATCH (t:{LABEL_TURN_OUTCOME}) WHERE t.run_id = '{run_id}' "
            f"RETURN {fields} ORDER BY t.written_at DESC LIMIT 1")


def named_priors(raw: Any) -> tuple[str, ...]:
    """The belief ids written in t.bet_prior_ids, in order, without repeats. A run may write a list,
    the text ``[a, b]`` or one bare id. This only splits; ``link_priors`` decides what is real."""
    parts = raw if isinstance(raw, (list, tuple)) else str(raw or "").strip().removeprefix("[").removesuffix("]").split(",")
    ids = (str(p).strip().strip("\"'") for p in parts)
    return tuple(dict.fromkeys(i for i in ids if i))


def link_priors(named: Iterable[str], live: Iterable[str]) -> tuple[tuple[str, ...], Optional[str]]:
    """(linked ids, reason). Each named id must equal one live belief's id exactly; one that does not is left out,
    and the reason says which. More than MAX_PRIOR_LINKS links nothing: code does not choose for Orion."""
    named, live = tuple(named), set(live)
    if len(named) > MAX_PRIOR_LINKS:
        return (), f"more than {MAX_PRIOR_LINKS} beliefs named: {len(named)}"
    bad = [i for i in named if i not in live]
    return (tuple(i for i in named if i in live),
            _clip("not a live belief: " + ", ".join(bad)) if bad else None)


def read_bet(reader: Any, run_id: str, placed_at: datetime) -> FindingBetDecision:
    """Synchronous (callers use asyncio.to_thread). An unreadable graph is no_bet 'graph_unread', never a bet.
    A belief link that cannot be checked costs the link only, never the bet."""
    if reader is None:
        return FindingBetDecision(STATUS_NO_BET, "graph_unread")
    try:
        rows = reader.query(bet_cypher(run_id))
    except Exception:  # noqa: BLE001 -- unknown, never a guessed bet
        return FindingBetDecision(STATUS_NO_BET, "graph_unread")
    props = rows[0] if rows else None
    decision = parse_clause(props, placed_at)
    named = named_priors((props or {}).get("bet_prior_ids"))
    if not decision.placed or not named:
        return decision
    from orion.curiosity.worldview import LIVE_PRIOR_IDS_CYPHER

    try:
        live = {str(r.get("prior_id") or "") for r in reader.query(LIVE_PRIOR_IDS_CYPHER)}
    except Exception:  # noqa: BLE001 -- the bet stands without its link
        return replace(decision, prior_link_reason="beliefs_unread")
    ids, reason = link_priors(named, live)
    return replace(decision, prior_ids=ids, prior_link_reason=reason)


# --- grading -----------------------------------------------------------------------------------------------
def bet_id_for(run_id: str) -> str:
    return f"{FACULTY}:{run_id}"


def correlation_for(run_id: str) -> str:
    # Never the bare run_id: prediction_turn_self_bet's turn rows are keyed by correlation_id, and the turn-bet
    # settler skips any thought_decision whose correlation_id already has a row.
    return f"finding:{run_id}"


def scalar_value(rows: Any) -> tuple[Optional[float], Optional[str]]:
    """(value, None) for exactly one row of exactly one finite numeric column, else (None, void_reason)."""
    if not isinstance(rows, (list, tuple)) or not rows:
        return None, "no_row"
    if len(rows) > 1:
        return None, "more_than_one_row"
    row = rows[0]
    values = list(row.values()) if isinstance(row, Mapping) else list(row) if isinstance(row, (list, tuple)) \
        else [row]
    if len(values) != 1:
        return None, "not_one_column"
    v = values[0]
    if v is None:
        return None, "null_value"
    if isinstance(v, bool) or not isinstance(v, (int, float, Decimal)):
        return None, "non_numeric"
    f = float(v)
    if not math.isfinite(f):
        return None, "non_numeric"
    return f, None


def settle_row(bet: Mapping[str, Any], now: datetime, *, value: Optional[float] = None,
               void_reason: Optional[str] = None) -> dict:
    """One prediction_turn_self_bet row for a graded (value) or void (void_reason) finding bet.

    ``bet``: a curiosity_finding_bet row (run_id, placed_at, stated_p, expected_op, expected_a, expected_b)."""
    run_id = str(bet["run_id"])
    p = float(bet["stated_p"])
    row = {"bet_id": bet_id_for(run_id), "correlation_id": correlation_for(run_id), "faculty": FACULTY,
           "claim_kind": CLAIM_KIND, "caller": CALLER, "placed_at": bet["placed_at"], "settled_at": now,
           "status": "void", "void_reason": None, "stated_p": p, "stated_lo": None, "stated_hi": None,
           "coverage": COVERAGE_UNUSED, "observed": None, "reference": None, "hit": None}
    if void_reason or value is None:
        row["void_reason"] = _clip(void_reason or "no_value", 200)
        return row
    exp = Expected(str(bet["expected_op"]), float(bet["expected_a"]),
                   None if bet.get("expected_b") is None else float(bet["expected_b"]))
    hit = exp.holds(float(value))
    row.update(status="happened" if hit else "not_happened", observed=float(value), hit=hit)
    return row


def bet_surprisal(stated_p: float, hit: bool) -> float:
    """-ln q(outcome) of the bet: the shared formula (orion/prediction/surprisal.py)."""
    from orion.prediction.surprisal import outcome_surprisal

    return outcome_surprisal(float(stated_p), bool(hit))


__all__ = [
    "CALLER", "CLAIM_KIND", "EXPIRY_AFTER_DEADLINE", "Expected", "FACULTY", "FindingBetDecision", "MAX_DEADLINE",
    "MIN_DEADLINE", "PROPS", "SELF_GRADING_TABLES", "STATEMENT_TIMEOUT_MS", "STATUS_NO_BET", "STATUS_PLACED",
    "bet_cypher", "bet_id_for", "bet_surprisal", "check_observable", "correlation_for", "lexical_tables",
    "parse_clause", "parse_deadline", "parse_expected", "parse_stated_p", "plan_relations", "read_bet",
    "scalar_value", "self_graded_tables", "settle_row", "independence_key", "normalize_observable", "one_per_observable_thread_day",
]


# --- calibration independence (Orion review of PR #4711, point 10) -----------------------------------------------
# Two bets on the same query, on the same thread, on the same day are one look at the world, not two. Counting both
# would let a run that re-bets the same number inflate its own calibration record. Keep at most one per key.
def normalize_observable(sql: str) -> str:
    """The observable as a comparison key: whitespace collapsed and case folded. Two spellings of one query
    that differ only in layout or keyword case get one key."""
    return " ".join(str(sql or "").split()).casefold()


def independence_key(observable: str, thread: Optional[str], at: datetime) -> tuple[str, str, str]:
    """(normalized observable, thread, UTC day). ``thread`` is the finding's nearest earlier writing
    (curiosity_finding_register.nearest_ref); a bet with no thread is its own thread (pass its run_id)."""
    day = (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).date().isoformat()
    return normalize_observable(observable), str(thread or ""), day


def one_per_observable_thread_day(items: Iterable[T], key: Callable[[T], tuple]) -> list[T]:
    """The first item per independence key, in input order (pass newest first to keep the newest)."""
    seen: set = set()
    out: list[T] = []
    for item in items:
        k = key(item)
        if k in seen:
            continue
        seen.add(k)
        out.append(item)
    return out
