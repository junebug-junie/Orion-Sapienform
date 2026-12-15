from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from orion.discussion_window.timeframe import parse_journal_discussion_lookback_seconds


ExecutionMode = Literal["sync", "async_capable"]


class WorkflowStepDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str
    description: str
    adapter: str


class WorkflowDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow_id: str
    display_name: str
    description: str
    aliases: List[str] = Field(default_factory=list)
    user_invocable: bool = True
    autonomous_invocable: bool = False
    execution_mode: ExecutionMode = "sync"
    may_call_actions: bool = False
    persistence_policy: str
    result_surface: str
    steps: List[WorkflowStepDefinition] = Field(default_factory=list)
    feature_flags: List[str] = Field(default_factory=list)
    settings_guards: List[str] = Field(default_factory=list)
    planner_hints: List[str] = Field(default_factory=list)


class WorkflowInvocationMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow_id: str
    matched_alias: str
    normalized_prompt: str
    confidence: float = 1.0
    resolver: Literal["alias_registry"] = "alias_registry"
    pr_number: Optional[int] = None


def _normalize_text(text: str) -> str:
    lowered = (text or "").strip().lower()
    lowered = re.sub(r"^[\s,;:.-]*(hey|hi|hello)\s+orion[\s,;:.-]*", "", lowered)
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


_WORKFLOWS: tuple[WorkflowDefinition, ...] = (
    WorkflowDefinition(
        workflow_id="dream_cycle",
        display_name="Dream Cycle",
        description="Bounded cognition workflow that gathers dream context, runs the dream routine, interprets the result, and may surface a concise completion summary.",
        aliases=[
            "run your dream cycle",
            "dream now",
            "do a dream pass",
            "run a dream pass",
            "dream cycle",
        ],
        user_invocable=True,
        autonomous_invocable=True,
        execution_mode="sync",
        may_call_actions=False,
        persistence_policy="dream artifact persistence follows the existing dream_cycle verb and downstream dream.result.v1 contracts.",
        result_surface="Return a concise user-visible summary with dream outcome and any persisted artifact notes.",
        steps=[
            WorkflowStepDefinition(step_id="gather_context", description="Gather bounded dream context via existing recall profile.", adapter="verb:dream_cycle"),
            WorkflowStepDefinition(step_id="dream_routine", description="Run the existing dream routine.", adapter="verb:dream_cycle"),
            WorkflowStepDefinition(step_id="interpret", description="Interpret and reflect on the resulting dream output.", adapter="verb:dream_cycle"),
        ],
        planner_hints=["Use when the user explicitly asks Orion to run its dream cycle or dream pass."],
    ),
    WorkflowDefinition(
        workflow_id="journal_pass",
        display_name="Journal Pass",
        description="Bounded journaling workflow that reuses the existing structured journal compose path and append-only journal persistence boundary.",
        aliases=[
            "do a journal pass",
            "journal now",
            "write a journal entry",
            "run a journal reflection",
            "journal pass",
        ],
        user_invocable=True,
        autonomous_invocable=False,
        execution_mode="sync",
        may_call_actions=False,
        persistence_policy="Compose through journal.compose and persist only through the existing append-only journal.entry.write.v1 boundary.",
        result_surface="Return the drafted journal title/body summary and whether an entry was persisted.",
        steps=[
            WorkflowStepDefinition(step_id="normalize_trigger", description="Build a manual journal trigger from the chat request.", adapter="journaler:manual_trigger"),
            WorkflowStepDefinition(step_id="compose", description="Invoke the existing journal.compose path.", adapter="journaler:compose_request"),
            WorkflowStepDefinition(step_id="persist", description="Persist through journal.entry.write.v1.", adapter="journaler:append_only_write"),
        ],
        planner_hints=["Use when the user explicitly asks for a journal pass or journal entry."],
    ),
    WorkflowDefinition(
        workflow_id="journal_discussion_window_pass",
        display_name="Journal discussion window",
        description=(
            "Bounded journaling workflow that reads a time window from persisted chat_history_log "
            "(skills.chat.discussion_window.v1), then composes and persists via journal.compose and journal.entry.write.v1."
        ),
        aliases=[
            "journal the last 34 minutes",
            "journal the last hour",
            "journal our chat discussion for the last day",
            "journal our chat discussion",
            "do a journal discussion pass",
        ],
        user_invocable=True,
        autonomous_invocable=False,
        execution_mode="sync",
        may_call_actions=False,
        persistence_policy="Compose through journal.compose and persist only through journal.entry.write.v1; chat turns are read-only from SQL.",
        result_surface="Return window bounds, turn count, persisted journal entry id, and a short summary.",
        steps=[
            WorkflowStepDefinition(
                step_id="discussion_window",
                description="Fetch bounded discussion turns from chat_history_log.",
                adapter="verb:skills.chat.discussion_window.v1",
            ),
            WorkflowStepDefinition(step_id="compose", description="Invoke journal.compose with prompt_seed from transcript.", adapter="journaler:compose_request"),
            WorkflowStepDefinition(step_id="persist", description="Persist through journal.entry.write.v1.", adapter="journaler:append_only_write"),
        ],
        planner_hints=[
            "Use when the user asks to journal recent chat or discussion for an explicit minutes/hours/day window.",
        ],
    ),
    WorkflowDefinition(
        workflow_id="self_review",
        display_name="Self Review",
        description=(
            "Asks Hub to take one curiosity self-inquiry turn now: Orion reads their own records "
            "and repo and revises their self-definition. Replaced the retired self-study "
            "reflection loop on 2026-10-30."
        ),
        aliases=[
            "run a self review",
            "do a self review",
            "reflect on yourself",
            "run self study",
            "do a metacognitive review",
            "self review",
        ],
        user_invocable=True,
        autonomous_invocable=True,
        execution_mode="sync",
        may_call_actions=False,
        persistence_policy=(
            "Writes nothing itself. The self-inquiry run persists through curiosity's own path "
            "(its journal, the worldview graph, and self_concept_history self:definition)."
        ),
        result_surface="Return whether the self-inquiry request was published; the run itself takes ~20 minutes.",
        steps=[
            WorkflowStepDefinition(
                step_id="request_self_inquiry",
                description="Publish one CuriositySelfInquiryRequestV1; Hub runs tick_self_inquiry(force=True).",
                adapter="bus:orion:curiosity:self_inquiry:request",
            ),
        ],
        planner_hints=["Use when the user explicitly asks Orion for a self review or metacognitive review."],
    ),
    WorkflowDefinition(
        workflow_id="pr_review_claim",
        display_name="PR Review Claim",
        description=(
            "Asks Hub to start Orion's code review of that pull request now: its round-up, with no queue wait."
        ),
        aliases=[
            "review this pr",
            "review pr",
            "take this code review",
            "claim this code review",
            "orion review this pr",
        ],
        user_invocable=True,
        autonomous_invocable=False,
        execution_mode="sync",
        may_call_actions=False,
        persistence_policy=(
            "Writes nothing itself. Hub's session round-up loop stores the ask and starts the review."
        ),
        result_surface="Return whether the PR review claim request was published.",
        steps=[
            WorkflowStepDefinition(
                step_id="request_pr_review_claim",
                description="Publish one PrReviewClaimRequestV1; Hub runs claim_pr_review.",
                adapter="bus:orion:session_threads:review_claim:request",
            ),
        ],
        planner_hints=["Use when the user asks Orion to review a specific numbered pull request."],
    ),
    WorkflowDefinition(
        workflow_id="concept_induction_pass",
        display_name="Concept Induction Pass",
        description="Bounded concept review workflow that inspects existing concept induction profiles and synthesizes a compact review without uncontrolled mutation.",
        aliases=[
            "run concept induction",
            "do a concept induction pass",
            "run through your concept induction graphs",
            "review your concept induction graph",
            "inspect concept induction profiles",
            "concept induction pass",
        ],
        user_invocable=True,
        autonomous_invocable=True,
        execution_mode="sync",
        may_call_actions=False,
        persistence_policy="Read existing concept profile state; do not mutate graph/profile state unless an existing safe bounded path is explicitly invoked elsewhere.",
        result_surface="Return a bounded profile review covering concepts, clusters, tensions, and profile freshness when available.",
        steps=[
            WorkflowStepDefinition(step_id="load_profiles", description="Load current concept induction profiles from the existing profile store.", adapter="concept_store:load_profiles"),
            WorkflowStepDefinition(step_id="review", description="Synthesize a compact concept review from loaded profiles.", adapter="concept_store:review_profiles"),
        ],
        planner_hints=["Use when the user explicitly asks to run or inspect concept induction graphs/profiles."],
    ),
    WorkflowDefinition(
        workflow_id="github_compactor_pass",
        display_name="GitHub Compactor",
        description="Daily compaction of merged PR descriptions into a repo development digest (memory card + journal).",
        aliases=[
            "run github compactor",
            "compact recent prs",
            "github compactor pass",
            "what have we been building",
        ],
        user_invocable=True,
        autonomous_invocable=True,
        execution_mode="sync",
        may_call_actions=False,
        persistence_policy="Supersede one active memory card (repo_dev_snapshot slot) and append one journal entry per run.",
        result_surface="Return PR count, card summary preview, and journal entry id.",
        steps=[
            WorkflowStepDefinition(step_id="fetch_prs", description="Fetch merged PRs with descriptions.", adapter="verb:skills.repo.github_recent_prs.v1"),
            WorkflowStepDefinition(step_id="compact", description="LLM compact digest JSON.", adapter="verb:github_compactor_digest_v1"),
            WorkflowStepDefinition(step_id="persist_card", description="Supersede repo_dev_snapshot card.", adapter="memory_cards:compactor_slot"),
            WorkflowStepDefinition(step_id="persist_journal", description="Append journal entry.", adapter="journaler:append_only_write"),
        ],
        planner_hints=["Use when the user asks to compact recent GitHub PR activity into repo development memory."],
    ),
    WorkflowDefinition(
        workflow_id="chat_history_compactor_pass",
        display_name="Chat History Compactor",
        description="Compact bounded chat_history_log windows into indexed memory cards (optional journal).",
        aliases=[
            "compact chat history",
            "compact last 24 hours of chat",
            "compact the last 24 hours of chat into a memory digest",
            "compact the last 6 hours of chat into a memory digest",
            "chat history compactor",
        ],
        user_invocable=True,
        autonomous_invocable=True,
        execution_mode="sync",
        may_call_actions=False,
        persistence_policy="Upsert one indexed memory card per window key; optional append-only journal entry.",
        result_surface="Return turn count, compactor_index, card summary preview, card_id.",
        steps=[
            WorkflowStepDefinition(step_id="fetch_window", description="Fetch discussion window from SQL.", adapter="verb:skills.chat.discussion_window.v1"),
            WorkflowStepDefinition(step_id="compact", description="LLM compact digest JSON.", adapter="verb:chat_history_compactor_digest_v1"),
            WorkflowStepDefinition(step_id="persist_card", description="Upsert indexed memory card.", adapter="memory_cards:compactor_index"),
            WorkflowStepDefinition(step_id="persist_journal", description="Optional journal append.", adapter="journaler:append_only_write"),
        ],
        planner_hints=["Use when the operator asks to compact recent Hub chat into a durable memory digest."],
    ),
)

_WORKFLOW_INDEX = {workflow.workflow_id: workflow for workflow in _WORKFLOWS}
_ALIAS_INDEX: dict[str, WorkflowDefinition] = {}
for workflow in _WORKFLOWS:
    for alias in workflow.aliases:
        _ALIAS_INDEX[_normalize_text(alias)] = workflow


def list_workflows(*, user_invocable_only: bool = False) -> List[WorkflowDefinition]:
    workflows = list(_WORKFLOWS)
    if user_invocable_only:
        workflows = [workflow for workflow in workflows if workflow.user_invocable]
    return workflows


def get_workflow_definition(workflow_id: str) -> Optional[WorkflowDefinition]:
    return _WORKFLOW_INDEX.get(workflow_id)


def workflow_registry_payload(*, user_invocable_only: bool = False) -> List[Dict[str, Any]]:
    return [workflow.model_dump(mode="json") for workflow in list_workflows(user_invocable_only=user_invocable_only)]


_PR_REVIEW_NUMBER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"#\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(?:pr|pull\s+request)\s*[:#]?\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\bpull\s*/\s*(\d+)\b", re.IGNORECASE),
)


def parse_pr_review_claim_number(prompt: str) -> Optional[int]:
    """Extract a GitHub PR number from common chat forms (#1234, PR 1234, pr:1234, pull/1234)."""
    text = prompt or ""
    for pattern in _PR_REVIEW_NUMBER_PATTERNS:
        match = pattern.search(text)
        if match:
            number = int(match.group(1))
            if number >= 1:
                return number
    return None


# A review ask is a command, so the WHOLE message must be the ask: optional greeting and politeness, a review
# verb, one PR, optional politeness. A PR link, or the word "review", inside a longer message is not an ask:
# "implement <PR link>" is work for Orion's turn (Juniper, 2026-12-13 and 2026-12-15). A miss is cheap (Orion
# still gets the message); a false hit swallows her message and starts a half-hour review.
_REVIEW_PR_REF = (
    r"(?:(?:https?://)?(?:www\.)?github\.com/[\w.-]+/[\w.-]+/pull/\d+(?:[/?#][^\s<>]*)?"
    r"|pull\s*/\s*\d+"
    r"|(?:(?:pr|pull\s+request)\s*[:#]?\s*)?#\s*\d+"
    r"|(?:pr|pull\s+request)\s*[:#]?\s*\d+)"
)
_REVIEW_LEAD = (
    r"\W*(?:(?:hey|hi|hello|ok|okay)\b\W*)?(?:orion\b\W*)?"
    r"(?:(?:please|pls|can\s+you|could\s+you|would\s+you|will\s+you)\b\W*)*"
)
_REVIEW_VERB = (
    r"(?:(?:code[\s-]+)?(?:re-?)?review"
    r"|(?:take|claim|do|start|run)\s+(?:(?:this|the|a|an|your)\s+)?(?:(?:code|pr)\s+)?review(?:\s+(?:of|on|for))?)\b"
)
_REVIEW_TAIL = r"(?:\W+(?:please|pls|now|again|asap|next|for\s+me|thanks|thank\s+you|orion)\b)*\W*"
_REVIEW_OBJECT = r"(?:(?:this|the|my)\s+)?(?:(?:pr|pull\s+request)\b\W*)?"
_PR_REVIEW_ASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "review PR #1234", "take this code review for <link>", "review this pr: <link>"
    re.compile(
        rf"{_REVIEW_LEAD}{_REVIEW_VERB}[\s:,-]*{_REVIEW_OBJECT}"
        rf"(?P<ref>{_REVIEW_PR_REF})(?:[\s:,(-]+(?P<ref2>{_REVIEW_PR_REF}))?{_REVIEW_TAIL}",
        re.IGNORECASE,
    ),
    # "<link> review this please"
    re.compile(
        rf"{_REVIEW_LEAD}(?P<ref>{_REVIEW_PR_REF})(?P<ref2>)[\s:,.-]+(?:(?:please|pls)\s+)?{_REVIEW_VERB}"
        rf"(?:\s+(?:this|it|the))?(?:\s+(?:pr|pull\s+request))?{_REVIEW_TAIL}",
        re.IGNORECASE,
    ),
)


def parse_pr_review_ask(prompt: str) -> Optional[int]:
    """The PR number when the whole message asks Orion to review one PR, else None."""
    for pattern in _PR_REVIEW_ASK_PATTERNS:
        match = pattern.fullmatch(prompt or "")
        if match is None:
            continue
        numbers = {parse_pr_review_claim_number(ref) for ref in (match["ref"], match["ref2"]) if ref}
        if len(numbers) == 1:
            return numbers.pop()
    return None


def _journal_discussion_window_command_intent(lowered: str) -> bool:
    """True when the prompt is clearly a user-directed journal/log command, not a passing mention of journaling."""
    s = (lowered or "").strip()
    if re.search(r"\bjournal\s+discussion\s+pass\b", s) or re.search(r"\bdo\s+a\s+journal\s+discussion\s+pass\b", s):
        return True
    return bool(re.match(r"^(please\s+)?(journal|log(\s+our\s+chat)?)\b", s))


def resolve_user_workflow_invocation(prompt: str, *, allow_workflow_ids: Iterable[str] | None = None) -> Optional[WorkflowInvocationMatch]:
    normalized_prompt = _normalize_text(prompt)
    if not normalized_prompt:
        return None

    allowed = set(allow_workflow_ids or _WORKFLOW_INDEX.keys())
    best: Optional[WorkflowInvocationMatch] = None
    for alias, workflow in _ALIAS_INDEX.items():
        if workflow.workflow_id not in allowed:
            continue
        # PR review claim only resolves when the whole message is the ask (see block below).
        if workflow.workflow_id == "pr_review_claim":
            continue
        if normalized_prompt == alias or f" {alias} " in f" {normalized_prompt} ":
            candidate = WorkflowInvocationMatch(
                workflow_id=workflow.workflow_id,
                matched_alias=alias,
                normalized_prompt=normalized_prompt,
            )
            if best is None or len(alias) > len(best.matched_alias):
                best = candidate

    # Time-bounded chat discussion journaling: explicit durations (any minute count) and related phrases.
    if "journal_discussion_window_pass" in allowed:
        lowered = (prompt or "").strip().lower()
        if parse_journal_discussion_lookback_seconds(lowered) is not None and _journal_discussion_window_command_intent(lowered):
            synthetic = "journal_discussion_window_time_bounded_sql_v1"
            candidate = WorkflowInvocationMatch(
                workflow_id="journal_discussion_window_pass",
                matched_alias=synthetic,
                normalized_prompt=normalized_prompt,
            )
            if best is None or len(candidate.matched_alias) > len(best.matched_alias):
                best = candidate

    # Chat-driven PR review claim: the whole message must be the ask (parse_pr_review_ask), so nothing else competes.
    if "pr_review_claim" in allowed:
        pr_number = parse_pr_review_ask(prompt)
        if pr_number is not None:
            return WorkflowInvocationMatch(
                workflow_id="pr_review_claim",
                matched_alias=f"pr_review_claim_pr_{pr_number}",
                normalized_prompt=normalized_prompt,
                pr_number=pr_number,
            )
    return best
