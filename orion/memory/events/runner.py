"""Draft the test stories, run the builder on them, and score the result.

Model calls go through a GPU pool lease (``orion.evals.leased_llm``) and stay on the mesh. Two different local
models: one drafts what Juniper corrects, another is the builder under test. Whichever model answers is
checked on every reply, because a lane's name does not prove what is loaded there.

Everything returned for printing is ids, counts and totals.
"""

from __future__ import annotations

import json
import uuid
from collections import Counter
from typing import Any, Callable, Optional

from orion.memory.events.build import MAX_TOKENS, Ask, Reply, build_story, builder_sha, prompt_sha
from orion.memory.events.prompt import prompt_version
from orion.memory.events.score import (
    RUNS_PER_STORY, StoryRuns, draft_difference, grouping_difference, judgement_items, score_run, scorer_sha, verdict)
from orion.memory.events.store import N_HELD_OUT, N_TUNING, Draft, GoldStore, InputStore, Part, Refused, now, permission, refuse_if_changed, write_private
from orion.schemas.memory_event import EventGraphV1

BUILDER_LANE = "agent"          # the distiller's lane and model
BUILDER_MODEL = "qwen3.8-flash-next"
DRAFT_LANE = "agent-gpu2"
CALL_TIMEOUT_SEC = 900.0
HOLDER = "operator:event-graph-story-test"


class WrongModel(RuntimeError):
    """The model that answered is not one this step may use."""


class UnreadableReply(ValueError):
    """The server threw the answer away because it was not JSON. One failed attempt, like any other bad answer."""


def is_builder_model(name: Optional[str]) -> bool:
    return BUILDER_MODEL in str(name or "").strip().lower().rsplit("/", 1)[-1]


def leased_ask(lane: Any) -> Ask:
    """``ask`` over an ``OperatorLane``, with the distiller's call options."""
    from orion.evals.leased_llm import LaneCallError

    def ask(prompt: str, temperature: float) -> Reply:
        try:
            body = lane.chat({"messages": [{"role": "user", "content": prompt}], "max_tokens": MAX_TOKENS,
                              "temperature": temperature, "response_format": {"type": "json_object"},
                              "chat_template_kwargs": {"enable_thinking": False}}, timeout_sec=CALL_TIMEOUT_SEC)
        except LaneCallError as exc:
            if "structured_output" in f"{exc} {exc.body}":
                raise UnreadableReply("server_rejected_json") from None
            # The upstream text can quote the prompt. Only the status leaves this function.
            raise LaneCallError(f"the model call failed (http {exc.status})", exc.status) from None
        choice = (body.get("choices") or [{}])[0]
        return Reply(str((choice.get("message") or {}).get("content") or ""), str(body.get("model") or ""))

    return ask


def _only(ask: Ask, allowed: Callable[[str], bool], why: str) -> Ask:
    def checked(prompt: str, temperature: float) -> Reply:
        reply = ask(prompt, temperature)
        if not reply.model or not allowed(reply.model):
            raise WrongModel(f"{why} (answered by: {reply.model or 'a model that did not say its name'})")
        return reply

    return checked


def draft_waiting(gold: GoldStore) -> tuple[list[str], list[str]]:
    """(stories to draft now, stories that wait for her own first grouping)."""
    ready, waiting = [], []
    for plan in gold.plans():
        if gold.draft(plan.story_id) or gold.gold(plan.story_id) or gold.is_locked(plan.story_id):
            continue
        (waiting if plan.group_first and gold.blank(plan.story_id) is None else ready).append(plan.story_id)
    return ready, waiting


def draft_story(inputs: InputStore, gold: GoldStore, story_id: str, ask: Ask) -> str:
    """One draft for Juniper to correct. Asked once: she is the check. Returns built or failed."""
    gold.refuse_draft(story_id)
    ask = _only(ask, lambda m: not is_builder_model(m), "the builder's own model may not draft the answers it is tested on")
    built = build_story(inputs.load(story_id), ask, votes=1)
    if built.failed:
        return "failed"
    model = next(m for c in built.conversations for m in c.models)
    gold.save_draft(story_id, Draft(graph=built.graph, model=model, prompt_version=prompt_version(), made_at=now()))
    return "built"


def run(inputs: InputStore, gold: GoldStore, part: Part, ask: Ask, *, say: Callable[[str], None] = lambda s: None) -> dict[str, Any]:
    """Every story of one part, three times each. A broken run (the seat was taken back) is carried on by the
    same command, with the answers it already has."""
    sha = builder_sha()
    allowed = permission(inputs, gold, part, sha)
    ids = list(allowed["held_out"]) if part == "held_out" else list(allowed["tuning"])
    run_id = allowed["resume"]
    if run_id is None:
        run_id = f"{part}-{now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        gold.record("started", run_id=run_id, part=part, set_id=allowed["set_id"], builder_sha=sha,
                    scorer_sha=scorer_sha(), prompt_sha=prompt_sha(), prompt_version=prompt_version(), stories=ids)
    ask = _only(ask, is_builder_model, "the builder is the distiller's model, and this was another one")
    for story_id in ids:
        story = inputs.load(story_id)
        for n in range(1, RUNS_PER_STORY + 1):
            path = gold.run_path(run_id, story_id, n)
            if path.exists():
                continue
            built = build_story(story, ask)
            write_private(path, json.dumps({   # saved before anything is scored
                "graph": built.graph.model_dump(mode="json"), "failed": built.failed,
                "conversations": [{"conversation_id": c.conversation_id, "outcome": c.outcome, "dropped": dict(c.dropped),
                                   "raw": c.raw, "models": c.models} for c in built.conversations]}, indent=1))
            say(f"{story_id} run {n} of {RUNS_PER_STORY}: {'failed' if built.failed else 'done'}")
    result = score_saved(inputs, gold, run_id)
    gold.record("finished", run_id=run_id, verdict=result["verdict"], models=result["models"], rows=result["rows"],
                scorer_sha=scorer_sha())
    return result


def _started(gold: GoldStore, run_id: str) -> dict[str, Any]:
    return next(e for e in gold.ledger() if e["what"] == "started" and e["run_id"] == run_id)


def _saved(gold: GoldStore, run_id: str, story_id: str) -> list[dict[str, Any]]:
    return [json.loads(gold.run_path(run_id, story_id, n).read_text(encoding="utf-8")) for n in range(1, RUNS_PER_STORY + 1)]


def score_saved(inputs: InputStore, gold: GoldStore, run_id: str) -> dict[str, Any]:
    """Totals for a run whose answers are all saved, with the judgements given so far."""
    start = _started(gold, run_id)
    if start["part"] == "held_out":
        refuse_if_changed(inputs, gold, next(e for e in gold.ledger() if e["what"] == "locked" and e["set_id"] == start["set_id"]))
    judgements = gold.judgements()
    stories, dropped, outcomes, models, steering, drafts = [], Counter(), Counter(), set(), [], []
    for story_id in start["stories"]:
        story, corrected = inputs.load(story_id), gold.gold(story_id)
        if corrected is None or not corrected.right:
            raise Refused(f"{story_id} is not marked right by Juniper, so there is nothing to score against.")
        runs = []
        for saved in _saved(gold, run_id, story_id):
            runs.append(score_run(story, EventGraphV1.model_validate(saved["graph"]), corrected.graph,
                                  failed=saved["failed"], judgements=judgements))
            for c in saved["conversations"]:
                dropped.update(c["dropped"])
                outcomes[c["outcome"]] += 1
                models.update(c["models"])
        stories.append(StoryRuns(story, corrected.graph, runs))
        blank, draft = gold.blank(story_id), gold.draft(story_id)
        if draft is not None:
            drafts.append((draft.graph, corrected.graph))
        if blank is not None:   # with no draft there was nothing to steer her, and a small difference proves nothing
            steering.append({"measured": True, **grouping_difference(blank.groups, corrected.graph)} if draft else {"measured": False})
    return {"run_id": run_id, "part": start["part"], "prompt_version": start["prompt_version"], "prompt_sha": start["prompt_sha"],
            "models": sorted(models), **verdict(stories, stories_needed=N_HELD_OUT if start["part"] == "held_out" else N_TUNING),
            "scorer_changed_since_the_run_began": start["scorer_sha"] != scorer_sha(), "conversations": dict(outcomes), "dropped_by_checks": dict(sorted(dropped.items())),
            "her_first_grouping_against_her_corrections": steering,
            "drafts_against_her_corrections": draft_difference(drafts)}


def waiting_run(gold: GoldStore) -> Optional[str]:
    """The newest run that waits for a person."""
    last: dict[str, str] = {}
    for e in gold.ledger():
        if e["what"] in ("finished", "judged"):
            last[e["run_id"]] = e["verdict"]
    return next((r for r, v in reversed(list(last.items())) if v == "NEEDS_JUDGEMENT"), None)


def questions(inputs: InputStore, gold: GoldStore, run_id: str) -> list[tuple[str, Any]]:
    """(story id, item) for every question a person has to answer about a run, answered or not."""
    out: dict[str, tuple[str, Any]] = {}
    for story_id in _started(gold, run_id)["stories"]:
        story, corrected = inputs.load(story_id), gold.gold(story_id)
        for saved in _saved(gold, run_id, story_id):
            for item in judgement_items(story, EventGraphV1.model_validate(saved["graph"]), corrected.graph):
                out.setdefault(item.key, (story_id, item))
    return list(out.values())


def to_judge(inputs: InputStore, gold: GoldStore, run_id: str) -> list[tuple[str, Any]]:
    """The questions nobody has answered yet."""
    done = gold.judgements()
    return [(story_id, item) for story_id, item in questions(inputs, gold, run_id) if item.key not in done]


def settle(inputs: InputStore, gold: GoldStore, run_id: str) -> dict[str, Any]:
    """Score again after her answers, and record the verdict once nothing is waiting."""
    result = score_saved(inputs, gold, run_id)
    if result["verdict"] != "NEEDS_JUDGEMENT" and waiting_run(gold) == run_id:
        gold.record("judged", run_id=run_id, verdict=result["verdict"], rows=result["rows"], scorer_sha=scorer_sha())
    return result
