"""Draft the test stories, run the builder on them, and score the result.

Model calls go through a GPU pool lease (``orion.evals.leased_llm``) and stay on the mesh. Two different local
models: one drafts what Juniper corrects, another is the builder under test. Whichever model answers is
checked on every reply, because a lane's name does not prove what is loaded there.

Everything returned for printing is ids, counts and totals.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from orion.memory.events.build import BUILDER_LANE, BUILDER_MODEL, BUILDER_PROFILE, CALL_OPTIONS, MAX_TOKENS, OUTSIDE_OFFERED, Ask, Reply, build_story, builder_sha, prompt_sha, seat_config_sha
from orion.memory.events.prompt import prompt_version
from orion.memory.events.score import (
    RUNS_PER_STORY, StoryRuns, cause_difference, draft_difference, grouping_difference, judgement_items, recount_outside, score_run, scorer_sha, verdict)
from orion.memory.events.store import FIRST_CAUSES, N_HELD_OUT, N_TUNING, Draft, GoldStore, InputStore, Part, Refused, held_out_outcomes, now, permission, refuse_if_changed, write_private
from orion.schemas.memory_event import EventGraphV1

REPO = Path(__file__).resolve().parents[3]
BUILDER_FAMILY = "qwen3.8-flash-next"        # no quant of it may draft
CUT_OFF = "cut_off_at_the_token_limit"
DRAFT_LANE = "agent-gpu2"
CALL_TIMEOUT_SEC = 900.0
HOLDER = "operator:event-graph-story-test"
DRAFTS_SHARE_A_FAMILY = ("The drafts and the builder come from the same model family (Qwen). A cause that both miss may never reach "
                         "Juniper's version, so few links added by her can mean good drafts, or a blind spot the two models share.")


class WrongModel(RuntimeError):
    """The model that answered is not one this step may use."""


class UnreadableReply(ValueError):
    """An answer that was cut or was not JSON. One failed attempt, like any other bad answer. ``model`` is who gave
    it, empty when the reply did not say, and None when there was no reply to read it from."""

    def __init__(self, why: str, model: Optional[str] = None, prompt_tokens: int = 0):
        super().__init__(why)
        self.model, self.prompt_tokens = model, prompt_tokens


def seat_of(lane: Any) -> dict[str, Optional[str]]:
    """Which model server the pool gave us, as the pool announces it, and what that server says it is running: the file it
    loaded, and a hash of its own defaults and chat template. It does not report the file's size or hash, so another
    file under the same name does not show."""
    from orion.evals.leased_llm import LaneCallError

    grant = lane.lease.grant
    reply = lane.worker_read("GET", "/props")
    if reply.status_code != 200:
        raise LaneCallError(f"the model server did not say what it runs (http {reply.status_code})", reply.status_code)
    try:
        says = reply.json()
    except ValueError:
        says = None
    says = says if isinstance(says, dict) else {}
    parts = ("model_path", "build_info", "default_generation_settings", "chat_template", "model_alias")
    if missing := [k for k in parts if not says.get(k)]:   # two servers that say nothing would look like the same one
        raise LaneCallError(f"the model server did not say what it runs (missing: {', '.join(missing)})", reply.status_code)
    running = {k: says[k] for k in parts[1:]}
    return {"lane": lane.lane, "role": grant.role, "profile": grant.profile_name, "file": _model_name(says["model_path"]), "engine": str(says["build_info"]),
            "running_sha": hashlib.sha256(json.dumps(running, sort_keys=True).encode("utf-8")).hexdigest()}


def tree_rev() -> str:
    """The commit this code and those two files came from, so that a hash points at something that can be read."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()

    return git("rev-parse", "HEAD") + (" with changes" if git("status", "--porcelain", "--untracked-files=no") else "")


def refuse_other_seat(seat: dict[str, Optional[str]]) -> None:
    """The model's name is the same on three profiles whose defaults differ, so the name alone proves too little."""
    if (seat["role"], seat["profile"]) != (BUILDER_LANE, BUILDER_PROFILE):
        raise WrongModel(f"the builder runs on {BUILDER_LANE} with {BUILDER_PROFILE}, and this seat is {seat['role']} with {seat['profile']}")


SERVER_SAYS = ("file", "engine", "running_sha")   # of the seat: what the server itself reports


def same_server(gold: GoldStore, run_id: str, seat: Optional[dict[str, Optional[str]]]) -> bool:
    """Whether every answer this run has so far came from a server that reported what this one reports. The builder's hash
    reads the settings in the repo, and a server can run with others."""
    if seat is None:
        return True
    saved = [json.loads(p.read_text(encoding="utf-8"))["seat"] or {} for s in _started(gold, run_id)["stories"]
             for n in range(1, RUNS_PER_STORY + 1) if (p := gold.run_path(run_id, s, n)).exists()]
    return all(was.get(k) == seat.get(k) for was in saved for k in SERVER_SAYS)


def _all_saved(gold: GoldStore, run_id: str) -> bool:
    return all(gold.run_path(run_id, s, n).exists() for s in _started(gold, run_id)["stories"] for n in range(1, RUNS_PER_STORY + 1))


def _model_name(name: Optional[str]) -> str:
    return str(name or "").strip().lower().rsplit("/", 1)[-1]


def is_builder_model(name: Optional[str]) -> bool:
    """The pinned model and quant, nothing near it. A test of one quant says nothing about another."""
    return _model_name(name) == BUILDER_MODEL


def may_draft(name: Optional[str]) -> bool:
    return BUILDER_FAMILY not in _model_name(name)


def leased_ask(lane: Any) -> Ask:
    """``ask`` over an ``OperatorLane``, with the distiller's call options."""
    from orion.evals.leased_llm import LaneCallError

    def ask(prompt: str, temperature: float) -> Reply:
        try:
            body = lane.chat({"messages": [{"role": "user", "content": prompt}], "max_tokens": MAX_TOKENS,
                              "temperature": temperature, **CALL_OPTIONS}, timeout_sec=CALL_TIMEOUT_SEC)
        except LaneCallError as exc:
            said = f"{exc} {exc.body}"
            if "finish_reason=length" in said:   # the gateway refuses a cut answer before it gets here
                raise UnreadableReply(CUT_OFF) from None
            if "structured_output" in said:
                raise UnreadableReply("server_rejected_json") from None
            # The upstream text can quote the prompt. Only the status leaves this function.
            raise LaneCallError(f"the model call failed (http {exc.status})", exc.status) from None
        choice = (body.get("choices") or [{}])[0]
        used = body.get("usage") or {}
        if choice.get("finish_reason") == "length":
            raise UnreadableReply(CUT_OFF, str(body.get("model") or ""), int(used.get("prompt_tokens") or 0))
        return Reply(str((choice.get("message") or {}).get("content") or ""), str(body.get("model") or ""),
                     int(used.get("prompt_tokens") or 0), int(used.get("completion_tokens") or 0))

    return ask


def _only(ask: Ask, allowed: Callable[[str], bool], why: str) -> Ask:
    def checked(prompt: str, temperature: float) -> Reply:
        try:
            reply = ask(prompt, temperature)
        except UnreadableReply as exc:   # another model's cut answer is not a failure of the builder
            if exc.model is not None and not (exc.model and allowed(exc.model)):
                raise WrongModel(f"{why} (answered by: {exc.model or 'a model that did not say its name'})") from None
            raise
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
    """One draft for Juniper to correct. Asked once: she is the check. Returns built, cut or failed. It is
    also the first sign of a story too long to answer, before the stories are locked."""
    gold.refuse_draft(story_id)
    ask = _only(ask, may_draft, "the builder's own model may not draft the answers it is tested on")
    built = build_story(inputs.load(story_id), ask, votes=1)
    if built.failed:
        return "cut" if built.dropped[f"unreadable:{CUT_OFF}"] else "failed"
    model = next(m for c in built.conversations for m in c.models)
    gold.save_draft(story_id, Draft(graph=built.graph, model=model, prompt_version=prompt_version(), made_at=now(),
                                     longest_answer=max(c.longest_answer for c in built.conversations),
                                     answers_cut_off=built.dropped[f"unreadable:{CUT_OFF}"]))
    return "built"


def run(inputs: InputStore, gold: GoldStore, part: Part, ask: Ask, *, seat: Optional[dict[str, Optional[str]]] = None,
        say: Callable[[str], None] = lambda s: None) -> dict[str, Any]:
    """Every story of one part, three times each. ``seat`` is kept with every answer. A broken run (the seat was taken back) is carried on by the
    same command, with the answers it already has."""
    if seat is not None:
        refuse_other_seat(seat)
    sha, config_sha, tree = builder_sha(), seat_config_sha(), tree_rev()   # what cannot be read fails here, not after a build
    allowed = permission(inputs, gold, part, sha)
    ids = list(allowed["held_out"]) if part == "held_out" else list(allowed["tuning"])
    run_id = allowed["resume"]
    if run_id and not _all_saved(gold, run_id) and not same_server(gold, run_id, seat):   # with every answer saved, no model is asked
        if part == "held_out":
            raise Refused("This held-out run is half done, and the model server now reports another file, engine or settings. Put the server back and finish it first.")
        run_id = None   # tuning may start again
    # Before anything is recorded: a run that is refused here never started. One carried on keeps the events it began with.
    tuning_run = _started(gold, run_id)["tuning_run"] if run_id else allowed.get("tuning_run")
    if part == "held_out" and allowed["resume"] is None and not same_server(gold, tuning_run, seat):
        raise Refused("The model server reports another file, engine or settings than in the tuning run. Run tuning again first.")
    outside = other_stories(inputs, gold, tuning_run) if part == "held_out" else None
    if run_id is None:
        run_id = f"{part}-{now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        gold.record("started", run_id=run_id, part=part, set_id=allowed["set_id"], builder_sha=sha,
                    scorer_sha=scorer_sha(), prompt_sha=prompt_sha(), prompt_version=prompt_version(), stories=ids,
                    tuning_run=tuning_run)
    ask = _only(ask, is_builder_model, "the builder is the distiller's model, and this was another one")
    for story_id in ids:
        story = inputs.load(story_id)
        # A tuning story is offered the events of the tuning stories before it, so a wrong join shows here first.
        others = built_stories(inputs, gold, run_id, ids[:ids.index(story_id)]) if outside is None else outside
        for n in range(1, RUNS_PER_STORY + 1):
            path = gold.run_path(run_id, story_id, n)
            if path.exists():
                continue
            built = build_story(story, ask, others=others)
            write_private(path, json.dumps({   # saved before anything is scored
                "graph": built.graph.model_dump(mode="json"), "failed": built.failed, "seat": seat, "seat_config_sha": config_sha, "tree": tree,
                "conversations": [{"conversation_id": c.conversation_id, "outcome": c.outcome, "dropped": dict(c.dropped),
                                   "raw": c.raw, "models": c.models, "longest_prompt": c.longest_prompt,
                                   "longest_answer": c.longest_answer, "outside_offered": c.outside_offered,
                                   "outside_joined": c.outside_joined, "outside_linked": dict(c.outside_linked), "outside_cited": c.outside_cited,
                                   "with_outside": c.with_outside and c.with_outside.model_dump(mode="json"), "outside_details": c.outside_details,
                                   "outside_link_ids": c.outside_link_ids} for c in built.conversations]}, indent=1))
            say(f"{story_id} run {n} of {RUNS_PER_STORY}: {'failed' if built.failed else 'done'}")
    result = score_saved(inputs, gold, run_id)
    gold.record("finished", run_id=run_id, scorer_sha=scorer_sha(), **{k: result[k] for k in TOTALS})
    return result


def built_stories(inputs: InputStore, gold: GoldStore, run_id: str, ids: Sequence[str]) -> list[tuple[Any, EventGraphV1]]:
    """Stories with the events this builder made of them, never Juniper's version. Of the three runs it is the first one that
    made an event and joined nothing from outside. After a join, code gives the event a new id and a title of its own, and the
    builder must not be tested on refusing that. A story with no such run is left out."""
    found = []
    for story_id in ids:
        for saved in _saved(gold, run_id, story_id):
            if not saved["failed"] and saved["graph"]["events"] and not any(c["outside_joined"] for c in saved["conversations"]):
                found.append((inputs.load(story_id), EventGraphV1.model_validate(saved["graph"])))
                break
    return found


def other_stories(inputs: InputStore, gold: GoldStore, tuning_run: str) -> list[tuple[Any, EventGraphV1]]:
    found = built_stories(inputs, gold, tuning_run, _started(gold, tuning_run)["stories"])
    n = sum(len(graph.events) for _, graph in found)
    if n < OUTSIDE_OFFERED:   # with fewer, a zero for mixed stories would mean little, and it would cost one of two tries
        raise Refused(f"The tuning stories gave {n} usable event(s) to offer from other stories, and the held-out run needs {OUTSIDE_OFFERED}. Run tuning again, or improve the builder.")
    return found


# What the record keeps of a result, and all that ``public_report`` gives away: counts, shares and model names.
TOTALS = ("verdict", "models", "seats", "seat_config_shas", "trees", "rows", "shares", "by_story", "stories", "runs_each", "judgements", "pronouns_decided_by",
          "answers_cut_off", "longest_prompt_tokens", "longest_answer_tokens", "answer_limit_tokens", "drafted_by",
          "outside_events_offered", "outside_events_joined_worst", "sentences_from_another_story_worst", "links_to_another_story_worst", "times_that_differ_worst", "left_out_details_kept_worst", "her_first_grouping_against_her_corrections",
          "drafts_against_her_corrections", "scorer_changed_since_the_run_began")


def public_report(gold: GoldStore, part: Part) -> dict[str, Any]:
    """The newest result of one part, in a form the public repo may hold, where Orion can read it. No story text, no story or
    chat ids. The hashes let a reader check it against the private record, line by line."""
    ledger = gold.ledger()
    last = _newest(ledger, part)
    mine = {x["run_id"]: x for x in ledger if x["what"] == "started" and x["part"] == part}
    disagreed = {x["run_id"]: len(x["chats"]) for x in ledger if x["what"] == "counts_disagree" and x["run_id"] in mine}
    if last and last["what"] == "counts_disagree":
        return {"run_id": last["run_id"], "part": part, "verdict": "NO_RESULT", "result_at": last["at"], "builder_sha": mine[last["run_id"]]["builder_sha"],
                "chats_where_the_two_counts_disagree": len(last["chats"])}
    if last is None:
        raise Refused(f"No {part.replace('_', '-')} run has finished yet, so there is nothing to report.")
    start = _started(gold, last["run_id"])
    return {"run_id": last["run_id"], "part": start["part"], "set_id": start["set_id"], "started_at": start["at"], "result_at": last["at"],
            **{k: start[k] for k in ("builder_sha", "prompt_sha", "prompt_version")}, "scorer_sha": last["scorer_sha"],
            **{k: last[k] for k in TOTALS}, "models": [_model_name(m) for m in last["models"]], "record_line_before_this_result": last["after"],
            "about_the_drafts": DRAFTS_SHARE_A_FAMILY, "runs_where_the_two_counts_disagreed": len(disagreed),
            "held_out_runs_so_far": [r["verdict"] or "UNFINISHED" for r in held_out_outcomes(ledger)]}


def unreported(gold: GoldStore, folder: Path) -> list[tuple[str, str]]:
    """(part, run) whose newest verdict is in no report file, or only an older state of it is. A verdict nobody
    can read is easy to forget."""
    ledger, out = gold.ledger(), []
    for part in ("tuning", "held_out"):
        last = _newest(ledger, part)
        if last is None or last.get("verdict") == "NEEDS_JUDGEMENT":
            continue
        path = folder / f"{last['run_id']}.json"
        if not path.exists() or json.loads(path.read_text(encoding="utf-8")).get("result_at") != last["at"]:
            out.append((part, last["run_id"]))
    return out


def _newest(ledger: list[dict[str, Any]], part: Part) -> Optional[dict[str, Any]]:
    mine = {x["run_id"] for x in ledger if x["what"] == "started" and x["part"] == part}
    return next((x for x in reversed(ledger) if x["what"] in ("finished", "judged", "counts_disagree") and x["run_id"] in mine), None)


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
    stories, dropped, outcomes, models, steering, drafts, asked = [], Counter(), Counter(), set(), [], [], {}
    seats, seat_configs, trees, drafted_by, longest, offered, disagree = set(), set(), set(), set(), Counter(), 0, []
    for story_id in start["stories"]:
        story, corrected = inputs.load(story_id), gold.gold(story_id)
        if corrected is None or not corrected.right:
            raise Refused(f"{story_id} is not marked right by Juniper, so there is nothing to score against.")
        runs = []
        for saved in _saved(gold, run_id, story_id):
            built = EventGraphV1.model_validate(saved["graph"])
            chats = saved["conversations"]
            offered += sum(c["outside_offered"] for c in chats)
            for c in chats:
                if c["with_outside"]:
                    counts = {"builder": [c["outside_joined"], c["outside_cited"], sum(c["outside_linked"].values())],
                              "scorer": list(recount_outside(EventGraphV1.model_validate(c["with_outside"]), c["outside_details"], c["outside_link_ids"]))}
                    if counts["builder"] != counts["scorer"]:
                        disagree.append({"story": story_id, "conversation": c["conversation_id"], **counts})
            runs.append(score_run(story, built, corrected.graph, failed=saved["failed"], judgements=judgements,
                                  outside_offered=sum(c["outside_offered"] for c in chats),
                                  fewest_offered=min(c["outside_offered"] for c in chats),
                                  outside_joined=sum(c["outside_joined"] for c in chats),
                                  outside_cited=sum(c["outside_cited"] for c in chats),
                                  outside_linked=sum((Counter(c["outside_linked"]) for c in chats), Counter())))
            asked.update({i.key: i.kind for i in judgement_items(story, built, corrected.graph)})
            seats.add(" / ".join(str(v) for v in saved["seat"].values()) if saved["seat"] else "not recorded")
            seat_configs.add(saved["seat_config_sha"])
            trees.add(saved["tree"])
            for c in saved["conversations"]:
                longest |= Counter(prompt=c["longest_prompt"], answer=c["longest_answer"])   # the larger of each
                dropped.update(c["dropped"])
                outcomes[c["outcome"]] += 1
                models.update(c["models"])
        stories.append(StoryRuns(story, corrected.graph, runs))
        blank, draft = gold.blank(story_id), gold.draft(story_id)
        if draft is not None:
            drafts.append((draft.graph, corrected.graph))
            drafted_by.add(_model_name(draft.model))
        number = len(stories)
        if blank is None:
            if (plan := gold.plan(story_id)) and plan.group_first:
                steering.append({"story": number, "first_look": "not taken", "measured": False})
        else:   # with no draft there was nothing to steer her, and a small difference proves nothing
            look = {"story": number, "first_look": "taken", "causes_before_the_draft": len(blank.causes), "room_for_causes": FIRST_CAUSES}
            steering.append({**look, "measured": True, **grouping_difference(blank.groups, corrected.graph), **cause_difference(
                blank.groups, [(c.from_end, c.relation, c.to_end) for c in blank.causes], corrected.graph, draft.graph)} if draft else {**look, "measured": False})
    if disagree:
        if not any(x["what"] == "counts_disagree" and x["run_id"] == run_id and x["chats"] == disagree for x in gold.ledger()):
            gold.record("counts_disagree", run_id=run_id, chats=disagree)
        raise Refused(f"Two counts of what was taken from other stories disagree in {len(disagree)} place(s). That is a fault in the test, so there is "
                      "no result. Both counts are in the record. This is not one of the two failures. If the scorer was wrong, mend it and run again: no model is asked. If the builder was, it needs six new stories.")
    return {"run_id": run_id, "part": start["part"], "prompt_version": start["prompt_version"], "prompt_sha": start["prompt_sha"],
            "models": sorted(models) or ["no answer said which model gave it"], **verdict(stories, stories_needed=N_HELD_OUT if start["part"] == "held_out" else N_TUNING),
            "judgements": {"questions": len(asked), "answered": sum(k in judgements for k in asked),
                           "said_wrong": dict(sorted(Counter(kind for k, kind in asked.items() if judgements.get(k)).items()))},
            "seats": sorted(seats), "seat_config_shas": sorted(seat_configs), "trees": sorted(trees), "drafted_by": sorted(drafted_by), "answer_limit_tokens": MAX_TOKENS,
            "longest_prompt_tokens": longest["prompt"] or None, "longest_answer_tokens": longest["answer"] or None,
            "outside_events_offered": offered,   # over every chat and run
            "answers_cut_off": dropped[f"unreadable:{CUT_OFF}"],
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
        gold.record("judged", run_id=run_id, scorer_sha=scorer_sha(), **{k: result[k] for k in TOTALS})
    return result
