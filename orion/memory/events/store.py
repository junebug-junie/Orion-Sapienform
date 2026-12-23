"""Where the real test stories live: private files on this host, never in the repo (spec "The test").

``~/.orion/event-graph-gold/``, owner only:

    inputs/<story>.json    what the builder may read        <- InputStore, the only store the builder's path uses
    plans/<story>.json     tuning or held out, which kind, grouped by hand first or not
    blank/<story>.json     her grouping, made before any draft
    drafts/<story>.json    the second local model's graph
    gold/<story>.json      her corrected graph, and whether she marked it right
    runs/<run>/<story>.<n>.json   every raw answer, saved before anything is scored
    judgements.json        her answers to the questions code cannot answer
    pool.json              conversations to choose from
    ledger.jsonl           append only: what was locked, what was run, what came out
    ledger.head            how long that record is, and the hash of its last line

The two stores are two classes so that code holding an ``InputStore`` has no way to reach a corrected graph.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal, Optional, Sequence, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orion.schemas.memory_event import EventGraphV1, StoryConversationV1, StoryInputV1, StoryThingV1

DEFAULT_ROOT = Path.home() / ".orion" / "event-graph-gold"
Part = Literal["tuning", "held_out"]
Kind = Literal["several_chats", "two_similar", "two_in_one_chat", "no_event", "cause_stated", "cause_tempting"]
KINDS: tuple[str, ...] = get_args(Kind)
N_TUNING, N_HELD_OUT, N_GROUP_FIRST = 4, 6, 2
_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


class Refused(RuntimeError):
    """The test's own rules do not allow this step. The message says why, in words Juniper can read."""


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StoryPlan(_Record):
    story_id: str
    part: Part
    kind: Optional[Kind] = None
    group_first: bool = False


class Draft(_Record):
    graph: EventGraphV1
    model: str
    prompt_version: str
    made_at: datetime
    longest_answer: int = 0              # tokens, 0 when the server did not say
    answers_cut_off: int = 0             # tries that hit the limit before one fitted


class FirstCause(_Record):
    """A cause or a meaning she saw before any draft. An end is a detail, or the name of one of her groups."""

    from_end: str
    relation: Literal["led_to", "meant"]
    to_end: str


FIRST_CAUSES = 6   # lines for causes and meanings on the first grouping page


class BlankGrouping(_Record):
    groups: dict[str, Optional[str]]     # detail -> her group name, or None for "no event"
    causes: list[FirstCause]             # empty: she looked, and saw none
    made_at: datetime


class Gold(_Record):
    graph: EventGraphV1
    right: bool = False                  # she pressed "This story is right"
    saved_at: datetime


class Pool(_Record):
    conversations: list[StoryConversationV1] = Field(default_factory=list)
    things: dict[str, list[StoryThingV1]] = Field(default_factory=dict)   # conversation -> who and what is in it


def now() -> datetime:
    return datetime.now(timezone.utc)


def private_root(path: Path | str = DEFAULT_ROOT) -> Path:
    """The folder, made owner-only. A folder inside any git checkout is refused: the repo is public."""
    root = Path(path).expanduser().resolve()
    for parent in (root, *root.parents):
        if (parent / ".git").exists():
            raise Refused(f"{root} is inside a git checkout ({parent}). Real stories never go near a repo.")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root.stat().st_uid != os.getuid():
        raise Refused(f"{root} belongs to another user")
    if root.stat().st_mode & 0o077 and any(root.iterdir()):
        raise Refused(f"{root} is open to others and already holds something. Choose an empty folder.")
    root.chmod(0o700)
    return root


def write_private(path: Path, text: str) -> None:
    """Whole file or nothing, readable by the owner only from the first byte."""
    missing = [p for p in (path.parent, *path.parent.parents) if not p.exists()]
    for folder in reversed(missing):   # mkdir(parents=True) would leave the ones between open to others
        folder.mkdir(exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")   # mkstemp makes it 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checked_id(story_id: str) -> str:
    if not _ID.match(story_id):
        raise ValueError("not a story id")
    return story_id


class InputStore:
    """Story inputs only. This is all the builder is ever given."""

    def __init__(self, root: Path):
        self._dir = root / "inputs"

    def path(self, story_id: str) -> Path:
        return self._dir / f"{_checked_id(story_id)}.json"

    def load(self, story_id: str) -> StoryInputV1:
        # extra="forbid" on the contract: a corrected graph saved here by mistake does not load.
        return StoryInputV1.model_validate_json(self.path(story_id).read_text(encoding="utf-8"))

    def save(self, story: StoryInputV1) -> None:
        write_private(self.path(story.story_id), story.model_dump_json(indent=1))

    def ids(self) -> list[str]:
        return sorted(p.stem for p in self._dir.glob("*.json"))


class GoldStore:
    """Everything the builder must not see."""

    def __init__(self, root: Path):
        self.root = root

    def _path(self, folder: str, story_id: str) -> Path:
        return self.root / folder / f"{_checked_id(story_id)}.json"

    def _load(self, folder: str, story_id: str, model: Any) -> Any:
        path = self._path(folder, story_id)
        if not path.exists():
            return None
        try:
            return model.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError as exc:   # the field names only: the rest of the message can quote the story
            fields = sorted({str(x["loc"][0]) if x["loc"] else "the whole file" for x in exc.errors()})
            raise Refused(f"{folder}/{path.name} does not fit this version of the test. Wrong or missing: {', '.join(fields)}.") from None

    def _save(self, folder: str, story_id: str, record: BaseModel) -> None:
        write_private(self._path(folder, story_id), record.model_dump_json(indent=1))

    def plan(self, story_id: str) -> Optional[StoryPlan]:
        return self._load("plans", story_id, StoryPlan)

    def plans(self) -> list[StoryPlan]:
        return [self.plan(p.stem) for p in sorted((self.root / "plans").glob("*.json"))]

    def draft(self, story_id: str) -> Optional[Draft]:
        return self._load("drafts", story_id, Draft)

    def blank(self, story_id: str) -> Optional[BlankGrouping]:
        return self._load("blank", story_id, BlankGrouping)

    def gold(self, story_id: str) -> Optional[Gold]:
        return self._load("gold", story_id, Gold)

    def gold_sha(self, story_id: str) -> str:
        return _sha(self._path("gold", story_id))

    def is_locked(self, story_id: str) -> bool:
        return any(story_id in e["held_out"] for e in self.ledger() if e["what"] == "locked")

    def _refuse_if_locked(self, story_id: str) -> None:
        if self.is_locked(story_id):
            raise Refused("This story is locked for the test, so it can no longer be changed.")

    def _used_for_tuning(self, story_id: str) -> bool:
        return any(story_id in e["tuning"] for e in self.ledger() if e["what"] == "locked")

    def save_plan(self, plan: StoryPlan) -> None:
        self._refuse_if_locked(plan.story_id)
        if plan.part != "tuning" and self._used_for_tuning(plan.story_id):
            raise Refused("This story is in use for tuning, so it cannot be held back for the test.")
        before = self.plan(plan.story_id)
        if plan.group_first and not (before and before.group_first) and self.blank(plan.story_id) is None and (
                self.draft(plan.story_id) or self.gold(plan.story_id)):
            raise Refused("There is a draft or a saved version of this story already, so it is too late to group it by hand first.")
        self._save("plans", plan.story_id, plan)

    def remove(self, story_id: str) -> None:
        """Take a story out of the test. Its files are set aside, not deleted."""
        self._refuse_if_locked(story_id)
        if self._used_for_tuning(story_id):
            raise Refused("This story is in use for tuning. You can still correct it, but not take it out.")
        aside = self.root / "removed" / f"{_checked_id(story_id)}-{now():%Y%m%dT%H%M%S%f}"
        for folder in ("inputs", "plans", "blank", "drafts", "gold"):
            path = self._path(folder, story_id)
            if path.exists():
                write_private(aside / f"{folder}.json", path.read_text(encoding="utf-8"))
                path.unlink()

    def save_draft(self, story_id: str, draft: Draft) -> None:
        self.refuse_draft(story_id)
        self._save("drafts", story_id, draft)

    def refuse_draft(self, story_id: str) -> None:
        """Two held-out stories are grouped by Juniper before any draft exists, to see if drafts steer her."""
        self._refuse_if_locked(story_id)
        plan = self.plan(story_id)
        if plan is None:
            raise Refused("This story has not been chosen yet.")
        if self.gold(story_id) is not None:
            raise Refused("Juniper has started on this story already, so a draft would come too late.")
        if plan.group_first and self.blank(story_id) is None:
            raise Refused("Juniper groups this story by hand before any draft of it is made.")

    def save_blank(self, story_id: str, groups: dict[str, Optional[str]], causes: Sequence[FirstCause] = ()) -> None:
        if self.blank(story_id) is not None:
            raise Refused("Your first grouping of this story is saved and is kept as it was.")
        if self.draft(story_id) is not None or self.gold(story_id) is not None:
            raise Refused("There is a draft or a saved version of this story already, so a first grouping would not be a first look.")
        self._save("blank", story_id, BlankGrouping(groups=groups, causes=list(causes), made_at=now()))

    def save_gold(self, story_id: str, graph: EventGraphV1, *, right: bool) -> None:
        self._refuse_if_locked(story_id)
        self._save("gold", story_id, Gold(graph=graph, right=right, saved_at=now()))

    # -- judgements and the pool

    def judgements(self) -> dict[str, bool]:
        path = self.root / "judgements.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def add_judgements(self, answers: dict[str, Optional[bool]]) -> None:
        """True is wrong, False is fine, None takes an answer back: the question is open again."""
        kept = {k: v for k, v in {**self.judgements(), **answers}.items() if v is not None}
        write_private(self.root / "judgements.json", json.dumps(kept, indent=1))

    def pool(self) -> Pool:
        path = self.root / "pool.json"
        return Pool.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else Pool()

    def save_pool(self, pool: Pool) -> None:
        write_private(self.root / "pool.json", pool.model_dump_json(indent=1))

    # -- runs

    def run_path(self, run_id: str, story_id: str, n: int) -> Path:
        return self.root / "runs" / _checked_id(run_id) / f"{_checked_id(story_id)}.{int(n)}.json"

    # -- the ledger

    def ledger(self) -> list[dict[str, Any]]:
        path, head = self.root / "ledger.jsonl", self.root / "ledger.head"
        # The head first: a run that adds a line between the two reads then only puts the record ahead.
        count, last = head.read_text(encoding="utf-8").split() if head.exists() else ("0", "")
        entries, before = [], ""
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
            entry = json.loads(line)
            if entry.get("after") != before:
                raise Refused(f"The test's record was changed by hand: {path} no longer adds up.")
            before = hashlib.sha256(line.encode("utf-8")).hexdigest()
            entries.append(entry)
        # The chain shows an edit. The head shows a cut at the end. A stop between the two writes in
        # record() leaves the head one line behind, and that is all it may be.
        n = int(count)
        if not n <= len(entries) <= n + 1 or (n and self._line_sha(path, n) != last):
            raise Refused(f"The test's record was changed by hand: {path} no longer adds up.")
        return entries

    @staticmethod
    def _line_sha(path: Path, n: int) -> str:
        return hashlib.sha256(path.read_text(encoding="utf-8").splitlines()[n - 1].encode("utf-8")).hexdigest()

    def record(self, what: str, **fields: Any) -> dict[str, Any]:
        """Add one line. Each line holds the hash of the one before, and ``ledger.head`` the hash of the last, so
        an accidental edit or cut shows. Someone who rewrites both files on purpose is not stopped."""
        self.ledger()   # refuses to add to a record that does not add up
        path = self.root / "ledger.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        entry = {"what": what, "at": now().isoformat(), **fields,
                 "after": hashlib.sha256(lines[-1].encode("utf-8")).hexdigest() if lines else ""}
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        write_private(self.root / "ledger.head", f"{len(lines) + 1} {self._line_sha(path, len(lines) + 1)}\n")
        return entry


# --- locking the held-out stories ------------------------------------------------------------------


def kind_problem(kind: str, story: StoryInputV1, graph: EventGraphV1) -> Optional[str]:
    """Why a corrected story is not the kind it is marked as, or None. Counted from her graph, not judged."""
    root = graph.root_of()
    chats: dict[str, set[str]] = {}
    for c in story.conversations:
        for d in c.details:
            if d.ref in root:
                chats.setdefault(root[d.ref], set()).add(c.conversation_id)
    causes = [k for k in graph.links if k.relation == "led_to" and k.basis == "juniper_words"]
    most_in_one_chat = max((len({root[d.ref] for d in c.details if d.ref in root}) for c in story.conversations), default=0)
    return {
        "several_chats": None if any(len(c) > 1 for c in chats.values()) else "no event in it is told over more than one chat",
        "two_similar": None if len(chats) >= 2 else "it does not hold two separate events",
        "two_in_one_chat": None if most_in_one_chat >= 2 else "no chat in it holds two events",
        "no_event": None if not graph.events else "it has an event in it",
        "cause_stated": None if causes else "it has no cause in Juniper's own words",
        "cause_tempting": None if not causes else "it has a cause in Juniper's own words",
    }[kind]


def _conversations(inputs: InputStore, ids: Iterable[str]) -> list[str]:
    return sorted(c.conversation_id for i in ids for c in inputs.load(i).conversations)


def held_out_outcomes(ledger: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each held-out run in order, with its latest verdict: None while unfinished, VOID while the test's own two counts of
    it disagree. A void run is not one of the two failures."""
    runs: dict[str, dict[str, Any]] = {}
    for e in ledger:
        if e["what"] == "started" and e["part"] == "held_out":
            runs[e["run_id"]] = {**e, "verdict": None}
        elif e["what"] in ("finished", "judged") and e["run_id"] in runs:
            runs[e["run_id"]]["verdict"] = e["verdict"]
        elif e["what"] == "counts_disagree" and e["run_id"] in runs:
            runs[e["run_id"]]["verdict"] = "VOID"
    return list(runs.values())


def since_the_last_pass(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A pass closes a round. A builder changed after it starts a new one, with the same two tries."""
    passed = [i for i, r in enumerate(runs) if r["verdict"] == "PASS"]
    return runs[passed[-1] + 1:] if passed else runs


def _failed_twice(runs: list[dict[str, Any]]) -> Optional[str]:
    if sum(r["verdict"] == "FAIL" for r in since_the_last_pass(runs)) < 2:
        return None
    if any(r["verdict"] == "PASS" for r in runs):
        return "The changed builder failed twice, so the change ends here. Put back the builder that passed."
    return "The builder failed twice, so this design ends here, and no table is created."


def lock_problems(inputs: InputStore, gold: GoldStore) -> list[str]:
    """Everything that still stands between the stories and locking them, in plain words."""
    ledger = gold.ledger()
    locks = [e for e in ledger if e["what"] == "locked"]
    runs = held_out_outcomes(ledger)
    if ended := _failed_twice(runs):
        return [ended]
    if locks and not any(r["set_id"] == locks[-1]["set_id"] and r["verdict"] in ("FAIL", "PASS", "VOID") for r in runs):
        return ["Six stories are already locked."]
    used = {i for e in locks for i in e["held_out"]}
    plans = [p for p in gold.plans() if p.story_id not in used]
    held = [p for p in plans if p.part == "held_out"]
    tuning = [p for p in plans if p.part == "tuning"]
    problems = []
    if len(held) != N_HELD_OUT:
        problems.append(f"{N_HELD_OUT} stories must be held out. There are {len(held)}.")
    if len(tuning) != N_TUNING:
        problems.append(f"{N_TUNING} stories must be for tuning. There are {len(tuning)}.")
    if sorted(p.kind or "" for p in held) != sorted(KINDS):
        problems.append("The held-out stories must be one of each of the six kinds.")
    first = [p for p in held if p.group_first]
    if len(first) != N_GROUP_FIRST:
        problems.append(f"{N_GROUP_FIRST} held-out stories must be grouped by hand first. There are {len(first)}.")
    for p in first:
        if gold.blank(p.story_id) is None:
            problems.append(f"{p.story_id}: your first grouping is missing.")
    for p in held + tuning:
        done = gold.gold(p.story_id)
        story = inputs.load(p.story_id)
        if done is None or not done.right:
            problems.append(f"{p.story_id}: you have not marked it right yet.")
            continue
        if answer_problem := unanswered(story, done.graph):
            problems.append(f"{p.story_id}: {answer_problem}")
        if p.part == "held_out" and p.kind and (why := kind_problem(p.kind, story, done.graph)):
            problems.append(f"{p.story_id}: {why}.")
    chats = _conversations(inputs, [p.story_id for p in held + tuning])
    if len(chats) != len(set(chats)):
        problems.append("The same conversation is in two stories.")
    earlier = {c for e in locks for c in e["held_out_conversations"]}
    if earlier & set(chats):
        problems.append("A story uses a conversation from the held-out stories of an earlier test.")
    tuned = {c for e in locks for c in e["tuning_conversations"]}
    if tuned & set(_conversations(inputs, [p.story_id for p in held])):
        problems.append("A held-out story uses a conversation the builder was tuned on.")
    return problems


def unanswered(story: StoryInputV1, graph: EventGraphV1) -> Optional[str]:
    known = {d.ref for d in story.details}
    answered = set(graph.event_of()) | set(graph.not_in_event)
    return None if answered == known else "some of its details are in no event and not marked as such"


def lock(inputs: InputStore, gold: GoldStore) -> dict[str, Any]:
    """Fix the held-out stories by hash, before the builder's first run (spec "The stories", 2)."""
    problems = lock_problems(inputs, gold)
    if problems:
        raise Refused(" ".join(problems))
    used = {i for e in gold.ledger() if e["what"] == "locked" for i in e["held_out"]}
    held = {p.story_id: {"kind": p.kind, "group_first": p.group_first, "input_sha": _sha(inputs.path(p.story_id)),
                         "gold_sha": gold.gold_sha(p.story_id)}
            for p in gold.plans() if p.part == "held_out" and p.story_id not in used}
    set_id = hashlib.sha256(json.dumps(held, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    tuning = [p.story_id for p in gold.plans() if p.part == "tuning"]
    return gold.record("locked", set_id=set_id, held_out=held, held_out_conversations=_conversations(inputs, held),
                       tuning=tuning, tuning_conversations=_conversations(inputs, tuning))


def refuse_if_changed(inputs: InputStore, gold: GoldStore, locked: dict[str, Any]) -> None:
    """The held-out stories and her graphs are the ones that were locked, byte for byte."""
    for story_id, want in locked["held_out"].items():
        done = gold.gold(story_id)
        if done is None or not done.right:
            raise Refused(f"{story_id} is not marked right by Juniper.")
        if _sha(inputs.path(story_id)) != want["input_sha"] or gold.gold_sha(story_id) != want["gold_sha"]:
            raise Refused(f"{story_id} changed after it was locked. The result would mean nothing.")


def clean_tuning_run(ledger: list[dict[str, Any]], builder_sha: str) -> Optional[str]:
    """The last tuning run of this exact builder, if it had no failed build. A held-out failure is one of two
    there will ever be, so an answer that is too long for the model is found out here."""
    mine = {e["run_id"] for e in ledger if e["what"] == "started" and e["part"] == "tuning" and e["builder_sha"] == builder_sha}
    last = next((e for e in reversed(ledger) if e["what"] == "finished" and e["run_id"] in mine), None)
    return last["run_id"] if last and all(r["ok"] for r in last["rows"] if r["check"] == "builds_that_failed") else None


def permission(inputs: InputStore, gold: GoldStore, part: Part, builder_sha: str) -> dict[str, Any]:
    """The locked set to run, plus ``resume``: the unfinished run to carry on with, or None, and ``tuning_run``: where
    a new held-out run takes its events from other stories. Refused when the test's rules say no. This is the stop
    rule: one change to the builder after a failure, on six new stories, and a second failure ends the design. A
    builder changed after a pass also needs six new stories."""
    ledger = gold.ledger()
    locks = [e for e in ledger if e["what"] == "locked"]
    if not locks:
        raise Refused("The six held-out stories are not locked yet. That comes before the builder's first run.")
    current = locks[-1]
    runs = held_out_outcomes(ledger)
    if ended := _failed_twice(runs):
        raise Refused(ended)
    if part == "tuning":
        unfinished = [e for e in ledger if e["what"] == "started" and e["part"] == "tuning"
                      and not any(f["what"] == "finished" and f["run_id"] == e["run_id"] for f in ledger)]
        same = [e["run_id"] for e in unfinished if e["builder_sha"] == builder_sha]
        return {**current, "resume": same[-1] if same else None}
    if any(r["verdict"] == "PASS" and r["builder_sha"] == builder_sha for r in runs):
        raise Refused("This exact builder has already passed. Running it again could only spoil that.")
    refuse_if_changed(inputs, gold, current)
    open_runs = [r for r in runs if r["verdict"] is None]
    if open_runs:
        if open_runs[-1]["builder_sha"] != builder_sha:
            raise Refused("A held-out run is half done with an earlier version of the builder. Put that version back, with its model server's settings, and finish it first.")
        return {**current, "resume": open_runs[-1]["run_id"]}
    if runs and runs[-1]["verdict"] == "VOID" and runs[-1]["set_id"] == current["set_id"] and runs[-1]["builder_sha"] == builder_sha:
        return {**current, "resume": runs[-1]["run_id"]}   # if the scorer was wrong and is mended, no model is asked again
    if any(r["verdict"] == "NEEDS_JUDGEMENT" for r in runs):
        raise Refused("The last held-out run waits for your answers on the judging page.")
    if runs and current["set_id"] == runs[-1]["set_id"]:
        raise Refused("The builder failed on these six stories. It needs six new ones, locked, before another run." if runs[-1]["verdict"] == "FAIL"
                      else "The run on these six stories is void, and the builder has changed since. It needs six new ones, locked." if runs[-1]["verdict"] == "VOID"
                      else "An earlier builder passed on these six stories. A changed one needs six new ones, locked.")
    if any(r["verdict"] == "FAIL" and r["builder_sha"] == builder_sha for r in runs):
        raise Refused("Nothing about the builder has changed since it failed. Another run would only be another try at luck.")
    tuning_run = clean_tuning_run(ledger, builder_sha)
    if tuning_run is None:
        raise Refused("This version of the builder has not finished the tuning stories without a failed build. Run those first.")
    return {**current, "resume": None, "tuning_run": tuning_run}
