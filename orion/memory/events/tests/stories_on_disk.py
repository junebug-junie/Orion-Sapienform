"""The invented stories as private files: ten chosen, corrected and ready to lock."""

from __future__ import annotations

from pathlib import Path

from orion.memory.events.runner import draft_story
from orion.memory.events.store import GoldStore, InputStore, StoryPlan, lock, private_root
from orion.memory.events.tests.stories import DRAFTER, GOLD, KIND_OF, STORIES, Recorded
from orion.schemas.memory_event import StoryInputV1

GROUP_FIRST = ("saturday", "punctures")


def clone(story: StoryInputV1, suffix: str) -> StoryInputV1:
    """The same story as another one: new story and chat ids, so recorded answers still fit."""
    raw = story.model_dump()
    raw["story_id"] += suffix
    for c in raw["conversations"]:
        c["conversation_id"] += suffix
    return StoryInputV1.model_validate(raw)


def stores(root: Path) -> tuple[InputStore, GoldStore]:
    root = private_root(root)
    return InputStore(root), GoldStore(root)


def add_held_out(inputs: InputStore, gold: GoldStore, suffix: str = "") -> None:
    for name, story in STORIES.items():
        story = clone(story, suffix)
        first = name in GROUP_FIRST
        inputs.save(story)
        gold.save_plan(StoryPlan(story_id=story.story_id, part="held_out", kind=KIND_OF[name], group_first=first))
        if first:
            gold.save_blank(story.story_id, {x.ref: GOLD[name].event_of().get(x.ref) for x in story.details})
        draft_story(inputs, gold, story.story_id, Recorded(model=DRAFTER))
        gold.save_gold(story.story_id, GOLD[name], right=True)


def ready(root: Path, *, locked: bool = True) -> tuple[InputStore, GoldStore]:
    inputs, gold = stores(root)
    add_held_out(inputs, gold)
    for name in ("ferry", "code", "kiln", "saturday"):
        story = clone(STORIES[name], "-tuning")
        inputs.save(story)
        gold.save_plan(StoryPlan(story_id=story.story_id, part="tuning"))
        gold.save_gold(story.story_id, GOLD[name], right=True)
    if locked:
        lock(inputs, gold)
    return inputs, gold
