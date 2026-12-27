"""Eval (#3972): the opening hop of a dream.carry shown a real now.

Material: the first real sleep under novelty pressure (dc-981127ddbddf, 2026-10-09, the carry eval's fixture) and
the real now the dream organ was last shown (fixtures/now_dream_2026-12-01.json: 12 items, the endpoint's maximum then; 24 since #4752, NOW_24,
from experience_shown + temporal_self_event, labels rebuilt with orion.temporal_self.now.now_label). The LLM is a
fake that cites two shown ids, one invented id, and slips a tag into its image prompt.

Checks: the opening prompt still fits the background-lane budget with a full now, lists every item with its tag,
the hop's cites are exactly the shown ones it used, no tag reaches the picture or the finished dream, and the
later hops are never shown the now.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from orion.schemas.dream_carry import (
    IMAGE_PROMPT_MAX_WORDS, DreamCarryBriefV1, DreamCarryHopV1, DreamCarryStepRequestV1, dream_carry_run_id,
)
from orion.schemas.dream_day import DreamDayNowItemV1

FIXTURES = Path(__file__).parent / "fixtures"
NOW = FIXTURES / "now_dream_2026-12-01.json"
# #4752: 24 seats. A full now built read-only from live rows with build_now (reader dream, 24 h window).
NOW_24 = FIXTURES / "now_dream_2026-12-09_24.json"
CAPTIONS = FIXTURES / "painting_captions_2026-10.json"
LEASE = {"lease_id": "eval-lease", "generation": 1, "role": "metacog_background", "holder": "durable:eval"}
MAX_PROMPT_CHARS = 7000   # the carry eval's opening-prompt budget
# 32 seats since Feeling Patch 2 (issue #5637). The first live dream shown 32 (2026-12-26) had 4,872 characters of labels and ids against
# 3,150 here at 24, so about 8,700 in all: some 2,200 tokens of the 32,768 a request has on this lane (config/llm_profiles.yaml).
MAX_PROMPT_CHARS_32 = 9500


def _items(path: Path, n: int) -> list[DreamDayNowItemV1]:
    """The stored now, and past its end the same rows again under ids of their own (no newer live rows in a public repo)."""
    rows = json.loads(path.read_text())["items"]
    return [DreamDayNowItemV1(**{**rows[i % len(rows)], "event_id": rows[i % len(rows)]["event_id"] + (":again" if i >= len(rows) else "")})
            for i in range(n)]


@pytest.mark.parametrize("now_path,n_items,budget", [(NOW, 12, MAX_PROMPT_CHARS), (NOW_24, 24, MAX_PROMPT_CHARS),
                                                    (NOW_24, 32, MAX_PROMPT_CHARS_32)])
def test_opening_hop_with_a_full_real_now(now_path, n_items, budget):
    from app.carry import FinishLedger, handle_finish, handle_text
    from test_dream_carry_eval import _sleep_trigger

    _, trigger = _sleep_trigger()
    items = _items(now_path, n_items)
    assert len(items) == n_items
    brief = DreamCarryBriefV1(trigger_id=trigger.trigger_id, sleep=trigger.sleep)
    run_id = dream_carry_run_id(trigger.trigger_id)
    used = [items[1].event_id, items[4].event_id]   # the Zelda sitting, the cabinet forecast
    prompts: list[str] = []

    async def fake_llm(prompt, gpu_lease, timeout_sec):
        prompts.append(prompt)
        body = {"passage": f"Passage {len(prompts)}. A green tunic in a cold cabinet.",
                "image_prompt": f"a green tunic folded in a server cabinet [experience:{used[0]}] at night"}
        if len(prompts) == 1:
            body["cites"] = [f"experience:{used[0]}", f"[experience:{used[1]}]", "experience:invented:1"]
        return json.dumps(body)

    paintings = json.loads(CAPTIONS.read_text())["paintings"]
    hops: list[DreamCarryHopV1] = []
    cites = None
    for index in range(brief.hops):
        if index % 2 == 0:
            req = DreamCarryStepRequestV1(run_id=run_id, correlation_id="c-eval", step="text", brief=brief, hops=hops,
                                          hop_index=index, gpu_lease=LEASE, now=items if index == 0 else [])
            result = asyncio.run(handle_text(req, fake_llm))
            assert result.status == "done", result.reason
            if index == 0:
                cites = result.now_cites
            else:
                assert result.now_cites == []
            hops.append(result.hop)
        else:
            p = paintings[index // 2]
            hops.append(DreamCarryHopV1(kind="image", index=index, sha256=p["sha256"], caption=p["caption"],
                                        child_run_id=p["durable_run_id"]))

    opening = prompts[0]
    print(f"\nopening prompt with a {n_items}-item now: {len(opening)} chars (budget {budget})")
    assert len(opening) <= budget
    for item in items:
        assert f"[experience:{item.event_id}]" in opening
    assert all("[experience:" not in p for p in prompts[1:])
    assert cites == used
    for h in hops:
        if h.kind == "text":
            assert "experience" not in (h.passage or "") and "experience" not in (h.image_prompt or "")
            assert len((h.image_prompt or "").split()) <= IMAGE_PROMPT_MAX_WORDS

    published = []

    async def publish(dream):
        published.append(dream)

    fin = DreamCarryStepRequestV1(run_id=run_id, correlation_id="c-eval-fin", step="finish", brief=brief, hops=hops)
    assert asyncio.run(handle_finish(fin, publish, FinishLedger())).status == "done"
    assert "experience:" not in published[0].narrative
