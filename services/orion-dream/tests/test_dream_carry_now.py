"""dream.carry reads Orion's now (#3972), orion-dream's half: the opening hop is shown the now items
durable-runs read, may cite them, and the cites come back grounded to what was shown. Without a now the
prompt and the wire shape are exactly the pre-#3972 ones (an older durable-runs / orion-dream still accepts them)."""
from __future__ import annotations

import asyncio
import json

import pytest

from orion.schemas.dream_carry import DreamCarryBriefV1, DreamCarryHopV1, DreamCarryStepRequestV1, DreamCarryStepResultV1
from orion.schemas.dream_day import DreamDayNowItemV1

LEASE = {"lease_id": "lease-1", "generation": 3, "role": "metacog_background", "holder": "durable:dream-carry-x"}
NOW = [
    DreamDayNowItemV1(event_id="visual_run:vr-1", organ="painting", label="painted a blue porch at dusk"),
    DreamDayNowItemV1(event_id="office_session:cam0-tr-7", organ="camera", label="Juniper at the desk for 40 min"),
]


def _req(hop_index=0, now=(), hops=()):
    return DreamCarryStepRequestV1(run_id="dream-carry-run1", correlation_id="c-1", step="text",
                                   brief=DreamCarryBriefV1(trigger_id="manual:x"), hops=list(hops),
                                   hop_index=hop_index, gpu_lease=LEASE, now=list(now))


def _reply(**extra):
    return json.dumps({"passage": "A porch. A light comes on.", "image_prompt": "a lit porch at dusk", **extra})


def test_opening_prompt_shows_the_now_with_cite_tags_and_the_cites_contract():
    from app.carry import NOW_HEADER, text_prompt

    prompt = text_prompt(_req(now=NOW))
    assert NOW_HEADER in prompt
    assert "- [experience:visual_run:vr-1] painted a blue porch at dusk (painting)" in prompt
    assert "- [experience:office_session:cam0-tr-7] Juniper at the desk for 40 min (camera)" in prompt
    assert '"cites"' in prompt and "An empty list is a real answer" in prompt


def test_without_a_now_the_opening_prompt_is_unchanged():
    from app.carry import NOW_HEADER, first_text_prompt, text_prompt

    plain = text_prompt(_req())
    assert NOW_HEADER not in plain and '"cites"' not in plain
    assert plain == first_text_prompt(DreamCarryBriefV1(trigger_id="manual:x"))


def test_only_the_opening_hop_may_carry_the_now():
    hops = [DreamCarryHopV1(kind="text", index=0, passage="p", image_prompt="q"),
            DreamCarryHopV1(kind="image", index=1, sha256="a" * 64, caption="c")]
    with pytest.raises(ValueError, match="only the opening text hop"):
        _req(hop_index=2, now=NOW, hops=hops)


def test_empty_now_and_cites_stay_off_the_wire():
    """Compatibility with the pre-#3972 extra="forbid" models: no now -> no key; no cites -> no key."""
    assert "now" not in _req().model_dump(mode="json")
    assert "now" in _req(now=NOW).model_dump(mode="json")
    res = DreamCarryStepResultV1(run_id="r", correlation_id="c", step="finish", status="done", dream_id="d")
    assert "now_cites" not in res.model_dump(mode="json") and "now_cites" not in json.loads(res.model_dump_json())


def test_opening_hop_returns_only_shown_cites_and_strips_tags_from_the_picture():
    from app.carry import handle_text

    raw = json.dumps({"passage": "A blue porch [experience:visual_run:vr-1] glows.",
                      "image_prompt": "a blue porch [experience:office_session:cam0-tr-7] at dusk",
                      "cites": ["experience:visual_run:vr-1", "[experience:made-up:1]", "visual_run:vr-1"]})

    async def llm(prompt, lease, timeout):
        return raw

    result = asyncio.run(handle_text(_req(now=NOW), llm))
    assert result.status == "done"
    assert result.now_cites == ["visual_run:vr-1", "office_session:cam0-tr-7"]
    assert "experience" not in result.hop.passage and "experience" not in result.hop.image_prompt
    assert result.hop.passage == "A blue porch glows." and result.hop.image_prompt == "a blue porch at dusk"


def test_text_without_tags_is_left_exactly_as_written():
    from app.carry import handle_text

    passage = "A porch.  Two spaces stay.\n\tAn indented line stays , too."

    async def llm(prompt, lease, timeout):
        return json.dumps({"passage": passage, "image_prompt": "a lit porch at dusk"})

    result = asyncio.run(handle_text(_req(now=NOW), llm))
    assert result.hop.passage == passage.strip()


def test_a_bare_tag_never_reaches_the_picture_prompt():
    from app.carry import handle_text

    async def llm(prompt, lease, timeout):
        return json.dumps({"passage": "A porch.", "image_prompt": "a blue porch experience:visual_run:vr-1 at dusk"})

    result = asyncio.run(handle_text(_req(now=NOW), llm))
    assert result.hop.image_prompt == "a blue porch at dusk"


def test_a_reply_that_is_only_tags_is_retried_never_a_blank_hop():
    from app.carry import handle_text

    async def llm(prompt, lease, timeout):
        return json.dumps({"passage": "[experience:visual_run:vr-1]", "image_prompt": "a porch"})

    result = asyncio.run(handle_text(_req(now=NOW), llm))
    assert result.status == "retry" and result.reason == "reply_only_tags"


def test_opening_hop_with_no_cites_is_done_with_an_empty_list():
    from app.carry import handle_text

    async def llm(prompt, lease, timeout):
        return _reply(cites=[])

    result = asyncio.run(handle_text(_req(now=NOW), llm))
    assert result.status == "done" and result.now_cites == []


def test_cites_without_a_now_are_ignored():
    from app.carry import handle_text

    async def llm(prompt, lease, timeout):
        return _reply(cites=["experience:visual_run:vr-1"])

    result = asyncio.run(handle_text(_req(), llm))
    assert result.status == "done" and result.now_cites == []


def test_local_normalize_cite_matches_the_temporal_self_one():
    from app.carry import EXPERIENCE_PREFIX, normalize_cite
    from orion.temporal_self import now as ts_now

    assert EXPERIENCE_PREFIX == ts_now.EXPERIENCE_PREFIX
    for raw in ["experience:a:b", "[experience:a:b]", " a:b ", "[ experience:x ]", "", None]:
        assert normalize_cite(raw) == ts_now.normalize_cite(raw)
