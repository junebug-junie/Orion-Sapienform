"""Prime reads what happened in order (design 2026-12-11-prime-wake-nod, patch 1): the loop's half.

Every tick looks (no run_ref, nothing stored); a thought reads with its run_ref, shows the episodes, lists them on its
act note and closes the read. Only a try that reached the model closes. Fake bus, model and pages."""

from __future__ import annotations

import asyncio
import urllib.error
from datetime import timedelta

import pytest

from orion.prime.state import PRIME_STRETCH_KEY, PrimeStateV1, PrimeStretchViewV1
from test_prime_loop import NO_SEAT, T0, SeqLLM, runtime
from test_prime_now import Posts, answer, now_page

SECTION = "WHAT HAPPENED, IN ORDER"
IDS = [f"memory_episode:m{i}" for i in range(3)]


def catch_page(ids=IDS, shown_id="st-1", remaining=0):
    eps = [{"episode_id": e, "at": (T0 - timedelta(minutes=30 - i)).isoformat(), "source_kind": "memory_episode",
            "text": f"kept {e}"} for i, e in enumerate(ids)]
    return {"shown_id": shown_id, "since": (T0 - timedelta(days=1)).isoformat(), "as_of": T0.isoformat(),
            "episodes": eps, "gaps": [], "remaining": remaining,
            "latest": {k: eps[-1][k] for k in ("episode_id", "at", "source_kind")} if eps else None}


def rt_with(page, *, on=True, posts=None, reply=None, **kw):
    rt = runtime(answer=reply if reply is not None else answer(), post_json=posts or Posts(), **kw)
    rt.s.PRIME_CATCHUP_ENABLED = on
    rt.page, inner = page, rt.get_json

    def get_json(url):
        if "/temporal-self/catch-up" in url:
            rt.urls.append(url)
            if isinstance(rt.page, BaseException):
                raise rt.page
            return {**rt.page, "shown_id": rt.page["shown_id"] if "run_ref=" in url else None}
        return inner(url)

    rt.get_json = get_json
    return rt


def catch_urls(rt):
    return [u for u in rt.urls if "/temporal-self/catch-up" in u]


def note(rt):
    [close] = [a for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "infer"]
    return close["outcome"]["note"]


def test_a_thought_shows_the_stretch_lists_the_ids_and_closes_the_read():
    posts = Posts()
    rt = rt_with(catch_page(), posts=posts, reply=answer(IDS[1]), now_page=now_page())
    asyncio.run(rt.tick())
    section = rt.llm.calls[0]["user_prompt"].split(SECTION, 1)[1]
    assert section.index(IDS[0]) < section.index(IDS[1]) < section.index(IDS[2])
    look, read = catch_urls(rt)
    assert "run_ref" not in look and "run_ref=prime_thought" in read
    bodies = {b["shown_id"]: b["cites"] for _u, b in posts.calls}
    assert bodies == {"shown-1": [], "st-1": [IDS[1]]}  # two reads, each with its own cites
    assert f"shown_episodes: {', '.join(IDS)}" in note(rt)


def test_twelve_long_ids_all_reach_the_act_note():
    ids = [f"goal_episode:{i:02d}:" + "a" * 50 for i in range(12)]
    rt = rt_with(catch_page(ids), reply={**answer(), "concerns": {"drop": [{"concern_id": "zz", "why": "w" * 300}] * 3}})
    asyncio.run(rt.tick())
    assert all(i in note(rt) for i in ids)


def test_a_try_that_never_reached_the_model_closes_nothing_and_shows_the_same_read_next():
    posts = Posts()
    rt = rt_with(catch_page(), posts=posts)
    rt.llm = SeqLLM([NO_SEAT, (answer(), None, {})])
    asyncio.run(rt.tick())
    assert posts.calls == [] and rt.bus.acts() == []
    rt.clock_box["now"] = T0 + timedelta(seconds=15)
    asyncio.run(rt.tick())
    assert len([u for u in catch_urls(rt) if "run_ref" in u]) == 1  # reused, not stored twice
    assert [b["shown_id"] for _u, b in posts.calls] == ["st-1"] and IDS[0] in note(rt)


def test_a_thought_the_model_saw_but_could_not_conclude_still_closes():
    posts = Posts()
    rt = rt_with(catch_page(), posts=posts, reply={"nonsense": 1})
    asyncio.run(rt.tick())
    assert [(b["shown_id"], b["cites"]) for _u, b in posts.calls] == [("st-1", [])]
    assert "shown_episodes:" in note(rt)


def test_a_failed_close_never_fails_the_thought_and_is_tried_once_more():
    posts = Posts(raises=urllib.error.URLError("refused"))
    rt = rt_with(catch_page(), posts=posts, reply=answer(IDS[1]))
    asyncio.run(rt.tick())
    assert [b["cites"] for _u, b in posts.calls] == [[IDS[1]]] * 2  # the retry still says what was cited
    assert rt.state.last_reading == "the reading was about heat"


@pytest.mark.parametrize("bad", [urllib.error.URLError("refused"), TimeoutError("t")])
def test_a_failed_read_closes_nothing_and_says_so(bad):
    posts = Posts()
    rt = rt_with(bad, posts=posts)
    rt._stretch_view = PrimeStretchViewV1(as_of=T0, unread=4, latest_id="x")
    asyncio.run(rt.tick())
    assert "the stretch was not read" in rt.llm.calls[0]["user_prompt"]
    assert posts.calls == [] and "shown_episodes" not in note(rt)
    assert PrimeStretchViewV1.model_validate_json(rt.bus.redis.kv[PRIME_STRETCH_KEY]).unread == 4  # the last good one


def test_a_read_alone_never_wakes_prime_and_changes_no_state():
    rt = rt_with(catch_page(remaining=40))
    rt.state = PrimeStateV1(last_thought_at=T0 - timedelta(hours=1), seen_binding=[])
    asyncio.run(rt.tick())
    assert rt.llm.calls == [] and rt.state.pending_changes == []
    assert not any("run_ref" in u for u in catch_urls(rt))
    view = PrimeStretchViewV1.model_validate_json(rt.bus.redis.kv[PRIME_STRETCH_KEY])
    assert view.unread == 43 and view.latest_id == IDS[-1]


def test_the_look_runs_once_a_minute_not_every_tick():
    rt = rt_with(catch_page())
    for sec in (0, 15, 59, 60):
        asyncio.run(rt._look_at_stretch(T0 + timedelta(seconds=sec)))
    assert len(catch_urls(rt)) == 2


def test_off_reads_nothing_closes_nothing_shows_nothing():
    posts = Posts()
    rt = rt_with(catch_page(), on=False, posts=posts)
    asyncio.run(rt.tick())
    assert catch_urls(rt) == [] and posts.calls == [] and PRIME_STRETCH_KEY not in rt.bus.redis.kv
    assert SECTION not in rt.llm.calls[0]["user_prompt"]


def test_the_flag_ships_on_and_the_saved_state_gains_no_field():
    from pathlib import Path

    from app.settings import Settings

    root = Path(__file__).resolve().parents[1]
    assert Settings.model_fields["PRIME_CATCHUP_ENABLED"].default is True
    assert "PRIME_CATCHUP_ENABLED=true" in (root / ".env_example").read_text()
    assert "${PRIME_CATCHUP_ENABLED:-true}" in (root / "docker-compose.yml").read_text()
    assert not [f for f in PrimeStateV1.model_fields if "stretch" in f or "catchup" in f or "episode" in f]


def test_every_catch_up_read_says_which_newer_kinds_this_build_knows():
    from urllib.parse import parse_qs, urlsplit

    from orion.temporal_self.catchup import ASKED_FOR_KINDS

    rt = rt_with(catch_page(), now_page=now_page())
    asyncio.run(rt.tick())
    assert catch_urls(rt)
    for url in catch_urls(rt):
        assert set(parse_qs(urlsplit(url).query)["knows"][0].split(",")) == ASKED_FOR_KINDS
