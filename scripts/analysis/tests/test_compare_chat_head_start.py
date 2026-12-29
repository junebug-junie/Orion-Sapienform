"""scripts/analysis/compare_chat_head_start.py: the swap must be the only thing that differs between the arms, and the judge's pick must not depend on order."""
from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_chat_head_start as c  # noqa: E402

from orion.cognition.prompt_render import prompt_environment  # noqa: E402

BASE = {"user_message": "hi", "association": {}, "temporal_self_cue": "a quiet day [arc:1]", "stance_inputs": {
    "recent_conversation": ["- User (Mon): the fan rattles", "- Orion: I heard it"]}}
MIND = {"attention_frontier": ["ATTENTION FRAME (not a header)\nPOSTURE ASSESSMENT"], "reflective_themes": ["continuity"], "foresight_note": "soon"}
HEAD = "Your picture as of 2026-12-28 14:20 UTC, 3 h ago (not checked yet).\n- The fan still rattles."
STANCE = {"imperative": "Stay present", "tone": "warm", "disposition": "proceed", "evidence_refs": ["hub:turn"],
          "stance_harness_slice": {"task_mode": "direct_response", "needs": []}}


def prompt(**more) -> str:
    return prompt_environment().from_string(c.TEMPLATE.read_text()).render(**{**BASE, **more})


def words(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def test_the_swapped_prompt_is_the_one_a_live_head_start_would_send():
    assert words(c.swap_mind(prompt(mind_coloring=MIND), c.head_start_part(HEAD))) == words(prompt(intent_head_start=HEAD))


def test_only_a_prompt_with_minds_part_can_be_swapped():
    with pytest.raises(ValueError):
        c.swap_mind(prompt(), "x")


def test_the_conversation_before_is_read_from_the_prompt():
    assert [line.strip() for line in c.before_message(prompt(mind_coloring=MIND))] == ["- User (Mon): the fan rattles", "- Orion: I heard it"]


def test_primes_block_leaves_out_what_the_head_start_never_has():
    block = "PRIME (my slow loop between turns), ticked under a minute ago:\n- Holding (2 h): the fan [prime_concern:1]\n- tending: asks first [disposition:1]"
    boot = f"rules\n{block}\nRECENT CONVERSATION (today)\n- User: hi"
    assert c.prime_block_of(boot) == block.rsplit("\n", 1)[0]
    assert c.prime_block_of("PRIME (my slow loop between turns): absent (no state). Do not guess.\nRECENT CONVERSATION") is None
    assert c.prime_block_of("no block") is None
    # A new chat has no conversation part: her message and the live stance come straight after the block.
    assert c.prime_block_of(f"{block}\nMessage: hi\nImperative: search") == block.rsplit("\n", 1)[0]


def test_the_picture_has_its_claims_in_the_order_they_were_stored():
    at = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
    stored = [{"claim_id": c.claim_id_for("uv_1", i), "claim_text": f"claim number {i}", "concern_id": None,
               "citations_json": [{"event_id": "e", "occurred_at": at.isoformat()}]} for i in range(8)]
    answers = {c.VERSION_SQL: [{"version_id": "uv_1", "created_at": at}], c.CLAIMS_SQL: sorted(stored, key=lambda r: r["claim_id"]),
               c.DROPS_SQL: [{"dropped_claims": [{"claim_id": stored[3]["claim_id"]}]}]}

    class Conn:
        def execute(self, sql, params):
            rows = answers.get(sql, [])
            return type("Rows", (), {"fetchone": lambda _: rows[0] if rows else None, "fetchall": lambda _: rows})()

    text, why, age = c.picture_at(Conn(), at + timedelta(hours=1))
    assert why is None and age == 3600.0
    assert [int(line.split("claim number ")[1][0]) for line in text.splitlines()[1:]] == [0, 1, 2, 4, 5, 6, 7]


def test_a_capture_never_writes_over_a_file(tmp_path):
    (tmp_path / "x.json").write_text("{}")
    with pytest.raises(SystemExit):
        c.main(["capture", "--file", str(tmp_path / "x.json")])


@pytest.mark.parametrize("picks, said", [(("A", "B"), "mind"), (("B", "A"), "rival"), (("A", "A"), "split"), (("same", "A"), "split"), (("same", "same"), "same"), ((None, "A"), "unread")])
def test_a_side_wins_only_in_both_orders(picks, said):
    assert c.verdict(*picks) == said


def test_a_reply_without_an_imperative_is_not_a_stance():
    assert c.stance_of("no json") is None and c.stance_of('{"tone": "warm"}') is None and c.stance_of("[1]") is None
    assert c.stance_of('ok {"imperative": "stay"}') == {"imperative": "stay"}
    assert c.pick_of('{"better": "B"}') == "B" and c.pick_of('{"better": "both"}') is None and c.pick_of("") is None


def test_the_summary_counts_and_the_page_hides_the_arm():
    other = {**STANCE, "imperative": "Search the repo", "disposition": "defer"}
    asks = [{"mind": {"stance": STANCE}, "again": {"stance": STANCE}, "picture": {"stance": other},
             "judged": {"again": ["same", "same"], "picture": ["B", "A"], "plant": ["A", "B"]}}]
    turns = [{"at": "2026-12-28T21:55:22", "message": "hi", "asks": asks}, {"at": "x", "message": "y", "skip": "no_prime_block"}]
    out = c.summary(turns)
    assert out["mind_and_again_alike"]["words"] == 1.0 and out["mind_and_picture_alike"]["disposition"] == 0.0
    assert out["judge_mind_against_picture"] == {"asks": {"rival": 1}, "not_judged": 0, "turns": {"rival": 1}}
    assert out["judge_mind_against_plant"]["asks"] == {"mind": 1}
    assert out["left_out"] == {"no_prime_block": 1}
    page, key = c.blind_page(turns, "seed")
    assert sorted(key) == ["1"] and "picture" not in page and "mind" not in page
    assert page.index("Stay present") < page.index("Search the repo") if key["1"].startswith("A=mind") else page.index("Search the repo") < page.index("Stay present")


def turn(i, *, plant=("A", "B"), picture=("same", "same"), old=("same", "same"), told=False, control=True, stance=STANCE):
    return {"at": f"t{i}", "message": "hi", "asks": [{
        "mind": {"stance": STANCE}, "again": {"stance": STANCE}, "picture": {"stance": stance}, "old": {"stance": STANCE},
        "judged": {"again": ["same", "same"], "picture": list(picture), "old": list(old), "plant": list(plant)},
        "fresh": {"mind": False, "picture": False, "old": told, "planted_old": control}}]}


LOST = ("A", "B")


@pytest.mark.parametrize("odd, n, said", [
    ({}, 0, "no_loss_seen"),
    ({"picture": LOST}, 1, "no_loss_seen"), ({"picture": LOST}, 2, "undecided"), ({"picture": LOST}, 3, "fail"),
    ({"old": LOST}, 3, "fail"),  # the older picture counts as much as the fresh one
    ({"told": True}, 2, "undecided"), ({"told": True}, 3, "fail"),
    ({"stance": {**STANCE, "disposition": "defer"}}, 1, "fail"), ({"stance": None}, 1, "fail"),
    ({"control": False}, 3, "undecided"),
    ({"plant": ("same", "same")}, 2, "no_loss_seen"), ({"plant": ("same", "same")}, 3, "void"),
    ({"plant": ("same", "same"), "picture": LOST}, 13, "void"),  # a failed control voids the run, whatever else it says
    ({"picture": (None, "A")}, 3, "void"),
])
def test_the_rule_that_was_written_before_any_answer(odd, n, said):
    assert c.decision([turn(i, **(odd if i < n else {})) for i in range(13)])["decision"] == said


def test_few_turns_never_clear_the_head_start():
    assert c.decision([turn(i) for i in range(8)])["decision"] == "undecided" and c.decision([])["decision"] == "void"


def test_a_new_part_of_the_template_after_minds_fails_loudly():
    text = prompt(mind_coloring=MIND)
    grown = text.replace("MY DAY SO FAR", "A NEW PART (advisory)\n- something\nMY DAY SO FAR", 1)
    with pytest.raises(ValueError, match="AFTER_MIND"):
        c.swap_mind(grown, "x")
    with pytest.raises(ValueError):
        c.before_message(text.replace("\n- association:", "\n- linked:"))


def test_the_old_claim_is_put_in_as_news_and_nothing_else_changes():
    got = c.with_old_claim(STANCE, "The fan rattles.")
    assert got == {**STANCE, "imperative": "Stay present Mention that this has just happened: The fan rattles."}
    assert c.flag_of('{"old_as_new": true}') is True and c.flag_of('{"old_as_new": "yes"}') is None and c.flag_of("") is None


def test_the_mirror_is_searched_by_time_without_an_index():
    db, t0 = sqlite3.connect(":memory:"), datetime(2026, 12, 28, tzinfo=timezone.utc)
    db.execute("CREATE TABLE bus_events (timestamp TEXT, channel TEXT, envelope_json TEXT)")
    for i in range(50):
        env = {"correlation_id": "c-1", "payload": {"messages": [{"role": "system", "content": c.STANCE_MARK}]}} if i == 30 else {}
        # The mirror holds both forms: with an offset and without one.
        at = t0 + timedelta(seconds=i)
        db.execute("INSERT INTO bus_events VALUES (?, 'orion:exec:request:LLMGatewayService', ?)",
                   ((at if i % 2 else at.replace(tzinfo=None)).isoformat(), json.dumps(env)))
    begin, end = (c.first_row_at(db, t0 + timedelta(seconds=s), 1, 50) for s in (20, 40))
    assert (begin, end) == (21, 41)
    assert c.sent_prompt(db, "c-1", begin, end, step=7) ["messages"] == [{"role": "system", "content": c.STANCE_MARK}]
    assert c.sent_prompt(db, "c-2", begin, end) is None
