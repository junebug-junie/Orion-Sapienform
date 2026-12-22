"""One turn, one live brief. A second write of the same turn returns the first id and does not append."""
from __future__ import annotations

from app.pr_review_brief_ledger import ReviewBriefLedger

PROMPT = [{"prefix": "services/hub/", "files": 1, "organ_id": "organ:0123456789", "atlas_gap": False}]
WRITE = [{"prefix": "services/hub/", "files": 1, "organ_id": "organ:abcdef0123", "atlas_gap": False}]
FENCE = {"organs": ["organ:0123456789"], "impact": "[review_answer] The hub route changed."}


def _write(ledger: ReviewBriefLedger, **over):
    kw = dict(
        pr_number=12,
        thread_id="thread-1",
        turn_id="turn-1",
        round_index=0,
        prompt_body_map=PROMPT,
        files=["services/hub/app/main.py"],
        mapped_head_sha="promptsha",
        denylist=set(),
        fence=FENCE,
        write_body_map=WRITE,
        mirror=None,
    )
    kw.update(over)
    return ledger.write(**kw)


def test_a_second_write_of_the_same_turn_is_one_live_brief(tmp_path):
    ledger = ReviewBriefLedger(tmp_path)
    mirrored = []

    def mirror(brief_id, payload, written_at):
        mirrored.append((brief_id, payload, written_at))

    first, created = _write(ledger, mirror=mirror)
    again, created_again = _write(ledger, mirror=mirror)
    assert created is True and created_again is False
    assert first == again and first.startswith("rb:12:")
    assert ledger.live_count("turn-1") == 1
    assert ledger.live_count("turn-2") == 0
    assert [row[0] for row in mirrored] == [first, first]
    prompt_organs = [entry.get("organ_id") for entry in mirrored[0][1]["body_map"]]
    write_organs = [entry.get("organ_id") for entry in mirrored[0][1]["write_body_map"]]
    assert prompt_organs == ["organ:0123456789"]
    assert write_organs == ["organ:abcdef0123"]
    assert mirrored[0][1]["mapped_head_sha"] == "promptsha"
    assert ledger.readable() is True
