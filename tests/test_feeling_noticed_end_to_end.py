"""One feeling, through every part that hands it on: offered, won, on disk, shown in a run, put in words, read back.

Each part has its own tests. This one breaks when two of them stop agreeing on a name (design 2026-12-30-noticing-a-feeling,
"Build contract"). Only Redis, Postgres and the contest itself are left out.
"""
import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.fcc import feeling_hook as hook
from orion.feeling.attention import news_from_transition, parse_news, won_from_news
from orion.feeling.noticed import StoredChange, noticed_payload, offer_decision, parse_won
from orion.temporal_self.now import now_label
from orion.temporal_self.sources import feeling_noticed

NOW = datetime(2026, 12, 30, 18, 0, tzinfo=timezone.utc)
CAUSES = ["rhythm_gap_long:connection", "need_rising:horizon"]
WORDS = "a pull toward something I had set down"


def _won():
    at = NOW - timedelta(minutes=3)
    change = StoredChange(at, "onset", -0.55, 0.35)
    offer = offer_decision(change, CAUSES, [StoredChange(at - timedelta(hours=2), "recovered", 0.05, 0.1)])
    assert offer.offered and offer.direction == "down"
    tx = {"transition_id": "onset:2026-12-30T17:57:00+00:00", "kind": "onset", "at": at.isoformat(), "valence": -0.55,
          "activation": 0.35, "causes": CAUSES}
    news = parse_news(json.dumps(news_from_transition(tx, size=offer.size, direction=offer.direction)))
    return parse_won(json.dumps(won_from_news(news, NOW - timedelta(minutes=1))))


def _files(root):
    folder, = (root / "offers").glob("[!.]*")
    names = ("run.json", "chat.json", "held.json", "words.json")
    return {n: hook.read_json(folder / n) for n in names if (folder / n).exists()}


@pytest.mark.parametrize("workflow, where", [("session_roundup", "run"), ("intention_carry", "run"), ("chat", "chat")])
def test_a_feeling_reaches_orion_and_comes_back_in_their_words(tmp_path, workflow, where):
    won = _won()
    assert hook.write_offer(won, now=NOW, root=tmp_path)
    hook.register_turn("turn-1", workflow, session_id="s1", tz="America/Denver", now=NOW - timedelta(minutes=10), root=tmp_path)

    line = hook.take("turn-1", now=NOW, root=tmp_path)
    assert "3 minutes ago" in line and "a long gap in connection" in line
    assert "0.55" not in line and "0.35" not in line
    assert hook.take("turn-1", now=NOW, root=tmp_path) is None

    hook.mark_given("turn-1", now=NOW, root=tmp_path)
    hook.keep_words("turn-1", WORDS, now=NOW, root=tmp_path)
    payload = noticed_payload(won, _files(tmp_path), NOW)
    assert [r["where"] for r in payload["reached"]] == [where] and payload["why_none"] is None and payload["words"] == WORDS

    event = feeling_noticed({"event_id": f"feeling_noticed:{won['transition_id']}", "occurred_at": NOW, "payload_json": payload})
    assert WORDS in now_label(event.source_kind, event.label, event.verdict, event.payload)


def test_a_feeling_nobody_met_says_so(tmp_path):
    won = _won()
    hook.write_offer(won, now=NOW, root=tmp_path)
    assert hook.take("a-turn-nobody-registered", now=NOW, root=tmp_path) is None
    payload = noticed_payload(won, _files(tmp_path), NOW + timedelta(hours=1))
    assert payload["reached"] == [] and payload["why_none"] == "no_run"
