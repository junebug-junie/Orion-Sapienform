"""The rollback step of issue #5156 (scripts/prime_state_to_plain.py): the older image's state had only plain sentences."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from orion.prime.hunger import note_thought
from orion.prime.state import PrimeConcernV1, PrimeNominationV1, PrimeStateV1, note_change
from scripts import prime_state_to_plain as mod
from scripts.prime_state_to_plain import plain

T0 = datetime(2026, 12, 16, tzinfo=timezone.utc)


def test_records_become_sentences_and_nothing_else_changes():
    state = PrimeStateV1(
        concerns=[PrimeConcernV1(concern_id="c1", text="held", opened_at=T0, last_evidence_at=T0)],
        open_nominations=[PrimeNominationV1(act_id="a", thought_id="t", focus_id="f", question="q", why="w", arm="treated",
                                            opened_at=T0, run_id="curiosity:1")], pending_dropped=2)
    state = note_thought(state, T0, None, agenda=True)  # issue #5158
    state = note_change(state, "a concern faded", code="concern_faded", ref="prime_concern:c1", at=T0)
    new = json.loads(state.model_dump_json())
    old = plain(new)
    assert old["pending_changes"] == ["a concern faded"] and "pending_dropped" not in old and "agenda_thoughts_at" in new
    assert "agenda_thoughts_at" not in old
    assert "run_id" not in old["open_nominations"][0] and old["concerns"] == new["concerns"]
    PrimeStateV1.model_validate(old)


def test_a_rollback_takes_the_presence_away_and_says_when_the_switch_is_off(monkeypatch, capsys):
    kv, kept = {mod.KEY: '{"pending_changes": []}', mod.PRESENCE_KEY: "{}", mod.SWITCH_KEY: '{"off": true}'}, {}

    class R:
        get = staticmethod(kv.get)
        delete = staticmethod(lambda k: kv.pop(k, None))

        @staticmethod
        def set(k, v, ex=None):
            kv[k], kept[k] = v, ex

    import redis
    monkeypatch.setattr(redis.Redis, "from_url", staticmethod(lambda *a, **k: R))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    monkeypatch.setattr("sys.argv", ["x", "--redis-url", "redis://nowhere", "--apply"])
    assert mod.main() == 0 and "switched off" in capsys.readouterr().err
    assert mod.PRESENCE_KEY not in kv and mod.SWITCH_KEY in kv and kept[mod.KEY + ":before_plain"] == mod.KEEP_SEC
