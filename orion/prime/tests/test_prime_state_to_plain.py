"""The rollback step of issue #5156 (scripts/prime_state_to_plain.py): the older image's state had only plain sentences."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Literal

import pytest
from pydantic import ValidationError

from orion.prime import intention as it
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


def _rollback(monkeypatch, kv, *flags, sleep=lambda s: None):
    class R:
        get = staticmethod(kv.get)
        delete = staticmethod(lambda k: kv.pop(k, None))
        set = staticmethod(lambda k, v, ex=None: kv.__setitem__(k, v))

    import redis
    monkeypatch.setattr(redis.Redis, "from_url", staticmethod(lambda *a, **k: R))
    monkeypatch.setattr(mod.time, "sleep", sleep)
    monkeypatch.setattr("sys.argv", ["x", "--redis-url", "redis://nowhere", *flags])
    return mod.main()


def _taken_on():
    """A promise and an attention win, each once open and once done, as orion-mind saves them."""
    st = it.PrimeIntentionsStateV1()
    for cid, ref in (("a", "turn:a129b72f-e698-425a-a435-3388cd7cd759"), ("b", "attention_win:00000000-0000-0000-0000-000000000001")):
        c = PrimeConcernV1(concern_id=cid * 16, text="t", event_ref=ref, opened_at=T0, last_evidence_at=T0)
        source = it.adapter_for(ref).SOURCE
        st = it.take_on(st, c, why="w", thought_id="t", act=it.make_act(c.concern_id, source=source, horizon_sec=3600),
                        horizon_sec=3600, not_before=None, now=T0)
        st.done.append(it.PrimeIntentionDoneV1(concern_id=cid * 16, source=source, outcome="carried", taken_at=T0, closed_at=T0,
                                               act_id="x"))
    return st


def test_an_older_image_can_read_the_take_ons_once_the_attention_wins_are_out(monkeypatch, capsys):
    """PR #5758: the image before it knows no source attention_win, starts empty, and its next save wipes every take-on."""
    class OlderOpen(it.PrimeIntentionOpenV1):
        source: Literal["turn_promise", "project_choice", "project_step", "chore"]

    class OlderDone(it.PrimeIntentionDoneV1):
        source: Literal["turn_promise", "project_choice", "project_step", "chore"]

    class Older(it.PrimeIntentionsStateV1):
        open: list[OlderOpen]
        done: list[OlderDone]

    st = _taken_on()
    saved = st.model_dump_json()
    with pytest.raises(ValidationError):
        Older.model_validate_json(saved)
    kv = {mod.KEY: '{"pending_changes": []}', mod.PRESENCE_KEY: "{}", it.INTENTIONS_KEY: saved}
    before = dict(kv)
    assert _rollback(monkeypatch, kv, "--attention-wins-only") == 0 and kv == before      # without --apply it only prints
    assert _rollback(monkeypatch, kv, "--attention-wins-only", "--apply") == 0
    old = Older.model_validate_json(kv[it.INTENTIONS_KEY])
    assert [o.model_dump() for o in old.open] == [st.open[0].model_dump()] and [d.concern_id for d in old.done] == ["a" * 16]
    assert kv[it.INTENTIONS_KEY + ":before_plain"] == saved
    assert kv[mod.KEY] == before[mod.KEY] and mod.PRESENCE_KEY in kv   # the state and the presence stay


def test_the_take_ons_are_left_alone_while_orion_mind_still_saves_them(monkeypatch, capsys):
    kv = {it.INTENTIONS_KEY: _taken_on().model_dump_json()}
    moved = kv[it.INTENTIONS_KEY] + " "
    assert _rollback(monkeypatch, kv, "--attention-wins-only", "--apply",
                     sleep=lambda s: kv.__setitem__(it.INTENTIONS_KEY, moved)) == 1
    assert kv == {it.INTENTIONS_KEY: moved} and "stop orion-mind first" in capsys.readouterr().err


def test_a_rollback_to_an_image_from_before_the_general_take_on_keeps_the_attention_wins(monkeypatch):
    st = _taken_on()
    check = PrimeConcernV1(concern_id="e" * 16, text="t", event_ref="letter_verify:2026-12-15:pr5800:a1", opened_at=T0, last_evidence_at=T0)
    st = it.take_on(st, check, why="w", thought_id="t", act=it.make_act(check.concern_id, source="letter_verify", horizon_sec=3600),
                    horizon_sec=3600, not_before=None, now=T0)
    c = PrimeConcernV1(concern_id="c" * 16, text="t", event_ref="dream_day:2026-12-15#new0", opened_at=T0, last_evidence_at=T0)
    st = it.take_on(st, c, why="w", thought_id="t", act=it.make_act(c.concern_id, source="own_choice", horizon_sec=3600),
                    horizon_sec=3600, not_before=None, now=T0)
    st = it.finish(st, st.open[-1].model_copy(update={"concern_id": "d" * 16}), outcome="carried", note="x", now=T0,
                   cancel_until=T0 + timedelta(hours=1))
    saved = json.loads(st.model_dump_json())
    assert saved["done"][-1]["carry_ref"] == c.event_ref and saved["done"][-1]["cancel_until"]
    saved["done"][0].update(carry_ref="turn:x", cancel_until=saved["done"][-1]["cancel_until"])   # even one on an entry that stays: no older image knows the field
    for flag, left in (("--own-choices-only", {"turn_promise", "attention_win", "letter_verify"}),
                       ("--own-choices-and-checks-only", {"turn_promise", "attention_win"}), ("--attention-wins-only", {"turn_promise"})):
        kv = {mod.KEY: '{"pending_changes": []}', mod.PRESENCE_KEY: "{}", it.INTENTIONS_KEY: json.dumps(saved)}
        assert _rollback(monkeypatch, kv, flag, "--apply") == 0
        assert "carry_ref" not in kv[it.INTENTIONS_KEY] and "cancel_until" not in kv[it.INTENTIONS_KEY] and "own_choice" not in kv[it.INTENTIONS_KEY]
        assert {o.source for o in it.PrimeIntentionsStateV1.model_validate_json(kv[it.INTENTIONS_KEY]).open} == left
        assert kv[mod.KEY] == '{"pending_changes": []}' and mod.PRESENCE_KEY in kv
