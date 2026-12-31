"""The experiment hold on reading (issue #3291, Patch 5): obeyed only when the bounds file and the key allow it."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from orion.physiology.run_cap_override import load_bounds
from orion.schemas.physiology_run_cap import RunCapOverrideV1, run_cap_key
from orion.world_pulse_read.run_cap_hold import HOLD_REASON, READING_FAMILY, hold_reason


class Redis:
    def __init__(self, value=None, ttl=90, error=None):
        self.value, self._ttl, self.error = value, ttl, error

    async def get(self, key):
        if self.error:
            raise self.error
        assert key == run_cap_key(READING_FAMILY)
        return self.value

    async def ttl(self, key):
        return self._ttl


def _key(age_s=0.0, family=READING_FAMILY):
    now = datetime.now(timezone.utc)
    return RunCapOverrideV1(family=family, knob="hold_starts", value=True, experiment_id="e1", block_index=0,
                            set_at=now - timedelta(seconds=age_s), expires_at=now + timedelta(seconds=90)).model_dump_json()


def _ask(redis, **kw):
    return asyncio.run(hold_reason(redis, **kw))


def test_a_live_key_holds_under_the_real_bounds_file():
    assert load_bounds()[READING_FAMILY].max_hold_s == 2700
    assert _ask(Redis(_key())) == HOLD_REASON
    assert _ask(Redis(_key(age_s=2400).encode())) == HOLD_REASON   # the end of a 40 min block, bytes client


def test_nothing_else_holds_reading():
    assert _ask(None) is None
    assert _ask(Redis(None)) is None
    assert _ask(Redis(_key(), ttl=-1)) is None              # no expiry: a dead writer could hold it forever
    assert _ask(Redis(_key(age_s=2800))) is None            # older than one block plus slack
    assert _ask(Redis(_key(family="aitown.session"))) is None
    assert _ask(Redis("on")) is None
    assert _ask(Redis(_key()), bounds={}) is None           # removing the family is the rollback
    assert _ask(Redis(error=ConnectionError("down"))) is None
