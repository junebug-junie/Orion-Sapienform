"""Solo leisure (spec 2026-10-22 section E): every refusal reason, the runner, preemption.

Deterministic: an in-memory Redis, a scripted Retro and a fake clock. No live services.
"""
import asyncio
import fnmatch
import itertools
from dataclasses import replace
from types import SimpleNamespace

import pytest

from scripts import retro_leisure as L
from scripts import retro_planner as P
from scripts.retro_presence import (BROWSER_PREFIX, HUMAN_AT_KEY, JOURNAL_KEY, LEDGER_KEY, LOCK_KEY,
                                    STATUS_KEY, PresenceStore)


class FakeRedis:
    def __init__(self): self.kv = {}; self.lists = {}; self.fail = False
    def _check(self):
        if self.fail: raise ConnectionError('redis down')
    async def get(self, k): self._check(); return self.kv.get(k)
    async def set(self, k, v, ex=None, nx=False):
        self._check()
        if nx and k in self.kv: return None
        self.kv[k] = v; return True
    async def delete(self, k): self._check(); self.kv.pop(k, None)
    async def expire(self, k, ttl): self._check(); return k in self.kv
    async def scan_iter(self, match=None, count=None):
        self._check()
        for k in list(self.kv):
            if fnmatch.fnmatch(k, match): yield k
    async def lpush(self, k, v): self._check(); self.lists.setdefault(k, []).insert(0, v)
    async def ltrim(self, k, a, b): self._check(); self.lists[k] = self.lists.get(k, [])[a:b + 1]
    async def lrange(self, k, a, b): self._check(); return self.lists.get(k, [])[a:b + 1]
    async def eval(self, script, numkeys, key, owner, *args):
        self._check()
        if self.kv.get(key) != owner: return 0
        if "'del'" in script: self.kv.pop(key, None)
        return 1


class Clock:
    def __init__(self, t=1_000_000.0): self.t = t
    def __call__(self): return self.t
    async def sleep(self, s): self.t += s; await asyncio.sleep(0)


# Retro's status.zelda.observation (runtime.py status()): normal play, Link controllable.
PLAYING = dict(status='observed', mode='play', level=0, room=119, link=dict(controllable=True))
# A save taken mid room-exit (live 2026-11-16, mode 0x0C): frozen until someone holds DOWN.
FROZEN = dict(status='observed', mode='transition', level=0, room=73, link=dict(controllable=False))


def zelda_decision(n):
    # Shape of Retro's scripted[].cognition.attempt (services/orion-retro/app/zelda/navigate.py offer()).
    return dict(decision_id=f'5:{n}', port=0, expected_epoch=5, supported_goals=['exit', 'wait'],
                supported_predictions=['reach_room', 'survive'],
                observation=dict(status='observed', level=0, room=119, link=dict(controllable=True)))


class FakeRetro:
    def __init__(self, clock, saves=()):
        self.clock = clock; self.session = None; self.saves = list(saves); self.calls = []; self.goals = []
        self.on_tick = None; self.n = 0; self.goal_status = None; self.fail_gets = 0; self.get_status = None
        self.offered_at = None; self.control_gate = None
        self.lag_after_grant = 0   # GETs after a scripted start that still serve the pre-grant snapshot
        self.status_lag = 0
        self.atlas_record = dict(rooms_new=2, deaths=0)   # no controller counts yet
        self.observation = PLAYING
        self.offer_decisions = True   # False: Retro never offers (the game never reaches control)
    async def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        if self.fail_gets and method == 'GET' and path.startswith('sessions/') and path.count('/') == 1:
            self.fail_gets -= 1
            raise TimeoutError('retro slow')
        if path == 'health/ready': return 200, {'session': self.session}
        if path.startswith('games/'): return 200, self.saves
        if method == 'POST' and path == 'sessions':
            self.session = dict(session_id='s' * 36, generation='g' * 36, state='running', game_id=body['game_id'],
                                scripted=[], loaded_save=body.get('save_id'),
                                zelda=dict(atlas=dict(lineage_id='lin-9', session=self.atlas_record),
                                           observation=dict(self.observation)))
            return 200, dict(self.session)
        sid, _, op = path[len('sessions/'):].partition('/')
        if not self.session or sid != self.session['session_id']: return 409, {'detail': 'unknown_session'}
        if method == 'GET' and not op:
            if self.on_tick: self.on_tick(self)
            if self.get_status: return self.get_status
            if self.status_lag:
                # Real Retro: the status snapshot trails the scripted-start reply by up to 0.1 s.
                self.status_lag -= 1
                return 200, dict(self.session, scripted=[])
            # Real Retro drops a leisure policy after two unanswered 30 s offers and the game
            # pauses for no_controller (services/orion-retro/app/scripted.py leisure_sponsor_lost).
            # Only an unanswered offer times out: with no offer at all (a frozen game) the policy
            # stays (live 2026-11-16..23: 30-minute runs with no offer, #3774).
            if (self.session['scripted'] and self.offered_at is not None and self.offer_decisions
                    and self.clock.t - self.offered_at >= 60):
                self.session['scripted'] = []; self.session['state'] = 'paused'
            return 200, dict(self.session)
        if op == 'atlas':   # Retro's neighbourhood() view
            return 200, {'lineage_id': 'lin-9', 'level': 0, 'room': 119, 'current': None, 'adjacent': {},
                         'rooms_known': 0, 'rooms_with_unvisited_sides': [], 'caves': [], 'deaths': [], 'map': {}}
        if op == 'resume': return 200, {'state': 'running'}
        if op == 'control':
            assert body == {'leisure_id': body['leisure_id'], 'port': 0, 'action': 'acquire'}
            if self.control_gate: await self.control_gate.wait()
            self.lease_epoch = 4
            return 200, {'port': 0, 'lease': 'l' * 40, 'epoch': 4, 'leisure': True}
        if op == 'scripted':
            assert body['leisure_id'] and body['cognition'] is True and 'connection_id' not in body
            if body['action'] == 'start':
                assert body['expected_epoch'] == self.lease_epoch
                self.session['scripted'] = [dict(port=body['port'], epoch=5, policy_id='zelda-navigator-v1',
                                                 cognition=dict(policy_id='zelda-navigator-v1',
                                                                attempt=zelda_decision(0) if self.offer_decisions else None,
                                                                goal=None, last_finished=None))]
                self.offered_at = self.clock.t
                self.status_lag = self.lag_after_grant
                return 200, {'scripted': [dict(p) for p in self.session['scripted']]}
            assert body['expected_epoch'] == 5
            self.session['scripted'] = []
            return 200, {'scripted': []}
        if op == 'goal':
            if self.goal_status:
                return self.goal_status
            self.goals.append(body)
            policy = self.session['scripted'][0]
            policy['cognition']['last_finished'] = dict(decision_id=body['decision_id'], goal=body['goal'],
                                                        verdict='met' if self.n % 2 == 0 else 'refuted')
            self.n += 1
            policy['cognition']['attempt'] = zelda_decision(self.n)
            self.offered_at = self.clock.t
            return 200, body
        if op == 'save': return 200, {'saved': {'save_id': 'f' * 32}}
        if op == 'stop': self.session['state'] = 'stopped'; return 200, self.session
        return 404, {'detail': 'not_found'}


GOAL = dict(goal=dict(kind='exit', dir='N'), prediction=dict(kind='reach_room', value=103),
            rationale='north unexplored', budget_seconds=10, planner_id='llm-gateway:metacog_background:x')


def config(**over):
    base = dict(RETRO_LEISURE_ENABLED=True, HUB_RETRO_ENABLED=True, RETRO_LEISURE_GAME_IDS='the-legend-of-zelda',
                RETRO_LEISURE_SESSION_MAX_SEC=1800, RETRO_LEISURE_DAILY_MAX_SEC=5400,
                RETRO_LEISURE_MIN_GAP_SEC=10800)
    base.update(over)
    return SimpleNamespace(**base)


@pytest.fixture
def world():
    clock = Clock(); redis = FakeRedis(); retro = FakeRetro(clock)
    reg = SimpleNamespace(value=('idle', 'idle', None))
    plans = []
    async def plan(decision, atlas, history):
        plans.append(decision['decision_id'])
        if world_ns.plan_error: raise world_ns.plan_error
        return dict(GOAL, decision_id=decision['decision_id'])
    async def regulation(): return reg.value
    deps = L.LeisureDeps(store=PresenceStore(redis, clock=clock), retro=retro, regulation=regulation,
                         plan=plan, clock=clock, sleep=clock.sleep)
    world_ns = SimpleNamespace(clock=clock, redis=redis, retro=retro, reg=reg, plans=plans, deps=deps, plan_error=None)
    L._running_here = False
    return world_ns


def journal(w):
    import json
    return [json.loads(r) for r in w.redis.lists.get(JOURNAL_KEY, [])]


# --- the pure gate -----------------------------------------------------------------------------

BASE = L.LeisureGateInputs(now=1e6, enabled=True, retro_enabled=True, game_id='the-legend-of-zelda',
                           allowed_games=('the-legend-of-zelda',), session_max_sec=1800, daily_max_sec=5400,
                           min_gap_sec=10800, arousal_level='idle', arousal_reason='idle', cabinet_reflex=None,
                           presence_read_ok=True, seconds_since_human=None, browsers_connected=0,
                           retro_session_state=None, ledger=[])

START_REFUSALS = {
    'disabled': dict(enabled=False),
    'retro_disabled': dict(retro_enabled=False),
    'game_not_allowed': dict(game_id='metroid'),
    'arousal_unknown': dict(arousal_level='unknown'),
    'cabinet_hot': dict(cabinet_reflex='cabinet_hot', arousal_level='strained'),
    'cabinet_unknown': dict(cabinet_reflex='cabinet_unknown'),
    'arousal_strained': dict(arousal_level='strained'),
    'presence_unknown': dict(presence_read_ok=False),
    'browser_connected': dict(browsers_connected=1),
    'human_recent': dict(seconds_since_human=599.0),
    'retro_unavailable': dict(retro_session_state='unreadable'),
    'retro_session_active': dict(retro_session_state='paused'),
    'ledger_unknown': dict(ledger=None),
    'cooldown': dict(ledger=[dict(leisure_id='old', started_at=1e6 - 10799, ended_at=1e6 - 10000, seconds=60)]),
    'daily_cap': dict(ledger=[dict(leisure_id=f'o{i}', started_at=1e6 - 80000 + i, ended_at=1, seconds=1800)
                              for i in range(3)]),
}


@pytest.mark.parametrize('reason', sorted(START_REFUSALS))
def test_every_start_refusal_is_named(reason):
    assert L.leisure_block_reason(replace(BASE, **START_REFUSALS[reason])) == reason


def test_clear_gate_starts_and_old_or_short_history_does_not_block():
    assert L.leisure_block_reason(BASE) is None
    old = [dict(leisure_id='o', started_at=1e6 - 90000, ended_at=1, seconds=5000)]
    assert L.leisure_block_reason(replace(BASE, ledger=old, seconds_since_human=601.0)) is None
    # A crashed runner's open row is charged up to the session cap, not forever.
    crashed = [dict(leisure_id='o', started_at=1e6 - 20000, ended_at=None, seconds=0)]
    assert L.leisure_block_reason(replace(BASE, ledger=crashed)) is None
    assert L.leisure_block_reason(replace(BASE, ledger=crashed, daily_max_sec=1800)) == 'daily_cap'


RUNNING = replace(BASE, own_leisure_id='me', elapsed_sec=120.0, browsers_connected=None,
                  retro_session_state='unreadable')


def test_running_session_rechecks_and_a_watching_browser_does_not_end_it():
    assert L.leisure_block_reason(replace(RUNNING, browsers_connected=2)) is None
    assert L.leisure_block_reason(replace(RUNNING, seconds_since_human=30.0)) == 'human_present'
    assert L.leisure_block_reason(replace(RUNNING, seconds_since_human=500.0)) is None   # before we started
    assert L.leisure_block_reason(replace(RUNNING, elapsed_sec=1800.0)) == 'session_cap'
    used = [dict(leisure_id='o', started_at=1e6 - 3600, ended_at=1, seconds=5300)]
    assert L.leisure_block_reason(replace(RUNNING, ledger=used)) == 'daily_cap'
    assert L.leisure_block_reason(replace(RUNNING, cabinet_reflex='cabinet_hot')) == 'cabinet_hot'
    assert L.leisure_block_reason(replace(RUNNING, enabled=False)) == 'disabled'


def test_arousal_and_heat_never_loosen_a_refusal():
    """Over a grid of inputs: anything refused stays refused under every arousal/heat value."""
    others = [dict(browsers_connected=1), dict(seconds_since_human=10.0), dict(retro_session_state='running'),
              START_REFUSALS['cooldown'], START_REFUSALS['daily_cap'], dict(enabled=False), dict(ledger=None)]
    for extra, level, reflex in itertools.product(others, ('engaged', 'idle', 'strained', 'unknown'),
                                                  (None, 'cabinet_hot', 'cabinet_unknown')):
        assert L.leisure_block_reason(replace(BASE, **extra, arousal_level=level, cabinet_reflex=reflex)) is not None


# --- presence store ------------------------------------------------------------------------------

def test_presence_store_reads_fail_closed():
    clock = Clock(); redis = FakeRedis(); store = PresenceStore(redis, clock=clock)
    async def go():
        assert await store.seconds_since_human() == (True, None)
        await store.mark_human(); clock.t += 42
        assert await store.seconds_since_human() == (True, 42.0)
        await store.beat_browser('a'); assert await store.browsers_connected() == 1
        await store.drop_browser('a'); assert await store.browsers_connected() == 0
        redis.fail = True
        await store.mark_human()   # best effort: never raises on the human path
        assert await store.seconds_since_human() == (False, None)
        assert await store.browsers_connected() is None and await store.ledger() is None
    asyncio.run(go())


# --- runner refusals reach the journal ------------------------------------------------------------

@pytest.mark.parametrize('setup,reason', [
    (lambda w: setattr(w.reg, 'value', ('strained', 'strained', 'cabinet_hot')), 'cabinet_hot'),
    (lambda w: setattr(w.reg, 'value', ('strained', 'strained', None)), 'arousal_strained'),
    (lambda w: setattr(w.reg, 'value', ('unknown', 'stale', None)), 'arousal_unknown'),
    (lambda w: w.redis.kv.__setitem__(BROWSER_PREFIX + 'x', '1'), 'browser_connected'),
    (lambda w: w.redis.kv.__setitem__(HUMAN_AT_KEY, str(w.clock.t - 60)), 'human_recent'),
    (lambda w: setattr(w.retro, 'session', dict(session_id='h', state='running')), 'retro_session_active'),
    (lambda w: w.redis.kv.__setitem__(LEDGER_KEY, '[{"leisure_id":"o","started_at":%f,"ended_at":1,"seconds":60}]'
                                       % (w.clock.t - 3600)), 'cooldown'),
    (lambda w: w.redis.kv.__setitem__(LOCK_KEY, 'other-runner'), 'leisure_already_running'),
    (lambda w: setattr(w.redis, 'fail', True), 'arousal_unknown'),
])
def test_runner_refusals_are_journaled_and_touch_nothing(world, setup, reason):
    setup(world)
    if reason == 'arousal_unknown' and world.redis.fail:
        async def unreadable(): return ('unknown', 'read_failed', None)
        world.deps.regulation = unreadable
    out = asyncio.run(L.run_leisure_session(config(), act_id='act-1', deps=world.deps))
    assert out.started is False and out.refusal == reason
    assert not any(m == 'POST' for m, _, _ in world.retro.calls)
    if not world.redis.fail:
        assert journal(world)[0]['event'] == 'refused' and journal(world)[0]['reason'] == reason


def test_switch_off_refuses_before_any_io(world):
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_ENABLED=False), deps=world.deps))
    assert out.refusal == 'disabled' and world.retro.calls == []
    assert asyncio.run(L.should_start(config(RETRO_LEISURE_ENABLED=False), deps=world.deps)) == 'disabled'
    assert asyncio.run(L.should_start(config(HUB_RETRO_ENABLED=False), deps=world.deps)) == 'retro_disabled'
    assert asyncio.run(L.should_start(config(), deps=world.deps)) is None


# --- runner sessions ------------------------------------------------------------------------------

def test_session_plays_loads_latest_save_and_ends_at_the_cap(world, monkeypatch):
    # Lifecycle, not cadence: at the 0.25 s poll the fake world's instant goals overflow the
    # 200-row journal within 120 s, trimming the 'started' row this test checks.
    monkeypatch.setattr(L, 'POLL_SEC', 1.0)
    world.retro.saves = [dict(save_id='b' * 32, compatible=True), dict(save_id='c' * 32, compatible=True)]
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=120), act_id='act-7', deps=world.deps))
    assert out.started and out.ended.end_reason == 'session_cap'
    started = [b for m, p, b in world.retro.calls if m == 'POST' and p == 'sessions'][0]
    assert started['save_id'] == 'b' * 32 and started['game_id'] == 'the-legend-of-zelda'
    assert world.retro.goals and all(g['leisure_id'] == out.ended.leisure_id and g['expected_epoch'] == 5
                                     and 'connection_id' not in g for g in world.retro.goals)
    assert len(set(world.plans)) == len(world.plans)        # each decision planned once
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert ops[:4] == ['sessions', 'resume', 'control', 'scripted']   # leisure acquire, then hand to script
    assert ops[-3:] == ['scripted', 'save', 'stop']          # policy stop, save, close the game
    e = out.ended
    assert (e.session_id, e.lineage_id, e.act_id, e.loaded_save_id, e.end_save_id) == \
        ('s' * 36, 'lin-9', 'act-7', 'b' * 32, 'f' * 32)
    assert e.decisions_planned == len(world.retro.goals) and e.verdicts['met'] >= 1 and e.verdicts['refuted'] >= 1
    import json
    ledger = json.loads(world.redis.kv[LEDGER_KEY])
    assert ledger[-1]['ended_at'] is not None and ledger[-1]['seconds'] >= 120
    assert json.loads(world.redis.kv[STATUS_KEY])['state'] == 'ended' and LOCK_KEY not in world.redis.kv
    assert [r['event'] for r in journal(world)][-2:] == ['started', 'starting']
    # The next start is refused by the 3 h gap.
    assert asyncio.run(L.should_start(config(), deps=world.deps)) == 'cooldown'


def test_fresh_game_when_no_save(world):
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=60), deps=world.deps))
    started = [b for m, p, b in world.retro.calls if m == 'POST' and p == 'sessions'][0]
    assert 'save_id' not in started and out.ended.loaded_save_id is None


def test_human_takeover_preempts_without_stopping_their_game(world):
    def preempt(retro):
        if world.clock.t > 1_000_000 + 20 and retro.session['scripted']:
            world.redis.kv[HUMAN_AT_KEY] = str(world.clock.t)   # the relay marked a human action
            retro.session['scripted'] = []                    # Retro's arbiter dropped the leisure grant
    world.retro.on_tick = preempt
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'human_preempted'
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert 'stop' not in ops and 'save' not in ops and ops.count('scripted') == 1   # their game: hands off
    assert out.ended.human_may_be_in_control and out.ended.end_save_error == 'skipped:human_may_be_in_control'
    assert world.clock.t - 1_000_000 < 25                   # seen on the next 1 s poll


def test_policy_gone_without_a_human_is_not_called_preemption(world):
    world.retro.on_tick = lambda r: r.session.__setitem__('scripted', []) if world.clock.t > 1_000_010 else None
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'policy_ended_by_retro'
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert 'stop' not in ops and ops[-1] == 'save'           # never stops a game it no longer drives


def test_policy_gone_with_unreadable_presence_fails_safe(world):
    # The human's mark has not landed (or Redis is down) when the policy disappears.
    def drop(retro):
        if world.clock.t > 1_000_010 and retro.session['scripted']:
            retro.session['scripted'] = []; world.redis.fail = True
    world.retro.on_tick = drop
    async def reg(): return ('idle', 'idle', None)
    world.deps.regulation = reg
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'policy_ended_presence_unknown' and out.ended.human_may_be_in_control
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert 'stop' not in ops and 'save' not in ops


def test_human_action_without_takeover_releases_the_port_but_keeps_their_game(world):
    # e.g. the human pressed Pause or Save: the relay marks a human, the policy still holds the port.
    def press(retro):
        if world.clock.t > 1_000_005: world.redis.kv[HUMAN_AT_KEY] = str(world.clock.t)
    world.retro.on_tick = press
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'human_present'
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert ops.count('scripted') == 2 and 'stop' not in ops and 'save' not in ops   # released, nothing else


def test_retro_transport_errors_retry_then_close_out(world):
    world.retro.on_tick = lambda r: setattr(r, 'fail_gets', 10) if world.clock.t > 1_000_003 and not r.fail_gets else None
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'retro_unreachable'
    assert journal(world)[0]['event'] == 'ended' and LOCK_KEY not in world.redis.kv


def test_cancellation_still_releases_the_port_and_journals(world):
    async def go():
        task = asyncio.create_task(L.run_leisure_session(config(), deps=world.deps))
        for _ in range(200):
            await asyncio.sleep(0)
            if world.retro.goals: break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(go())
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert ops[-3:] == ['scripted', 'save', 'stop'] and journal(world)[0]['reason'] == 'cancelled'
    assert LOCK_KEY not in world.redis.kv


def test_stale_decision_refusal_is_play_not_failure(world):
    world.retro.goal_status = (409, {'detail': 'stale_decision'})
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=60), deps=world.deps))
    assert out.ended.end_reason == 'session_cap' and out.ended.planner_rejections == 0
    assert any(r['event'] == 'goal_stale' for r in journal(world))


def test_daily_cap_is_enforced_every_poll(world):
    import json
    world.redis.kv[LEDGER_KEY] = json.dumps([dict(leisure_id='o', started_at=world.clock.t - 50000, ended_at=1,
                                                  seconds=5400 - 10)])
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_MIN_GAP_SEC=0), deps=world.deps))
    assert out.ended.end_reason == 'daily_cap' and out.ended.duration_sec <= 12


def test_heat_appearing_mid_session_ends_it_at_the_30s_recheck(world):
    def heat(retro):
        if world.clock.t > 1_000_000 + 10: world.reg.value = ('strained', 'strained', 'cabinet_hot')
    world.retro.on_tick = heat
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'cabinet_hot' and 25 <= world.clock.t - 1_000_000 <= 35
    assert journal(world)[0]['event'] == 'ended' and journal(world)[0]['reason'] == 'cabinet_hot'


def test_three_consecutive_sheds_end_the_session_and_post_no_goal(world):
    # Short shed windows: three sheds land before Retro's 60 s no-goal drop.
    world.plan_error = P.PlannerShed('gpu_pool_unavailable', reason='shed:cabinet_hot', retry_after_sec=15.0)
    seen = []
    orig = world.deps.store.write_status
    async def spy(status): seen.append(status); await orig(status)
    world.deps.store.write_status = spy
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'shed_x3' and out.ended.sheds == 3 and world.retro.goals == []
    waiting = [s for s in seen if s['state'] == 'waiting']
    assert waiting and waiting[0]['waiting'] == {'reason': 'shed:cabinet_hot', 'retry_after_sec': 15.0}
    sheds = [r for r in journal(world) if r['event'] == 'planner_shed']
    assert len(sheds) == 3 and sheds[0]['reason'] == 'shed:cabinet_hot'
    assert len(world.plans) == 3                              # one probe per retry window, no hammering
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert ops[-2:] == ['scripted', 'stop'] and 'save' not in ops   # no goal played: no save


def test_long_shed_lets_retro_drop_the_policy_and_the_orphan_game_is_closed(world):
    # The shared backoff waits 30 s, then 60 s: Retro drops the policy at 60 s with no goal.
    world.plan_error = P.PlannerShed('gpu_pool_unavailable', reason='shed:cabinet_hot', retry_after_sec=30.0)
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'shed_wait_policy_lost' and world.retro.goals == []
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert ops[-1] == 'stop' and 'save' not in ops and ops.count('scripted') == 1   # orphan closed; no goal: no save
    assert world.retro.session['state'] == 'stopped'


def test_non_200_status_is_a_transport_problem_not_a_finished_game(world):
    world.retro.on_tick = lambda r: setattr(r, 'get_status', (503, {'detail': 'retro_unavailable'})) \
        if world.clock.t > 1_000_003 else None
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'retro_unreachable:503'
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert ops[-2:] == ['scripted', 'stop']                    # still releases the port
    # Status unreadable: control cannot be confirmed, so no save (a frozen screen must never be
    # the newest save, #3774).
    assert 'save' not in ops
    assert out.ended.end_save_error == 'skipped:not_controllable'


def test_cancellation_during_start_still_closes_out(world):
    async def go():
        world.retro.control_gate = asyncio.Event()
        task = asyncio.create_task(L.run_leisure_session(config(), deps=world.deps))
        for _ in range(50):
            await asyncio.sleep(0)
        task.cancel()
        world.retro.control_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(go())
    assert journal(world)[0]['reason'] == 'cancelled' and LOCK_KEY not in world.redis.kv
    assert world.retro.session['state'] == 'stopped'           # the game it started is closed


def test_invalid_planner_answers_never_become_goals(world):
    world.plan_error = P.PlannerRejected('planner_invalid_goal')
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'planner_failed_x3' and world.retro.goals == []
    assert out.ended.planner_rejections == 3


def test_unknown_observation_waits_without_counting_as_failure(world):
    world.plan_error = P.PlannerRejected('observation_unknown')
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=60), deps=world.deps))
    assert out.ended.end_reason == 'session_cap' and out.ended.planner_rejections == 0 and world.retro.goals == []


def test_one_session_per_process(world):
    L._running_here = True
    try:
        out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    finally:
        L._running_here = False
    assert out.refusal == 'leisure_already_running'



def test_session_end_carries_retro_atlas_record_and_none_for_absent(world):
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=60), deps=world.deps))
    e = out.ended
    assert e.rooms_new == 2 and e.deaths == 0 and e.controller_frames is None   # absent stays None
    assert e.human_may_be_in_control is False and e.as_dict()['rooms_new'] == 2


def test_human_frames_in_the_record_mark_the_session_and_spare_the_game(world):
    world.retro.atlas_record = dict(rooms_new=1, deaths=0,
                                    frames_by_controller=dict(human=40, script=0, leisure=3000, none=0))
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=60), deps=world.deps))
    assert out.ended.human_may_be_in_control is True and out.ended.controller_frames['human'] == 40
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert 'stop' not in ops and 'save' not in ops



def test_a_five_second_retro_outage_still_gives_up_after_about_five_seconds(world):
    # Review 2026-10-24: at the 0.25 s play poll, 5 failures would give up on Retro in ~1.25 s.
    began = {}
    def outage(r):
        if world.clock.t > 1_000_003 and 'at' not in began:
            began['at'] = world.clock.t; r.fail_gets = 10
    world.retro.on_tick = outage
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'retro_unreachable'
    assert world.clock.t - began['at'] >= (L.MAX_TRANSPORT_FAILURES - 1) * L.FAILURE_POLL_SEC


# --- regressions: live 2026-10-23..11-05 ---------------------------------------------------------

def test_a_snapshot_older_than_the_grant_is_not_a_lost_policy(world, monkeypatch):
    """Live: all 4 leisure runs ended policy_ended_by_retro 60-90 ms after the grant, with 0
    decisions, while Retro kept the policy 60 s more. The first poll read a snapshot from
    before the grant (Retro refreshes it about every 0.1 s)."""
    monkeypatch.setattr(L, 'POLL_SEC', 1.0)
    world.retro.lag_after_grant = 1
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=60), deps=world.deps))
    assert out.ended.end_reason == 'session_cap'
    assert out.ended.decisions_planned >= 1 and world.retro.goals


def test_a_policy_that_stays_missing_still_ends_after_the_grace(world):
    world.retro.lag_after_grant = 10 ** 6   # the policy never shows up
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'policy_ended_by_retro'
    assert L.POLICY_GONE_GRACE_SEC <= world.clock.t - 1_000_000 <= L.POLICY_GONE_GRACE_SEC + 2 * L.POLL_SEC


def test_a_human_during_the_grace_still_preempts_at_once(world):
    world.retro.lag_after_grant = 10 ** 6
    began = world.clock.t
    def human_acts(retro):   # lands on the first poll after the grant, inside the grace
        if retro.session['scripted'] and HUMAN_AT_KEY not in world.redis.kv:
            world.redis.kv[HUMAN_AT_KEY] = str(world.clock.t)
    world.retro.on_tick = human_acts
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'human_preempted'
    assert world.clock.t - began < L.POLICY_GONE_GRACE_SEC


def test_a_policy_seen_again_restarts_the_grace(world):
    # missing 1.5 s, seen once, missing again: no 2 s run of absence until well after 3 s.
    seen = {'n': 0}
    def flicker(retro):
        seen['n'] += 1
        if seen['n'] == 7:        # the 7th status GET shows the policy once
            retro.status_lag = 0
        elif seen['n'] == 8:
            retro.status_lag = 10 ** 6
    world.retro.lag_after_grant = 10 ** 6
    world.retro.on_tick = flicker
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'policy_ended_by_retro'
    assert world.clock.t - 1_000_000 >= 1.5 + L.POLICY_GONE_GRACE_SEC


ORPHAN_SID = 'o' * 36


def orphan_world(world, frames=None, ledger_end=1.0, state='paused', scripted=(), in_ledger=True,
                 end_reason='policy_ended_by_retro', mode='policy_gone', decisions=0, started_ago=6 * 86400):
    import json
    frames = dict(human=0, script=0, leisure=3610, none=6) if frames is None else frames
    record = dict(rooms_new=0, deaths=0)
    if frames != 'absent':
        record['frames_by_controller'] = frames
    world.retro.session = dict(session_id=ORPHAN_SID, generation='h' * 36, state=state, game_id='the-legend-of-zelda',
                               scripted=list(scripted), frame=3616,
                               zelda=dict(atlas=dict(lineage_id='lin-9', session=record), observation=dict(PLAYING)))
    row = dict(leisure_id='old', session_id=ORPHAN_SID if in_ledger else 'x' * 36,
               started_at=world.clock.t - started_ago, ended_at=ledger_end, seconds=1.0)
    if end_reason is not None:
        row.update(end_reason=end_reason, mode=mode, decisions=decisions)
    rows = [row]
    world.redis.kv[LEDGER_KEY] = json.dumps(rows)


def test_orions_own_paused_leftover_is_stopped_and_play_starts(world, monkeypatch):
    """Live 10-30..11-05: the leisure run of 10-30 02:10 left its game paused (no_controller,
    frames leisure=3610 human=0). That paused game refused every later start as
    retro_session_active for 6 days."""
    monkeypatch.setattr(L, 'POLL_SEC', 1.0)
    orphan_world(world)
    assert asyncio.run(L.should_start(config(), deps=world.deps)) is None
    assert not any(m == 'POST' for m, _, _ in world.retro.calls)   # should_start only reads
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=60), act_id='act-o',
                                            deps=world.deps))
    posts = [p for m, p, _ in world.retro.calls if m == 'POST']
    assert posts[:2] == [f'sessions/{ORPHAN_SID}/stop', 'sessions']
    assert out.started and out.ended.session_id == 's' * 36 and out.ended.decisions_planned >= 1
    row = [r for r in journal(world) if r['event'] == 'orphan_stopped'][0]
    assert row['orphan_session_id'] == ORPHAN_SID and row['act_id'] == 'act-o'
    assert row['frames_by_controller']['human'] == 0
    assert row['save_error'] == 'skipped:no_goal_played' and f'sessions/{ORPHAN_SID}/save' not in posts


def test_an_orphan_whose_run_played_goals_is_saved_before_the_stop(world, monkeypatch):
    monkeypatch.setattr(L, 'POLL_SEC', 1.0)   # keep the 200-row journal from trimming the row
    orphan_world(world, end_reason='shed_wait_policy_lost', decisions=4)
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=60), deps=world.deps))
    posts = [p for m, p, _ in world.retro.calls if m == 'POST']
    assert posts[:3] == [f'sessions/{ORPHAN_SID}/save', f'sessions/{ORPHAN_SID}/stop', 'sessions']
    row = [r for r in journal(world) if r['event'] == 'orphan_stopped'][0]
    assert row['save_id'] == 'f' * 32 and out.started


def test_a_runner_killed_mid_run_leaves_an_orphan_once_its_lock_is_gone(world):
    # Hub restart mid-run: the row never closed. Past the lock TTL with no lock held: an orphan.
    orphan_world(world, ledger_end=None, end_reason=None, started_ago=1800 + 301)
    cfg = config(RETRO_LEISURE_MIN_GAP_SEC=0)
    assert asyncio.run(L.should_start(cfg, deps=world.deps)) is None
    world.redis.kv[LOCK_KEY] = 'someone'        # a live runner holds the lock
    assert asyncio.run(L.should_start(cfg, deps=world.deps)) == 'retro_session_active'


def test_ledger_rows_record_how_the_run_ended(world):
    import json
    asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=60), deps=world.deps))
    row = json.loads(world.redis.kv[LEDGER_KEY])[-1]
    assert row['end_reason'] == 'session_cap' and row['mode'] == 'normal' and row['decisions'] >= 1


@pytest.mark.parametrize('kw', [
    dict(frames=dict(human=40, script=0, leisure=3000, none=0)),   # a human played it
    dict(frames=dict(human=0, script=900, leisure=3000, none=0)),  # a browser co-play handoff
    dict(frames='absent'),                                         # Retro gave no counts
    dict(frames=dict(human=0, script=0, leisure=0, none=10)),      # Orion never drove it
    dict(ledger_end=None, end_reason=None, started_ago=600),       # open row, inside the lock TTL
    dict(end_reason='human_present', mode='release'),              # Juniper paused it (no lease)
    dict(end_reason='policy_ended_by_retro', mode='release'),
    dict(end_reason=None),                                         # an older row: no end recorded
    dict(in_ledger=False),                                         # not a leisure game
    dict(state='running'),
    dict(scripted=[dict(port=0, epoch=2)]),
])
def test_anything_short_of_a_clear_orphan_still_refuses_and_touches_nothing(world, kw):
    orphan_world(world, **kw)
    assert asyncio.run(L.should_start(config(), deps=world.deps)) == 'retro_session_active'
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.refusal == 'retro_session_active'
    assert not any(m == 'POST' for m, _, _ in world.retro.calls)


def test_orphan_gate_still_yields_to_a_human_nearby(world):
    orphan_world(world)
    world.redis.kv[BROWSER_PREFIX + 'x'] = '1'
    assert asyncio.run(L.should_start(config(), deps=world.deps)) == 'browser_connected'
    del world.redis.kv[BROWSER_PREFIX + 'x']
    world.redis.kv[HUMAN_AT_KEY] = str(world.clock.t - 60)
    assert asyncio.run(L.should_start(config(), deps=world.deps)) == 'human_recent'


def test_orphan_that_changed_since_the_gate_is_not_stopped(world):
    orphan_world(world)
    def human_took_it(retro):   # between the gate read and the stop, a human resumed it
        if retro.session['session_id'] == ORPHAN_SID:
            retro.session['state'] = 'running'
    world.retro.on_tick = human_took_it
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.refusal == 'retro_session_active'
    assert f'sessions/{ORPHAN_SID}/stop' not in [p for m, p, _ in world.retro.calls if m == 'POST']


def test_presence_is_rechecked_just_before_an_orphan_is_stopped(world):
    orphan_world(world)
    def browser_opens(retro):
        world.redis.kv[BROWSER_PREFIX + 'late'] = '1'
    # The gate passes; then a browser connects before the runner reaches the stop.
    orig = world.deps.store.acquire_lock
    async def lock_then_browser(owner, ttl):
        ok = await orig(owner, ttl); browser_opens(None); return ok
    world.deps.store.acquire_lock = lock_then_browser
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.refusal == 'browser_connected'
    assert f'sessions/{ORPHAN_SID}/stop' not in [p for m, p, _ in world.retro.calls if m == 'POST']


def test_an_orphan_stop_that_fails_starts_nothing(world):
    import json
    orphan_world(world)
    real = world.retro.call
    async def stop_fails(method, path, body=None):
        if method == 'POST' and path.endswith('/stop'):
            world.retro.calls.append((method, path, body))
            return 503, {'detail': 'unavailable_or_busy'}
        return await real(method, path, body)
    world.deps.retro.call = stop_fails
    before = world.redis.kv[LEDGER_KEY]
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.started is False and out.refusal.startswith('orphan_stop_failed')
    assert 'sessions' not in [p for m, p, _ in world.retro.calls if m == 'POST']
    assert json.loads(world.redis.kv[LEDGER_KEY]) == json.loads(before)


def test_a_store_without_the_lock_read_fails_closed(world):
    # CI 2026-11-05: the self-start replay passes its own store with no lock_free().
    orphan_world(world, ledger_end=None, end_reason=None, started_ago=1800 + 301)
    async def broken(): raise AttributeError('lock_free')
    world.deps.store.lock_free = broken
    assert asyncio.run(L.should_start(config(RETRO_LEISURE_MIN_GAP_SEC=0), deps=world.deps)) == 'retro_session_active'


# --- a save that never reaches control (#3774) --------------------------------------------------

def test_a_frozen_save_gets_no_offer_ends_the_run_and_is_never_loaded_again(world):
    # Live 2026-11-16..23: save 6f1b49c6 was taken mid room-exit; Retro offered nothing for 8 runs.
    world.retro.saves = [dict(save_id='bad', compatible=True), dict(save_id='good', compatible=True)]
    world.retro.offer_decisions = False
    world.retro.observation = FROZEN
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'no_decision_offered'
    assert out.ended.loaded_save_id == 'bad' and out.ended.decisions_planned == 0
    assert world.clock.t - out.ended.started_at < 120                      # not a 30-minute stall
    row = next(r for r in journal(world) if r['event'] == 'no_decision_offered')
    assert row['save_marked_unplayable'] is True and row['observation']['mode'] == 'transition'
    ops = [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']
    assert 'save' not in ops                                               # the frozen state is not re-saved
    assert asyncio.run(world.deps.store.unplayable_saves()) == {'bad'}
    # The next run skips the marked save and loads the newest playable one.
    world.retro.offer_decisions = True; world.retro.observation = PLAYING; world.retro.session = None
    world.clock.t += 20000; L._running_here = False
    out2 = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=90), deps=world.deps))
    assert out2.ended.loaded_save_id == 'good' and out2.ended.decisions_planned > 0


def test_no_offer_with_link_controllable_does_not_blame_the_save(world):
    world.retro.saves = [dict(save_id='s1', compatible=True)]
    world.retro.offer_decisions = False                                    # a Retro fault, not the save
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'no_decision_offered'
    assert asyncio.run(world.deps.store.unplayable_saves()) == set()


def test_end_save_is_skipped_when_link_is_not_controllable(world):
    world.retro.saves = [dict(save_id='s1', compatible=True)]
    def freeze_near_cap(r):
        if world.clock.t - 1_000_000 > 80: r.session['zelda']['observation'] = dict(FROZEN)
    world.retro.on_tick = freeze_near_cap
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=90), deps=world.deps))
    assert out.ended.end_reason == 'session_cap' and out.ended.decisions_planned > 0
    assert out.ended.end_save_error == 'skipped:not_controllable' and out.ended.end_save_id is None
    assert 'save' not in [p.rsplit('/', 1)[-1] for m, p, _ in world.retro.calls if m == 'POST']


def test_end_save_waits_out_a_scroll_then_saves(world):
    world.retro.saves = [dict(save_id='s1', compatible=True)]
    state = dict(stop_at=None, seen=0)
    def scroll_after_stop(r):
        for m, p, b in r.calls[state['seen']:]:
            if state['stop_at'] is None and p.endswith('/scripted') and (b or {}).get('action') == 'stop':
                state['stop_at'] = world.clock.t
        state['seen'] = len(r.calls)
        scrolling = state['stop_at'] is not None and world.clock.t - state['stop_at'] < 1.0
        # Real Retro: controllable only in play or cave (observe.py), never mid-scroll.
        r.session['zelda']['observation'] = (dict(PLAYING, mode='scroll', link=dict(controllable=False))
                                             if scrolling else dict(PLAYING))
    world.retro.on_tick = scroll_after_stop
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=90), deps=world.deps))
    assert state['stop_at'] is not None                                    # the scroll really was waited out
    assert out.ended.end_reason == 'session_cap' and out.ended.end_save_id == 'f' * 32


def test_an_unreadable_game_ends_the_run_but_never_marks_the_save(world):
    # Retro cannot decode RAM (unsupported core/ROM): no offer for any save. Marking would walk the
    # whole lineage back one save per run.
    world.retro.saves = [dict(save_id='s1', compatible=True)]
    world.retro.offer_decisions = False
    world.retro.observation = dict(status='unknown', reason='ram_unavailable')
    out = asyncio.run(L.run_leisure_session(config(), deps=world.deps))
    assert out.ended.end_reason == 'no_decision_offered'
    assert asyncio.run(world.deps.store.unplayable_saves()) == set()


def test_a_save_in_a_cave_counts_as_controllable(world):
    # Link stands in a cave at the cap: Retro offers there, so the end save is kept.
    world.retro.saves = [dict(save_id='s1', compatible=True)]
    world.retro.observation = dict(PLAYING, mode='cave')
    out = asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=90), deps=world.deps))
    assert out.ended.end_reason == 'session_cap' and out.ended.end_save_id == 'f' * 32


def test_the_start_journal_counts_skipped_unplayable_saves(world):
    world.retro.saves = [dict(save_id='bad', compatible=True), dict(save_id='good', compatible=True)]
    asyncio.run(world.deps.store.mark_unplayable_save('bad'))
    asyncio.run(L.run_leisure_session(config(RETRO_LEISURE_SESSION_MAX_SEC=5), deps=world.deps))
    row = next(r for r in journal(world) if r['event'] == 'started')
    assert row['loaded_save_id'] == 'good' and row['unplayable_skipped'] == 1


def test_session_planner_leases_under_the_play_act(monkeypatch):
    # Issue #4740: the leisure play act was charged no GPU time or energy because its planner calls
    # never named it. The session's planner is bound to the act id; a session without an act is not.
    calls = []
    async def plan_zelda(config, *a, **k):
        calls.append(k); return {}
    monkeypatch.setattr(P, 'plan_zelda', plan_zelda)
    act = 'retro_self_start:0f8fad5b-d9cb-469f-a165-70867728950e'
    asyncio.run(L.planner_for(SimpleNamespace(), act)('d', None, [], menu=['m']))
    asyncio.run(L.planner_for(SimpleNamespace(), None)('d', None, []))
    assert calls == [{'lease_turn_id': act, 'menu': ['m']}, {}]
