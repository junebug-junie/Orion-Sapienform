"""Deterministic worker command ordering without loading a native core."""
import queue
from types import SimpleNamespace
import pytest
from app import worker
from settings import Settings


def exercise(monkeypatch,tmp_path,scenario, *, crash=False, quota=268435456, initial=True, loops=20, tick=None, cognition=False, slow=None):
    commands=queue.Queue(); urgent=queue.Queue(); result=[]; steps=[]
    clock=SimpleNamespace(now=0., loops=0)
    class Stop:
        def is_set(self):return clock.loops>=loops
    def sleep(seconds):clock.now+=max(seconds,.001);clock.loops+=1
    monkeypatch.setattr(worker,'time',SimpleNamespace(monotonic=lambda:clock.now,sleep=sleep))
    class Core:
        identity={'test_only':True}; av=SimpleNamespace(timing=SimpleNamespace(fps=60))
        video_frames=0;audio_samples=0;frame_hash='fixture';buttons=(0,0)
        def __init__(self,*args):pass
        def step(self,*masks):
            if crash:raise RuntimeError('fixture_crash')
            steps.append(masks);self.video_frames+=1;self.audio_samples+=800
            if slow:clock.now+=slow(len(steps))  # a core slower than the frame clock
            if tick:tick(enqueue)
        def close(self):pass
    monkeypatch.setattr(worker,'CoreProbe',Core)
    def enqueue(op,rid,connection='',data=None):
        commands.put_nowait(dict(op=op,id=rid,connection=connection,data=data or {},received_at=clock.now))
    class Replies:
        def put_nowait(self,row):
            result.append(row);scenario(row,enqueue)
    if initial:
        enqueue('control','grant1','one',dict(port=0,action='acquire'))
        enqueue('control','grant2','two',dict(port=1,action='acquire'))
    worker.run(commands,urgent,Replies(),Stop(),Settings(artifacts=tmp_path,session_bytes=quota,cognition_enabled=cognition),
               {'path':tmp_path/'unused.nes','ports':[0,1],'game_id':'test'},'session','generation')
    return result,steps


def test_disconnect_does_not_reject_other_port_and_resume_is_idempotent(monkeypatch,tmp_path):
    def scenario(row,send):
        if row.get('id')=='grant2':
            grant=row['result']
            send('resume','duplicate-resume')
            send('input','p2','two',dict(port=1,lease=grant['lease'],epoch=grant['epoch'],seq=1,mask=128))
            send('disconnect','bye','one')
    rows,steps=exercise(monkeypatch,tmp_path,scenario)
    ack=next(r for r in rows if r.get('id')=='p2')
    assert ack['result']['mask']==128 and ack['result']['frame']>0
    assert (0,128) in steps
    assert not any(r['kind']=='fatal' for r in rows)


def test_malformed_token_does_not_kill_worker(monkeypatch,tmp_path):
    def scenario(row,send):
        if row.get('id')=='grant2':
            g=row['result'];data=dict(port=1,lease='é'*32,epoch=g['epoch'],seq=1,mask=128)
            send('input','bad','two',data)
            send('input','good','two',dict(data,lease=g['lease']))
    rows,_=exercise(monkeypatch,tmp_path,scenario)
    assert next(r for r in rows if r.get('id')=='bad')['error']=='invalid_or_expired_lease'
    assert 'result' in next(r for r in rows if r.get('id')=='good')
    assert not any(r['kind']=='fatal' for r in rows)


def test_native_exception_marks_worker_fatal(monkeypatch,tmp_path):
    rows,_=exercise(monkeypatch,tmp_path,lambda *args:None,crash=True)
    assert any(r['kind']=='fatal' and 'fixture_crash' in r['error'] for r in rows)


def test_evidence_failure_stops_before_actuation(monkeypatch,tmp_path):
    rows,steps=exercise(monkeypatch,tmp_path,lambda *args:None,quota=1)
    assert not steps
    assert any(r['kind']=='fatal' and 'evidence_quota' in r['error'] for r in rows)


def test_no_controller_pauses_after_bounded_start_grace(monkeypatch,tmp_path):
    rows,steps=exercise(monkeypatch,tmp_path,lambda *args:None,initial=False,loops=600)
    assert 290<=len(steps)<=302
    assert any(r['kind']=='status' and r['state']=='paused' for r in rows)


def test_pause_resume_allows_reacquisition_after_neutral_frame(monkeypatch,tmp_path):
    phase={'resumed':False}
    def scenario(row,send):
        rid=row.get('id')
        if rid=='grant2':
            g=row['result'];send('input','before','two',dict(port=1,lease=g['lease'],epoch=g['epoch'],seq=1,mask=128))
        elif rid=='before':send('pause','pause')
        elif rid=='pause':send('resume','resume')
        elif rid=='resume':phase['resumed']=True
        elif rid=='again':
            g=row['result'];send('input','after','two',dict(port=1,lease=g['lease'],epoch=g['epoch'],seq=1,mask=128))
    def tick(send):
        if phase['resumed']:
            phase['resumed']=False
            send('control','again','two',dict(port=1,action='acquire'))
    rows,_=exercise(monkeypatch,tmp_path,scenario,tick=tick)
    assert 'result' in next(r for r in rows if r.get('id')=='after')


def test_old_unleased_disconnect_cannot_cancel_resume_grace(monkeypatch,tmp_path):
    def scenario(row,send):
        if row['kind']=='ready':send('resume','resume')
        elif row.get('id')=='resume':send('disconnect','old-close','expired-connection')
        elif row.get('id')=='old-close':send('control','new-grant','new-connection',dict(port=0,action='acquire'))
    rows,_=exercise(monkeypatch,tmp_path,scenario,initial=False)
    assert next(r for r in rows if r.get('id')=='old-close')['result']['state']=='running'
    assert 'result' in next(r for r in rows if r.get('id')=='new-grant')


def test_paused_input_names_why_play_stopped(monkeypatch,tmp_path):
    # Live 2026-10-20: a lapsed lease answered 'session_not_running', the same as an
    # operator Pause, so the browser stopped healing and sat on that status.
    def scenario(row,send):
        if row.get('id')=='grant2':
            g=row['result'];send('disconnect','bye1','one');send('disconnect','bye2','two')
            send('input','late','two',dict(port=1,lease=g['lease'],epoch=g['epoch'],seq=1,mask=0))
            send('resume','again');send('pause','hold')
            send('input','held','two',dict(port=1,lease=g['lease'],epoch=g['epoch'],seq=2,mask=0))
    rows,_=exercise(monkeypatch,tmp_path,scenario)
    assert next(r for r in rows if r.get('id')=='late')['error']=='session_paused:disconnect'
    assert next(r for r in rows if r.get('id')=='held')['error']=='session_paused:pause'


def test_explicit_pause_on_an_auto_paused_game_sticks(monkeypatch,tmp_path):
    # Review 2026-10-20: Pause after a lapsed controller kept paused_by=disconnect, so a
    # browser would heal and resume a game the operator meant to hold.
    def scenario(row,send):
        if row.get('id')=='grant2':
            g=row['result'];send('disconnect','bye1','one');send('disconnect','bye2','two');send('pause','hold')
            send('input','late','two',dict(port=1,lease=g['lease'],epoch=g['epoch'],seq=1,mask=0))
    rows,_=exercise(monkeypatch,tmp_path,scenario)
    assert next(r for r in rows if r.get('id')=='late')['error']=='session_paused:pause'


def test_conditional_recovery_cannot_override_a_newer_operator_pause(monkeypatch, tmp_path):
    def scenario(row, send):
        if row.get('id') == 'grant2':
            send('disconnect', 'bye1', 'one'); send('disconnect', 'bye2', 'two')
            send('resume', 'auto', data={'expected_pause_reason': 'disconnect'})
            send('pause', 'explicit')
            send('resume', 'stale', data={'expected_pause_reason': 'disconnect'})
            send('resume', 'user')  # old clients / explicit Resume remain compatible
    rows, _ = exercise(monkeypatch, tmp_path, scenario)
    assert next(r for r in rows if r.get('id') == 'auto')['result']['state'] == 'running'
    assert next(r for r in rows if r.get('id') == 'stale')['error'] == 'session_paused:pause'
    assert next(r for r in rows if r.get('id') == 'user')['result']['state'] == 'running'


def test_scripted_actions_are_attributed_and_disconnect_stops_them(monkeypatch,tmp_path):
    def scenario(row,send):
        if row.get('id')=='grant2':
            send('scripted','script','one',dict(port=0,action='start',duration_seconds=5,expected_epoch=1))
            send('disconnect','other','two')
        elif row['kind']=='applied':
            send('disconnect','sponsor','one')
    rows,steps=exercise(monkeypatch,tmp_path,scenario)
    applied=[r for r in rows if r['kind']=='applied']
    assert applied and all(r['policy_id']=='scripted-right-jump-v1' for r in applied)
    assert any(m[0]==384 for m in steps)
    assert steps[-1]==(0,0)
    assert any(r['kind']=='status' and r['state']=='paused' and r['scripted']==[] for r in rows)


def test_pause_resume_does_not_restart_script(monkeypatch,tmp_path):
    def scenario(row,send):
        if row.get('id')=='grant2':
            send('scripted','script','one',dict(port=0,action='start',duration_seconds=5,expected_epoch=1))
        elif row['kind']=='applied':
            send('pause','hold')
        elif row.get('id')=='hold':
            send('resume','again')
    rows,steps=exercise(monkeypatch,tmp_path,scenario)
    after=next(i for i,r in enumerate(rows) if r.get('id')=='again')
    assert not any(r['kind']=='applied' for r in rows[after:])
    assert steps[-1]==(0,0)


def test_native_goal_ack_precedes_attributed_applied_input(monkeypatch, tmp_path):
    sent = set()
    def scenario(row, send):
        if row.get('id') == 'grant1':
            send('scripted', 'handoff', 'one', dict(port=0, action='start', duration_seconds=60,
                 expected_epoch=row['result']['epoch'], cognition=True))
        if row['kind'] == 'status' and row.get('scripted') and 'goal' not in sent:
            policy = row['scripted'][0]
            attempt = policy['cognition']['attempt']
            if attempt:
                sent.add('goal')
                send('goal', 'goal', 'one', dict(port=0, expected_epoch=policy['epoch'],
                     attempt_id=attempt['attempt_id'], goal='jump_right',
                     rationale='test fixture', planner_id='test'))
    rows, steps = exercise(monkeypatch, tmp_path, scenario, cognition=True, loops=50)
    ack = next(i for i, r in enumerate(rows) if r.get('id') == 'goal')
    assert 'result' in rows[ack]
    applied = [r for r in rows[ack+1:] if r['kind'] == 'applied' and r.get('goal_attempt_id')]
    assert applied and any(r['mask'] & 128 for r in applied)
    assert all(r['policy_id'] == 'goal-motor-v1' for r in applied)
    assert not any(r['kind'] == 'fatal' for r in rows)


def evidence_rows(tmp_path):
    # The pause gate logs to the session's evidence JSONL, not the reply stream.
    import json
    return [json.loads(line) for line in (tmp_path/'session.jsonl').read_text().splitlines()]


def test_stall_gate_is_seconds_not_frames():
    """The old gate paused at 3 late frames (50 ms). Live 2026-11-22: GoldenEye on the
    jttl RSP held ~59 fps but one 43 s heavy stretch tripped that gate 59 times —
    median 0.17 s between freezes. The pause must now require a sustained stall, far
    longer than any transient."""
    assert worker.DEADLINE_STALL_SECONDS >= 1.0


def test_transient_hitch_stutters_and_keeps_the_controller(monkeypatch, tmp_path):
    # A ~0.5 s heavy area (GoldenEye's Mission: Impossible stretches): the loop misses
    # many frames in a row but recovers. Old policy: hard pause at miss 3, controller
    # authority cleared, freeze-until-touched. New policy: one `stutter` evidence row,
    # session stays running, inputs stay live.
    rows, steps = exercise(monkeypatch, tmp_path, lambda *a: None, loops=60,
                           slow=lambda n: .05 if 5 <= n <= 14 else 0)
    log = evidence_rows(tmp_path)
    stutters = [r for r in log if r['kind'] == 'stutter']
    assert len(stutters) == 1 and stutters[0]['late_frames'] >= 3
    assert not any(r['kind'] == 'transition' and r.get('reason') == 'deadline_overrun' for r in log)
    assert not any(r['kind'] == 'status' and r['state'] == 'paused' for r in rows)


def test_sustained_stall_still_hard_pauses(monkeypatch, tmp_path):
    # A core that never catches up must still pause — the gate moved from 3 frames to
    # DEADLINE_STALL_SECONDS of continuous lateness, it did not go away. The player
    # keeps the lease alive with inputs (as the browser does), so `no_controller`
    # cannot preempt the stall check.
    held = {}
    seq = [0]
    ticks = [0]
    def scenario(row, send):
        if row.get('id') == 'grant2': held.update(row['result'])
    def tick(send):
        ticks[0] += 1
        if held and ticks[0] % 15 == 0:  # keep the lease alive like a browser does
            seq[0] += 1
            send('input', f'i{seq[0]}', 'two', dict(port=1, lease=held['lease'], epoch=held['epoch'], seq=seq[0], mask=0))
    rows, steps = exercise(monkeypatch, tmp_path, scenario, loops=120,
                           slow=lambda n: .05 if n >= 5 else 0, tick=tick)
    log = evidence_rows(tmp_path)
    pause = next(r for r in log if r['kind'] == 'transition' and r.get('reason') == 'deadline_overrun')
    assert any(r['kind'] == 'stutter' for r in log)
    # The old gate paused by frame ~7 here; this core runs degraded (~15 fps) but not
    # frozen, and only pauses after the lateness persists the full window.
    assert pause['frame'] >= 20


def test_uneven_n64_cadence_holds_60fps_without_stutter(monkeypatch, tmp_path):
    # Live 2026-12-26: Majora's Mask (20 Hz internal) executes 1 heavy ~38 ms frame +
    # 2 cheap ~4 ms frames (46 ms per 3 frames = faster than 60 fps average). Resetting
    # `deadline = now` on the heavy frame made the 2 cheap frames sleep away the spare
    # time, cutting live speed to ~46 fps. With DEADLINE_SLIP_FRAMES=3, 60 frames must
    # finish in ~1.0 s with zero stutters and zero deadline_overrun pauses.
    commands = queue.Queue(); urgent = queue.Queue(); replies = []
    clock = SimpleNamespace(now=0.0, loops=0)
    class Stop:
        def is_set(self): return clock.loops >= 60
    def sleep(seconds):
        clock.now += max(seconds, 0.0)
        clock.loops += 1
    monkeypatch.setattr(worker, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    class Core:
        identity = {'test_only': True}; av = SimpleNamespace(timing=SimpleNamespace(fps=60))
        video_frames = 0; audio_samples = 0; frame_hash = 'fixture'; buttons = (0, 0)
        def __init__(self, *args): pass
        def step(self, *masks):
            self.video_frames += 1; self.audio_samples += 800
            # 1 heavy 38 ms frame followed by 2 cheap 4 ms frames (46 ms / 3 frames)
            clock.now += 0.038 if (self.video_frames % 3 == 1) else 0.004
        def close(self): pass
    monkeypatch.setattr(worker, 'CoreProbe', Core)
    commands.put_nowait(dict(op='control', id='g1', connection='one', data=dict(port=0, action='acquire'), received_at=0.0))
    class Replies:
        def put_nowait(self, row): replies.append(row)
    worker.run(commands, urgent, Replies(), Stop(), Settings(artifacts=tmp_path),
               {'path': tmp_path/'unused.nes', 'ports': [0], 'game_id': 'test'}, 'session', 'generation')
    log = evidence_rows(tmp_path)
    assert not any(r['kind'] == 'stutter' for r in log)
    assert not any(r['kind'] == 'transition' and r.get('reason') == 'deadline_overrun' for r in log)
    # 60 frames at 60 fps = 1.00 s; the old pacer took ~1.43 s (~42 fps) on this cadence.
    assert 0.98 <= clock.now <= 1.05


def test_within_slip_jitter_does_not_false_stutter_or_overrun(monkeypatch, tmp_path):
    # Alternating 24 ms + 9.33 ms frames stay ~7 ms behind deadline on every heavy frame
    # while holding exact 60.0 fps over 3 seconds (180 frames). Must log zero stutters
    # and never trip DEADLINE_STALL_SECONDS.
    commands = queue.Queue(); urgent = queue.Queue()
    clock = SimpleNamespace(now=0.0, loops=0)
    class Stop:
        def is_set(self): return clock.loops >= 180
    def sleep(seconds):
        clock.now += max(seconds, 0.0)
        clock.loops += 1
    monkeypatch.setattr(worker, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    class Core:
        identity = {'test_only': True}; av = SimpleNamespace(timing=SimpleNamespace(fps=60))
        video_frames = 0; audio_samples = 0; frame_hash = 'fixture'; buttons = (0, 0)
        def __init__(self, *args): pass
        def step(self, *masks):
            self.video_frames += 1; self.audio_samples += 800
            # Keep a tiny 10 ms initial slip, then alternate 24 ms / 9.333 ms (mean = 16.667 ms)
            if self.video_frames == 1: clock.now += 0.027
            else: clock.now += 0.024 if (self.video_frames % 2 == 1) else (1/30 - 0.024)
        def close(self): pass
    monkeypatch.setattr(worker, 'CoreProbe', Core)
    held = {}
    def on_reply(row):
        if row.get('id') == 'g1': held.update(row['result'])
    class Replies:
        def put_nowait(self, row): on_reply(row)
    commands.put_nowait(dict(op='control', id='g1', connection='one', data=dict(port=0, action='acquire'), received_at=0.0))
    # Keep lease alive during 3 seconds of simulated play
    orig_step = Core.step
    seq = [0]
    def step_with_input(self, *masks):
        orig_step(self, *masks)
        if held and self.video_frames % 30 == 0:
            seq[0] += 1
            commands.put_nowait(dict(op='input', id=f'i{seq[0]}', connection='one',
                                     data=dict(port=0, lease=held['lease'], epoch=held['epoch'], seq=seq[0], mask=0),
                                     received_at=clock.now))
    Core.step = step_with_input
    worker.run(commands, urgent, Replies(), Stop(), Settings(artifacts=tmp_path),
               {'path': tmp_path/'unused.nes', 'ports': [0], 'game_id': 'test'}, 'session', 'generation')
    log = evidence_rows(tmp_path)
    assert not any(r['kind'] == 'stutter' for r in log)
    assert not any(r['kind'] == 'transition' and r.get('reason') == 'deadline_overrun' for r in log)
    assert 2.98 <= clock.now <= 3.05


def test_real_stall_still_caps_catchup_burst_to_slip_window(monkeypatch, tmp_path):
    # A 0.5 s stall (30 frames worth of delay) must NOT run 30 unpaced catch-up frames
    # afterward; deadline stays clamped within DEADLINE_SLIP_FRAMES of now.
    commands = queue.Queue(); urgent = queue.Queue(); slept = []
    clock = SimpleNamespace(now=0.0, loops=0)
    class Stop:
        def is_set(self): return clock.loops >= 20
    def sleep(seconds):
        slept.append(seconds)
        clock.now += max(seconds, 0.0)
        clock.loops += 1
    monkeypatch.setattr(worker, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    class Core:
        identity = {'test_only': True}; av = SimpleNamespace(timing=SimpleNamespace(fps=60))
        video_frames = 0; audio_samples = 0; frame_hash = 'fixture'; buttons = (0, 0)
        def __init__(self, *args): pass
        def step(self, *masks):
            self.video_frames += 1; self.audio_samples += 800
            if self.video_frames == 3: clock.now += 0.500  # big single-frame stall
            else: clock.now += 0.001
        def close(self): pass
    monkeypatch.setattr(worker, 'CoreProbe', Core)
    commands.put_nowait(dict(op='control', id='g1', connection='one', data=dict(port=0, action='acquire'), received_at=0.0))
    class Replies:
        def put_nowait(self, row): pass
    worker.run(commands, urgent, Replies(), Stop(), Settings(artifacts=tmp_path),
               {'path': tmp_path/'unused.nes', 'ports': [0], 'game_id': 'test'}, 'session', 'generation')
    # Frame 3 stalled (sleep=0), then at most DEADLINE_SLIP_FRAMES catch-up frames have sleep==0
    # before pacing resumes sleeping again.
    zero_after_stall = 0
    for s in slept[2:]:
        if s == 0: zero_after_stall += 1
        else: break
    assert 1 <= zero_after_stall <= worker.DEADLINE_SLIP_FRAMES + 1


def test_degraded_uneven_n64_cadence_still_stutters_and_overruns(monkeypatch, tmp_path):
    # Review regression: alternating 50 ms heavy + 5 ms cheap frames (~36 fps average)
    # must NOT reset `misses` on the cheap frame while remaining behind wall time; it
    # must still log `stutter` and hard-pause after DEADLINE_STALL_SECONDS.
    held = {}
    seq = [0]
    ticks = [0]
    def scenario(row, send):
        if row.get('id') == 'grant2': held.update(row['result'])
    def tick(send):
        ticks[0] += 1
        if held and ticks[0] % 15 == 0:
            seq[0] += 1
            send('input', f'i{seq[0]}', 'two', dict(port=1, lease=held['lease'], epoch=held['epoch'], seq=seq[0], mask=0))
    rows, _ = exercise(monkeypatch, tmp_path, scenario, loops=200,
                       slow=lambda n: 0.050 if (n >= 5 and n % 2 == 1) else (0.005 if n >= 5 else 0),
                       tick=tick)
    log = evidence_rows(tmp_path)
    assert any(r['kind'] == 'stutter' for r in log)
    assert any(r['kind'] == 'transition' and r.get('reason') == 'deadline_overrun' for r in log)


def test_slip_window_does_not_queue_input_behind_late_frames(monkeypatch, tmp_path):
    # Orion's review question: does up to 50 ms of slip add controller latency? The loop
    # reads input right before each frame, so running behind skips the sleep and adds no
    # queue. Majora's cadence (38 + 4 + 4 ms) by hand: the worst press lands at the start
    # of the last cheap frame and waits 4 (rest of it) + 4 (sleep) + 38 (its own frame) =
    # 46 ms. The old pacer slept 12.7 ms there, so its worst case was 54.7 ms.
    commands = queue.Queue(); held = {}; seq = [0]
    clock = SimpleNamespace(now=0.0, loops=0)
    class Stop:
        def is_set(self): return clock.loops >= 120
    def press():
        if not held: return
        seq[0] += 1
        commands.put_nowait(dict(op='input', id=f'i{seq[0]}', connection='one', received_at=clock.now,
                                 data=dict(port=0, lease=held['lease'], epoch=held['epoch'], seq=seq[0], mask=0)))
    def sleep(seconds):
        clock.now += max(seconds, 0.0); clock.loops += 1
    monkeypatch.setattr(worker, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    class Core:
        identity = {'test_only': True}; av = SimpleNamespace(timing=SimpleNamespace(fps=60))
        video_frames = 0; audio_samples = 0; frame_hash = 'fixture'; buttons = (0, 0)
        def __init__(self, *args): pass
        def step(self, *masks):
            press()  # just after this frame read its input: the longest possible wait
            self.video_frames += 1
            clock.now += 0.038 if self.video_frames % 3 == 1 else 0.004
        def close(self): pass
    monkeypatch.setattr(worker, 'CoreProbe', Core)
    replies = []
    class Replies:
        def put_nowait(self, row):
            replies.append(row)
            if row.get('id') == 'g1': held.update(row['result'])
    commands.put_nowait(dict(op='control', id='g1', connection='one', data=dict(port=0, action='acquire'), received_at=0.0))
    worker.run(commands, queue.Queue(), Replies(), Stop(), Settings(artifacts=tmp_path),
               {'path': tmp_path/'unused.nes', 'ports': [0], 'game_id': 'test'}, 'session', 'generation')
    ages = [r['input_age_ms'] for r in evidence_rows(tmp_path) if r['kind'] == 'applied']
    assert len(ages) > 100
    assert max(ages) == 46.0
    # Journal only: the reply the browser sees keeps its shape.
    assert not any('input_age_ms' in (r.get('result') or {}) for r in replies)


def test_input_age_counts_from_the_oldest_waiting_input():
    from app.control import Arbiter
    authority = Arbiter([0]); grant = authority.control('one', 0, 'acquire', 0.0); authority.frame(0.0)
    def submit(seq, now): authority.submit('one', dict(grant, seq=seq, mask=0), now)
    submit(1, 1.0); submit(2, 1.01)  # both wait for the same frame
    assert authority.leases[0]['received'] == 1.0
    authority.frame(1.02); submit(3, 1.03)
    assert authority.leases[0]['received'] == 1.03


def play_cadence(monkeypatch, tmp_path, frame_seconds, loops):
    """Run the worker with a held controller; frame_seconds(n) is the cost of frame n (from 1)."""
    held = {}; seq = [0]; ticks = [0]
    def scenario(row, send):
        if row.get('id') == 'grant2': held.update(row['result'])
    def tick(send):
        ticks[0] += 1
        if held and ticks[0] % 15 == 0:
            seq[0] += 1
            send('input', f'i{seq[0]}', 'two', dict(port=1, lease=held['lease'], epoch=held['epoch'], seq=seq[0], mask=0))
    exercise(monkeypatch, tmp_path, scenario, loops=loops, slow=frame_seconds, tick=tick)
    log = evidence_rows(tmp_path)
    return log, [r for r in log if r['kind'] == 'transition' and r.get('reason') == 'deadline_overrun']


@pytest.mark.parametrize('cadence', [(.030, .0045), (.038, .008, .008), (.030, .008)])
def test_slow_but_playable_scene_never_hard_pauses(monkeypatch, tmp_path, cadence):
    # Review regression: 58, 55.6 and 52.6 fps scenes never catch up to wall time. Treating
    # that as a stall paused them about 2 s in; the pacer before the slip window did not.
    log, pauses = play_cadence(monkeypatch, tmp_path, lambda n: cadence[(n-1) % len(cadence)], 900)
    assert not pauses
    assert any(r['kind'] == 'stutter' for r in log)  # still visible as slowness


def test_two_separate_hitches_do_not_pause_a_healthy_game(monkeypatch, tmp_path):
    # 16.66 ms frames leave no spare time to catch up, so the first hitch's window stayed open.
    log, pauses = play_cadence(monkeypatch, tmp_path, lambda n: .12 if n in (30, 400) else .01666, 900)
    assert not pauses


@pytest.mark.parametrize('at', range(330, 450, 10))
def test_one_hitch_in_a_slow_but_playable_scene_does_not_pause(monkeypatch, tmp_path, at):
    # Review regression: a 52.6 fps scene almost always has a window open, and one 0.5 s
    # hitch alone used up its 25% budget, wherever in the window it fell.
    log, pauses = play_cadence(monkeypatch, tmp_path, lambda n: .5 if n == at else (.030, .008)[n % 2], 700)
    assert not pauses


@pytest.mark.parametrize('seconds', [1.0, 2.5])
def test_near_frozen_core_still_pauses(monkeypatch, tmp_path, seconds):
    # The lease would lapse first at this speed, so renew it on every frame.
    import app.control
    monkeypatch.setattr(app.control, 'LEASE_TTL', 60.0)
    log, pauses = play_cadence(monkeypatch, tmp_path, lambda n: seconds, 20)
    assert pauses and pauses[0]['frame'] <= 4


def test_heavy_stall_after_long_mild_slowness_still_pauses(monkeypatch, tmp_path):
    # Minutes of mild slowness must not average away a later real stall: 20 fps from frame 600.
    log, pauses = play_cadence(monkeypatch, tmp_path,
                               lambda n: .05 if n >= 600 else (.030, .008)[n % 2], 800)
    assert pauses and 600 < pauses[0]['frame'] <= 600+4/.05


def test_streaming_worker_calls_refresh_frame_hash_on_status_ticks(monkeypatch, tmp_path):
    # Review regression: worker.run(..., media=...) must invoke refresh_frame_hash() when
    # emitting 10 Hz status rows so live status.json never stays stuck at frame_hash=None.
    commands = queue.Queue(); urgent = queue.Queue(); replies = []
    clock = SimpleNamespace(now=0.0, loops=0)
    class Stop:
        def is_set(self): return clock.loops >= 12
    def sleep(seconds):
        clock.now += max(seconds, 0.017)
        clock.loops += 1
    monkeypatch.setattr(worker, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    refreshes = [0]
    class FakeMediaProbe:
        identity = {'test_only': True}; av = SimpleNamespace(timing=SimpleNamespace(fps=60))
        video_frames = 0; audio_samples = 0; frame_hash = None; buttons = (0, 0)
        def __init__(self, *args, **kwargs): pass
        def step(self, *masks, **kw):
            self.video_frames += 1; self.audio_samples += 800
            self.frame_hash = None  # simulates deferred hashing during retro_run
        def publish(self, slot, frame): pass
        def refresh_frame_hash(self):
            refreshes[0] += 1
            self.frame_hash = f'hash-{self.video_frames}'
            return self.frame_hash
        def close(self): pass
    monkeypatch.setattr(worker, 'MediaProbe', FakeMediaProbe)
    commands.put_nowait(dict(op='control', id='g1', connection='one', data=dict(port=0, action='acquire'), received_at=0.0))
    class Replies:
        def put_nowait(self, row): replies.append(row)
    worker.run(commands, urgent, Replies(), Stop(), Settings(artifacts=tmp_path),
               {'path': tmp_path/'unused.nes', 'ports': [0], 'game_id': 'test'}, 'session', 'generation',
               media=object())
    statuses = [r for r in replies if r['kind'] == 'status']
    assert statuses and refreshes[0] >= 1
    assert all(s['frame_hash'] and s['frame_hash'].startswith('hash-') for s in statuses)
