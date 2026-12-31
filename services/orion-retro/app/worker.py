"""Only this spawned process loads the native core. Commands never call retro_run."""
import hashlib
from pathlib import Path
import queue
import time
from orion.retro.probe import CoreProbe
from .media import MediaProbe
from .control import Arbiter
from .evidence import Evidence
from .scripted import Scripted
from .observation import Observer, outcome
from .saves import SaveStore
from .zelda.observe import supported as zelda_supported, PROFILE as ZELDA_PROFILE
from .zelda.runtime import ZeldaRuntime


# The pause gate for a late frame loop. One late frame now means "a bad tenth of a
# second", not "the core is falling behind forever" (measured 2026-11-22: GoldenEye on
# the jttl RSP held ~59 fps, but one 43 s heavy stretch tripped the old 3-frame gate 59
# times — median 0.17 s between freezes). Keep stuttering through transients; hard-pause
# only when the loop stays late continuously for this many seconds.
DEADLINE_STALL_SECONDS = 2.0

# Bounded carryover for uneven internal framerates (measured 2026-12-26: Majora's Mask
# runs 20 Hz internally as one ~35 ms render frame + two ~4 ms display frames, and
# GoldenEye alternates ~30 ms + ~6 ms). Resetting `deadline = now` on every late frame
# made the cheap frames sleep away the spare budget (46 fps live even at 63+ fps core
# speed). Allowing up to 3 frames (~50 ms) of slip absorbs uneven bursts while still
# capping catch-up after a real stall.
DEADLINE_SLIP_FRAMES = 3

# A stall window hard-pauses only if play lost more than this share of wall time, i.e. ran
# below 45 fps on a 60 fps game. An uneven scene at 50-58 fps never fully catches up, so
# "still behind" alone would pause a playable game every 2 s. The window's largest single
# loss is left out, so one hitch in such a scene stays a `stutter`.
DEADLINE_LOST_SHARE = 0.25


class Battery:
    """Cartridge save memory for one game, kept in the save store across sessions.
    Loaded before the first frame; written when it changes (every 5 s) and at stop.
    A disk fault is recorded, never fatal: the game keeps running."""
    PERIOD = 5.0

    def __init__(self, core, store, game_id, record):
        self.core, self.store, self.game_id, self.record = core, store, game_id, record
        self.last = core.save_ram(); self.at = time.monotonic()
        if self.last is None: return
        # A file that exists but was not loaded must never be overwritten: writes stay off.
        try: stored = store.read_battery(game_id)
        except ValueError as exc:
            self.last = None; record('battery', action='load_failed', error=str(exc)); return
        if stored is not None:
            if len(stored) == len(self.last):
                core.load_save_ram(stored); self.last = stored
                record('battery', action='loaded', bytes=len(stored))
            else:
                self.last = None; record('battery', action='size_mismatch', bytes=len(stored))

    def flush(self, now=None, force=False):
        if self.last is None: return
        now = time.monotonic() if now is None else now
        if not force and now - self.at < self.PERIOD: return
        self.at = now
        data = self.core.save_ram()
        if data == self.last: return
        try: self.store.write_battery(self.game_id, data); self.last = data
        except ValueError as exc: self.record('battery', action='write_failed', error=str(exc))


def run(commands, urgent, replies, stop, settings, game, session, generation, media=None):
    core = evidence = battery = None
    state = 'starting'; frame = 0
    def send(row):
        replies.put_nowait(row)  # backpressure is fatal, never unbounded
    try:
        system = game.get('system', 'nes')
        core = (MediaProbe if media is not None else CoreProbe)(settings.core_for(system), game['path'],
                                                                **settings.core_host(system))
        evidence = Evidence(settings.artifacts, session, settings.session_bytes, settings.total_bytes)
        authority = Arbiter(game['ports'], system)
        def record(kind, **fields):
            evidence.write(dict(kind=kind, session_id=session, generation=generation, frame=frame, **fields))
        store = SaveStore(settings.saves, settings.save_max_per_game, settings.save_limit(system))
        if settings.battery(system):
            battery = Battery(core, store, game['game_id'], record)
        # Zelda (fingerprint-gated, cognition gate on) gets its reader, GoalV2 motor and
        # atlas. Every other game keeps the Nova v1 path unchanged.
        zelda = None
        if settings.cognition_enabled and zelda_supported(core.identity):
            lineage = None
            if game.get('save_id'):
                try: lineage = store.meta(game['game_id'], game['save_id'], core.identity).get('lineage_id')
                except ValueError: pass  # load() below refuses it with the real reason
            zelda = ZeldaRuntime(core, settings.saves, session, record, lineage)
        scripted = Scripted(authority, record, goals_factory=zelda.goals if zelda else None)
        observer = Observer(core)
        sources = sorted(Path(__file__).parent.rglob('*.py')) + [Path(__file__).parents[1]/'settings.py']
        runtime_sha = hashlib.sha256(b''.join(p.name.encode()+b'\0'+p.read_bytes() for p in sources)).hexdigest()
        record('start', game_id=game['game_id'], system=system, identity=core.identity, runtime_sha256=runtime_sha,
               game_profile=ZELDA_PROFILE if zelda else None)
        # played_frames survives save/load; frame stays this session's monotonic clock.
        played = dict(base=0, at=0)
        def load(save_id):
            meta, data = store.read(game['game_id'], save_id, core.identity)
            try: previous = core.snapshot()
            except RuntimeError: raise ValueError('save_serialize_failed')
            try: core.restore(data)
            except RuntimeError:
                core.restore(previous)  # a failed rollback stays fatal: core state is unknown
                raise ValueError('save_restore_failed')
            played.update(base=meta['played_frames'], at=frame)
            record('load', save_id=save_id, save_frame=meta['frame'], played_frames=meta['played_frames'])
            # A loaded save continues its own atlas lineage; a pre-atlas save loaded mid-session
            # starts a new one. Either way the atlas forgets the replaced game's last room.
            if zelda: zelda.on_load(meta.get('lineage_id'), initial=not started['done'])
            return meta
        started = dict(done=False)
        if game.get('save_id'): load(game['save_id'])
        started['done'] = True
        state = 'running'; paused_by = ''
        send(dict(kind='ready', identity=core.identity, runtime_sha256=runtime_sha, fps=core.av.timing.fps,
                  game_profile=ZELDA_PROFILE if zelda else None))
        period = 1 / core.av.timing.fps
        deadline = time.monotonic(); last_status = deadline; misses = 0; missed_since = 0.0; lost = biggest = 0.0; stuttered = False
        acquire_deadline = deadline+5
        pending = {}
        def not_running():
            # Say why play stopped, so a client can tell an operator Pause from a
            # lapsed lease or a dropped controller, which it may heal.
            return 'session_paused:'+paused_by if state == 'paused' else 'session_not_running'
        def reject_pending(reason, ports=None):
            for key in list(pending):
                if ports is None or key in ports:
                    send(dict(kind='reply', id=pending.pop(key), error=reason))
        while not stop.is_set():
            # Work per frame is bounded even when an ingress floods the pipe.
            for _ in range(16):
                try: cmd = urgent.get_nowait()
                except queue.Empty:
                    try: cmd = commands.get_nowait()
                    except queue.Empty: break
                request = cmd['id']; op = cmd['op']; data = cmd.get('data', {})
                try:
                    if op == 'input':
                        if state != 'running': raise ValueError(not_running())
                        if time.monotonic()-cmd['received_at'] >= .25: raise ValueError('expired_in_queue')
                        authority.submit(cmd['connection'], data, cmd['received_at'])
                        key = data['port']
                        if key in pending:
                            send(dict(kind='reply', id=pending[key], error='superseded'))
                        pending[key] = request
                        continue
                    if op == 'control':
                        if state != 'running': raise ValueError(not_running())
                        result = authority.control(cmd['connection'], **data, now=time.monotonic())
                        if data['port'] in pending:
                            send(dict(kind='reply', id=pending.pop(data['port']), error='lease_replaced'))
                        record('control', port=data['port'], action=data['action'], leisure=data.get('leisure', False),
                               preempted_leisure=result.get('preempted_leisure', False))
                        scripted.tick(time.monotonic())
                    elif op == 'scripted':
                        if state != 'running': raise ValueError(not_running())
                        port = data['port']
                        if data['action'] == 'start':
                            if data.get('cognition') and not settings.cognition_enabled:
                                raise ValueError('retro_cognition_disabled')
                            scripted.start(cmd['connection'], port, data['duration_seconds'],
                                           time.monotonic(), frame, data['expected_epoch'], data.get('cognition', False))
                            reject_pending('control_revoked', [port])
                        else:
                            active = scripted.active.get(port)
                            if active and active['grant']['epoch'] != data['expected_epoch']:
                                raise ValueError('stale_script_epoch')
                            if (active and cmd['connection'].startswith('leisure:')
                                    and active['sponsor'] != cmd['connection']):
                                raise ValueError('not_script_sponsor')
                            scripted.stop(port, 'operator_stop')
                        result = {'scripted': scripted.public()}
                    elif op == 'goal':
                        if state != 'running': raise ValueError(not_running())
                        result = scripted.goal(cmd['connection'], data, time.monotonic())
                    elif op == 'save':
                        if state not in ('running', 'paused'): raise ValueError(not_running())
                        try: snapshot = core.snapshot()
                        except RuntimeError: raise ValueError('save_serialize_failed')  # core state is untouched
                        meta = store.write(game['game_id'], core.identity, snapshot, frame=frame,
                                           played_frames=played['base']+frame-played['at'], session_id=session,
                                           lineage_id=zelda.lineage_id() if zelda else None)
                        if zelda and zelda.atlas: zelda.atlas.flush(force=True)
                        record('save', save_id=meta['save_id'], played_frames=meta['played_frames'], bytes=meta['bytes'])
                        result = {'saved': meta}
                    elif op == 'load':
                        if state not in ('running', 'paused'): raise ValueError(not_running())
                        # Scripted/goal observations describe the replaced game; stop them
                        # first, so a goal never drives (or is counted in) the loaded state.
                        scripted.cancel('load')
                        meta = load(data.get('save_id'))
                        deadline = time.monotonic()
                        misses = 0; stuttered = False
                        result = {'loaded': meta}
                    elif op in ('pause', 'resume', 'disconnect'):
                        if (op == 'resume' and data.get('expected_pause_reason') is not None
                                and state == 'paused' and paused_by != data['expected_pause_reason']):
                            raise ValueError(not_running())
                        if op == 'disconnect':
                            scripted.cancel('sponsor_disconnected', cmd['connection'])
                            released = authority.disconnect(cmd['connection'])
                            reject_pending('control_revoked', released)
                            if released and not authority.leases: state = 'paused'; paused_by = 'disconnect'
                        elif op == 'pause' and state == 'paused':
                            scripted.cancel('pause')
                            paused_by = 'pause'  # an explicit Pause makes an auto-pause stick
                        elif (op == 'pause' and state != 'paused') or (op == 'resume' and state != 'running'):
                            scripted.cancel(op)
                            authority.clear()
                            reject_pending('control_revoked')
                            state = 'paused' if op == 'pause' else 'running'; paused_by = op
                            if op == 'resume':
                                # Paused ports are already neutral; don't mistake their old
                                # release barrier for a fresh lease loss after resume.
                                authority.neutral.clear()
                                acquire_deadline = time.monotonic()+5
                            misses = 0; stuttered = False  # a deliberate pause/resume re-anchors the stall window
                        if state == 'paused': core.buttons = (0, 0)
                        record('transition', state=state, reason=op)
                        result = {'state': state}
                        deadline = time.monotonic()
                    else: raise ValueError('unknown_command')
                    send(dict(kind='reply', id=request, result=result))
                except ValueError as exc:
                    send(dict(kind='reply', id=request, error=str(exc)))
            if state == 'running':
                scripted.tick(time.monotonic())
                masks, applied, neutral = authority.frame(time.monotonic())
                analog = {'axes': authority.axes()} if authority.analog else {}
                for event in applied:
                    policy = scripted.active.get(event['port'])
                    goals = policy['goals'] if policy else None
                    if (goals and hasattr(goals, 'applied_start') and goals.accepted_current() and event['seq'] == policy['seq']
                            and policy['goal_attempt_id'] == goals.accepted['attempt_id']):
                        goals.applied_start(frame+1, observer.read())
                core.step(*masks, **analog); frame += 1
                # Port 0 is Zelda's only controller; Lane C derives the control share from this.
                if zelda: zelda.after_frame(frame, time.monotonic(), scripted.active, scripted.controller(0))
                for port, policy in scripted.active.items():
                    goals = policy['goals']
                    if not goals or hasattr(goals, 'observe_frame'): continue  # GoalV2 runs above
                    now = time.monotonic()
                    if goals.ready_for_observation(now):
                        observation = observer.read()
                        previous = goals.start_observation if goals.accepted_current() else {}
                        goal = goals.accepted['goal'] if goals.accepted_current() else 'wait'
                        verdict = outcome(previous or {}, observation, goal)
                        goals.offer(port, policy['grant']['epoch'], frame, observation, now, verdict)

                if media is not None: core.publish(media, frame)
                if neutral: record('neutral', ports=neutral)
                if not authority.leases and (neutral or time.monotonic() >= acquire_deadline):
                    state = 'paused'; paused_by = 'no_controller'
                    record('transition', state=state, reason='no_controller')
                rendered = time.monotonic()
                for event in applied:
                    scripted.annotate(event)
                    # Worker-side input latency, journal only: receipt by this service to the
                    # end of the frame that used it. The browser legs and the game's own lag
                    # are not in it. Script rows skip it: no controller, and most of the bytes.
                    age = {} if 'policy_id' in event else dict(input_age_ms=round(
                        (rendered-authority.leases[event['port']]['received'])*1000, 1))
                    record('applied', **event, **age)
                    if 'policy_id' in event:
                        send(dict(kind='applied', **event, frame=frame))
                    request = pending.pop(event['port'], None)
                    if request: send(dict(kind='reply', id=request, result=dict(event, frame=frame)))
                for port in list(pending):
                    if port not in authority.leases:
                        send(dict(kind='reply', id=pending.pop(port), error='expired_before_frame'))
                deadline += period
                now = time.monotonic()
                max_slip = DEADLINE_SLIP_FRAMES * period
                # Track a stall window from the first frame that overflows max_slip and
                # forces us to drop wall time. It ends when the loop catches back up to wall
                # time (now <= deadline), or after DEADLINE_STALL_SECONDS with little time
                # lost. Carryover inside max_slip is normal for uneven 20/30 Hz N64 frames,
                # while an uneven core that keeps losing time still trips stutter/overrun.
                dropped = now - deadline > max_slip
                if dropped:
                    if misses == 0: missed_since = now; lost = biggest = 0.0
                    else:
                        gone = now - max_slip - deadline
                        lost += gone; biggest = max(biggest, gone)
                    deadline = now - max_slip
                    misses += 1
                elif now <= deadline:
                    misses = 0; stuttered = False  # caught up to wall time
                if misses >= 3 and not stuttered:
                    # A hitch is visible stutter, not a lost session: log it once and keep
                    # the controller live. Only a sustained stall (below) may pause.
                    stuttered = True
                    record('stutter', late_frames=misses, late_seconds=round(now-missed_since, 3))
                stalled_for = now-missed_since if misses else 0.0
                judge = misses >= 3 and stalled_for >= DEADLINE_STALL_SECONDS
                if judge and lost-biggest <= DEADLINE_LOST_SHARE*stalled_for:
                    misses = 0; stuttered = False  # slow but playable: judge the next window afresh
                elif judge:
                    scripted.cancel('deadline_overrun')
                    state = 'paused'; paused_by = 'deadline_overrun'; authority.clear(); reject_pending('deadline_overrun')
                    core.buttons = (0, 0); misses = 0; stuttered = False
                    record('transition', state=state, reason='deadline_overrun')
                time.sleep(max(0, deadline-time.monotonic()))
            else:
                time.sleep(.01)
            now = time.monotonic()
            if battery: battery.flush(now)
            if now-last_status >= .1:
                frame_hash = core.refresh_frame_hash() if hasattr(core, 'refresh_frame_hash') else core.frame_hash
                send(dict(kind='status', state=state, frame=frame, video_frames=core.video_frames,
                          audio_samples=core.audio_samples, frame_hash=frame_hash,
                          scripted=scripted.public(), **({'zelda': zelda.status()} if zelda else {})))
                last_status = now
        scripted.cancel('worker_stop')
        if zelda: zelda.close()
        authority.clear(); core.buttons = (0, 0)
        reject_pending('stopped')
        record('transition', state='stopped', reason='operator_or_service_stop')
        if battery: battery.flush(force=True)  # clean stop only: a failed core's memory is not trusted
    except BaseException as exc:
        try: send(dict(kind='fatal', error=type(exc).__name__+': '+str(exc)[:200]))
        except queue.Full: pass
    finally:
        if core: core.close()
        if evidence: evidence.close()
