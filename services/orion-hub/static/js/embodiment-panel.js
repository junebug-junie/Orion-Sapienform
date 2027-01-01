// Embodiment panel: one window to watch and steer Orion's car body.
// Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md ("Hub").
// Reads GET /api/embodiment/* (scripts/embodiment_panel_routes.py). Her buttons post to
// /api/embodiment/operator and /api/embodiment/roam.
// Rule for every number here: show how old it is, or say it is missing. Nothing is made up.
(function (root) {
  'use strict';
  const API = '/api/embodiment';
  const JSON_HEADERS = {'Content-Type': 'application/json', 'X-Requested-With': 'orion-hub'};
  const OVERVIEW_MS = 2000;
  const HISTORY_MS = 10000;
  const MAP_MS = 5000;
  const CAMERA_MS = 333; // about 3 frames a second
  const CAMERA_RETRY_MS = 2000; // while the camera is down, ask less often
  const OTHER_CAMERA_MS = 1500;
  const NAV_MS = 1000;
  const PILL_MS = 30000;
  const CHAT_SYNC_MS = 2000;
  const DOOR_MS = 3000;
  const CAR_MIC_END = ' Whether it also plays on the car speaker is the car\'s call: its answer says what it did.';
  const CAR_MIC_HERS = 'The car records for a few seconds and sends what it heard as your chat message. Orion\'s answer shows here and in the Hub chat.' + CAR_MIC_END;
  const CAR_MIC_AT_DOOR = 'The car records for a few seconds and sends what it heard as the words of whoever is set below. They and Orion\'s answer show under "At the car, this drive", not in the Hub chat.' + CAR_MIC_END;
  // A read that has not answered by now is given up, so reads never pile up on the browser's few
  // connections to the Hub and hold back a STOP. Her button presses have no such limit.
  const READ_TIMEOUT_MS = 8000;
  const CAMERA_TIMEOUT_MS = 5000;
  const TIMELINE_SPAN_MS = 60 * 60 * 1000; // the strip holds an hour; the view shows 15 minutes of it
  const TIMELINE_VIEW_MS = 15 * 60 * 1000;
  const CHAT_EVENT = 'orion-hub-chat-message';
  const SPEED_MAX = 255;
  const STALL_SPEEDS = [60, 90, 120, 150, 180, 210];
  const STALL_MS = 700;
  const TALK_SECONDS = 5;
  // How a message from this panel is marked, so a turn says where she was (SurfaceContextV1.surface).
  const SURFACE = 'hub_embodiment';
  const HEARD_EVENT = 'orion-hub-heard';
  const HEARD_NOTE_MS = 8000;

  const LEAVES = [
    ['pi', 'Pi (the car computer)'], ['uno', 'Uno (the motor board)'], ['serial', 'Link from Pi to Uno'],
    ['motor_driver', 'Motors'], ['camera', 'Camera'], ['audio', 'Mic and speaker'],
    ['battery', 'Battery'], ['e_stop', 'Stop button'],
  ];
  const LEAF_WORDS = {
    observed: 'working', unknown: 'not known', stale: 'old reading', unreachable: 'not reachable',
    expected_offline: 'off, as expected', inhibited: 'held off', not_fitted: 'not fitted',
  };
  const OWNER_WORDS = {
    none: 'Nobody. The motors are idle.', physical_rc: 'The remote', hub_lease: 'The Hub (Juniper)',
    orion_cortex: 'Orion', hardware_estop: 'The stop button',
  };
  const PHASE_WORDS = {
    idle: 'No roam is running', cruising: 'Driving where the floor is free', avoiding: 'Turning away from something close',
    escaping: 'Stuck: backing out and turning', holding: 'Roam is on, car stopped on purpose', ended: 'Roam ended',
  };
  const END_WORDS = {
    stopped_by_orion: 'Orion stopped it', stopped_by_juniper: 'Juniper stopped it', rc_takeover: 'the remote took over',
    window_closed: 'the window was closed', window_expired: 'the window ran out', time_up: 'its time was up',
    stuck: 'it got stuck too many times', camera_blind: 'the camera stopped giving frames',
    eyes_lost: 'the distance sensor stopped answering',
    bus_lost: 'the car lost the Hub, so it stopped itself', link_lost: 'the Pi lost the motor board',
    uno_session_changed: 'the motor board restarted', estop: 'the stop button was pressed', fault: 'a fault',
    runtime_restart: 'the car program restarted',
  };
  const PLANNER_WORDS = {
    no_frame: 'it got no camera frame', vision_down: 'the vision models did not answer',
    kev_down: 'Kev did not answer', stale_roam: 'the roam had already changed', chose: 'Kev chose',
    intent_changed: 'the intent changed while it was looking', frame_too_old: 'the camera frame was too old to steer by',
  };
  const OPTION_WORDS = {left: 'left', ahead: 'ahead', right: 'right', turn_around: 'turn around', hold: 'hold'};
  const JOG_KINDS = [
    ['forward', 'Forward'], ['back', 'Back'], ['spin_left', 'Spin left'], ['spin_right', 'Spin right'],
    ['arc_left', 'Arc left'], ['arc_right', 'Arc right'],
  ];
  const LABELS = [['moved', 'Moved'], ['not_moved', 'Did not move'], ['wheels_up', 'Wheels were up']];
  const CAMERAS = [
    ['car', 'Car (live)'], ['walkway', 'Walkway'], ['cam0', 'Office'], ['doorbell', 'Doorbell'], ['carbon', 'Laptop'],
  ];
  const MOVE_FILTERS = [['all', 'All'], ['orion', 'Orion'], ['juniper', 'Juniper'], ['remote', 'Remote'], ['roam', 'Roam']];
  const UNITS = [['_c', '°C'], ['_pct', '%'], ['_hpa', 'hPa'], ['_mm', 'mm'], ['_ohm', 'ohm'], ['_ut', 'µT'], ['_g', 'g'], ['_deg', '°'], ['_rpm', 'rpm'], ['_db', 'dB']];

  // ---------------------------------------------------------------- pure helpers

  function num(v) { return typeof v === 'number' && Number.isFinite(v); }

  // How long ago, in words. A missing age is said, never shown as 0.
  function ageWords(sec) {
    if (!num(sec)) return 'age missing';
    const s = Math.max(0, sec);
    if (s < 1.5) return 'just now';
    if (s < 90) return Math.round(s) + ' s ago';
    if (s < 5400) return Math.round(s / 60) + ' min ago';
    if (s < 172800) return Math.round(s / 3600) + ' h ago';
    return Math.round(s / 86400) + ' days ago';
  }

  // A length of time: "45 s", "12 min 05 s", "2 h 10 min".
  function spanWords(sec) {
    if (!num(sec)) return 'not known';
    const s = Math.max(0, Math.round(sec));
    if (s < 90) return s + ' s';
    if (s < 3600) return Math.floor(s / 60) + ' min ' + String(s % 60).padStart(2, '0') + ' s';
    return Math.floor(s / 3600) + ' h ' + String(Math.floor((s % 3600) / 60)).padStart(2, '0') + ' min';
  }

  function ageOf(iso, nowMs) {
    const t = Date.parse(iso);
    return Number.isFinite(t) ? Math.max(0, (nowMs - t) / 1000) : null;
  }

  // The link to the car, in words.
  function linkWords(car) {
    const status = car && car.status;
    if (status === 'live') return {tone: 'good', text: 'Car connected (heard ' + ageWords(car.age_s) + ')'};
    if (status === 'stale') return {tone: 'warn', text: 'Car quiet: last heard ' + ageWords(car.age_s)};
    if (status === 'unreachable') return {tone: 'bad', text: 'Car not reachable: last heard ' + ageWords(car.age_s)};
    if (status === 'never_published') return {tone: 'off', text: 'Car not heard from since the Hub started'};
    return {tone: 'bad', text: 'Car state not known'};
  }

  function ownerWords(car) {
    const state = car && car.state;
    if (!state) return 'not known';
    const words = OWNER_WORDS[state.command_owner] || String(state.command_owner || 'not known');
    return car.status === 'live' ? words : words + ' (as last heard)';
  }

  function leafWords(leaf, nowMs) {
    if (!leaf) return {tone: 'off', text: 'not reported'};
    const word = LEAF_WORDS[leaf.availability] || String(leaf.availability || 'not known');
    const tone = leaf.availability === 'observed' ? 'good'
      : (leaf.availability === 'not_fitted' || leaf.availability === 'expected_offline') ? 'off' : 'warn';
    const age = leaf.observed_at ? ageOf(leaf.observed_at, nowMs) : null;
    const parts = [word];
    if (leaf.availability !== 'not_fitted') parts.push(age === null ? 'age missing' : ageWords(age));
    if (leaf.reason && leaf.availability !== 'observed' && leaf.reason !== leaf.availability) parts.push(String(leaf.reason));
    return {tone, text: parts.join(' · ')};
  }

  function leaseWords(lease) {
    if (!lease) return {tone: 'off', text: 'Lease not known', live: false};
    if (lease.state === 'not_known') return {tone: 'off', text: 'Window not known: ' + lease.reason, live: false};
    if (lease.state === 'none') return {tone: 'off', text: 'No window open', live: false};
    const what = lease.kind === 'window' ? 'Window' : 'Session at the car';
    if (lease.status === 'ended') return {tone: 'off', text: what + ' ended (' + (lease.ended_reason || 'no reason given') + ')', live: false};
    const left = num(lease.seconds_left) ? spanWords(lease.seconds_left) + ' left' : 'time left not known';
    const old = lease.state === 'old' ? ' (as last heard)' : '';
    if (lease.status === 'pending_rc_proof') return {tone: 'warn', text: what + ' waiting for a stick move on the remote' + old, live: false};
    const cap = num(lease.speed_ceiling) ? ', top speed ' + lease.speed_ceiling : '';
    return {tone: lease.state === 'old' ? 'warn' : 'good', text: what + ' open: ' + left + cap + old, live: lease.state === 'ok'};
  }

  function roamRunning(roam) {
    const s = roam && roam.status;
    return Boolean(s && roam.state === 'live' && s.roam_id && s.phase !== 'idle' && s.phase !== 'ended');
  }

  function roamWords(roam, nowMs) {
    if (!roam || roam.state === 'never_heard') return {tone: 'off', text: 'Roam: nothing heard yet'};
    const s = roam.status || {};
    const heard = roam.state === 'live' ? '' : ' (last heard ' + ageWords(roam.age_s) + ')';
    if (s.phase === 'ended') return {tone: 'off', text: 'Roam ended: ' + (END_WORDS[s.ended_reason] || s.ended_reason) + heard};
    if (s.phase === 'idle' || !s.roam_id) return {tone: 'off', text: 'No roam is running' + heard};
    const forTime = s.started_at ? ' for ' + spanWords(ageOf(s.started_at, nowMs)) : '';
    const who = s.started_by ? ', started by ' + (s.started_by === 'orion' ? 'Orion' : 'Juniper') : '';
    return {tone: roam.state === 'live' ? 'good' : 'warn', text: (PHASE_WORDS[s.phase] || s.phase) + forTime + who + heard};
  }

  // The small pill on the Embodiment button. Empty when nothing is open or running.
  function pillText(overview) {
    if (!overview) return '';
    if (roamRunning(overview.roam)) return 'roaming';
    const lease = overview.lease || {};
    if (lease.state !== 'ok' || lease.status !== 'live') return '';
    if (lease.kind !== 'window') return 'session';
    return num(lease.seconds_left) ? 'window ' + Math.max(1, Math.round(lease.seconds_left / 60)) + ' min' : 'window';
  }

  // Nine free-floor bars, left to right. null when there is no reading: draw nothing, say so.
  function freeBars(free) {
    if (!Array.isArray(free) || free.length !== 9 || !free.every(num)) return null;
    return free.map((v) => {
      const share = Math.min(1, Math.max(0, v));
      return {pct: Math.round(share * 100), tone: share < 0.25 ? 'bad' : share < 0.5 ? 'warn' : 'good'};
    });
  }

  // Where the lean marker sits across the picture: 0 is hard left, 100 is hard right. null: no steer.
  function leanPct(bias) {
    return num(bias) ? Math.round(50 + Math.min(1, Math.max(-1, bias)) * 50) : null;
  }

  function leanWords(bias) {
    if (!num(bias)) return 'no steer';
    if (Math.abs(bias) < 0.1) return 'straight on';
    return (Math.abs(bias) > 0.6 ? 'hard ' : 'a little ') + (bias < 0 ? 'left' : 'right');
  }

  // One wheel as a bar: how full, and which way.
  function wheelBar(value, max) {
    if (!num(value)) return null;
    const top = num(max) && max > 0 ? max : SPEED_MAX;
    return {pct: Math.min(100, Math.round(Math.abs(value) / top * 100)), dir: value > 0 ? 'forward' : value < 0 ? 'back' : 'stopped'};
  }

  function clampSpeed(v) { return Math.min(SPEED_MAX, Math.max(1, Math.round(Number(v) || 0))); }

  // What each wheel is told for one kind of jog.
  function jogWheels(kind, speed) {
    const s = clampSpeed(speed);
    const half = Math.max(1, Math.round(s / 2));
    return {
      forward: {left: s, right: s}, back: {left: -s, right: -s},
      spin_left: {left: -s, right: s}, spin_right: {left: s, right: -s},
      arc_left: {left: half, right: s}, arc_right: {left: s, right: half},
    }[kind] || null;
  }

  function jogBody(step) {
    const wheels = jogWheels(step.kind, step.speed);
    if (!wheels) return null;
    return {op: 'jog', left: wheels.left, right: wheels.right, duration_ms: Math.min(5000, Math.max(100, Math.round(step.duration_ms)))};
  }

  function jogWords(step) {
    const name = (JOG_KINDS.find(([k]) => k === step.kind) || [null, step.kind])[1];
    return name + ' at ' + step.speed + ' for ' + (step.duration_ms / 1000) + ' s';
  }

  // The ready-made list: forward at rising speeds, to find the first one that moves the car.
  function stallList() {
    return STALL_SPEEDS.map((speed) => ({kind: 'forward', speed, duration_ms: STALL_MS}));
  }

  // Who is at the car on this drive, in words (car_door.py).
  const NOT_KEPT = 'What is said from now on is not stored. What was sent between Orion\'s services before you chose this stays in their message copy for about a day. If Orion is working on an answer right now, the records written before you chose this stay, and the step that is running can still leave its own. If Orion uses a tool, what the tool does stays.';
  function doorWords(door) {
    if (!door.live) return 'No drive is running. You can choose after you open a window.';
    let text;
    if (door.who === 'just_me') text = 'Orion answers as they do when you two are alone.';
    else if (door.who === 'unknown' && door.name) text = 'Somebody said out loud that they are ' + door.name + '. That opens nothing, and their words are not kept as yours. Choose Just me if you are there alone.';
    else if (door.who === 'unknown') text = 'Orion does not know who is there. They answer with nothing that is private to you.';
    else text = (door.said_out_loud ? 'Somebody said out loud that they are ' + door.name + '.' : 'You said ' + door.name + ' is there.') + ' Orion answers with nothing that is private to you.';
    return text + (door.keep ? '' : ' ' + NOT_KEPT);
  }
  function doorWho(line) {
    if (line.role === 'assistant') return 'Orion';
    if (line.who === 'unknown' && line.name) return 'Somebody who said they are ' + line.name;
    return line.name || (line.who === 'juniper' ? 'You' : 'Somebody');
  }

  // What the car answered, in words. No answer is not a failure.
  function resultWords(res) {
    if (!res) return {tone: 'warn', text: 'No result.'};
    if (res.error) return {tone: 'bad', text: res.error};
    if (!res.answered) return {tone: 'warn', text: res.message || 'No answer from the car. It may or may not have done it.'};
    if (res.accepted === false) return {tone: 'bad', text: 'The car said no: ' + (res.refuse_reason || 'no reason given')};
    if (res.ok === false) return {tone: 'bad', text: 'The car said no: ' + (res.reason || 'no reason given')};
    return {tone: 'good', text: 'The car took it.' + (res.reason ? ' ' + res.reason : '')};
  }

  // Run a list of jogs one by one. Each step waits for its own answer, then for the move to be over
  // and the gap to pass, so two jogs never overlap. opts: send, sleep, now, gapMs, stopped, onStart, onResult.
  async function runSequence(steps, opts) {
    const results = [];
    for (let i = 0; i < steps.length; i += 1) {
      if (opts.stopped && opts.stopped()) break;
      const step = steps[i];
      if (opts.onStart) opts.onStart(i, step);
      const began = opts.now();
      let res;
      try {
        res = await opts.send(step);
      } catch (err) {
        res = {error: 'Not sent: ' + (err && err.message ? err.message : String(err))};
      }
      results.push(res);
      if (opts.onResult) opts.onResult(i, step, res);
      if (res && res.error) break; // the Hub could not send: do not fire the rest blind
      const wait = step.duration_ms + opts.gapMs - (opts.now() - began);
      if (i < steps.length - 1) await opts.sleep(Math.max(opts.gapMs, wait));
    }
    return results;
  }

  // The line that stays up after a STOP until the car has said its motors are off. null: nothing to say.
  // local: what this page knows before the Hub's overview says it: 'sending', 'not_sent', 'unanswered' or null.
  function stopHoldWords(stop, local) {
    const s = stop || {state: 'none'};
    if (local === 'not_sent') return {tone: 'bad', text: 'STOP was not sent. The car may still be moving. Use the remote.'};
    if (local === 'sending') return {tone: 'bad', text: 'STOP is going out again and again until the car answers. The car may still be moving.'};
    if (local !== 'unanswered' && s.state === 'could_not_read') return {tone: 'warn', text: 'The Hub restarted and cannot read whether an earlier STOP is still open. Press STOP to be sure.'};
    if (local !== 'unanswered' && s.state === 'unanswered' && s.restored) return {tone: 'bad', text: 'A STOP from before the Hub restarted has no answer on record. The car may still be moving. Press STOP again.'};
    if (local === 'unanswered' || s.state === 'unanswered') return {tone: 'bad', text: 'The car has not answered STOP. It may still be moving. Use the remote.'};
    if (s.state !== 'taken') return null;
    if (s.power_after) return {tone: 'bad', text: 'The car took STOP but still reports motor power. Use the remote.'};
    // With no window open the car sends no status lines, so no later line can say zero.
    return num(s.taken_age_s) && s.taken_age_s > 60 ? null
      : {tone: 'warn', text: 'The car took STOP ' + ageWords(s.taken_age_s) + '. It has not reported its motors since. An old command dies within a second.'};
  }

  function labelBody(actionId, label) { return {op: 'label', action_id: actionId, label}; }

  function chooserWords(row) {
    if (!row.chooser) return 'not recorded';
    return {orion: 'Orion', juniper: 'Juniper', remote: 'Remote'}[row.chooser] || row.chooser;
  }

  function filterMoves(rows, filter) {
    if (!filter || filter === 'all') return rows.slice();
    if (filter === 'roam') return rows.filter((r) => r.kind === 'roam');
    return rows.filter((r) => r.chooser === filter);
  }

  function sawWords(row) {
    if (row.camera_saw_motion === true) return 'yes';
    if (row.camera_saw_motion === false) return 'no';
    const why = row.witness_reason ? [String(row.witness_reason).replace(/_/g, ' ')] : [];
    if (num(row.shift_px_total)) why.push(Math.round(row.shift_px_total) + ' px of shift in all');
    return 'no verdict' + (why.length ? ' (' + why.join(', ') + ')' : '');
  }

  function speedWords(row) {
    if (row.kind === 'roam') return num(row.speed_peak) ? 'up to ' + row.speed_peak : 'not recorded';
    const left = num(row.left) ? row.left : row.asked_left;
    const right = num(row.right) ? row.right : row.asked_right;
    if (!num(left) || !num(right)) return 'not recorded';
    return 'L ' + left + ' / R ' + right + (num(row.left) ? '' : ' (asked)');
  }

  // Marks for the time strip. items: {at, end, kind, title}. Returns only marks inside the span,
  // each with where it starts and how wide it is, as shares of the strip.
  function timelineMarks(items, nowMs, spanMs) {
    const start = nowMs - spanMs;
    return (items || []).map((item) => {
      const at = Date.parse(item.at);
      if (!Number.isFinite(at)) return null;
      const end = Number.isFinite(Date.parse(item.end)) ? Date.parse(item.end) : at;
      if (end < start || at > nowMs) return null;
      const from = Math.max(start, at);
      return {
        kind: item.kind, title: item.title,
        leftPct: Math.round((from - start) / spanMs * 10000) / 100,
        widthPct: Math.round(Math.max(0, Math.min(nowMs, end) - from) / spanMs * 10000) / 100,
      };
    }).filter(Boolean).sort((a, b) => a.leftPct - b.leftPct);
  }

  // Everything that goes on the strip, from what the panel already holds.
  function timelineItems(moves, decisions) {
    const items = [];
    (moves || []).forEach((m) => {
      const who = chooserWords(m);
      if (m.kind === 'roam') {
        items.push({at: m.started_at || m.at, end: m.ended_at || m.at, kind: 'roam', title: 'Roam stretch (' + who + '): ' + (m.intent || 'no intent recorded')});
        if (m.roam_ended_reason) items.push({at: m.at, end: m.at, kind: 'stop', title: 'Roam ended: ' + (END_WORDS[m.roam_ended_reason] || m.roam_ended_reason)});
      } else {
        items.push({at: m.started_at || m.at, end: m.ended_at || m.at, kind: 'move', title: 'Move (' + who + '): ' + (m.status || 'status missing')});
      }
    });
    (decisions || []).forEach((d) => {
      items.push({at: d.decided_at, end: d.decided_at, kind: 'decision',
        title: d.chosen_by === 'kev' ? 'Kev chose ' + (OPTION_WORDS[d.chosen] || d.chosen) : 'Reflex only: ' + (PLANNER_WORDS[d.outcome] || d.outcome)});
    });
    return items;
  }

  // The Hub chat thread as plain rows, read from #conversation.
  function mirrorRows(container) {
    if (!container) return [];
    // A reply that adds nothing to the quick line is a small folded note there, and no message here.
    return Array.from(container.children).filter((node) => node.dataset && node.dataset.sender && !node.dataset.nothingToAdd).map((node) => {
      const body = node.querySelector('[data-message-body]');
      return {sender: node.dataset.sender, text: (node.dataset.mdSource || (body ? body.textContent : '') || '').trim()};
    }).filter((row) => row.text);
  }

  function unitOf(key) {
    const hit = UNITS.find(([suffix]) => key.endsWith(suffix));
    return hit ? {name: key.slice(0, -hit[0].length), unit: hit[1]} : {name: key, unit: ''};
  }

  // One room reading as name/value rows. It shows whatever the room's route returned, no fixed list.
  function roomRows(reading) {
    if (!reading || typeof reading !== 'object') return [];
    const source = reading.sample || reading.measurements || reading;
    return Object.keys(source).filter((key) => num(source[key]) && !/(^|_)(age|ts|n|n_raw)(_|$)/.test(key)).map((key) => {
      const {name, unit} = unitOf(key);
      const size = Math.abs(source[key]);
      const value = size >= 100 ? Math.round(source[key]) : size >= 1 || size === 0 ? Math.round(source[key] * 10) / 10 : Number(source[key].toPrecision(2));
      return {name: name.replace(/^cabinet_|^office_|^closet_/, '').replace(/_/g, ' '), value: value + (unit ? ' ' + unit : '')};
    });
  }

  function roomState(room) {
    if (!room || room.state !== 'ok' || !room.reading) return {tone: 'bad', text: 'not reachable' + (room && room.reason ? ': ' + room.reason : '')};
    const r = room.reading;
    const age = num(r.age_sec) ? r.age_sec : num(r.age_s) ? r.age_s : null;
    if (r.sample === null || (r.ok === false && age === null)) return {tone: 'off', text: 'no reading' + (r.error ? ' (' + r.error + ')' : '')};
    if (r.ok === false) return {tone: 'warn', text: 'old reading, ' + ageWords(age)};
    return {tone: 'good', text: age === null ? 'age missing' : ageWords(age)};
  }

  function decisionWords(d, nowMs) {
    const when = ageWords(ageOf(d.decided_at, nowMs));
    if (d.chosen_by !== 'kev') return {tone: 'warn', head: when + ': reflex only, because ' + (PLANNER_WORDS[d.outcome] || d.outcome) + '. No steer was sent.'};
    const odds = d.probabilities && num(d.probabilities[d.chosen]) ? ' (' + Math.round(d.probabilities[d.chosen] * 100) + '% sure)' : '';
    const steer = num(d.bias) ? 'Steer sent: ' + leanWords(d.bias) + ', pace ' + (d.pace || 'not given')
      : d.outcome === 'steer_unconfirmed' ? 'The bus did not confirm the steer, so it may not have reached the car' : 'No steer was sent';
    return {tone: d.outcome === 'steer_unconfirmed' ? 'warn' : 'good', head: when + ': Kev chose ' + (OPTION_WORDS[d.chosen] || d.chosen) + odds + '. ' + steer + '.'};
  }

  function optionWords(o, d) {
    const parts = [(OPTION_WORDS[o.option_id] || o.option_id) + ': ' + o.summary];
    parts.push('free floor ' + (num(o.free) ? Math.round(o.free * 100) + '%' : 'not known'));
    parts.push('new-ness ' + (num(o.novelty) ? Math.round(o.novelty * 100) + '%' : 'not scored'));
    if (o.things && o.things.length) parts.push('sees ' + o.things.join(', '));
    if (o.holds_target) parts.push('has the thing the roam is looking for');
    const p = d.probabilities && d.probabilities[o.option_id];
    if (num(p)) parts.push('chance ' + Math.round(p * 100) + '%');
    return parts.join(' · ');
  }

  // What she reads before a roam starts. Said plainly, every time.
  function confirmStartText(intent, orionStopped, endUnreadable) {
    const lead = orionStopped ? 'Orion stopped the last roam. Start a new one anyway?\n\n'
      : endUnreadable ? 'The Hub could not read how the last roam ended, so it cannot tell whether Orion stopped it. Start a new one anyway?\n\n'
      : 'Start a roam?\n\n';
    return lead
      + 'What it is for: ' + intent + '\n\n'
      + 'No stop button is fitted on the car. The remote and the red STOP here are the stops.\n'
      + 'The camera cannot be trusted to see a drop. Block the stairs first.';
  }

  // ---------------------------------------------------------------- styles (kept local)

  const CSS = [
    '#embodimentModalRoot.hidden{display:none}',
    // A class that sets display would beat the hidden attribute. This keeps hidden meaning hidden.
    '#embodimentModalDialog [hidden]{display:none !important}',
    '#embodimentModalRoot{position:fixed;inset:0;z-index:2147483646}',
    '#embodimentModalBackdrop{position:fixed;inset:0;background:rgba(0,0,0,.85)}',
    '#embodimentModalDialog{position:fixed;inset:1.5vh 1.5vw;display:flex;flex-direction:column;overflow:hidden;border:1px solid #374151;border-radius:14px;background:#030712;color:#e5e7eb;font-size:13px;z-index:2147483647}',
    '.emb-head{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:8px 12px;border-bottom:1px solid #1f2937}',
    '.emb-title{font-size:11px;letter-spacing:.24em;text-transform:uppercase;color:#6ee7b7}',
    '.emb-top{display:flex;flex-wrap:wrap;align-items:stretch;gap:8px;padding:8px 12px;border-bottom:1px solid #1f2937;background:#0b1220}',
    '.emb-stop{flex:0 0 auto;min-width:96px;min-height:56px;border:2px solid #fecaca;border-radius:12px;background:#dc2626;color:#fff;font-size:22px;font-weight:800;letter-spacing:.08em;cursor:pointer;touch-action:manipulation}',
    '.emb-stop:active{background:#991b1b}',
    '.emb-facts{flex:1 1 260px;display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:4px 12px;align-content:center}',
    '.emb-fact{display:flex;gap:6px;align-items:baseline;min-width:0}',
    '.emb-fact b{font-weight:600;color:#9ca3af;font-size:11px;white-space:nowrap}',
    '.emb-dot{flex:0 0 8px;width:8px;height:8px;border-radius:50%;background:#6b7280;align-self:center}',
    '[data-tone=good]>.emb-dot,.emb-dot[data-tone=good]{background:#34d399}',
    '[data-tone=warn]>.emb-dot,.emb-dot[data-tone=warn]{background:#fbbf24}',
    '[data-tone=bad]>.emb-dot,.emb-dot[data-tone=bad]{background:#f87171}',
    '.emb-notice{padding:4px 12px;min-height:22px;font-size:12px;color:#fde68a;border-bottom:1px solid #1f2937}',
    '.emb-notice[data-tone=good]{color:#a7f3d0}.emb-notice[data-tone=bad]{color:#fecaca}',
    '.emb-stop-hold{flex:0 0 auto;padding:8px 12px;font-size:14px;font-weight:700;background:#7f1d1d;color:#fff}.emb-stop-hold[data-tone=warn]{background:#78350f}.emb-stop-hold[hidden]{display:none}',
    '.emb-strip-wrap{padding:4px 12px 6px;border-bottom:1px solid #1f2937}',
    '.emb-strip-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}',
    '.emb-strip{position:relative;width:400%;height:30px;background:#111827;border-radius:6px}',
    '.emb-mark{position:absolute;top:4px;height:22px;min-width:3px;border-radius:2px}',
    '.emb-mark[data-kind=move]{background:#60a5fa}.emb-mark[data-kind=roam]{background:#34d399;opacity:.7}',
    '.emb-mark[data-kind=decision]{background:#c084fc;top:0;height:8px}.emb-mark[data-kind=stop]{background:#f87171;top:0;height:30px}',
    '.emb-tick{position:absolute;bottom:0;font-size:9px;color:#6b7280;border-left:1px solid #374151;padding-left:2px;height:100%}',
    '.emb-kick{display:flex;flex-wrap:wrap;gap:6px;padding:6px 12px;border-bottom:1px solid #1f2937}',
    '.emb-scroll{flex:1 1 auto;min-height:0;overflow-y:auto;-webkit-overflow-scrolling:touch}',
    '.emb-sub{background:#030712}',
    '.emb-grid{display:grid;grid-template-columns:minmax(0,1fr);gap:10px;padding:10px 12px}',
    '.emb-col{display:flex;flex-direction:column;gap:10px;min-width:0}',
    '.emb-card{border:1px solid #1f2937;border-radius:10px;background:#0b1220;padding:10px;min-width:0}',
    '.emb-card h3{margin:0 0 6px;font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:#93c5fd}',
    '.emb-row{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:4px 0}',
    '.emb-btn{border:1px solid #4b5563;border-radius:8px;background:#1f2937;color:#e5e7eb;padding:7px 10px;font-size:12px;font-weight:600;cursor:pointer;touch-action:manipulation}',
    '.emb-btn:hover{background:#374151}.emb-btn[disabled]{opacity:.45;cursor:default}',
    '.emb-btn.go{border-color:#059669;background:#065f46}.emb-btn.red{border-color:#fca5a5;background:#b91c1c}',
    '.emb-btn.on{border-color:#34d399;color:#a7f3d0}',
    '.emb-in{border:1px solid #374151;border-radius:6px;background:#111827;color:#e5e7eb;padding:6px 8px;font-size:16px;min-width:0}',
    '.emb-in.small{width:5.5em}',
    '.emb-muted{color:#9ca3af;font-size:11px}.emb-warn{color:#fde68a;font-size:12px}',
    '.emb-cam{position:relative;background:#000;border-radius:8px;overflow:hidden;aspect-ratio:4/3;max-height:52vh;margin:0 auto}',
    '.emb-cam img{display:block;width:100%;height:100%;object-fit:contain}',
    '.emb-cam-msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;padding:12px;text-align:center;color:#fde68a;background:rgba(0,0,0,.6)}',
    '.emb-bars{position:absolute;left:0;right:0;bottom:0;height:60%;display:flex;align-items:flex-end;gap:2px;padding:0 2px;pointer-events:none}',
    '.emb-bar{flex:1 1 0;border-radius:2px 2px 0 0;background:rgba(52,211,153,.45)}',
    '.emb-bar[data-tone=warn]{background:rgba(251,191,36,.5)}.emb-bar[data-tone=bad]{background:rgba(248,113,113,.6)}',
    '.emb-lean{position:absolute;top:0;width:0;height:22%;border-left:3px solid #c084fc;pointer-events:none}',
    '.emb-lean::after{content:"";position:absolute;left:-8px;top:0;border:7px solid transparent;border-top-color:#c084fc}',
    '.emb-wheel{display:grid;grid-template-columns:3.2em 1fr 7em;gap:6px;align-items:center;margin:3px 0}',
    '.emb-track{height:12px;border-radius:6px;background:#111827;overflow:hidden}',
    '.emb-fill{height:100%;background:#34d399}.emb-fill[data-dir=back]{background:#f59e0b}',
    '.emb-list{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);gap:2px 10px}',
    '.emb-list div{min-width:0;overflow-wrap:anywhere}',
    '.emb-table-wrap{overflow-x:auto;-webkit-overflow-scrolling:touch}',
    '.emb-table{width:100%;border-collapse:collapse;font-size:11px}',
    '.emb-table th,.emb-table td{text-align:left;padding:3px 6px;border-bottom:1px solid #1f2937;vertical-align:top;white-space:nowrap}',
    '.emb-table td.wide{white-space:normal;min-width:10em;overflow-wrap:anywhere}',
    '.emb-chat{height:38vh;min-height:160px;overflow-y:auto;border:1px solid #1f2937;border-radius:8px;background:#030712;padding:6px}',
    '.emb-chat p{margin:0 0 6px;white-space:pre-wrap;overflow-wrap:anywhere}',
    '.emb-chat b[data-who=You]{color:#93c5fd}.emb-chat b[data-who=Orion]{color:#86efac}.emb-chat b{color:#fcd34d}',
    '.emb-marks{position:relative;height:40px;font-size:10px;color:#9ca3af}',
    '.emb-marks span{position:absolute;top:0;transform:translateX(-50%);white-space:nowrap;border-top:6px solid #6b7280;padding-top:1px;text-align:center}',
    '.emb-decision{border-top:1px solid #1f2937;padding:6px 0}.emb-decision ul{margin:4px 0 0 16px;padding:0;list-style:disc;color:#d1d5db;font-size:11px}',
    '@media (min-width:760px){.emb-sub{position:sticky;top:0;z-index:2}.emb-grid{grid-template-columns:minmax(0,1.25fr) minmax(0,1fr)}.emb-col.talk{grid-column:1 / -1}}',
    '@media (min-width:1180px){.emb-grid{grid-template-columns:minmax(0,1.3fr) minmax(0,1fr) minmax(0,.85fr)}.emb-col.talk{grid-column:auto}.emb-chat{height:56vh}}',
    '@media (max-width:759px){#embodimentModalDialog{inset:0;border-radius:0;border:0;height:100dvh;padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom)}.emb-stop{min-width:84px}.emb-btn{padding:10px 12px}.emb-head .emb-muted{display:none}.emb-top{padding:6px 10px}.emb-facts{grid-template-columns:repeat(2,minmax(0,1fr));gap:3px 8px;font-size:11px}.emb-fact{flex-wrap:wrap;gap:0 4px}.emb-fact b{font-size:10px}}',
  ].join('\n');

  // ---------------------------------------------------------------- the panel

  function mount() {
    const doc = root.document;
    const byId = (id) => doc.getElementById(id);
    const openButton = byId('embodimentOpenBtn');
    const modal = byId('embodimentModalRoot');
    const host = byId('embodimentPanelBody');
    const pill = byId('embodimentPill');
    if (!openButton || !modal || !host) return null;

    if (!byId('embodimentPanelStyle')) {
      const style = doc.createElement('style');
      style.id = 'embodimentPanelStyle';
      style.textContent = CSS;
      doc.head.appendChild(style);
    }

    function h(tag, props, kids) {
      const node = doc.createElement(tag);
      Object.keys(props || {}).forEach((key) => {
        if (key === 'class') node.className = props[key];
        else if (key === 'text') node.textContent = props[key];
        else if (key === 'data') Object.assign(node.dataset, props[key]);
        else if (key.startsWith('on')) node.addEventListener(key.slice(2), props[key]);
        else if (props[key] !== false && props[key] != null) node.setAttribute(key, props[key] === true ? '' : props[key]);
      });
      (kids || []).forEach((kid) => { if (kid) node.append(kid); });
      return node;
    }
    const button = (text, onclick, cls, name) => h('button', {type: 'button', class: 'emb-btn' + (cls ? ' ' + cls : ''), text, onclick, data: name ? {emb: name} : {}});
    const card = (title, name, kids) => h('section', {class: 'emb-card', data: {emb: name}}, [h('h3', {text: title})].concat(kids));
    const fact = (label) => {
      const value = h('span', {text: 'not read yet'});
      const row = h('div', {class: 'emb-fact'}, [h('span', {class: 'emb-dot'}), h('b', {text: label}), value]);
      return {row, set: (tone, text) => { row.dataset.tone = tone || 'off'; value.textContent = text; }};
    };
    const clear = (node) => { node.textContent = ''; return node; };

    const state = {
      open: false, overview: null, overviewError: null, nav: null, moves: [], movesParts: null, nextBefore: null,
      decisions: [], decisionParts: null, places: null, camOn: true, camSource: 'car', camFrameAt: null,
      camDown: null, camBusy: false, camNextAt: 0, plan: [], results: [], running: false, stopRun: false, stopLocal: null, stopPress: 0,
      filter: 'all', busy: false, listening: null,
    };

    // ---- top bar: STOP, the clock facts, the time strip, the kick-off row
    const facts = {
      link: fact('Link'), owner: fact('Motors held by'), lease: fact('Window'), roam: fact('Roam'),
      frame: fact('Last camera frame'), move: fact('Last move'),
    };
    const notice = h('div', {class: 'emb-notice', role: 'status', 'aria-live': 'polite', data: {emb: 'notice'}});
    const stopHold = h('div', {class: 'emb-stop-hold', role: 'alert', data: {emb: 'stop-hold'}});
    stopHold.hidden = true;
    const stopButton = h('button', {type: 'button', class: 'emb-stop', text: 'STOP', title: 'Stop the motors now and end the roam. The window stays open.', data: {emb: 'stop'}, onclick: () => operator({op: 'stop'}, 'STOP')});
    const top = h('div', {class: 'emb-top'}, [stopButton, h('div', {class: 'emb-facts'}, Object.keys(facts).map((k) => facts[k].row))]);
    const strip = h('div', {class: 'emb-strip', data: {emb: 'strip'}});
    const stripScroll = h('div', {class: 'emb-strip-scroll'}, [strip]);
    const stripNote = h('div', {class: 'emb-muted', text: 'The last 15 minutes. Scroll left for the hour before. Blue: single moves. Green: roam stretches. Purple: Kev choices. Red: a roam ended.'});
    const endSession = button('End the session at the car', () => operator({op: 'close_window'}, 'End session'), '', 'kick-end-session');
    endSession.hidden = true;
    const kick = h('div', {class: 'emb-kick', data: {emb: 'kick'}}, [
      button('Open window', () => openWindow(), 'go', 'kick-open'),
      button('Start roam', () => startRoam(), 'go', 'kick-start'),
      button('Stop', () => operator({op: 'stop'}, 'Stop'), 'red', 'kick-stop'),
      button('Close window', () => operator({op: 'close_window'}, 'Close window'), '', 'kick-close'),
      endSession,
    ]);

    // ---- camera
    const camImg = h('img', {alt: 'The view from the car camera'});
    const camMsg = h('div', {class: 'emb-cam-msg', text: 'Waiting for the first frame.'});
    const camBars = h('div', {class: 'emb-bars'});
    const camLean = h('div', {class: 'emb-lean'});
    camLean.hidden = true;
    const camBox = h('div', {class: 'emb-cam'}, [camImg, camBars, camLean, camMsg]);
    const camNote = h('div', {class: 'emb-muted'});
    const camToggle = button('Car camera view: on', () => {
      state.camOn = !state.camOn;
      camToggle.textContent = 'Car camera view: ' + (state.camOn ? 'on' : 'off');
      camToggle.classList.toggle('on', state.camOn);
      if (!state.camOn) { camMsg.hidden = false; camMsg.textContent = 'The camera view is off. Nothing is being fetched.'; drawBars(null, null); }
      else { camMsg.textContent = 'Waiting for the first frame.'; state.camNextAt = 0; }
    }, 'on', 'cam-toggle');
    const camPick = h('select', {class: 'emb-in', 'aria-label': 'Which camera', data: {emb: 'cam-pick'}, onchange: () => {
      state.camSource = camPick.value; state.camFrameAt = null; state.camDown = null; state.camNextAt = 0;
      camMsg.hidden = false; camMsg.textContent = 'Waiting for the first frame.'; drawBars(null, null);
    }}, CAMERAS.map(([value, text]) => h('option', {value, text})));
    const cameraCard = card('Camera', 'camera', [camBox, h('div', {class: 'emb-row'}, [camToggle, camPick]), camNote]);

    // ---- motors
    const wheel = (label) => {
      const fill = h('div', {class: 'emb-fill'});
      const words = h('span', {class: 'emb-muted', text: 'not known'});
      return {row: h('div', {class: 'emb-wheel'}, [h('span', {text: label}), h('div', {class: 'emb-track'}, [fill]), words]), fill, words};
    };
    const wheels = {left: wheel('Left'), right: wheel('Right')};
    const motorFacts = h('div', {class: 'emb-list'});
    const motorsCard = card('Motors', 'motors', [wheels.left.row, wheels.right.row, motorFacts]);

    // ---- roam
    const minutes = h('input', {class: 'emb-in small', type: 'number', min: '1', max: '240', value: '30', 'aria-label': 'Window minutes', data: {emb: 'minutes'}});
    const ceiling = h('input', {type: 'range', min: '1', max: String(SPEED_MAX), value: '150', style: 'width:100%', 'aria-label': 'Top speed', data: {emb: 'ceiling'}});
    const ceilingWords = h('span', {text: 'Top speed 150 of 255'});
    ceiling.addEventListener('input', () => { ceilingWords.textContent = 'Top speed ' + ceiling.value + ' of ' + SPEED_MAX; });
    const marks = h('div', {class: 'emb-marks', data: {emb: 'marks'}});
    const marksNote = h('div', {class: 'emb-muted'});
    const intent = h('input', {class: 'emb-in', type: 'text', maxlength: '280', value: 'explore', style: 'flex:1 1 12em', 'aria-label': 'What the roam is for', data: {emb: 'intent'}});
    const roamLine = h('div', {class: 'emb-warn', data: {emb: 'roam-line'}});
    const roamCard = card('Roam', 'roam', [
      h('div', {class: 'emb-row'}, [h('span', {text: 'Window for'}), minutes, h('span', {text: 'minutes'})]),
      h('div', {}, [ceilingWords, ceiling, marks, marksNote]),
      h('div', {class: 'emb-row'}, [button('Open window', () => openWindow(), 'go', 'open'), button('Close window', () => operator({op: 'close_window'}, 'Close window'), '', 'close')]),
      h('div', {class: 'emb-row'}, [h('span', {text: 'Roam to'}), intent]),
      h('div', {class: 'emb-row'}, [
        button('Start roam', () => startRoam(), 'go', 'start'),
        button('Re-aim', () => roam({op: 'set_intent', intent: intent.value.trim()}, 'Re-aim'), '', 'reaim'),
        button('Stop roam', () => operator({op: 'stop'}, 'Stop roam'), 'red', 'stop-roam'),
      ]),
      roamLine,
      h('div', {class: 'emb-muted', text: 'No stop button is fitted on the car. The remote and the red STOP are the stops. Block the stairs: the camera cannot be trusted to see a drop.'}),
    ]);

    // ---- sensors
    const leafList = h('div', {class: 'emb-list', data: {emb: 'leaves'}});
    const roomList = h('div', {data: {emb: 'rooms'}});
    const listenButton = button('Listen to the cabinet mic', () => toggleListen(), '', 'listen');
    const listenNote = h('span', {class: 'emb-muted'});
    const sensorsCard = card('Sensors', 'sensors', [h('div', {class: 'emb-muted', text: 'The car'}), leafList, roomList, h('div', {class: 'emb-row'}, [listenButton, listenNote])]);

    // ---- move planner and past moves
    const jogKind = h('select', {class: 'emb-in', 'aria-label': 'Kind of move', data: {emb: 'jog-kind'}}, JOG_KINDS.map(([value, text]) => h('option', {value, text})));
    const jogSpeed = h('input', {class: 'emb-in small', type: 'number', min: '1', max: String(SPEED_MAX), value: '120', 'aria-label': 'Speed', data: {emb: 'jog-speed'}});
    const jogMs = h('input', {class: 'emb-in small', type: 'number', min: '100', max: '5000', step: '100', value: '700', 'aria-label': 'Milliseconds', data: {emb: 'jog-ms'}});
    const gap = h('input', {class: 'emb-in small', type: 'number', min: '1', max: '30', value: '3', 'aria-label': 'Seconds between moves', data: {emb: 'gap'}});
    const planList = h('ol', {style: 'margin:4px 0 4px 18px;padding:0', data: {emb: 'plan'}});
    const resultList = h('div', {data: {emb: 'results'}});
    const runButton = button('Run the list', () => runPlan(), 'go', 'run');
    const plannerCard = card('Move planner', 'planner', [
      h('div', {class: 'emb-row'}, [jogKind, h('span', {text: 'speed'}), jogSpeed, h('span', {text: 'for'}), jogMs, h('span', {text: 'ms'}),
        button('Add', () => { state.plan.push({kind: jogKind.value, speed: clampSpeed(jogSpeed.value), duration_ms: Math.min(5000, Math.max(100, Number(jogMs.value) || 700))}); drawPlan(); }, '', 'add')]),
      h('div', {class: 'emb-row'}, [
        button('Load: find the speed that moves me', () => { state.plan = stallList(); drawPlan(); }, '', 'load-stall'),
        button('Clear', () => { state.plan = []; drawPlan(); }, '', 'clear'),
      ]),
      planList,
      h('div', {class: 'emb-row'}, [runButton, button('Stop the list', () => { state.stopRun = true; operator({op: 'stop'}, 'Stop'); }, 'red', 'stop-run'), h('span', {text: 'wait'}), gap, h('span', {text: 's between moves'})]),
      h('div', {class: 'emb-muted', text: 'Each move goes to the car as a jog by your hand. After each one, say what you saw. The label is stored with the move.'}),
      resultList,
    ]);
    const filterRow = h('div', {class: 'emb-row', data: {emb: 'filters'}}, MOVE_FILTERS.map(([value, text]) => {
      const b = button(text, () => { state.filter = value; drawMoves(); }, value === 'all' ? 'on' : '', 'filter-' + value);
      b.dataset.filter = value;
      return b;
    }));
    const movesNote = h('div', {class: 'emb-muted'});
    const movesBody = h('tbody');
    const movesTable = h('div', {class: 'emb-table-wrap'}, [h('table', {class: 'emb-table'}, [
      h('thead', {}, [h('tr', {}, ['When', 'Who chose', 'What', 'Speeds', 'How long', 'Camera saw motion', 'Your label', 'Why'].map((text) => h('th', {text})))]),
      movesBody,
    ])]);
    const olderButton = button('Older', () => loadOlder(), '', 'older');
    const movesCard = card('Past moves', 'moves', [filterRow, movesNote, movesTable, h('div', {class: 'emb-row'}, [olderButton])]);

    // ---- mind
    const mindLine = h('div', {class: 'emb-warn', data: {emb: 'mind-line'}});
    const decisionList = h('div', {data: {emb: 'decisions'}});
    const placesBox = h('div', {data: {emb: 'places'}});
    const mindCard = card('Mind', 'mind', [mindLine, h('div', {class: 'emb-muted', text: "Kev's last choices"}), decisionList, h('div', {class: 'emb-muted', text: 'Remembered places', style: 'margin-top:8px'}), placesBox]);

    // ---- talk
    const chatBox = h('div', {class: 'emb-chat', data: {emb: 'chat'}});
    const chatInput = h('textarea', {class: 'emb-in', rows: '2', style: 'flex:1 1 10em', placeholder: 'Say something to Orion', 'aria-label': 'Message to Orion', data: {emb: 'chat-input'}});
    const chatNote = h('div', {class: 'emb-muted', role: 'status', data: {emb: 'chat-note'}});
    const micButton = h('button', {type: 'button', class: 'emb-btn', text: 'Hold to talk', title: 'Hold, speak, let go. Uses this device\'s mic.', data: {emb: 'mic'}});
    const speakBox = h('input', {type: 'checkbox', data: {emb: 'speak'}});
    const carMicNote = h('div', {class: 'emb-muted', text: CAR_MIC_HERS});
    // ---- the house map (embodiment-map.js)
    const houseMap = root.OrionHouseMap ? root.OrionHouseMap.create(doc, ageWords) : null;
    const mapCard = card('House map', 'map-card', [houseMap ? houseMap.node : h('div', {class: 'emb-muted', text: 'The map did not load. Reload the page.'})]);

    // who is at the car (car_door.py). Hidden while the switch is off.
    const doorBits = {};
    const doorRadio = (value, text) => {
      doorBits[value] = h('input', {type: 'radio', name: 'emb-door', value, data: {emb: 'door-' + value}});
      return h('label', {class: 'emb-row'}, [doorBits[value], h('span', {text})]);
    };
    const doorName = h('input', {type: 'text', class: 'emb-in', style: 'flex:1 1 8em', maxlength: '80', placeholder: 'Their name', 'aria-label': 'Name of the person at the car', data: {emb: 'door-name-text'}});
    const doorKeep = h('input', {type: 'checkbox', data: {emb: 'door-dont-keep'}});
    const doorNote = h('div', {class: 'emb-muted', role: 'status', data: {emb: 'door-note'}});
    const doorLines = h('div', {class: 'emb-chat', data: {emb: 'door-lines'}});
    const doorUnsaid = h('div', {class: 'emb-chat', data: {emb: 'door-unsaid'}});
    const doorBox = h('div', {hidden: true, data: {emb: 'door'}}, [
      h('div', {text: 'Who is at the car?'}),
      h('div', {class: 'emb-row', role: 'radiogroup', 'aria-label': 'Who is at the car'}, [
        doorRadio('just_me', 'Just me'), doorRadio('name', 'Someone else:'), doorName,
        button('Set the name', () => chooseDoor({who: 'name', name: doorName.value.trim()}), '', 'door-set'),
        doorRadio('unknown', "I don't know"),
      ]),
      h('label', {class: 'emb-row'}, [doorKeep, h('span', {text: "Don't keep what is said"})]),
      doorNote, doorUnsaid,
      h('div', {class: 'emb-muted', text: 'At the car, this drive'}), doorLines,
    ]);

    const talkCard = card('Talk', 'talk', [
      chatBox, doorBox,
      h('div', {class: 'emb-row'}, [chatInput, button('Send', () => sendChat(), 'go', 'send')]),
      h('div', {class: 'emb-row'}, [micButton, h('label', {class: 'emb-row'}, [speakBox, h('span', {text: 'Speak replies aloud'})])]),
      h('div', {class: 'emb-row'}, [button('Talk through the car mic (' + TALK_SECONDS + ' s)', () => operator({op: 'talk', talk_seconds: TALK_SECONDS}, 'Car mic'), '', 'car-mic')]),
      carMicNote, chatNote,
    ]);

    host.append(
      top, stopHold, notice,
      h('div', {class: 'emb-scroll'}, [h('div', {class: 'emb-sub'}, [h('div', {class: 'emb-strip-wrap'}, [stripScroll, stripNote]), kick]), h('div', {class: 'emb-grid'}, [
        h('div', {class: 'emb-col'}, [cameraCard, motorsCard, roamCard]),
        h('div', {class: 'emb-col'}, [mapCard, sensorsCard, mindCard, plannerCard, movesCard]),
        h('div', {class: 'emb-col talk'}, [talkCard]),
      ])]),
    );

    // ---- calls
    function say(tone, text) { notice.dataset.tone = tone; notice.textContent = text; }

    // fetch with a deadline. timeoutMs missing: no deadline (her button presses wait for the car).
    async function fetchIn(url, options, timeoutMs) {
      const Abort = root.AbortController;
      if (!timeoutMs || typeof Abort !== 'function') return root.fetch(url, options);
      const stopper = new Abort();
      const timer = root.setTimeout(() => stopper.abort(), timeoutMs);
      try {
        return await root.fetch(url, Object.assign({}, options, {signal: stopper.signal}));
      } catch (err) {
        if (stopper.signal.aborted) throw new Error('no answer in ' + Math.round(timeoutMs / 1000) + ' s');
        throw err;
      } finally {
        if (typeof root.clearTimeout === 'function') root.clearTimeout(timer);
      }
    }

    async function call(url, options, timeoutMs) {
      const resp = await fetchIn(url, options, timeoutMs);
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        const detail = data && data.detail;
        const err = new Error(detail && detail.message ? detail.message : typeof detail === 'string' ? detail : 'HTTP ' + resp.status);
        err.code = detail && detail.code;
        throw err;
      }
      return data;
    }
    const post = (path, body) => call(API + path, {method: 'POST', headers: JSON_HEADERS, body: JSON.stringify(body)});

    // One button press for the car. STOP is never held back by another press that is still waiting.
    async function operator(body, name) {
      const isStop = body.op === 'stop';
      const mine = isStop ? (state.stopPress += 1) : 0;
      if (isStop) { state.stopLocal = 'sending'; drawStop(); }
      say('warn', name + ': sent, waiting for the car.');
      let res;
      try {
        res = await post('/operator', body);
      } catch (err) {
        res = {error: name + ' was not sent: ' + err.message};
      }
      if (isStop && mine === state.stopPress) { // a newer press speaks for itself
        state.stopLocal = res.error ? 'not_sent' : res.answered && res.ok !== false ? null : 'unanswered';
        drawStop();
      }
      const words = resultWords(res);
      say(words.tone, name + ': ' + words.text + detailWords(res));
      refresh();
      return res;
    }

    function detailWords(res) {
      const detail = res && res.detail;
      if (!detail || typeof detail !== 'object') return '';
      const parts = Object.keys(detail).filter((k) => ['string', 'number', 'boolean'].includes(typeof detail[k])).map((k) => k.replace(/_/g, ' ') + ': ' + detail[k]);
      return parts.length ? ' (' + parts.join(', ') + ')' : '';
    }

    async function roam(body, name) {
      say('warn', name + ': sent, waiting for the car.');
      let res;
      try {
        res = await post('/roam', body);
      } catch (err) {
        res = {error: err.message, code: err.code};
      }
      const words = resultWords(res);
      say(words.tone, name + ': ' + words.text);
      refresh();
      return res;
    }

    function openWindow() {
      return operator({op: 'open_window', minutes: Math.min(240, Math.max(1, Math.round(Number(minutes.value) || 30))), speed_ceiling: clampSpeed(ceiling.value)}, 'Open window');
    }

    function startRoam() {
      const what = intent.value.trim() || 'explore';
      const orionStopped = Boolean(state.overview && state.overview.orion_stopped_last_roam);
      const endUnreadable = Boolean(state.overview && state.overview.last_roam_end_unreadable);
      if (!root.confirm(confirmStartText(what, orionStopped, endUnreadable))) return Promise.resolve(null);
      return roam({op: 'start', intent: what, confirm_orion_stopped: orionStopped || endUnreadable}, 'Start roam');
    }

    // ---- drawing
    function drawStop() {
      const held = state.overview && state.overview.stop;
      // A late yes: the Hub heard the car take this STOP after the page stopped waiting.
      if (state.stopLocal === 'unanswered' && held && (held.state === 'taken' || held.state === 'stopped')) state.stopLocal = null;
      const words = stopHoldWords(held, state.stopLocal);
      stopHold.hidden = !words;
      stopHold.textContent = words ? words.text : '';
      if (words) stopHold.dataset.tone = words.tone;
    }

    function drawTop(now) {
      drawStop();
      const o = state.overview;
      if (!o) {
        const why = state.overviewError ? 'The Hub did not answer (' + state.overviewError + ')' : 'not read yet';
        Object.keys(facts).forEach((k) => facts[k].set('bad', why));
        return;
      }
      const link = linkWords(o.car);
      facts.link.set(link.tone, link.text);
      facts.owner.set(o.car && o.car.status === 'live' ? 'good' : 'off', ownerWords(o.car));
      const lease = leaseWords(o.lease);
      facts.lease.set(lease.tone, lease.text);
      const rw = roamWords(o.roam, now);
      facts.roam.set(rw.tone, rw.text);
      const lm = o.last_move || {};
      if (lm.move) facts.move.set('good', ageWords(lm.age_s) + ' (' + chooserWords(lm.move) + ')');
      else {
        const part = lm.parts && lm.parts.single_moves;
        facts.move.set('off', part && part.state !== 'ok' ? 'missing: ' + (part.reason || part.state) : 'none stored');
      }
      drawFrameFact(now);
      endSession.hidden = !(o.lease && o.lease.kind === 'session' && o.lease.state === 'ok' && o.lease.status !== 'ended');
      if (pill) { const text = pillText(o); pill.textContent = text; pill.hidden = !text; }
    }

    function drawFrameFact(now) {
      if (state.camSource === 'car' && state.camOn && num(state.camFrameAt)) {
        const age = Math.max(0, (now - state.camFrameAt) / 1000);
        facts.frame.set(age < 2 ? 'good' : 'warn', ageWords(age));
      } else if (state.camDown) facts.frame.set('bad', state.camDown);
      else {
        const s = state.overview && state.overview.roam && state.overview.roam.status;
        if (s && num(s.frame_age_ms) && state.overview.roam.state === 'live') facts.frame.set('good', ageWords(s.frame_age_ms / 1000) + ' (the car says)');
        else facts.frame.set('off', state.camOn ? 'no frame yet' : 'view is off');
      }
    }

    function drawStrip(now) {
      clear(strip);
      for (let m = 0; m <= 60; m += 5) {
        strip.append(h('div', {class: 'emb-tick', style: 'left:' + (100 - m / 60 * 100) + '%', text: m === 0 ? 'now' : '-' + m + ' min'}));
      }
      timelineMarks(timelineItems(state.moves, state.decisions), now, TIMELINE_SPAN_MS).forEach((mark) => {
        strip.append(h('div', {class: 'emb-mark', title: mark.title, data: {kind: mark.kind}, style: 'left:' + mark.leftPct + '%;width:' + mark.widthPct + '%'}));
      });
    }

    function drawBars(free, bias) {
      clear(camBars);
      const bars = freeBars(free);
      (bars || []).forEach((bar) => camBars.append(h('div', {class: 'emb-bar', data: {tone: bar.tone}, style: 'height:' + bar.pct + '%'})));
      const lean = leanPct(bias);
      camLean.hidden = lean === null;
      if (lean !== null) camLean.style.left = lean + '%';
      return bars;
    }

    function steerNow(now) {
      const s = state.overview && state.overview.roam && state.overview.roam.state === 'live' ? state.overview.roam.status : null;
      const steer = s && s.steer;
      return steer && Date.parse(steer.expires_at) > now ? steer : null;
    }

    function drawCameraNote(now) {
      if (state.camSource !== 'car') { drawBars(null, null); return; }
      if (!state.camOn) return;
      const s = state.overview && state.overview.roam && state.overview.roam.state === 'live' ? state.overview.roam.status : null;
      const nav = state.nav && state.nav.state === 'ok' ? state.nav.nav : null;
      const free = nav && nav.free ? nav.free : s ? s.free : null;
      const steer = steerNow(now);
      const bars = drawBars(free, steer ? steer.bias : null);
      const parts = [];
      parts.push(bars ? 'Bars: free floor in nine slices, tall is clear.' : 'Free floor: no reading' + (state.nav && state.nav.reason ? ' (' + state.nav.reason + ')' : '') + '.');
      if (nav && nav.floor_seen === false) parts.push('The car does not see floor in front of it.');
      parts.push(steer ? 'Purple mark: Kev says go ' + leanWords(steer.bias) + ', pace ' + steer.pace + '.' : 'No steer in force.');
      camNote.textContent = parts.join(' ');
    }

    function drawMotors(now) {
      const roamPart = state.overview && state.overview.roam;
      const s = roamPart && roamPart.status;
      const live = Boolean(s && roamPart.state === 'live');
      const max = state.overview && state.overview.lease && num(state.overview.lease.speed_ceiling) ? state.overview.lease.speed_ceiling : SPEED_MAX;
      ['left', 'right'].forEach((side) => {
        const bar = live ? wheelBar(s[side], max) : null;
        wheels[side].fill.style.width = (bar ? bar.pct : 0) + '%';
        wheels[side].fill.dataset.dir = bar ? bar.dir : 'stopped';
        wheels[side].words.textContent = bar ? s[side] + ' (' + bar.dir + ')' : 'not known';
      });
      clear(motorFacts);
      const row = (name, value) => { motorFacts.append(h('div', {class: 'emb-muted', text: name}), h('div', {text: value})); };
      if (!s) row('Wheel commands', 'missing: the car sends them only while a window is open');
      else if (!live) row('Wheel commands', 'missing: last heard ' + ageWords(roamPart.age_s));
      else row('Wheel commands', 'heard ' + ageWords(roamPart.age_s) + ', out of ' + max);
      const nav = state.nav && state.nav.state === 'ok' ? state.nav.nav : null;
      const shift = nav && num(nav.shift_px) ? nav.shift_px : live && num(s.shift_px) ? s.shift_px : null;
      row('Is it moving? (camera shift)', shift === null ? 'not measured' : shift.toFixed(1) + ' px between frames (not calibrated: it does not prove the car moves)');
      row('Times stuck', live ? String(s.stuck_count) : 'not known');
      row('Times it backed out', live ? String(s.escapes) : 'not known');
      row('Roam stretches stored', live ? String(s.segments_stored) : 'not known');
      const inUse = state.overview && state.overview.paces_in_use;
      row('Pace speeds the car uses', inUse && inUse.paces
        ? Object.keys(inUse.paces).map((k) => k + ' ' + inUse.paces[k]).join(', ') + ' · said ' + ageWords(inUse.age_s)
        : 'missing: the car says them when a window opens');
      const answer = state.overview && state.overview.last_car_answer;
      if (answer && answer.reply) {
        row("The car's last answer", answer.reply.op.replace(/_/g, ' ') + ': ' + (answer.reply.ok ? 'done' : 'no, ' + answer.reply.reason) + detailWords(answer.reply) + ' · ' + ageWords(answer.age_s));
      }
    }

    function drawRoam(now) {
      const o = state.overview;
      if (!o) { roamLine.textContent = ''; return; }
      const lines = [];
      if (o.orion_stopped_last_roam) lines.push('Orion stopped the last roam.');
      else if (o.last_roam_end_unreadable) lines.push('How the last roam ended could not be read, so whether Orion stopped it is not known.');
      else if (o.last_roam_end && o.last_roam_end.end) lines.push('The last roam ended because ' + (END_WORDS[o.last_roam_end.end.reason] || o.last_roam_end.end.reason) + ' (' + ageWords(ageOf(o.last_roam_end.end.at, now)) + ').');
      const s = o.roam && o.roam.status;
      if (roamRunning(o.roam) && s.intent) lines.push('Running now: "' + s.intent + '"' + (s.ends_at ? ', ' + spanWords(Math.max(0, (Date.parse(s.ends_at) - now) / 1000)) + ' left.' : '.'));
      roamLine.textContent = lines.join(' ');
      const paces = o.pace_speeds || {};
      clear(marks);
      // Every other mark sits a row lower, so two close speeds do not print over each other.
      (paces.marks || []).forEach((mark, i) => marks.append(h('span', {style: 'left:' + (mark.speed / SPEED_MAX * 100) + '%;top:' + (i % 2 ? 15 : 0) + 'px', text: mark.word + ' ' + mark.speed})));
      marksNote.textContent = paces.state === 'ok' ? 'Marks: the speeds the car uses for each pace.'
        : paces.state === 'single_move_only' ? 'Marks: the two single-move speeds. The roam pace speeds are not in this build yet.'
        : 'Pace speeds are missing' + (paces.reason ? ': ' + paces.reason : '') + '.';
    }

    function drawSensors(now) {
      const o = state.overview;
      clear(leafList);
      const carState = o && o.car && o.car.state;
      LEAVES.forEach(([key, label]) => {
        const words = carState ? leafWords(carState[key], now) : {tone: 'off', text: 'not known: the car has not been heard from'};
        leafList.append(h('div', {text: label}), h('div', {class: 'emb-fact', data: {tone: words.tone}}, [h('span', {class: 'emb-dot'}), h('span', {text: words.text})]));
        const value = carState && carState[key] && carState[key].value;
        if (value && typeof value === 'object') {
          Object.keys(value).filter((k) => ['string', 'number', 'boolean'].includes(typeof value[k])).forEach((k) => {
            leafList.append(h('div', {class: 'emb-muted', text: '   ' + k.replace(/_/g, ' ')}), h('div', {class: 'emb-muted', text: String(value[k])}));
          });
        }
      });
      clear(roomList);
      const rooms = (o && o.rooms) || {};
      [['cabinet', 'Cabinet'], ['cabinet_sound', 'Cabinet sound'], ['cabinet_cooling', 'Cabinet cooling'], ['office', 'Office'], ['closet', 'Closet']].forEach(([key, label]) => {
        const room = rooms[key];
        const st = room ? roomState(room) : {tone: 'off', text: 'not read yet'};
        roomList.append(h('div', {class: 'emb-fact', style: 'margin-top:6px', data: {tone: st.tone, room: key}}, [h('span', {class: 'emb-dot'}), h('b', {text: label}), h('span', {text: st.text})]));
        const rows = room && room.state === 'ok' ? roomRows(room.reading) : [];
        if (rows.length) roomList.append(h('div', {class: 'emb-list'}, rows.reduce((kids, r) => kids.concat([h('div', {class: 'emb-muted', text: r.name}), h('div', {text: r.value})]), [])));
      });
    }

    function drawPlan() {
      clear(planList);
      state.plan.forEach((step, i) => {
        planList.append(h('li', {}, [h('span', {text: jogWords(step) + ' '}), button('remove', () => { state.plan.splice(i, 1); drawPlan(); })]));
      });
      if (!state.plan.length) planList.append(h('li', {class: 'emb-muted', text: 'The list is empty. Add a move, or load the ready-made list.'}));
      runButton.disabled = state.running || !state.plan.length;
    }

    function drawResults() {
      clear(resultList);
      state.results.forEach((entry) => {
        const words = entry.res ? resultWords(entry.res) : {tone: 'warn', text: 'sent, waiting for the car'};
        const line = h('div', {class: 'emb-fact', data: {tone: words.tone}}, [h('span', {class: 'emb-dot'}), h('span', {text: jogWords(entry.step) + ': ' + words.text})]);
        const row = h('div', {class: 'emb-row', data: {result: String(entry.n)}}, [line]);
        const actionId = entry.res && entry.res.action_id;
        if (entry.label) row.append(h('span', {class: 'emb-muted', text: entry.label}));
        else if (actionId) {
          row.append(h('span', {text: 'Did it move?'}));
          LABELS.forEach(([value, text]) => row.append(button(text, () => labelMove(entry, value, text))));
        } else if (entry.res && entry.res.answered && entry.res.ok) row.append(h('span', {class: 'emb-muted', text: 'The car gave no move id, so this one cannot be labeled.'}));
        resultList.append(row);
      });
    }

    async function labelMove(entry, value, text) {
      entry.label = 'Saving your label.';
      drawResults();
      const res = await operator(labelBody(entry.res.action_id, value), 'Label');
      if (res && res.answered && res.ok) entry.label = 'You said: ' + text.toLowerCase() + '. Stored.';
      else if (res && !res.error && !res.answered) entry.label = 'You said: ' + text.toLowerCase() + '. The car did not confirm it was stored.';
      else entry.label = null; // not stored: show the buttons again
      drawResults();
    }

    async function runPlan() {
      if (state.running || !state.plan.length) return [];
      state.running = true;
      state.stopRun = false;
      drawPlan();
      const steps = state.plan.slice();
      const base = state.results.length;
      const out = await runSequence(steps, {
        gapMs: Math.min(30, Math.max(1, Number(gap.value) || 3)) * 1000,
        now: () => Date.now(),
        sleep: (ms) => new Promise((resolve) => root.setTimeout(resolve, ms)),
        stopped: () => state.stopRun || !state.open,
        send: (step) => post('/operator', jogBody(step)),
        onStart: (i, step) => { state.results.push({n: base + i, step, res: null, label: null}); drawResults(); say('warn', 'Move ' + (i + 1) + ' of ' + steps.length + ': ' + jogWords(step)); },
        onResult: (i, step, res) => { state.results[base + i].res = res; drawResults(); const w = resultWords(res); say(w.tone, 'Move ' + (i + 1) + ': ' + w.text); },
      });
      state.running = false;
      drawPlan();
      loadHistory();
      return out;
    }

    function drawMoves(now) {
      const at = now || Date.now();
      Array.from(filterRow.children).forEach((b) => b.classList.toggle('on', b.dataset.filter === state.filter));
      clear(movesBody);
      const rows = filterMoves(state.moves, state.filter);
      rows.forEach((row) => {
        const what = row.kind === 'roam' ? 'Roam: ' + (row.intent || 'no intent recorded') + (row.roam_ended_reason ? ' (ended: ' + (END_WORDS[row.roam_ended_reason] || row.roam_ended_reason) + ')' : '')
          : 'Move: ' + (row.status || 'status missing') + (row.reason ? ' (' + row.reason + ')' : '');
        movesBody.append(h('tr', {data: {kind: row.kind, chooser: row.chooser || ''}}, [
          h('td', {text: ageWords(ageOf(row.at, at)), title: row.at}), h('td', {text: chooserWords(row)}), h('td', {class: 'wide', text: what}),
          h('td', {text: speedWords(row)}), h('td', {text: num(row.duration_ms) ? spanWords(row.duration_ms / 1000) : 'not recorded'}),
          h('td', {text: sawWords(row)}), h('td', {text: row.kind === 'roam' ? 'not asked' : row.label ? row.label.replace(/_/g, ' ') : 'none yet'}),
          h('td', {class: 'wide', text: row.why || 'not recorded'}),
        ]));
      });
      const parts = state.movesParts;
      const notes = [];
      if (!parts) notes.push('Past moves have not been read yet.');
      else {
        if (parts.single_moves.state !== 'ok') notes.push('Single moves are missing: ' + (parts.single_moves.reason || parts.single_moves.state) + '.');
        if (parts.roam_segments.state === 'not_there_yet') notes.push('Roam stretches are not stored yet: that table comes with the roam build.');
        else if (parts.roam_segments.state !== 'ok') notes.push('Roam stretches are missing: ' + (parts.roam_segments.reason || parts.roam_segments.state) + '.');
        if (!rows.length && !notes.length) notes.push(state.moves.length ? 'No moves match this filter.' : 'No moves are stored.');
      }
      movesNote.textContent = notes.join(' ');
      olderButton.disabled = !state.nextBefore;
    }

    function drawMind(now) {
      clear(decisionList);
      const newest = state.decisions[0];
      const stored = state.decisionParts && state.decisionParts.stored;
      if (!newest) {
        mindLine.textContent = '';
        decisionList.append(h('div', {class: 'emb-muted', text: 'No choices yet. The planner looks and asks Kev only while a roam runs.'
          + (stored && stored.state === 'not_there_yet' ? ' Stored choices are not there yet: that table comes with the planner build.' : '')}));
      } else {
        mindLine.textContent = newest.chosen_by === 'kev' ? ''
          : 'The planner is running on reflex only, because ' + (PLANNER_WORDS[newest.outcome] || newest.outcome) + '. The car still avoids things by itself.';
        state.decisions.slice(0, 6).forEach((d) => {
          const words = decisionWords(d, now);
          const timings = d.timings_ms && Object.keys(d.timings_ms).length
            ? 'Time taken: ' + Object.keys(d.timings_ms).map((k) => k + ' ' + Math.round(d.timings_ms[k]) + ' ms').join(', ') : 'Time taken: not recorded';
          decisionList.append(h('div', {class: 'emb-decision', data: {decision: d.decision_id}}, [
            h('div', {class: 'emb-fact', data: {tone: words.tone}}, [h('span', {class: 'emb-dot'}), h('span', {text: words.head})]),
            h('div', {text: d.place_refused === true ? 'Orion refused this place. Nothing of the look is kept.' : d.caption ? 'Saw: ' + d.caption : 'Saw: no caption'}),
            h('div', {class: 'emb-muted', text: 'Roam for: ' + d.intent + (d.place_is_new === true ? ' · a new place' : d.place_is_new === false ? ' · a place seen before' : '') + (d.look_sha256 ? ' · frame ' + String(d.look_sha256).slice(0, 8) : ' · no frame kept')}),
            h('ul', {}, (d.options || []).map((o) => h('li', {text: optionWords(o, d)}))),
            h('div', {class: 'emb-muted', text: timings}),
          ]));
        });
      }
      clear(placesBox);
      const p = state.places;
      if (!p) placesBox.append(h('div', {class: 'emb-muted', text: 'Not read yet.'}));
      else if (p.state !== 'ok') placesBox.append(h('div', {class: 'emb-muted', text: p.state === 'not_there_yet' ? 'Not there yet: place memory comes with the planner build.' : 'Missing: ' + (p.reason || p.state) + '.'}));
      else {
        placesBox.append(h('div', {text: num(p.count) ? p.count + (p.count === 1 ? ' place' : ' places') + ' remembered' : 'count missing'}));
        (p.places || []).slice(0, 5).forEach((place) => placesBox.append(h('div', {class: 'emb-muted', text: (place.caption || 'no caption') + ' · seen ' + place.visits + (place.visits === 1 ? ' time' : ' times') + ' · last ' + ageWords(ageOf(place.last_seen_at, now))})));
      }
    }

    function drawAll() {
      const now = Date.now();
      drawTop(now);
      if (!state.open) return;
      drawStrip(now);
      drawCameraNote(now);
      drawMotors(now);
      drawRoam(now);
      drawSensors(now);
      drawMoves(now);
      drawMind(now);
      syncSpeak();
    }

    // ---- reading
    // One overview read at a time. A call that arrives while one is out asks for one more read after
    // it and gets the same promise, so a slow Hub never has a pile of these waiting.
    let readRun = null;
    let readAgain = false;
    function refresh() {
      if (readRun) { readAgain = true; return readRun; }
      readRun = (async () => {
        do {
          readAgain = false;
          try {
            state.overview = await call(API + '/overview', {cache: 'no-store'}, READ_TIMEOUT_MS);
            state.overviewError = null;
          } catch (err) {
            // An unknown state must not keep looking like the last known one.
            state.overview = null;
            state.overviewError = err.message;
            if (pill) { pill.textContent = 'body ?'; pill.hidden = false; }
          }
          drawAll();
        } while (readAgain);
      })().finally(() => { readRun = null; });
      return readRun;
    }
    const poll = () => { if (!doc.hidden && !readRun) refresh(); };

    let historyRun = null;
    function loadHistory() {
      if (!historyRun) historyRun = readHistory().finally(() => { historyRun = null; });
      return historyRun;
    }

    async function readHistory() {
      const [moves, decisions, places] = await Promise.all([
        call(API + '/moves?limit=60', {cache: 'no-store'}, READ_TIMEOUT_MS).catch((err) => ({failed: err.message})),
        call(API + '/decisions?limit=20', {cache: 'no-store'}, READ_TIMEOUT_MS).catch((err) => ({failed: err.message})),
        call(API + '/places?limit=30', {cache: 'no-store'}, READ_TIMEOUT_MS).catch((err) => ({failed: err.message})),
      ]);
      if (moves.failed) state.movesParts = {single_moves: {state: 'unreadable', reason: 'the Hub did not answer (' + moves.failed + ')'}, roam_segments: {state: 'unreadable', reason: 'the Hub did not answer'}};
      else {
        const older = state.moves.filter((m) => moves.moves.length && m.at < moves.moves[moves.moves.length - 1].at);
        state.moves = moves.moves.concat(older);
        state.movesParts = moves.parts;
        if (!older.length) state.nextBefore = moves.next_before;
      }
      if (!decisions.failed) { state.decisions = decisions.decisions; state.decisionParts = decisions.parts; }
      state.places = places.failed ? {state: 'unreadable', reason: 'the Hub did not answer (' + places.failed + ')'} : places;
      drawAll();
    }

    let mapRun = null;
    function loadMap() {
      if (!houseMap) return Promise.resolve();
      if (!mapRun) {
        mapRun = call(API + '/map', {cache: 'no-store'}, READ_TIMEOUT_MS).catch((err) => ({failed: err.message}))
          .then((map) => { houseMap.show(map, Date.now()); }).finally(() => { mapRun = null; });
      }
      return mapRun;
    }

    async function loadOlder() {
      if (!state.nextBefore) return;
      try {
        const page = await call(API + '/moves?limit=60&before=' + encodeURIComponent(state.nextBefore), {cache: 'no-store'}, READ_TIMEOUT_MS);
        const seen = new Set(state.moves.map((m) => m.kind + m.id));
        state.moves = state.moves.concat(page.moves.filter((m) => !seen.has(m.kind + m.id)));
        state.nextBefore = page.next_before;
      } catch (err) {
        say('bad', 'Older moves could not be read: ' + err.message);
      }
      drawMoves();
    }

    // ---- camera loop: runs only while the panel is open and the tab is in view
    let lastUrl = null;
    function showFrame(blob) {
      const urls = root.URL;
      if (!urls || typeof urls.createObjectURL !== 'function') return;
      const next = urls.createObjectURL(blob);
      camImg.src = next;
      if (lastUrl) urls.revokeObjectURL(lastUrl);
      lastUrl = next;
    }

    function frameTime(header) {
      const n = Number(header);
      if (Number.isFinite(n) && n > 0) return n > 1e11 ? n : n * 1000; // seconds or milliseconds since 1970
      const t = Date.parse(header);
      return Number.isFinite(t) ? t : null;
    }

    async function cameraTick() {
      const now = Date.now();
      if (!state.open || doc.hidden || !state.camOn || state.camBusy || now < state.camNextAt) return;
      state.camBusy = true;
      const source = state.camSource;
      try {
        if (source === 'car') {
          const resp = await fetchIn(API + '/camera.jpg', {cache: 'no-store'}, CAMERA_TIMEOUT_MS);
          if (source !== state.camSource) return;
          if (!resp.ok) {
            const why = await resp.json().catch(() => ({}));
            throw new Error(resp.status === 503 ? 'Camera not reachable' : 'The car gave no picture' + (why.reason ? ' (' + why.reason + ')' : ''));
          }
          const stamp = frameTime(resp.headers.get('X-Frame-Ts'));
          showFrame(await resp.blob());
          state.camFrameAt = stamp;
          state.camDown = null;
          camMsg.hidden = true;
          state.camNextAt = now + CAMERA_MS;
        } else {
          const meta = await call('/api/vision/frames/latest?stream_id=' + encodeURIComponent(source), {cache: 'no-store'}, CAMERA_TIMEOUT_MS);
          if (source !== state.camSource) return;
          if (meta.available === false) throw new Error('No frame from this camera (' + (meta.reason || 'no reason given') + ')');
          const resp = await fetchIn('/api/vision/frames/latest/image?stream_id=' + encodeURIComponent(source) + '&t=' + now, {cache: 'no-store'}, CAMERA_TIMEOUT_MS);
          if (!resp.ok) throw new Error('No frame from this camera (HTTP ' + resp.status + ')');
          showFrame(await resp.blob());
          camMsg.hidden = !meta.stale;
          camMsg.textContent = meta.stale ? 'Old picture: ' + ageWords(meta.age_sec) : '';
          camNote.textContent = 'This camera: frame ' + ageWords(meta.age_sec) + (meta.stale ? ' (not live)' : '') + '.';
          state.camNextAt = now + OTHER_CAMERA_MS;
        }
      } catch (err) {
        if (source === state.camSource) {
          state.camDown = err.message;
          state.camFrameAt = null;
          camMsg.hidden = false;
          camMsg.textContent = err.message + '. Trying again every 2 s.';
          state.camNextAt = now + CAMERA_RETRY_MS;
        }
      } finally {
        state.camBusy = false;
      }
    }

    let navBusy = false;
    async function navTick() {
      if (navBusy || !state.open || doc.hidden || !state.camOn || state.camSource !== 'car') return;
      navBusy = true;
      try {
        state.nav = await call(API + '/nav', {cache: 'no-store'}, READ_TIMEOUT_MS);
      } catch (err) {
        state.nav = {state: 'unreachable', reason: 'the Hub did not answer (' + err.message + ')'};
      } finally {
        navBusy = false;
      }
      const now = Date.now();
      drawCameraNote(now);
      drawMotors(now);
      drawFrameFact(now);
    }

    // ---- talk: the same thread and the same socket as the Hub chat
    function syncChat() {
      const rows = mirrorRows(byId('conversation'));
      const key = rows.length + '|' + rows.reduce((sum, row) => sum + row.text.length, 0) + (rows.length ? rows[rows.length - 1].sender : '');
      if (key === chatBox.dataset.key) return;
      const atBottom = chatBox.scrollHeight - chatBox.scrollTop - chatBox.clientHeight < 40;
      chatBox.dataset.key = key;
      clear(chatBox);
      if (!rows.length) chatBox.append(h('p', {class: 'emb-muted', text: 'No messages in the Hub chat yet.'}));
      rows.forEach((row) => chatBox.append(h('p', {}, [h('b', {text: row.sender + ': ', data: {who: row.sender}}), h('span', {text: row.text})])));
      if (atBottom || !chatBox.dataset.seen) chatBox.scrollTop = chatBox.scrollHeight;
      chatBox.dataset.seen = '1';
    }

    // ---- who is at the car
    let doorBusy = false;
    let doorDrive = null; // the drive this page shows: a choice is for that one
    let doorTurn = 0; // a read that started before her press does not draw over it
    function drawDoor(door) {
      doorBox.hidden = !door.on;
      carMicNote.textContent = door.on ? CAR_MIC_AT_DOOR : CAR_MIC_HERS;
      if (!door.on) return;
      doorDrive = door.drive || null;
      ['just_me', 'name', 'unknown'].forEach((value) => { doorBits[value].checked = door.live && door.who === value; doorBits[value].disabled = !door.live; });
      doorKeep.disabled = !door.live;
      doorKeep.checked = door.live && !door.keep;
      if (doc.activeElement !== doorName) doorName.value = door.who === 'name' ? door.name || '' : '';
      doorNote.textContent = doorWords(door);
      clear(doorLines);
      (door.lines || []).forEach((line) => doorLines.append(h('p', {}, [h('b', {text: doorWho(line) + ': '}), h('span', {text: line.content})])));
      doorLines.hidden = !(door.lines || []).length;
      clear(doorUnsaid);
      (door.unsaid || []).forEach((line) => doorUnsaid.append(h('p', {}, [h('b', {text: 'For you, not said aloud: '}), h('span', {text: line.content})])));
      doorUnsaid.hidden = !(door.unsaid || []).length;
      if (!doorUnsaid.hidden) doorUnsaid.append(h('p', {class: 'emb-muted', text: 'Who was at the car had changed, or somebody spoke. These lines go away after 10 minutes.'}));
    }

    async function doorTick() {
      if (doorBusy || !state.open || doc.hidden) return;
      doorBusy = true;
      const turn = doorTurn;
      try {
        const door = await call(API + '/car-door', {cache: 'no-store'}, READ_TIMEOUT_MS);
        if (turn === doorTurn) drawDoor(door);
      } catch (err) {
        if (turn === doorTurn) doorNote.textContent = 'Not known who is set for the car: the Hub did not answer (' + err.message + ').';
      } finally {
        doorBusy = false;
      }
    }

    async function chooseDoor(body) {
      const turn = (doorTurn += 1);
      try {
        const door = await post('/car-door', {drive: doorDrive, ...body});
        if (turn !== doorTurn) return;
        drawDoor(door);
        if (door.saved === false) doorNote.textContent += ' It holds until the Hub restarts.';
        if (door.told === false) doorNote.textContent += ' The answer that Orion is working on now may still be stored: the service that runs it did not confirm.';
      } catch (err) {
        if (turn !== doorTurn) return;
        await doorTick();
        doorNote.textContent = err.message;
      }
    }
    doorBits.just_me.addEventListener('change', () => chooseDoor({who: 'just_me'}));
    doorBits.unknown.addEventListener('change', () => chooseDoor({who: 'unknown'}));
    doorBits.name.addEventListener('change', () => { doorNote.textContent = 'Type the name, then press Set the name.'; doorName.focus(); });
    doorKeep.addEventListener('change', () => chooseDoor({keep: !doorKeep.checked}));

    async function sendChat() {
      const text = chatInput.value.trim();
      if (!text) return;
      const chat = root.OrionHubChat;
      if (!chat) { chatNote.textContent = 'This page is older than the Hub. Reload it to talk from here.'; return; }
      if (!chat.ready()) { chatNote.textContent = 'Not sent: Orion is still answering, or the chat is not connected. Try again in a moment.'; return; }
      chatInput.value = '';
      chatNote.textContent = '';
      try {
        await chat.say(text, undefined, undefined, SURFACE);
      } catch (err) {
        chatInput.value = text;
        chatNote.textContent = 'Not sent (' + err.message + ').';
      }
      syncChat();
    }

    function micDown(event) {
      event.preventDefault();
      const chat = root.OrionHubChat;
      if (!chat || typeof chat.startTalking !== 'function') { chatNote.textContent = 'This page is older than the Hub. Reload it to use the mic from here.'; return; }
      micButton.classList.add('on');
      micButton.textContent = 'Listening. Let go to send.';
      chat.startTalking(SURFACE);
    }
    function micUp() {
      if (!micButton.classList.contains('on')) return;
      micButton.classList.remove('on');
      micButton.textContent = 'Hold to talk';
      root.OrionHubChat.stopTalking();
    }
    micButton.addEventListener('pointerdown', micDown);
    micButton.addEventListener('pointerup', micUp);
    micButton.addEventListener('pointercancel', micUp);
    micButton.addEventListener('pointerleave', micUp);
    micButton.addEventListener('contextmenu', (event) => event.preventDefault()); // a long press on a phone
    chatInput.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); sendChat(); }
    });

    function syncSpeak() {
      const main = byId('textToSpeechToggle');
      speakBox.disabled = !main;
      if (main) speakBox.checked = main.checked;
    }
    speakBox.addEventListener('change', () => {
      const main = byId('textToSpeechToggle');
      if (!main) return;
      main.checked = speakBox.checked;
      main.dispatchEvent(new root.Event('change', {bubbles: true}));
    });

    function toggleListen() {
      const lib = root.OrionCabinetLiveAudio;
      if (state.listening) { state.listening.stop(); state.listening = null; listenButton.textContent = 'Listen to the cabinet mic'; listenNote.textContent = 'Stopped.'; return; }
      const Ctx = root.AudioContext || root.webkitAudioContext;
      if (!lib || typeof lib.createCabinetLiveAudio !== 'function' || !Ctx) { listenNote.textContent = 'Live sound is not available on this page.'; return; }
      const ctx = new Ctx();
      state.listening = lib.createCabinetLiveAudio({
        getContext: () => ctx,
        onStatus: (status, text) => {
          listenNote.textContent = {connecting: 'Connecting.', live: 'Live.', stopped: 'Stopped.', error: 'Not available: ' + text}[status] || status;
          if (status === 'error' || status === 'stopped') { state.listening = null; listenButton.textContent = 'Listen to the cabinet mic'; }
        },
      });
      listenButton.textContent = 'Stop listening';
      state.listening.start();
    }

    // ---- open and close
    const timers = [];
    function every(ms, fn) { timers.push(root.setInterval(fn, ms)); }

    function open() {
      if (modal.parentElement !== doc.body) doc.body.appendChild(modal);
      modal.classList.remove('hidden');
      modal.setAttribute('aria-hidden', 'false');
      if (!state.open) {
        state.open = true;
        every(OVERVIEW_MS, poll);
        every(HISTORY_MS, () => { if (!doc.hidden && !historyRun) loadHistory(); });
        every(MAP_MS, () => { if (!doc.hidden && !mapRun) loadMap(); });
        every(CAMERA_MS, cameraTick);
        every(NAV_MS, navTick);
        every(CHAT_SYNC_MS, syncChat);
        every(DOOR_MS, doorTick);
        every(1000, () => { if (!doc.hidden) drawTop(Date.now()); });
      }
      drawPlan();
      syncChat();
      syncSpeak();
      doorTick();
      stripScroll.scrollLeft = stripScroll.scrollWidth;
      cameraTick();
      return Promise.all([refresh(), loadHistory(), loadMap()]);
    }

    function close() {
      modal.classList.add('hidden');
      modal.setAttribute('aria-hidden', 'true');
      state.open = false;
      while (timers.length) root.clearInterval(timers.pop());
      if (state.listening) toggleListen();
      micUp();
    }

    openButton.addEventListener('click', open);
    const closeButton = byId('embodimentModalClose');
    if (closeButton) closeButton.addEventListener('click', close);
    const backdrop = byId('embodimentModalBackdrop');
    if (backdrop) backdrop.addEventListener('click', close);
    doc.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && state.open) close();
    });
    doc.addEventListener(CHAT_EVENT, () => { if (state.open) syncChat(); });
    // Hub has her words. The answer can take minutes, so say that they arrived.
    doc.addEventListener(HEARD_EVENT, (event) => {
      const words = event.detail && event.detail.surface === 'car' ? 'Hub got your words from the car.' : 'Hub got your words.';
      chatNote.textContent = words;
      root.setTimeout(() => { if (chatNote.textContent === words) chatNote.textContent = ''; }, HEARD_NOTE_MS);
    });
    doc.addEventListener('visibilitychange', () => { if (!doc.hidden) { refresh(); if (state.open) cameraTick(); } });
    // The pill on the button keeps up while the panel is closed.
    root.setInterval(() => { if (!state.open) poll(); }, PILL_MS);
    refresh();
    return {open, close, refresh, loadHistory, runPlan, operator, startRoam, syncChat, state};
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount, {once: true});
    else mount();
  }
  const api = {
    ageWords, spanWords, linkWords, ownerWords, leafWords, leaseWords, roamWords, roamRunning, pillText, freeBars,
    leanPct, leanWords, wheelBar, jogWheels, jogBody, jogWords, stallList, resultWords, runSequence, labelBody, doorWords, doorWho,
    filterMoves, sawWords, stopHoldWords, speedWords, chooserWords, timelineMarks, timelineItems, mirrorRows, roomRows, roomState,
    decisionWords, optionWords, confirmStartText, mount, CHAT_EVENT, STALL_SPEEDS,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window === 'undefined' ? globalThis : window);
