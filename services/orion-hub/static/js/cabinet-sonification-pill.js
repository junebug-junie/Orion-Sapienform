// Chat-card Sonification pill: a play toggle and a modal trigger, kept apart on purpose.
// Play starts/stops live cabinet sonification at the instrument's current settings
// WITHOUT opening anything; the modal borrows #cabinetSonification (the biometrics
// Cabinet section's panel -- one copy, never cloned, same pattern as #recallModeControls
// in app.js) so she can see and change every option while sound keeps playing. Opening
// or closing the modal never changes playback; only the pill's Play/Stop, the panel's
// own Listen/Replay/Stop/Pause, the end of a history window, or a sensor dropout do.
// The Cabinet section itself is untouched.
(function (root) {
  'use strict';
  const HOME_MARK_ID = 'sonificationPanelHome';
  // frameFromPayload's own freshness gate: ok payload with age_sec within 5 s.
  const FRESH_SEC = 5;
  // Arming/re-arm cadence while playback is wanted. The sensor poller runs at 1 Hz,
  // so this only checks for a payload the poller already stored; it never fetches.
  const WATCH_MS = 500;
  // Consecutive Listen attempts that had fresh data but never armed (audio blocked).
  const MAX_ARM_ATTEMPTS = 5;
  // How long playback may stay wanted with sensors dark (or history still loading)
  // before the pill gives up out loud: watcher off, wanted cleared, poller stood down,
  // notice + tooltip say why. Measured on a clock, never in ticks: Chrome slows a
  // silent hidden tab's timers to as little as one a minute, where 240 ticks is hours.
  // Without this a sensor lane going dark for a day keeps poll + ambient + cooling
  // running at 1 Hz forever with no consumer (review Q4).
  const GIVE_UP_MS = 120000;
  const NOTICE_STALE = 'Cabinet sensors are not reporting fresh data — playback stays silent until they do.';
  const NOTICE_GAVE_UP = 'Playback gave up — the cabinet sensors have not reported fresh data for at least two minutes. Press Play to try again.';
  // Give-up clears `wanted`, so in this state the button reads "Play" and its title is
  // the play title: one press restarts, and NOTICE_AUDIO's "press Play again" matches
  // what she actually sees (review Q7).
  const NOTICE_HISTORY_LOADING = 'Loading history — playback starts when it lands.';
  const NOTICE_HISTORY_FAILED = 'History did not load — press Play to try again.';
  const NOTICE_AUDIO = 'Playback could not start — press Play again, or Listen in the panel.';

  function mount() {
    const playButton = document.getElementById('sonificationPlay');
    const openButton = document.getElementById('sonificationOpenModal');
    const modalRoot = document.getElementById('sonificationModalRoot');
    const backdrop = document.getElementById('sonificationModalBackdrop');
    const closeButton = document.getElementById('sonificationModalClose');
    const modalBody = document.getElementById('sonificationModalBody');
    const notice = document.getElementById('sonificationModalNotice');
    if (!playButton || !openButton || !modalRoot || !modalBody) return null;

    let holding = false;
    let watchTimer = null;
    // The one fact the pill owns: she wants sound. It survives the modal opening and
    // closing, which is the whole point of splitting play from the modal. Her Stop --
    // on the pill or in the panel -- clears it, so a deliberate stop sticks.
    let wanted = false;
    let armAttempts = 0;
    // Set by the running watcher: re-check now if it is waiting on sensors.
    let checkSensors = null;
    // Why playback is silent right now, for the button's tooltip: the row has no room
    // for a sentence, and the modal notice only exists while the modal is open.
    let silenceReason = '';
    // Set when the watcher gave up (sensors dark / audio refused): the want is cleared,
    // so without this the tooltip would lose the reason exactly when she most wants to
    // know it -- a give-up must be visible, not something to hunt for (review Q4).
    let gaveUpReason = '';

    function panel() {
      return document.getElementById('cabinetSonification');
    }

    // On screen = the element and every ancestor are unhidden. Hub hides sections and
    // modal roots with the .hidden utility, so this is the contract both this pill and
    // the poller's own guard use; layout-based checks (getClientRects) never see a hit
    // under node:test, where there is no renderer.
    function onScreen(el) {
      for (let node = el; node; node = node.parentElement) {
        if (node.hidden || (node.classList && node.classList.contains('hidden'))) return false;
      }
      return true;
    }

    function borrowIntoModal() {
      const host = panel();
      if (!host || host.parentElement === modalBody) return;
      // Mark the exact home slot so giveBack restores it wherever it was, even if
      // another view moved it.
      let mark = document.getElementById(HOME_MARK_ID);
      if (!mark) {
        mark = root.document.createElement('span');
        mark.id = HOME_MARK_ID;
        mark.hidden = true;
        host.parentNode.insertBefore(mark, host);
      }
      modalBody.appendChild(host);
      holding = true;
    }

    function giveBack() {
      const host = panel();
      if (!host) return;
      const mark = document.getElementById(HOME_MARK_ID);
      if (mark && mark.parentNode) mark.parentNode.insertBefore(host, mark);
      else {
        const section = root.document.getElementById('cabinet');
        if (section) section.appendChild(host);
      }
      if (mark) mark.remove();
      holding = false;
    }

    function freshPayload() {
      const p = root.OrionCabinetSensors && root.OrionCabinetSensors.getLatest
        ? root.OrionCabinetSensors.getLatest()
        : null;
      if (!p || p.ok !== true || typeof p.age_sec !== 'number' || !(p.age_sec >= 0) || p.age_sec > FRESH_SEC) return null;
      if (!p.snapshot || String(p.snapshot.status || '').toLowerCase() !== 'ok') return null;
      return p;
    }

    // The poller keeps the last good payload on a fetch error, so getLatest() can look
    // fresh (its age_sec is from fetch time) while its own readings have aged out. Ask
    // the instrument's own mapping: a payload with no playable voice is sensors dark,
    // not an audio failure, and must not spend the Listen-attempt budget.
    function playable(payload) {
      const sound = root.OrionCabinetSound;
      if (!sound || !sound.frameFromPayload || !sound.mapFrame) return true;
      return sound.mapFrame(sound.frameFromPayload(payload)).some((t) => t.enabled);
    }

    // The modal's notice line carries the full sentence when open; the pill can only
    // say why in a tooltip, so both get set from one place.
    function setNotice(full, short) {
      silenceReason = full ? short : '';
      if (notice) {
        notice.textContent = full || '';
        notice.hidden = !full;
      }
      renderPlay();
    }

    // The play button is a live readout of the instrument, not just of `wanted`:
    // gray Play -> amber Stop (wanted, no sound yet) -> emerald Stop (sound running).
    // Class strings are set wholesale so jsdom sees exactly what the browser does.
    const IDLE_CLASSES = ['text-gray-300', 'hover:text-white', 'hover:bg-gray-800'];
    const WAITING_CLASSES = ['text-amber-200', 'bg-amber-500/10'];
    const PLAYING_CLASSES = ['text-emerald-200', 'bg-emerald-500/10'];
    function renderPlay() {
      const instrument = root.OrionCabinetSonification;
      // Emerald certifies audible, not armed: a running AudioContext with at least one
      // unmuted voice (Instrument.audible). Stubs without the getter fall back to
      // armed||starting. Wanted-but-silent (muted everything, suspended context) stays
      // amber and says so -- "playing" over silence would be a lie (review Q6).
      const playing = !!(instrument && (typeof instrument.audible === 'boolean'
        ? instrument.audible
        : (instrument.armed || instrument.starting)));
      // The button reflects the instrument even when sound started without it --
      // Listen in the Cabinet subtab, or a watcher arm -- so it never reads "Play"
      // while my cabinet is audible; pressing it then stops rather than re-plays
      // (review Q2).
      // `armed` counts too: a running instrument with every voice muted is silent, but
      // the button must still offer Stop, not a Play that changes nothing.
      const armed = !!(instrument && instrument.armed);
      const on = wanted || playing || armed || !!(instrument && instrument.starting);
      const why = silenceReason || (armed ? 'every voice is muted or silent' : '');
      playButton.setAttribute('aria-pressed', String(on));
      const label = document.getElementById('sonificationPlayLabel');
      if (label) label.textContent = on ? 'Stop' : 'Play';
      // The swap rides the .hidden utility class, not the hidden attribute: `hidden`
      // is an HTMLElement property that SVG elements do not implement, so setting it
      // on an <svg> is a JS expando that never touches the DOM (caught by the live
      // browser eval -- the stop square stayed invisible with the attribute "off").
      const iconPlay = document.getElementById('sonificationIconPlay');
      const iconStop = document.getElementById('sonificationIconStop');
      if (iconPlay) iconPlay.classList.toggle('hidden', on);
      if (iconStop) iconStop.classList.toggle('hidden', !on);
      playButton.classList.remove(...IDLE_CLASSES, ...WAITING_CLASSES, ...PLAYING_CLASSES);
      playButton.classList.add(...(playing ? PLAYING_CLASSES : on ? WAITING_CLASSES : IDLE_CLASSES));
      playButton.title = playing
        ? 'Cabinet sonification is playing — press to stop'
        : on
          ? `Wanted, not playing${why ? ': ' + why : ''} — press to stop`
          : gaveUpReason
            ? `Playback gave up (${gaveUpReason}) — press Play to try again`
            : 'Play the cabinet instrument live, at its current settings';
    }

    function stopWatch() {
      if (watchTimer !== null) { root.clearInterval(watchTimer); watchTimer = null; }
      checkSensors = null;
    }

    // Give up out loud instead of waiting forever: clear the want, end the watcher,
    // stand the poller down when nothing else consumes it, and say why in the notice
    // and the tooltip. The button falls back to "Play", so "press Play again" is one
    // press, not two (reviews Q4/Q7).
    function giveUp(full, short) {
      wanted = false;
      stopWatch();
      gaveUpReason = short;
      const instrument = root.OrionCabinetSonification;
      if (instrument) instrument.stop(short === 'sensors dark' ? 'Sensors dark too long' : 'Playback could not start');
      standDownPollerIfUnused();
      setNotice(full, short);
    }

    // With nothing wanting sound and the Cabinet section off screen, the poller has
    // no consumer left -- stand it down. Used by Stop, close, and every give-up.
    function standDownPollerIfUnused() {
      const panelEl = panel();
      if (!holding && !(panelEl && onScreen(panelEl)) && root.OrionCabinetSensors) {
        root.OrionCabinetSensors.deactivate();
      }
    }

    // Pressing Listen needs a fresh payload or tick() stops within one beat, so arm
    // only once activateLatest()'s poll has landed one. This watcher runs for as long
    // as playback is wanted -- modal open or not: it retries the first arm instead of
    // giving up after a few seconds, and re-arms if a sensor dropout stops playback
    // underneath her. Her Stop clears `wanted`, which ends the watcher, so a
    // deliberate stop sticks wherever she pressed it. The retry is bounded: sensors
    // dark for GIVE_UP_MS of real time gives up loudly -- notice, tooltip, poller
    // stood down -- rather than polling forever with no consumer (review Q4).
    function watchInstrument(instrument) {
      stopWatch();
      armAttempts = 0;
      // What playback is waiting for and since when. A different wait, or progress,
      // starts the clock again.
      let waitingFor = '', waitingSince = 0;
      let lastLook = root.performance.now(), deferred = false;
      const waitedTooLong = (what) => {
        const now = root.performance.now();
        if (waitingFor !== what) { waitingFor = what; waitingSince = now; deferred = false; }
        return now - waitingSince >= GIVE_UP_MS;
      };
      let historyRequested = !!instrument.history;
      let historyStarted = false;
      const tick = (fromPoll = false) => {
        const late = root.performance.now() - lastLook > FRESH_SEC * 1000;
        lastLook = root.performance.now();
        if (!wanted) { stopWatch(); return; }
        // History playback runs on its buffer, not the live feed: listen() there
        // refuses until the window lands ('No calibrated history available'), so ask
        // for it once and judge the arm by the buffer, never by sensor freshness.
        if (instrument.mode === 'history') {
          if (!instrument.history && !historyRequested) {
            historyRequested = true;
            const sensors = root.OrionCabinetSensors;
            // Nothing to ask means no window will ever land.
            if (!sensors || !sensors.ensureSensorHistory) { giveUp(NOTICE_HISTORY_FAILED, 'history did not load'); return; }
            sensors.ensureSensorHistory();
          }
          // A slow history load is not an audio failure, so it spends no attempts. A
          // failed one gives up by name, and one press of Play asks for it again. The
          // fetch has its own timeout (cabinet-sensors.js); the clock here is the backstop.
          if (!instrument.history) {
            if (/unavailable/i.test(instrument.historyNote || '') || waitedTooLong('history')) giveUp(NOTICE_HISTORY_FAILED, 'history did not load');
            else setNotice(NOTICE_HISTORY_LOADING, 'history is still loading');
            return;
          }
          waitingFor = '';
          // A buffer that ran to its end is a natural finish, not a dropout: re-arming
          // would replay it forever. The want ends with it; a want left behind with no
          // watcher would read amber Stop and ignore a switch back to live.
          if (instrument.finished && historyStarted) {
            wanted = false;
            stopWatch();
            standDownPollerIfUnused();
            setNotice('Historical playback finished — press Play, or Replay in Options, to hear it again.', 'historical playback finished');
            return;
          }
          if (instrument.starting) return; // not a confirmed arm: a slow failure still counts
          if (instrument.armed) { historyStarted = true; setNotice('', ''); armAttempts = 0; return; }
          if (armAttempts >= MAX_ARM_ATTEMPTS) { giveUp(NOTICE_AUDIO, 'audio would not start'); return; }
          armAttempts += 1;
          historyStarted = true;
          setNotice('', '');
          instrument.listen();
          renderPlay(); // listen() sets `starting` synchronously; show it right away
          return;
        }
        // Live mode needs the feed: switching back from history (where the poller
        // stood down as unused) re-arms it here rather than waiting out a stale give-
        // up. isActive() keeps this from hammering the API every 500 ms.
        const sensors = root.OrionCabinetSensors;
        if (sensors && sensors.isActive && !sensors.isActive()) ensurePoller();
        const payload = freshPayload();
        if (!payload || !playable(payload)) {
          if (waitedTooLong('sensors')) {
            // A late tick means a slowed-down tab: this wake's poll is still in flight and
            // may bring the sensors back. Let its result decide, once.
            if (!late || fromPoll || deferred) { giveUp(NOTICE_GAVE_UP, 'sensors dark'); return; }
            deferred = true;
          }
          setNotice(NOTICE_STALE, 'sensors are not reporting fresh data');
          return;
        }
        // A confirmed arm clears the budget: it counts *consecutive* failures, so a
        // long session with several transient dropouts never runs out and blames audio.
        // `starting` is not a confirmed arm, so a slow failure still counts.
        waitingFor = '';
        if (instrument.starting) return;
        if (instrument.armed) { setNotice('', ''); armAttempts = 0; return; }
        if (armAttempts >= MAX_ARM_ATTEMPTS) { giveUp(NOTICE_AUDIO, 'audio would not start'); return; }
        armAttempts += 1;
        setNotice('', '');
        instrument.receive(payload);
        instrument.listen();
        renderPlay(); // listen() sets `starting` synchronously; show it right away
      };
      tick();
      if (wanted) {
        watchTimer = root.setInterval(() => tick(), WATCH_MS);
        checkSensors = () => { if (waitingFor === 'sensors') tick(true); };
      }
    }

    // The poller feeds the instrument (cabinet-sensors.js -> receive). While playback
    // is wanted or the modal holds the panel, it must keep running even with the
    // Cabinet section hidden -- that is what lets sound play from a closed chat card.
    function wantsPlayback() { return wanted; }

    // But a wanted session only needs THIS feed while it runs live: a history session
    // plays from its buffer, so keeping 1 Hz latest+ambient+cooling fetches alive for
    // it is waste with no consumer (review Q5). cabinet-sensors.js asks this before
    // deciding whether an off-screen panel stands the poller down; wantsPlayback still
    // guards "don't stop my sound" separately.
    function needsLiveFeed() {
      if (!wanted) return false;
      const instrument = root.OrionCabinetSonification;
      return !instrument || instrument.mode !== 'history';
    }

    function ensurePoller() {
      const sensors = root.OrionCabinetSensors;
      if (!sensors) return;
      // Latest payload only: pill playback runs live settings, so it must not pay for
      // the three history fetches activate() also fires. History loads on demand when
      // she switches the mode select (cabinet-sonification.js -> ensureSensorHistory).
      (sensors.activateLatest || sensors.activate).call(sensors);
      if (root.OrionCabinetSonification && root.OrionCabinetSonification.mode === 'history'
          && sensors.ensureSensorHistory) sensors.ensureSensorHistory();
    }

    function play() {
      const instrument = root.OrionCabinetSonification;
      if (!instrument || wanted) return;
      wanted = true;
      gaveUpReason = '';
      setNotice('', '');
      ensurePoller();
      watchInstrument(instrument);
    }

    function stop(reason) {
      wanted = false;
      gaveUpReason = ''; // her deliberate stop is not a give-up: no stale reason in the tooltip
      stopWatch();
      const instrument = root.OrionCabinetSonification;
      if (instrument) instrument.stop(reason);
      standDownPollerIfUnused();
      setNotice('', '');
    }

    // Listens on the panel node itself, so it hears her in the modal AND in the Cabinet
    // section. Stop or Pause in either place ends the want; otherwise the watcher
    // re-arms the sound she just stopped within half a second. Listen or Replay in the
    // modal is her asking for lasting sound. In the Cabinet section Listen keeps its
    // own rule (it stops when the section hides), so it does not set the want. Any
    // other control changes options only -- it never touches playback intent.
    function onPanelTouch(event) {
      const el = event && event.target && event.target.closest
        ? event.target.closest('button, select, input')
        : null;
      if (!el) return;
      if (el.id === 'cabinetSoundListen' || el.id === 'cabinetSoundReplay') {
        if (holding && !wanted) {
          wanted = true;
          gaveUpReason = '';
          setNotice('', '');
          ensurePoller();
          if (root.OrionCabinetSonification) watchInstrument(root.OrionCabinetSonification);
        }
        return;
      }
      if (el.id === 'cabinetSoundStop' || el.id === 'cabinetSoundPause') {
        wanted = false;
        gaveUpReason = '';
        stopWatch();
        setNotice('', '');
      }
      // Any other control (mode/window/gap selects, mute/solo) changes options only --
      // playback intent is untouched. The select's own binding in cabinet-sonification.js
      // fetches the history buffer when she switches to it; the watcher's history branch
      // arms from that buffer without consulting sensor freshness.
    }

    function open() {
      if (modalRoot.parentElement !== root.document.body) root.document.body.appendChild(modalRoot);
      borrowIntoModal();
      modalRoot.classList.remove('hidden');
      modalRoot.setAttribute('aria-hidden', 'false');
      if (typeof root.syncDebugModalScrollLock === 'function') root.syncDebugModalScrollLock();
      // Any notice stays: opening Options to read why it gave up must not wipe it.
      // The modal is a view: it never starts or stops sound. It does keep the poller
      // alive while open so the borrowed panel shows live readings rather than a
      // frozen last payload.
      ensurePoller();
      if (wanted && root.OrionCabinetSonification && watchTimer === null) {
        watchInstrument(root.OrionCabinetSonification);
      }
      if (openButton) openButton.setAttribute('aria-expanded', 'true');
      renderPlay();
    }

    function close() {
      // The watcher belongs to `wanted`, not to the modal, so it outlives close when
      // she is still playing.
      if (!wanted) stopWatch();
      giveBack();
      modalRoot.classList.add('hidden');
      modalRoot.setAttribute('aria-hidden', 'true');
      if (typeof root.syncDebugModalScrollLock === 'function') root.syncDebugModalScrollLock();
      // Playback is NOT touched here -- that is the point of the split. The poller
      // stands down only when nothing wants it: no playback intent, and the Cabinet
      // section off screen. #cabinet lives inside the biometrics modal (relocated
      // 2026-09-02), and closing that modal leaves the section's own class untouched
      // -- so walk the ancestor chain: any hidden ancestor means off screen. Class
      // based, not layout, so it behaves the same under node:test as in the browser.
      const panelEl = panel();
      const sectionOnScreen = !!(panelEl && onScreen(panelEl));
      if (!wanted && !sectionOnScreen && root.OrionCabinetSensors) root.OrionCabinetSensors.deactivate();
      if (openButton) openButton.setAttribute('aria-expanded', 'false');
      renderPlay();
    }

    playButton.addEventListener('click', () => {
      // The button reads Stop whenever sound is running OR wanted -- so pressing it
      // in either state stops. Sound that started without the pill (Listen in the
      // Cabinet subtab) still stops from here, which is what the label promises
      // (review Q2).
      const instrument = root.OrionCabinetSonification;
      if (wanted || (instrument && (instrument.armed || instrument.starting))) stop('Stopped from pill');
      else play();
    });
    // The panel node moves between the section and the modal; its listener moves too.
    if (panel()) {
      panel().addEventListener('click', onPanelTouch, true);
      // Every step of a seek drag stops the sound; those stops are hers, not audio failures.
      panel().addEventListener('input', (event) => {
        if (event.target && event.target.id === 'cabinetSoundSeek') armAttempts = 0;
      }, true);
    }
    openButton.addEventListener('click', open);
    if (closeButton) closeButton.addEventListener('click', close);
    if (backdrop) backdrop.addEventListener('click', close);
    root.document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !modalRoot.classList.contains('hidden')) close();
    });

    renderPlay();

    return {
      holdsPanel: () => holding,
      isOpen: () => !modalRoot.classList.contains('hidden'),
      isWanted: () => wanted,
      // cabinet-sensors.js asks these before self-deactivating its 1 Hz poller:
      // wantsPlayback = "don't silence my sound", needsLiveFeed = "don't starve my feed".
      wantsPlayback,
      needsLiveFeed,
      play,
      stop,
      open,
      close,
      render: renderPlay,
      // cabinet-sensors.js calls this when a poll ends, good or bad.
      pollSettled: () => { if (checkSensors) checkSensors(); },
    };
  }

  let api = null;
  if (typeof document !== 'undefined') {
    const start = () => { api = mount(); if (api) root.OrionCabinetSonificationPill = api; };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start, {once: true});
    else start();
  }
  // Under node:test the DOM is set up by the harness before require(), so api is live here.
  if (typeof module !== 'undefined' && module.exports) module.exports = {mount, get: () => api};
})(typeof window !== 'undefined' ? window : globalThis);
