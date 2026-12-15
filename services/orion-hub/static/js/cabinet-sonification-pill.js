// Chat-card Sonification pill: a play toggle and a modal trigger, kept apart on purpose.
// Play starts/stops live cabinet sonification at the instrument's current settings
// WITHOUT opening anything; the modal borrows #cabinetSonification (the biometrics
// Cabinet section's panel -- one copy, never cloned, same pattern as #recallModeControls
// in app.js) so she can see and change every option while sound keeps playing. Opening
// or closing the modal never changes playback; only the pill's Play/Stop, the panel's
// own Listen/Stop, or a sensor dropout do. The Cabinet section itself is untouched.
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
  const NOTICE_STALE = 'Cabinet sensors are not reporting fresh data — playback stays silent until they do.';
  const NOTICE_AUDIO = 'Playback could not start — press Play again, or Listen in the panel.';
  const NOTICE_HISTORY_LOADING = 'Loading history — playback starts when it lands.';
  const NOTICE_HISTORY_FAILED = 'History did not load — press Play to try again.';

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
    // Why playback is silent right now, for the button's tooltip: the row has no room
    // for a sentence, and the modal notice only exists while the modal is open.
    let silenceReason = '';
    let rendered = '';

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

    function running(instrument) {
      return !!(instrument && (instrument.armed || instrument.starting));
    }

    // The play button is a live readout of the instrument, not just of `wanted`:
    // gray Play -> amber Stop (no sound yet, or every voice silent) -> emerald Stop
    // (audio context running with a voice enabled). Amber Play = gave up, says why.
    // The instrument calls this from its own onChange, so sound that starts or stops
    // elsewhere (the Cabinet section's Listen) shows here too.
    // Class strings are set wholesale so jsdom sees exactly what the browser does.
    const IDLE_CLASSES = ['text-gray-300', 'hover:text-white', 'hover:bg-gray-800'];
    const WAITING_CLASSES = ['text-amber-200', 'bg-amber-500/10'];
    const PLAYING_CLASSES = ['text-emerald-200', 'bg-emerald-500/10'];
    function renderPlay() {
      const instrument = root.OrionCabinetSonification;
      const on = wanted || running(instrument);
      // `armed` is set only once the AudioContext reports running; `starting` is not
      // proof of sound. Targets carry mute and solo, so all-muted is not "playing".
      const armed = !!(instrument && instrument.armed);
      const playing = armed && (!instrument.targets || instrument.targets.some((t) => t.enabled));
      const why = silenceReason ? ': ' + silenceReason : '';
      const title = playing
        ? 'Cabinet sonification is playing — press to stop'
        : armed
          ? 'Running, but every voice is muted or silent — press to stop'
          : on
            ? `Wanted, not playing${why} — press to stop`
            : silenceReason
              ? `Not playing${why} — press to try again`
              : 'Play the cabinet instrument live, at its current settings';
      // History playback fires onChange every 25 ms; only touch the DOM on a change.
      const next = [on, playing, title].join('|');
      if (next === rendered) return;
      rendered = next;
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
      playButton.classList.add(...(playing ? PLAYING_CLASSES : on || silenceReason ? WAITING_CLASSES : IDLE_CLASSES));
      playButton.title = title;
    }

    function stopWatch() {
      if (watchTimer !== null) { root.clearInterval(watchTimer); watchTimer = null; }
    }

    // With nothing wanting sound and the panel off screen, the poller has no consumer
    // left -- stand it down.
    function standDownPoller() {
      const panelEl = panel();
      if (!wanted && !holding && !(panelEl && onScreen(panelEl)) && root.OrionCabinetSensors) {
        root.OrionCabinetSensors.deactivate();
      }
    }

    // Ends the want itself, not just the watcher: one more press of Play is a clean
    // retry, and nothing keeps polling for a sound that is not coming.
    function giveUp(full, short) {
      wanted = false;
      stopWatch();
      standDownPoller();
      setNotice(full, short);
    }

    // Pressing Listen needs a fresh payload or tick() stops within one beat, so arm
    // only once activateLatest()'s poll has landed one. This watcher runs for as long
    // as playback is wanted -- modal open or not: it retries the first arm instead of
    // giving up after a few seconds, and re-arms if a sensor dropout stops playback
    // underneath her. Her Stop clears `wanted`, which ends the watcher, so a
    // deliberate stop sticks wherever she pressed it.
    function watchInstrument(instrument) {
      stopWatch();
      armAttempts = 0;
      let historyRequested = !!instrument.history;
      let historyStarted = false;
      const tick = () => {
        if (!wanted) { stopWatch(); return; }
        // History playback runs on its buffer, not the live feed: listen() there
        // refuses until the window lands ('No calibrated history available'), so ask
        // for it once and judge the arm by the buffer, never by sensor freshness.
        if (instrument.mode === 'history') {
          if (!instrument.history && !historyRequested) {
            historyRequested = true;
            const sensors = root.OrionCabinetSensors;
            if (sensors && sensors.ensureSensorHistory) sensors.ensureSensorHistory();
          }
          // A slow history load is not an audio failure, so it spends no attempts.
          if (!instrument.history) {
            if (/unavailable/i.test(instrument.historyNote || '')) giveUp(NOTICE_HISTORY_FAILED, 'history did not load');
            else setNotice(NOTICE_HISTORY_LOADING, 'history is still loading');
            return;
          }
          if (instrument.starting) return;
          if (instrument.armed) { historyStarted = true; setNotice('', ''); armAttempts = 0; return; }
          // The 60 s window played out: that is the end, not a dropout to re-arm.
          const end = root.OrionCabinetHistory && root.OrionCabinetHistory.DURATION_SEC;
          if (historyStarted && end && instrument.positionSec >= end) { giveUp('', ''); return; }
          if (armAttempts >= MAX_ARM_ATTEMPTS) {
            giveUp(NOTICE_AUDIO, 'audio would not start');
            return;
          }
          armAttempts += 1;
          historyStarted = true;
          setNotice('', '');
          instrument.listen();
          renderPlay(); // listen() sets `starting` synchronously; show it right away
          return;
        }
        const payload = freshPayload();
        if (!payload || !playable(payload)) { setNotice(NOTICE_STALE, 'sensors are not reporting fresh data'); return; }
        // A confirmed arm clears the budget: it counts *consecutive* failures, so a
        // long session with several transient dropouts never runs out and blames audio.
        // `starting` is not a confirmed arm, so a slow failure still counts.
        if (instrument.starting) return;
        if (instrument.armed) { setNotice('', ''); armAttempts = 0; return; }
        if (armAttempts >= MAX_ARM_ATTEMPTS) {
          giveUp(NOTICE_AUDIO, 'audio would not start');
          return;
        }
        armAttempts += 1;
        setNotice('', '');
        instrument.receive(payload);
        instrument.listen();
        renderPlay(); // listen() sets `starting` synchronously; show it right away
      };
      tick();
      if (wanted) watchTimer = root.setInterval(tick, WATCH_MS);
    }

    // The poller feeds the instrument (cabinet-sensors.js -> receive). While playback
    // is wanted or the modal holds the panel, it must keep running even with the
    // Cabinet section hidden -- that is what lets sound play from a closed chat card.
    function wantsPlayback() { return wanted; }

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
      setNotice('', '');
      ensurePoller();
      watchInstrument(instrument);
    }

    function stop(reason) {
      wanted = false;
      stopWatch();
      const instrument = root.OrionCabinetSonification;
      if (instrument) instrument.stop(reason);
      standDownPoller();
      setNotice('', '');
    }

    // Listens on the panel itself, so it hears her in the modal AND in the Cabinet
    // section. Stop or Pause in either place ends the want; otherwise the watcher would
    // re-arm the sound she just stopped within half a second. Listen or Replay in the
    // modal is her asking for lasting sound. In the Cabinet section Listen keeps its
    // own rule (it stops when the section hides), so it does not set the want. Any
    // other control changes options only.
    function onPanelTouch(event) {
      const el = event && event.target && event.target.closest
        ? event.target.closest('button, select, input')
        : null;
      if (!el) return;
      if (el.id === 'cabinetSoundListen' || el.id === 'cabinetSoundReplay') {
        if (holding && !wanted) {
          wanted = true;
          setNotice('', '');
          ensurePoller();
          if (root.OrionCabinetSonification) watchInstrument(root.OrionCabinetSonification);
        }
        return;
      }
      if (el.id === 'cabinetSoundStop' || el.id === 'cabinetSoundPause') {
        wanted = false;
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
      standDownPoller();
      if (openButton) openButton.setAttribute('aria-expanded', 'false');
      renderPlay();
    }

    playButton.addEventListener('click', () => {
      if (wanted || running(root.OrionCabinetSonification)) stop('Stopped from pill');
      else play();
    });
    // The panel node moves between the section and the modal; a listener on it moves too.
    if (panel()) panel().addEventListener('click', onPanelTouch, true);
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
      // cabinet-sensors.js asks this before self-deactivating its 1 Hz poller.
      wantsPlayback,
      play,
      stop,
      open,
      close,
      render: renderPlay,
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
