// Sonification modal for the chat card's "Sonification" button.
// The instrument (static/js/cabinet-sonification.js) binds every control by global
// element id, so there is exactly one copy: this modal borrows #cabinetSonification
// into its body and gives it back on close -- the same pattern as #recallModeControls
// in app.js. Opening starts live playback at defaults (like pressing Listen in the
// biometrics Cabinet section); closing stops it and puts the instrument back in the
// mode (and, when the Cabinet section is on screen, the playback state) it was in
// before the modal opened. The Cabinet section itself is untouched.
(function (root) {
  'use strict';
  const HOME_MARK_ID = 'sonificationPanelHome';
  // frameFromPayload's own freshness gate: ok payload with age_sec within 5 s.
  const FRESH_SEC = 5;
  // Arming/re-arm cadence while the modal is open. The sensor poller runs at 1 Hz,
  // so this only checks for a payload the poller already stored; it never fetches.
  const WATCH_MS = 500;
  // Consecutive Listen attempts that had fresh data but never armed (audio blocked).
  const MAX_ARM_ATTEMPTS = 5;
  const NOTICE_STALE = 'Cabinet sensors are not reporting fresh data — playback stays silent until they do.';
  const NOTICE_AUDIO = 'Playback could not start — press Listen in the panel.';

  function mount() {
    const openButton = document.getElementById('sonificationOpenModal');
    if (!openButton) return null;
    const modalRoot = document.getElementById('sonificationModalRoot');
    const backdrop = document.getElementById('sonificationModalBackdrop');
    const closeButton = document.getElementById('sonificationModalClose');
    const modalBody = document.getElementById('sonificationModalBody');
    const notice = document.getElementById('sonificationModalNotice');
    if (!modalRoot || !modalBody) return null;

    let holding = false;
    let watchTimer = null;
    // Two different facts, kept apart on purpose: auto-arming stands down (Listen can
    // hand that back), while a real choice she made -- mode, window, Stop -- survives
    // close untouched. Pressing Listen asks for sound, it does not change any state
    // the modal manages, so it clears the stand-down but never the choice.
    let watchOff = false;
    let sheChose = false;
    let armAttempts = 0;
    // What the instrument was doing before the modal opened, so close() can put it back.
    let prior = null;

    function panel() {
      return document.getElementById('cabinetSonification');
    }

    // On screen = the element and every ancestor are unhidden. Hub hides sections and
    // modal roots with the .hidden utility, so this is the contract both this modal and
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

    function setNotice(text) {
      if (!notice) return;
      notice.textContent = text || '';
      notice.hidden = !text;
    }

    function stopWatch() {
      if (watchTimer !== null) { root.clearInterval(watchTimer); watchTimer = null; }
    }

    // Pressing Listen needs a fresh payload or tick() stops within one beat, so arm
    // only once activateLatest()'s poll has landed one. This watcher runs for as long
    // as the modal is open: it retries the first arm instead of giving up after a few
    // seconds, and re-arms if a sensor dropout stops playback underneath it. It stands
    // down the moment she touches the instrument herself, so a deliberate Stop sticks.
    function watchInstrument(instrument) {
      stopWatch();
      armAttempts = 0;
      const tick = () => {
        if (!holding || watchOff) { stopWatch(); return; }
        const payload = freshPayload();
        if (!payload || !playable(payload)) { setNotice(NOTICE_STALE); return; }
        // A confirmed arm clears the budget: it counts *consecutive* failures, so a
        // long session with several transient dropouts never runs out and blames audio.
        if (instrument.armed || instrument.starting) { setNotice(''); armAttempts = 0; return; }
        if (armAttempts >= MAX_ARM_ATTEMPTS) { setNotice(NOTICE_AUDIO); stopWatch(); return; }
        armAttempts += 1;
        setNotice('');
        instrument.receive(payload);
        instrument.listen();
      };
      tick();
      watchTimer = root.setInterval(tick, WATCH_MS);
    }

    // Touching an instrument control is her taking the wheel: auto-arming stands down,
    // so a deliberate Stop (or Pause/Seek/mode change) sticks. The borrowed panel is the
    // modal body's only content, and its controls are exactly button/select/input -- a
    // stray click on its text, status line, or the debug <summary> is not her deciding
    // anything, and must not end recovery for the rest of the session. Pressing Listen
    // hands it back: she wants sound, so auto-recovery resumes with a fresh budget.
    function onPanelTouch(event) {
      const el = event && event.target && event.target.closest
        ? event.target.closest('button, select, input')
        : null;
      if (!el) return;
      if (el.id === 'cabinetSoundListen') {
        // Listen asks for sound; it changes no state the modal manages, so it is not a
        // choice close() must preserve -- and auto-recovery comes back with a fresh
        // budget rather than standing down.
        watchOff = false;
        if (holding && watchTimer === null && root.OrionCabinetSonification) {
          watchInstrument(root.OrionCabinetSonification);
        }
        return;
      }
      // Any other real control (Stop, Pause, Seek, mode/window/gap selects, mute/solo)
      // is a choice of hers that close() must not undo.
      sheChose = true;
      watchOff = true;
      stopWatch();
    }

    function open() {
      if (modalRoot.parentElement !== root.document.body) root.document.body.appendChild(modalRoot);
      borrowIntoModal();
      modalRoot.classList.remove('hidden');
      modalRoot.setAttribute('aria-hidden', 'false');
      if (typeof root.syncDebugModalScrollLock === 'function') root.syncDebugModalScrollLock();
      watchOff = false;
      sheChose = false;
      if (notice) { notice.textContent = ''; notice.hidden = true; }
      const sensors = root.OrionCabinetSensors;
      // Latest payload only: the modal plays live at defaults, so it must not pay for
      // the three history fetches activate() also fires. History loads on demand when
      // she switches the mode select (cabinet-sonification.js -> ensureSensorHistory).
      if (sensors) (sensors.activateLatest || sensors.activate).call(sensors);
      const instrument = root.OrionCabinetSonification;
      if (instrument) {
        prior = {mode: instrument.mode, playing: !!(instrument.armed || instrument.starting)};
        instrument.setMode('live');
        watchInstrument(instrument);
      }
      modalBody.addEventListener('click', onPanelTouch, true);
      modalBody.addEventListener('change', onPanelTouch, true);
      if (openButton) openButton.setAttribute('aria-expanded', 'true');
    }

    function close() {
      stopWatch();
      modalBody.removeEventListener('click', onPanelTouch, true);
      modalBody.removeEventListener('change', onPanelTouch, true);
      const instrument = root.OrionCabinetSonification;
      if (instrument) instrument.stop('Modal closed');
      giveBack();
      modalRoot.classList.add('hidden');
      modalRoot.setAttribute('aria-hidden', 'true');
      if (typeof root.syncDebugModalScrollLock === 'function') root.syncDebugModalScrollLock();
      // The Cabinet section's own poller must not go quiet underneath it: only stand
      // the poller down when that section is not on screen. #cabinet lives inside the
      // biometrics modal (relocated 2026-09-02), and closing that modal leaves the
      // section's own class untouched -- so walk the ancestor chain: any hidden
      // ancestor (the modal root itself) means off screen. Class-based, not layout,
      // so it behaves the same under node:test as in the browser.
      const panelEl = panel();
      const sectionOnScreen = !!(panelEl && onScreen(panelEl));
      if (!sectionOnScreen && root.OrionCabinetSensors) root.OrionCabinetSensors.deactivate();
      // Hand the instrument back the way she had it -- but only if she made no real
      // choice in here (Stop, mode, window, mute...). A state she chose inside the modal
      // is her choice and stays; the restore is for the state the modal itself overrode.
      // Pressing Listen is not a state choice, so it does not block the restore.
      // Playback resumes only where it can actually keep running: the panel is back in a
      // hidden Cabinet section otherwise, and its own visibility observer would stop it
      // again immediately.
      if (instrument && prior && !sheChose) {
        if (prior.mode !== instrument.mode) instrument.setMode(prior.mode);
        const resumable = prior.playing && sectionOnScreen
          && (prior.mode === 'history' || freshPayload());
        setNotice('');
        if (resumable) instrument.listen();
      }
      prior = null;
      if (openButton) openButton.setAttribute('aria-expanded', 'false');
    }

    openButton.addEventListener('click', open);
    if (closeButton) closeButton.addEventListener('click', close);
    if (backdrop) backdrop.addEventListener('click', close);
    root.document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !modalRoot.classList.contains('hidden')) close();
    });

    return {
      holdsPanel: () => holding,
      isOpen: () => !modalRoot.classList.contains('hidden'),
      open,
      close,
    };
  }

  let api = null;
  if (typeof document !== 'undefined') {
    const start = () => { api = mount(); if (api) root.OrionCabinetSonificationModal = api; };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start, {once: true});
    else start();
  }
  // Under node:test the DOM is set up by the harness before require(), so api is live here.
  if (typeof module !== 'undefined' && module.exports) module.exports = {mount, get: () => api};
})(typeof window === 'undefined' ? globalThis : window);
