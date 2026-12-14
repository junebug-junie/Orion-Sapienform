// Sonification modal for the chat card's "Sonification" button.
// The instrument (static/js/cabinet-sonification.js) binds every control by global
// element id, so there is exactly one copy: this modal borrows #cabinetSonification
// into its body and gives it back on close -- the same pattern as #recallModeControls
// in app.js. Opening starts live playback at defaults (like pressing Listen in the
// biometrics Cabinet section); closing stops it. The Cabinet section itself is untouched.
(function (root) {
  'use strict';
  const HOME_MARK_ID = 'sonificationPanelHome';
  // frameFromPayload's own freshness gate: ok payload with age_sec within 5 s.
  const FRESH_SEC = 5;

  function mount() {
    const openButton = document.getElementById('sonificationOpenModal');
    if (!openButton) return null;
    const modalRoot = document.getElementById('sonificationModalRoot');
    const backdrop = document.getElementById('sonificationModalBackdrop');
    const closeButton = document.getElementById('sonificationModalClose');
    const modalBody = document.getElementById('sonificationModalBody');
    if (!modalRoot || !modalBody) return null;

    let holding = false;

    function panel() {
      return document.getElementById('cabinetSonification');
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

    // Pressing Listen needs a fresh payload or tick() stops within one beat, so arm
    // playback only once activate()'s poll has landed one.
    function armPlayback(instrument) {
      let tries = 0;
      const start = (payload) => {
        instrument.receive(payload);
        instrument.listen();
      };
      const immediate = freshPayload();
      if (immediate) { start(immediate); return; }
      const timer = root.setInterval(() => {
        if (!holding || ++tries > 10) { root.clearInterval(timer); return; }
        const payload = freshPayload();
        if (payload) { root.clearInterval(timer); start(payload); }
      }, 300);
    }

    function open() {
      if (modalRoot.parentElement !== root.document.body) root.document.body.appendChild(modalRoot);
      borrowIntoModal();
      modalRoot.classList.remove('hidden');
      modalRoot.setAttribute('aria-hidden', 'false');
      if (typeof root.syncDebugModalScrollLock === 'function') root.syncDebugModalScrollLock();
      const sensors = root.OrionCabinetSensors;
      if (sensors) sensors.activate();
      const instrument = root.OrionCabinetSonification;
      if (instrument) {
        instrument.setMode('live');
        armPlayback(instrument);
      }
      if (openButton) openButton.setAttribute('aria-expanded', 'true');
    }

    function close() {
      const instrument = root.OrionCabinetSonification;
      if (instrument) instrument.stop('Modal closed');
      giveBack();
      modalRoot.classList.add('hidden');
      modalRoot.setAttribute('aria-hidden', 'true');
      // The Cabinet section's own poller must not go quiet underneath it: only stand
      // the poller down when that section is not on screen.
      const section = root.document.getElementById('cabinet');
      if (!sensorsStillNeeded(section) && root.OrionCabinetSensors) root.OrionCabinetSensors.deactivate();
      if (typeof root.syncDebugModalScrollLock === 'function') root.syncDebugModalScrollLock();
      if (openButton) openButton.setAttribute('aria-expanded', 'false');
    }

    function sensorsStillNeeded(section) {
      return !!(section && !section.classList.contains('hidden'));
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
