// The laptop camera's off button on the "Orion's Vision" card. GET and POST /api/vision/camera-switch
// (scripts/camera_switch_routes.py). It says "off" only when the laptop confirmed it let the camera go.
(function (root) {
  'use strict';
  const URL = '/api/vision/camera-switch';
  const REFRESH_MS = 60000;
  const EYES = {covered: ', but its shutter is closed', no_frame: ', but it gives no picture'};

  // The status line, and what the one button does next.
  function describe(view) {
    const {state, note, error} = view || {};
    const retry = note === 'failed';
    const action = state === 'off' ? (retry ? 'off' : 'on') : (retry && state === 'on' ? 'on' : 'off');
    const button = retry ? 'Save the note again' : action === 'on' ? 'Turn laptop camera on' : 'Turn laptop camera off';
    let text = {
      off: 'Laptop camera: off.',
      on: `Laptop camera: on${EYES[view && view.eye_state] || ''}.`,
      closing: 'Laptop camera: closing, not off yet.',
    }[state] || 'Laptop camera: no answer from the laptop. It may be asleep or offline.';
    if (error) text = error;
    else if (note === 'stored') text += ' Orion has a note about it.';
    return {text, action, button, warn: Boolean(error)};
  }

  function mount() {
    const button = root.document.getElementById('cameraSwitchButton');
    const line = root.document.getElementById('cameraSwitchStatus');
    if (!button || !line) return null;
    let view = null;
    let busy = false;
    let seq = 0; // a status read that started before a click must not overwrite what the click answered

    function draw() {
      const d = describe(view);
      button.textContent = d.button;
      button.dataset.action = d.action;
      line.textContent = d.text;
      line.classList.toggle('text-amber-300', d.warn);
      line.classList.toggle('text-gray-400', !d.warn);
    }

    async function refresh() {
      if (busy || root.document.hidden) return;
      const mine = ++seq;
      let next = {state: 'unknown'};
      try {
        const res = await root.fetch(URL);
        if (res.ok) next = await res.json();
      } catch (_) { /* unknown */ }
      if (busy || mine !== seq) return;
      // Her "off" was still closing when Hub gave up waiting. It is off now, and Orion has no note yet.
      if (view && view.state === 'closing' && view.error && next.state === 'off') {
        next = {...next, note: 'failed', error: 'The camera is off now. The note to Orion is not saved yet.'};
      }
      // Same state as the click left: keep its sentence (a failed note must stay on screen).
      if (view && view.state === next.state && (view.note || view.error)) return;
      view = next;
      draw();
    }

    async function press() {
      if (busy) return;
      busy = true;
      seq += 1;
      const action = button.dataset.action || 'off';
      button.disabled = true;
      button.textContent = action === 'off' ? 'Turning off…' : 'Turning on…';
      try {
        const res = await root.fetch(URL, {
          method: 'POST', headers: {'Content-Type': 'application/json', 'X-Requested-With': 'orion-hub'},
          body: JSON.stringify({action}),
        });
        const body = await res.json();
        view = res.ok ? body : {state: 'unknown', error: String(body.detail || `Hub answered ${res.status}.`)};
      } catch (_) {
        view = {state: 'unknown', error: `Hub did not answer. The camera may still be ${action === 'off' ? 'on' : 'off'}.`};
      }
      busy = false;
      button.disabled = false;
      draw();
    }

    button.addEventListener('click', press);
    root.document.addEventListener('visibilitychange', refresh);
    root.setInterval(refresh, REFRESH_MS);
    return refresh();
  }

  const api = {describe, mount};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else {
    root.OrionCameraSwitch = api;
    if (root.document.readyState === 'loading') root.document.addEventListener('DOMContentLoaded', mount);
    else mount();
  }
})(typeof window !== 'undefined' ? window : globalThis);
