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
    const action = state === 'off' ? 'on' : 'off';
    const button = `Turn laptop camera ${action}`;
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
