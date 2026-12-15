/* Browser terminal for one Claude session in tmux. Output arrives as binary frames;
 * keystrokes go back as text frames; control messages (resize) go as binary frames that
 * start with a NUL byte, so nothing typed or pasted can ever be read as one. */
(function () {
  'use strict';
  const name = new URLSearchParams(location.search).get('s') || '';
  document.getElementById('name').textContent = name;
  document.title = name + ' · Claude';
  const state = document.getElementById('state');
  const term = new Terminal({ cursorBlink: true, fontSize: 14, scrollback: 10000, allowProposedApi: true,
    theme: { background: '#04060d', foreground: '#dfe6ff' } });
  const fit = new FitAddon.FitAddon();
  term.loadAddon(fit);
  term.open(document.getElementById('term'));
  fit.fit();
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const token = document.querySelector('meta[name="term-token"]').content;
  const url = proto + '//' + location.host + '/term/ws?s=' + encodeURIComponent(name) + '&t=' + encodeURIComponent(token) + '&rows=' + term.rows + '&cols=' + term.cols;
  const control = (obj) => { const b = new TextEncoder().encode(JSON.stringify(obj)); const f = new Uint8Array(b.length + 1); f.set(b, 1); return f; };
  const ws = new WebSocket(url);
  ws.binaryType = 'arraybuffer';
  window.__term = { term, ws, received: 0 };
  ws.onopen = () => { state.textContent = 'connected'; state.className = 'ok'; term.focus(); };
  ws.onmessage = (ev) => {
    const data = typeof ev.data === 'string' ? ev.data : new Uint8Array(ev.data);
    window.__term.received += data.length;
    term.write(data);
  };
  ws.onclose = (ev) => {
    state.textContent = 'disconnected' + (ev.reason ? ': ' + ev.reason : '') + ' (the session may still be running; reload the page to reconnect)';
    state.className = 'off';
  };
  term.onData((d) => { if (ws.readyState === 1) ws.send(d); });
  term.onResize(({ rows, cols }) => { if (ws.readyState === 1) ws.send(control({ resize: [rows, cols] })); });
  window.addEventListener('resize', () => fit.fit());
})();
