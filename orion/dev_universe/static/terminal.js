/* Browser terminal for one Claude session in tmux. Output arrives as binary frames;
 * keystrokes go back as text; a JSON {"resize":[rows,cols]} frame keeps tmux sized to the tab. */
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
  const url = proto + '//' + location.host + '/term/ws?s=' + encodeURIComponent(name) + '&rows=' + term.rows + '&cols=' + term.cols;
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
    state.textContent = 'disconnected' + (ev.reason ? ': ' + ev.reason : '') + ' (the session may still be running; reload to reconnect)';
    state.className = 'off';
  };
  term.onData((d) => { if (ws.readyState === 1) ws.send(d); });
  term.onResize(({ rows, cols }) => { if (ws.readyState === 1) ws.send(JSON.stringify({ resize: [rows, cols] })); });
  window.addEventListener('resize', () => fit.fit());
})();
