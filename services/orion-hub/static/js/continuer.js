(function (global) {
  // The continuer: the short soft chime that Hub sends when it has her words, long before Orion's reply. A sound, never speech.
  // This part decides whether the clip may still play. It has no DOM and no audio, so it is unit-testable.
  // app.js owns the playing and gives the hooks:
  //   blockedBy(own)    why no clip may start now ('mic_open', 'voice_off', 'voice_busy'), or null. own: the player holds
  //                     an earlier continuer, which is no reason to stay silent
  //   soundReady()      a promise: can this page make sound now?
  //   play(clip)        start it. app.js asks wanted(id) again just before the first sound, then calls started(id)
  //   cut()             end the clip that is playing
  //   report(message)   tell Hub what happened, once per clip
  // A clip never waits: it plays now or never. A late chime would sound like the start of an answer.
  const LATE_MS = 3000;

  const HANDOVER_MS = 500;

  function createContinuer({ blockedBy, soundReady, play, cut, report, now = () => Date.now(), setTimer = (fn, ms) => global.setTimeout(fn, ms) }) {
    let current = null; // { id, state: 'starting' | 'playing' }
    let inPlayer = null; // { id, over, end }: what app.js was given and has not finished with, also after a cut

    function settle(id, status, reason) {
      report({ type: 'continuer_report', continuer_id: id, status, reason: reason || null });
    }

    function drop(reason) {
      if (!current) return;
      const was = current;
      current = null;
      if (was.state === 'playing') cut(); // it was reported when it started
      else settle(was.id, 'skipped', reason);
    }

    async function receive(frame) {
      const id = frame.continuer_id;
      if (!id || !frame.audio_response) return;
      drop('newer_message');
      const blocked = blockedBy(Boolean(inPlayer));
      if (blocked) { settle(id, 'skipped', blocked); return; }
      const lateAt = now() + (Number(frame.play_within_sec) * 1000 || LATE_MS);
      const mine = { id, state: 'starting', lateAt };
      current = mine;
      const ready = await soundReady();
      if (current !== mine) return;
      // A cut clip ends a moment later. Two clips must never be in the player at once.
      if (inPlayer) await Promise.race([inPlayer.over, new Promise((r) => { setTimer(r, HANDOVER_MS); })]);
      if (current !== mine) return;
      const reason = !ready ? 'autoplay_blocked' : blockedBy(false) || (now() > lateAt ? 'late' : null);
      if (reason) { drop(reason); return; }
      let end;
      const over = new Promise((r) => { end = r; });
      inPlayer = { id, over, end };
      play({ audio_b64: frame.audio_response, meta: frame.tts_meta || null, corr: id, continuer: id });
    }

    return {
      receive,
      drop,
      wanted: (id) => Boolean(current && current.id === id && now() <= current.lateAt),
      started(id) {
        if (!current || current.id !== id) return;
        current.state = 'playing';
        settle(id, 'played');
      },
      // The clip is over, or app.js could not play it.
      ended(id, failed) {
        if (inPlayer && inPlayer.id === id) {
          inPlayer.end();
          inPlayer = null;
        }
        if (!current || current.id !== id) return;
        const was = current;
        current = null;
        if (was.state === 'starting') settle(id, failed ? 'failed' : 'skipped', failed ? 'playback_failed' : 'late');
      },
    };
  }

  // A page may start sound after a click or a key press. Firefox and Safari answer resume() late, or never, when they
  // do not allow it, so the wait has an end. Safari on an iPhone also says 'interrupted' after a call or a mic change.
  function contextReady(ctx, { waitMs = 400, setTimer = (fn, ms) => global.setTimeout(fn, ms) } = {}) {
    if (!ctx) return Promise.resolve(false);
    if (ctx.state === 'running') return Promise.resolve(true);
    return new Promise((resolve) => {
      const done = () => resolve(ctx.state === 'running');
      setTimer(done, waitMs);
      try { Promise.resolve(ctx.resume()).then(done, done); } catch (_) { done(); }
    });
  }

  const api = { createContinuer, contextReady, LATE_MS };
  global.OrionContinuer = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
