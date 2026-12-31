(function (global) {
  // What Juniper hears around Orion's voice, besides the voice itself:
  //   - a soft three-note pulse while a spoken reply is on its way,
  //   - a gentle chime just before Orion starts to speak,
  //   - and when to start: not until the rest can be ready in time, so Orion does
  //     not stop for a minute in the middle of a reply.
  // The deciding parts have no DOM and no audio, so they are unit-testable.
  // app.js owns the queue and the playing.

  const PULSE_PERIOD_MS = 4000;
  // A reply that is spoken almost at once needs no pulse, and a short gap no blip.
  const PULSE_FIRST_DELAY_MS = 1200;
  const PULSE_NOTES = [
    { at: 0, freq: 392.0 },
    { at: 0.35, freq: 440.0 },
    { at: 0.7, freq: 392.0 },
  ];
  const PULSE_PEAK = 0.035;
  const CHIME_NOTES = [
    { at: 0, freq: 523.25 },
    { at: 0.22, freq: 783.99 },
  ];
  const CHIME_PEAK = 0.06;
  // From the start of the chime to Orion's first word.
  const CHIME_LEAD_SEC = 1.1;
  // Silence longer than this makes the voice a surprise again.
  const CHIME_AFTER_SILENCE_MS = 2500;
  // Rendering speed moves with how busy the host is, so plan for a bit slower.
  const RENDER_MARGIN = 1.2;

  // One soft note: slow attack, long fade, no click at either end.
  function playNote(ctx, out, { at, freq }, peak, startAt) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const t = startAt + at;
    osc.type = 'sine';
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(peak, t + 0.06);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.5);
    osc.connect(gain);
    gain.connect(out);
    osc.start(t);
    osc.stop(t + 0.55);
  }

  // Never resumes a suspended context: a page may only make sound after a click.
  function createWaitingPulse({ getContext, setTimer, clearTimer } = {}) {
    const later = setTimer || ((fn, ms) => global.setTimeout(fn, ms));
    const cancel = clearTimer || ((id) => global.clearTimeout(id));
    let timer = null;
    let out = null;

    function beat() {
      timer = later(beat, PULSE_PERIOD_MS);
      const ctx = getContext();
      if (!ctx || ctx.state !== 'running') return;
      if (!out) {
        out = ctx.createGain();
        out.connect(ctx.destination);
      }
      PULSE_NOTES.forEach((note) => playNote(ctx, out, note, PULSE_PEAK, ctx.currentTime + 0.02));
    }

    function set(on) {
      if (on && timer === null) {
        timer = later(beat, PULSE_FIRST_DELAY_MS);
      } else if (!on && timer !== null) {
        cancel(timer);
        timer = null;
        if (out) {
          // Fade the notes already on their way, so they do not run into the chime.
          const ctx = getContext();
          out.gain.setTargetAtTime(0, ctx.currentTime, 0.05);
          out = null;
        }
      }
    }

    return { set, isOn: () => timer !== null };
  }

  function playChime(ctx) {
    CHIME_NOTES.forEach((note) => playNote(ctx, ctx.destination, note, CHIME_PEAK, ctx.currentTime + 0.02));
    return CHIME_LEAD_SEC;
  }

  // Seconds to hold a reply so that every later part arrives before the parts in front
  // of it have been played. 0 means start now. `parts` are the clips so far:
  // { durationSec, renderSec }. `sinceLastSec` is how long the next one has been in the making.
  function secondsToHold({ parts, unplayedSec, chunkChars, sinceLastSec = 0 }) {
    const got = parts.length;
    if (got >= chunkChars.length) return 0;
    const sum = (list, key) => list.reduce((total, item) => total + item[key], 0);
    const heardSec = sum(parts, 'durationSec');
    const chars = chunkChars.slice(0, got).reduce((a, b) => a + b, 0);
    if (!(heardSec > 0) || !(chars > 0)) return 0; // nothing to plan with
    const last = parts[got - 1];
    const rate = RENDER_MARGIN * Math.max(
      sum(parts, 'renderSec') / heardSec,
      last.durationSec > 0 ? last.renderSec / last.durationSec : 0,
    );
    const secPerChar = heardSec / chars;
    let ready = 0;
    let covered = CHIME_LEAD_SEC + unplayedSec;
    let hold = 0;
    for (let i = got; i < chunkChars.length; i += 1) {
      const lengthSec = chunkChars[i] * secPerChar;
      ready += i === got ? Math.max(0, lengthSec * rate - sinceLastSec) : lengthSec * rate;
      hold = Math.max(hold, ready - covered);
      covered += lengthSec;
    }
    return hold;
  }

  // Decides, for app.js's queue of clips, which clip may play now and whether it needs
  // the chime first. A clip is { corr, chunkChars, durationSec, renderSec }.
  // A Hub from before these fields sends none of them: those clips play at once.
  function createSpeechGate({ now = () => Date.now() } = {}) {
    const pending = new Set(); // replies Hub said it is still making clips for
    const arrived = new Map(); // corr -> { parts, lastAt } of the clips received so far
    const hushed = new Set(); // replies she turned the voice off for: later clips are dropped
    let speaking = null; // the reply being spoken without a break
    let lastCorr = null;
    let endedAt = null;

    function begin(corr) { if (!hushed.has(corr)) pending.add(corr); }

    function finish(corr) {
      pending.delete(corr);
      arrived.delete(corr);
    }

    function finishAll() {
      pending.clear();
      arrived.clear();
    }

    // These replies stay silent from here on, and no others: a turn she silenced can
    // be named again while a later reply, sent with the voice back on, is being spoken.
    function hush(corrs) {
      corrs.filter(Boolean).forEach((corr) => {
        hushed.add(corr);
        finish(corr);
      });
    }

    // The voice was turned off: these replies and every one still being made.
    function hushAll(corrs = []) { hush([...corrs, ...pending]); }

    function received(clip) {
      if (!pending.has(clip.corr)) return;
      const at = now();
      const seen = arrived.get(clip.corr);
      let renderSec = clip.renderSec || 0;
      // The speech service makes one clip at a time for every open page. Its own
      // timing leaves out the wait behind another page's reply; the gap does not.
      if (seen) renderSec = Math.max(renderSec, (at - seen.lastAt) / 1000);
      const parts = seen ? seen.parts : [];
      parts.push({ durationSec: clip.durationSec || 0, renderSec });
      arrived.set(clip.corr, { parts, lastAt: at });
    }

    // How long until the reply at the front of `queue` may start.
    function holdMs(queue) {
      if (!queue.length) return 0;
      const { corr, chunkChars } = queue[0];
      const seen = arrived.get(corr);
      // Another reply is already waiting behind this one, so this one is complete.
      if (!pending.has(corr) || !seen || !Array.isArray(chunkChars) || queue.some((clip) => clip.corr !== corr)) return 0;
      return 1000 * secondsToHold({
        parts: seen.parts,
        unplayedSec: queue.reduce((total, clip) => total + (clip.durationSec || 0), 0),
        chunkChars,
        sinceLastSec: (now() - seen.lastAt) / 1000,
      });
    }

    // Takes the next clip off `queue`, or returns null when it is too early to start.
    function take(queue) {
      if (!queue.length) return null;
      const corr = queue[0].corr;
      const goingOn = speaking !== null && speaking === corr;
      if (!goingOn && holdMs(queue) > 0) return null;
      const chime = !goingOn
        && (corr !== lastCorr || endedAt === null || now() - endedAt > CHIME_AFTER_SILENCE_MS);
      speaking = corr;
      lastCorr = corr;
      return { clip: queue.shift(), chime };
    }

    // A clip ended. With nothing of that reply left to play, the next one has to
    // earn its start again: better one pause than many.
    function ended(queue) {
      endedAt = now();
      if (!queue.length || queue[0].corr !== speaking) speaking = null;
    }

    return {
      begin, finish, finishAll, hush, hushAll, received, holdMs, take, ended,
      isPending: () => pending.size > 0, isHushed: (corr) => hushed.has(corr),
    };
  }

  const api = {
    CHIME_LEAD_SEC, PULSE_PERIOD_MS, PULSE_FIRST_DELAY_MS,
    secondsToHold, createSpeechGate, createWaitingPulse, playChime,
  };

  global.OrionVoiceCues = api;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
