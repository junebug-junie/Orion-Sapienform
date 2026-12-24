(function (global) {
  // Which of her messages are still being answered, and which turn each one is.
  // Hub runs one turn per compute lane at once, so the page can hold several: a
  // chat turn and a deep one side by side, and messages waiting behind either.
  // Only the bookkeeping lives here, so it is unit-testable without a DOM.
  // app.js owns the clock chips and the buttons.
  //
  // A turn is named by client_turn_id, which the page makes up when it sends.
  // The server's correlation id arrives later (turn_started) and never arrives
  // for a Quick or Story turn.
  function clean(value) {
    return String(value || '').trim();
  }

  function createTurnTracker(options = {}) {
    const now = typeof options.now === 'function' ? options.now : () => Date.now();
    const turns = new Map(); // send order

    // startedAt: when she sent it, for a turn this page did not start itself.
    function start({ owner = 'ws', node = null, startedAt = null } = {}) {
      const id = `turn-${now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
      const turn = { id, owner, node, correlationId: null, attemptId: null, startedAt: Number.isFinite(startedAt) ? startedAt : now(), endedAt: null, reconnecting: false, stopWanted: false, ended: false };
      turns.set(id, turn);
      return turn;
    }

    function running(owner) {
      return Array.from(turns.values()).filter((turn) => !owner || turn.owner === owner);
    }

    function find({ clientTurnId, correlationId } = {}) {
      const byId = turns.get(clean(clientTurnId));
      if (byId) return byId;
      const corr = clean(correlationId);
      return (corr && running().find((turn) => turn.correlationId === corr)) || null;
    }

    // The server named a turn. A step or hop frame carries no client_turn_id, so
    // when turn_started was missed it can only be matched if one socket turn is
    // still unnamed. With two unnamed it stays unmatched: a guess would put one
    // turn's Cockpit on the other turn's message.
    function name({ clientTurnId, correlationId } = {}) {
      const corr = clean(correlationId);
      if (!corr) return null;
      let turn = find({ clientTurnId, correlationId: corr });
      if (!turn && !clean(clientTurnId)) {
        const unnamed = running('ws').filter((item) => !item.correlationId);
        if (unnamed.length === 1) [turn] = unnamed;
      }
      if (turn) turn.correlationId = corr;
      return turn;
    }

    // An attempt of a durable message has its own id: Cockpit, Mind and organ signals are stored under it. Returns
    // the id those were asked for with until now, when this frame changes it.
    function nameAttempt(turn, attemptId) {
      const id = clean(attemptId);
      if (!turn || !id || turn.attemptId === id) return null;
      const before = recordId(turn);
      turn.attemptId = id;
      return before;
    }

    function recordId(turn) {
      return (turn && (turn.attemptId || turn.correlationId)) || '';
    }

    // The socket closed. Hub can give a turn back when it has a message id. Returns what is over for this page:
    // `done` had its reply (or its error) already, `lost` has no id to ask for.
    function disconnect() {
      const done = [];
      const lost = [];
      running('ws').forEach((turn) => {
        if (turn.ended) done.push(turn);
        else if (turn.correlationId) turn.reconnecting = true;
        else lost.push(turn);
      });
      return { done, lost };
    }

    function reconnecting() {
      return running('ws').filter((turn) => turn.reconnecting);
    }

    // She pressed Stop, on one turn or (null) on all of them. Hub knows a turn by the socket it is on, so one that waits
    // for the next socket is stopped there: `later`. `now`: there is something to stop on this socket.
    function stop(turn, connected) {
      const wanted = running('ws').filter((item) => !turn || item === turn);
      const later = wanted.filter((item) => item.reconnecting || !connected);
      // Also those asked for now: Hub may have dropped this socket already, and then it stops nothing.
      wanted.forEach((item) => { item.stopWanted = true; });
      return { wanted, later, now: Boolean(connected) && (wanted.length > later.length || !wanted.length) };
    }

    // Hub's list of the messages this page has again. A turn that waited for the socket and is not in it is lost;
    // `added` are messages this page has no turn for; `stop` are those she stopped meanwhile.
    function resume(items) {
      const listed = (Array.isArray(items) ? items : []).filter((item) => item && clean(item.correlation_id));
      const added = listed.filter((item) => {
        const turn = find({ correlationId: item.correlation_id });
        if (turn) turn.reconnecting = false;
        return !turn;
      });
      return { added, lost: reconnecting(), stop: running('ws').filter((turn) => turn.stopWanted && !turn.reconnecting) };
    }

    function finish(turn) {
      if (!turn || !turns.delete(turn.id)) return null;
      turn.endedAt = now();
      return turn;
    }

    // The one the top Cockpit button opens.
    function newestNamed() {
      return running('ws').filter((turn) => turn.correlationId).pop() || null;
    }

    function elapsedMs(turn) {
      return (turn.endedAt === null ? now() : turn.endedAt) - turn.startedAt;
    }

    return { start, running, find, name, nameAttempt, recordId, disconnect, reconnecting, stop, resume, finish, newestNamed, elapsedMs };
  }

  const RETRY_REASONS = {
    cut_short_will_retry: 'it was cut off before the end',
  };

  // One attempt at a durable message gave no reply, and Hub asks again.
  function retryText(frame) {
    const attempt = Number(frame && frame.attempt) || 1;
    const next = Number(frame && frame.next_attempt) || attempt + 1;
    const max = Number(frame && frame.max_attempts) || 0;
    const reason = clean(frame && frame.reason).slice(0, 200);
    if (frame && frame.waits_for_gpu) return `No GPU was free for your message${reason ? ` (${reason})` : ''}. It waits and is tried again by itself. This does not use up an attempt. You can also press Stop.`;
    const why = reason ? ` (${RETRY_REASONS[reason] || reason})` : '';
    return `Attempt ${attempt} gave no reply${why}. Trying again: attempt ${next}${max ? ` of ${max}` : ''}.`;
  }

  // Hub can not read the service that keeps a durable message going, or can again.
  function serviceText(frame) {
    const service = clean(frame && frame.service) || 'the run service';
    if (frame && frame.reachable) return `${service} answers again. Your message goes on.`;
    return `Hub can not reach ${service}, which keeps your message going. A reply that is being written still comes. If none is, it starts when that service is back. You can also press Stop.`;
  }

  const api = { createTurnTracker, retryText, serviceText };

  global.OrionTurnTracker = api;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
