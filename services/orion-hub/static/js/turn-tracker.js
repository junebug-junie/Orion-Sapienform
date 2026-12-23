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
  function createTurnTracker(options = {}) {
    const now = typeof options.now === 'function' ? options.now : () => Date.now();
    const turns = new Map(); // send order

    function clean(value) {
      return String(value || '').trim();
    }

    function start({ owner = 'ws', node = null } = {}) {
      const id = `turn-${now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
      const turn = { id, owner, node, correlationId: null, startedAt: now(), endedAt: null };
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

    return { start, running, find, name, finish, newestNamed, elapsedMs };
  }

  const api = { createTurnTracker };

  global.OrionTurnTracker = api;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
