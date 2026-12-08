// Event inject path (living-world design §2 / §7).
//   npx convex run sim/events:inject '{"event": {...}}'
// Embodiment is the trusted bridge for bus callers (juniper / orion / mirror).
// Caps for orion and mirror are enforced in embodiment before this mutation.
// Every event goes through core.applyEvent. A refused event is logged with
// status "rejected" and the reason. Only the tick makes `sim` events.
import { internalMutation } from '../_generated/server';
import { v } from 'convex/values';
import {
  type EventInput, INJECT_SOURCES, SimError, type Source, type State,
  applyEvent, checkInjectSource,
} from './core';
import { defaultWorldId, ensureState, logEvent, saveState } from './store';

export const inject = internalMutation({
  args: { event: v.any() },
  handler: async (ctx, args) => {
    const input = (args.event ?? {}) as EventInput;
    checkInjectSource(input.source);
    const worldId = await defaultWorldId(ctx);
    if (!worldId) throw new Error('no default world (run init first)');
    const doc = await ensureState(ctx, worldId);
    const state = doc.state as State;
    const source = input.source as Source;
    try {
      const out = applyEvent(state, input);
      await saveState(ctx, doc._id, out.state);
      await logEvent(ctx, worldId, out.event);
      return { accepted: true, eventId: out.event.id, status: out.event.status };
    } catch (err) {
      if (!(err instanceof SimError)) throw err;
      await ctx.db.insert('simEvents', {
        worldId, eventId: '', kind: typeof input.kind === 'string' ? input.kind.slice(0, 32) : '',
        source: INJECT_SOURCES.includes(source) ? source : 'juniper',
        title: typeof input.title === 'string' ? input.title.slice(0, 200) : '',
        place: null, effects: [], seed: state.rng, status: 'rejected', reason: err.message,
        minute: state.minute,
      });
      return { accepted: false, reason: err.message };
    }
  },
});
