// Tables for the simulation core. Registered in convex/schema.ts by
// patches/orion-sim-core-hooks.patch.
//
// simState: one versioned document per world holding the whole core State
// (places, stock, needs, trust, facts, quests, the PRNG). One document means
// every event's effects commit atomically and a replay starts from one value.
// simEvents: the append-only log of every applied (or refused) event.
import { defineTable } from 'convex/server';
import { v } from 'convex/values';

export const simValue = v.union(v.number(), v.string(), v.boolean());
export const simEffect = v.object({
  op: v.string(),
  target: v.string(),
  value: simValue,
  // Optional: belief_set records who taught the belief.
  source: v.optional(v.string()),
});

export const simTables = {
  simState: defineTable({
    worldId: v.id('worlds'),
    version: v.number(),
    minute: v.number(),
    seed: v.number(),
    state: v.any(),
    // Game clock bookkeeping (core.advanceClock): game minutes carried to the
    // next tick, and how many ticks ran real time (busy) or fast.
    clock: v.optional(v.object({ pending: v.number(), busy_ticks: v.number(), fast_ticks: v.number() })),
  }).index('worldId', ['worldId']),
  simEvents: defineTable({
    worldId: v.id('worlds'),
    eventId: v.string(),
    kind: v.string(),
    source: v.union(v.literal('sim'), v.literal('juniper'), v.literal('orion'), v.literal('mirror')),
    title: v.string(),
    place: v.union(v.string(), v.null()),
    effects: v.array(simEffect),
    // PRNG state when the event applied (replay starts from simState + this).
    seed: v.number(),
    // applied | rumor | quest_opened | rejected
    status: v.string(),
    reason: v.union(v.string(), v.null()),
    minute: v.number(),
    // Mirror provenance (A9). Null for non-mirror rows.
    snapshotId: v.optional(v.union(v.string(), v.null())),
    sourceRefId: v.optional(v.union(v.string(), v.null())),
    sourceRefKind: v.optional(v.union(v.string(), v.null())),
  })
    .index('worldMinute', ['worldId', 'minute'])
    .index('worldSource', ['worldId', 'source', 'minute'])
    .index('snapshot', ['worldId', 'snapshotId']),
  // One row per conversation. NPC↔NPC scenes are generated whole; live chats
  // (Orion/Juniper) pick results after the transcript ends.
  simScenes: defineTable({
    worldId: v.id('worlds'),
    conversationId: v.string(),
    status: v.string(), // pending | generating | ready | resolved | rejected | stale | abandoned
    purpose: v.string(),
    participants: v.array(v.string()), // character ids
    legal: v.any(),
    snapshotVersion: v.number(),
    snapshot: v.any(),
    scene: v.union(v.any(), v.null()),
    posted: v.number(),
    live: v.boolean(),
    error: v.union(v.string(), v.null()),
    // Purpose drawn but no legal result: relabelled breeze at begin. error is
    // overwritten later, so the census reads this field instead.
    remapped: v.optional(v.boolean()),
  })
    .index('world', ['worldId'])
    .index('conversation', ['worldId', 'conversationId'])
    .index('status', ['worldId', 'status']),
  simPredictions: defineTable({
    worldId: v.id('worlds'),
    targetId: v.string(),
    status: v.string(), // open | submitted | scored | expired
    request: v.any(),
    probabilities: v.union(v.any(), v.null()),
    score: v.union(v.any(), v.null()),
  })
    .index('target', ['worldId', 'targetId'])
    .index('status', ['worldId', 'status']),
  simOutbox: defineTable({
    worldId: v.id('worlds'),
    eventId: v.string(),
    kind: v.string(),
    payload: v.any(),
    acknowledged: v.boolean(),
  })
    .index('pending', ['worldId', 'acknowledged'])
    .index('eventId', ['worldId', 'eventId']),
  // Weather/digest provenance for mirror events (design §5). Never private context.
  simMirrorSnapshots: defineTable({
    worldId: v.id('worlds'),
    snapshotId: v.string(),
    kind: v.union(v.literal('weather'), v.literal('digest')),
    providerUrl: v.union(v.string(), v.null()),
    region: v.union(v.string(), v.null()),
    observedAt: v.union(v.string(), v.null()),
    acquiredAt: v.string(),
    fields: v.any(),
    sourceRefId: v.string(),
    // Set when inject accepts a mirror event for this snapshot (retry seam).
    acceptedEventId: v.optional(v.union(v.string(), v.null())),
  })
    .index('snapshot', ['worldId', 'snapshotId'])
    .index('sourceRef', ['worldId', 'kind', 'sourceRefId']),
};
