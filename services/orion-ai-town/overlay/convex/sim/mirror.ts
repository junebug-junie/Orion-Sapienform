// Mirror snapshot ingest (living-world design §5). Trusted embodiment only.
import { internalMutation, internalQuery } from '../_generated/server';
import { v } from 'convex/values';
import { defaultWorldId } from './store';

export const retainSnapshot = internalMutation({
  args: {
    snapshotId: v.string(),
    kind: v.union(v.literal('weather'), v.literal('digest')),
    providerUrl: v.optional(v.union(v.string(), v.null())),
    region: v.optional(v.union(v.string(), v.null())),
    observedAt: v.optional(v.union(v.string(), v.null())),
    fields: v.any(),
    sourceRefId: v.string(),
  },
  handler: async (ctx, args) => {
    const worldId = await defaultWorldId(ctx);
    if (!worldId) throw new Error('no default world');
    const existing = await ctx.db
      .query('simMirrorSnapshots')
      .withIndex('snapshot', (q) => q.eq('worldId', worldId).eq('snapshotId', args.snapshotId))
      .unique();
    if (existing) {
      return {
        ok: true,
        created: false,
        snapshotId: args.snapshotId,
        acceptedEventId: existing.acceptedEventId ?? null,
      };
    }
    await ctx.db.insert('simMirrorSnapshots', {
      worldId,
      snapshotId: args.snapshotId,
      kind: args.kind,
      providerUrl: args.providerUrl ?? null,
      region: args.region ?? null,
      observedAt: args.observedAt ?? null,
      acquiredAt: new Date().toISOString(),
      fields: args.fields,
      sourceRefId: args.sourceRefId,
      acceptedEventId: null,
    });
    return { ok: true, created: true, snapshotId: args.snapshotId, acceptedEventId: null };
  },
});

export const getSnapshot = internalQuery({
  args: { snapshotId: v.string() },
  handler: async (ctx, args) => {
    const worldId = await defaultWorldId(ctx);
    if (!worldId) return null;
    return await ctx.db
      .query('simMirrorSnapshots')
      .withIndex('snapshot', (q) => q.eq('worldId', worldId).eq('snapshotId', args.snapshotId))
      .unique();
  },
});
