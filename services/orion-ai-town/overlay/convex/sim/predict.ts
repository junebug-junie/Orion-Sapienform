// Prediction open / submit / score (living-world design §6).
import { v } from 'convex/values';
import { internalMutation, internalQuery } from '../_generated/server';
import { brierScore, frequencyBaseline } from './core';
import { defaultWorldId } from './store';

/** Shared opener — used by the mutation and by scenes.begin (mutations cannot runMutation). */
export async function openPredictionRow(
  ctx: { db: any },
  args: { worldId: any; targetId: string; request: any },
) {
  const existing = await ctx.db
    .query('simPredictions')
    .withIndex('target', (q: any) => q.eq('worldId', args.worldId).eq('targetId', args.targetId))
    .unique();
  if (existing) return existing;
  const id = await ctx.db.insert('simPredictions', {
    worldId: args.worldId,
    targetId: args.targetId,
    status: 'open',
    request: args.request,
    probabilities: null,
    score: null,
  });
  return await ctx.db.get(id);
}

export const open = internalMutation({
  args: {
    targetId: v.string(),
    request: v.any(),
    worldId: v.optional(v.id('worlds')),
  },
  handler: async (ctx, args) => {
    const worldId = args.worldId ?? (await defaultWorldId(ctx));
    if (!worldId) throw new Error('no default world');
    return await openPredictionRow(ctx, {
      worldId,
      targetId: args.targetId,
      request: args.request,
    });
  },
});

export const openList = internalQuery({
  args: { worldId: v.optional(v.id('worlds')) },
  handler: async (ctx, args) => {
    const worldId = args.worldId ?? (await defaultWorldId(ctx));
    if (!worldId) return [];
    const rows = await ctx.db
      .query('simPredictions')
      .withIndex('status', (q) => q.eq('worldId', worldId).eq('status', 'open'))
      .take(20);
    const now = Date.now();
    return rows.filter((r) => !r.request?.deadline || r.request.deadline > now);
  },
});

export const submit = internalMutation({
  args: {
    targetId: v.string(),
    probabilities: v.any(),
    worldId: v.optional(v.id('worlds')),
  },
  handler: async (ctx, args) => {
    const worldId = args.worldId ?? (await defaultWorldId(ctx));
    if (!worldId) throw new Error('no default world');
    const row = await ctx.db
      .query('simPredictions')
      .withIndex('target', (q) => q.eq('worldId', worldId).eq('targetId', args.targetId))
      .unique();
    if (!row || row.status !== 'open') throw new Error('forecast closed');
    if (row.request?.deadline && Date.now() >= row.request.deadline) {
      throw new Error('forecast deadline passed');
    }
    const ids: string[] = Array.isArray(row.request?.legal) ? row.request.legal.map(String) : [];
    brierScore(args.probabilities, [], ids); // validate keys/ranges only
    await ctx.db.patch(row._id, { status: 'submitted', probabilities: args.probabilities });
    return { ok: true };
  },
});

/** Shared scorer — used by the mutation and by commitScene (mutations cannot runMutation). */
export async function scoreSubmittedPrediction(
  ctx: { db: any },
  args: {
    worldId: any;
    targetId: string;
    chosen: string[];
    samples: string[][];
  },
) {
  const row = await ctx.db
    .query('simPredictions')
    .withIndex('target', (q: any) => q.eq('worldId', args.worldId).eq('targetId', args.targetId))
    .unique();
  if (!row || row.status !== 'submitted' || !row.probabilities) {
    return { scored: false, reason: 'not submitted' };
  }
  const ids: string[] = Array.isArray(row.request?.legal) ? row.request.legal.map(String) : [];
  const prior = await ctx.db
    .query('simPredictions')
    .withIndex('status', (q: any) => q.eq('worldId', args.worldId).eq('status', 'scored'))
    .take(200);
  const same = prior.filter(
    (x: any) => x.request?.purpose === row.request?.purpose
      && JSON.stringify(x.request?.legal) === JSON.stringify(ids),
  );
  const baseCounts: Record<string, number> = Object.fromEntries([...ids, 'none'].map((k) => [k, 0]));
  for (const x of same) {
    const outcome: string[] = Array.isArray(x.score?.outcome) ? x.score.outcome : [];
    if (!outcome.length) baseCounts.none += 1;
    for (const id of ids) if (outcome.includes(id)) baseCounts[id] += 1;
  }
  const n = Math.max(1, same.length);
  // Cold start: with no same-purpose priors, base-rate is none:1 (design §6).
  const base = Object.fromEntries(
    Object.entries(baseCounts).map(([k, c]) => [k, same.length ? c / n : (k === 'none' ? 1 : 0)]),
  );
  const brier = brierScore(row.probabilities, args.chosen, ids);
  const brierBase = brierScore(base, args.chosen, ids);
  // Per-row A6 hint only after a thin prior; aggregate A6 still needs ≥50 scored live.
  let signalStatus: 'unverified' | 'signal' | 'no_signal' = 'unverified';
  if (same.length >= 10) {
    signalStatus = brier < brierBase ? 'signal' : 'no_signal';
  }
  const score = {
    id: `${args.worldId}:${args.targetId}`,
    world_id: args.worldId,
    target_id: args.targetId,
    purpose: String(row.request?.purpose ?? ''),
    probabilities: row.probabilities,
    outcome: args.chosen,
    brier,
    brier_resample: args.samples.length === 3
      ? brierScore(frequencyBaseline(args.samples, ids), args.chosen, ids)
      : null,
    brier_base_rate: brierBase,
    baseline_count: same.length,
    resample_count: args.samples.length,
    status: 'resolved',
    signal_status: signalStatus,
  };
  await ctx.db.patch(row._id, { status: 'scored', score });
  await ctx.db.insert('simOutbox', {
    worldId: args.worldId,
    eventId: args.targetId,
    kind: 'town.sim.prediction.scored.v1',
    payload: score,
    acknowledged: false,
  });
  return { scored: true, score };
}

export const score = internalMutation({
  args: {
    targetId: v.string(),
    chosen: v.array(v.string()),
    samples: v.array(v.array(v.string())),
    worldId: v.optional(v.id('worlds')),
  },
  handler: async (ctx, args) => {
    const worldId = args.worldId ?? (await defaultWorldId(ctx));
    if (!worldId) throw new Error('no default world');
    return await scoreSubmittedPrediction(ctx, {
      worldId,
      targetId: args.targetId,
      chosen: args.chosen,
      samples: args.samples,
    });
  },
});

/** Mark open forecasts past their request.deadline as expired (terminal, unscored). */
export const expireOverdue = internalMutation({
  args: { worldId: v.optional(v.id('worlds')) },
  handler: async (ctx, args) => {
    const worldId = args.worldId ?? (await defaultWorldId(ctx));
    if (!worldId) return { expired: 0 };
    const rows = await ctx.db
      .query('simPredictions')
      .withIndex('status', (q) => q.eq('worldId', worldId).eq('status', 'open'))
      .take(50);
    const now = Date.now();
    let expired = 0;
    for (const row of rows) {
      if (row.request?.deadline && now >= row.request.deadline) {
        await ctx.db.patch(row._id, { status: 'expired' });
        expired += 1;
      }
    }
    return { expired };
  },
});

export const pendingOutbox = internalQuery({
  args: { worldId: v.optional(v.id('worlds')) },
  handler: async (ctx, args) => {
    const worldId = args.worldId ?? (await defaultWorldId(ctx));
    if (!worldId) return [];
    return await ctx.db
      .query('simOutbox')
      .withIndex('pending', (q) => q.eq('worldId', worldId).eq('acknowledged', false))
      .take(50);
  },
});

export const acknowledge = internalMutation({
  args: {
    eventId: v.string(),
    kind: v.string(),
    worldId: v.optional(v.id('worlds')),
  },
  handler: async (ctx, args) => {
    const worldId = args.worldId ?? (await defaultWorldId(ctx));
    if (!worldId) return { ok: false };
    const rows = await ctx.db
      .query('simOutbox')
      .withIndex('eventId', (q) => q.eq('worldId', worldId).eq('eventId', args.eventId))
      .collect();
    for (const row of rows) {
      if (row.kind === args.kind) await ctx.db.patch(row._id, { acknowledged: true });
    }
    return { ok: true };
  },
});
