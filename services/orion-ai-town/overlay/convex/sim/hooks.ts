// Thin bridge from the AI Town agent loop into sim/scenes.
// Character ids in the sim are card ids (mara_vale, …). Convex players are
// looked up by display name on playerDescriptions.
import { anyApi } from 'convex/server';
import { isLiveChat } from './core';
import { SIM_CAST } from './seed';

const refs: any = (anyApi as any).sim.scenes;

const NAME_TO_ID: Record<string, string> = Object.fromEntries(
  SIM_CAST.characters.map((c) => [c.name, c.id]),
);

export function characterIdForName(name: string): string | null {
  return NAME_TO_ID[name] ?? null;
}

// Visitors (sim: null on the card: Orion, Juniper) are not driven by the NPC
// agent loop. Orion speaks through orion-embodiment, so a pre-written scene can
// never advance past Orion's line: the NPC said one canned line and left, in
// all 39 live Orion chats 2026-12-08..09. Chats with a visitor are live.
export function townIsLiveChat(names: string[], anyHuman: boolean): boolean {
  // AITOWN_ORION_NAME renames Orion's town player (continuity-ingest patch).
  const orionName = (process.env.AITOWN_ORION_NAME || '').trim();
  return isLiveChat(SIM_CAST, names, anyHuman) || (!!orionName && names.includes(orionName));
}

// NPC↔NPC: serve the next pre-written scene line instead of a per-turn LLM call.
export async function townNpcMessage(
  ctx: any,
  args: {
    worldId: any;
    conversationId: string;
    playerId: string;
    otherPlayerId: string;
    playerName: string;
    otherPlayerName: string;
    otherIsHuman: boolean;
    selfIsHuman: boolean;
  },
): Promise<{ text: string; leave: boolean; index: number } | null> {
  if (townIsLiveChat([args.playerName, args.otherPlayerName], args.selfIsHuman || args.otherIsHuman)) {
    return null;
  }
  const selfId = characterIdForName(args.playerName);
  const otherId = characterIdForName(args.otherPlayerName);
  if (!selfId || !otherId) return null;

  let row = await ctx.runQuery(refs.get, {
    worldId: args.worldId,
    conversationId: args.conversationId,
  });
  if (!row) {
    row = await ctx.runAction(refs.write, {
      worldId: args.worldId,
      conversationId: args.conversationId,
      participants: [selfId, otherId],
    });
  }
  if (!row || row.status !== 'ready' || !row.scene) {
    // Close pending/generating/ready-without-scene orphans so the next meeting
    // does not hit an empty leave forever with no census row.
    if (row) {
      await ctx.runMutation(refs.abandonIncomplete, {
        worldId: args.worldId,
        conversationId: args.conversationId,
      });
    }
    return { text: '', leave: true, index: -1 };
  }
  const line = row.scene.lines[row.posted];
  if (!line || line.speaker !== args.playerName) {
    return { text: '', leave: true, index: -1 };
  }
  return {
    text: line.text,
    leave: row.posted === row.scene.lines.length - 1,
    index: row.posted,
  };
}

export async function townRememberLive(
  ctx: any,
  args: {
    worldId: any;
    conversationId: string;
    participantNames: string[];
    transcript: { speaker: string; text: string }[];
  },
): Promise<void> {
  const participants = args.participantNames
    .map((n) => characterIdForName(n))
    .filter((id): id is string => !!id);
  if (participants.length !== 2) return;
  await ctx.runAction(refs.resolveLive, {
    worldId: args.worldId,
    conversationId: args.conversationId,
    participants,
    transcript: args.transcript,
  });
}
