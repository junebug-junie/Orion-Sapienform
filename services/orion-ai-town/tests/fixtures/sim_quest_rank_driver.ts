// Driver for tests/test_sim_quest_rank.py — the goal-ranking rule inside legalResults.
// One shared open quest must pull goal-advancing results to the head of the already
// affordable list, and change nothing else: no shared quest means the same results in
// the same order, and a shared quest must never add, drop, reprice or re-effect a result.
// The four lists below are read from one world (three tick days deep) so the only thing
// that differs between noQuest and sharedQuest is the open quest itself.
import { applyEvent, createState, legalResults, tick } from './core.ts';
import type { Purpose, State } from './core.ts';
import { SIM_CAST, SIM_SEED } from './seed.ts';

const CAM = 'cam_lin', SOF = 'sofia_bell';
const REV = `${SOF}|${CAM}`;
// The notice quest4 injects on its A legs (FINDINGS-QUEST4.md): a trust goal between
// the pair, seven days, neither participant can reach it by ticking.
const TITLE = "Orion nails a notice to the diner board: before the deep cold, Sofia Bell has to be willing to trust Cam Lin with the town's count — a standing between them, not a word said at her.";

const read = (s: State, purpose: Purpose) =>
  legalResults(s, [CAM, SOF], purpose).map((r) => ({ id: r.id, effects: JSON.stringify(r.effects) }));

// Tick three days so affordability reads a mid-run world (parts deliveries, wages).
// Deterministic from SIM_SEED.
let s = createState(SIM_SEED, SIM_CAST);
for (let d = 1; d <= 3; d++) s = tick(s, 24 * 60).state;
const noQuest = s;

const inj = applyEvent(s, {
  source: 'orion', kind: 'notice_board', title: TITLE, place: 'diner',
  quest: {
    goal: [{ kind: 'trust', target: REV, cmp: '>=', value: 0.4 }],
    participants: [CAM, SOF],
    deadline_in_minutes: 7 * 1440,
    reward: [{ op: 'need_delta', target: `${CAM}.purpose`, value: 0.3 },
      { op: 'need_delta', target: `${SOF}.purpose`, value: 0.3 }],
    penalty: [{ op: 'need_delta', target: `${CAM}.purpose`, value: -0.2 },
      { op: 'need_delta', target: `${SOF}.purpose`, value: -0.2 }],
  },
} as any);
const sharedQuest = inj.state;

const openQuests = Object.entries(sharedQuest.quests as Record<string, any>)
  .filter(([, q]) => q.status === 'open').map(([id]) => id);

console.log(JSON.stringify({
  seed: SIM_SEED,
  goalKey: REV,
  noticeStatus: inj.event.status,
  openQuests,
  noQuest: { quest_step: read(noQuest, 'quest_step'), ask_favor: read(noQuest, 'ask_favor') },
  sharedQuest: { quest_step: read(sharedQuest, 'quest_step'), ask_favor: read(sharedQuest, 'ask_favor') },
}));
