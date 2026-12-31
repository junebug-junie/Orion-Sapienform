// Driver for tests/test_sim_quest_rank.py — the goal ranking inside legalResults.
// Prints lists only; the test works out the expected order by hand.
import { PURPOSES, applyEvent, createState, legalResults, sameLegalSet, tick } from './core.ts';
import type { Condition, State } from './core.ts';
import { SIM_CAST, SIM_SEED } from './seed.ts';

const CAM = 'cam_lin', SOF = 'sofia_bell', NICO = 'nico_sable';
const REV = `${SOF}|${CAM}`, FWD = `${CAM}|${SOF}`;
const copy = <T>(v: T): T => JSON.parse(JSON.stringify(v));

const open = (s: State, goal: Condition[], participants = [CAM, SOF]): State => {
  const r = applyEvent(s, {
    source: 'orion', kind: 'notice_board', title: 'a notice', place: 'diner',
    quest: { goal, participants, deadline_in_minutes: 7 * 1440 },
  });
  if (r.event.status !== 'quest_opened') throw new Error('no quest');
  return r.state;
};
// A goal the town refuses today, saved before it did (or written by hand).
const saved = (s: State, goal: Condition[]): State => {
  const r = open(s, [c('trust', REV, '>=', 0.4)]);
  for (const q of Object.values(r.quests)) q.goal = goal;
  return r;
};
// Every id legalResults can emit, by purpose, in a world where all of them are possible.
const rich = createState(SIM_SEED, SIM_CAST);
for (const k of Object.keys(rich.stock)) rich.stock[k] = 50;
rich.facts['generator.fixed'] = false;
const TRUST: Condition[] = [{ kind: 'trust', target: REV, cmp: '>=', value: 0.9 }];
const byPurpose = (s: State) => Object.fromEntries(
  PURPOSES.map((p) => [p, legalResults(s, [CAM, SOF], p).map((r) => r.id)]));
const list = (s: State) => legalResults(s, [CAM, SOF], 'quest_step');
const ids = (s: State) => list(s).map((r) => r.id);

// One small world where every ordinary result is affordable: Cam holds one part and six
// cash, Sofia no parts and forty cash, the workshop four parts.
const world = (over: (s: State) => void = () => {}): State => {
  const s = createState(SIM_SEED, SIM_CAST);
  s.stock[`${CAM}.parts`] = 1;
  s.stock[`${CAM}.cash`] = 6;
  s.stock[`${SOF}.cash`] = 40;
  over(s);
  return s;
};
const c = (kind: Condition['kind'], target: string, cmp: Condition['cmp'], value: Condition['value']): Condition =>
  ({ kind, target, cmp, value });
const trusts = (n: number) => (s: State) => { s.trust[REV] = n; };
const fixable = (s: State) => { s.stock[`${SOF}.parts`] = 3; };

const closed = open(world(), [c('trust', REV, '>=', 0.4)]);
for (const q of Object.values(closed.quests)) q.status = 'succeeded';

// Saved states the current code would never write. 'ask_favor' reads no quest itself.
const broken = (quest: unknown): string[] => {
  const s = world();
  (s.quests as Record<string, unknown>).e99 = quest;
  return legalResults(s, [CAM, SOF], 'ask_favor').map((r) => r.id);
};

const cases: Record<string, string[]> = {
  no_quest: ids(world()),
  not_shared: ids(open(world(), [c('trust', REV, '>=', 0.4)], [CAM, NICO])),
  quest_closed: ids(closed),
  broken_null: broken(null),
  broken_no_participants: broken({ status: 'open', goal: [] }),
  broken_no_goal: broken({ status: 'open', participants: [CAM, SOF] }),
  broken_condition: broken({ status: 'open', participants: [CAM, SOF], goal: [null, { kind: 'need' }] }),
  trust_up: ids(open(world(), [c('trust', REV, '>=', 0.4)])),
  trust_up_strict_at_value: ids(open(world(trusts(0.4)), [c('trust', REV, '>', 0.4)])),
  trust_already_holds: ids(open(world(trusts(0.5)), [c('trust', REV, '>=', 0.4)])),
  trust_at_ceiling: ids(saved(world((s) => { s.trust[FWD] = 1; }), [c('trust', FWD, '>=', 1.5)])),
  trust_down: ids(open(world(trusts(0.5)), [c('trust', REV, '<=', 0.2)])),
  stock_up: ids(open(world(), [c('stock', `${SOF}.cash`, '>=', 50)])),
  stock_down: ids(open(world(), [c('stock', `${SOF}.cash`, '<', 39)])),
  stock_equal: ids(open(world(), [c('stock', `${CAM}.cash`, '==', 4)])),
  stock_equal_overshoot: ids(open(world(), [c('stock', `${CAM}.cash`, '==', 5)])),
  stock_not_equal: ids(open(world(), [c('stock', `${CAM}.cash`, '!=', 6)])),
  need_money: ids(open(world(), [c('need', `${CAM}.money`, '>=', 0.9)])),
  fact_equal: ids(open(world(fixable), [c('fact', 'generator.fixed', '==', true)])),
  fact_not_equal: ids(open(world(fixable), [c('fact', 'generator.fixed', '!=', false)])),
  one_condition_left: ids(open(world(trusts(0.5)), [c('trust', REV, '>=', 0.4), c('trust', FWD, '>=', 0.4)])),
  two_quests_agree: ids(open(open(world(), [c('trust', REV, '>=', 0.4)]), [c('trust', FWD, '>=', 0.4)])),
  two_quests_clash: ids(open(open(world(), [c('trust', REV, '>=', 0.4)]), [c('stock', `${CAM}.cash`, '>=', 6)])),
  two_quests_clash_other_order: ids(open(open(world(), [c('stock', `${CAM}.cash`, '>=', 6)]), [c('trust', REV, '>=', 0.4)])),
};

// A world three tick days deep, before and after the notice.
let s = createState(SIM_SEED, SIM_CAST);
for (let d = 1; d <= 3; d++) s = tick(s, 24 * 60).state;
const quested = open(s, [c('trust', REV, '>=', 0.4)]);
const frozen = JSON.stringify(quested);
const after = list(quested);

console.log(JSON.stringify({
  cases,
  goalKey: REV,
  // A quest on an already-met goal opens repair_generator without moving anything.
  emitted: byPurpose(open(rich, [{ kind: 'trust', target: REV, cmp: '>=', value: -1 }])),
  emittedRanked: byPurpose(open(rich, TRUST)),
  ticked: { before: list(s), after, again: list(copy(quested)), stateUntouched: JSON.stringify(quested) === frozen },
  sameLegalSet: {
    reordered: sameLegalSet(['a', 'b'], ['b', 'a']),
    different: sameLegalSet(['a', 'b'], ['a', 'c']),
    longer: sameLegalSet(['a'], ['a', 'b']),
    missing: sameLegalSet(undefined, []),
  },
}));
