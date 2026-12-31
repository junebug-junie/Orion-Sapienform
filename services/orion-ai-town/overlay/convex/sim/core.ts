// AI Town simulation core (living-world design §1-3). Pure code: no Convex,
// no upstream imports, no clock, no network, no model calls. Node runs this
// file directly with --experimental-strip-types (tests/test_sim_core.py), so
// it uses erasable TypeScript only: no enums, namespaces or parameter
// properties.
//
// Replay rule: every random draw comes from `state.rng`, which is part of the
// state, and every loop walks sorted keys (Convex stores objects with sorted
// keys, so insertion order is not stable across a save). The same state in
// gives the same state out.

export type Value = number | string | boolean;
export type NeedName = 'money' | 'rest' | 'social' | 'purpose';
export type Needs = { money: number; rest: number; social: number; purpose: number };
export type Source = 'sim' | 'juniper' | 'orion' | 'mirror';
export type EffectOp = 'stock_delta' | 'need_delta' | 'fact_set' | 'trust_delta' | 'place_flag' | 'belief_set';
// `source` is only set for belief_set (who taught the belief). Other ops stay
// exactly {op, target, value} so simEvents rows stay schema-strict.
export type Effect = { op: EffectOp; target: string; value: Value; source?: string };
export type Cmp = '>=' | '<=' | '>' | '<' | '==' | '!=';
export type Condition = { kind: 'stock' | 'fact' | 'need' | 'trust'; target: string; cmp: Cmp; value: Value };
export type Schedule = { wake: number; work_start: number; work_end: number; sleep: number };
// trade_news + deceive pick who gossips; ask_favor (plus money need) picks who asks for a loan.
export type PurposeWeights = { trade_news: number; deceive: number; ask_favor: number };

export type CharacterSim = {
  // Starting wants. Money is not listed: it follows cash (syncMoney).
  needs: { rest: number; social: number; purpose: number };
  schedule: Schedule;
  work: string;
  cash: number;
  wage: number;
  purpose_weights: PurposeWeights;
  lying_rate: number;
};
// A character without `sim` is a visitor (Juniper, Orion): a valid name, quest
// participant and trust target, but driven from outside, so no needs or schedule.
export type CharacterSeed = { id: string; name: string; sim?: CharacterSim | null };
export type Cast = {
  places: Record<string, { name: string }>;
  place_stock: Record<string, Record<string, number>>;
  facts?: Record<string, Value>;
  characters: CharacterSeed[];
};

export type Character = {
  name: string;
  visitor: boolean;
  needs: Needs | null;
  schedule: Schedule | null;
  work: string | null;
  wage: number;
  purpose_weights: PurposeWeights | null;
  lying_rate: number;
};
export type Quest = {
  id: string;
  title: string;
  goal: Condition[];
  participants: string[];
  deadline: number;
  reward: Effect[];
  penalty: Effect[];
  status: 'open' | 'succeeded' | 'failed' | 'abandoned';
  opened_at: number;
  resolved_at: number | null;
  // Why the tick abandoned the quest (resolution threw), else null.
  error: string | null;
};
export type Belief = { value: Value; confidence: number; source: string; learned_at: number };
export type State = {
  version: number;
  seed: number;
  rng: number;
  minute: number;
  next_event: number;
  places: Record<string, { name: string; flags: Record<string, Value> }>;
  characters: Record<string, Character>;
  stock: Record<string, number>;
  trust: Record<string, number>;
  facts: Record<string, Value>;
  // Keyed `${characterId}|${factKey}`. May disagree with facts (false beliefs).
  beliefs: Record<string, Belief>;
  quests: Record<string, Quest>;
  // Audit trail of load-time upgrades (upgradeState); saved with the next save.
  upgrades?: { at_version: number; facts: string[]; parts: number; beliefs: number }[];
};

// Scene writer / live result picker (living-world design §4).
export type Purpose = 'breeze' | 'ask_favor' | 'trade_news' | 'persuade' | 'deceive' | 'quest_step';
export type LegalResult = { id: string; title: string; effects: Effect[] };
export type SceneLine = { speaker: string; text: string };
export type Scene = { lines: SceneLine[]; results: string[]; why: string };

export type QuestSpec = {
  goal: Condition[];
  participants: string[];
  deadline_in_minutes: number;
  reward?: Effect[];
  penalty?: Effect[];
};
export type EventInput = {
  source: string;
  kind: string;
  title: string;
  place?: string | null;
  effects?: Effect[];
  quest?: QuestSpec | null;
};
export type EventStatus = 'applied' | 'rumor' | 'quest_opened' | 'rejected';
export type AppliedEvent = {
  id: string;
  minute: number;
  source: Source;
  kind: string;
  title: string;
  place: string | null;
  effects: Effect[];
  seed: number;
  status: EventStatus;
  reason: string | null;
};

export const SOURCES: readonly string[] = ['sim', 'juniper', 'orion', 'mirror'];
// Sources allowed through sim/events:inject. Only the tick makes `sim` events.
// Caps for orion/mirror are enforced by embodiment before inject (design §2).
export const INJECT_SOURCES: readonly string[] = ['juniper', 'orion', 'mirror'];
export const EFFECT_OPS: readonly string[] = ['stock_delta', 'need_delta', 'fact_set', 'trust_delta', 'place_flag', 'belief_set'];
export const PURPOSES: readonly Purpose[] = ['breeze', 'ask_favor', 'trade_news', 'persuade', 'deceive', 'quest_step'];
export const STEP_MINUTES = 5;
export const MAX_EFFECTS = 16;
export const MAX_RUMORS = 20;
// Bounds that keep the one state document small (Convex: 1 MB per document,
// 1024 fields per object). Past a limit, new keys are refused, never evicted;
// only resolved quests (newest kept) and rumors (newest kept) are pruned.
export const MAX_FACTS = 100; // plain facts (not rumor.* / quest.*)
export const MAX_FLAGS_PER_PLACE = 16;
export const MAX_OPEN_QUESTS = 10;
export const MAX_RESOLVED_QUESTS = 20;
export const MAX_TICK_MINUTES = 24 * 60;
export const MAX_BELIEFS = 200;
// Partner-echo gate (same threshold as patches/orion-live-turn-roles.patch).
export const PARTNER_ECHO_MIN_OVERLAP = 0.7;
export const PARTNER_ECHO_MIN_WORDS = 4;
// Breeze bonding: chatting always moves social need and a tiny trust bump.
export const BREEZE_SOCIAL_DELTA = -0.1;
export const BREEZE_TRUST_DELTA = 0.01;

// Game clock (Juniper, 2026-11-02). The town is open at most 2 real hours a
// day (Orion's sessions), so a real-time clock reached the first breakfast
// after 3 real days. The clock runs FAST_CLOCK_X game minutes per real minute
// while no model call is needed, and real time while one is: an open chat, or
// an NPC with an operation in flight. Chats held the GPU 67-81% of the 10-31
// sessions, so 45x averages about 12x: about one game day per 2 real hours.
export const FAST_CLOCK_X = 45;
export const CLOCK_TICK_SECONDS = 60;

export type ClockCounts = { pending: number; busy_ticks: number; fast_ticks: number };

// True while the town needs a GPU: any open conversation (each line is a model
// call: NPC replies here, Orion's through embodiment) or any agent operation in
// flight (reply generation, conversation memory).
export function townNeedsGpu(world: {
  conversations?: readonly unknown[];
  agents?: readonly { inProgressOperation?: unknown }[];
} | null): boolean {
  if (!world) return false;
  return (world.conversations?.length ?? 0) > 0 || (world.agents ?? []).some((a) => a.inProgressOperation != null);
}

// One CLOCK_TICK_SECONDS clock tick: whole STEP_MINUTES steps to run now, and
// the remainder carried to the next tick (real time is 1 game minute a tick).
export function advanceClock(clock: ClockCounts | null | undefined, busy: boolean):
  { minutes: number; clock: ClockCounts } {
  const c = clock ?? { pending: 0, busy_ticks: 0, fast_ticks: 0 };
  const pending = c.pending + (busy ? CLOCK_TICK_SECONDS / 60 : FAST_CLOCK_X * CLOCK_TICK_SECONDS / 60);
  const minutes = Math.floor(pending / STEP_MINUTES) * STEP_MINUTES;
  return {
    minutes,
    clock: {
      pending: pending - minutes,
      busy_ticks: c.busy_ticks + (busy ? 1 : 0),
      fast_ticks: c.fast_ticks + (busy ? 0 : 1),
    },
  };
}
// Money need follows cash: 0 at MONEY_COMFORT cash or more, 1 at no cash.
export const MONEY_COMFORT = 40;
export const COFFEE_PRICE = 2;
export const MEAL_HOURS: readonly number[] = [8, 12, 18];

export class SimError extends Error {}
function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new SimError(message);
}
const has = (o: object, k: string) => Object.prototype.hasOwnProperty.call(o, k);
const keys = (o: object) => Object.keys(o).sort();
const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v));
// Round to 6 places so stored numbers stay readable; never return -0
// (Convex encodes -0 as a special float).
const round = (n: number) => {
  const r = Math.round(n * 1e6) / 1e6;
  return r === 0 ? 0 : r;
};
const clamp = (n: number, lo: number, hi: number) => round(Math.max(lo, Math.min(hi, n)));
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const KEY_RE = /^[a-z][a-z0-9_]{0,31}$/;
const FACT_RE = /^[a-z][a-z0-9_]{0,31}(\.[a-z0-9_]{1,32}){0,3}$/;

// mulberry32. The generator state is one uint32 stored in State.rng.
export function draw(s: State): number {
  s.rng = (s.rng + 0x6d2b79f5) >>> 0;
  let t = s.rng;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

export function hourOf(minute: number): number {
  return Math.floor(minute / 60) % 24;
}

function checkNeeds(n: CharacterSim['needs'], who: string) {
  for (const k of ['purpose', 'rest', 'social'] as const) check(isNum(n[k]) && n[k] >= 0 && n[k] <= 1, `${who}: need ${k} must be 0..1`);
}

export function createState(seed: number, cast: Cast): State {
  check(Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff, 'seed must be a uint32');
  const s: State = {
    version: 0, seed, rng: seed, minute: 0, next_event: 1,
    places: {}, characters: {}, stock: {}, trust: {}, facts: {}, beliefs: {}, quests: {},
  };
  for (const id of keys(cast.places)) {
    check(KEY_RE.test(id), `bad place id ${id}`);
    s.places[id] = { name: String(cast.places[id].name), flags: {} };
  }
  for (const place of keys(cast.place_stock)) {
    check(has(s.places, place), `stock for unknown place ${place}`);
    for (const item of keys(cast.place_stock[place])) setStock(s, `${place}.${item}`, cast.place_stock[place][item]);
  }
  for (const fact of keys(cast.facts ?? {})) {
    check(FACT_RE.test(fact), `bad fact key ${fact}`);
    s.facts[fact] = (cast.facts ?? {})[fact];
  }
  for (const c of cast.characters) {
    check(KEY_RE.test(c.id) && !has(s.characters, c.id) && !has(s.places, c.id), `bad or duplicate character id ${c.id}`);
    const sim = c.sim ?? null;
    if (sim) {
      checkNeeds(sim.needs, c.id);
      const sc = sim.schedule;
      // Hours 0..23 and in order, so work_end is always a reached hour (the wage pays then).
      check(sc && [sc.wake, sc.work_start, sc.work_end, sc.sleep].every((h) => Number.isInteger(h) && h >= 0 && h <= 23)
        && sc.wake <= sc.work_start && sc.work_start < sc.work_end && sc.work_end <= sc.sleep, `${c.id}: bad schedule`);
      check(typeof sim.work === 'string' && has(s.places, sim.work), `${c.id}: unknown work place`);
      check(isNum(sim.lying_rate) && sim.lying_rate >= 0 && sim.lying_rate <= 1, `${c.id}: lying_rate must be 0..1`);
      check(isNum(sim.wage) && sim.wage >= 0, `${c.id}: wage must be >= 0`);
      const w = sim.purpose_weights;
      check(w && ['trade_news', 'deceive', 'ask_favor'].every((k) => isNum((w as any)[k]) && (w as any)[k] >= 0),
        `${c.id}: purpose weights must be >= 0`);
    }
    s.characters[c.id] = {
      name: String(c.name), visitor: !sim,
      needs: sim ? { money: 0, purpose: sim.needs.purpose, rest: sim.needs.rest, social: sim.needs.social } : null,
      schedule: sim ? { wake: sim.schedule.wake, work_start: sim.schedule.work_start, work_end: sim.schedule.work_end,
        sleep: sim.schedule.sleep } : null,
      work: sim ? sim.work : null, wage: sim ? sim.wage : 0,
      purpose_weights: sim ? { trade_news: sim.purpose_weights.trade_news, deceive: sim.purpose_weights.deceive,
        ask_favor: sim.purpose_weights.ask_favor } : null,
      lying_rate: sim ? sim.lying_rate : 0,
    };
    if (sim) {
      setStock(s, `${c.id}.cash`, sim.cash);
      // Residents can carry parts (lend / buy / quest repair). Start at 0.
      setStock(s, `${c.id}.parts`, 0);
    }
  }
  // Directed trust from every resident toward every other character.
  for (const from of residents(s)) for (const to of keys(s.characters)) if (from !== to) s.trust[`${from}|${to}`] = 0;
  seedBeliefs(s);
  syncMoney(s);
  return s;
}

// Seed beliefs from ground-truth facts (may later diverge via deceive scenes).
function seedBeliefs(s: State, onlyMissing = false) {
  for (const id of residents(s)) {
    for (const fact of keys(s.facts)) {
      if (onlyMissing && has(s.beliefs, `${id}|${fact}`)) continue;
      s.beliefs[`${id}|${fact}`] = {
        value: s.facts[fact], confidence: 0.7, source: 'seed', learned_at: 0,
      };
    }
  }
}

export const BREEZE_FALLBACK_WHY = 'breeze fallback after scene checks failed';

// Scene census for sim/state:snapshot. canned = the breeze fallback was posted
// (its why survives commit and abandon; the "fallback:" error marker does not).
export function summarizeScenes(
  rows: { status: string; live?: boolean; remapped?: boolean; _creationTime?: number; scene?: { why?: string } | null }[],
) {
  const byStatus: Record<string, number> = {};
  let canned = 0;
  // Counted on top of the buckets below: a remapped row can still be model-written,
  // so a purpose-starved town shows here even when canned reads low.
  let remapped = 0;
  // Rows begun before the remapped field existed: their remap is unknown, not 0.
  let remappedUnknown = 0;
  const times = rows.map((r) => r._creationTime).filter((t): t is number => typeof t === 'number');
  let live = 0;
  let model = 0;
  let noScene = 0;
  for (const r of rows) {
    byStatus[r.status] = (byStatus[r.status] ?? 0) + 1;
    if (r.remapped) remapped += 1;
    else if (r.remapped === undefined) remappedUnknown += 1;
    if (r.live) live += 1;
    else if (!r.scene) noScene += 1;
    else if (r.scene.why === BREEZE_FALLBACK_WHY) canned += 1;
    else model += 1;
  }
  return {
    total: rows.length, byStatus, canned, live, model, noScene, remapped, remappedUnknown,
    oldest: times.length ? Math.min(...times) : null,
    newest: times.length ? Math.max(...times) : null,
  };
}

// Visitors (sim: null on the card: Orion, Juniper) are not driven by the NPC
// agent loop, so chats with them are live, never pre-written scenes.
export function isLiveChat(cast: Cast, names: string[], anyHuman: boolean): boolean {
  if (anyHuman) return true;
  const visitors = new Set(cast.characters.filter((c) => !c.sim).map((c) => String(c.name)));
  return names.some((n) => visitors.has(n));
}

// A state saved before PR 3 (live world, version 1280 on 2026-12-09) has no
// beliefs key, no card facts and no resident parts stock. The missing beliefs
// key made every check throw, so every scene was "not affordable" and every
// purpose remapped to breeze. Missing facts and parts left only lend_cash and
// agree results. Fill only what is missing, the way createState would; never
// overwrite a value the world already holds. Same object back when complete.
export function upgradeState(s: State, cast: Cast): State {
  const missingFacts = keys(cast.facts ?? {}).filter((f) => !has(s.facts ?? {}, f));
  const missingParts = residents(s).filter((id) => !has(s.stock, `${id}.parts`));
  const hasBeliefs = !!s.beliefs && typeof s.beliefs === 'object';
  const allFacts = keys(s.facts ?? {}).concat(missingFacts);
  const missingBeliefs = !hasBeliefs
    || residents(s).some((id) => allFacts.some((f) => !has(s.beliefs, `${id}|${f}`)));
  if (!missingFacts.length && !missingParts.length && !missingBeliefs) return s;
  const next = clone(s);
  next.facts = next.facts ?? {};
  for (const f of missingFacts) next.facts[f] = (cast.facts ?? {})[f];
  for (const id of missingParts) setStock(next, `${id}.parts`, 0);
  if (!hasBeliefs) next.beliefs = {};
  const before = keys(next.beliefs).length;
  seedBeliefs(next, true);
  next.upgrades = (next.upgrades ?? []).concat([{
    at_version: s.version,
    facts: missingFacts,
    parts: missingParts.length,
    beliefs: keys(next.beliefs).length - before,
  }]);
  return next;
}

function setStock(s: State, key: string, n: number) {
  check(Number.isInteger(n) && n >= 0, `stock ${key} must be an integer >= 0`);
  s.stock[key] = n;
}
export function residents(s: State): string[] {
  return keys(s.characters).filter((id) => !s.characters[id].visitor);
}
function itemNames(s: State): Set<string> {
  return new Set(keys(s.stock).map((k) => k.slice(k.indexOf('.') + 1)));
}
// Items an owner of this kind (place or resident) already holds somewhere:
// a new stock key is allowed only for those (workshop.coffee yes, diner.cash no).
function itemsFor(s: State, ownerIsPlace: boolean): Set<string> {
  const out = new Set<string>();
  for (const k of keys(s.stock)) {
    const dot = k.indexOf('.');
    if (has(s.places, k.slice(0, dot)) === ownerIsPlace) out.add(k.slice(dot + 1));
  }
  return out;
}
function syncMoney(s: State) {
  for (const id of residents(s)) {
    s.characters[id].needs!.money = clamp(1 - (s.stock[`${id}.cash`] ?? 0) / MONEY_COMFORT, 0, 1);
  }
}
function placeOwner(s: State, place: string): string | null {
  return residents(s).find((id) => s.characters[id].work === place) ?? null;
}

// ---- effects: the closed set. Every effect is validated before anything mutates. ----

// Validate one effect and rebuild it as exactly {op, target, value}: extra
// keys never reach the state or the simEvents row (its validator is strict).
function normEffect(s: State, raw: unknown, reserved: boolean): Effect {
  check(raw !== null && typeof raw === 'object' && !Array.isArray(raw), 'effect must be an object');
  const r = raw as Record<string, unknown>;
  check(typeof r.op === 'string' && EFFECT_OPS.includes(r.op), `unknown effect op ${String(r.op)}`);
  check(typeof r.target === 'string', 'effect target must be a string');
  const v = r.value;
  check(isNum(v) || typeof v === 'string' || typeof v === 'boolean', 'effect value must be number, string or boolean');
  const e: Effect = { op: r.op as EffectOp, target: r.target, value: v };
  if (e.op === 'stock_delta') {
    const dot = e.target.indexOf('.');
    const owner = e.target.slice(0, dot);
    const item = e.target.slice(dot + 1);
    const isPlace = has(s.places, owner);
    check(dot > 0 && (isPlace || (has(s.characters, owner) && !s.characters[owner].visitor)),
      `stock_delta: unknown owner in ${e.target}`);
    check(has(s.stock, e.target) || itemsFor(s, isPlace).has(item),
      `stock_delta: unknown item in ${e.target} (${isPlace ? 'places' : 'residents'} hold ${[...itemsFor(s, isPlace)].join(', ')})`);
    check(isNum(v) && Number.isInteger(v) && Math.abs(v) <= 1000, 'stock_delta value must be an integer within ±1000');
  } else if (e.op === 'need_delta') {
    const [id, need] = e.target.split('.');
    check(has(s.characters, id) && !s.characters[id].visitor, `need_delta: unknown resident ${id}`);
    check(need === 'rest' || need === 'social' || need === 'purpose',
      `need_delta: need must be rest, social or purpose (money follows cash: use stock_delta on ${id}.cash)`);
    check(isNum(v) && Math.abs(v) <= 1, 'need_delta value must be a number within ±1');
  } else if (e.op === 'trust_delta') {
    check(has(s.trust, e.target), `trust_delta: unknown pair ${e.target} (use from|to)`);
    check(isNum(v) && Math.abs(v) <= 2, 'trust_delta value must be a number within ±2');
  } else if (e.op === 'fact_set') {
    check(FACT_RE.test(e.target), `fact_set: bad fact key ${e.target}`);
    check(reserved || !/^(rumor|quest)\./.test(e.target), `fact_set: ${e.target} is reserved (rumor.* and quest.* are written by the sim)`);
    check(typeof v !== 'string' || v.length <= 200, 'fact_set: string value over 200 chars');
  } else if (e.op === 'belief_set') {
    const bar = e.target.indexOf('|');
    const who = e.target.slice(0, bar);
    const fact = e.target.slice(bar + 1);
    check(bar > 0 && has(s.characters, who) && !s.characters[who].visitor, `belief_set: unknown resident in ${e.target}`);
    check(FACT_RE.test(fact) && has(s.facts, fact), `belief_set: unknown fact ${fact}`);
    check(typeof v === typeof s.facts[fact], `belief_set: value type must match fact ${fact}`);
    const src = r.source;
    check(typeof src === 'string' && src.length > 0 && src.length <= 64, 'belief_set: source required');
    e.source = src;
  } else {
    const parts = e.target.split('.');
    check(parts.length === 2 && has(s.places, parts[0]), `place_flag: unknown place in ${e.target}`);
    check(KEY_RE.test(parts[1]), `place_flag: bad flag name in ${e.target}`);
  }
  return e;
}

const plainFact = (k: string) => !/^(rumor|quest)\./.test(k);

// Refuse new keys past the fact and flag limits (never evict real facts).
function checkLimits(s: State, effects: Effect[]) {
  const newFacts = new Set(effects.filter((e) => e.op === 'fact_set' && plainFact(e.target) && !has(s.facts, e.target))
    .map((e) => e.target));
  const facts = Object.keys(s.facts).filter(plainFact).length;
  check(facts + newFacts.size <= MAX_FACTS, `fact limit: ${MAX_FACTS} facts already set, refusing new keys`);
  const newBeliefs = new Set(effects.filter((e) => e.op === 'belief_set' && !has(s.beliefs, e.target))
    .map((e) => e.target));
  check(Object.keys(s.beliefs).length + newBeliefs.size <= MAX_BELIEFS,
    `belief limit: ${MAX_BELIEFS} beliefs already set, refusing new keys`);
  for (const place of keys(s.places)) {
    const flags = s.places[place].flags;
    const added = new Set(effects.filter((e) => e.op === 'place_flag' && e.target.startsWith(`${place}.`)
      && !has(flags, e.target.slice(place.length + 1))).map((e) => e.target));
    check(Object.keys(flags).length + added.size <= MAX_FLAGS_PER_PLACE, `flag limit: ${place} has ${MAX_FLAGS_PER_PLACE} flags`);
  }
}

function applyEffect(s: State, e: Effect): void {
  const v = e.value;
  if (e.op === 'stock_delta') s.stock[e.target] = Math.max(0, (s.stock[e.target] ?? 0) + (v as number));
  else if (e.op === 'need_delta') {
    const [id, need] = e.target.split('.');
    const needs = s.characters[id].needs!;
    needs[need as NeedName] = clamp(needs[need as NeedName] + (v as number), 0, 1);
  } else if (e.op === 'trust_delta') s.trust[e.target] = clamp(s.trust[e.target] + (v as number), -1, 1);
  else if (e.op === 'fact_set') s.facts[e.target] = v;
  else if (e.op === 'belief_set') {
    s.beliefs[e.target] = {
      value: v, confidence: 0.7, source: String(e.source ?? 'unknown'), learned_at: s.minute,
    };
  } else {
    const [place, flag] = e.target.split('.');
    s.places[place].flags[flag] = v;
  }
}

// ---- conditions (quest goals): AND of comparisons over the state ----

const NEED_NAMES: readonly string[] = ['money', 'purpose', 'rest', 'social'];

// Own-property reads only, so targets like `constructor` or `__proto__` read
// as missing instead of reaching Object.prototype.
export function readTarget(s: State, c: Condition): Value | undefined {
  if (c.kind === 'stock') return has(s.stock, c.target) ? s.stock[c.target] : 0;
  if (c.kind === 'fact') return has(s.facts, c.target) ? s.facts[c.target] : undefined;
  if (c.kind === 'trust') return has(s.trust, c.target) ? s.trust[c.target] : undefined;
  const [id, need] = c.target.split('.');
  if (!has(s.characters, id) || !NEED_NAMES.includes(need)) return undefined;
  return s.characters[id].needs?.[need as NeedName];
}

// Validate one condition and rebuild it as exactly {kind, target, cmp, value}.
function normCondition(s: State, raw: unknown): Condition {
  check(raw !== null && typeof raw === 'object' && !Array.isArray(raw), 'condition must be an object');
  const r = raw as Record<string, unknown>;
  check(typeof r.kind === 'string' && ['stock', 'fact', 'need', 'trust'].includes(r.kind), `unknown condition kind ${String(r.kind)}`);
  check(typeof r.cmp === 'string' && ['>=', '<=', '>', '<', '==', '!='].includes(r.cmp), `unknown comparison ${String(r.cmp)}`);
  check(typeof r.target === 'string', 'condition target must be a string');
  const v = r.value;
  check(isNum(v) || typeof v === 'string' || typeof v === 'boolean', 'condition value must be a scalar');
  const c: Condition = { kind: r.kind as Condition['kind'], target: r.target, cmp: r.cmp as Cmp, value: v };
  if (c.kind === 'fact') check(FACT_RE.test(c.target), `bad fact key ${c.target}`);
  else {
    check(isNum(c.value) || c.cmp === '==' || c.cmp === '!=', `${c.kind} conditions compare numbers`);
    if (c.kind === 'stock') {
      const dot = c.target.indexOf('.');
      const owner = c.target.slice(0, dot);
      check(dot > 0 && (has(s.places, owner) || has(s.characters, owner)) && KEY_RE.test(c.target.slice(dot + 1)),
        `stock condition: target must be <owner>.<item> with a known owner, got ${c.target}`);
    } else check(readTarget(s, c) !== undefined, `${c.kind} condition: unknown target ${c.target}`);
  }
  return c;
}

// Refuse a goal outside what its target can hold, such as trust >= 1.5 when trust stops at 1.
// Conditions on one target are judged together, so >= 0.8 with < 0.2 is refused too. This
// asks only whether the values exist, never whether the residents are likely to get there.
// It runs when the quest is posted. A quest that is already open is left alone.
function checkGoalPossible(s: State, goal: Condition[]) {
  const groups: Record<string, Condition[]> = {};
  for (const c of goal) (groups[`${c.kind} ${c.target}`] ??= []).push(c);
  for (const key of keys(groups)) {
    const { values, rule } = valuesToTry(s, groups[key]);
    check(values.some((v) => groups[key].every((c) => holds(v, c))),
      `quest goal can never hold: ${key} ${groups[key].map((c) => `${c.cmp} ${String(c.value).slice(0, 40)}`).join(' and ')} (${rule})`);
  }
}

// Values that decide whether conditions on one target can hold together. A comparison only
// changes its answer at the number it names, so those numbers and the gaps beside them are enough.
// Money need moves in steps of 1/MONEY_COMFORT and follows cash; neither is checked here, so
// such a goal opens even when it cannot hold.
function valuesToTry(s: State, conditions: Condition[]): { values: Value[]; rule: string } {
  const { kind, target } = conditions[0];
  const wanted = conditions.map((c) => c.value);
  const nums = wanted.filter(isNum);
  if (kind === 'stock') {
    const dot = target.indexOf('.');
    const owner = target.slice(0, dot);
    const isPlace = has(s.places, owner);
    const canHold = has(s.stock, target)
      || ((isPlace || !s.characters[owner].visitor) && itemsFor(s, isPlace).has(target.slice(dot + 1)));
    if (!canHold) return { values: [0], rule: `${owner} can never hold that item, so it stays 0` };
    return {
      values: [0, ...nums.flatMap((n) => [Math.floor(n), Math.floor(n) + 1])].filter((n) => n >= 0),
      rule: 'stock is a whole number, 0 or more',
    };
  }
  // A fact can be set to any number there is.
  const [lo, hi] = kind === 'trust' ? [-1, 1] : kind === 'need' ? [0, 1]
    : [-Number.MAX_VALUE, Number.MAX_VALUE];
  const edges = [lo, hi, ...nums.filter((n) => n > lo && n < hi)].sort((a, b) => a - b);
  const values: Value[] = edges.concat(edges.slice(1).map((n, i) => n / 2 + edges[i] / 2));
  if (kind !== 'fact') return { values, rule: `${kind} stays between ${lo} and ${hi}` };
  // The last one is a text that no condition names.
  return { values: values.concat(wanted, `${wanted.join('')}~`), rule: 'no single value fits, and only numbers have an order' };
}

function normEffects(s: State, raw: unknown, max: number, what: string, reserved: boolean): Effect[] {
  if (raw === undefined || raw === null) return [];
  check(Array.isArray(raw) && raw.length <= max, `${what} must be a list of at most ${max}`);
  return raw.map((e) => normEffect(s, e, reserved));
}

export function checkInjectSource(source: unknown): void {
  check(typeof source === 'string' && INJECT_SOURCES.includes(source),
    `source ${String(source)} cannot be injected (allowed: ${INJECT_SOURCES.join(', ')}; only the tick makes sim events)`);
}

export function checkCondition(s: State, c: Condition): boolean {
  return holds(readTarget(s, c), c);
}

function holds(a: Value | undefined, c: Condition): boolean {
  if (c.cmp === '==') return a === c.value;
  if (c.cmp === '!=') return a !== c.value;
  if (!isNum(a) || !isNum(c.value)) return false;
  if (c.cmp === '>=') return a >= c.value;
  if (c.cmp === '<=') return a <= c.value;
  if (c.cmp === '>') return a > c.value;
  return a < c.value;
}

export function goalMet(s: State, goal: Condition[]): boolean {
  return goal.every((c) => checkCondition(s, c));
}

// ---- the entity rule ----

// Names that are not a place, item or character in the state. Matches ids,
// display names and first names, case-insensitively.
export function checkEntities(s: State, names: string[]): string[] {
  const known = new Set<string>();
  const add = (n: string) => known.add(n.trim().toLowerCase());
  for (const id of keys(s.places)) { add(id); add(s.places[id].name); }
  for (const id of keys(s.characters)) {
    const name = s.characters[id].name;
    add(id); add(name);
    for (const part of name.split(' ')) add(part);
  }
  for (const k of keys(s.stock)) add(k);
  for (const item of itemNames(s)) add(item);
  return names.filter((n) => !known.has(String(n).trim().toLowerCase()));
}

// ---- the ONE apply path: every event (tick template, quest result, Juniper) ----

export function applyEvent(state: State, input: EventInput): { state: State; event: AppliedEvent } {
  return applyCore(state, input, false);
}

// `reserved` lets the tick itself write quest.* facts (quest results). It is
// the same apply path; Juniper's events always go through applyEvent.
function applyCore(state: State, input: EventInput, reserved: boolean): { state: State; event: AppliedEvent } {
  check(input !== null && typeof input === 'object', 'event must be an object');
  check(SOURCES.includes(input.source), `unknown source ${String(input.source)} (allowed: ${SOURCES.join(', ')})`);
  check(typeof input.kind === 'string' && KEY_RE.test(input.kind), 'kind must be a short snake_case word');
  check(typeof input.title === 'string' && input.title.trim().length > 0 && input.title.length <= 200, 'title must be 1..200 chars');
  const place = input.place ?? null;
  if (place !== null) check(typeof place === 'string' && has(state.places, place), `unknown place ${String(place)}`);
  const s = clone(state);
  const effects = normEffects(s, input.effects, MAX_EFFECTS, 'effects', reserved);
  checkLimits(s, effects);
  const rawQuest = input.quest ?? null;
  let quest: Quest | null = null;
  const id = `e${s.next_event}`;
  if (rawQuest !== null) {
    check(typeof rawQuest === 'object' && !Array.isArray(rawQuest), 'quest must be an object');
    check(Array.isArray(rawQuest.goal) && rawQuest.goal.length >= 1 && rawQuest.goal.length <= 8, 'quest goal needs 1..8 conditions');
    const goal = rawQuest.goal.map((c) => normCondition(s, c));
    checkGoalPossible(s, goal);
    check(Array.isArray(rawQuest.participants) && rawQuest.participants.length >= 1 && rawQuest.participants.length <= 8,
      'quest needs 1..8 participants');
    const missing = rawQuest.participants.filter((p) => typeof p !== 'string' || !has(s.characters, p));
    check(missing.length === 0, `unknown quest participants (use character ids): ${missing.map(String).join(', ')}`);
    check(isNum(rawQuest.deadline_in_minutes) && rawQuest.deadline_in_minutes >= STEP_MINUTES
      && rawQuest.deadline_in_minutes <= 14 * 1440, 'deadline_in_minutes must be 5..20160');
    // One slot stays free for the quest.<id> result fact the tick adds.
    const reward = normEffects(s, rawQuest.reward, MAX_EFFECTS - 1, 'quest reward', false);
    const penalty = normEffects(s, rawQuest.penalty, MAX_EFFECTS - 1, 'quest penalty', false);
    const open = keys(s.quests).filter((q) => s.quests[q].status === 'open').length;
    check(open < MAX_OPEN_QUESTS, `open quest limit: ${MAX_OPEN_QUESTS} quests already open`);
    quest = {
      id, title: input.title, goal, participants: rawQuest.participants.map(String),
      deadline: s.minute + Math.floor(rawQuest.deadline_in_minutes), reward, penalty,
      status: 'open', opened_at: s.minute, resolved_at: null, error: null,
    };
  }
  s.next_event += 1;
  for (const e of effects) applyEffect(s, e);
  let status: EventStatus = 'applied';
  if (quest) {
    s.quests[id] = quest;
    status = 'quest_opened';
  } else if (effects.length === 0) {
    // Free text with no effects is a rumor: something to talk about, no numbers move.
    s.facts[`rumor.${id}`] = input.title;
    pruneRumors(s);
    status = 'rumor';
  }
  syncMoney(s);
  s.version += 1;
  const event: AppliedEvent = {
    id, minute: s.minute, source: input.source as Source, kind: input.kind, title: input.title,
    place, effects: clone(effects), seed: state.rng, status, reason: null,
  };
  return { state: s, event };
}

function pruneRumors(s: State) {
  const rumors = Object.keys(s.facts).filter((k) => k.startsWith('rumor.e'))
    .sort((a, b) => Number(a.slice(7)) - Number(b.slice(7)));
  for (const k of rumors.slice(0, Math.max(0, rumors.length - MAX_RUMORS))) delete s.facts[k];
}

// ---- templates: seeded Poisson arrivals ----

type Built = { title: string; place: string | null; effects: Effect[] } | null;
type Template = { kind: string; per_hour: number; build: (s: State) => Built };

function pick<T>(s: State, items: T[], weight: (t: T) => number): T | null {
  const total = items.reduce((sum, t) => sum + weight(t), 0);
  if (!items.length || total <= 0) return null;
  let r = draw(s) * total;
  for (const t of items) {
    r -= weight(t);
    if (r < 0) return t;
  }
  return items[items.length - 1];
}

export const TEMPLATES: readonly Template[] = [
  {
    kind: 'coffee_delivery', per_hour: 1 / 16,
    build: (s) => has(s.stock, 'diner.coffee')
      ? { title: 'A coffee delivery arrives at the diner.', place: 'diner',
        effects: [{ op: 'stock_delta', target: 'diner.coffee', value: 8 }] }
      : null,
  },
  {
    kind: 'parts_delivery', per_hour: 1 / 10,
    build: (s) => has(s.stock, 'workshop.parts')
      ? { title: 'A box of parts arrives at the workshop.', place: 'workshop',
        effects: [{ op: 'stock_delta', target: 'workshop.parts', value: 3 }] }
      : null,
  },
  {
    kind: 'breakdown', per_hour: 1 / 16,
    // Keep place flag + generator.fixed fact in sync (scenes/quests read the fact).
    build: (s) => {
      if (!has(s.places, 'workshop') || s.places.workshop.flags.broken === true) return null;
      const effects: Effect[] = [{ op: 'place_flag', target: 'workshop.broken', value: true }];
      if (has(s.facts, 'generator.fixed')) {
        effects.push({ op: 'fact_set', target: 'generator.fixed', value: false });
      }
      return { title: 'The workshop generator breaks down.', place: 'workshop', effects };
    },
  },
  {
    kind: 'repair', per_hour: 1 / 3,
    build: (s) => {
      if (!has(s.places, 'workshop') || s.places.workshop.flags.broken !== true) return null;
      if ((s.stock['workshop.parts'] ?? 0) < 2) return null;
      // Skip the silent tick repair when dialogue already fixed the fact.
      if (has(s.facts, 'generator.fixed') && s.facts['generator.fixed'] === true) return null;
      const effects: Effect[] = [
        { op: 'stock_delta', target: 'workshop.parts', value: -2 },
        { op: 'place_flag', target: 'workshop.broken', value: false }];
      if (has(s.facts, 'generator.fixed')) {
        effects.push({ op: 'fact_set', target: 'generator.fixed', value: true });
      }
      const fixer = placeOwner(s, 'workshop');
      if (fixer) effects.push({ op: 'need_delta', target: `${fixer}.purpose`, value: -0.2 });
      return { title: 'The workshop generator is fixed with two parts.', place: 'workshop', effects };
    },
  },
  {
    kind: 'gossip', per_hour: 1 / 2,
    build: (s) => {
      const who = residents(s);
      const speaker = pick(s, who, (id) => {
        const w = s.characters[id].purpose_weights!;
        return w.trade_news + w.deceive;
      });
      if (!speaker) return null;
      const listener = pick(s, who.filter((id) => id !== speaker), () => 1);
      if (!listener) return null;
      const lie = draw(s) < s.characters[speaker].lying_rate;
      const caught = lie && draw(s) < 0.5;
      const a = s.characters[speaker].name;
      const b = s.characters[listener].name;
      return {
        title: caught ? `${b} catches ${a} spinning a story.` : `${a} passes some news to ${b}.`,
        place: null,
        effects: [
          { op: 'trust_delta', target: `${listener}|${speaker}`, value: caught ? -0.1 : 0.03 },
          { op: 'need_delta', target: `${speaker}.social`, value: -0.05 },
          { op: 'need_delta', target: `${listener}.social`, value: -0.05 }],
      };
    },
  },
  {
    kind: 'favor', per_hour: 1 / 4,
    build: (s) => {
      const who = residents(s);
      const asker = pick(s, who, (id) => s.characters[id].purpose_weights!.ask_favor + s.characters[id].needs!.money);
      if (!asker) return null;
      const helper = pick(s, who.filter((id) => id !== asker && (s.stock[`${id}.cash`] ?? 0) >= 2), () => 1);
      if (!helper) return null;
      return {
        title: `${s.characters[helper].name} lends ${s.characters[asker].name} two cash.`, place: null,
        effects: [
          { op: 'stock_delta', target: `${helper}.cash`, value: -2 },
          { op: 'stock_delta', target: `${asker}.cash`, value: 2 },
          { op: 'trust_delta', target: `${asker}|${helper}`, value: 0.06 }],
      };
    },
  },
];

// ---- the tick ----

function inQuest(s: State, id: string): boolean {
  return keys(s.quests).some((q) => s.quests[q]?.status === 'open' && Array.isArray(s.quests[q].participants)
    && s.quests[q].participants.includes(id));
}

// Needs drift by schedule, one STEP_MINUTES step. Needs are wants: 0 means
// satisfied, 1 means urgent.
function drift(s: State) {
  const hour = hourOf(s.minute);
  for (const id of residents(s)) {
    const c = s.characters[id];
    const n = c.needs!;
    const sc = c.schedule!;
    const asleep = hour < sc.wake || hour >= sc.sleep;
    const working = hour >= sc.work_start && hour < sc.work_end;
    n.rest = clamp(n.rest + (asleep ? -0.015 : working ? 0.005 : 0.002), 0, 1);
    n.social = clamp(n.social + (asleep ? 0 : working ? 0.001 : 0.003), 0, 1);
    n.purpose = clamp(n.purpose + (inQuest(s, id) ? 0.004 : -0.0005), 0, 1);
  }
}

// Routine, schedule-driven events at the top of an hour: meals and wages.
function routines(s: State): EventInput[] {
  if (s.minute % 60 !== 0) return [];
  const hour = hourOf(s.minute);
  const out: EventInput[] = [];
  const owner = placeOwner(s, 'diner');
  let coffee = s.stock['diner.coffee'] ?? 0;
  for (const id of residents(s)) {
    const c = s.characters[id];
    const sc = c.schedule!;
    if (MEAL_HOURS.includes(hour) && hour >= sc.wake && hour < sc.sleep && coffee > 0
      && (id === owner || (s.stock[`${id}.cash`] ?? 0) >= COFFEE_PRICE)) {
      coffee -= 1;
      const effects: Effect[] = [
        { op: 'stock_delta', target: 'diner.coffee', value: -1 },
        { op: 'need_delta', target: `${id}.rest`, value: -0.08 },
        { op: 'need_delta', target: `${id}.social`, value: -0.06 }];
      if (id !== owner) {
        effects.push({ op: 'stock_delta', target: `${id}.cash`, value: -COFFEE_PRICE });
        if (owner) effects.push({ op: 'stock_delta', target: `${owner}.cash`, value: COFFEE_PRICE });
      }
      out.push({ source: 'sim', kind: 'meal', title: `${c.name} has a coffee at the diner.`, place: 'diner', effects });
    }
    if (hour === sc.work_end && c.wage > 0) {
      out.push({ source: 'sim', kind: 'wage', title: `${c.name} is paid for the day.`, place: c.work,
        effects: [{ op: 'stock_delta', target: `${id}.cash`, value: c.wage }] });
    }
  }
  return out;
}

function questNumber(id: string): number {
  return Number(id.slice(1)) || 0;
}

// Resolve open quests whose goal holds (succeeded) or whose deadline passed
// (failed). A quest whose resolution throws is abandoned with the reason and
// logged as a rejected event; the tick carries on (one bad quest must never
// wedge the cron).
export type QuestResolution = { id: string; outcome: 'succeeded' | 'failed' | 'abandoned' };

function resolveQuests(s0: State, out: AppliedEvent[], resolutions: QuestResolution[]): State {
  let s = s0;
  for (const qid of keys(s.quests)) {
    const q = s.quests[qid];
    if (q && typeof q === 'object' && q.status !== 'open') continue;
    try {
      check(q && typeof q === 'object' && Array.isArray(q.goal) && isNum(q.deadline), 'malformed quest');
      const met = goalMet(s, q.goal);
      if (!met && s.minute < q.deadline) continue;
      const outcome = met ? 'succeeded' : 'failed';
      const next = clone(s);
      next.quests[qid].status = outcome;
      next.quests[qid].resolved_at = s.minute;
      const r = applyCore(next, {
        source: 'sim', kind: 'quest_resolved', title: `Quest ${outcome}: ${q.title}`.slice(0, 200), place: null,
        effects: [{ op: 'fact_set', target: `quest.${qid}`, value: outcome }, ...(met ? q.reward : q.penalty)],
      }, true);
      s = r.state;
      out.push(r.event);
      resolutions.push({ id: qid, outcome });
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      s = clone(s);
      const title = typeof q?.title === 'string' ? q.title : qid;
      if (q && typeof q === 'object') {
        s.quests[qid].status = 'abandoned';
        s.quests[qid].resolved_at = s.minute;
        s.quests[qid].error = reason.slice(0, 200);
      } else delete s.quests[qid];
      out.push({
        id: '', minute: s.minute, source: 'sim', kind: 'quest_resolved', title: `Quest abandoned: ${title}`.slice(0, 200),
        place: null, effects: [], seed: s.rng, status: 'rejected', reason: reason.slice(0, 200),
      });
      resolutions.push({ id: qid, outcome: 'abandoned' });
    }
  }
  pruneQuests(s);
  return s;
}

// Keep the newest MAX_RESOLVED_QUESTS resolved quests; drop older ones and their quest.<id> facts.
function pruneQuests(s: State) {
  const done = keys(s.quests).filter((q) => s.quests[q].status !== 'open')
    .sort((a, b) => ((s.quests[a].resolved_at ?? 0) - (s.quests[b].resolved_at ?? 0)) || (questNumber(a) - questNumber(b)));
  for (const q of done.slice(0, Math.max(0, done.length - MAX_RESOLVED_QUESTS))) {
    delete s.quests[q];
    delete s.facts[`quest.${q}`];
  }
}

// Advance the world by `minutes` (a positive multiple of STEP_MINUTES, at most
// MAX_TICK_MINUTES). tick(s, 60) gives the same world and events as twelve
// tick(s, 5) calls, except `version`, which counts calls (+1 per tick call,
// +1 per applied event).
export function tick(state: State, minutes: number): {
  state: State;
  events: AppliedEvent[];
  questResolutions: QuestResolution[];
} {
  check(Number.isInteger(minutes) && minutes > 0 && minutes % STEP_MINUTES === 0 && minutes <= MAX_TICK_MINUTES,
    `minutes must be a positive multiple of ${STEP_MINUTES}, at most ${MAX_TICK_MINUTES}`);
  let s = clone(state);
  const events: AppliedEvent[] = [];
  const questResolutions: QuestResolution[] = [];
  for (let step = 0; step < minutes / STEP_MINUTES; step++) {
    s.minute += STEP_MINUTES;
    drift(s);
    for (const input of routines(s)) {
      const r = applyEvent(s, input);
      s = r.state;
      events.push(r.event);
    }
    for (const t of TEMPLATES) {
      const p = 1 - Math.exp(-t.per_hour * STEP_MINUTES / 60);
      if (draw(s) >= p) continue;
      const built = t.build(s);
      if (!built) continue;
      const r = applyEvent(s, { source: 'sim', kind: t.kind, ...built });
      s = r.state;
      events.push(r.event);
    }
    s = resolveQuests(s, events, questResolutions);
    syncMoney(s);
  }
  s.version += 1;
  return { state: s, events, questResolutions };
}

// ---- scenes (living-world design §4) ----

// Try applying effects without mutating `s`. Used to build the legal-results
// list: a result is only offered when the current world can afford it.
function effectsAffordable(s: State, effects: Effect[]): boolean {
  try {
    const t = clone(s);
    checkLimits(t, effects);
    for (const raw of effects) {
      const e = normEffect(t, raw, false);
      if (e.op === 'stock_delta' && isNum(e.value) && (t.stock[e.target] ?? 0) + e.value < 0) return false;
      applyEffect(t, e);
    }
    syncMoney(t);
    return true;
  } catch {
    return false;
  }
}

export function choosePurpose(state: State, participants: string[]): { purpose: Purpose; state: State } {
  check(participants.length === 2 && participants[0] !== participants[1], 'scene needs two distinct participants');
  for (const id of participants) check(has(state.characters, id), `unknown participant ${id}`);
  const s = clone(state);
  const lead = s.characters[participants[0]];
  // Visitors have no seeded beliefs and cannot be belief_set targets, so
  // trade_news/deceive would only ever yield agree_* leftovers — exclude them.
  const weights = lead.visitor
    ? PURPOSES.map((p) => (p === 'trade_news' || p === 'deceive' ? 0 : 1))
    : PURPOSES.map((p) => {
      const w = lead.purpose_weights!;
      const base = p === 'trade_news' ? w.trade_news
        : p === 'deceive' ? w.deceive
        : p === 'ask_favor' || p === 'persuade' ? w.ask_favor
        : 1;
      const need = lead.needs!;
      if (p === 'breeze') return base * (1 + need.social);
      if (p === 'quest_step') return base * (1 + 4 * need.purpose) * (inQuest(s, participants[0]) || inQuest(s, participants[1]) ? 1 : 0.05);
      if (p === 'deceive') return base * (0.2 + lead.lying_rate);
      return base;
    });
  let r = draw(s) * weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < PURPOSES.length; i++) {
    r -= weights[i];
    if (r < 0) return { purpose: PURPOSES[i], state: s };
  }
  return { purpose: 'breeze', state: s };
}

// ---- goal ranking for shared open quests ----
// When an open quest includes BOTH participants, results that bring its goal closer are
// listed first. Nothing in the town applies the head of the list: the list goes, in this
// order, into the prompt of the model that picks 0-2 ids (scenes.ts scenePrompt and
// resolveLive) and into the forecast request, and the pick is checked by id. So this is a
// hint to a model, not a rule about what happens. Only the order changes: the same results stay legal with the same
// effects, and with no shared open quest the list is returned as it was built.

// How far a condition is from holding: 0 once it holds. A value that is not a number has
// no "closer", so it is 1 until it holds.
function goalGap(s: State, c: Condition): number {
  if (checkCondition(s, c)) return 0;
  const cur = readTarget(s, c);
  if (!isNum(cur) || !isNum(c.value)) return 1;
  // Exactly on the value but not holding ('>', '<', '!='): the smallest possible gap.
  return Math.abs(c.value - cur) || 1e-6;
}

// A result moves up when it brings at least one goal condition closer and pushes none
// further away, over every shared open quest together. No quest outranks another: a
// result that helps one and sets another back keeps its ordinary place. A condition that
// already holds has nothing left to gain, so it stops pulling results up at once, before
// the next tick closes the quest.
function rankBySharedQuest(s: State, participants: string[], out: LegalResult[]): LegalResult[] {
  if (out.length < 2) return out;
  const goals = keys(s.quests)
    .map((qid) => s.quests[qid])
    // A malformed saved quest is skipped here and abandoned by the next tick (resolveQuests):
    // a hint about order must never cost the scene.
    .filter((q) => q?.status === 'open' && Array.isArray(q.participants) && Array.isArray(q.goal)
      && participants.every((p) => q.participants.includes(p)))
    .flatMap((q) => q.goal)
    .filter((c) => typeof c?.target === 'string');
  if (goals.every((c) => checkCondition(s, c))) return out;
  const before = goals.map((c) => goalGap(s, c));
  const advancing: LegalResult[] = [];
  const rest: LegalResult[] = [];
  for (const r of out) {
    const after = clone(s);
    for (const e of r.effects) applyEffect(after, e);
    syncMoney(after);
    const moved = goals.map((c, i) => goalGap(after, c) - before[i]);
    (moved.some((d) => d < 0) && moved.every((d) => d <= 0) ? advancing : rest).push(r);
  }
  return advancing.concat(rest);
}

// The same results in any order. The forecast baseline groups past scenes by their legal
// list; a quest reorders that list without changing what was possible.
export function sameLegalSet(a: unknown, b: unknown): boolean {
  if (!Array.isArray(a) || !Array.isArray(b)) return false;
  return JSON.stringify(a.map(String).sort()) === JSON.stringify(b.map(String).sort());
}

export function legalResults(s: State, participants: string[], purpose: Purpose): LegalResult[] {
  check(participants.length === 2 && participants[0] !== participants[1], 'scene needs two distinct participants');
  for (const id of participants) check(has(s.characters, id), `unknown participant ${id}`);
  if (purpose === 'breeze') return [];
  const [a, b] = participants;
  const an = s.characters[a].name;
  const bn = s.characters[b].name;
  const out: LegalResult[] = [];
  const add = (id: string, title: string, effects: Effect[]) => {
    if (!effectsAffordable(s, effects)) return;
    out.push({ id, title, effects: clone(effects) });
  };
  if (purpose === 'ask_favor' || purpose === 'persuade' || purpose === 'quest_step') {
    add('lend_parts', `${an} lends ${bn} one part`, [
      { op: 'stock_delta', target: `${a}.parts`, value: -1 },
      { op: 'stock_delta', target: `${b}.parts`, value: 1 },
      { op: 'trust_delta', target: `${b}|${a}`, value: 0.1 },
    ]);
    add('buy_part', `${bn} buys a workshop part for two cash`, [
      { op: 'stock_delta', target: 'workshop.parts', value: -1 },
      { op: 'stock_delta', target: `${b}.cash`, value: -2 },
      { op: 'stock_delta', target: `${b}.parts`, value: 1 },
    ]);
    add('lend_cash', `${an} lends ${bn} two cash`, [
      { op: 'stock_delta', target: `${a}.cash`, value: -2 },
      { op: 'stock_delta', target: `${b}.cash`, value: 2 },
      { op: 'trust_delta', target: `${b}|${a}`, value: 0.06 },
    ]);
  }
  if (purpose === 'trade_news' || purpose === 'deceive') {
    for (const fact of keys(s.facts)) {
      if (!plainFact(fact)) continue;
      const belief = s.beliefs[`${a}|${fact}`];
      if (!belief) continue;
      let value = belief.value;
      if (purpose === 'deceive' && typeof value === 'boolean') value = !value;
      add(`tell_${fact.replace(/\./g, '_')}`, `${an} tells ${bn} ${fact} is ${String(value)}`, [
        { op: 'belief_set', target: `${b}|${fact}`, value, source: a },
      ]);
    }
  }
  if (purpose === 'quest_step') {
    const shared = keys(s.quests).some((qid) => {
      const q = s.quests[qid];
      return q.status === 'open' && participants.every((p) => q.participants.includes(p));
    });
    // Quest/scenes read generator.fixed; tick templates read workshop.broken.
    // Offer repair only while the fact goal is unmet (t0 seeds fixed=false with
    // broken unset — that is a valid talk-path repair, not a no-op).
    const needsFix = !has(s.facts, 'generator.fixed') || s.facts['generator.fixed'] !== true;
    if (shared && needsFix) {
      // Prefer the participant who can afford the repair (usually the workshop hand).
      const fixer = [b, a].find((id) => (s.stock[`${id}.parts`] ?? 0) >= 3) ?? b;
      const fn = s.characters[fixer].name;
      add('repair_generator', `${fn} repairs the generator using three parts`, [
        { op: 'stock_delta', target: `${fixer}.parts`, value: -3 },
        { op: 'fact_set', target: 'generator.fixed', value: true },
        { op: 'place_flag', target: 'workshop.broken', value: false },
      ]);
    }
  }
  // Trust is seeded resident→anyone. Visitors have no outbound keys, so offer
  // every direction that already exists (both when both participants are residents).
  if (has(s.trust, `${a}|${b}`)) {
    add('agree', `${bn} agrees to help ${an}`, [
      { op: 'trust_delta', target: `${a}|${b}`, value: 0.05 },
    ]);
  }
  if (has(s.trust, `${b}|${a}`)) {
    add('agree_back', `${an} agrees to help ${bn}`, [
      { op: 'trust_delta', target: `${b}|${a}`, value: 0.05 },
    ]);
  }
  return rankBySharedQuest(s, participants, out);
}

// After the purpose roll, empty non-breeze legal lists (visitor trade_news/deceive,
// or any other unaffordable draw) become breeze so the row's label matches what
// can actually apply. A4's non-breeze denominator should count post-remap rows.
export function freezeSceneIntent(
  state: State,
  participants: string[],
): { purpose: Purpose; state: State; legal: LegalResult[]; remappedToBreeze: boolean } {
  const choice = choosePurpose(state, participants);
  const legal = legalResults(choice.state, participants, choice.purpose);
  if (choice.purpose !== 'breeze' && legal.length === 0) {
    return { purpose: 'breeze', state: choice.state, legal: [], remappedToBreeze: true };
  }
  return { purpose: choice.purpose, state: choice.state, legal, remappedToBreeze: false };
}

export function normalizeTownLine(text: string): string {
  return String(text).toLowerCase().replace(/[^a-z0-9\s]/g, ' ').replace(/\s+/g, ' ').trim();
}

export function isPartnerEcho(reply: string, partnerLine: string): boolean {
  const a = normalizeTownLine(reply);
  const b = normalizeTownLine(partnerLine);
  if (!a || !b) return false;
  if (a === b) return true;
  // After a question, only an exact copy counts (plain answers restate words).
  if (String(partnerLine).trim().endsWith('?')) return false;
  const aa = a.split(' ').filter(Boolean);
  const bb = new Set(b.split(' ').filter(Boolean));
  if (Math.min(aa.length, bb.size) < PARTNER_ECHO_MIN_WORDS) return false;
  const overlap = aa.filter((w) => bb.has(w)).length;
  const union = new Set([...aa, ...bb]).size;
  return union > 0 && overlap / union >= PARTNER_ECHO_MIN_OVERLAP;
}

// Proper-noun starters that are not character/place names (conservative gate).
const ENTITY_STARTERS = new Set([
  'The', 'That', 'This', 'It', 'We', 'You', 'Can', 'Could', 'Would', 'Do', 'Did',
  'Is', 'Are', 'Yes', 'No', 'Thanks', 'Thank', 'Hello', 'Hi', 'My', 'Your', 'Our',
  'Please', 'Let', 'If', 'But', 'And', 'So', 'Maybe', 'What', 'Where', 'When',
  'Why', 'How', 'There', 'Here', 'Okay', 'Ok', 'Sure', 'Well', 'Just', 'Also',
  'Good', 'Great', 'Fine', 'Alright', 'Right', 'Later', 'Today', 'Tonight',
  'Steady', 'Talk', 'See', 'Take', 'Care', 'Enough', 'Still', 'Already', 'Really',
]);

// Capitalized words that could be names. The first word of each sentence is
// skipped: English capitalizes it anyway ("Agreed.", "Sounds good.", "Then we
// go."). On 2026-12-08 every one of 14 live entity rejections was such a word or
// a real surname, none a made-up person. Trade-off: an invented name that opens
// a sentence ("Maggie will come.") now passes; mid-sentence ones still fail.
export function capitalizedNonStarters(text: string): string[] {
  const out: string[] = [];
  // A period after an initial or a title (T. Maggie, Mr. Maggie) does not end a sentence.
  for (const sentence of text.split(/(?<=(?<!\b(?:[A-Z]|Mr|Mrs|Ms|Dr|St))[.!?…])\s+|\n+/)) {
    const words = sentence.match(/\b[A-Z][a-zA-Z]+\b/g) ?? [];
    const first = sentence.match(/[A-Za-z]+/)?.[0];
    words.forEach((w, i) => { if (!(i === 0 && w === first)) out.push(w); });
  }
  return out;
}

export function validateScene(
  value: unknown,
  s: State,
  participants: string[],
  purpose: Purpose,
  legal: LegalResult[],
): Scene {
  check(value !== null && typeof value === 'object' && !Array.isArray(value), 'scene object required');
  const raw = value as Record<string, unknown>;
  for (const k of Object.keys(raw)) check(['lines', 'results', 'why'].includes(k), `unknown scene field ${k}`);
  check(Array.isArray(raw.lines) && raw.lines.length >= 3 && raw.lines.length <= 6, '3-6 lines required');
  check(Array.isArray(raw.results), 'results must be a list');
  const maxResults = purpose === 'breeze' ? 0 : 2;
  check((raw.results as unknown[]).length <= maxResults, `too many results for ${purpose}`);
  check(typeof raw.why === 'string' && raw.why.trim().length > 0 && raw.why.length <= 300, 'reason required');
  const results = (raw.results as unknown[]).map(String);
  check(new Set(results).size === results.length, 'duplicate results');
  check(results.every((id) => legal.some((r) => r.id === id)), 'illegal result');
  const names = participants.map((id) => s.characters[id].name);
  const lines: SceneLine[] = [];
  (raw.lines as unknown[]).forEach((row, i) => {
    check(row !== null && typeof row === 'object' && !Array.isArray(row), 'line must be an object');
    const l = row as Record<string, unknown>;
    for (const k of Object.keys(l)) check(['speaker', 'text'].includes(k), `unknown line field ${k}`);
    check(l.speaker === names[i % 2], 'speakers must alternate starting with the first participant');
    check(typeof l.text === 'string' && l.text.trim().length > 0 && l.text.length <= 400, 'invalid line');
    if (i > 0) check(!isPartnerEcho(String(l.text), lines[i - 1].text), 'partner echo');
    const ghosts = checkEntities(s, capitalizedNonStarters(String(l.text))
      .filter((w) => !ENTITY_STARTERS.has(w)));
    check(ghosts.length === 0, `unknown named entity: ${ghosts.join(', ')}`);
    lines.push({ speaker: String(l.speaker), text: String(l.text) });
  });
  const selected = results.flatMap((id) => legal.find((r) => r.id === id)!.effects);
  check(effectsAffordable(s, selected), 'combined results not affordable');
  return { lines, results, why: String(raw.why) };
}

// Apply chosen scene results plus the fixed breeze bonding deltas. Returns the
// new state; caller is responsible for versioning / persistence.
export function resolveScene(
  s: State,
  scene: Scene,
  participants: string[],
  legal: LegalResult[],
): State {
  const selected = scene.results.flatMap((id) => {
    const row = legal.find((r) => r.id === id);
    check(row, `unknown result ${id}`);
    return row!.effects;
  });
  check(effectsAffordable(s, selected), 'combined results not affordable');
  const next = clone(s);
  for (const e of selected) applyEffect(next, normEffect(next, e, false));
  // Chatting bonds people a little even on a breeze scene.
  for (const id of participants) {
    if (!next.characters[id].visitor && next.characters[id].needs) {
      applyEffect(next, { op: 'need_delta', target: `${id}.social`, value: BREEZE_SOCIAL_DELTA });
    }
  }
  // Bond both directions that exist so live argument order cannot skip a side.
  const [a, b] = participants;
  if (has(next.trust, `${a}|${b}`)) {
    applyEffect(next, { op: 'trust_delta', target: `${a}|${b}`, value: BREEZE_TRUST_DELTA });
  }
  if (has(next.trust, `${b}|${a}`)) {
    applyEffect(next, { op: 'trust_delta', target: `${b}|${a}`, value: BREEZE_TRUST_DELTA });
  }
  syncMoney(next);
  next.version += 1;
  return next;
}

// Live chats: validate a 0-2 pick from the frozen legal list (no line rewrite).
export function validateLiveResults(chosen: unknown, legal: LegalResult[]): string[] {
  check(Array.isArray(chosen) && chosen.length <= 2, 'live results must be 0..2 ids');
  const ids = chosen.map(String);
  check(new Set(ids).size === ids.length, 'duplicate live results');
  check(ids.every((id) => legal.some((r) => r.id === id)), 'illegal live result');
  return ids;
}

// Fallback when the scene writer fails checks twice: a short breeze with no results.
export function breezeFallback(participants: string[], s: State): Scene {
  const [a, b] = participants.map((id) => s.characters[id].name);
  return {
    lines: [
      { speaker: a, text: 'Good to see you.' },
      { speaker: b, text: 'You too. How is the day going?' },
      { speaker: a, text: 'Steady enough. Talk later.' },
    ],
    results: [],
    why: BREEZE_FALLBACK_WHY,
  };
}

// ---- prediction scoring (living-world design §6; PR 4) ----

/** Multi-label binary Brier: results are not mutually exclusive (0–2 may occur). */
export function brierScore(
  probabilities: Record<string, number>,
  chosen: string[],
  ids: string[],
): number {
  const keys = [...ids, 'none'];
  check(
    Object.keys(probabilities).length === keys.length && keys.every((k) => has(probabilities, k)),
    'forecast keys mismatch',
  );
  let sum = 0;
  for (const k of keys) {
    const p = probabilities[k];
    check(isNum(p) && p >= 0 && p <= 1, 'invalid probability');
    const y = k === 'none' ? Number(chosen.length === 0) : Number(chosen.includes(k));
    sum += (p - y) ** 2;
  }
  return sum / keys.length;
}

export function frequencyBaseline(samples: string[][], ids: string[]): Record<string, number> {
  check(samples.length > 0, 'no baseline samples');
  const out: Record<string, number> = {};
  for (const id of [...ids, 'none']) {
    out[id] = samples.filter((s) => (id === 'none' ? s.length === 0 : s.includes(id))).length
      / samples.length;
  }
  return out;
}
