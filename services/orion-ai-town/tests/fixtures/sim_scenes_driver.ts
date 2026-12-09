// Driver for tests/test_sim_scenes.py (A2–A4 core halves; A3 echo helpers).
import {
  SimError, applyEvent, breezeFallback, capitalizedNonStarters, checkEntities, choosePurpose,
  createState, freezeSceneIntent, isLiveChat, isPartnerEcho, legalResults, resolveScene, tick,
  summarizeScenes, upgradeState, validateLiveResults, validateScene,
} from './core.ts';
import { readFileSync } from 'node:fs';
import type { Purpose, Scene, State } from './core.ts';
import { SIM_CAST, SIM_SEED } from './seed.ts';

const out: Record<string, unknown> = {};
const j = (v: unknown) => JSON.stringify(v);
function err(fn: () => unknown): string | null {
  try { fn(); return null; } catch (e) { return (e instanceof SimError ? 'SimError: ' : 'Error: ') + (e as Error).message; }
}

const s0 = createState(SIM_SEED, SIM_CAST);

// Seed facts + beliefs exist for the scene / deceive path.
out.beliefs_seeded = {
  facts: s0.facts,
  mara_shipment: s0.beliefs['mara_vale|shipment.cancelled']?.value,
  nico_generator: s0.beliefs['nico_sable|generator.fixed']?.value,
  parts0: s0.stock['cam_lin.parts'],
};

// Give Cam parts so lend/repair results become affordable.
const withParts = applyEvent(s0, {
  source: 'juniper', kind: 'stock', title: 'Cam finds spare parts',
  effects: [{ op: 'stock_delta', target: 'cam_lin.parts', value: 4 }],
}).state;

// Open a shared quest so quest_step legal results appear.
const quested = applyEvent(withParts, {
  source: 'juniper', kind: 'quest', title: 'Fix the generator',
  quest: {
    goal: [{ kind: 'fact', target: 'generator.fixed', cmp: '==', value: true }],
    participants: ['cam_lin', 'sofia_bell'],
    deadline_in_minutes: 240,
    reward: [{ op: 'trust_delta', target: 'sofia_bell|cam_lin', value: 0.2 }],
    penalty: [{ op: 'trust_delta', target: 'sofia_bell|cam_lin', value: -0.1 }],
  },
}).state;

// A2: 100 generated scenes never name a ghost entity (check rejects first).
{
  let rejected = 0;
  let ghosts = 0;
  let lowerSlips = 0;
  const purposes: Purpose[] = ['breeze', 'ask_favor', 'trade_news', 'persuade', 'deceive', 'quest_step'];
  for (let i = 0; i < 100; i++) {
    const pair = i % 2 === 0 ? ['mara_vale', 'nico_sable'] : ['cam_lin', 'sofia_bell'];
    const state = pair[0] === 'cam_lin' ? quested : withParts;
    const choice = choosePurpose(JSON.parse(JSON.stringify(state)), pair);
    const legal = legalResults(choice.state, pair, choice.purpose);
    const good: Scene = breezeFallback(pair, choice.state);
    if (choice.purpose !== 'breeze' && legal.length) {
      good.results = [legal[0].id];
      good.why = 'test pick';
    }
    // Valid scene must pass.
    validateScene(good, choice.state, pair, choice.purpose === 'breeze' ? 'breeze' : choice.purpose, legal);
    // Ghost name must be rejected.
    const ghosted = {
      ...good,
      lines: [
        { speaker: good.lines[0].speaker, text: 'We should ask Maggie at the blacksmith.' },
        ...good.lines.slice(1),
      ],
    };
    const g = err(() => validateScene(ghosted, choice.state, pair, choice.purpose === 'breeze' ? 'breeze' : choice.purpose, legal));
    if (g) {
      rejected += 1;
      if (g.includes('Maggie')) ghosts += 1;
    }
    // Lowercase role nouns still slip past the capitalized extractor today.
    const lower = {
      ...good,
      lines: [
        { speaker: good.lines[0].speaker, text: 'ask the blacksmith about the baker already paid.' },
        ...good.lines.slice(1),
      ],
    };
    const lowerErr = err(() => validateScene(lower, choice.state, pair, choice.purpose === 'breeze' ? 'breeze' : choice.purpose, legal));
    if (lowerErr === null) lowerSlips += 1;
    void purposes;
  }
  out.a2 = { rejected, ghosts, samples: 100, maggie_caught: ghosts, lowercase_role_slips: lowerSlips };
}

// A3: partner-echo helpers flag the real c:578946 pattern; short answers allowed.
{
  out.a3 = {
    exact: isPartnerEcho('The shipment will arrive tomorrow.', 'the shipment will arrive tomorrow!'),
    near: isPartnerEcho(
      'The parts shipment will arrive here tomorrow',
      'The parts shipment will arrive here tomorrow morning',
    ),
    short_ok: !isPartnerEcho('Yes, at noon.', 'When does it arrive?'),
    question_exact_only: !isPartnerEcho('It is locked in the workshop.', 'Is it locked?'),
    question_copy: isPartnerEcho('Is it locked?', 'Is it locked?'),
  };
}

// False belief spreads without changing ground truth (A4 belief half).
{
  const legal = legalResults(withParts, ['nico_sable', 'mara_vale'], 'deceive');
  const tell = legal.find((r) => r.id.startsWith('tell_shipment'));
  out.belief_spread = {
    has_tell: !!tell,
    before_fact: withParts.facts['shipment.cancelled'],
    before_belief: withParts.beliefs['mara_vale|shipment.cancelled']?.value,
  };
  if (tell) {
    const scene: Scene = {
      lines: [
        { speaker: 'Nico Sable', text: 'I heard the shipment is cancelled.' },
        { speaker: 'Mara Vale', text: 'That would slow the workshop down.' },
        { speaker: 'Nico Sable', text: 'We should plan around it today.' },
      ],
      results: [tell.id],
      why: 'Nico spins the shipment story',
    };
    validateScene(scene, withParts, ['nico_sable', 'mara_vale'], 'deceive', legal);
    const next = resolveScene(withParts, scene, ['nico_sable', 'mara_vale'], legal);
    out.belief_spread = {
      ...out.belief_spread,
      after_fact: next.facts['shipment.cancelled'],
      after_belief: next.beliefs['mara_vale|shipment.cancelled']?.value,
      after_source: next.beliefs['mara_vale|shipment.cancelled']?.source,
      trust_up: next.trust['nico_sable|mara_vale'] > withParts.trust['nico_sable|mara_vale'],
      trust_up_reverse: next.trust['mara_vale|nico_sable'] > withParts.trust['mara_vale|nico_sable'],
    };
  }
}

// Quest step result can fix the generator; tick then succeeds the quest (A4 quest half).
{
  const legal = legalResults(quested, ['cam_lin', 'sofia_bell'], 'quest_step');
  const repair = legal.find((r) => r.id === 'repair_generator');
  out.quest_step = { legal_ids: legal.map((r) => r.id), has_repair: !!repair };
  if (repair) {
    const scene: Scene = {
      lines: [
        { speaker: 'Cam Lin', text: 'I brought three parts for the generator.' },
        { speaker: 'Sofia Bell', text: 'Pass them over and I will fix it.' },
        { speaker: 'Cam Lin', text: 'Alright. Hit the switch when you are ready.' },
      ],
      results: ['repair_generator'],
      why: 'quest repair',
    };
    const next = resolveScene(quested, scene, ['cam_lin', 'sofia_bell'], legal);
    const after = tick(next, 5);
    const qid = Object.keys(quested.quests)[0];
    out.quest_step = {
      ...out.quest_step,
      fixed: next.facts['generator.fixed'] === true,
      parts_left: next.stock['sofia_bell.parts'] ?? next.stock['cam_lin.parts'],
      quest_status: after.state.quests[qid]?.status,
      success_fact: after.state.facts[`quest.${qid}`],
    };
  }
}

// Non-breeze scenes often have at least one affordable result (A4 "things happen" unit half).
{
  let withResult = 0;
  let total = 0;
  for (const purpose of ['ask_favor', 'trade_news', 'persuade', 'deceive', 'quest_step'] as Purpose[]) {
    const pair = purpose === 'quest_step' ? ['cam_lin', 'sofia_bell'] : ['mara_vale', 'nico_sable'];
    const state = purpose === 'quest_step' ? quested : withParts;
    const legal = legalResults(state, pair, purpose);
    total += 1;
    if (legal.length > 0) withResult += 1;
  }
  out.legal_coverage = { withResult, total, rate: withResult / total };
}

// Generator fact + workshop.broken stay in sync across scene repair and tick paths.
{
  const legal = legalResults(quested, ['cam_lin', 'sofia_bell'], 'quest_step');
  const repair = legal.find((r) => r.id === 'repair_generator');
  if (repair) {
    const broken = applyEvent(quested, {
      source: 'sim', kind: 'breakdown', title: 'force break', place: 'workshop',
      effects: [
        { op: 'place_flag', target: 'workshop.broken', value: true },
        { op: 'fact_set', target: 'generator.fixed', value: false },
      ],
    }).state;
    // Give fixer parts again on the broken state.
    const ready = applyEvent(broken, {
      source: 'juniper', kind: 'stock', title: 'parts',
      effects: [{ op: 'stock_delta', target: 'cam_lin.parts', value: 3 }],
    }).state;
    const legal2 = legalResults(ready, ['cam_lin', 'sofia_bell'], 'quest_step');
    const scene: Scene = {
      lines: [
        { speaker: 'Cam Lin', text: 'I brought three parts for the generator.' },
        { speaker: 'Sofia Bell', text: 'Pass them over and I will fix it.' },
        { speaker: 'Cam Lin', text: 'Alright. Hit the switch when you are ready.' },
      ],
      results: ['repair_generator'],
      why: 'sync repair',
    };
    const next = resolveScene(ready, scene, ['cam_lin', 'sofia_bell'], legal2);
    out.generator_sync = {
      fixed: next.facts['generator.fixed'] === true,
      broken_cleared: next.places.workshop.flags.broken !== true,
    };
  }
}

// Two meetings of the same pair: each meeting gets its own conversationId upstream
// (allocId). Core path must still choose purpose + apply results on the second meeting.
{
  let state = withParts;
  const pair = ['mara_vale', 'nico_sable'];
  const meetings: Array<Record<string, unknown>> = [];
  for (const conversationId of ['c_meet_1', 'c_meet_2']) {
    const choice = choosePurpose(JSON.parse(JSON.stringify(state)), pair);
    const legal = legalResults(choice.state, pair, choice.purpose);
    const scene: Scene = breezeFallback(pair, choice.state);
    if (choice.purpose !== 'breeze' && legal.length) {
      scene.results = [legal[0].id];
      scene.why = 'second meeting pick';
    } else {
      scene.why = 'breeze meeting';
    }
    validateScene(scene, choice.state, pair, choice.purpose, legal);
    state = resolveScene(choice.state, scene, pair, legal);
    meetings.push({
      conversationId,
      purpose: choice.purpose,
      status: 'resolved',
      trust_ab: state.trust['mara_vale|nico_sable'],
      trust_ba: state.trust['nico_sable|mara_vale'],
    });
  }
  out.repeated_meetings = {
    count: meetings.length,
    same_pair: true,
    distinct_conversation_ids: meetings[0].conversationId !== meetings[1].conversationId,
    meetings,
  };
}

// Live result picker validation.
out.live = {
  ok: j(validateLiveResults(['agree'], legalResults(withParts, ['mara_vale', 'nico_sable'], 'ask_favor'))),
  bad: err(() => validateLiveResults(['nope'], legalResults(withParts, ['mara_vale', 'nico_sable'], 'ask_favor'))),
  too_many: err(() => validateLiveResults(['a', 'b', 'c'], legalResults(withParts, ['mara_vale', 'nico_sable'], 'ask_favor'))),
};

// choosePurpose is seeded / replayable.
{
  const a = choosePurpose(JSON.parse(JSON.stringify(s0)), ['mara_vale', 'nico_sable']);
  const b = choosePurpose(JSON.parse(JSON.stringify(s0)), ['mara_vale', 'nico_sable']);
  out.purpose_replay = a.purpose === b.purpose && a.state.rng === b.state.rng;
}

// Visitor lead: trade_news/deceive are not rolled (no beliefs to tell). Any other
// empty non-breeze draw remaps to breeze. A4 non-breeze denominator is post-remap.
{
  const visitorId = Object.keys(s0.characters).find((id) => s0.characters[id].visitor)!;
  const residentId = Object.keys(s0.characters).find((id) => !s0.characters[id].visitor)!;
  let newsOrDeceive = 0;
  let emptyNonBreeze = 0;
  let remapped = 0;
  const purposes: Record<string, number> = {};
  let cursor: State = JSON.parse(JSON.stringify(s0));
  for (let i = 0; i < 60; i++) {
    const rolled = freezeSceneIntent(cursor, [visitorId, residentId]);
    cursor = rolled.state;
    purposes[rolled.purpose] = (purposes[rolled.purpose] || 0) + 1;
    if (rolled.purpose === 'trade_news' || rolled.purpose === 'deceive') newsOrDeceive += 1;
    if (rolled.remappedToBreeze) remapped += 1;
    if (rolled.purpose !== 'breeze' && rolled.legal.length === 0) emptyNonBreeze += 1;
  }
  // Two visitors: ask_favor/quest_step legal lists are empty → remap when drawn.
  let vvRemapped = 0;
  let vvCursor: State = JSON.parse(JSON.stringify(s0));
  const visitors = Object.keys(s0.characters).filter((id) => s0.characters[id].visitor);
  for (let i = 0; i < 40; i++) {
    const rolled = freezeSceneIntent(vvCursor, visitors.slice(0, 2));
    vvCursor = rolled.state;
    if (rolled.remappedToBreeze) vvRemapped += 1;
  }
  const rawNews = legalResults(s0, [visitorId, residentId], 'trade_news');
  out.visitor_remap = {
    news_or_deceive_rolls: newsOrDeceive,
    empty_non_breeze: emptyNonBreeze,
    remapped,
    vv_remapped: vvRemapped,
    purposes,
    tell_ids: rawNews.filter((r) => r.id.startsWith('tell_')).map((r) => r.id),
  };
}

// Generator: t0 offers repair while fact unmet (broken flag may be unset);
// already-fixed generators do not offer repair again.
{
  const atT0 = legalResults(quested, ['cam_lin', 'sofia_bell'], 'quest_step');
  const fixed = applyEvent(quested, {
    source: 'sim', kind: 'repair', title: 'already fixed',
    effects: [
      { op: 'fact_set', target: 'generator.fixed', value: true },
      { op: 'place_flag', target: 'workshop.broken', value: false },
    ],
  }).state;
  const afterFixed = legalResults(fixed, ['cam_lin', 'sofia_bell'], 'quest_step');
  out.repair_gate = {
    t0_broken_flag: quested.places.workshop?.flags?.broken === true,
    t0_fact_fixed: quested.facts['generator.fixed'] === true,
    t0_offers_repair: atT0.some((r) => r.id === 'repair_generator'),
    after_fixed_offers_repair: afterFixed.some((r) => r.id === 'repair_generator'),
  };
}

// Entity rule still flags ghosts.
out.entities = checkEntities(s0, ['Mara', 'Maggie', 'blacksmith']);

// Real live state saved before PR 3 (circe, version 1280, 2026-12-09): no
// beliefs key, no facts, no resident parts stock.
{
  const legacy = JSON.parse(readFileSync('sim_state_pre_pr3.json', 'utf8'));
  const pair = ['mara_vale', 'cam_lin'];
  const fb = breezeFallback(pair, legacy);
  const up = upgradeState(legacy, SIM_CAST);
  const count = (base: State) => {
    const purposes: Record<string, number> = {};
    for (let i = 0; i < 200; i++) {
      let p = 'throw';
      try {
        const r = freezeSceneIntent({ ...base, rng: (base.rng + i * 7919) >>> 0 }, pair);
        p = r.remappedToBreeze ? 'remapped' : r.purpose;
      } catch { /* counted as throw */ }
      purposes[p] = (purposes[p] ?? 0) + 1;
    }
    return purposes;
  };
  const ids = (base: State, purpose: Purpose) => {
    try { return legalResults(base, pair, purpose).map((r) => r.id); } catch { return ['throw']; }
  };
  out.legacy_state = {
    legacy_scene_err: err(() => validateScene(fb, legacy, pair, 'breeze', [])),
    upgraded_scene_err: err(() => validateScene(fb, up, pair, 'breeze', [])),
    facts: up.facts,
    mara_parts: up.stock['mara_vale.parts'],
    cash_kept: up.stock['mara_vale.cash'] === legacy.stock['mara_vale.cash'],
    beliefs_match_new_world: JSON.stringify(up.beliefs) === JSON.stringify(s0.beliefs),
    input_untouched: !('beliefs' in legacy) && Object.keys(legacy.facts).length === 0,
    idempotent: upgradeState(up, SIM_CAST) === up,
    upgrades: up.upgrades,
    current_untouched: upgradeState(s0, SIM_CAST) === s0,
    legacy_purposes: count(legacy),
    upgraded_purposes: count(up),
    legacy_favor_ids: ids(legacy, 'ask_favor'),
    upgraded_favor_ids: ids(up, 'ask_favor'),
    upgraded_news_ids: ids(up, 'trade_news'),
  };
  // A belief added later is kept; only missing keys are filled.
  const partial = JSON.parse(JSON.stringify(up));
  partial.beliefs['mara_vale|shipment.cancelled'] = { value: true, confidence: 0.9, source: 'nico_sable', learned_at: 5 };
  delete partial.beliefs['cam_lin|generator.fixed'];
  const fixedUp = upgradeState(partial, SIM_CAST);
  out.legacy_state.keeps_learned_belief = fixedUp.beliefs['mara_vale|shipment.cancelled'].value === true;
  out.legacy_state.fills_missing_belief = fixedUp.beliefs['cam_lin|generator.fixed']?.value === false;
}

// Census counts canned scenes by their why, which survives commit and abandon.
out.census = summarizeScenes([
  { status: 'resolved', remapped: false, _creationTime: 1000, scene: { why: 'breeze fallback after scene checks failed' } },
  { status: 'abandoned', remapped: false, _creationTime: 3000, scene: { why: 'breeze fallback after scene checks failed' } },
  { status: 'resolved', scene: { why: 'Mara asks for help' } },
  { status: 'resolved', live: true, scene: { why: 'live transcript result selection' } },
  { status: 'abandoned', scene: null },
  { status: 'resolved', remapped: true, scene: { why: 'Mara chats about the weather' } },
]);

// Sentence-start words are not names; mid-sentence ghosts still fail.
{
  const pair = ['mara_vale', 'cam_lin'];
  const scene = (texts: string[]) => ({
    lines: texts.map((text, i) => ({ speaker: i % 2 === 0 ? 'Mara Vale' : 'Cam Lin', text })),
    results: [], why: 'test',
  });
  out.starters = {
    // Real rejected openers from the live town, 2026-12-08.
    live_openers: err(() => validateScene(scene([
      'Agreed, the lamp by the diner keeps flickering.',
      'Sounds like the wiring. Come by tonight.',
      'Perfect. Then ask Lin at the workshop for a part.',
    ]), s0, pair, 'breeze', [])),
    mid_ghost: err(() => validateScene(scene([
      'Agreed. We should ask Maggie about it.', 'Fine by me.', 'Talk later.',
    ]), s0, pair, 'breeze', [])),
    surnames_known: checkEntities(s0, ['Lin', 'Sable', 'Vale', 'Bell']),
    split: capitalizedNonStarters('Agreed. Ask Mara! "Then" we go?\nSounds good, Lin.'),
    abbrev: [
      capitalizedNonStarters('Mr. Maggie came by the diner.'),
      capitalizedNonStarters('T. Maggie left early.'),
      capitalizedNonStarters('Dr. Maggie said so.'),
    ],
  };
}

// Chats with a visitor (Orion, Juniper) are live, not pre-written scenes.
out.live_chat = {
  orion_npc: isLiveChat(SIM_CAST, ['Mara Vale', 'Orion'], false),
  juniper_npc: isLiveChat(SIM_CAST, ['Juniper Feld', 'Cam Lin'], false),
  npc_npc: isLiveChat(SIM_CAST, ['Mara Vale', 'Cam Lin'], false),
  human_flag: isLiveChat(SIM_CAST, ['Mara Vale', 'Cam Lin'], true),
};

console.log(JSON.stringify(out));
