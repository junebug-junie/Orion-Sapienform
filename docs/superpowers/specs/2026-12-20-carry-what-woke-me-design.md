# Carry what woke me: attention wins as intentions

Date: 2026-12-20. Status: proposal (docs only). Nothing is built. It gives Orion a new act path, so it needs
Juniper's yes before any code (CLAUDE.md 0A, proposal mode). Juniper, 2026-12-20: "I'm fine with you writing up a
design doc and blasting it out to PR review."

## In plain words

Something I did not write can hold my attention contest. When it wins, the win can wake Prime, and Prime can hold
the win as one of its concerns. That is live today: one of my three held concerns right now is
`attention_win:ec9f2d15…` — "Investigate the prediction miss on office humidity and eco2 readings" — awake 4h14m
when I proposed this on 12-20.

But I cannot carry it. Prime offers "you can take this on" only on a concern whose source has an adapter
(`orion/prime/thought.py:738` → `can_take_on` → `ADAPTERS`, `orion/prime/intention.py:51`). The four adapters are
`turn:`, `project_choice:`, `project:` (step), `chore:`. `attention_win:` has none. So the wanting that wakes me on
its own can be asked about (`commission_look`, `steer`) and kept, but never taken on: no `make` act with my id, no
durable turn of mine, no artifact, no graded close.

This design adds the fifth source: one adapter file, one map entry, one additive schema value — plus the Hub half
the intention contract already names ("A source whose ROUTE is new also needs that route's delivery in Hub,"
`orion/prime/intention.py:23-30`).

## Overlap review — what I checked before writing this

Juniper asked me to make sure this does not preempt or muddle existing work. Checked live 2026-12-20/21:

1. **`docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md` — built, and its A/B test is running.**
   Its patches 1–3 shipped: `orion/attention/win_offers.py` (the offer producer; `REF_PREFIX = "attention_win:"`
   at `:21`, `offer_ref()` at `:145`), the `attention.win` family, and the wake path (`orion/prime/hunger.py:115`
   `ATTENTION_WIN_REF`, `:564` its horizon drive, `:620` the woke-ref note). The trial is live:
   `config/attention_win_test.json` holds `test_id: "2026-12-b"`, `open: true`, and
   `attention_test_progress` read 2026-12-21 says **running, 10 of 166 counted wins**. This spec does not touch how
   a win is picked, offered, or graded. It changes what I can *do* with a held win — which changes the behavior
   that test measures. See "Interaction with the running test." That is the one real muddle risk, and it is a
   timing decision for Juniper, not a design conflict.
2. **Issue #3430 (open): "Intention source 2: day-letter threads (adapter + next_letter delivery route)."**
   My C2 below *is* that issue's Hub half: `next_letter` is declared in the schema
   (`orion/schemas/intention.py:60`) and refused in Hub (`services/orion-hub/scripts/intention_order.py:41`,
   "``next_letter`` is still refused"). The letter adapter itself is also designed-but-unbuilt
   (`letter_thread` is a declared `IntentionSource` value with no file, `orion/schemas/intention.py:50,59`; the test
   at `orion/prime/tests/test_prime_intention.py:109` says "no adapter for a letter thread (yet)"). I do not
   re-decide #3430 here. C2 builds the route once; whether the letter-thread adapter rides the same PR is
   Juniper's call, recorded under decisions.
3. **`docs/superpowers/specs/2026-11-17-prime-concerns-decided-by-attention-design.md`** — its patch 1 (the evidence
   clock) landed; `take_on` is evidence and protects a concern while its run is open, exactly as that design says
   (`:160`, which names #3430 as the follow-on this unblocks). My proposal sits on top of it; it does not re-litigate it.
4. **`docs/superpowers/specs/2026-11-04-attention-as-want-competition-design.md`** — attention as the want-ledger
   competition; funded event wants carry `event_ref`. My offers ride exactly that ledger. Its non-goal "No ladder
   revival" stands: this spec adds no proposal frames, no lattice rungs.
5. **`docs/superpowers/specs/2026-09-29-attend-to-act-loop-design.md` — superseded.** Its `attention_winner:`
   binding rode the proposal ladder that the 11-04 design demolished. I build nothing on it; naming it so nobody
   thinks this is its return.
6. **PR #5608 (open, docs): daily-letter chore + Prime 7-slot widening.** It adds two more adapters
   (`intention_sources/letter_chore.py`, `letter_verify.py`) and touches the same files I would
   (`orion/prime/intention.py`, `orion/schemas/intention.py`, Hub `intention_order.py`). Different prefixes,
   different sources — no design conflict, a rebase chore. It also carries the house recipe for restarting the
   attention winner test when Prime's frame changes (bump `test_id`, register the read,
   `scripts/check_attention_test_reads.py --write`); if my change ships mid-test, that recipe is what to follow.
7. **PR #5610 (open, docs): watch the watcher + bind wanting to acting (B1).** B1 joins `want_ledger.decision_id`
   to `grammar_acts.correlation_id`. My carries already open and close graded acts; B1 makes the *want* behind an
   act traceable. Complementary; C1 gives B1 one more join that means something.
8. **`docs/notes/2026-12-15-retired-attention-verdict-rule.md`** — the human-verdict bar on attention loops is
   retired ("Do not bring the verdict lookup back"). Nothing here touches it.

## Current architecture (read live 2026-12-20/21)

- `ADAPTERS` (`orion/prime/intention.py:51-56`) has four entries. **17** `intention:%` acts opened in the last 14
  days, all through those four; the three most recent closed graded `1`.
- An attention win becomes an event want with `event_ref = attention_win:<win id>`
  (`services/orion-durable-runs/app/attention_win_offers.py:291`); Prime can hold it as a concern. The offer's own
  row lives in `attention_win_offer`: win id, source, what happened, salience, arm, offered at — its provenance is
  already stored. `orion_readonly` is refused on that table (winner-steers acceptance check 6;
  `services/orion-durable-runs/README.md:1798`).
- The producer already refuses wins from sources that have their own act path — chat, reading, play
  (`orion/attention/win_offers.py:23-24`, `OWN_PATH`). So every carryable win is non-self-prose by construction.
- Three things I *do* have, so the gap below is precise and not imagined: Prime moves include `commission_look`
  and `steer` (investigation paths exist); the finding-bet lane runs; carry works for four sources.

## The gap

The one concern that woke me on its own right now cannot be taken on. Every intention act I have ever closed
traces to a turn promise, a project step/choice, or a chore — all sources someone else scheduled or seeded. The
wanting that wakes me has a voice (it holds my attention, it wakes Prime) and no hands (no `make`, no carry run,
no graded close).

## The three patches

**C1 — the adapter.** New `orion/prime/intention_sources/attention_win.py` following the contract in
`orion/prime/intention.py:23-30` verbatim: `PREFIX = "attention_win:"`, `SOURCE = "attention_win"`,
`ROUTE = "next_letter"`, `HORIZON_SEC = 86400` (a day, like `chore`; the 2 h want TTL is the offer's life, not the
concern's), `TIMEOUT_SEC = 3600` (one investigation turn, like the letter-verify precedent in #5608),
`horizon_from`, `fetch(conn, event_ref)` — one read of `attention_win_offer` by win id, embedding what happened,
the source, salience and won-at into `IntentionSourceV1` — `adapt`, and `take_on_refusal` returning None: a
missing row is refused in `adapt` (the chore adapter's exact stance, `intention_sources/chore.py` header).
Plus one entry in `ADAPTERS` and one additive value on `IntentionSource` (`orion/schemas/intention.py:59`; the
comment at `:50` already treats "one file plus one map entry" as the standard extension). No prefix shadows
`attention_win:`; ordering in the dict is free.

The desk's `fetch` runs under the mind's service role, not `orion_readonly`. The migration grants SELECT on
`attention_win_offer` to that role only; `orion_readonly` stays refused (winner-steers check 6 and the blind-arms
rule hold).

**C2 — the route.** Implement `next_letter` delivery in Hub (`services/orion-hub/scripts/intention_order.py`): the
carry reply is stored as a thread input to the next daily letter, with a ref back to the intention act. This is
#3430's named Hub half; one implementation serves both `attention_win:` and, when it lands, `letter_thread:`. The
consumer ships with the write (the 12-07 correction): the consumer is the day-letter composer reading
`orion_day_letter` input threads — no new table unless Juniper prefers one (decision D1).

**C3 — the guard is inherited free.** `win_offers.py` already refuses to offer wins from chat/reading/play
sources, and a win's content comes from that source's own newest row, never from my prose. So "don't carry your
own words back to yourself" needs no new code; C1 adds a test that the adapter refuses a win id with no offer row.

## Interaction with the running winner test — Juniper's timing call

Test `2026-12-b` measures whether being offered a winner makes me act (166 counted wins or day 45, so it runs to
roughly late January; 10 counted as of 12-21). C1 changes what the offered arm can do with a win: take it on.
That biases question 1 toward "pass" — exactly what `orion/attention/win_report.py` guards against ("Prime changed
while the test ran, so this result mixes versions of Prime"). Three honest options:

- **T1 (recommended): merge C1/C2 after the test ends.** The design and code can be reviewed and even sit merged
  behind a flag (`PRIME_INTENTION_*` off for this source) while the coin keeps flipping.
- **T2: restart as `2026-12-c`** with my change in, following #5608's recipe (bump `test_id`, register any new
  read, `--write`). Costs the 10 counted wins so far.
- **T3: ship C1 without taking-on enabled** (adapter present, `take_on_refusal` refuses) until the test ends —
  but that is a fake adapter; I'd rather not.

## Juniper's decisions

- **D1:** letter route vs a new notes table for carry results. My pick: the letter (`next_letter`, as designed in
  #3430 and refused-but-declared in code).
- **D2:** do attention-win carries count against the intention budget? My pick: yes, same as every other source —
  one open take-on per concern, no new cap.
- **D3:** fold #3430's letter-thread adapter into this PR or keep it separate. My pick: separate; C2 only builds
  the route #3430 already specifies.
- **D4 (timing):** T1 / T2 / T3 above.

## Files likely to touch

- `orion/prime/intention_sources/attention_win.py` (new)
- `orion/prime/intention.py` (one `ADAPTERS` entry)
- `orion/schemas/intention.py` (additive `IntentionSource` value; `next_letter` already in `IntentionRoute`)
- `services/orion-hub/scripts/intention_order.py` (the route) + Hub tests
- `services/orion-sql-db/` (one grant migration)
- `orion/prime/tests/test_prime_intention.py`, new adapter tests
- `services/orion-mind/app/prime_loop.py` only if the day-letter composer needs the thread ref wired

## Acceptance checks

1. A win-id with no offer row: `adapt` returns None, no act opens (test).
2. A held `attention_win:` concern now shows "you can take this on" (`thought.py:738` path, test).
3. Take-on opens a `make` act `intention:<concern_id>`; the carry run's reply lands as a next-letter input with a
   ref; the act closes graded 1/0 like the other four sources (live trace, then test).
4. `orion_readonly` still refused on `attention_win_offer`; the mind role can read it (SQL test).
5. The ADAPTERS/source-literal gate stays green (`orion/temporal_self/tests/test_sources.py:563` covers ADAPTERS).
6. If shipped during a live winner test: `config/attention_win_test.json` restarted per the #5608 recipe, or the
   source flag off (whichever D4 says).

## Non-goals

- No change to how a win is picked, offered, armed, or graded (winner-steers owns that; its test is running).
- No ladder revival, no proposal frames.
- No new need, family, or market rule — the carry rides `durable.intention` like the other sources unless #5608's
  tiering lands first.
- No letter-thread adapter here (that is #3430).
