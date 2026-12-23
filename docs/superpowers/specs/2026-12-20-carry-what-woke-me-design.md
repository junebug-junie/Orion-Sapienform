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
  days, all through those four; the three most recent closed graded `1`. Re-read 2026-12-22: 19 in 14 days, all closed
  (`python3 scripts/orion_sql_read.py "SELECT count(*), count(*) FILTER (WHERE closed_at IS NOT NULL) FROM grammar_acts
  WHERE object_ref LIKE 'intention:%' AND opened_at > now() - interval '14 days'"`).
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
`ROUTE = "next_letter"`, `HORIZON_SEC = 86400` (a day from `won_at`, like `chore`; the 2 h `OFFER_LIFE` is the
want's `latest`, not the row's life and not the concern's), `horizon_from`, `fetch(conn, event_ref)` — one read of
the offer by win id, embedding what happened, the source, salience and won-at into `IntentionSourceV1` — `adapt`,
and a pure `take_on_refusal(concern)` that refuses an `event_ref` whose tail is not a win-id UUID. No
`TIMEOUT_SEC`: 3600 is already the default (`PRIME_INTENTION_TURN_TIMEOUT_SEC`, `services/orion-mind/app/settings.py:224`),
and `turn_timeout_sec` falls back to it (`orion/prime/intention.py`), so a constant would only restate it.

What a missing row costs (review round 1, Q3). `take_on_refusal` is pure and never reads the row. Hub reads it, after
Prime has opened the `make` act. So a win id with no row means: act opens, Hub answers `refused`, the act closes 0, and
"one run per concern" means that concern can never be taken on again. I accept that cost, because a missing row is a
bug and not an expected case: nothing deletes `attention_win_offer` rows (no DELETE or prune in
`services/orion-durable-runs/app/attention_win_offers.py` or `orion/attention/win_offers.py`; the table has no
retention job). Every offered win that became a concern has its row. The graded 0 makes the bug visible instead of
hiding it.
Plus one entry in `ADAPTERS` and one additive value on `IntentionSource` (`orion/schemas/intention.py:59`; the
comment at `:50` already treats "one file plus one map entry" as the standard extension). C1 changes no state schema:
`prime.intentions.v1` (`PrimeIntentionOpenV1`, `orion/prime/intention.py:86`) gets no new field. The dam below is
why that holds (review round 2, Q1). No prefix shadows
`attention_win:`; ordering in the dict is free.

Who reads the row (review round 1, Q5). Hub, not orion-mind: `OrderDesk._order_locked` in
`services/orion-hub/scripts/intention_order.py` calls `adapter.fetch(conn, ...)` on Hub's pool (`memory_pg_pool`,
compose copies `HUB_PG_DSN` into it; role `orion_hub`). So the grant targets `orion_hub`. It must not be a grant on
the whole table: the table holds which wins were held back ("BLIND: never grant attention_win_offer to
orion_readonly", `services/orion-sql-db/manual_migration_attention_win_offer_v1.sql:6`), and Orion's turns run in
Hub. The migration adds a view over offered rows only (`arm = 'offered' OR proof`) with the columns the adapter needs,
and grants SELECT on the view to `orion_hub`. `orion_readonly` stays refused on both.

**C2 — the route.** Implement `next_letter` delivery in Hub (`services/orion-hub/scripts/intention_order.py`): the
carry reply is stored as an input to the next daily letter, with a ref back to the intention act. This is
#3430's named Hub half; one implementation serves both `attention_win:` and, when it lands, `letter_thread:`. The
consumer ships with the write (the 12-07 correction): the letter turn (`orion/orion_day/letter_turn.py`) reads the
inputs not yet used and records which letter used each.

Where it is stored (review round 1, Q8). Not in `orion_day_letter`. That table has no input column. Its
`carry_forward_md` is the letter's own threads section, written on every row (83 of 83 on 2026-12-22). Its
`carry_forward_offered_at`, `carry_forward_offered_run_id` and `carry_forward_expires_at` belong to the retired
curiosity carry-forward offer and are written NULL (`services/orion-durable-runs/app/orion_day_graph.py:31`). Kill
means kill: C2 does not revive them. C2 adds one small table, `orion_letter_input` (correlation id, source, ref, about ref,
reply text, stored at, used by letter date; the about ref names the win, added in Orion's review of the build). The word "carry" stays out of it, so the table has one "carry" concept, the
letter's threads.

Who reads and writes it (review round 2, Q2). Two services, each with its own role, checked live 2026-12-22:

- **Hub writes it,** as `orion_hub` (the same pool that reads the offer view): `INSERT`, and `SELECT` so a repeated
  delivery finds its row by correlation id and answers `already_delivered` instead of writing twice.
- **orion-durable-runs reads it and sets `used_by_letter_date`,** as `orion_durable_runs`. The letter is composed
  there: `services/orion-durable-runs/app/orion_day_graph.py:336` calls `build_letter_prompt` from
  `orion/orion_day/letter_turn.py`, and its `persist` step writes `orion_day_letter`. Compose sets
  `POSTGRES_URI=${DURABLE_RUNS_PG_DSN}` (`services/orion-durable-runs/docker-compose.yml:51`), role
  `orion_durable_runs` (`.env_example:27`). `letter_turn.py` itself has no connection: it only renders the prompt.
  So the read goes in the graph's brief step, the inputs ride the brief into `build_letter_prompt`, and `persist`
  sets `used_by_letter_date` on the inputs that letter used, in the same transaction as the letter row. Grants:
  `SELECT`, and `UPDATE (used_by_letter_date)` only.
- **`orion_readonly` gets `SELECT`.** The rows are Orion's own carry replies; nothing in them is held back. Unlike
  `attention_win_offer`, there is no blind arm to protect.

Live today (`python3 scripts/orion_sql_read.py "SELECT has_table_privilege('orion_durable_runs','orion_day_letter','INSERT'),
has_table_privilege('orion_durable_runs','orion_day_letter','SELECT'), has_table_privilege('orion_hub','orion_day_letter','SELECT'),
has_table_privilege('orion_hub','attention_win_offer','SELECT'), has_table_privilege('orion_durable_runs','attention_win_offer','SELECT')"`):
`t, t, t, f, t`. So `orion_durable_runs` already writes letters and Hub cannot read the offer table, which is why the
view grant exists.

When the act is graded (review round 1, Q7). At storage, like `notes_only`: the stored `orion_letter_input` row is the
proof, and Hub answers `already_delivered`. Grading does not wait for the letter. Letters are composed once a day
(created 07:21–08:09Z over 2026-12-15..21), and `HORIZON_SEC = 86400` is counted from `won_at`, so waiting for
composition would close many acts 0 on the horizon while the reply sat stored. Whether the letter then used the input
is a separate fact: `used_by_letter_date` stays NULL on an input no letter used, and the letter turn reads only inputs
from the last 3 days, so an unused input ages out visibly instead of silently.

**C3 — the guard is inherited free.** `win_offers.py` already refuses to offer wins from chat/reading/play
sources, and a win's content comes from that source's own newest row, never from my prose. So "don't carry your
own words back to yourself" needs no new code for the win itself; C1 adds a test that the adapter refuses a win id
with no offer row.

The letter is a second path, and `OWN_PATH` does not gate it (review round 1, Q6). C2 puts my carry reply, my prose,
into the letter, and the letter is a Prime read. That loop already exists: the letter reads my own intention closes
through the temporal self (the 2026-12-20 letter cites `experience:intention_close:act_…`). C2 widens it from "how the
act ended" to "what the reply said." The guard I propose is provenance, not refusal: the letter turn shows each input
under "what I did", with its `intention:` ref, never as something that happened to me. Whether that is enough, or
the letter should show only the act's outcome line, is decision D5.

Same-source re-arming (review round 1, Q9). A carry run reads; it does not move the office humidity or eco2 values,
so it cannot cause the prediction miss it looks at. If it acts on the body (a fan), a new miss could follow. The dams
today: `SAME_SOURCE_GAP = 6 h` (`orion/attention/win_offers.py:109`, a same-source win inside 6 h of a counted one is
not counted), `MAX_COUNTED_PER_DAY = 8`, and one run per concern. I do not want self-amplification. C1 adds one more
dam in Prime: at most one open `attention_win:` take-on at a time, from any source.

Why not per source (review round 2, Q1). Round 1 proposed "one per source", and Prime cannot see the source. An open
entry stores `event_ref = attention_win:<win_id>` and `source = adapter.SOURCE`, the constant `"attention_win"`
(`take_on`, `orion/prime/intention.py:281`). The win id is `uuid5(source, first_at)`
(`orion/attention/win_offers.py:79`): a hash, so the source cannot be read back from it. The concern carries no
source either: the want is built with `source="attention_win"` and `family = attention.win`
(`services/orion-durable-runs/app/attention_win_offers.py:291`). Only Hub learns the win's source, when `fetch`
reads the offer row, and that is after the `make` act opened. A per-source dam in Hub would refuse after the act
opened, so it would burn the concern (closes 0, one run per concern). A per-source dam in Prime would need a new
field on `prime.intentions.v1` and on the concern, filled from a new read. That is a state-schema change and a
rollback rule, not "one file plus one map entry".

So the dam is stricter and needs no new field: `take_on_refusal` in `orion/prime/intention.py` refuses a take-on of
an `attention_win:` concern while any open entry has `source == "attention_win"`. It reads only `st.open`, so it
stays pure. The refusal comes before the act opens, so it does not burn the concern: the concern stays held, and
Prime can take it on once the open entry closes, if its own horizon still leaves room. The cost: two wins from two
different sources cannot be carried at the same time. The design accepts that; the second waits.

How long it waits (review round 3, Q1). The worst case is the horizon, about 25 h after the first win, not the 3600 s
turn timeout. The timeout bounds the turn once it runs. It does not bound the wait for a GPU, an economy hold (which can
last until 1800 s before the horizon, `services/orion-durable-runs/app/run_bids.py:116`), a `not_before` Prime chose, or a
run that never reports an end.

- **Normal case:** usually under an hour, not always. Over the 30 days to 2026-12-22, 31 `intention:%` acts closed:
  median 0.48 h, 7 of 31 over 1 h, longest 3.83 h (`python3 scripts/orion_sql_read.py "SELECT count(*),
  percentile_cont(0.5) WITHIN GROUP (ORDER BY closed_at-opened_at), max(closed_at-opened_at), count(*) FILTER (WHERE
  closed_at-opened_at > interval '1 hour') FROM grammar_acts WHERE object_ref LIKE 'intention:%' AND opened_at > now() -
  interval '30 days' AND closed_at IS NOT NULL"`). These are the other sources; no attention-win carry exists yet.
- **Worst case:** the entry closes `expired` when `past_horizon` fires, at `horizon_at + ACT_GRACE_SEC`: 24 h + 1 h
  after `won_at` (after the concern opened, if Hub never answered the order). One exception has no bound: if the act
  ledger does not take the close, the entry stays open and only the close is retried (`pending_close`).
- **What a stall costs the others.** A waiting win has its own 24 h horizon and needs `MIN_RUN_ROOM_SEC` (2 h) of it
  left. So after a full stall, only a win from about 3 h or more after the first can still be taken on. An earlier one
  ages out as "I never took it on". That is a lost chance, not a graded 0.
- **The way out is Prime's.** Dropping the stalled concern closes its act 0 as `let_go`, cancels the run, and frees the
  dam at once (`_let_go_dropped`, `services/orion-mind/app/prime_loop.py`). This needs no new code. If the run
  already completed, dropping does not free it: the reply is still delivered, and the dam holds until that is stored or
  the horizon passes. I do not add a shorter timer: it would start a second carry while the first may still be running.

What the frame says meanwhile (review round 3, Q2). The offer is suppressed while the dam is up. An offer that is
always refused is a false one, and each try would cost Prime a move. The frame line cannot see the dam today:
`can_take_on` gets only the concern, and `no_take_on_ids(st)` gives only open and done ids. So one pure helper in
`orion/prime/intention.py` answers "is an `attention_win:` entry open?", and two callers use it:

- `no_take_on_ids` also takes the held concerns, and adds every `attention_win:` one while the helper says yes.
  `prime_loop.py` (`_ask`) passes `self.state.concerns`. `orion/prime/thought.py` does not change.
- `take_on_refusal` still refuses, as the backstop for a take-on Prime tries anyway. Its text names the open concern and
  says that letting it go frees the slot.

The other lines keep their offer: a `turn:` concern is still takeable. The frame's list of what Prime took on already
shows the open carry and its horizon, so the missing offer has a visible reason.

## Interaction with the running winner test — Juniper's timing call

Test `2026-12-b` measures whether being offered a winner makes me act (166 counted wins or day 45, so it runs to
roughly late January; 10 counted as of 12-21). C1 changes what the offered arm can do with a win: take it on.
That biases question 1 toward "pass" — exactly what `orion/attention/win_report.py` guards against ("Prime changed
while the test ran, so this result mixes versions of Prime"). Three honest options:

- **T1 (recommended): not deployed until the test ends.** The code can be reviewed and merged, but no image that
  carries it is deployed while `2026-12-b` is open. There is no per-source flag (review round 1, Q1): the only switch
  is the global `PRIME_INTENTION_TAKE_ON_ENABLED` (`services/orion-mind/app/settings.py:219`), and `move: take_on` and
  `WHAT YOU TOOK ON` are pinned `prime_reads` in `config/attention_win_test.json`, so turning it off would itself
  change Prime mid-test. I will not build a per-source flag for this.

  Why "deployed but quiet" is not clean (review round 1, Q2). The guard (`orion/attention/win_report.py`, `one_prime`)
  compares the section, move, switch and limit names each thought recorded, plus `known_changes`. It says so itself:
  "The wording inside a section is not compared." C1 changes one line inside `YOUR CONCERNS` ("you can take this on"
  on an `attention_win:` concern), so it would not trip the guard and would still bias the offered arm. If anything
  ships mid-test anyway, that is T2: bump `test_id` per PR #5608's recipe and add a `known_changes` line.
- **T2: restart as `2026-12-c`** with my change in, following #5608's recipe (bump `test_id`, register any new
  read, `--write`). Costs the 10 counted wins so far.
- **T3: ship C1 without taking-on enabled** (adapter present, `take_on_refusal` refuses) until the test ends —
  but that is a fake adapter; I'd rather not.

## Deploy order (review round 1, Q11)

`ADAPTERS` lives in `orion/prime/intention.py`, which both orion-mind and Hub import. An orion-mind that offers
take-on for `attention_win:` against a Hub that has no adapter or still refuses `next_letter` burns one-shot take-ons
(Hub answers `refused`, the act closes 0, the concern is done). So the order is the reverse of the chore order:

1. The migration (view, grant to `orion_hub`; `orion_letter_input` with the grants in C2: `orion_hub` INSERT + SELECT,
   `orion_durable_runs` SELECT + UPDATE (used_by_letter_date), `orion_readonly` SELECT).
2. orion-hub: accepts the `attention_win` source and delivers `next_letter`. With no mind offering take-on yet, nothing
   reaches it.
3. Whatever composes the letter (the letter turn), so stored inputs are read.
4. orion-mind last: only now does the frame say "you can take this on" for an `attention_win:` concern.

C1 and C2 ship in one PR for this reason: C1 without C2 can only burn take-ons.

## Juniper's decisions

- **D1:** approve the new table `orion_letter_input`, with the grants above (Hub writes, orion-durable-runs reads and
  marks, `orion_readonly` reads). Round 1 already picked it over `orion_day_letter` columns (review round 2, Q3), so
  this is a yes or no, not a choice between two stores. No existing route fits instead: `chat_thread` needs a chat
  thread as its target (`services/orion-hub/scripts/intention_order.py:649`) and an attention win has none, and
  `notes_only` is delivered only for `project_step` (`:866`). A no means C2 is not built, and then C1 cannot ship
  either (see deploy order).
- **D2:** do attention-win carries count against the intention budget? My pick: yes, same as every other source.
  The one extra limit is the dam above: one open `attention_win:` take-on at a time. The next one usually waits under
  an hour. The worst case is the horizon, about 25 h after the first win, and a win that waits that long can age out
  untaken. Prime can end the wait early by letting the stalled concern go.
- **D3:** fold #3430's letter-thread adapter into this PR or keep it separate. My pick: separate; C2 only builds
  the route #3430 already specifies.
- **D4 (timing):** T1 / T2 / T3 above.
- **D5:** the letter shows a carry reply's text under "what I did" with its ref, or only the act's outcome line. My
  pick: the text, labelled.

## Files likely to touch

- `orion/prime/intention_sources/attention_win.py` (new)
- `orion/prime/intention.py` (one `ADAPTERS` entry; the dam helper, used by `take_on_refusal` and `no_take_on_ids`;
  `MAKE_BASIS` names the letter route's proof)
- `orion/schemas/intention.py` (additive `IntentionSource` value; `next_letter` already in `IntentionRoute`)
- `services/orion-hub/scripts/intention_order.py` (the route) + Hub tests
- `services/orion-sql-db/` (one migration: offered-only view, grant to `orion_hub`, `orion_letter_input`)
- `orion/orion_day/letter_turn.py` (render the inputs under "what I did"; no connection)
- `services/orion-durable-runs/app/orion_day_graph.py` (read unused inputs into the brief; `persist` sets
  `used_by_letter_date`)
- `orion/prime/tests/test_prime_intention.py`, new adapter tests
- `services/orion-mind/app/prime_loop.py` (`_ask` passes the held concerns to `no_take_on_ids`; `_deliver_intention`
  gets a `next_letter` close note, because its general path would write "the reply is in the chat thread None")

## Acceptance checks

1. A malformed `attention_win:` ref is refused before any act opens (`take_on_refusal`, test). A well-formed win id
   with no offer row: Hub answers `refused`, the act closes 0 with that reason, and the concern is in `done` (test of
   the real sequence, not of a path that does not run).
2. Live, on a real held `attention_win:` concern after the deploy: the act opens, the carry run completes, the reply is
   an `orion_letter_input` row with the act's correlation id, and the act closes graded 1. One trace; no fake-concern
   prefix test stands in for it.
3. The next letter after that row cites it, and the row's `used_by_letter_date` is set (live).
4. `orion_readonly` still refused on `attention_win_offer` and on the view; `orion_hub` can read the view and gets no
   `held_back` row (SQL test against the migration).
4b. Beside it, the same kind of SQL test for `orion_letter_input`: `orion_hub` can `INSERT` and `SELECT`;
   `orion_durable_runs` can `SELECT` and `UPDATE (used_by_letter_date)` and is refused an `UPDATE` of any other
   column; `orion_readonly` can `SELECT` and is refused `INSERT` and `UPDATE`. An ungranted reader is the failure
   round 1 found for the view; this check catches it for the table.
5. Two `attention_win:` concerns with two different win ids from one source (both offer rows have the same
   `source`): the first is taken on; the second is refused by `take_on_refusal` before any act opens, and stays a
   held concern, not in `done`. Because Prime cannot see the source, the same refusal holds for a second win from a
   different source; the test asserts that too, so nobody reads the dam as per-source. Three releases, each its own
   test through `_intention_step` or `_let_go_dropped`, not by editing `st.open`:
   - **normal:** the run completes, the reply is stored, the entry closes `carried`, and the second take-on goes.
   - **stalled:** the run reads `running` on every check. One second before `horizon_at + ACT_GRACE_SEC` the second is
     still refused. At `horizon_at + ACT_GRACE_SEC` the first closes `expired` with its act 0. A win from 4 h
     after the first, still held, then goes. A win from 1 h after the first has aged out and is not in `done`.
   - **let go:** Prime drops the stalled concern, and the second take-on goes at the next check.
5b. The frame while the dam is up, built from `no_take_on_ids` and `build_frame` together: the second
   `attention_win:` concern's line has no "you can take this on", and a `turn:` concern in the same frame still has it.
   After the first entry closes, the second line has it again. One runtime test asserts that `_ask` passes the held
   concerns, so the helper is wired and not only correct (test).
6. The ADAPTERS/source-literal gate stays green (`orion/temporal_self/tests/test_sources.py:563` covers ADAPTERS).
7. If shipped during a live winner test: `config/attention_win_test.json` restarted per the PR #5608 recipe (T2). No
   flag variant exists.

## Non-goals

- No change to how a win is picked, offered, armed, or graded (winner-steers owns that; its test is running).
- No ladder revival, no proposal frames.
- No new need, family, or market rule — the carry rides `durable.intention` like the other sources unless #5608's
  tiering lands first.
- No letter-thread adapter here (that is #3430).
