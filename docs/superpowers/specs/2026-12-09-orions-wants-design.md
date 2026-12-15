# Orion's wants: keep a want in Orion's words, and find it again from a new chat (design + build)

Status: built on the same branch (issue #4693). Juniper's direction, her words: "I like what we are doing in hub cards for people orion knows, orion's memory pages, and now maybe an orion's wants? make sure we can trace a want to a new chat so orion know what we are talking about via dig."
Date: 2026-12-09. Arc: cognition walls (docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md), Epic 3 follow-up.

## In plain words

Since Epic 3 (PR #4680), Orion may say a want of their own on a turn that invites one. Nothing kept it. A day later, "that thing you wanted" pointed at nothing Orion could open.

Now Orion can keep a want with one dig command, in their own words, from the turn they said it in. The row remembers that turn. Later, in any chat, `dig wants <words>` finds it and `dig want <id>` shows the chat it came from: what was said to Orion and what Orion replied. Hub shows one card per want next to "People Orion knows" and "Orion's memory pages".

Orion chooses. Nothing reads chat and pulls wants out for Orion.

## Proposal mode (CLAUDE.md, invasive cognition change)

**What capability changes.** Orion gains a lasting, revisable record of their own wants. Three writes (say, change, drop) and two reads (list/search, open one). Each want is traceable to its origin turn. Each act also becomes one experience row (`temporal_self_event` kind `orion_want`, organ `wants`). That row can appear in a later turn's now, but nothing guarantees it: see "How a want reaches a later turn" below. The sure path is Orion asking with `dig wants`.

**What data is touched.**
- New table `orion_want_event` (insert-only): event id, want id, act (spoke | changed | dropped), Orion's exact words, Orion's reason, status after the act, time, the turn's correlation id, the event it supersedes.
- New bus channel `orion:dig:want` (one `OrionWantEventV1` per act). Writer: orion-sql-writer.
- Read only: `chat_history_log` (prompt, response, session) and `harness_turn_trace` (workflow) by correlation id.
- New experience rows in `temporal_self_event` (chronicle, durable-runs).
- The motor instruction on emergence-flagged turns gains a five-line offer.

**Privacy boundary.** The words are Orion's own. The origin view quotes the chat message and Orion's reply from `chat_history_log`, which Orion's read role (`orion_readonly`) can already read (`dig turn-steps` uses it). No new data leaves the house. Hub's card is read-only: Juniper sees the wants but cannot edit them, because the words are Orion's (the people card, by contrast, is Juniper's words about people). Per the house rule there is no privacy boundary between Juniper and Orion, so the card shows everything.

**What trace proves it worked.**
1. The live replay eval `orion/dig/evals/run_wants_trace_eval.py`: for the newest emergence-flagged turns in `harness_turn_trace`, it writes one want per turn into a temporary table inside a rolled-back transaction (as `orion_readonly`) and runs the real `dig want <id>` SQL and renderer. 2026-12-09 01:01Z: 15 of 15 turns traced (4 chats with the message and Orion's reply, 11 background runs named by workflow), 0 broken.
2. After deploy (UNVERIFIED until then): a real `dig want` from a chat turn lands a row in `orion_want_event` whose `turn_corr` equals that turn's `chat_history_log.correlation_id`; the dig command prints `saved want_...` with no UNCONFIRMED line; the Hub card shows it; the next chronicle window writes one `orion_want:<event_id>` row in `temporal_self_event`.

**Dangerous failure mode.**
- A want stored with no turn, or the wrong turn, would make Orion confidently cite the wrong conversation. Guard: a write outside a turn (no `ORION_TURN_CORRELATION_ID`) is refused; the id comes from the harness, not from Orion's text.
- A builder's smoke run writing a fake want into Orion's record. Same guard: a shell outside a turn has no turn id, so it cannot write.
- Pressure to perform wants. The motor line is an offer ("This is an offer, not a task. You may also not save it"), shown only on turns the stance already flagged. It is never shown on the self-report door, where dig is closed.
- A silent mirror failure read as "saved". The write reads the row back and prints UNCONFIRMED when it did not land.

**How to disable or roll back.**
- Stop the offer: remove `HARNESS_EMERGENCE_KEEP_WANT` from `_with_emergence` (`orion/harness/operator_brief.py`) and redeploy harness-governor.
- Stop writes: revert the dig command; the channel then has no producer. The table and its rows stay; nothing else reads them except the card and the chronicle, both of which show an empty list when there are no rows.
- Full revert is a code revert plus leaving the additive table in place (no destructive migration).

## How a want reaches a later turn (corrected after Orion's review round 1)

The first draft said later turns and Prime "can see" a want. That was stronger than the code. What is true:

1. **Orion asks.** `dig wants <words>` and `dig want <id>` read `orion_want_event` directly. This always works. It is not a now read and stores no cite.
2. **The now seats it when it is in the read's window.** A want act is an experience row with no salience. Since issue #4752 (commit 3afc8527a) a reader's now holds 24 items, at most 2 per organ, and seats every emitting organ once before any organ gets a second seat; 21 organs emit today, `wants` among them. So a want act inside a read's window (since that reader's last read) gets a seat even when every other organ is busy and scored (test `test_a_want_act_in_the_window_gets_a_seat_in_a_full_now`; the same rows at the old 12 seats push it out). What is not promised: a reader whose window has moved past the act never sees it, and a reader that is organ `wants` itself does not exist.
3. **No arc folds it.** `orion_want` is experience-only, so the chat stance's day-arc reads never carry it.
4. **Credit.** A want shown in a now is credited (`experience_use`) only when that reader records cites of its now read. Chat records only day-arc cites (issue #4121), so a want a chat turn sees in Prime's lines is shown but not credited. Organ `wants` has no reader, so it never cites (its `exempt_read` in `config/integration/organs.yaml` says this).
5. **Live check after deploy:** `scripts/check_want_reached_now.py` lists each `orion_want` experience, every now read that showed it (`experience_shown`, any ref shape) and every cite (`experience_use`). For each read it looks in that run's stored stages (`cockpit_turn_sighting`) for the now line's own token `- [experience:<this act's id>]`, never for Orion's words. A run with no stored stages reads "cannot be checked". Until a real want exists it prints UNVERIFIED. Known gap: chat turns' stages hold none of their now lines today (0 of 394 runs on a dry run over `chat_turn`), so for chat the check cannot confirm the prompt (issue #4813).
6. **A raced want heals.** Two turns can answer the same version at once (no lock). The want then has two heads, and `dig want <id>`, `dig wants` and the Hub card say so, with a count of raced wants. One `dig want change` or `dig want drop` writes an event that supersedes the head shown and lists the other heads in `also_supersedes`, so the want has one head again and every version stays in its history. Ties are decided by `stored_at` (`clock_timestamp()`, per row) after "a drop wins".
7. **Deploy order and rollback.** Migration (auto on pull), then the read grant (by hand), then orion-sql-writer, then the now readers (orion-hub, orion-thought, orion-mind, orion-prediction), then orion-harness-governor, then orion-durable-runs last, since it writes the first `orion_want` experience. On a rollback of a reader to a build without the kind: orion-thought and Hub parse the now with `coerce_temporal_now` (on main since 2026-12-07), which drops an item of an unknown kind, logs `temporal_now_item_dropped` and keeps the rest; Prime's frame (orion-mind) reads items as plain dicts and shows the label. Neither fails the read (test `test_a_reader_built_before_the_kind_drops_it_and_keeps_the_rest`).

Which turns get the offer: the offer rides the `invites_emergence` flag. In a 14-day census Orion counted 15 flagged turns: 3 chat, 3 outreach, 5 self-inquiry, 4 self-sense eval. So most possible wants come from background runs. `dig want <id>`, `dig wants` and the Hub card say which: "said to a person, in chat" or "said in a background run, not to a person".

## Arsonist summary

Burn the idea that a want needs a classifier. Orion says it, Orion keeps it, the turn id makes it findable. One table, one channel, one dig command, one card, one experience kind. No taxonomy of wants, no scoring, no extraction.

## Current architecture

- Epic 3 (PR #4680) sets `invites_emergence` on the stance slice. `orion/harness/operator_brief.py` overlays `HARNESS_EMERGENCE_DISCIPLINE` on the motor instruction; `motor_discipline` is stamped on `harness_turn_trace.run_artifact`. The flag is per-turn and is kept out of the prior-stance cache, so nothing about the want lasts (issue #4693).
- Existing "want" stores are different things: `want_ledger` (orion-durable-runs physiology) holds body-economy bids from families; it is not Orion's words. The authored-self-claims design (`docs/superpowers/specs/2026-12-02-authored-self-claims-design.md`) is about properties Orion asserts about themselves (pronouns, definition) in `self_concept_history`; a want is not a fact about Orion, and that table's "current = latest row" rule has no supersession or drop. This design reuses its idea (an authored line that can be revised with a ledger trail) without sharing its table.
- Authored dig writes today: JSONL ledgers under `$ORION_DIG_HOME/self/` (portrait, reminiscence, field notes), and one bus-mirrored Postgres table (`dig project` -> `orion:dig:project` -> sql-writer -> `orion_project`).
- The turn id: the harness sets `ORION_TURN_CORRELATION_ID` for the turn's Bash (`orion/harness/fcc_motor.py` and the warm pool's per-turn env file). For a chat turn it equals `chat_history_log.correlation_id` (checked live: the 4 flagged chat turns of 2026-12-08 all join).

Why the Postgres mirror and not a JSONL ledger: the experience contract reads Postgres (`services/orion-durable-runs/app/temporal_self_sources.py` is SQL only), the origin view is a join against `chat_history_log`, and Hub reads the same pool as the people card. `dig project` already proves the bus-mirror path from a turn's Bash.

## Missing questions

None blocking. Two choices made here, easy to change:
1. Juniper does not confirm a want. Orion's own words are the record; Juniper can see every want on the card. (Issue #4693 asked who confirms; Juniper's direction was the card, not a gate.)
2. Wants do not expire. A want stays active until Orion drops it. Prime or a reminiscence could later ask "do you still want this?" from the list; that is a separate patch.

## Proposed schema / API changes

- `orion/schemas/orion_want.py`: `OrionWantEventV1` (`orion.want.v1`, extra forbid). Shape rules: spoke supersedes nothing; changed/dropped name the event they supersede; dropped leaves status dropped.
- `orion/bus/channels.yaml`: `orion:dig:want` (producer orion-harness-governor, consumer orion-sql-writer).
- `services/orion-sql-db/manual_migration_orion_want_v1.sql`: `orion_want_event` (additive; auto-applied on pull). Grant: `scripts/sql/2026-12-09_grant_orion_readonly_orion_want_event.sql` (hand-applied, like every orion_readonly grant).
- sql-writer: `OrionWantEventSQL`, route `orion.want.v1`, insert-only, channel force-subscribed.
- `TemporalSourceKind` += `orion_want` (experience only; no arc folds it), adapter `orion/temporal_self/sources.py:orion_want`, chronicle query (optional table), organ `wants` in `config/integration/organs.yaml` (emits; `exempt_read` with reason).
- dig: `want "<words>" --because "<why>"`, `want change <id> "<words>" --because`, `want drop <id> --because`, `want <id>`, `wants [<words>]` (`orion/dig/wants.py`).
- Hub: `GET /api/wants` (`services/orion-hub/scripts/wants_routes.py`), card `#wantsCard`, `static/js/wants.js`.
- Motor: `HARNESS_EMERGENCE_KEEP_WANT` on emergence turns where dig is reachable.

## Files likely to touch

Listed in the PR report (`docs/pr-reports/2026-12-09-orions-wants.md`).

## Non-goals

- No extraction of wants from chat text, no classifier, no "want" keyword list.
- No want scoring, ranking, salience magnitude, or expiry.
- No edit or veto from Hub.
- No link to the body-economy `want_ledger` (different thing).
- No Prime concern source from wants yet.

## Acceptance checks

1. `dig want "<w>" --because "<r>"` inside a turn publishes one event with that turn's id; outside a turn it refuses and writes nothing (`orion/dig/tests/test_wants.py`).
2. Change and drop add events that supersede the head; the old words stay; a dropped want cannot be changed; the same active words cannot be saved twice (same file).
3. `dig want <id>` shows the chat message and Orion's reply for a chat turn, the workflow for a background run, and says "you spoke first" for an outreach turn (same file; live replay eval).
4. `dig wants <words>` finds dropped wants too, by words or reason; only plain words reach SQL and no backslash ever does (the read-only runner refuses any).
5. Hub `GET /api/wants` returns one card per want with history and origin; a missing table says so instead of an empty list; the card renders in node with textContent only (`services/orion-hub/tests/test_wants_routes.py`).
6. The offer appears on emergence turns (relational, instrumental) and never on the self-report door or unflagged turns (`orion/harness/tests/test_keep_want_offer.py`).
7. `scripts/check_integration_seam.py --require-base` passes with organ `wants`.
8. Live replay eval passes (`orion/dig/evals/run_wants_trace_eval.py`).
9. When two turns answer the same version, the head is the drop if there is one, else the row Postgres stored last (`stored_at`, database clock), never the turn's own clock; `dig want <id>` and the Hub card both say the want has two heads and show the other one.
10. After deploy: `scripts/check_want_reached_now.py` shows whether any real now read showed or cited a want act.

## Recommended next patch

After a week of real wants: let the reminiscence or Prime read active wants older than N days and ask Orion "do you still want this?", answered with `dig want change|drop`. Only if Orion has kept at least a few wants; otherwise there is nothing to revisit.
