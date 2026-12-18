## Why this exists

During a turn, Orion can paint on a clock and from a dream, and cannot aim the painter at something they are doing right then. A chat, a curiosity run, or a project had no command that queues a picture and brings it back later in that chat and by email, with the turn's correlation id.

## The broader arc

No epic ticket was found. Searched open and closed issues for paint, painting, diffusion, and reverie visual, and the spec folder for the visual chain and the camera-look dig. This builds the design in `docs/superpowers/specs/2026-12-18-orion-paints-from-a-turn-design.md`. That design continues the painter in `docs/superpowers/specs/2026-08-20-reverie-visual-chain-design.md` and the rule that a turn learns a command from the dig line (`docs/superpowers/specs/2026-11-13-camera-look-design.md`).

## What came before

- PR #5382 wrote the design this pull request builds. The spec stays a proposal.
- PR #1873 built the visual chain that stores a picture and captions it. An asked picture uses that same chain.
- PR #3134 made Orion start their own paintings. Skills stay off. The door is a dig.
- PR #2586 made a dream's picture one hop of a durable run. An asked picture uses that same run, with a turn field instead of a dream hop.
- PR #3322 put `dig look` on the line a turn is shown. Paint is the same kind of sentence, and the character cap rises with it.
- PR #4960 lets a chat turn post `body move` to Hub, which was issue #4932. Paint posts the same way and does not call diffusion itself.
- PR #5341 emails the daily letter on the notify path. The picture mail uses that path and is not a paragraph in the letter.
- PR #4061 (open) designs attaching a daydream's picture to outreach. This is a different door.

## Related tickets

- When Orion speaks first from a daydream, Juniper gets the caption and not the picture. This does not send through that lane: issue #4059.
- Three choices about attaching a daydream picture to outreach still wait on Juniper. This does not answer them: issue #4232.
- orion-notify stores a dedupe key and still sends a second email. This commits an attempt mark before it calls notify, and does not fix notify: issue #5386.
- A paint notice can enter the topic-foundry concept corpus, because that query does not skip a chat row whose source is `orion_paint`. This pull request does not change that query: issue #5435.
- A notice sent before the chat row exists is not rewritten when the row arrives. This pull request keeps the design's send rule: issue #5454.
- A timed-out submit now looks up the deterministic run id. If that run exists, Hub inserts the notice and says already queued. A crash after durable-runs accepts and before that lookup can still leave a run with no notice. Nothing scans in the background: issue #5455.

## What this changes

In a turn, Orion can run `orion.dig paint "<prompt>"`. Hub queues the existing painter. When the picture ends, the same words go to that chat and by email, including the conversation and the full correlation id. A failure is sent too. `paint last` copies the newest asked picture into the dig home.

## What this does not do

- It does not change when the clock paints, or how a dream paints.
- It does not send the notice through outreach, and it does not fold the picture into the next day letter.
- It does not teach orion-notify to honor a dedupe key. That remains issue #5386.
- It does not keep a paint notice out of the topic-foundry concept corpus. That is issue #5435.
- It does not redraw the Hub thread on a browser refresh. The page does not put any older thread back on screen. The notice is stored in chat history, so the next turn can read it. Email is the copy that arrives if the tab is closed.
- A crash after durable-runs accepts the run and before the lookup or the notice insert can leave a run with no notice. A timeout whose lookup finds the run inserts the row. A 409 with no row inserts it too. A crash before that lookup is still issue #5455.
- The row-level proof that an asked picture does not become clock continuity ran on a throwaway Postgres. It did not run on the live database.
- The first live chat-and-email pair is not verified. No picture was queued on the running system, and no email was sent. The browser was not exercised against live Hub.

## Summary

- The door is `python -P -m orion.dig paint "<prompt>"`. It queues and returns. `paint last` copies the file into the dig home.
- Hub submits the existing `reverie.visual` run with `turn_paint` and no visual baseline. The prompt is clipped to 45 words. Clock continuity and last success skip rows marked as asked.
- One accepted ask per turn, under the day lock, so a full day is refused before a run is submitted. At most 6 accepted asks per Denver day. A failure still counts. Clock paintings do not.
- The notice waits until the turn's prompt and reply are stored, or the run artifact is stored, or two hours after the picture run ended. Then chat and email get the same words.
- This is 27 files, past the usual split. She asked for one pull request of the whole path. Deploy durable-runs and thought first. They still accept a clock brief. Deploy Hub last. Hub is the only sender of `turn_paint`.

## Outcome moved

A turn can queue a picture and later receive it in chat and by email, with that turn's correlation id. A clock painting's next prompt and its due time stay on the clock's own pictures.

## Current architecture

The painter is organ `thought.painting`, workflow `reverie.visual`. The clock starts a run about every 90 minutes. A dream can hop one picture on the same run. Diffusion is one background slot. Hub emails the day letter through orion-notify. A turn learns commands from one dig line. Skills stay off.

## Architecture touched

- Dig: `paint` and `paint last`. The brief line grows, and `MAX_BRIEF_CHARS` goes from 1380 to 1540. The line is 1491 characters. The help cap goes from 6800 to 7100. Help is 6965 characters.
- Durable-runs: the brief and each step may carry `turn_paint`. A clock or dream step omits it when it is unset.
- Thought: an asked step paints the prompt as written, requires a caption, and writes `asked_turn` on the chain. Continuity and last success skip those rows. An open asked attempt still blocks the clock.
- Hub: `POST /api/paint`, the notice loop, chat kind `orion_paint`, and the email. The abilities catalog gains `paint-from-turn`.
- SQL: new table `orion_paint_notice`. Additive. No new bus channel. No new env key. No GPU pool change.

## Files changed

- `orion/dig/paint.py`, `orion/dig/__main__.py`, `orion/dig/brief.py`, `orion/dig/README.md`: the command, the receipt, and the brief sentence.
- `orion/dig/tests/test_paint.py`, `orion/dig/tests/test_dig.py`, `orion/dig/tests/test_know_cmd.py`: receipts, help cap, and the brief line.
- `.agents/wiki/digs.md`, `tests/test_agents_wiki.py`: `paint` is a writer. `paint last` only reads.
- `orion/schemas/reverie_visual_run.py`: `TurnPaintV1`. A run cannot be both a dream hop and an asked picture.
- `services/orion-durable-runs/app/reverie_visual_graph.py`, `runner.py`, `admission_runtime.py`: carry `turn_paint`, omit it when unset, and put the caption on an asked run's status.
- `services/orion-durable-runs/tests/test_reverie_visual_dream_hop.py`: asked steps and the clock payload stay without the field.
- `services/orion-thought/app/visual_steps.py`, `visual_chain.py`, `store.py`: verbatim prompt, caption required, continuity skip.
- `services/orion-thought/tests/test_visual_steps.py`, `test_visual_steps_db.py`: asked steps, and the Postgres proof that an asked picture does not become clock continuity or last success.
- `services/orion-hub/scripts/paint_notice.py`, `paint_routes.py`, `main.py`: the route, the loop, and startup.
- `services/orion-hub/tests/test_paint_notice.py`: cap, notice words, chat, and email marks. No live SMTP.
- `services/orion-hub/tests/test_chat_attachments.py`: the stored PNG is the bytes the chat attachment URL returns.
- `services/orion-hub/static/js/app.js`: live `orion_paint` draws the message, without the outreach flag.
- `services/orion-hub/static/catalog/orion-abilities.json`: the dig command is in the catalog.
- `services/orion-sql-db/manual_migration_orion_paint_notice_v1.sql`: the notice table. The header is not an apply script (`header_apply_script` returns `(None, None)`).

## Schema / bus / API changes

- Added: `TurnPaintV1` on the visual brief and step request. Table `orion_paint_notice`. `POST /api/paint`, `GET /api/paint/last`, `GET /api/paint/file/{run_id}`. Websocket kind `orion_paint`. Event kind `orion.paint.ready`.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: clock continuity and last success ignore asked chain rows. An open asked attempt blocks the next clock start, the same way a dream hop does. The clock's due time still comes from the last clock success.
- Compatibility notes: an old thought service would refuse a brief that carries `turn_paint`. Deploy durable-runs and thought before Hub. A clock brief still omits the field.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no. There is no new env key.
- local `.env` synced: skipped. There is no new env key.
- skipped keys requiring operator action: none.

The one-per-turn rule, the 6 asks per Denver day, and the two-hour wait are constants in the Hub paint module.

## Tests run

```text
cd services/orion-hub && python -m pytest -p no:cacheprovider -q tests/test_paint_notice.py tests/test_orion_abilities_catalog.py
35 passed

cd services/orion-hub && python -m pytest -p no:cacheprovider -q tests/test_paint_notice.py
25 passed
(after the review fixes: the day lock stays held across submit, and a second explicit email failure keeps the mark)

cd services/orion-durable-runs && python -m pytest -p no:cacheprovider -q tests/test_reverie_visual_dream_hop.py
12 passed

python -m pytest -p no:cacheprovider -q services/orion-thought/tests/test_visual_steps.py \
  services/orion-thought/tests/test_visual_steps_db.py::test_an_asked_picture_does_not_become_clock_continuity_or_last_success \
  orion/dig/tests/test_paint.py orion/dig/tests/test_dig.py orion/dig/tests/test_know_cmd.py tests/test_agents_wiki.py
148 passed, 1 skipped
```

That skip was `test_an_asked_picture_does_not_become_clock_continuity_or_last_success`, because `ORION_VISUAL_TEST_DATABASE_URL` was unset. It was run later on a throwaway Postgres 15 at `127.0.0.1:54329` (container `visual-test-asked-paint`, now stopped). The password is the public CI test password. That run is not a live row.

```text
python -m pytest -p no:cacheprovider -q orion/dig/tests/test_paint.py
9 passed

cd services/orion-hub && python -m pytest -p no:cacheprovider -q \
  tests/test_chat_attachments.py::test_paint_notice_stores_the_picture_where_the_chat_url_reads_it \
  tests/test_paint_notice.py
27 passed
(11 datetime.utcnow DeprecationWarnings from NotificationRequest; those warnings were already there)

python -m pytest -p no:cacheprovider -q orion/dig/tests/test_paint.py \
  orion/dig/tests/test_know_cmd.py::test_brief_says_a_search_that_could_not_run_is_not_no_memory
10 passed
(10 datetime.utcnow DeprecationWarnings from NotificationRequest; those warnings were already there)

ORION_VISUAL_TEST_DATABASE_URL='postgresql://postgres:visual_test_only@127.0.0.1:54329/postgres' \
  python -m pytest -p no:cacheprovider -q \
  services/orion-thought/tests/test_visual_steps_db.py::test_an_asked_picture_does_not_become_clock_continuity_or_last_success
1 passed in 2.71s

cd services/orion-hub && python -m pytest -p no:cacheprovider -q tests/test_paint_notice.py
28 passed, 11 warnings in 0.97s
(the two new tests: a timeout whose lookup finds the run inserts the notice; a timeout whose lookup is missing does not)

python -m pytest -p no:cacheprovider -q \
  services/orion-thought/tests/test_visual_steps.py::test_an_asked_picture_opens_its_act_at_generate_and_keeps_it_through_an_empty_caption
1 passed in 2.06s
```

## Evals run

```text
No asked-picture eval exists.
services/orion-thought/evals/painting_self_start_replay.py was not re-run.
The clock request still omits turn_paint. The continuity proof used a throwaway database. That eval was not pointed at it.
```

## Docker/build/smoke checks

```text
No image was built. No service was restarted. The browser was not opened against live Hub.
```

## Review findings fixed

- Finding: a seventh ask could be submitted and then told `not queued`, leaving a diffusion run with no notice row (`paint_routes.py` released the day lock before `post_run`).
  - Fix: the day lock stays held across the cap check, the submit, and the insert. A full day returns before `post_run`.
  - Evidence: `test_the_day_cap_is_refused_before_submit_and_submit_holds_the_lock` (25 passed).
- Finding: an explicit email failure cleared the attempt mark on every tick, so notify was called again every 20 seconds.
  - Fix: `email_sends` counts attempts. The first explicit failure clears the mark so one later pass can try. A second explicit failure leaves the mark. Timeout, skip, and an exception still keep it.
  - Evidence: `test_a_marked_email_is_not_sent_again_and_a_real_failure_is` expects two sends and then a kept mark.
- Finding: a browser reload does not draw the picture. `session_hello` restores chat history into the model only.
  - Fix: not changed. The page already does not put an older thread back on screen. The history row is what the next turn reads. Email is the copy that arrives if the tab is closed.
- Finding: `paint last` requested `/file/{run_id}`. The route is `/api/paint/file/{run_id}`.
  - Fix: `FILE_PATH` is `/api/paint/file`.
  - Evidence: the dig test asserts `http://hub.test:8080/api/paint/file/run-9`. 9 passed.
- Finding: the loop tests mock attach, so nothing showed the chat URL serving the stored bytes.
  - Fix: no production change. `_attach` already calls `store_bytes`.
  - Evidence: `test_paint_notice_stores_the_picture_where_the_chat_url_reads_it` fetches that URL and gets the same PNG.
- Finding: a durable-runs 409 with no notice row left the picture with nothing to send.
  - Fix: that conflict inserts the notice under the same day lock and reports `already_queued`.
  - Evidence: `test_a_refused_submit_is_not_inserted_and_a_conflict_without_a_row_is_already_queued`.
- Finding: an empty caption that hits the admission deadline was described two ways (`no picture` and `caption_empty`).
  - Fix: no change to the words. The run status is `failed`, the stage reason stays `caption_empty`, and the notice drops the sha.
  - Evidence: `test_observe_terminal_does_not_invent_a_failure_or_show_a_failed_file` expects `failed: caption_empty`.
- Finding: an attach or transcode exception still stamped the send, with words that named a file the channel did not carry.
  - Fix: the words say the picture did not arrive in that channel. The send stays stamped, so it is not posted again.
  - Evidence: `test_a_copy_failure_says_the_picture_did_not_arrive_and_is_not_retried`.
- Finding (CI): in the full Hub suite that test wrote to the default `/mnt/orion-chat-attachments`. It patched this file's copy of `chat_attachments`, and `_attach` imports the module again when it runs.
  - Fix: the test also patches the module that `_attach` imports.
  - Evidence: the full Hub tests folder with `HUB_CHAT_ATTACHMENT_DIR=/proc/no-attachments` runs the paint test green. 17 tests fail on this host without node or outside the repo root. None is a paint test, and CI passed all 17.
- Finding (CI): `orion_paint_notice` had no writer in `config/integration/postgres_table_writers.yaml`.
  - Fix: orion-hub writes it (INSERT, UPDATE, SELECT), ref `paint_routes.py`.
  - Evidence: `scripts/check_postgres_table_writers.py --require-base` ok. 36 passed in `tests/test_check_postgres_table_writers.py`.
- Finding: a submit that times out can leave a picture painting with the dig saying `not queued`.
  - Fix: after `unreachable:`, Hub looks up that run id. If the payload is a run, the reason becomes `http_409`, the notice is inserted, and the dig says already queued. A missing run still refuses and inserts nothing.
  - Evidence: `test_a_timeout_inserts_the_notice_when_the_run_is_already_there` and `test_a_timeout_with_no_run_does_not_insert`. 28 passed.
- Finding: an asked picture that fails the caption might never file `thought.painting` / `make`.
  - Fix: no production change. The act opens at the first real generation and stays open through an empty caption. Abandon closes it. The correlation id is the turn id.
  - Evidence: `test_an_asked_picture_opens_its_act_at_generate_and_keeps_it_through_an_empty_caption`. 1 passed.

## Restart required

```bash
# No restart this turn. Not deployed.
# When a deploy is asked for: durable-runs and thought first, Hub last.
# The new table is additive and applies on pull. Do not grant orion_readonly.
```
