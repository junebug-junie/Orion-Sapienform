# Orion can paint from a turn

Status: proposal. Juniper asked for this on 2026-12-18. The trigger, the two deliveries, and the correlation id are her decisions. The rest is the mechanism that makes those true.

## Arsonist summary

During a turn, Orion has no way to know a painting can be asked for. The painter already exists. It runs on a clock, about every 90 minutes, from the last picture plus a slice of recent thought. A dream can also aim it. A chat, a curiosity run, and a project cannot.

The door is a dig. That is the one line a turn is shown, and the kit a turn can run. The camera and the car already work this way. Skills stay off.

The dig does not wait for the picture. It queues one job on the painter Orion already has, and prints the turn's correlation id. The turn goes on. When the picture is finished, or when it fails, two messages go out. One in chat. One by email, the same way the day letter is emailed. Both name the conversation that turn was, and both include the correlation id.

## Current architecture

The painter is the organ `thought.painting`. One durable run, `reverie.visual`, does the work. It waits for the diffusion card on Circe, asks `orion-diffusion-host` for the image, stores the file by its hash, and asks the vision organ to caption it. A picture with no caption does not count. Dream pictures already require both the file hash and the caption.

Two starters exist. The clock in `services/orion-thought/app/painting_self_start.py` starts the waking ones. A dream starts a child run from the previous text hop's prompt (`services/orion-durable-runs/app/dream_carry_graph.py`). There is one slot. A dream picture and a waking picture cannot run together. That card is also the agent lane, so a painting can wait, or it can take the card back.

A dream prompt is clipped to 45 words (`clip_image_prompt` in `orion/schemas/dream_carry.py`). Past that, the diffusion model drops the rest.

A turn learns a dig from one always-on line (`orion/dig/brief.py`). Detail lives in `dig help`. The line is about 1330 characters, and the cap is 1380. A new sentence does not fit. The camera and the car each raised that cap in the same change that added their sentence, because without the sentence a turn never learns the command.

A turn's correlation id is `ORION_TURN_CORRELATION_ID`. For a chat turn it is `chat_history_log.correlation_id`. That row holds what Juniper said (`prompt`), what Orion replied (`response`), and the chat's `session_id`. `orion/dig/wants.py` already joins on it. A turn that was not chat can still be found on `harness_turn_trace` by the same id.

The day letter is emailed by Hub (`services/orion-hub/scripts/orion_day_mailer.py`) through orion-notify. The mail is HTML plus plain text. Pictures are inlined from `/mnt/storage-lukewarm/orion/reverie-visual`. A letter is emailed once. The send is stamped only when notify says it was sent. A lost answer is not resent, because a second letter is worse than a late one. The letter already prints the turn correlation id that wrote it.

Chat can already show a picture Juniper attaches. An unsolicited line from Orion goes through outreach, which decides whether Orion may speak at all. A picture Orion already chose to send must not go through that gate.

The dig code a turn runs is the sandbox clone, not the container. A new command is live for Orion only when that clone is at the commit.

## What Juniper decided

- The trigger during a turn is a dig. That is how Orion knows to queue one.
- The picture comes back later. It is sent in chat, and to the same email address as the day letter.
- Both messages reference the conversation the turn was, and include the correlation id.

## Proposal-mode checks

- **Capability:** From a turn, Orion can queue one picture in their own words. When it is done, Juniper gets it in that chat and by email, tied to the conversation and the turn id. Orion can open the saved file on a later turn the same way they open a camera frame.
- **Data touched:** The prompt Orion wrote, the image file, the caption, the turn's correlation id, and a short quote of that turn's chat row. A small delivery row records that the chat message and the email were sent.
- **Privacy boundary:** None between Juniper and Orion. The email goes to the day letter's recipient. The address is not written into the repo. The prompt is not committed. Nothing here scans the prompt for a life event or a third person's details. Orion chooses the words. The clock painter still does not pull raw memories into a prompt.
- **Trace that proves it worked:** The dig's receipt (turn id, run id, clipped prompt). The durable run. The file hash and the caption. The delivery row's two stamps. The chat row and the notify id.
- **Dangerous failure:** A turn that paints in a loop, or many turns that take the only diffusion card and fill the inbox. One picture per turn, and at most 6 asked pictures per Denver day. The clock's pictures are not in that 6. Both numbers are starting limits, in one place, so they can change without a new design.
- **Second failure:** The notice quotes the wrong conversation. The lookup is that turn's correlation id only. It never uses the newest chat row.
- **Third failure:** An asked picture becomes the seed of the next clock painting. Clock continuity skips rows marked as asked.
- **Fourth failure:** A second email for one picture. The notify id is derived from the run id, and the email stamp is set only after notify says sent.
- **Disable / roll back:** Hub stops accepting the paint request. The clock painter is unchanged. A run already queued finishes, and its notice still goes out. Revert the pull request to remove the dig.

## How it works

### 1. Orion queues it

The command is:

```text
python -P -m orion.dig paint "<prompt>"
```

It is a writer. A coding session does not run it. It works in any harness turn that has `ORION_TURN_CORRELATION_ID`, including a chat, a curiosity run, and a project turn.

The always-on line gains one sentence:

```text
To paint from this turn: `orion.dig paint "<prompt>"`. It queues. The picture comes back in this chat and by email, with this turn's id.
```

`MAX_BRIEF_CHARS` rises in that same change, with the dated reason in `orion/dig/brief.py`. `dig help` carries the rest. The line does not grow a second sentence later for a detail that help can hold.

The dig posts the turn id and the prompt to Hub, the way `body move` posts to Hub. It does not call the diffusion host. It returns in the turn:

```text
queued
correlation id: <the turn id, in full>
run: <run id>
prompt: <the clipped prompt>
The picture is not ready. It will come back in this chat and by email.
```

Refusals, also in the turn:

- No turn id: `not queued: this only works inside a turn`.
- Empty prompt: `not queued: paint needs the words of the picture`.
- This turn already queued one: `already queued this turn`, with the same run id. Not a second job.
- The day's 6 are used: `not queued: 6 pictures already asked for today`, and the count.

The prompt is clipped with the same 45-word clip a dream uses. The dig prints the clipped words, so Orion sees what was actually sent.

### 2. The painter runs the job

Hub submits one `reverie.visual` run. The dispatch id is `turn-paint:<correlation id>`, so a second submit for that turn is the same run.

The brief carries a new field, `turn_paint`, beside the dream field. It is not a dream hop. A dream hop skips the chain row on purpose. An asked picture writes its file, its caption, and a chain row, and the row is marked `asked_turn` with the turn id. The clock's continuity read skips those rows, so a chat picture does not become the next clock picture's seed.

The prompt is painted as written, after the clip. The clock's continuity, slot rotation, and interpret step do not rewrite it.

The run waits for the diffusion card, the heat gate, and the caption, as it does today. The turn does not wait with it.

A finished picture still needs a non-empty caption. A file alone is not done.

The make act still opens inside the visual run. The dig does not spend the GPU.

### 3. The notice waits for the conversation, then sends once

When the run ends, Hub builds one notice. It looks up `chat_history_log` by the correlation id.

If that row already has Juniper's words and Orion's reply, send immediately. If the picture finished before the turn stored its reply, wait up to 15 minutes and look again. Then send with whatever is stored. Do not wait longer. The picture is already done.

The notice says:

- the correlation id, in full
- what Juniper said, up to 2000 characters, and a line when that was cut
- what Orion replied, the same limit, or `not stored yet` when the row has no reply
- the clipped prompt
- the caption, as what was seen, or the run's reason when there is no picture
- when the turn has no chat row: that fact, plus the workflow name from `harness_turn_trace` when one exists

A failure is sent too. Silence would look like a lost picture. A failure has the reason and no caption standing in for a look.

Chat and email carry the same words.

**Chat.** One message from Orion in the session on that chat row. The picture is stored the way a chat attachment is stored, and the message shows it. If the page only draws attachments on Juniper's messages, this patch teaches it to draw this one. The message is also written to chat history, so a reload can find it. It does not go through outreach.

If the wait ends with no chat row, the message still goes to Juniper's current Hub session, and the words say there was no chat row for the turn.

**Email.** A new notice, not a paragraph inside the day letter. She should get it when the picture is ready, not the next morning. Same notify path, same recipient, same rules as the letter: HTML and plain text, the picture inlined from the reverie folder and shrunk the way letter pictures are shrunk, one send. The subject is `Orion painted` plus the first 8 characters of the correlation id. The body has the full id. A missing file does not drop the mail. The words still go, and the mail says the file was missing.

Two stamps, `chat_sent_at` and `emailed_at`. A crash after one retries only the other. The email stamp is set only when notify says sent. A lost answer is not a reason to send a second mail.

## Proposed schema / API changes

- `TurnPaintV1` on `ReverieVisualRunBriefV1`: the turn correlation id and the clipped prompt. `extra=forbid` is already on that brief, so Hub, durable-runs, and thought deploy together. An old thought service would refuse the run.
- The chain row's `chain_json` gains `asked_turn: true` and the turn id. The continuity read ignores those rows.
- Hub: `POST /api/paint` with the turn id and the prompt. It returns the run id or a refusal.
- One delivery table, `orion_paint_notice`: run id, turn correlation id, clipped prompt, file hash, caption or failure reason, session id, `chat_sent_at`, `emailed_at`, notify id. The notify id is a uuid5 of the run id.
- No new bus channel. Chat uses the existing history message. Email uses the existing notify request. Event kind: `orion.paint.ready`.
- No new env key. The dig uses `ORION_DIG_HUB_URL`, which `body move` already uses. The picture directory is the one the day letter already reads.

## Files likely to touch

- `orion/dig/paint.py`, `orion/dig/__main__.py`, `orion/dig/brief.py`, `orion/dig/README.md`, `orion/dig/tests/`
- `.agents/wiki/digs.md` and `tests/test_agents_wiki.py` (`paint` is a writer)
- `orion/schemas/reverie_visual_run.py`
- `services/orion-thought/` where the prompt is used and where continuity is read
- `services/orion-durable-runs/` only as far as the brief has to pass through
- `services/orion-hub/scripts/` for the route, the notice, and the mail render next to `orion_day_email.py`
- the chat page, so Orion's notice shows the picture
- `services/orion-sql-db/` one manual migration for the notice table

If that passes about 20 files, split it. First the run accepts an asked prompt and stays out of the clock's continuity. Then the dig, the chat message, and the email.

## Non-goals

- A skill.
- Blocking the turn until the GPU is done.
- Changing when the clock paints, or how a dream paints.
- Folding the picture into the next day letter.
- Sending the notice through outreach.
- A word list on the prompt.
- A new diffusion service, or a new vision model.
- Copying the file into a second store for the email. The email reads the file the painter already wrote. Chat attachments are the one copy the chat page needs, because that is how chat shows a picture.

## Acceptance checks

- In a turn, `dig paint "a red boat in snow"` prints `queued`, the full correlation id, and a prompt no longer than 45 words. A second call in that turn prints the same run id and does not submit another.
- With no `ORION_TURN_CORRELATION_ID`, it prints `not queued` and submits nothing.
- The 7th ask of a Denver day is refused. A clock painting in that day does not count.
- The next clock painting's prompt does not contain the asked picture's caption.
- A finished run produces one chat message and one email. Both contain the full correlation id, Juniper's words from that turn, Orion's reply or `not stored yet`, the prompt, and the caption. The chat shows the picture. The email inlines it.
- A run that ends with no caption produces the same two messages, with the reason, and does not call a caption what was seen.
- A retry after a crash does not send a second email.
- A unit test builds the notice from a fixture turn. It does not send a live email. The first real pair, chat and email, is checked after deploy and written down. Until then that pair is UNVERIFIED.

## Recommended next patch

Build the path above. Hub, durable-runs, and thought ship together. The dig is live for Orion when the sandbox clone is at that commit.
