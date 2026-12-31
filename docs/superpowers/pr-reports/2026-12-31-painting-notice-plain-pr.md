## Why this exists

When a painting that Orion asked for was finished, the message about it looked broken. It printed an id, then the whole chat turn as a transcript, cut Orion's reply at 2,000 characters, and ended with a server file path. Juniper saw it on 2026-12-31 and asked that nothing be cut. The same path also cut Orion's own words for the picture at 45 words, so both real requests so far were painted from half a sentence.

## The broader arc

Orion can paint from a turn (`docs/superpowers/specs/2026-12-18-orion-paints-from-a-turn-design.md`). The arc lets Orion ask for a picture while doing something and have it come back later in that chat and by email. This corrects how it comes back and what the painter is given.

## What came before

- PR #5382 designed the feature, with the quoted turn and the 45-word cut.
- PR #5422 built it. This changes the message and the limit that it shipped.
- PR #5948 stopped a command flag from being painted. Its check is unchanged.

## Related tickets

No ticket covers this: Juniper reported it in a session. It does not touch the open problem that the mail service can send the same email twice (issue #5386).

## What this changes

Juniper sees the picture first, then Orion's whole words for it, then one line that names the chat, the time and the turn id. Chat and email carry the same words. Orion's request reaches the painter whole. A request over 700 characters is refused with the count, so Orion can shorten it, and it does not use one of the six paintings for the day. A failed painting gives its whole error text.

## What this does not do

It does not rewrite messages already sent. It does not change paintings made inside dreams: they keep the 45-word limit, which Orion is told before writing. The 700 limit was measured for English. Text in other scripts could still pass the painter's 256 tokens, and then only the painter's log says so. Nothing here is verified on the running system yet.

## Summary

- `notice_lines` no longer quotes the turn, prints the file path or cuts anything.
- The picture leads in chat and email. The automatic caption is its alt text.
- A message of Juniper's names the chat only when it is 80 characters or shorter. A longer one is left out, not shortened.
- The 45-word cut on asked pictures is gone. Over 700 characters is refused in the dig and in Hub.
- Orion's words are escaped for chat markdown, so `<word>` or `*word*` is shown as written.
- Error text for a painting is no longer cut in thought, durable-runs or Hub.

## Outcome moved

A painting message with no cut text, and painting requests that arrive whole.

## Current architecture

`dig paint` posts to Hub. Hub queues a `reverie.visual` run in durable-runs, thought runs its steps, and the diffusion host paints. Hub's notice loop then sends one chat message and one email.

## Architecture touched

The dig command, Hub's paint notice, thought's error text and durable-runs' error text. No new channel, table or service.

## Files changed

- `services/orion-hub/scripts/paint_notice.py`, `paint_routes.py`: the message and the refusal.
- `orion/dig/paint.py`: refuses overlong words before the request.
- `orion/schemas/reverie_visual_run.py`: `PAINT_PROMPT_MAX_CHARS`.
- `services/orion-thought/app/visual_steps.py`, `services/orion-durable-runs/app/reverie_visual_graph.py`: error text is not cut.
- `services/orion-hub/evals/consult_fold_browser.py`: its sample messages use the new order.
- Tests, `orion/dig/README.md` and the design page.

## Schema / bus / API changes

- Added: refusal reason `prompt_too_long` on `POST /api/paint`, with `length` and `max_chars`.
- Removed: none.
- Renamed: none. The database column `clipped_prompt` keeps its name and now holds the whole words.
- Behavior changed: the notice text, and the length limit.
- Compatibility notes: `TurnPaintV1` still accepts 1,000 characters on the wire, so any deploy order works. Until Hub is deployed, the old 45-word cut stays.

## Env/config changes

None.

## Tests run

```text
Hub: test_paint_notice, test_chat_attachments, test_daydream_pictures*   106 passed, 10 skipped, 17 warnings in 8.57s
Dig: test_paint, test_dig                                                54 passed
durable-runs: test_reverie_visual*                                       41 passed, 4 skipped
thought: test_visual_steps, test_visual_chain                            127 passed
```

The skipped tests need a Postgres test database.

## Evals run

```text
Not run: consult_fold_browser.py needs a browser. Its sample messages were updated.
```

## Docker/build/smoke checks

```text
Not run. The chat text was rendered through Hub's own markdown library in a test.
```

## Review findings fixed

- Finding: 1,000 characters does not always fit the painter's 256 tokens. A dense prompt of 1,051 characters measured 358.
  - Fix: the limit is 700.
  - Evidence: measured with the painter's own tokenizer. The dense prompt reaches 256 at about 750 characters.
- Finding: one backtick in the caption made the picture disappear from chat.
  - Fix: backticks in alt text become apostrophes.
  - Evidence: `test_the_chat_renderer_shows_every_word_and_the_picture`.
- Finding: some of Orion's words could vanish as markdown or HTML.
  - Fix: they are escaped for chat only. Email already escaped them.
  - Evidence: the same test.
- Finding: error text was still cut before it reached Hub.
  - Fix: the cuts in thought and durable-runs are removed.
  - Evidence: read in the code. No test covers these two removals.

## Restart required

Hub, orion-thought and orion-durable-runs. Juniper's `git pull` after the merge does it. No separate command.

## Risks / concerns

- Severity: low.
- Concern: a prompt in a script other than English could still overflow the painter.
- Mitigation: the diffusion host logs it. An exact token count in the painter would close it.
