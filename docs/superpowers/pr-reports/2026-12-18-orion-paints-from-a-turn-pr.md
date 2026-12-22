## Why this exists

During a turn, Orion has no way to know a painting can be asked for. The painter already runs on a clock and from a dream. A chat, a curiosity run, and a project cannot aim it, and nothing comes back later in that chat and by email with the turn's correlation id.

## The broader arc

No epic ticket was found. Searched open and closed issues for paint, painting, diffusion, and reverie visual, and the spec folder for the visual chain and the camera-look dig. This continues the painter in `docs/superpowers/specs/2026-08-20-reverie-visual-chain-design.md` and the rule that a turn learns a command from the dig line (`docs/superpowers/specs/2026-11-13-camera-look-design.md`). The design itself is `docs/superpowers/specs/2026-12-18-orion-paints-from-a-turn-design.md`.

## What came before

- PR #1873 built the visual chain that stores a picture and captions it. This design queues that same painter from a turn.
- PR #3134 made Orion start their own paintings and took `render_scene` out of dispatch. Skills stay off. The door is a dig.
- PR #2586 made a dream's picture one hop of a durable run. An asked picture uses that same run, with a turn field instead of a dream hop.
- PR #3322 put `dig look` on the line a turn is shown. Paint is the same kind of sentence, and the character cap rises with it.
- PR #4960 lets a chat turn post `body move` to Hub, which was issue #4932. Paint posts the same way and does not call diffusion itself.
- PR #5341 emails the daily letter on the notify path. The picture mail uses that path and is not a paragraph in the letter.
- PR #4061 (open) designs attaching a daydream's picture to outreach. This is a different door. Orion asks during a turn, and the later notice does not go through outreach.

## Related tickets

- When Orion speaks first from a daydream, Juniper gets the caption and not the picture. This design does not send through that lane, so it does not close that: issue #4059.
- Three choices about attaching a daydream picture to outreach still wait on Juniper. This design does not answer them: issue #4232.
- orion-notify stores a dedupe key and still sends a second email. This design does not call it twice, and does not fix notify: issue #5386.

## What this changes

Nothing on the running system. It adds a design page. If it is built, Orion can queue one picture from a turn, and the finished picture (or the failure) comes back in that chat and by email, both naming the conversation and the correlation id.

## What this does not do

- It builds nothing. The dig, the Hub route, the notice table, and the mail are still a proposal.
- It does not change when the clock paints, or how a dream paints.
- It does not send the notice through outreach, and it does not fold the picture into the next day letter.
- It is not verified on the running system. No picture was queued, and no email was sent.

## Summary

- The door is `python -P -m orion.dig paint "<prompt>"`. It queues and returns. The turn does not wait. `paint last` copies the file into the dig home and prints the path.
- Hub submits the existing `reverie.visual` run with a new `turn_paint` field. The prompt is clipped to 45 words and painted as written. The run does not jump the diffusion queue. Clock continuity skips rows marked as asked.
- One accepted ask per turn. At most 6 accepted asks per Denver day. A failure still counts. Clock paintings do not.
- The notice waits until that turn's `run_artifact` is stored, or two hours. Then one chat message and one email carry the same words.
- The email is a new notice, `orion.paint.ready`. Hub commits an attempt mark before it calls notify, and does not call twice. Notify itself does not dedupe (issue #5386).

## Outcome moved

None. Design only.

## Current architecture

The painter is organ `thought.painting`, workflow `reverie.visual`. The clock and a dream are the only starters. One diffusion slot. A turn learns digs from one line in `orion/dig/brief.py`. The day letter is the existing email path. Detail is in the spec.

## Architecture touched

None. The spec names the later seams: the dig, `ReverieVisualRunBriefV1`, Hub `POST /api/paint`, the notice table, the chat page, and the notify event. Hub, durable-runs, and thought would deploy together because the brief is `extra=forbid`.

## Files changed

- `docs/superpowers/specs/2026-12-18-orion-paints-from-a-turn-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-18-orion-paints-from-a-turn-pr.md`: this report

## Schema / bus / API changes

- None here. The design proposes `TurnPaintV1` on the visual-run brief, `asked_turn` on the chain row, `POST /api/paint`, and table `orion_paint_notice`. No new bus channel and no new env key.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: skipped, no key change
- skipped keys requiring operator action: none

## Tests run

```text
None. Documents only.
```

## Evals run

```text
None. No eval harness applies to a design page. The spec's acceptance checks are for the build, including one unit test that builds the notice from a fixture and does not send a live email.
```

## Docker/build/smoke checks

```text
None. No service changed.
```

## Review findings fixed

- No code review was run, because there is no code.
- Orion's first review asked 7 questions. The spec now answers them. The main changes: the ask waits in the same background diffusion queue and does not take the card; the notice waits for the turn's run artifact or two hours; the brief cap rises from 1380 to 1540 because the line becomes 1491 characters; an accepted ask counts against the 6 even if it fails, and the numbers are Hub constants; Hub does not call notify twice because notify does not dedupe; `paint last` copies the file the way `dig look` does; the clock's 5,400 seconds is the gap after a success, and `max_steps` is the normal produced reason; durable-runs and thought deploy before Hub.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: `graphify prs --conflicts` shows broad overlap among open PR #5378, PR #5375, and PR #5373. This branch adds two markdown files and does not edit the files those three share.
- Mitigation: docs only. Nothing deploys with this pull request.
- Severity: low
- Concern: the first real chat-and-email pair stays UNVERIFIED until a later build is deployed. Whether `orion-diffusion-host` is up on Circe was not probed.
- Mitigation: the spec says so, and this pull request does not claim a live send.
- Severity: low
- Concern: orion-notify stores `dedupe_key` and still sends a second email.
- Mitigation: this design does not call notify twice. The gap is filed as issue #5386.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5382
