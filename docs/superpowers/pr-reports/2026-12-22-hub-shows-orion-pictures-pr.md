## Why this exists

When Orion speaks first about a daydream, Juniper reads about a picture and never sees it. Since PR #5402 Orion is shown the picture before they write, but the Hub chat still draws nothing for her. On 2026-12-22 she asked again for Orion's pictures in the chat.

## The broader arc

This is Patch 2 of the design in PR #4061 (`docs/superpowers/specs/2026-11-29-daydream-outreach-carries-its-image-design.md`): a daydream message should carry its picture to both Orion and Juniper. Patch 1 covered Orion. This covers Juniper. There is no epic ticket for it.

## What came before

- PR #1927 put the newest daydream's caption into Orion's unprompted messages. This adds the picture that caption describes.
- PR #4061 is the design. This builds its items 7 and 8.
- PR #5402 attached the picture to Orion's own turn. This shows the same picture to Juniper.

## Related tickets

- Juniper asked for the daydream's image to arrive with the message, not only its caption. This builds that, and the ticket stays open until a live message shows it: issue #4059.
- The notification service saves a made-up id on every message, so a tray message cannot be matched to its chat row by that id. This works around it and does not fix it: issue #5716.
- Orion has no way to reopen an old daydream picture. This does not change that: issue #5432.

## What this changes

A new message from Orion about a daydream shows the picture under the text. A click opens it larger. After a page reload, replying to the message from the notification tray shows the picture again. If the picture cannot be loaded, the chat shows the caption and "the picture did not load".

## What this does not do

- Messages sent before this is deployed do not get a picture after a reload.
- An ordinary reply that mentions an old daydream still shows no picture.
- It does not change when or how often Orion speaks first.
- Text in a reply still cannot make the chat load an image.
- It is not on the running Hub yet, so nothing here is proven on the live system.

## Summary

- An outreach message about a daydream now carries `attachments: [{origin: "daydream", sha256, caption}]`, live and stored.
- `orion-picture.js` draws it. It builds the address from the hash only, using the existing permanent route `/api/reverie/visual/image/{sha256}`.
- `chat_pictures.py` adds the same list to `/api/chat/messages`, so the tray has it after a reload.
- The lookup uses `client_meta.message_id`, stored beside the picture. The `correlation_id` never matched (0 of 439 live rows).
- `client_meta.attach` keeps its meaning: whether Orion was shown the picture.

## Outcome moved

Juniper can see the picture Orion is talking about. Before, she saw only words about it.

## Current architecture

Outreach stored `client_meta.attach` (hash and state), and the browser drew nothing from it. The tray's message list comes from orion-notify, which knows nothing about pictures.

## Architecture touched

orion-hub only: the outreach sender, the `/api/chat/messages` route, and the chat page. No other service changes.

## Files changed

- `services/orion-hub/scripts/endogenous_outreach.py`: puts the display record and message id on a daydream message
- `services/orion-hub/scripts/chat_pictures.py`: validates records and looks them up for the tray
- `services/orion-hub/scripts/api_routes.py`: `/api/chat/messages` returns the pictures
- `services/orion-hub/static/js/orion-picture.js`: draws the picture
- `services/orion-hub/static/js/app.js`, `orion-message-tray.js`, `static/css/style.css`, `templates/index.html`: wiring and size
- `services/orion-hub/tests/`, `static/js/orion-picture.test.js`, `evals/orion_message_tray_browser.py`: tests and the browser check
- `.github/workflows/orion-hub-office-reach-out-pg.yml`: runs the new Postgres test
- `services/orion-hub/README.md`, the design spec: describe what was built

## Schema / bus / API changes

- Added: optional `attachments` on the live outreach frame and on `/api/chat/messages` items; `client_meta.attachments` and `client_meta.message_id` on daydream chat rows
- Removed: none
- Renamed: none
- Behavior changed: `/api/chat/messages` makes one extra database read, limited to 3 seconds. If it fails, the messages come back without pictures.
- Compatibility notes: additive. The spec proposed a new field on `ChatHistoryMessageV1`; this uses the existing `client_meta` instead, so no shared schema changes.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

The existing `ORION_OUTREACH_DAYDREAM_IMAGE=false` turns this off for new messages too.

## Tests run

On the branch after merging origin/main (114f0c714 or later):

```text
pytest -c services/orion-hub/pytest.ini services/orion-hub/tests    6433 passed, 340 skipped
node --test services/orion-hub/static/**/*.test.js                  648 passed, 0 skipped
orion-static-gates.yml steps, run locally                           57 steps ran, 0 failed
```

Not run locally: the watchdog escalation gate. `test_chat_pictures_pg.py` needs a throwaway Postgres and was skipped in this run. It passed before the merge of main, and CI runs it here with skips treated as failures.

After Orion's second review and another merge of origin/main: 6466 passed, 342 skipped, 1 failed when run from the Hub folder. The failure is `test_the_real_repo_is_clean`, which needs the repo root as its working directory; the same gate passes from there. 648 browser code tests passed.

Three deliberate breaks (look up by `correlation_id`, no `message_id` stored, route without pictures) each made the Postgres test fail.

## Evals run

```text
services/orion-hub/evals/orion_message_tray_browser.py (real headless Chromium, made-up API answers)
24 checks PASS, 0 FAIL (rerun after Orion's second review, with a real daydream picture)
```

## Docker/build/smoke checks

```text
No image build was run. No dependency, port or compose file changes.
```

## Review findings fixed

- Finding: after a reload the tray never found the picture, because its `correlation_id` never equals the chat row's.
  - Fix: store `client_meta.message_id` and look up by it.
  - Evidence: `test_chat_pictures_pg.py` runs the real delivery, SQL and route with different ids.
- Finding: the picture's click in the Expand window did nothing, and a missing file could show a broken icon there.
  - Fix: that window builds its own copy, with no click and the same missing-file text.
  - Evidence: `orion-picture.test.js` and the browser check.
- Finding: a slow database read could hold the tray.
  - Fix: a 3 second limit on the lookup.
  - Evidence: `test_chat_pictures_pg.py`, slow-read test.
- Finding: nothing checked that the picture is not also drawn as an upload.
  - Fix: a browser check for it.
  - Evidence: `orion_message_tray_browser.py`.
- Finding (Orion): the 3 second limit started only after a connection existed, so a hung database could still hold the tray.
  - Fix: the lookup opens its own connection each time, with 2 s to connect and 3 s to read.
  - Evidence: a test with a server that accepts and never answers, and a Postgres test with a slow read (CI runs that one).
- Finding (Orion): Orion's look preferred the topic's hash, and Juniper's view used the daydream read. They come from one read today, but nothing held them together.
  - Fix: one function, `_daydream_painting`, picks the painting for both.
  - Evidence: a test with two different hashes; it fails when the view goes back to the old source.
- Finding (Orion): only a text search covered the live message path.
  - Fix: the browser check now pushes a live frame and sees the picture draw.
  - Evidence: `orion_message_tray_browser.py`, which CI runs on every pull request (`schedule-browser-smoke.yml`).
- Finding (Orion): the chat said "picture no longer on disk" for every failure, including a database error.
  - Fix: it now says "the picture did not load".
  - Evidence: the browser check answers 503 for a picture and pins the exact words.

## Restart required

orion-hub only, after merge, with Juniper's yes. No migration.

```bash
ORION_DEPLOY_ASK="<services, what stops, how long>" scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a hung database can delay `/api/chat/messages` by a few seconds.
- Mitigation: connect and read both have limits, and any error returns the messages without pictures.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5725
