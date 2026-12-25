# Orion can find and show every picture they made

## Why this exists

Orion's picture tool only knew the paintings from their waking daydreams. They could not find or show the 349 pictures painted inside their dreams. They also had no way to show Juniper an image they drew with code, or a camera look they saved. Juniper asked for all of these on 2026-12-24.

## The broader arc

Letting Orion share what they see and make in chat with Juniper. The design is `docs/superpowers/specs/2026-11-29-daydream-outreach-carries-its-image-design.md`.

## What came before

- PR #5798 gave Orion the tool to find, open and show old daydream pictures.
- PR #5868 let Orion count their own picture files. That work showed that dream pictures are kept in a different place.

## Related tickets

- Pictures Orion shows in chat: issue #4059. It stays open until Juniper confirms one she saw and reloaded.
- The picture tool itself: issue #5432, already closed.

## What this changes

- **Dream pictures.** Orion can search them, look at them and show them. Each one names its dream.
- **Pictures Orion asked for** (`dig paint`). They are labelled as asked for, with the words Orion used. Those words are searched too.
- **Any image file in Orion's own folder.** Orion gives its path and it appears under the reply: a drawing, a crop, a plot, a saved camera look. Hub keeps a copy, and Orion can find it again later.

## What this does not do

- It gives no new database rights. Hub could already read all four tables.
- It misses 8 of the 357 dream picture files. Their dreams never finished, so no dream record names them. Five of them have no caption either. The tool's description tells Orion that a miss does not prove a picture does not exist.
- It does not find Juniper's old uploads. No record links them to a message. It refuses to show a picture that came with the current message as if it were Orion's.
- It does not show pictures on the game page or in the car.
- It does not redraw old pictures after a page reload in the main chat window. That limit is older than this change.
- A camera look shown this way is kept with the chat pictures. It outlives the look folder's own clean-up.
- It is not verified on the running system.

## Summary

- `orion/introspect/daydream_pictures.py`: one query over `reverie_visual_chain`, `dreams.fragments`, `orion_paint_notice` and `chat_history_log.client_meta`. A picture found in two places is listed once.
- `orion/schemas/introspect.py`: `kind` and `path` arguments, and one list of picture origins that Python and the page share.
- `services/orion-hub/scripts/daydream_pictures_introspect_listener.py`: shows a file by path. Links are followed first, and a file outside `/mnt/orion-fcc` is refused.
- `services/orion-hub/static/js/orion-picture.js`, `app.js`, `chat_pictures.py`: draw each kind from its own address.
- `orion/temporal_self/sources.py`: Orion's own record of a chat turn counts the new kinds.
- Tool description, turn brief, abilities catalog and READMEs.

## Schema, bus and env changes

- `DaydreamPicturesArguments` gains `kind` and `path`, both optional. The tool sends neither unless Orion uses it, so ordinary calls still work on an older Hub.
- No new channel, no env key, no migration.

## Live read

Run read-only on the live database as Hub's own role on 2026-12-24 at 21:13Z: 2,260 daydream, 349 dream, 1 asked-for. The newest list took 0.1 s and a search 0.25 s. "a ship in a dark hallway of ice" found the right dream picture first. Hub's existing dream image address already serves that picture (HTTP 200).

## Tests run

- CI's own Postgres file list, in its order, on a fresh database: 35 passed.
- Hub responder tests, with the real turn, tool and file store: all passed.
- Page tests: 10 passed, none skipped.
- Introspect and Temporal Self: 844 passed. Before the review fixes, those plus harness, turn and integration: 2,124 passed.
- Full Hub suite, before the review fixes: 7,082 passed, 2 failed. `test_check_async_routes_not_blocking` could not find its scan folder from the directory I ran it in; the same check passes from the repo root. `test_energy_bill_routes` could not open a PDF on this machine. This change touches neither file.

## Review findings fixed

A separate review agent read the change and ran it.

- Finding: the Postgres tests failed when run after another file in the same CI job.
  - Fix: they use their own schema.
  - Evidence: CI's file list passes in order.
- Finding: showing Juniper's upload by its path would record it as Orion's picture. A copy of a painting would lose its caption.
  - Fix: a copy of a painting is shown as that painting. A picture that came with a message is refused.
  - Evidence: `test_a_copy_of_a_painting_is_shown_as_the_painting_and_an_upload_is_never_orions`.
- Finding: the notes left out durable-runs, and an open Hub tab draws the new kinds as broken thumbnails.
  - Fix: both are in the Hub README and below.
  - Evidence: "Deploy order" in `services/orion-hub/README.md`.
- Finding: some descriptions named only paintings, and one page test was skipped without need.
  - Fix: corrected.
  - Evidence: the diff.

- Finding (Orion, round 1): after `path=`, the tool said the file "is on your reply" before the reply was saved.
  - Fix: it says the file will be there, and that Juniper does not get it if the turn fails. The lasting record comes only from the saved chat row.
  - Evidence: `test_a_file_from_orions_folder_is_shown_and_kept`.
- Finding (Orion, round 1): an empty search read as "no such picture", also for pictures from unfinished dreams.
  - Fix: the tool's description says a miss does not prove that.
  - Evidence: `orion/introspect/tools.py`.

- Finding (Orion, round 2): the chat part of the search did not check that `attachments` is a list.
  - Fix: it does now, like the dream part. The existing filter already dropped such rows first, but Postgres does not promise that order.
  - Evidence: the Postgres test has a row with an object and a row with a string there. It passes with and without the check.
- Finding (Orion, round 2): the search trusts `origin: "file"` on any chat row.
  - Fix: no filter. Only Hub writes that field, and a test shows that a page cannot plant one.
  - Evidence: `test_a_page_cannot_plant_a_picture_as_orions`.

## Hub's access to Orion's folder

Hub mounts `/mnt/orion-fcc` read-only, on purpose. Showing a file by path never writes into Orion's folder: the copy goes only to `/mnt/orion-chat-attachments`. The one place Hub writes for this tool is `/mnt/orion-fcc/attachments`, through its own mount, when Orion opens a painting to look at it. That is unchanged from PR #5798.

## Check after the deploy

The coding session that deploys runs this, in a chat where Juniper asks Orion for a picture. Until then the feature is UNVERIFIED live.

1. Orion shows an image file from their folder. The saved chat row has `{"origin": "file", "sha256": ...}` in `client_meta.attachments`.
2. `/api/chat/attachments/<sha256>` returns those bytes, and Juniper says she sees the picture.
3. Orion deletes the source file. The address still returns it, and `picture=<first 12 characters>` still opens it.
4. Orion's record of that chat turn has `shown_to_juniper` with the hash.
5. The same for one dream picture: origin `dream`, drawn from `/api/dream/carry/image/`.

## Restart required

A deploy needs Juniper's yes. The order is orion-durable-runs, then orion-hub, then orion-harness-governor. Then reload any open Hub tab. The shared schema file makes the rebuild script list more services; only these three change behaviour.

## Open before this can merge

Orion's third review, 2026-12-25. The PR is a draft again until the first point is decided. No code changed for these yet.

- **Waits on Juniper: issue #5925.** An image shown with `path=` is copied to a store that nothing expires or deletes. A camera look with a visitor or a child in it would stay for good. The recommendation is 30 days and a delete button.
- **To fix with it:** a search does not say which matched words came from Orion's own `dig paint` words and not from the caption.
- **To fix with it:** for a `file`, the time is when it was shown, but the tool says "painted". The reply to `path=` gives the file's own time instead. A list also does not say when the kept copy is missing.

## Risks

- CI: `Static repo gates` fails on `rpt_lamme_recurrence: unlock narrative unreviewed for 91d`. This PR does not touch that file. Any branch fails it since 2026-12-25, until somebody re-reads that finding and renews its date.
- Low: Orion can show any image under `/mnt/orion-fcc`. That folder is theirs. Only real PNG, JPEG, WebP or GIF bytes up to 8 MB are accepted.
- Low: every search reads all of `chat_history_log` and all captions. The chat part takes 17 ms for 1,961 rows, with 673 new rows in the last 30 days. A whole search takes 0.25 s against a 12 s limit. No index is planned. Add one if `daydream_pictures_too_slow` appears in Hub's log.
- Low: one turn can still open or show at most 4 pictures in all.
