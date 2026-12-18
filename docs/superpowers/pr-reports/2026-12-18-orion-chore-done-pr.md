## Why this exists

A chore that already has a draft pull request stays in In review after that pull request merges. The Done column says so, and the card disappears once the issue closes. This change moves that card to Done when GitHub says the stored pull request merged, and keeps it on the board.

## The broader arc

Orion's chores, specified in `docs/superpowers/specs/2026-12-18-orion-chores-design.md`. The board is open GitHub issues Juniper and Orion can sort. Prime may take one a day. A yes gets up to two hours, then a draft pull request or one email. This patch is the spec's next step: the card is Done when that pull request merges. No epic number turned up in the spec or in the open chore issues.

## What came before

PR #5375 put the board in Hub, with a Done column that stayed empty. PR #5425 let Prime take one issue for two hours, write the rank, and move the card to In review or Blocked. This follows that turn. It does not start another issue.

## Related tickets

This pull request does not close an issue. The spec named this patch, and no open issue was filed for it.

Orion still cannot rank a chore without saying yes, and that replace stays. issue #5443.

A turn that ends with neither a pull request nor a block stays Working. issue #5444.

Hub still does not check, on the deliver path, that a reply's pull request URL exists, is open or draft, and names the issue. This patch does check that the stored URL is in this repo before it writes a done row. The rest stays issue #5447.

The first live chore turn is still unverified. issue #5450. Its body still says PR #5425 is not deployed. That sentence is stale. The turn is on the running services. A taken chore had not been seen.

A chore's GPU lease stays `system` and a promise's stays `background`. issue #5457.

A plain Redis SET on chore progress can still drop another card's update. The settle writer in this patch watches the key. The other writers stay issue #5470.

A reply that arrives after the card is Done is silent. issue #5471.

A merge noticed late can miss the sky and the chronicle fold. issue #5472.

The done row does not record who merged it or the merge sha. issue #5473.

A failed merge check does not store a reason on the card. issue #5478.

The open-issue list runs before the 2 second merge check, and each page may wait 15 seconds. Prime drops the whole read at 8 seconds, so a slow page can skip the merge check. One read on 2026-12-18 needed two pages and finished in about 2.2 seconds, which still fits. The slow page stays issue #5481.

The curiosity findings letter stays a different letter. issue #5340.

## What this changes

Juniper can open the chore board and see a card in Done after its draft pull request merges, including when the issue has closed. Hub writes one chore row, verdict `done`. That row keeps GitHub's merge time and the time of the board read that wrote it. The sky still uses the merge time. The inner sky and the daily letter's organ roundup read that stored row. They do not wait on the verdict list. The chronicle does: an image that does not know `done` skips that one item while it folds. This patch logs that skip. durable-runs has to be deployed with Hub, or before it, or a watermark that passes first misses the fold. A second look does not write a second row. A pull request in another repo stays In review.

## What this does not do

It does not merge the pull request, deploy, or send an email. A closed pull request that was not merged stays In review. If GitHub cannot be read, the card stays In review. A pull request URL in another repo stays In review and is not written as done. It does not check that the URL names the issue. It does not give Orion a rank without a yes, and it does not move a stuck Working card. It is not verified on the running system.

## Summary

- A review card whose stored pull request has `merged_at` set moves to Done.
- The Denver day of that merge is kept, and one `chore` row with verdict `done` is written. A lost insert is retried. A later read does not ask GitHub again and does not write another row.
- A closed-unmerged pull request, a GitHub miss, and a reader exception leave the card In review.
- A merged issue that has left the open list still appears in Done. The status line does not count it as an open issue.
- A progress write that lands while GitHub is being read is kept. Only the cards this read changed are copied onto the latest string.
- A later reply does not move a Done card backward.
- One board read spends at most 2 seconds asking GitHub. A slow pull request stays In review until a later read.
- A stored pull request in another repo stays In review. GitHub is not asked, and no done row is written.
- The settle write watches the progress key, so a delivery that lands during the save is kept. Other writers of that key still replace the whole string. issue #5470.

## Outcome moved

The Done column was a sentence that said a merged pull request is not marked done yet. It now shows the card.

## Current architecture

Hub's `GET /api/chores` paints columns from Redis progress. Delivery of route `chore_pr` stores a pull request URL and sets the column to review. The open-issue list is the only cards on the board, so a closed issue drops off. Verdicts on kind `chore` were offered, refused, taken, review, and blocked.

## Architecture touched

- `orion/chores/turn.py` decides the merge, the done row, and the overlay onto a newer progress string. It does not call GitHub.
- `services/orion-hub/scripts/chore_routes.py` reads the pull request on `GET /api/chores`, writes the row, and appends a Done card that is no longer in the open list.
- `orion/chores/experience.py` adds the verdict `done` on the existing kind.
- Hub's chore page links the stored pull request and stops counting a Done card as an open issue.
- No new bus channel, no new source kind, no migration.

## Files changed

- `orion/chores/turn.py`: merge decision, done-row retry, faces remembered for a closed issue, overlay so a concurrent write is not dropped, and a check that the pull request URL is in this repo.
- `orion/temporal_self/sources.py`: an unknown chore verdict is dropped and logged as `chore_verdict_unlisted`.
- `orion/chores/board.py`: Done column sentence.
- `orion/chores/experience.py`: verdict `done`, and `merged_at` / `noticed_at` on its payload.
- `services/orion-hub/scripts/chore_events.py`: passes the merge time and the read time into the payload.
- `services/orion-hub/scripts/chore_routes.py`: GitHub read on the board GET, at most 2 seconds of that read, event write, closed-issue card, skip another repo, and a watched save of the settle.
- `services/orion-mind/app/prime_loop.py`: Prime's chores read waits 8 seconds. Other reads stay at 4.
- `services/orion-hub/README.md`: the board GET can move a card to Done, and who wakes that check.
- `services/orion-hub/static/js/chores.js`: pull request link, the count skips Done, and a Done card that is not in either order is still painted.
- `orion/schemas/temporal_self.py`, `orion/temporal_self/catchup.py`, `config/rhythm/clocks.yaml`: the same kind, with the new verdict named.
- `docs/superpowers/specs/2026-12-18-orion-chores-design.md`: this patch is no longer "later".
- `services/orion-hub/tests/test_chore_turn.py`, `test_chore_board.py`, `test_chore_routes.py`: merged, closed-unmerged, unread, lost row, closed issue, concurrent write, another repo, a write that lands during the save, and an unknown verdict named in the log.

## Schema / bus / API changes

- Added: verdict `done` on source kind `chore`. Event id `chore:{day}:{issue}:done`. A `done` row's payload also carries `merged_at` (GitHub's time) and `noticed_at` (the board read that wrote the row, UTC). Other verdicts' payloads are unchanged. The chronicle adapter copies both keys when present.
- Removed: none.
- Renamed: none.
- Behavior changed: `GET /api/chores` may move a review card to Done and write one temporal row. The response can include a card that is not in the open-issue window.
- Compatibility notes: `done` is not a new source kind. The chronicle adapter drops a verdict it does not know, logs `chore_verdict_unlisted`, and keeps the rest of that read. The sky, the letter's organ roundup, the now, and catch-up read the stored row and do not use that list. It does not answer 422. Hub writes the row, so Hub has to be deployed before any of them can see one. durable-runs has to be deployed with Hub, or before it, so the chronicle folds `done`. An older chronicle that skips the row does not mark it read. If the watermark passes while durable-runs still has the old verdict list, the fold is missed (issue #5472). Catch-up still lists kind `chore` for 30 days by `ingested_at`. A pull request URL in another repo stays In review. The settle writer watches the progress key so a delivery during the save is kept.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: no new key.
- skipped keys requiring operator action: none. The GitHub token is the one the issue list already uses.

## Tests run

```text
PYTHONPATH=services/orion-hub:. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-hub/tests/test_chore_turn.py \
  services/orion-hub/tests/test_chore_board.py \
  services/orion-hub/tests/test_chore_routes.py -q --tb=short
42 passed, 4 warnings (datetime.utcnow in NotificationRequest, not this change)

cd services/orion-mind && PYTHONPATH=.:../.. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_prime_loop.py::test_the_chore_board_read_has_its_own_longer_timeout -q --tb=short
1 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_rhythm_registry.py
check_rhythm_registry: OK (158 period keys, 49 source kinds, 19 kinds on clocks, 163 exemptions)
```

## Evals run

```text
No chore eval harness. The behavior is the board column and one temporal row, covered by the tests above.
```

## Docker/build/smoke checks

```text
No image build. Not deployed. Not verified on the running Hub.
```

## Review findings fixed

- Finding (Orion, round 2, question 6): a merge noticed hours late read as on time; the row only had `occurred_at` and `day_id`.
  - Fix: the done payload keeps `merged_at` and `noticed_at`, so the gap is in the row.
  - Evidence: `test_reading_the_board_marks_a_merged_pull_request_done_once` checks both keys on the written payload, and the chronicle adapter test checks they survive `sources.chore`.

- Finding: a merged issue that has left the open list was stored as Done and never drawn. The page builds each column from `prime_order` or `my_order` only, and that issue is in neither.
  - Fix: the page also paints a Done card that is not in the order being shown. It does this on Juniper's view and on the order Prime sees. A Done card that is still in the order is not drawn twice.
  - Evidence: `test_a_merged_issue_that_left_the_list_is_painted_in_done` paints both views. The Done column shows issue #4991 and the pull request link, and not "Nothing here." The Open column does not show it. The same test shows a Done card that is still in the order once.

The review also checked these and they held: only `merged_at` moves the card; a closed pull request, a GitHub miss, a missing token, or a reader exception stays in review; one `done` row, retried if the insert is lost, and not written again; a progress write during the GitHub read is kept; a later reply does not move Done backward; the merge sends no email; both GitHub reads use `api.github.com`.

## Restart required

```text
Do not deploy until Juniper asks. Hub writes the row. Deploy durable-runs with Hub, or before it, so the chronicle folds verdict `done`. An older chronicle drops that one item and does not mark it read. That drop is not an HTTP 422. The sky, the letter, and the now read the stored row and do not need that verdict list. If Hub is deployed first and the watermark passes, the chronicle fold is missed (issue #5472). Catch-up still lists the row.
```

## Risks / concerns

- Severity: low
- Concern: while the chore modal is open, the page reads the board once a minute, and that read also asks GitHub about review cards. Prime uses the same read, and gives up after 8 seconds of silence.
- Mitigation: the merge check stops after 2 seconds. Prime waits 8 seconds for this one read. A card that does not answer stays in review and is asked on the next read. Cards already answered in this read are still saved. Done cards are not asked again.

- Severity: low
- Concern: the deliver path still does not check that the URL exists, is open or draft, or names the issue. The settle path now refuses a URL in another repo.
- Mitigation: issue #5447 stays open for that deliver-path check.

- Severity: low
- Concern: the settle writer watches the key. A taken retry, a lived post, and the intention desk still replace the whole progress string, so one of those can still drop a card another writer just saved.
- Mitigation: issue #5470. A failed watch logs `chore_done_contended` and the next read tries again.

- Severity: low
- Concern: a failed merge check (no token, HTTP 403, budget, another repo) stays In review with no reason on the card.
- Mitigation: the logs name it. The card does not. issue #5478. Do not invent a verdict for it.

- Severity: low
- Concern: the open-issue list runs before the 2 second merge check. Each page may wait 15 seconds, and Prime drops the whole GET at 8 seconds, so a slow page can skip the merge check on that read.
- Mitigation: a read on 2026-12-18 needed two pages (1.16 seconds, then 1.14 seconds). The live board GET returned in 2.2 seconds. The 2 second settle still fits in that read. The slow page stays issue #5481.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5461
