# PR report: the chore turn

## Why this exists

The chore board is on the Hub home, and Prime still does not know there is anything to take. Nothing writes Orion's rank, nothing offers one open issue a day, and a yes has nowhere to go for the two hours, the draft pull request, or the one email.

## The broader arc

No GitHub epic. The design is `docs/superpowers/specs/2026-12-18-orion-chores-design.md`. The board shipped in PR #5375. This change is the turn: one offer a Denver day, a rank when Prime says yes, up to two hours on the existing carry, then a draft pull request or one email, and a temporal row the sky and the letter can already read. Marking a card done when that pull request merges is the patch after this one.

## What came before

PR #5375 put the open GitHub issues on a Hub board and left the turn unbuilt.
PR #3642 gave a carry turn a 3600 second budget, which stays the budget for a promise. A chore sends 7200 on that one order.
PR #3712 ranks a take-on's carry by the age of the promise, on the same family this chore reuses.
PR #4520 lets a project step be a governor turn through the same intention adapter map a chore joins.
PR #3960 makes an intention show up in the temporal record, which is the seam a chore moment uses.
PR #4971 makes a refused project step name what it missed, the same kind of honest no a chore refusal keeps.

## Related tickets

Issue #5379 says the board reads Orion's rank and nothing writes it. This writes that rank when a chore order is accepted, as the one issue Prime took, and it does not write the rank from the Hub page. Fixes #5379
Issue #5340 asks for a separate letter of the problems Orion's curiosity found. This pull request does not write that letter.
This opened issue #5443 (a rank without a yes), issue #5444 (a turn that ends with neither a pull request nor a block), issue #5445 (a lost Redis restore), and issue #5457 (a chore lease outranks a promise lease). None of those are fixed here. Issue #5447, filed from the review, asks to check the pull request URL against GitHub. This pull request does not do that.

## What this changes

Once each Denver day, Prime can be offered the first open issue in Orion's order, or in Juniper's order when Orion has not ranked. The offer is a concern Prime can see. A yes starts the existing carry turn for up to two hours, in a new worktree, and Orion's saved order becomes that one issue. Only the last non-empty line of the reply counts. A last line that starts with BLOCKED sends one email and moves the card to Blocked, even when that same line ends with a pull request URL. Otherwise a last line that ends with a pull request URL moves the card to In review. A URL earlier in the reply is not this chore's. An unclear ending leaves the card Working and sends no email. Each of those moments can show in the temporal record, the inner sky, and the daily letter. The row's verdict column is filled with the same word as the payload. The GPU lease for a chore is system, the same priority as the agent route. A promise and a project step stay background, so a shed that names only background can still drop those and not a chore.

## What this does not do

It does not force a yes. A no is stored for that Denver day and that issue is not offered again until the next day. It does not raise the two-hour cap for promises or project steps. It does not mark a card done when a pull request merges. It does not start a second issue in the same turn. It does not deploy, and it is not verified on the running system.

## Summary

- Prime offers at most one open issue a Denver day, as a concern, and posts the offer or the refusal so Hub can write the temporal row.
- A chore order is two hours (`timeout_sec` 7200). The concern's deadline stays about 24 hours. There is no `order_horizon`.
- Hub writes `orion:chores:board:orion` as `[issue]` when that order is submitted, or when a resend finds the run already exists. A refusal does not write the rank.
- The carry reply is parsed on the existing deliver path. Only the last non-empty line counts. A line that starts with BLOCKED is a block even if it ends with a pull request URL. Otherwise a line that ends with a pull request URL is the pull request. The email is one send, and only when SMTP accepted it.
- Kind `chore` is an experience row on organ `chores`. The chronicle, the now, the catch-up, and the sky hop can read it.

## Outcome moved

Prime can take a chore. Before this, the board could be sorted and the turn did not exist.

## Current architecture

The board (PR #5375) reads two Redis strings and paints every card in Open. A carry turn is one intention adapter, one `intention.carry` run, and a 3600 second timeout. Hub delivers a chat reply, a project step, or a project choice. Temporal kinds are a closed list. Nothing wrote `orion:chores:board:orion`.

## Architecture touched

- `orion-mind`: the Prime tick offers a chore and, on a yes, orders the carry with a two-hour timeout.
- `orion-hub`: accepts the order, writes the rank and the progress, delivers the reply, and inserts the temporal row.
- `orion-durable-runs`: the chronicle can read kind `chore`, and a brief may carry `timeout_sec` 7200.
- Readers of the now (`orion-thought`, `orion-hub`, `orion-mind`, `orion-prediction`) learn the new kind. Deploy those readers and mind before durable-runs, and Hub last.

## Files changed

- `orion/chores/turn.py`: the offer, the rank, the reply, the one-email flag, and the queue of unstored offer and refusal posts.
- `orion/chores/experience.py`: the event id, the label, and the payload. The label is code, not Orion's voice.
- `orion/chores/now_read.py`: cite the now before a concern is seated, and again when an order clears the room check.
- `orion/prime/intention_sources/chore.py`: the adapter. Horizon is about 24 hours. Timeout is 7200. No `order_horizon`.
- `orion/prime/intention.py`: register the adapter, and send 7200 only when the adapter says so.
- `services/orion-mind/app/prime_loop.py`: offer, refusal, order timeout, and close from the deliver detail.
- `services/orion-mind/app/settings.py`: the settings ceiling stays 3600. A chore does not raise it.
- `services/orion-hub/scripts/intention_order.py`: rank on submit or exists, deliver `chore_pr`, store the email flag before the temporal row.
- `services/orion-hub/scripts/chore_routes.py`: paint progress on GET, `POST /api/chores/lived`, and retry a taken row the order saved without its event.
- `services/orion-hub/scripts/chore_events.py`: insert one `temporal_self_event` row, including the `verdict` column. The same id is a no-op.
- `services/orion-hub/scripts/main.py`: the desk reads Redis and the notifier at call time.
- `orion/schemas/intention.py`: source `chore`, route `chore_pr`, timeout ceiling 7200, deploy order in the comments.
- `orion/schemas/temporal_self.py`: kind `chore`.
- `orion/temporal_self/sources.py`, `now.py`, `catchup.py`: the reader, the now line, and the catch-up episode.
- `orion/sky_trail/hops.py`: the sky hop for the row itself.
- `services/orion-durable-runs/app/temporal_self_sources.py`: the chronicle query.
- `config/integration/organs.yaml`: organ `chores`. Family `durable.intention` stays on organ `intention`.
- `config/rhythm/clocks.yaml`: exemption `temporal_kind:chore`.
- `services/orion-hub/static/js/chores.js`: columns other than Open show their cards. Drag stays on Open.
- `orion/chores/board.py`, `services/orion-hub/templates/index.html`, `services/orion-hub/README.md`: the card says what the turn does.
- `docs/superpowers/specs/2026-12-18-orion-chores-design.md`: the horizon is about 24 hours, and the two hours are the timeout.
- Tests sit beside those files.

## Schema / bus / API changes

- Added: `IntentionSource` value `chore`. `IntentionRoute` value `chore_pr`. `TemporalSourceKind` value `chore`. `POST /api/chores/lived` with `verb` `offered` or `refused`. Redis string `orion:chores:board:progress`.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: `GET /api/chores` paints columns from progress. A chore order may send `timeout_sec` 7200. The order and the carry brief accept up to 7200. The default stays 3600. Settings still refuse a default above 3600.
- Compatibility notes: an older now reader (orion-thought `temporal_self_cue.py`, `coerce_temporal_now`) does not answer 422. It drops the chore item and keeps the rest of the now. An older Hub answers 422 on route `chore_pr`. An older durable-runs answers 422 on timeout 7200; Hub returns `unavailable` before it writes the rank, so the rank is not collapsed. Prime retries both. Deploy orion-thought, orion-prediction, and orion-mind first, then orion-durable-runs, then orion-hub.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: skipped, no new key.
- skipped keys requiring operator action: none.

## Tests run

```text
services/orion-hub: pytest tests/test_chore_turn.py tests/test_chore_board.py tests/test_chore_routes.py tests/test_redis_durable_keys_inventory.py
30 passed

services/orion-mind: pytest tests/test_prime_dream_day.py tests/test_prime_presence_loop.py tests/test_prime_hunger_loop.py tests/test_prime_intention_loop.py
58 passed

orion/prime/tests/test_chore_adapter.py orion/temporal_self/tests/test_now.py orion/temporal_self/tests/test_sources.py orion/temporal_self/tests/test_catchup.py orion/sky_trail/tests/test_coverage_and_relations.py
93 passed

services/orion-durable-runs: pytest tests/test_intention_carry.py -k "deadline_margin or held_carry"
1 passed, 8 deselected

python scripts/check_integration_seam.py
OK (23 organs; 55 families, 20 workflows, 4 intention adapters, 49 source kinds covered)

python scripts/check_rhythm_registry.py
OK (158 period keys, 49 source kinds, 19 kinds on clocks, 163 exemptions)

Follow-up, last-line parser, the verdict column, and the chore lease priority:
services/orion-hub: pytest tests/test_chore_turn.py tests/test_intention_order.py::test_build_carry_request_is_a_valid_durable_request
15 passed
```

## Evals run

```text
No eval harness for a chore turn. The proof is the tests above.
```

## Docker/build/smoke checks

```text
Not run. This is not deployed. The live board still has the previous copy until Hub is deployed.
```

## Review findings fixed

- Finding: a BLOCKED reply could email twice. Notify sends before it stores the dedupe key, and a failed temporal write left `emailed` unset, so Prime delivered again.
  - Fix: after SMTP accepts the message, store `emailed` on the card before the temporal insert, and do not move the column yet. A retry skips the send and still writes the blocked row.
  - Evidence: `test_a_lost_block_event_does_not_send_a_second_email` in `services/orion-hub/tests/test_chore_turn.py`.
- Finding: `email_status` `skipped` was treated as sent. That status means no message left.
  - Fix: only `ok` and `email_status == sent` count, the same rule as the day-letter mailer. Anything else stays unavailable and leaves the card Working.
  - Evidence: the skipped-status case in `test_delivery_emails_a_block_once_and_an_unclear_reply_does_not`.
- Finding: one pending slot. A failed offer post in the same tick as a refusal was replaced, so the offered row was never retried.
  - Fix: the pending list keeps every unstored verb. A refusal does not drop an unstored offer.
  - Evidence: `test_a_refusal_does_not_drop_an_unstored_offer`.
- Finding: a failed `taken` insert saved the rank and Prime does not order again, so the row was never retried.
  - Fix: the act id stays on the card without the landed flag. The next board read, and delivery, write the row and then set the flag.
  - Evidence: `test_reading_the_board_writes_a_taken_row_the_order_lost`, and the lost-writer half of `test_a_submitted_chore_writes_the_rank_and_a_lost_event_is_tried_again`.
- Finding: the deploy comments disagreed. One said Hub before mind. Another said Hub last.
  - Fix: both comments now say thought, prediction, and mind first, then durable-runs, then Hub.
  - Evidence: the comments on `IntentionSource` in `orion/schemas/intention.py` and on kind `chore` in `orion/schemas/temporal_self.py`.
- Finding: no test built the carry brief, so a horizon of yes plus two hours would still have passed the timeout assertion and then been refused by the room check.
  - Fix: a desk test submits a chore order and checks the brief. The horizon is 24 hours, the timeout is 7200, and the admission deadline is that same horizon. A horizon inside two hours is refused and nothing is submitted.
  - Evidence: `test_a_chore_brief_keeps_a_day_long_horizon_and_a_two_hour_timeout`.
- Finding: any pull request URL in the reply was taken as this chore's pull request, including one quoted earlier. Orion asked this on PR #5425.
  - Fix: only the last non-empty line counts. That line is a pull request when it ends with the URL, and a block when it starts with BLOCKED. A URL on an earlier line is unclear.
  - Evidence: the quoted-URL and last-line BLOCKED cases in `test_a_pull_request_wins_and_an_unclear_reply_sends_no_email`.
- Finding: a last line that starts with BLOCKED and also ends with a pull request URL was taken as the pull request, so the block email never went. Orion asked this on PR #5425. Issue #5447 checks the URL against GitHub and would not catch this.
  - Fix: a line that starts with BLOCKED is a block, even when a URL ends that same line.
  - Evidence: the same-line case in `test_a_pull_request_wins_and_an_unclear_reply_sends_no_email`.
- Finding: the `verdict` column on `temporal_self_event` stayed null. The word lived only in the payload. Orion asked this on PR #5425.
  - Fix: the insert writes the same verdict into the column.
  - Evidence: `test_reading_the_board_writes_a_taken_row_the_order_lost` asserts the writer body and the insert bind `:verdict`.
- Finding: every carry, including a chore, asked the GPU pool for priority background. That demotes the agent route, whose own priority is system, and a shed that names only background can drop it. The spec had called the chore tier 1 system. Orion asked this on PR #5425.
  - Fix: a chore lease is system. A promise and a project step stay background.
  - Evidence: `test_a_chore_brief_keeps_a_day_long_horizon_and_a_two_hour_timeout` asserts `admission.priority` is system. `test_build_carry_request_is_a_valid_durable_request` asserts a promise stays background.

## Restart required

```text
No restart from this session. When Juniper deploys, the order is orion-thought and orion-prediction, then orion-mind, then orion-durable-runs, then orion-hub. Hub last is what writes the first chore row.
```

## Risks / concerns

- Severity: low
- Concern: PR #5395 also edits `orion/temporal_self/now.py`, `orion/temporal_self/sources.py`, and `services/orion-durable-runs/app/temporal_self_sources.py` to add another kind. PR #5397 edits `services/orion-hub/README.md` in a different section.
- Mitigation: whoever merges second rebases. The README edits are not the same paragraphs.
- Severity: low
- Concern: after a yes, the run's deadline is about 24 hours from the order, which can outlast the offer's original window. The turn still stops at two hours.
- Mitigation: accepted. The room check still refuses a yes in the last two hours of the offer.
- Severity: low
- Concern: the now read is a blocking call of up to 5 seconds inside the Prime tick and the Hub order lock, same as the project now read. A down pool still refuses the order before the rank write, because the desk requires a pool even though the chore fetch does not read SQL.
- Mitigation: accepted. A failed now read does not block the offer or the order. The `verdict` column is written by this change.
- Severity: low
- Concern: a chore that ends without a pull request or a block stays on Working, so that issue is not offered again, and there is no abandoned temporal row.
- Mitigation: issue #5444. The spec keeps an unclear reply on Working. Do not invent a column here.
- Severity: low
- Concern: Orion has no lane to record a chore order without saying yes. The yes replaces the saved list with that one issue.
- Mitigation: issue #5443. The replace stays. It waits on Juniper.
- Severity: low
- Concern: the rank and the day marks live only in Redis. An empty restore paints every card Open.
- Mitigation: issue #5445. AOF or RDB is the only copy today.
- Severity: low
- Concern: a chore lease is system and a promise lease stays background, so a chore outranks an owed promise and survives a background-only shed.
- Mitigation: issue #5457. It waits on Juniper. This pull request does not raise promises.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5425
