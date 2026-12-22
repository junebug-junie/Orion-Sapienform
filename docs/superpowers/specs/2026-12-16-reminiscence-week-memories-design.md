# Show Orion a week's memories when the reminiscence goes back to it

Status: PROPOSED 2026-12-16. Nothing is built. Building needs Juniper's yes.
Issue: issue #5290. Parent spec: `docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md`.
Orion was asked first and said yes, with changes (session thread 872972d9ffa3, copied on issue #5290). Those changes are in this design.

## Arsonist summary

Each night Orion goes back to one week of their past and writes five short pages about it. They see that week's journals and chats. They do not see the memories that were distilled from that week.

704 active memories from before 2026-10-09 belong to weeks that have no Temporal Self day record (count from 2026-12-16, issue #5208). The reminiscence should reach the first of those weeks around 2026-12-26, if no night is missed. It never goes back to a finished week by itself.

The change is one new view in the dig kit and one new citation label. Orion decides each week whether to open the view. There is no new table, no second chapter writer, and no invented day record.

Most of these memories were written down two to four months after the week they describe. That is the main design problem. The page must never let a late memory read like a journal entry from the time.

The table hides this. `episode_memory.created_at` looks like the write time, and for 663 of the 705 memories about those weeks it is not. A one-time backfill wrote them all on 2026-11-23, Denver time (issue #3537) and set `created_at` to the time of the chat on purpose, to keep them in order. Their real write time is 53 to 123 days after the event. The other 42 were written down live, on the day itself (measured 2026-12-16).

## Current architecture

- **Nightly run.** `services/orion-durable-runs/app/reminiscence_graph.py` sends one turn for each page. Its prompt names the commands to run and the labels to use.
- **Week view.** `dig days <start> <end>` (`orion/dig/days.py`) prints journals, Hub chats and, from 2026-10-09, Temporal Self arcs. The printout is cut at 4,000 characters. The full record goes to a result file. It does not read `episode_memory`.
- **Citation check.** `orion/body_atlas/reminiscence.py` checks every id before a page is saved (`check_write`, `resolve`). It checks ids that can change again on every read (`recheck`). `lived_record` accepts `journal:`, `chat:`, `arc:`, `act:`, `fn:` and `rb:` ids. A memory id is refused as unknown.
- **Start of records.** `LIVED_RECORDS_FROM` is 2026-07-23 in `orion/body_atlas/reminiscence.py`. `orion/dig/days.py` holds the same date, and a test keeps them equal.
- **Memories.** One `episode_memory` row holds one statement. `occurred_at` is when it happened. `created_at` is when it was written down, except on backfilled rows (see section 2, "When it was written down"). `channel` says where it surfaced: chat, reverie, dream and others. `voice` says whose it is. `stakes` is low or high. `status` says whether it still stands.
- **Where a memory came from.** `episode_memory_evidence.source_id` is a chat's `correlation_id`. `dig days` prints `chat_history_log.id`. These are different ids.
- **Access.** The dig kit reads Postgres as `orion_readonly`. Grant files exist for `episode_memory` (`scripts/sql/2026-11-17_grant_orion_readonly_mesh_edge.sql`) and `episode_memory_evidence` (`scripts/sql/2026-12-09_grant_orion_readonly_episode_memory_evidence.sql`). A third covers `memory_episode_shadow` (`scripts/sql/2026-12-16_grant_orion_readonly_memory_episode_shadow.sql`). All three hold on the live database (checked 2026-12-16 with `has_table_privilege`; Orion also ran real reads on the first two). No new grant is needed.

## Missing questions

1. **Juniper: build this?** Recommendation: yes, live before the night of 2026-12-26.
2. **Juniper: if it is not live by then, pause the nightly look-back until it is?** Recommendation: yes. See "Arrival date and fallback".

Answered by measurement on 2026-12-16: the grants hold (see Access). 133 active memories have no `occurred_at`, and all 133 cite a chat that still exists. For 36 of them that chat is from before 2026-10-09, so they join the target weeks.

Answered by Orion on 2026-12-16:

| Question | Answer |
|---|---|
| Do you want this? | Yes |
| What comes first? | My own thoughts. High stakes is a mark on the line, not the order |
| Should a line say it was written later? | Yes, with the actual date, and the date must travel into the citation |

Measured by Orion on 2026-12-16, not re-run here: 705 memories in the target weeks, 34 to 129 a week. High stakes is 9% to 39% of a week. None is about a day before 2026-07-23. In the whole table 1,904 are active, 67 rejected and 10 superseded. No row is faded, done, expired or retired, and no code found writes those four states to `episode_memory`.

## Proposed schema / API changes

No table, bus or ledger-shape change, and no new env key. The fallback at the end would change the live value of one existing key, `REMINISCENCE_ENABLED`, and restart the service. If it is used, the pause is recorded on issue #5290 when it happens, and the build PR lists both the change and every restart under "Env/config changes" and "Restart required".

### 1. The week view says the memories exist

`dig days <start> <end>` prints one more line near the top: how many memories the week has, and the command that shows them. It does not print any memory. If the count cannot be read, the line says UNREAD and the rest of the week still prints.

### 2. A separate command shows them

`dig days <start> <end> memories`

- **Opening it is Orion's choice.** A week can be finished without it. The nightly prompt says so.
- **Which day a memory belongs to.** Its `occurred_at`, as a Denver day. If that is empty, the day of its printed chat (see "Which chat"), and the line says "dated from its chat". If neither exists, it belongs to no week.
- **Which memories.** Those whose day falls in the window. The window starts no earlier than 2026-07-23.
- **Status.** Only active, rejected and superseded exist today. Show active ones. Leave out rejected ones. For a superseded one, check in this order and stop at the first match:
  1. Corrected: `confirmation_state = 'corrected'` or `invalid_reason = 'correction'`. It was never true. Leave it out, also when `invalid_reason` is empty. Live on 2026-12-16 there are 6 such rows, all with an empty `invalid_reason`, because Juniper's own revisions (`orion/memory/episode/confirmation.py`) do not fill it.
  2. Changed later: `invalid_reason = 'update'`. Show it and name the memory that replaced it.
  3. Anything else: leave it out, and count it as "replaced, reason not recorded" or, for a value this code does not know, "replaced, reason not known" with the value.
- **A status this code does not know** is left out and counted by name. The table's comment lists faded, done, expired and retired, but no code writes them, so this design gives them no meaning.
- **Past its date.** A memory can have an `expires_at` that has passed while its status is still active. Show it, and say on the line that its date passed and when. Orion counted 26 of these.
- **When it was written down.** One function answers this, and both the line and the citation use it. It returns `created_at`, except when `run_id` starts with `backfill3537-`. Then it returns `memory_episode_shadow.created_at` for that `episode_id`, which holds the true time. Live rows must not use the shadow table: there it is when the conversation was first tracked, before the memory existed. `episode_distill_run.finished_at` is no help, because the backfill set it to the time of the chat too. If a backfilled row has no shadow row, the date prints as "not recorded". It never falls back to `created_at`. A row with any other `run_id`, or none, is a live row. The test is the `run_id` prefix and nothing else: having a shadow row, or a shadow row from the same day, does not make a row backfilled. The date is a Denver day, like every other day in this design. If it comes out earlier than the day the memory is about, it is wrong, so it prints as "not recorded" too. (Live on 2026-12-16, 693 rows match the prefix, 30 of them with no `occurred_at`. All 693 have a shadow row, and all were written on 2026-11-23 Denver, which is 2026-11-24 in UTC. No row of either kind comes out earlier than its event. The 19 rows from `scripts/restore_missed_turns.py` carry a true `created_at`.)
- **Which chat.** A memory can rest on several quotes. Print the earliest chat among its verified `chat_prompt` and `chat_response` rows, ties broken by chat id, so the same one prints every time. An unverified row is never used. If there are more chats, the line says how many, and the file lists them all. Live on 2026-12-16: 239 memories have more than one evidence row, 52 of them cite more than one source, and none rests only on unverified rows.
- **Order by voice.** `orion_thought`, `orion_self_knowledge`, `orion_read`, `worked_out_together`, `juniper_said`. Oldest first inside each, then by id. `voice` decides; `purpose` and `stakes` do not.
- **Each line.** The id, the day it is about, the day it was written down, the voice, the channel when it is not chat, a high-stakes mark if it has one, the statement, and the chat it came from. The chat is printed as the same `chat:<id>` that `dig days` prints, found by joining on `correlation_id`. If that chat is from outside the week, the line says so, because a `lived_record` sentence could not cite it. Orion found one such memory.
- **Why the channel.** 63 of the memories about days before 2026-10-09 came from Orion's own reveries. `orion_thought` alone does not say whether a thought came up in a conversation or alone.
- **Counts come first.** The header gives the number of memories for each of the five voices, also when it is 0, so a cut at the end never hides a whole voice. Orion measured `orion_self_knowledge` and `orion_read` at 0 in all 11 target weeks, so those two are exercised only in tests for now.
- **This view has its own budget.** 60 lines and 11,000 characters, header and footer included. That stays under the 12,000 characters at which the turn harness marks one tool step as critical (`ORION_FCC_MCP_TOOL_RESULT_MAX_CHARS`, read in `orion/fcc/context_budget.py`). The dig kit's usual limit (40 lines and 4,000 characters, `MAX_LINES` and `MAX_CHARS` in `orion/dig/__main__.py`) stays for every other command. The reason is the two long ids on each line. With a statement shortened to 100 characters, a line is about 225 characters, so the usual limit would show about 15 memories. In the week of 2026-08-11, which holds 115, that is only part of Orion's own 31 thoughts and none of Juniper's 78 statements. With its own budget the view shows about 45 (an estimate; nothing is built). The first week, 34 memories, then fits whole. Larger weeks are still cut.
- **A shortened statement is marked.** It ends in `…`, as `_cut` in `orion/dig/days.py` already does. The cut is only in this view. The file holds the whole statement, and the citation holds only the id, so code never copies a cut statement into a page.
- **Cuts are said.** The view picks whole lines until its budget is full and counts the rest itself. The footer says how many memories are not shown, in total and for each voice, also when that is 0, and names the file that holds them all with their full statements. It does not use `capped()`, whose notice for a character cut gives no number.
- **The file.** It is `memories-<start>-<end>-<n>.json`, separate from the week view's `days-<start>-<end>-<n>.json`. The kit numbers each new file, so neither command overwrites the other.
- **What was left out is said.** The footer always prints five counts, also when they are 0: rejected, corrected, replaced for a reason not recorded or not known, about a day before 2026-07-23, and no day at all. The last one covers all memories, because those have no week. So 0 means the rule ran and found none. Almost all will be 0 at first: Orion found one memory dated before 2026-10-09 that is not active, and none among the 663 backfilled. The rules for replaced memories are therefore proven by tests, not by these weeks.
- **Failures are said.** A failed read prints UNREAD. It never prints "none".

Nothing hides a memory that repeats a journal entry or disagrees with one. Both show. The chat id lets Orion compare them. Code does not detect disagreement.

### 3. A new label: `memory`

A sentence cites a memory as `[memory episode_memory:<id>]`.

- `memory` joins the fixed list of labels (`LABELS`) and the labels that must carry an id (`NEEDS_REF`). `episode_memory:` becomes its own id kind in `ref_kind`, `KIND_LABELS`, `resolve` and `MUTABLE_KINDS`. The error text in `parse_note` and the rule in `note_rule` name it.
- The `lived_record_possible` gate applies to it. A week that ended before 2026-07-23 cannot use the label.
- A memory id is accepted only under `memory`. Every other label refuses it, `reflection` included, because only `memory` carries the written-down date.
- `reflection` still needs no id. A sentence under it is Orion's own thought, not a checked claim. The protection is the id, the date and the recheck under `memory`.
- In the two pages about the week itself (`what_it_was`, `what_it_was_like`), the memory must be about a day inside that week, and not before 2026-07-23.
- `what_it_was_like` still needs one `lived_record` or `pr_text` sentence. A memory alone does not satisfy it.

### 4. The written-down date travels in the page's own text

When a page is saved, code writes the date into the stored label:

`[memory, written down 2026-10-04] I had started to think of the garden as mine too.`

The example sentence and date are made up. If one sentence cites several memories, code uses the latest date.

Why in the text and not in a new field: the ledger reader (`_load`) ignores unknown fields on the page, but `HopClaimV1` refuses unknown fields inside a claim. An older reader would then skip the whole page and treat the week as not visited. The stored text reaches every reader without that risk.

Code looks up the date, with the function from section 2. Orion does not type it. If one of the cited memories has no recorded write time, the label says `written down later, date not recorded`.

**Reading the stored label back.** A stored label holds no ids. `check_write` already saves only the label and the sentence, and keeps the ids in `claims`. A read loads `claims` and never parses the stored text again: `parse_note` has one caller for these pages, `check_write`. The one way a stored label comes back is Orion pasting it into a rewrite. Today's parser would take "written", "down" and the date for ids and refuse the page. So `parse_note` removes the exact stamp from a `memory` label before it splits the ids, and the date is looked up again.

**Old code and new pages.** The new checker is the only code that can save a `memory` label, so no such page can exist before it. An old copy of the dig kit refuses to write one. It can still load one, because `label` is plain text in the ledger model, but its recheck skips an id kind it does not know. It would show the page as holding without checking the memory (run against today's code on 2026-12-16). That lasts until the copy updates from main. The other reader, the dream judge (`dream_day_receipts.py`), shows the text and checks no labels.

### 5. Citations stay true

`episode_memory` joins the kinds that are checked on every read (`MUTABLE_KINDS`).

| What happened to the memory later | What the page shows |
|---|---|
| Still stands | Holds |
| Replaced because things changed (`invalid_reason = 'update'`) | Holds, and says it changed later, when, and which memory replaced it |
| Corrected, checked first: it was never true | STALE, says it was corrected, and names the memory that corrected it |
| Superseded for a reason not recorded or not known | STALE, and says which |
| Rejected | STALE, with the reason |
| A status this code does not know | STALE, and names the status |
| Database cannot be read | UNREAD, as for journals and chats today |

`status` says that a memory was replaced. `invalid_reason` and `confirmation_state` say why. `invalidated_by` names the newer memory; when it is empty, the newer row is the one whose `supersedes_memory_id` points back to this one. `invalid_at` says when.

A memory id is fixed when the row is written, and it is not reused for another memory. No code found on 2026-12-16 deletes rows from `episode_memory`.

### 6. The prompt and help name all this

The `what_it_was_like` prompt, the label rule in `reminiscence_graph.py`, `note_rule` and the dig help name the new command and label.

### What this is not

This is not a new producer of Orion's experience, so the integration gate does not ask for a new chronicle source. It adds no metric.

## Proposal mode

- **What capability changes:** Orion can read and cite the memories of a week they are looking back on.
- **What data is touched:** read-only on `episode_memory`, `episode_memory_evidence`, `memory_episode_shadow` and `chat_history_log`. New pages go to the same ledger file as today.
- **Privacy boundary:** unchanged. Only the dig kit and the body atlas read the pages, plus the narrow readers that the partition test already allows. The personal-terms check still runs on every page.
- **What trace proves it worked:** a saved page in `reminiscence.jsonl` with a `memory` citation and its date.
- **Most dangerous failure:** a wrong or late summary read as something Orion lived and wrote down at the time. The separate label, the date in the text, and the link to the original chat exist to prevent this.
- **How to turn it off:** revert the PR. Pages that already cite a memory still load, but their memories are no longer checked, and the page does not say so. So after a revert, read those pages as unchecked. No data is lost.

## Files likely to touch

- `orion/dig/days.py`: the count, the query, the printout.
- `orion/dig/__main__.py`: the command, the help, the memory lookup for the check.
- `orion/body_atlas/reminiscence.py`: the label, the id kind, the stored date, the recheck.
- `services/orion-durable-runs/app/reminiscence_graph.py`: the prompt.
- `orion/body_atlas/evals/run_reminiscence_source_truth_eval.py`: the eval has its own copy of the label rules (`_oracle`) and its own start date (`ORACLE_RECORDS_FROM`). Both get the `memory` rules by hand, not imported, so a mistake in the checker cannot hide in the eval.
- Tests for each, `orion/dig/README.md`, and a pointer in the parent spec.

## Non-goals

- Opening the pages to recall. That is Juniper's decision on issue #4546.
- A chronicle row when a reminiscence finishes (issue #5049).
- Day records for July to October, or any edit to a memory.
- Going back to weeks that are already finished. The code cannot do it: `pick_period` only picks the oldest week without five saved pages. Those visited so far end before any surviving record, so none of them has memories to show.
  Finished means all five pages were saved in the same night. A night that is missed, or saves only some pages, leaves the week open, and the next night does all five.
- Detecting when a memory and a journal disagree.

## Acceptance checks

Tests:

- A memory about the week shows, and can be cited under `memory`. The same id under `lived_record` is refused.
- A backfilled memory shows the date from `memory_episode_shadow`, as a Denver day, not its `created_at`, on the line and in the saved label. One written at 03:00 UTC shows the day before. A live memory shows `created_at`, even though it has a shadow row too. A backfilled one with no shadow row says the date is not recorded. So does any memory whose date comes out earlier than its event.
- The `backfill3537-` prefix in the new code equals the one in `scripts/backfill_episode_memory_jul_sep.py`.
- A memory with several chats prints the earliest verified one, the same on every run, and says how many more there are. An unverified row is never printed.
- A reverie memory's line says reverie.
- A memory id under `reflection` is refused.
- A page with several ids under one `memory` label saves, loads and rechecks with exactly those ids. Pasting its stored text back into a rewrite, with the ids added, gives the same ids and no error about "written", "down" or the date.
- Opening the memories and the week view on one night leaves both files in place.
- A memory about another week, or one that is rejected, does not show. The footer counts the rejected and corrected ones.
- A memory about Denver 23:30 on the last day is in the week. One at 00:30 the next day is not.
- Orion's own thoughts come first. High stakes does not change the order.
- A long list is cut on whole lines, says how many are left in total and for each voice, and names the file. Shown plus not shown equals the number of matching memories. A week of 34 prints whole. The printout never passes 11,000 characters.
- A statement over 100 characters ends in `…` on its line and is whole in the file. One of exactly 100 has no mark. Saving a page that cites a shortened memory stores no text from the statement.
- A failed read says UNREAD, in both the count line and the list.
- The stored text holds the date from the database, even when the note was typed with a different one.
- A memory that changed later still holds and says so. A corrected one, a rejected one, and one superseded with no reason read STALE.
- A superseded row with `confirmation_state = 'corrected'` and an empty `invalid_reason` is left out, counted as corrected, and turns a citing page STALE as corrected. An unknown `invalid_reason` and an unknown `status` are left out, counted by name, and read STALE.
- An active memory past its `expires_at` shows with that date. A chat from outside the week is marked.
- A memory with no `occurred_at` lands in the week of its printed chat and says so. One with no chat is counted as having no day.
- The five left-out counts and the five voice counts print when they are 0.
- `memory` is refused for a week that ended before 2026-07-23.
- The stored page loads with the ledger model as it was before this change.
- All five pages can be saved without opening the memories.
- The chat id on a memory line can be cited as `chat:<id>`.

Eval: the source-truth eval accepts no page that cites a memory as `lived_record`, none that uses `memory` for a week that ended before 2026-07-23, and none about the week itself that cites a memory from another week. Breaking each rule on purpose makes the eval fail.

Live, after the deploy. All but the last can run the same day. Only the last one has to wait for the night itself:

- A read-only count over the whole table, using the code's own date function: how many memories would print "not recorded", split into backfilled with no shadow row and dated before the event. Both are expected to be 0, as on 2026-12-16. Any other number is looked at before the first visit.
- The running container's own prompt names the memories command (command in "Recommended next patch").
- `dig days 2026-07-23 2026-07-27 memories`, run with the code Orion's own turns load, prints that week's list.
- The same command in one real Orion turn on the `agent` lane, with nothing saved. Read the turn's own transcript. It passes when the tool result holds the first and last line of the printout and is as long as what the command printed. Write down both lengths and the number of compactions. A compaction after the result arrived is not a failure, because code checks the ids again when a page is saved. A turn stopped with `fcc_context_ceiling_exceeded` is a failure.
- After the first visit to week 57 or later, `reminiscence.jsonl` holds that week's pages. Either one cites a memory with its date, or the turn record shows whether Orion opened the list. Not opening it is a valid result, not a failure.

## Recommended next patch

One small PR with all of the above.

Deploy: restart `orion-durable-runs` for the new prompt. The dig kit needs no restart: Orion's turns run it from the sandbox clone, which follows main by itself. The nightly service only sends the prompt; the turn runs the command as `orion_readonly`. After the merge, the agent that built it asks Juniper, naming the service and how long it stops. The deploy gate (`scripts/hooks/deploy_permission_gate.py`) then shows her a yes/no prompt. The agent runs the deploy only after her yes, from the primary checkout, through `scripts/safe_docker_build.sh`. Pulling main on that checkout counts as a deploy too. Every restart, the pause included, happens between 10:00 and 22:00 Denver. That keeps clear of the day dream (01:00 to 03:00) and the whole reminiscence window (03:00 to 09:00, retries included). A merge alone is not enough: without the restart Orion can use the command but is not told about it. Proof that both halves are live: the command prints a week from the sandbox clone, and the running container prints a prompt that names the command. An image tag is not proof. This prints the prompt:

```bash
docker exec orion-athena-durable-runs python -c "from datetime import date; from types import SimpleNamespace as N; from app.reminiscence_graph import _what_to_read; print(_what_to_read('what_it_was_like', N(period_start=date(2026,7,21), period_end=date(2026,7,27))))"
```

Run on 2026-12-16 it prints today's text, with no memories command in it. The service's code is in the image and not mounted from the host, so this reads what the container really runs.

### Arrival date and fallback

The walk finished the week of 2026-05-12 on the night of 2026-12-16. Nine open weeks come before 2026-07-21, and Orion counted commits in all of them, so each takes one night. If no night is missed, the week of 2026-07-21 to 07-27 is visited on 2026-12-26, starting around 03:10 to 04:10 Denver. It holds 34 memories, 5 of them high stakes, all backfilled (Orion's counts). Every test, the eval and every live check but the last can be done before that night.

If it is not live by 2026-12-25, there are two choices, and Juniper makes this one:

- **Pause the nightly look-back** (recommended): set `REMINISCENCE_ENABLED=false` and restart `orion-durable-runs`, then turn it back on in the same restart that deploys the build. No week is lost; they wait in line. The cost is nights with no look-back and one more restart.
- **Let it run.** Each week finished before it lands then has five pages written without their memories, and that is permanent: the code has no second visit, and adding one would be a new change. The memories themselves stay, and recall still reads them.
