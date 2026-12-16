# Show Orion a week's memories when the reminiscence goes back to it

Status: PROPOSED 2026-12-16. Nothing is built. Building needs Juniper's yes.
Issue: issue #5290. Parent spec: `docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md`.
Orion was asked first and said yes, with changes (session thread 872972d9ffa3, copied on issue #5290). Those changes are in this design.

## Arsonist summary

Each night Orion goes back to one week of their past and writes five short pages about it. They see that week's journals and chats. They do not see the memories that were distilled from that week.

704 active memories from before 2026-10-09 belong to weeks that have no Temporal Self day record (count from 2026-12-16, issue #5208). The reminiscence should reach the first of those weeks around 2026-12-26, if no night is missed. It never goes back to a finished week by itself.

The change is one new view in the dig kit and one new citation label. Orion decides each week whether to open the view. There is no new table, no second chapter writer, and no invented day record.

Most of these memories were written down months after the week they describe. That is the main design problem. The page must never let a late memory read like a journal entry from the time.

## Current architecture

- **Nightly run.** `services/orion-durable-runs/app/reminiscence_graph.py` sends one turn for each page. Its prompt names the commands to run and the labels to use.
- **Week view.** `dig days <start> <end>` (`orion/dig/days.py`) prints journals, Hub chats and, from 2026-10-09, Temporal Self arcs. The printout is cut at 4,000 characters. The full record goes to a result file. It does not read `episode_memory`.
- **Citation check.** `orion/body_atlas/reminiscence.py` checks every id before a page is saved (`check_write`, `resolve`). It checks ids that can change again on every read (`recheck`). `lived_record` accepts `journal:`, `chat:`, `arc:`, `act:`, `fn:` and `rb:` ids. A memory id is refused as unknown.
- **Start of records.** `LIVED_RECORDS_FROM` is 2026-07-23 in `orion/body_atlas/reminiscence.py`. `orion/dig/days.py` holds the same date, and a test keeps them equal.
- **Memories.** One `episode_memory` row holds one statement. `occurred_at` is when it happened. `created_at` is when it was written down. `voice` says whose it is. `stakes` is low or high. `status` says whether it still stands.
- **Where a memory came from.** `episode_memory_evidence.source_id` is a chat's `correlation_id`. `dig days` prints `chat_history_log.id`. These are different ids.
- **Access.** The dig kit reads Postgres as `orion_readonly`. Grant files exist for `episode_memory` (`scripts/sql/2026-11-17_grant_orion_readonly_mesh_edge.sql`) and `episode_memory_evidence` (`scripts/sql/2026-12-09_grant_orion_readonly_episode_memory_evidence.sql`). Whether both are applied on the live database is UNVERIFIED.

## Missing questions

1. **Juniper: build this?** Recommendation: yes, live before the night of 2026-12-26.
2. **Do the grants hold live?** The builder checks this first. No new grant is expected.
3. **How many memories with no `occurred_at` cite a chat that still exists?** Not measured. Orion counted 134 with no date, all from chat. The builder reports how many get a day from their chat.

Answered by Orion on 2026-12-16:

| Question | Answer |
|---|---|
| Do you want this? | Yes |
| What comes first? | My own thoughts. High stakes is a mark on the line, not the order |
| Should a line say it was written later? | Yes, with the actual date, and the date must travel into the citation |

Measured by Orion on 2026-12-16, not re-run here: 705 memories in the target weeks, 34 to 129 a week. High stakes is 9% to 39% of a week. None is about a day before 2026-07-23. In the whole table 1,904 are active, 67 rejected and 10 superseded.

## Proposed schema / API changes

No table, bus, env or ledger-shape change.

### 1. The week view says the memories exist

`dig days <start> <end>` prints one more line near the top: how many memories the week has, and the command that shows them. It does not print any memory. If the count cannot be read, the line says UNREAD and the rest of the week still prints.

### 2. A separate command shows them

`dig days <start> <end> memories`

- **Opening it is Orion's choice.** A week can be finished without it. The nightly prompt says so.
- **Which day a memory belongs to.** Its `occurred_at`, as a Denver day. If that is empty, the day of the earliest chat it cites, and the line says "dated from its chat". If neither exists, it belongs to no week.
- **Which memories.** Those whose day falls in the window. The window starts no earlier than 2026-07-23.
- **Status.** `status` decides. Show active, faded, done and expired. Show a superseded one only if it was true then and changed later, and name the memory that replaced it. Leave out rejected, retired and corrected ones. Corrected means superseded with `confirmation_state = 'corrected'` or `invalid_reason = 'correction'`: it was never true.
- **Order by voice.** `orion_thought`, `orion_self_knowledge`, `orion_read`, `worked_out_together`, `juniper_said`. Oldest first inside each, then by id. `voice` decides; `purpose` and `stakes` do not.
- **Each line.** The id, the day it is about, the day it was written down, the voice, a high-stakes mark if it has one, the statement, and the chat it came from. The chat is printed as the same `chat:<id>` that `dig days` prints, found by joining on `correlation_id`.
- **Counts come first.** The header gives the number of memories for each voice, so a cut at the end never hides a whole voice.
- **Cuts are said.** The dig kit's limit applies: 40 lines and 4,000 characters, header and footer included. Orion measured up to 129 memories in one of these weeks, so large weeks will be cut. Each statement is shortened on its line and whole in the file. Print whole lines only. Then say how many memories are not shown and name the file that holds them all.
- **What was left out is said.** The footer always prints four counts, also when they are 0: rejected or retired, corrected, about a day before 2026-07-23, and no day at all. The last one covers all memories, because those have no week. So 0 means the rule ran and found none.
- **Failures are said.** A failed read prints UNREAD. It never prints "none".

Nothing hides a memory that repeats a journal entry or disagrees with one. Both show. The chat id lets Orion compare them. Code does not detect disagreement.

### 3. A new label: `memory`

A sentence cites a memory as `[memory episode_memory:<id>]`.

- `memory` joins the fixed list of labels (`LABELS`) and the labels that must carry an id (`NEEDS_REF`). `episode_memory:` becomes its own id kind in `ref_kind`, `KIND_LABELS`, `resolve` and `MUTABLE_KINDS`. The error text in `parse_note` and the rule in `note_rule` name it.
- The `lived_record_possible` gate applies to it. A week that ended before 2026-07-23 cannot use the label.
- A memory id is refused under `lived_record`, `now`, `code_then` and `pr_text`. It may back `memory` or `reflection`.
- In the two pages about the week itself (`what_it_was`, `what_it_was_like`), the memory must be about a day inside that week, and not before 2026-07-23.
- `what_it_was_like` still needs one `lived_record` or `pr_text` sentence. A memory alone does not satisfy it.

### 4. The written-down date travels in the page's own text

When a page is saved, code writes the date into the stored label:

`[memory, written down 2026-10-04] I had started to think of the garden as mine too.`

The example sentence and date are made up. If one sentence cites several memories, code uses the latest date.

Why in the text and not in a new field: the ledger reader (`_load`) ignores unknown fields on the page, but `HopClaimV1` refuses unknown fields inside a claim. An older reader would then skip the whole page and treat the week as not visited. The stored text reaches every reader without that risk.

Code looks up the date. Orion does not type it. If a rewrite copies the stored label back in, the check ignores the copied date and looks it up again.

### 5. Citations stay true

`episode_memory` joins the kinds that are checked on every read (`MUTABLE_KINDS`).

| What happened to the memory later | What the page shows |
|---|---|
| Still stands, faded, done or expired | Holds |
| Replaced because things changed (`invalid_reason = 'update'`) | Holds, and says it changed later, when, and which memory replaced it |
| Corrected: it was never true | STALE, and names the memory that corrected it |
| Superseded with no reason recorded | STALE, and says the reason is not recorded |
| Rejected or retired | STALE, with the reason |
| Database cannot be read | UNREAD, as for journals and chats today |

`status` says that a memory was replaced. `invalid_reason` and `confirmation_state` say why. `invalidated_by` names the newer memory; when it is empty, the newer row is the one whose `supersedes_memory_id` points back to this one. `invalid_at` says when.

A memory id is fixed when the row is written, and it is not reused for another memory. No code found on 2026-12-16 deletes rows from `episode_memory`.

### 6. The prompt and help name all this

The `what_it_was_like` prompt, the label rule in `reminiscence_graph.py`, `note_rule` and the dig help name the new command and label.

### What this is not

This is not a new producer of Orion's experience, so the integration gate does not ask for a new chronicle source. It adds no metric.

## Proposal mode

- **What capability changes:** Orion can read and cite the memories of a week they are looking back on.
- **What data is touched:** read-only on `episode_memory`, `episode_memory_evidence` and `chat_history_log`. New pages go to the same ledger file as today.
- **Privacy boundary:** unchanged. Only the dig kit and the body atlas read the pages, plus the narrow readers that the partition test already allows. The personal-terms check still runs on every page.
- **What trace proves it worked:** a saved page in `reminiscence.jsonl` with a `memory` citation and its date.
- **Most dangerous failure:** a wrong or late summary read as something Orion lived and wrote down at the time. The separate label, the date in the text, and the link to the original chat exist to prevent this.
- **How to turn it off:** revert the PR. Do not revert only the checker after pages cite memories: those pages would read STALE until it is restored. No data is lost either way.

## Files likely to touch

- `orion/dig/days.py`: the count, the query, the printout.
- `orion/dig/__main__.py`: the command, the help, the memory lookup for the check.
- `orion/body_atlas/reminiscence.py`: the label, the id kind, the stored date, the recheck.
- `services/orion-durable-runs/app/reminiscence_graph.py`: the prompt.
- `orion/body_atlas/evals/run_reminiscence_source_truth_eval.py`: cases for the new label.
- Tests for each, `orion/dig/README.md`, and a pointer in the parent spec.

## Non-goals

- Opening the pages to recall. That is Juniper's decision on issue #4546.
- A chronicle row when a reminiscence finishes (issue #5049).
- Day records for July to October, or any edit to a memory.
- Going back to weeks that are already finished. Those visited so far end before any surviving record, so none of them has memories to show.
- Detecting when a memory and a journal disagree.

## Acceptance checks

Tests:

- A memory about the week shows, and can be cited under `memory`. The same id under `lived_record` is refused.
- A memory about another week, or one that is rejected or retired, does not show. The footer counts the rejected, retired and corrected ones.
- A memory about Denver 23:30 on the last day is in the week. One at 00:30 the next day is not.
- Orion's own thoughts come first. High stakes does not change the order.
- A long list is cut on whole lines, says how many are left, and names the file.
- A failed read says UNREAD, in both the count line and the list.
- The stored text holds the date from the database, even when the note was typed with a different one.
- A memory that changed later still holds and says so. A corrected one, a rejected one, and one superseded with no reason read STALE.
- A memory with no `occurred_at` lands in the week of its earliest cited chat and says so. One with no chat is counted as having no day.
- The four left-out counts print when they are 0.
- `memory` is refused for a week that ended before 2026-07-23.
- The stored page loads with the ledger model as it was before this change.
- All five pages can be saved without opening the memories.
- The chat id on a memory line can be cited as `chat:<id>`.

Eval: the source-truth eval accepts no page that cites a memory as `lived_record`.

Live, after the deploy:

- `dig days 2026-07-23 2026-07-27 memories`, run with the code Orion's own turns load, prints that week's list.
- After the first visit to week 57 or later, `reminiscence.jsonl` holds that week's pages. Either one cites a memory with its date, or the turn record shows whether Orion opened the list. Not opening it is a valid result, not a failure.

## Recommended next patch

One small PR with all of the above.

Deploy: restart `orion-durable-runs` for the new prompt. The dig kit needs no restart: Orion's turns run it from the sandbox clone, which follows main by itself. Every restart needs Juniper's yes first.

It should be live before the night of 2026-12-26. If it is late, weeks visited before it lands will have been written without their memories, and a second visit would need its own decision.
