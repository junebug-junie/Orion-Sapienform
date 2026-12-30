# orion/memory

Memory intake, episode distillation (Stage 1), recall-purpose selection and
the voice renderer. Design: `docs/superpowers/specs/2026-09-30-memory-episode-redesign-design.md`
and `docs/superpowers/specs/2026-10-06-memory-stage2-referent-graph-design.md`.

## Concepts

Only concepts with a real producer, a real consumer and a test are listed.
Keep this table in sync with the code in the same PR.

| Concept | Plain-English meaning | Producer | Consumer | Test |
|---|---|---|---|---|
| `render_memory` / `VoicedMemory` (`voice_render.py`) | Turns a remembered item into the one line Orion reads, saying whose thought it is. Reuses the Stage 1 validator's own voice rule (`_supported_voice`), so it is never looser than the writer | `episode/report.py` (every episode memory, live daily); `chat_stance._project_reverie_glimpse` (legacy `chat_general` path only, see below) | The daily episode report file (live); `chat_stance_brief.j2`'s `reverie_glimpse` (legacy; no live turns on 2026-10-06) | `orion/memory/tests/test_voice_render.py`, `test_episode_report_pg.py`, `test_chat_stance_reverie_glimpse_projection.py` |
| "Juniper told me" | Juniper's own words: a chat memory whose voice survives as `juniper_said` with a verified quote from her prompt | live distiller rows (27 on 2026-10-06) | report | matrix test, `test_juniper_said_needs_a_verified_prompt_quote` |
| "Juniper and I worked out" | Reached together: `worked_out_together` on chat with verified quotes from both her prompt and Orion's reply (same rule as `validate.py`) | validator keeps this voice only with both quotes | report | `test_worked_out_together_needs_both_quotes_and_chat` |
| "I told Juniper" | Something Orion said in chat, with a verified quote | live `orion_thought`/chat rows (4) | report | matrix test |
| "…on my own…, not something Juniper and I discussed" | A private thought: anything on an internal channel (reverie, curiosity, dream, journal, topic_model), whatever its voice claims | internal-channel memories; the legacy reverie glimpse | report; legacy stance prompt | matrix test, `test_the_180_hecate_reveries_case` |
| "My own note…, not Juniper's words" | Fallback for anything else, e.g. `juniper_said` without a verified quote. Always away from Juniper | report rows failing the checks above | report | matrix test, PG report test |
| "Unconfirmed, check with Juniper if natural:" | A high-stakes memory Juniper has not confirmed, including one she was asked about and did not answer within 7 days | validator sets `pending_confirmation` for high stakes; `episode/confirmation.py` sets `unconfirmed` when the ask expires | report | `test_pending_marker_and_whitespace` |
| "My own thought (…), not checked with Juniper:" | Orion's own thought (`own_thought`, issue #3840): a high-stakes `orion_thought` memory, never put to Juniper. Orion's view, not an unconfirmed fact about her | validator `initial_confirmation_state`; `episode/confirmation.py` `settle_own_thoughts` | report; `page:juniper` and `page:lately` labels | `test_own_thought_renders_as_orions_own_view_not_an_unconfirmed_fact`, matrix test |
| "…that Juniper rejected, not true" / "…that Juniper corrected, superseded" | A memory Juniper turned down or corrected; never shown as current truth | `confirmation_state` values in `episode_memory` | report | `test_rejected_and_corrected_are_never_plain_truth`, matrix test |
| Supersede (`episode/supersede.py`, issue #3587) | A newer memory that corrects an older one retires it: old row `superseded`/`corrected`, the correction's `supersedes_memory_id` points at it, one `superseded` event. Only after two strict local-model answers agree; never Juniper-confirmed rows or Orion's views | the distiller at write time (`episode_distill_graph.py` check on the hold, applied in `store.persist_episode`); `scripts/memory_supersede_pass.py` (dry-run / apply / undo with `--actor` and `--note` / manifest) for existing rows | every reader that filters `status='active'` (lived-memory recall, `page:juniper` fold, situation, reverie seed) | `episode/tests/test_supersede.py`, `test_supersede_pg.py`, durable-runs `test_episode_distill_graph.py` |

## Conversation threads (`threads/`)

A thread is one subject, followed through every message that touched it. One message can touch several. A thread is a list of
moves (opens, adds, asks, answers, decides and so on). Moves are only ever added, and what a thread is now is worked out from
them each time. The design is `docs/superpowers/specs/2026-12-24-conversation-threads-design.md`.

The keeper runs in `orion-memory-consolidation` (`app/chat_threads.py`, see its README). The Hub shows the open ones to Orion (below),
and `orion-durable-runs` keeps `chat_thread_outage`. The night runs in `orion-durable-runs` too, and writes `chat_thread_telling` and `chat_thread_night`.
`orion-recall` finds a whole thread again (`shown.py`). A title is never edited, so whoever shows one asks `retell.title_of`: it gives none
that says a cause Orion has cut.

| Part | What it does | Test |
|---|---|---|
| `fold.py` | Works out a thread from its moves: open, resting, settled, what is owed and by whom, and what Orion's corrections change | `threads/tests/test_fold.py`, `test_fold_fixes.py` |
| `store.py` | The rows. Every writer of moves goes through it and holds one lock to the commit, so `seq` is the order they were saved in | `test_migration.py` |
| `checks.py` | Drops every quote, answer, name, pronoun and cause the messages do not support, and says why | `test_checks.py` |
| `source.py` | Reads old chats, read only, and says which saved rows are Juniper's | `test_source.py` |
| `keeper.py`, `night.py` | One small question to a local model after each turn; a second look and a telling at night | `test_keeper_and_night.py` |
| `retell.py` | Which threads are due to be told, which telling still holds, how long one stays vivid | `test_retell.py` |
| `fixes.py` | The three fixes about a telling: cut a cause, tell it again, say what changed. The dig calls them | `test_fixes.py` |
| `shown.py` | One thread as recall gives it, with any doubt | `test_shown.py` |
| `embed.py` | The embedding server that finds older threads by meaning. When it is away the search goes by words | `test_review_findings.py` |
| `replay.py`, `score.py`, `page.py`, `private.py` | Runs old days in memory, scores the invented day, builds the private page | `test_replay_score_page.py` |

### What Orion sees of them

With each of Juniper's turns the Hub reads the threads (`orion/hub/chat_threads.py`) and `threads/block.py` makes a block of at most
6 threads and 1,200 characters: what is in doubt first, then what Orion owes, then what is owed to them, then the newest. Its first line
says how well the memory itself works. "Not read yet", "waiting for a cool machine", "could not be read" and "no open threads" are four
different things, and none of them looks like another.

- **Who gets one:** a turn typed or spoken by Juniper on a page of the Hub. A guest, the car, a room, a consult and Orion's own turns get none.
- **The receipt:** the record of the turn holds `chat_thread_ids`, `chat_threads_sha256` and `chat_threads_health`, made from the finished
  prompt, and what the Hub did (`chat_threads_hub`). No receipt means Orion was not shown the threads. A resumed session claims none.
- **The last check** of a reply reads the block as notes of its own. They can back a sentence. They never count against one, in the
  prompt and again in code (`without_thread_objections` in `orion/harness/finalize.py`). No rule in code puts back a true
  sentence that the judge struck: `orion/harness/thread_claims.py` counts them and says why. What code changed is on the turn's record (`judge_verdict`).
- **What may leave the house:** the leak guard (`mesh_edge.py`) reads tellings, Orion's reasons, titles, quotes and what the keeper was not
  allowed to keep. While no thread table exists it has nothing to read and refuses nothing. A table that is there and can not be read stops
  every post that leaves the house. How often it stops an innocent one: `orion/memory/evals/thread_words_refusal_eval.py`.
  The words never expire, so after the switch-on it measures again by itself when they doubled or after 30 days (`scripts/install_thread_words_rate_cron.sh`).
- **The switch:** `CHAT_THREADS_BLOCK_ENABLED` on the Hub, off until Juniper says yes. Off gives back the prompt without threads.

How the live keeper does: `scripts/chat_threads_report.py` (`page`, `figures`), see `scripts/README.md`.

The trial on old chats: `scripts/chat_threads_replay.py`: `fixture`, `pick-days`, `counts`, `real`, `page` and `report`. It asks a local model
through the GPU pool as background work, so live chat goes first. Real chats and everything made from them stay in
`~/.orion/chat-threads-replay/`, readable by the owner only. What is printed is counts, dates, times and model names.

Not here on purpose: "I read" / "From my own code and docs" voices (the
validator turns `orion_read`/`orion_self_knowledge` into `orion_thought`
for chat episodes, so nothing produces them yet); reading titles, claim status
and the "faded" marker; retrieval-intent changes (moved to Stage 2 PR F, see
`docs/superpowers/pr-reports/2026-10-06-memory-voice-render-pr.md`).
