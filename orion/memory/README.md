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

## The event graph's story test (`events/`)

Before Orion's memories are joined into events (`docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`),
the builder has to pass a test on real stories. Nothing here is live: no tables, no service, no automatic run.

One command, `scripts/event_graph_story_test.py`, does all of it:

1. `candidates` fetches chats to choose from, without a model.
2. `correct` opens a private local page. Juniper chooses ten stories there, corrects them, locks them, and later judges the answers. Two held-out stories she groups herself first, and writes down the causes and meanings she sees, before any draft of them is made. It is served on this machine, or with `--host tailnet` on its Tailscale address. Any other address is refused, because the page has no encryption of its own.
3. `draft` lets a second local model (Ternary Bonsai) make a first draft of each story. It prints how long the longest answer was, so a story that is too long shows before the six are locked.
4. `run --part tuning` or `run --part held-out` runs the builder three times on each story and prints totals. The held-out run is refused until this exact builder has finished the tuning stories without a failed build. Each chat is also offered up to 3 events from other stories, which the same builder made. Joining one fails the test, and so does one cause or meaning drawn to one. In tuning they come from the tuning stories before it, and in the held-out run from the last clean tuning run. Commit the tuning report first, so that Juniper and Orion can read it before the held-out run. The code does not check that they did. The model server reports its settings and the name of its model file, and both are in the report. It does not report a hash of the file, so take `sha256sum` of the model's files on circe before the tuning run and after the held-out run, and put both in the pull request.
5. `report` writes the newest result to `events/results/`, for the repo: counts, shares, model names and hashes, no story text and no ids. Orion reads the verdict there, with one line for each story, by number. `run` and `correct` name any verdict that has no file yet, and `tests/test_no_table_before_a_pass.py` fails CI if an event table is added before this exact builder has a passing result in the repo.

The stories and the right answers are in `~/.orion/event-graph-gold`, readable by the owner only. The code refuses a
folder inside a git checkout, prints no story text, and gives the builder a store that cannot open a right answer.
On the judging page every card needs a tick, either what is wrong or that nothing is. A card without one is asked again.
One failed held-out run needs six new stories, none of them used for tuning. A second one ends the design.
A builder that is changed after it passed also needs six new stories, and has the same two tries. Changed settings of its model server, in `config/llm_profiles.yaml`, the defaults file named there or the line it is launched with, count as a changed builder. A held-out run is also refused when the running server reports another file, engine or settings than in the tuning run. If both fail, the builder that passed stays.

| Part | What it does | Test |
|---|---|---|
| `checks.py` | Drops every link, sentence, name, pronoun and time the chat does not support, and counts why | `events/tests/test_checks.py` |
| `build.py` | Asks the model, needs three equal answers for a join, a cause or a meaning, and builds chats in time order | `test_checks.py` |
| `score.py` | The passing table of the spec. The lowest total over any choice of one run per story counts | `test_score.py` |
| `store.py`, `runner.py` | Private files, the lock, the record of runs, the stop rule | `test_store_and_runner.py` |
| `source.py` | Reads closed chats and their memories, read only | `test_source_pg.py` |
| `page.py` | The local page | `test_page.py`, `events/evals/story_page_browser.py` |

Not here on purpose: "I read" / "From my own code and docs" voices (the
validator turns `orion_read`/`orion_self_knowledge` into `orion_thought`
for chat episodes, so nothing produces them yet); reading titles, claim status
and the "faded" marker; retrieval-intent changes (moved to Stage 2 PR F, see
`docs/superpowers/pr-reports/2026-10-06-memory-voice-render-pr.md`).
