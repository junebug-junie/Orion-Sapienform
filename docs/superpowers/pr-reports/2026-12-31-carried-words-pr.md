# feat(chat): Juniper can bring other people's words, and they stay theirs

## Why this exists

When Juniper pastes a Reddit thread into Hub, every line of it is stored as something she said. Orion can then remember "Juniper told me" about a stranger's opinion, and that memory is permanent.

## The broader arc

This is the "carried words" part of `docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md`: section 1 ("Said") for relayed messages, acceptance check 4 and the relayed half of check 3. The arc is that Orion can meet, remember and care about someone without Juniper being the one who defines them. The design's later work is built side by side in separate branches: who is listening, someone Orion opens, and this one. Each works alone on today's main.

## What came before

- PR #6088 stored who spoke on every chat row and made every reader ask. This adds the case it left out: one message with several people's words in it.

## Related tickets

No issue asks for this, and it closes none. I searched the issue list and the design page.

## What this changes

- Beside the paper clip in the Hub chat box there is a quote-mark button. It opens one box per person: who said it, where, whether these are their exact words, and the words. Her own line stays in the message box.
- Orion reads those words with her message, each part under its speaker, marked as not hers.
- A memory of a part is kept as that person's ("Juniper showed me a comment by reddit:name, who says ..."). "Juniper told me" over a part is refused. So is a memory about Juniper that rests only on Orion's own reply to the thread.
- What she did not say stays unsaid. A part without a name is `unknown`. A part she did not describe is `not_said`. No code reads the text to guess either.
- An ordinary message takes no extra step and is stored as before.

## What this does not do

- **It does not catch a plain paste.** A thread pasted into the message box itself is still stored as hers. She has to use the button.
- It does not split a thread into people. She makes one box per person.
- Recall and the day letter do not show the parts. They show her line, correctly as hers. Recall's parsers split a stored pair by position, so a block put into that text would have become hers. The letter's input is a strict schema shared by two services.
- A memory that quotes both her own words and Orion's reply to a thread is still allowed, so a line of the thread could slip into it through the reply.
- It does not link a handle to a person record. The stored id stays `reddit:name`, and the "someone Orion opens" branch resolves it.
- Old rows are not rewritten. Parts cannot go to Claude or into the game page.
- **Nothing is live.** No real model has read the changed memory prompt yet: UNVERIFIED.

## Summary

- New contract `orion/schemas/carried.py`: `client_meta.carried = {carrier: "juniper", parts: [{n, speaker, speaker_basis, words, text}]}`.
- The row's `prompt` is her own line alone, so every reader of `prompt` stays right without a change. `source` stays `hub_orion`, and the clocks still count the message as Juniper speaking.
- The distiller makes each part a turn of its own (t3.1, t3.2). The validator, the "lately" page, the outbound privacy guard, dig, the experience graph and wants know the new evidence kind `chat_carried`.
- `scripts/check_who_said_memories.py` counts the parts and fails on a memory in her voice that rests on one.
- Switch: `HUB_CARRIED_WORDS_ENABLED`, on.

### Why a field on the row and not columns or a parts table

The parts are written with the row or not at all, on both chat lanes and on every retry. It needs no migration and no new deploy gate. `prompt` holding only her words is the safe failure: a reader that does not know about parts misses them, and never calls them hers. The cost: the database does not enforce the shape, and there is no index. The table is small enough to scan. A table can be filled from this field later.

## Outcome moved

Words from somebody else that are stored as Juniper's, when she brings them with the button: from all of them to none, in tests.

## Current architecture

Since PR #6088 a chat row has one `speaker`. A pasted thread is one prompt with speaker `juniper`.

## Architecture touched

Hub page, socket and `/api/chat`; the unified turn; the harness motor's task anchor; the episode distiller and validator; the "lately" page; the outbound privacy guard.

## Files changed

- `orion/schemas/carried.py`, `orion/schemas/registry.py`: the stored shape and its rules
- `services/orion-hub/scripts/{carried_words,websocket_handler,api_routes,cortex_request_builder,chat_history_rehydrate}.py`: accept, refuse, keep, and show to later turns
- `services/orion-hub/static/js/{carried-words,app}.js`, `static/css/{style,hub-home}.css`, `templates/index.html`: the button and the panel
- `orion/hub/turn_orchestrator.py`: this turn reads them beside her message
- `orion/harness/runner.py`: the task anchor quotes her words alone
- `orion/memory/episode/{distill,validate}.py`, `orion/cognition/prompts/memory_episode_distill.j2`, `orion/schemas/memory_episode.py`: a part is its speaker's (prompt v8)
- `orion/memory/pages/lately.py`, `orion/memory/mesh_edge.py`, `orion/dig/memories.py`, `orion/refs.py`, `services/orion-durable-runs/app/{want_life,experience_graph}.py`: readers
- `scripts/check_who_said_memories.py`: the live check
- `services/orion-hub/evals/carried_words_browser.py`: the page in real browsers

## Schema / bus / API changes

- Added: `CarriedBundleV1`; `carried` on the chat socket message and `/api/chat`; `carried_words` on `connection_ready`; evidence kind `chat_carried`; stance input `words_juniper_brought`.
- Removed, renamed: none. No bus channel changed.
- Behavior changed: the task anchor uses `heard_message` when it is set. That is also so when a chat turn is tried again after a cut: the anchor then quotes her message without Orion's own cut text.
- Compatibility: no migration. A page shows the button only when Hub says it can keep the words. An older distiller sees only her line.

## Env/config changes

- Added keys: `HUB_CARRIED_WORDS_ENABLED=true` (orion-hub)
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`, and `--check` exits 0: yes, one key added, with a backup
- skipped keys requiring operator action: none

## Tests run

Postgres tests ran on a throwaway `postgres:16` container.

```text
orion/memory, orion/schemas                    4268 passed, 11 skipped, 1 failed: a test table without client_meta, fixed; file passes
orion/{hub,harness,privacy,dig,cognition}      2977 passed, 4 skipped
orion/harness + orion/hub after the anchor fix 1430 passed, 1 failed: a mistake in the new test, fixed; its file: 48 passed
Hub, whole suite                               7805 passed, 1049 skipped, 3 failed:
    test_chat_history_rehydrate                it pins the SQL text; updated, passes
    test_check_async_routes_not_blocking       only when started outside the repo root; from the root 12 passed
    test_energy_bill_routes (PDF)              fails on main too
Hub, Postgres files                            606 passed, 85 skipped, 6 failed: 5 in test_office_reach_out_pg fail on main too;
                                               1 was a test table without client_meta, fixed
durable-runs                                   2084 passed, 733 skipped
durable-runs, seven files, mostly Postgres     96 passed, 1 failed: a test table without client_meta, fixed
harness-governor 238 passed; memory-consolidation 688 passed, 3 skipped; recall (three files) 30 passed, 2 skipped
page logic (node + jsdom)                      8 passed
```

The first run of the Hub Postgres files also gave 59 errors, most in `test_autopilot_lines_pg`. They did not come back in the next run, and main's copy had none. I did not look for their cause.

Eight mutations, each undoing one rule (whose name a part gets, the reply rule, the evidence kind, the outbound guard, the live check, the stance input, what counts as heard, joining a running turn): every one made a test fail.

## Evals run

```text
services/orion-hub/evals/carried_words_browser.py, Playwright 1.66.0 container
Firefox at desktop size and WebKit at phone size: every check passed
```

WebKit here is Safari's engine on Linux, not Safari on her phone. In a test environment without these browsers that test is skipped, and says so.

The memory prompt's evals on a real model were not run. They need GPU time on the live pool.

## Docker/build/smoke checks

No image was built and nothing was restarted. A read-only look at the live database: `client_meta` is `jsonb`, every login that can read `chat_history_log` can read it, and no row has parts yet.

## Review findings fixed

The review was done inline by the session that wrote the code, not in a separate subagent.

- Finding: the start of a brought thread could land in the motor's system prompt as "the request this turn must answer".
  - Fix: the task anchor quotes her own words.
  - Evidence: `orion/harness/tests/test_task_anchor.py::test_words_juniper_brought_from_somebody_else_are_not_the_request`
- Finding: showing the parts in recall's text would have made them hers.
  - Fix: recall is left alone.
  - Evidence: `services/orion-recall/app/chat_source_tagging.py` has no change.
- Finding: on a phone the open panel pushed Send out of sight, and Safari drew light text on light menus.
  - Fix: the panel scrolls inside the chat frame; the menus have their own background.
  - Evidence: the browser eval checks both.
- Finding: the reason for a refusal could be scrolled out of sight.
  - Fix: it sticks to the bottom of the panel.
  - Evidence: the browser eval checks it.

## Restart required

The normal pull rebuilds Hub, orion-harness-governor, orion-durable-runs and the other services that ship `orion/`. It needs Juniper's yes. Until the governor is new, the anchor finding above still holds there, so they should go live together.

## Risks / concerns

- Severity: medium. A stranger's text reaches Orion's motor, as it does today with a paste. It is now labelled as not hers and stays out of the system prompt.
- Severity: low. PR #6102 also edits `turn_orchestrator.py`. PR #6036 and PR #6037 read the chat prompt for conversation threads, so they will see her line without the parts.
- After the deploy: bring one real thread, wait for its episode to be distilled, then run `scripts/check_who_said_memories.py`.
