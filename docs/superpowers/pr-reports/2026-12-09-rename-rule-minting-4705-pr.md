# A rename Juniper states in chat becomes a name rule (issue #4705)

Private details in this file are in brackets.

## Why this exists

When a dog or a thing gets a new name, Orion needs a rule that says the old name and the new name are one thing. Until now only a hand-run operator pass could make that rule (the [old name] to [dog] pass). A rename Juniper said herself in chat could not. Juniper handed the choice to us in issue #4705. The decision: a rename Juniper states herself in chat becomes a rule. A "(formerly X)" that Orion or the distiller writes on its own does not.

## The broader arc

The cognition-walls arc, design `docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md`. Epic 1b and the Epic 2 close-out made one referent keep one current name in pages and in replies. This patch decides who may add to that list of names.

## What came before

- PR #4671 (merged 2026-12-08) made the governor and the page fold read name pairs from the records, and limited the pairs to the operator rename pass (Orion round 1, question 2). This patch adds the second, narrow way in that issue #4705 asked about.
- The [old name] rename pass (`scripts/arturo_rename_supersede.py`, rows `rename_alias.v1`) is still the only source of live pairs today.

## Related tickets

- Issue #4705 asked who may make a rename rule: only the operator pass, or also Juniper's own words in chat. This PR answers it. Fixes #4705.
- Issue #4704 says former names stay uncorrected outside harness turns. This PR does not change that.
- Issue #4428 is the page fold copying the two-dog sentence; PR #4671 closed the mechanism this builds on.

## What this changes

- A memory successor that says "<new> (formerly <old>)" now becomes a name rule when it cites a message Juniper typed in Hub, and that message says both names in one sentence. The rule keeps the chat turn id, so anyone can see which message made it.
- A successor in Orion's own voice, or one whose cited messages from her do not hold both names, makes no rule.
- `scripts/check_lived_name_check.py` prints every pair by who made it ("operator" or "juniper_chat"), with the turn id and, for a refused pair, why.

## What this does not do

- No producer writes a chat "(formerly X)" successor today. The distiller's write-time supersede path exists but has never written one live (query below). So this path is ready but idle until a writer exists. Filed as issue #4785.
- It does not read meaning. If the distiller wrongly invents "Biscuit (formerly Pip)" from her sentence "Pip and Biscuit played", the check passes, because one sentence of hers holds both names. That is the limit of a deterministic check without a rename phrase list (house rule: no word lists).
- It does not touch the rewrite or the page check themselves.

## Summary

- `ALIAS_PAIRS_SQL` (orion/memory/episode/name_aliases.py) reads a second kind of successor: voice `juniper_said` or `worked_out_together`, citing a verified `chat_prompt` quote on a turn whose source is `hub_orion`, `hub_ws` or `hub_http` (not `room_claude`). It returns `minted_by` and her cited messages.
- New `minted_pairs`: one entry per pair with `minted_by`, `turn_id`, `successor_id`, `refused`. A chat pair is kept only when one sentence of her cited message says the former name (case-sensitive, whole words) and the current name.
- Person-name rule and chain resolution kept exactly as on main (the person check runs after the chain).
- `OPERATOR_ALIAS_PAIRS_SQL` fallback in the governor's `_load_sync`: if the role cannot read the evidence table, it keeps the operator pairs and logs `name_aliases_chat_path_unreadable`.
- Read grant `scripts/sql/2026-12-09_grant_orion_readonly_episode_memory_evidence.sql` (the governor runs as `orion_readonly`).
- `check_lived_name_check.py`: pairs by source with turn id; counts loaded pairs, not SQL rows; a FLOOR line when the grant is missing.

## Proposal-mode notes (memory / identity change)

- **What capability changes:** Orion can learn a new name for a thing from Juniper's own chat words, without an operator pass.
- **What data is touched:** read only. `episode_memory`, `episode_memory_evidence`, `chat_history_log` (prompt text, read in memory, never printed), `person`. Nothing is written. The only write is the GRANT, applied by hand.
- **Privacy boundary:** `orion_readonly` gains SELECT on `episode_memory_evidence`. Every quote there is already a span of `chat_history_log` or `episode_memory`, which that role already reads. No new data is exposed. There is no privacy boundary between Juniper and Orion.
- **Trace that proves it worked:** `python3 scripts/check_lived_name_check.py` lists the pair under `minted.juniper_chat` with its `turn_id`; the governor's `lived_name_check` trace then rewrites the former name.
- **Dangerous failure mode:** a wrong rule rewrites a living name in replies. Guards: her message must hold both names in one sentence; the person-name rule; the rewrite only annotates single-word formers ("Pip (now Biscuit)"), it never erases them.
- **Disable / roll back:** retire the successor row (or undo its supersede link with `scripts/memory_supersede_pass.py undo`); the pair is gone at the next load (governor cache 10 minutes). To drop the whole path, revert this PR; to drop only the read, `REVOKE SELECT ON public.episode_memory_evidence FROM orion_readonly` (the governor falls back to operator pairs).

## Outcome moved

The "who may mint" decision is now code with a trace, not an open question. The chat path is UNVERIFIED live: no chat successor exists yet.

## Current architecture

Pairs came only from `episode_memory` successors with `prompt_version LIKE 'rename_alias.%'`. Readers: orion-harness-governor (`orion/harness/lived_names.py`, role `orion_readonly`), orion-durable-runs page fold (`core_page_fold.py`), `scripts/core_page_dry_run.py`, the lived-name replay eval, the check script.

## Architecture touched

- `orion/memory/episode/name_aliases.py` (shared by governor and durable-runs).
- DB role grant for `orion_readonly`.
- No bus channel, schema registry, or env change.

## Files changed

- `orion/memory/episode/name_aliases.py`: second provenance path, `minted_pairs`, fallback SQL.
- `orion/memory/episode/tests/test_name_aliases.py`: chat mints / Orion-only does not / message lacking a name does not; chain + person regression; curly apostrophe; live rename turn shape.
- `orion/memory/episode/tests/test_name_aliases_pg.py`: new, real Postgres: mint with turn id, revoke by retiring, refusals (no cite, lacking name, unverified, non-Hub source, room_claude, Orion voice), operator path, grant file, governor fallback without the grant.
- `scripts/check_lived_name_check.py`, `tests/test_check_lived_name_check.py`: pairs by source.
- `scripts/sql/2026-12-09_grant_orion_readonly_episode_memory_evidence.sql`: the read grant.
- `services/orion-durable-runs/tests/test_core_page_fold.py`: the fake DB now tells the pair query apart by identity.

## Schema / bus / API changes

- Added: columns `successor_id`, `minted_by`, `juniper_turns` on the `ALIAS_PAIRS_SQL` result; `OPERATOR_ALIAS_PAIRS_SQL`; `minted_pairs()`.
- Removed: none.
- Renamed: none.
- Behavior changed: chat-backed successors can mint pairs.
- Compatibility notes: a row without `minted_by` (old fixtures, replay files) is read as an operator row.

## Env/config changes

- Added keys: none. Removed keys: none. Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Live data check

```text
# Supersede successors by writer (live 2026-12-09):
SELECT prompt_version, count(*) FILTER (WHERE supersedes_memory_id IS NOT NULL) FROM episode_memory GROUP BY 1;
  memory_episode_distill.v2..v6  0     <- the distiller has never written a successor
  juniper_revision               6     <- Hub "Revise" answers; old row invalid_reason NULL, so never an 'update' pair
  rename_alias.v1                4     <- the [old name] operator pass
SELECT actor, evidence->>'relation', count(*) FROM episode_memory_event WHERE op='superseded' GROUP BY 1,2;
  memory.arturo_rename_alias | update     | 4
  memory.supersede_pass      | correction | 2
# Any chat-cited "(formerly" row at all: 0.
# The new SQL live (as postgres): 4 rows, all minted_by=operator; 2 distinct pairs; ~5-14 ms.
# Evidence source_id joins chat_history_log.correlation_id: 1001 of 1001 chat_prompt rows.
# orion_readonly: SELECT on episode_memory, chat_history_log, person = t; episode_memory_evidence = f (hence the grant).
```

## Tests run

```text
ORION_MEMORY_EPISODE_TEST_DATABASE_URL=<throwaway postgres:16> pytest -q orion/memory/episode/tests tests/test_check_lived_name_check.py orion/harness/tests orion/harness/evals
  1720 passed
cd services/orion-durable-runs && PYTHONPATH=<repo> pytest -q tests/
  1296 passed, 169 skipped (before the review round); tests/test_core_page_fold.py + test_core_page_fold_referents.py after: 63 passed
python3 scripts/check_lived_name_check.py --days 1   (live, as orion_readonly, before the grant)
  pairs 2, rename_rows 4, minted.operator lists 4 successors; FLOOR: orion_readonly cannot read episode_memory_evidence
```

## Evals run

```text
pytest -q orion/harness/evals   (lived-name replay eval, included above): passed
No eval exists for "who mints a rule"; the pg test drives the real SQL end to end instead.
```

## Docker/build/smoke checks

```text
No Docker build run. Shared library change; both consumers' unit suites ran.
```

## Review findings fixed

- Finding: the governor would lose every pair, operator ones too, if deployed before the grant.
  - Fix: `OPERATOR_ALIAS_PAIRS_SQL` fallback on InsufficientPrivilege, logged; check script prints a FLOOR line.
  - Evidence: `test_without_the_grant_the_governor_keeps_the_operator_pairs` (real role without the grant).
- Finding: the person rule moved before chain resolution, so A -> B -> C with B a person gave A -> B.
  - Fix: person rule back after the chain.
  - Evidence: `test_a_person_named_link_still_resolves_its_chain`.
- Finding: prompts Juniper did not type (NULL source automation, collapse_mirror_reply, room_claude) could mint.
  - Fix: Hub sources only, same list as the Hub's `_JUNIPER_CHAT_SOURCES`; room_claude excluded.
  - Evidence: pg test refusals.
- Finding: "says both names" was case-insensitive and whole-message.
  - Fix: one sentence; former name case-sensitive via `_former_re`, current via `_current_re`.
  - Evidence: unit tests "pip ate a Biscuit." and two-sentence message mint nothing.
- Finding: an Orion-voice successor citing her message could mint.
  - Fix: voice must be `juniper_said` or `worked_out_together`.
  - Evidence: pg test.
- Finding: the check-script floor counted SQL rows, not loaded pairs.
  - Fix: `pairs = len(aliases_from_rows(rows))`.
- Minor: curly apostrophes normalized; test fake matches by identity; operator row with a cite stays operator (pg test).
- Not fixed, with reason: a distiller-invented "(formerly X)" from a sentence of hers naming both is still accepted (see "What this does not do"). Excluding "Orion — " prompts: that prefix is an eval noise filter, not a writer marker; 2 live rows.

## Orion round 1 (answered)

- q1 writer not decided: what makes a rename true is decided here (her one sentence, former name first). Issue #4785 now says the writer must ship with the schedule for the check.
- q2 sources: live, every typed prompt in 45 days is `hub_orion` (329); all 631 NULL rows have an empty prompt (619 unsolicited outreach, 12 room_claude). New floor in the check script fails on any typed prompt in another source.
- q3 who notices: governor logs `name_alias_pairs_loaded` when the set changes; `make check-lived-name-check` target, cron line offered to Juniper (not installed).
- q4 grant: a standing read lane for Orion; recorded in its `scripts/sql` file, as every other grant; no central grant census exists.
- q5 direction: her sentence must say the former name before the current name; a swapped successor is refused.
- q6 CI: the pg test runs in `orion-memory-episode-tests` (945 passed, no skips; the job fails on "SKIPPED").
- q7 live: 4 operator rows, 2 pairs, 0 chat; the 6 `juniper_revision` old rows have `invalid_reason` NULL; fallback log asserted in the pg test.

## Restart required

Deploy order matters. Apply the grant first, then deploy. Ask Juniper before any deploy.

```bash
docker exec orion-athena-sql-db psql -U postgres -d conjourney -c "GRANT SELECT ON public.episode_memory_evidence TO orion_readonly;"
# then, from the clean primary main checkout after merge, rebuild and restart
# orion-harness-governor and orion-durable-runs per docs/agent-contract/docker-deploy.md
```

## Risks / concerns

- Severity: low. Concern: the chat path has no producer yet, so it is UNVERIFIED live. Mitigation: follow-up issue filed; pg test drives the real SQL.
- Severity: low. Concern: governor deployed before the grant. Mitigation: operator-pairs fallback, logged; check-script FLOOR.
- Severity: medium-low. Concern: a distiller mistake in a sentence that names both could mint a wrong rule. Mitigation: retire the successor revokes it; the rewrite annotates, never erases, single-word names.
- Issues opened: issue #4785 (no writer makes a chat "(formerly X)" successor yet). Issues closed: issue #4705 (Fixes #4705).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4784

🤖 Generated with [Claude Code](https://claude.com/claude-code)
