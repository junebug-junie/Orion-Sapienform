# PR report: field-note earlier review (body-change Patch 2)

## Summary

- A merged PR's field-note packet now prints "Your earlier review of this change".
- The section lists each live review brief for that PR: brief id, impact (or "code record"), flags that are on, and live checks. Oldest first. The first ledger line for a turn is the live one.
- No brief still prints the heading and says none was recorded. A brief for another PR stays out.
- The save line is still `field-note #<pr> saved <note_id>`. The note turn still reads the packet before it writes.
- The field-note prompt names the section. A reflection sentence may join that review to what landed. A brief id is not a ref the write accepts.

## Outcome moved

After merge, the field note can see the review Orion wrote before merge. Before this patch the packet never loaded `pr_review_briefs.jsonl`.

## Current architecture

Patch 1 stores a body-change review brief in the dig ledger and in SQL. The field-note turn, which runs after merge, built its packet from GitHub and the body map only. It did not read the brief.

## Architecture touched

- Dig `field-note` read path. It now reads the review-brief ledger through the body-atlas helper.
- The field-note prompt in durable-runs. The run graph is unchanged. The turn still starts with `orion.dig field-note` and still must print the save receipt.
- No new bus channel, schema, or env key. No new claim label. `rb:` is still not a field-note ref (that is a later patch).

## Files changed

- `orion/body_atlas/review_briefs.py`: section builder and print lines for one PR's live briefs.
- `orion/dig/__main__.py`: `_field_note_packet` loads the section. The write line stays in the tail. Review detail yields when it would shrink the body map or the PR text. The JSON file keeps the full impact.
- `orion/session_threads/body_change_fence.py`: the round-up example cites two paths with a space. It no longer shows the word `and` between paths.
- `orion/dig/tests/test_field_note_cmd.py`: packet, print, JSON, order, skipped line, and unchanged save line.
- `orion/body_atlas/evals/run_field_note_truth_eval.py`: planted brief is visible in its own words; a duplicate turn and another PR are not.
- `services/orion-durable-runs/app/pr_field_note_graph.py`: prompt names the section and forbids citing a brief id as a write ref. The words `code record` are not an impact sentence.
- `services/orion-hub/tests/test_session_threads_core.py`: the round-up prompt test expects `[pr_diff a.py b.py]` and rejects the word `and` between paths.
- `services/orion-durable-runs/tests/test_pr_field_note_graph.py`: prompt still requires the lookup, then the write, then the receipt.
- `orion/dig/README.md`, `orion/body_atlas/README.md`: the command and the eval say what the section shows.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `field-note <pr>` print and its JSON file gain `earlier_review`. The write receipt text is unchanged.
- Compatibility notes: old packets had no `earlier_review` key. Readers that ignore unknown keys are fine. The print has two extra lines when no brief exists.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/dig/tests/test_field_note_cmd.py tests/test_organ_names_partition.py::test_only_the_atlas_and_dig_read_the_pr_review_briefs_ledger
  19 passed
pytest orion/body_atlas/tests/test_review_briefs.py orion/dig/tests/test_review_brief_cmd.py
  32 passed
PYTHONPATH=<worktree> pytest services/orion-durable-runs/tests/test_pr_field_note_graph.py::test_the_prompt_is_lean_and_spells_out_every_command
  1 passed (prompt 2153 chars)
pytest orion/dig/tests/test_field_note_cmd.py orion/body_atlas/tests/test_review_briefs.py::test_the_word_and_between_paths_is_not_a_file
  21 passed
pytest services/orion-hub/tests/test_session_threads_core.py::test_the_prompt_carries_the_code_review_template_and_the_round_count
  1 passed
```

Issue #4635 commit (writer keeps refused words):

```text
pytest orion/body_atlas/tests orion/dig/tests/test_field_note_cmd.py orion/dig/tests/test_review_brief_cmd.py   361 passed
pytest services/orion-hub/tests/test_session_threads_core.py tests/test_session_roundup_loop.py   234 passed, 74 skipped
pytest services/orion-durable-runs/tests/test_pr_field_note_graph.py   9 passed
Live replay: the 31 refused fences in body_change_review_event.fence_json, run through the new writer:
  4 now pass (the word "and" between paths), 27 still refused, all 27 keep their words in refused_impact.
```

## Evals run

```text
python orion/body_atlas/evals/run_field_note_truth_eval.py
  PASS (prior brief visible in the earlier-review section)
python orion/body_atlas/evals/run_review_brief_truth_eval.py
  PASS
```

## Docker/build/smoke checks

```text
No image or compose change. Not run.
```

## Review findings fixed

- Finding (review of the #4635 commit): the note prompt did not say how to treat the new refused-words line, so a refused claim could come back as a reflection on fact.
  - Fix: one sentence in `build_prompt`; `test_the_prompt_is_lean_and_spells_out_every_command` pins it.
  - Evidence: durable-runs test file passed.
- Finding: a later reader (Patch 3, letter, sky) could dump the brief and carry refused words as impact.
  - Fix: `test_only_the_packet_prints_read_refused_words` limits which files may read the field.
  - Evidence: passed.
- Finding: the report said old readers skip new rows. They drop the field and load the row.
  - Fix: bullet rewritten.

- Finding: the command test wrote the older brief first, so file order could pass as oldest-first. A bad ledger line was untested.
  - Fix: the file now starts with the newer brief, then the older one, then a line that is not JSON. The print must show the older brief first and say one line was skipped.
  - Evidence: `test_field_note_packet_shows_the_earlier_review_and_the_write_receipt_stays` passed after that change.
- Finding: a long impact's print shortening was only on the helper, and the eval named a private character cap.
  - Fix: the eval checks that the print line is shorter than the stored impact and still contains the doubt sentence.
  - Evidence: `run_field_note_truth_eval.py` PASS.

## Restart required

```text
No restart required.
The field-note turn reads dig from the sandbox clone. This section is live for Orion after the commit is on origin/main and the post-pull sandbox sync runs. UNVERIFIED live.
```

## Risks / concerns

- Severity: low
- Concern: issue #4463 stays open. Patches 3–5 are not in this PR. A brief id still cannot be a field-note ref (issue #4636).
- Concern (issue #4635, fixed going forward in this PR): the claim check dropped Orion's words. 17 of 31 live refusals were prose with no label, because Hub's `impact:` line never asked for labels. That line now names `[pr_diff path ...]`, `[review_answer]` and `[reflection]`. The parser now treats `and` or `&` between paths as a separator. A refused impact is now stored in a new `refused_impact` field and printed as `refused words, not checked:`. It is never the impact, so the note prompt still sees `code record`. The 31 rows already in the ledger were written without that field. Their words still exist in the SQL mirror (`body_change_review_event.fence_json`). Filling them back into the ledger is a production write, so it waits on Juniper.
- Concern: `refused_impact` is a new field. A reader on old code drops it and still loads the row (`_parse_records` keeps only known fields), so deploy order does not matter. A test fails if any module other than the packet print and `dig review-brief` reads the field, so a later letter, sky or temporal reader cannot treat refused words as an impact.
- The field-note prompt now says a `refused words, not checked` line failed the claim check and is not a body change. PR #4553's surviving impact is round 3, brief `rb:4553:148ca44514`. Round 2 of that PR has no impact, so the packet prints one detailed block and one summary line.
- Concern: the container proof is UNVERIFIED until this commit is on the sandbox (issue #4637). The proof has to print `orion.dig.__file__` in the container that writes the note. PR #4554 has no impact sentence.
- Mitigation: a quiet brief is one summary line. A missing ledger file is named. The prompt does not ask the note turn to run the live checks, and it says unverifiable is not a settled fact.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4626
