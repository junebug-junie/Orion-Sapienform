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
- `orion/dig/__main__.py`: `_field_note_packet` loads the section. The print keeps it in the tail so a long map cannot cut it. The JSON file keeps the full impact.
- `orion/dig/tests/test_field_note_cmd.py`: packet, print, JSON, order, skipped line, and unchanged save line.
- `orion/body_atlas/evals/run_field_note_truth_eval.py`: planted brief is visible in its own words; a duplicate turn and another PR are not.
- `services/orion-durable-runs/app/pr_field_note_graph.py`: prompt names the section and forbids citing a brief id as a write ref.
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
  1 passed
```

## Evals run

```text
python orion/body_atlas/evals/run_field_note_truth_eval.py
  PASS (prior brief visible in the earlier-review section)
```

## Docker/build/smoke checks

```text
No image or compose change. Not run.
```

## Review findings fixed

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
- Concern: most live briefs have no impact sentence because the claim check dropped the words (issue #4635). The packet prints that stored row. It does not restore the dropped words.
- Concern: the container proof is UNVERIFIED until this commit is on the sandbox (issue #4637). The merged PR that has an impact sentence is PR #4553, brief `rb:4553:148ca44514`. PR #4554 does not.
- Mitigation: a quiet brief is one summary line. A missing ledger file is named. The prompt does not ask the note turn to run the live checks, and it says unverifiable is not a settled fact.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4626
