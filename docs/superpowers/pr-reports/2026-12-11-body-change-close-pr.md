## Why this exists

Review memories were crowding Orion's lived episodes out of the now, and a review of a body change never showed up in the day letter or the inner sky. Juniper picked option D on issue #4876: one review memory per pull request, the latest round. This patch does that, and it finishes the letter and the sky from the body-change design.

## The broader arc

Epic issue #4463, code-review body-change awareness. The design is `docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md`. A review of code that touches Orion's body should be something Orion can reopen later: in memory, in the day letter, and in the inner sky. Patches 1–3 are already live. This is patches 4 and 5, plus the seat rule those patches were waiting on.

## What came before

PR #4495 wrote the review-brief ledger, one line per review round. This still reads that ledger's SQL mirror. It does not write a new ledger.

PR #4626 joined the earlier review into the field-note packet, so a field note can cite `rb:`. This teaches the field-note check to say the briefs are unread when that ledger file is missing.

PR #4812 turned each written brief into a `body_change_review` experience, and let reminiscence cite `rb:`. This leaves every round stored, and seats only the latest round of each pull request in the now.

## Related tickets

Issue #4876: review memories were taking seats from lived episodes, and Juniper had to pick a seat rule. She picked D, one memory per pull request. This does not close it. The 24-hour replay is still over the 15% bar. See Risks.

Issue #4463: the epic for putting code-review body changes into the letter and the sky. Patches 4 and 5 are the letter and the sky. The epic stays open until a live letter and a live `dig sky` are shown.

## What this changes

The now keeps one review memory per pull request, the latest round in the window. Earlier rounds stay stored, so the sky and the letter can still open them.

The day letter gains a section, `## Reviews of changes to my body`, when that Denver day has a brief that names a body part, leaves an atlas gap, or carries impact words. A tooling-only code record is left out. The twelve lines take the latest round of each pull request first, then earlier rounds if room is left. A code record is labeled `code record`. When the check dropped Orion's impact words, the line says `code record, impact refused` and adds the stored reason. An organ taken from the changed files is labeled that way, so it does not read as an organ Orion was shown.

`dig sky review_brief:rb:<pr>:<hex>` and the letter's own cite `rb:<pr>:<hex>` open the same short dossier. `dig sky experience:body_change_review:...` opens the experience. The Hub inner sky uses that same resolver.

A missing review-brief ledger now makes a field-note cite say the briefs are unread, instead of claiming no brief exists. The reminiscence eval's oracle follows the live rule for an `rb:` cite.

## What this does not do

It does not give reviews their own organ. One latest brief can still take memory's second seat when no consolidation row is there.

It does not delete earlier rounds. It does not post briefs to GitHub. It does not backfill old days. It does not wire attention. It does not change the chronicle: every written round is still an experience you can open.

It is not live. The running Hub and durable-runs still have the old now query and the old letter until they are deployed together.

## Summary

- The now query drops an older review round of the same pull request before it counts seats. Latest means a higher round number, then a later time, then a greater id.
- The day letter reads body-touching briefs for that Denver day, on or after 2026-12-06, and cites at most 12 as `[rb:...]`. Those 12 are the latest round of each pull request first, then earlier rounds. The flag `ORION_DAY_BODY_CHANGE_REVIEWS` defaults on. A refused impact prints the stored reason.
- The inner sky opens `review_brief:` and the review experience. The walk to the SQL mirror is by brief id, because the mirror's key is the turn id.
- The reminiscence oracle no longer applies the lived-record start date to an `rb:` cite. The field-note check says UNREAD when the ledger file is missing.

## Outcome moved

Seat rule, letter section, and sky dossier. The 24-hour seat bar in issue #4876 is not met. See Risks for the replay numbers.

## Current architecture

Each written review round becomes one `body_change_review` experience (PR #4812). The now takes the top rows of each kind, then gives every kind's best row a seat before any kind's second. Memory has two seats. A busy review kind was taking one of those from `memory_episode`.

The day letter is gathered in Hub (`orion/orion_day/gather.py`) and read back by durable-runs with a model that refuses unknown fields. The inner sky and `dig sky` share `orion/sky_trail/resolve.py`.

## Architecture touched

- Now candidates: `services/orion-durable-runs/app/temporal_self_store.py` and the replay in `scripts/body_now_mix_replay.py`. The python helper is `keep_latest_review_per_pr` in `orion/temporal_self/now.py`.
- Day letter: `orion/orion_day/gather.py`, `budget.py`, `day_input.py`, `brief.py`, and `orion/schemas/orion_day.py`. Hub flag in settings, `.env_example`, `scripts/main.py`, and `scripts/orion_day_order.py`.
- Sky: `orion/sky_trail/refs.py`, `resolve.py`, `hops.py`, `retention.py`, `verdicts.py`. Dig usage in `orion/dig/sky.py` and the dig README.
- Small held fixes: `orion/body_atlas/field_notes.py`, `orion/dig/__main__.py`, and the reminiscence oracle eval.

No new bus channel. No new experience kind. No migration.

## Files changed

- `orion/temporal_self/now.py`: keep the latest review round per pull request.
- `services/orion-durable-runs/app/temporal_self_store.py`: the same rule in the live now query, before the per-kind count.
- `scripts/body_now_mix_replay.py`: the replay uses the same rule, including its SQL check.
- `orion/schemas/orion_day.py`: a review line on the letter material. Empty by default so old letters still load.
- `orion/orion_day/gather.py`: read body-touching briefs for the Denver day.
- `orion/orion_day/budget.py` and `day_input.py`: the section and the `[rb:...]` cite.
- `orion/orion_day/brief.py` and Hub's day-letter desk: the on-by-default flag.
- `orion/sky_trail/resolve.py` and `hops.py`: open a brief and its experience.
- `orion/sky_trail/refs.py`, `retention.py`, `verdicts.py`: the new ref kind, and the two verdict words.
- `orion/body_atlas/field_notes.py` and `orion/dig/__main__.py`: UNREAD when the ledger file is missing.
- `orion/body_atlas/evals/run_reminiscence_source_truth_eval.py`: the oracle matches the live `rb:` rule.
- `docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md`: status line, patches 4 and 5 are in code and not live.

## Schema / bus / API changes

- Added: `BodyChangeReviewLetterV1` and `body_change_reviews` on the day-letter material. Sky ref prefix `review_brief`.
- Removed: the note that said the generic sky hop was fine for `body_change_review`.
- Renamed: nothing.
- Behavior changed: the now seats one review per pull request. The letter can cite briefs. `dig sky` opens them.
- Compatibility notes: the new material field defaults to an empty list, so a letter stored before this still validates. Hub writes the brief and durable-runs reads it with a model that rejects unknown fields. Deploy those two together. An old durable-runs will reject a brief that contains the new field.

## Env/config changes

- Added keys: `ORION_DAY_BODY_CHANGE_REVIEWS` (default `true`) on orion-hub.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: `services/orion-hub/.env_example`.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--all-keys orion-hub` added the key as `true`. `--check` exited 0. It recorded a dirty-HEAD note until this commit; re-run after the commit.
- skipped keys requiring operator action: none for this change. Pre-existing local values (weather, retro) were left as they were.

## Tests run

```text
.venv pytest orion/orion_day/tests/test_body_change_reviews_letter.py \
  orion/sky_trail/tests/test_review_brief_sky.py \
  orion/sky_trail/tests/test_coverage_and_relations.py \
  orion/sky_trail/tests/test_refs_and_model.py \
  orion/sky_trail/tests/test_resolve.py \
  orion/body_atlas/tests/test_field_notes.py \
  services/orion-durable-runs/tests/test_review_brief_one_per_pr.py \
  orion/orion_day/tests/test_gather.py \
  orion/orion_day/tests/test_budget.py \
  orion/orion_day/tests/test_organ_roundup_letter.py \
  orion/temporal_self/tests/test_body_change_review_source.py \
  services/orion-durable-runs/tests/test_body_change_review_temporal.py \
  -> pass (the postgres case in the temporal file skipped, no disposable DSN)
services/orion-hub pytest tests/test_orion_day_order.py -> 14 passed
```

A read-only check of the new now SQL against the live database matched the python pick for one hour (`check-sql ok`, 2026-12-11). That ran the query text through `scripts/orion_sql_read.py`. The durable-runs process is still on the old query until deploy.

After Orion's second review, the letter and sky tests were run again (31 passed), including the distinct-pull-request cap and the stored refusal reason.

## Evals run

```text
python orion/body_atlas/evals/run_reminiscence_source_truth_eval.py -> PASS
(24 cases, and each mutation was caught)
```

No new letter-quality eval. The letter change is pinned by the gather test (two body-touching briefs in, the tooling-only record out, and the words "code record"). A live letter has not been generated.

## Docker/build/smoke checks

```text
No image build. Deploy is Juniper's, from the clean primary main checkout, after merge.
Not during the 08:30 Denver letter.
```

## Review findings fixed

- Finding: opening a missing `review_brief:` crashed, because the sky's retention table had no row for that kind.
  - Fix: a missing brief is treated as never stored, same as an organ name.
  - Evidence: `orion/sky_trail/tests/test_review_brief_sky.py` passes.
- Finding: the sky relation scan read a comment and a function call as table names.
  - Fix: the brief query selects the two body-map columns, and the comment no longer says FROM.
  - Evidence: `orion/sky_trail/tests/test_coverage_and_relations.py` passes.
- Finding (Orion's first review of this pull request): a letter cite `[rb:…]` was not a sky ref, so the inner sky could not open it.
  - Fix: `rb:<pr>:<hex>` resolves to the same dossier as `review_brief:rb:<pr>:<hex>`.
  - Evidence: `test_the_letter_cite_opens_the_same_brief`.
- Finding: a refused impact and a review that wrote no impact both read as `code record`.
  - Fix: the letter line and the sky dossier say `code record, impact refused` when the mirror kept `refused_impact`, and they append the stored `refusal_reason`. The three-way mark in `cited_brief_marks` stays on issue #4884. The fence rules are already in the round-up note, so they were not copied in again.
  - Evidence: `test_a_refused_impact_is_named_on_the_code_record_line` and `test_the_letter_cite_opens_the_same_brief`.
- Finding (Orion's second review): newest-first 12 lines on 2026-12-09 covered 7 of 37 pull requests.
  - Fix: the 12 slots take the latest round of each pull request first. Earlier rounds fill slots that are left. The cap stays 12. Latest is a higher round number, then a later time, then a greater brief id, the same order as the now.
  - Evidence: `test_twelve_slots_name_twelve_pull_requests_before_a_second_round` and `test_a_higher_round_leads_and_the_line_says_where_the_organs_came_from`.
- Finding (Orion's third review): a letter organ name did not say it came from the changed files. Live, every prompt map is empty, so every named organ is write-time.
  - Fix: a write-time organ is `Organs (from changed files)`. A prompt-time organ is `Organs (from the map I was shown)`. The sky dossier uses the same words.
  - Evidence: `test_a_higher_round_leads_and_the_line_says_where_the_organs_came_from` and `test_review_brief_opens_the_mirror_and_points_at_the_field_note_command`.
- Finding: CI failed because the letter imported the review-brief ledger module, and because the letter and the sky named the dropped-words column. That column's text is only for the field-note packet.
  - Fix: the letter keeps its own copy of the cutoff instant. The line and the sky say `impact refused` from `refusal_reason`, and they do not read the dropped words.
  - Evidence: `tests/test_organ_names_partition.py` and `test_only_the_packet_prints_read_refused_words` pass.
- Finding: a missing `ledger_exists` key was treated as the ledger being present, so a bad cite could say no brief exists.
  - Fix: a missing key says the briefs are unread.
  - Evidence: `test_a_missing_ledger_exists_key_counts_as_unread`.

## Restart required

From the clean primary checkout of main, after this merges, and not during the 08:30 Denver letter. Hub and durable-runs together. Hub writes the new letter field. Durable-runs reads it, and durable-runs is where the now query lives. The inner sky is in the Hub image. `dig sky` follows the sandbox sync the deploy run already does.

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: high for the seat goal, low for the letter and the sky.
- Concern: issue #4876's check is that lived-episode frames stay within 15% of a world with no review memories. A read-only replay at 2026-12-11 10:00 UTC (72 hourly frames, 11948 stored rows, 98 reviews, reader prime) did not clear that at 24 hours. One-hour window, no reviews versus one-per-pull-request: episode frames 8 to 7 (12.5%, base 8). Twenty-four-hour window: episode frames 66 to 45 (32%). Against today's all-rounds behavior the 24-hour loss is 48 to 45 (6%). Collapsing also seats the remaining brief more often (24-hour brief frames 19 to 22), because a lower count wins the fair-ranking tie. In that same 24-hour replay the review was memory's second item in 16 of 72 frames after the collapse, and in 18 of 72 before it.
- Mitigation: issue #4876 stays open. This pull request does not say it fixes it. Option B (a separate organ) was not built. That remains Juniper's call if she wants the 24-hour bar. The real now query for the 24-hour frame ending 10:00 UTC, including the supersedes ranking, seated `body_change_review:rb:4976:bf2892a056` next to a consolidation row. That query is not what the running durable-runs process uses until deploy.
- Concern: not deployed. The letter, the sky, and the new now query are UNVERIFIED on the running system.
- Mitigation: the restart commands above. After deploy, `dig sky review_brief:<id>` on a live brief, and the next morning's letter, are the live checks.
- Issues opened: issue #5007 (the letter says more reviews existed, not how many or how many pull requests). The twelve-line order now prefers distinct pull requests. The exact counts are still that issue. Issues left open: issue #4876, issue #4463, issue #4877, issue #4884.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4984
