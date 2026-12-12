## Why this exists

Curiosity can finish a run with real evidence that something is broken, and that evidence stays inside the day's letter. Nobody opens a ticket. This design says the run itself files the GitHub issue.

## The broader arc

No broader arc found that already says curiosity files GitHub issues. I searched `docs/superpowers/specs/` for curiosity findings, and the issue list for curiosity filing a GitHub issue. The nearest work is the finding register, which labels a finding for attention and does not open work. This is a new decision on top of that.

## What came before

- PR #3437 labeled each finished curiosity finding and scored how new it was. This design does not use that label.
- PR #4711 made a finding end in a bet the world grades. This design does not turn the finding into a bet. It files an issue from three lines the run writes.

## Related tickets

No ticket this change closes or depends on. I searched open and closed issues for curiosity filing a GitHub issue and found none.

## What this changes

A person reading the repo can see the decision: when a curiosity run ends with three lines (what is wrong, the evidence, and how to check the fix), Hub files one GitHub issue, or comments if that evidence is already open. The day letter gets one line with the issue number. Nothing on the running system changes in this pull request. It is a design document only.

## What this does not do

It does not build the filer. It does not let the finding-register judge open issues. It does not post the whole journal to GitHub. It does not run the open dressing eval on the judge (issue #3435). It is not verified on the running system.

## Summary

- Adds `docs/superpowers/specs/2026-12-11-curiosity-files-issues-design.md`.
- The curiosity run files. The judge does not, and its label is not read.
- Filing happens only when the reply ends with a `## Board` block of three non-empty lines.
- Hub searches by an evidence hash, creates or comments, and the letter appends one line with the issue number.
- The first code patch ships with the flag off. No live GitHub post in that patch.

## Outcome moved

The decision is written down. Before, a broken-thing finding lived only in the curiosity write-up inside the day letter. After this document, the next patch has a bar, a table, a flag, and acceptance checks.

## Current architecture

Investigate and self-inquiry finish in Hub. The reply is journaled, then a background judge writes a label: philosophical, operational, or no finding. The day letter pastes the curiosity write-up into the day's record and the letter model writes the note. Hub can comment on pull requests with `ORION_GITHUB_TOKEN`. It does not open issues from a curiosity run.

## Architecture touched

Docs only. No service, contract, or config path changed.

## Files changed

- `docs/superpowers/specs/2026-12-11-curiosity-files-issues-design.md`: the decision and the bar for the next patch.

## Schema / bus / API changes

- Added: none in this pull request. The design names a future table, `curiosity_filed_issue`.
- Removed: none.
- Renamed: none.
- Behavior changed: none.
- Compatibility notes: the judge, the letter model, and the GitHub commenter stay as they are.

## Env/config changes

- Added keys: none. The design names a future flag, `HUB_CURIOSITY_FILE_ISSUES_ENABLED`, default false.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
No tests. This pull request adds a design document only.
```

## Evals run

```text
No evals. The design names the checks for the code patch. None of them ran.
```

## Docker/build/smoke checks

```text
No Docker. No running service changed.
```

## Review findings fixed

- Finding: the design said Hub does not open issues. `GitHubCommenter.open_issue` already does, and `_file_findings` uses it.
  - Fix: the spec now reuses `open_issue` and does not add a second POST.
  - Evidence: `services/orion-hub/scripts/session_roundup_loop.py` `open_issue` and `_file_findings`.
- Finding: `open_issue` returns `None` for a mesh refusal and for a token or HTTP failure, so the row could not tell them apart.
  - Fix: the spec changes that return into a url or a reason. Mesh reasons stay `refused`. The rest are `error`.
  - Evidence: the same method, read at the lines Orion named.
- Finding: a new table has no grant, and `orion_durable_runs` would not be able to read it for the letter.
  - Fix: the spec names `GRANT SELECT` for `orion_durable_runs`, the writers registry, and the role SQL. Hub still connects as the superuser, so it can insert without a grant to `orion_hub`.
  - Evidence: `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql` grants `orion_day_letter` to that role. `config/integration/postgres_table_writers.yaml` marks Hub `superuser_dsn: true` and gives Hub no `current_role`.
- Finding: the issue body did not say the three lines are model-written.
  - Fix: the body carries the same kind of UNVERIFIED triage line as `post_merge_issue`, and the title starts with `UNVERIFIED:`.
  - Evidence: `orion/session_threads/core.py` `post_merge_issue`.
- Finding: Orion's round 2. The motive law, a missing rate cap, closed issues being reopened, evidence that names nothing, a crash between create and insert, the test fake, the role grant, and a filing after the letter.
  - Fix: the spec cites `2026-12-07-motive-from-the-mesh-design.md`. An issue is the project lane, not a Prime concern. One new issue per Denver day. A closed hash is suppressed. Evidence must name a real path or a readable table. The row is pending before the POST. The next letter prints a filing the previous letter missed. The code patch updates the fake and `.env_example`. This pull request still changes no env key.
  - Evidence: Appendix A rule 5 of that design. `FakeCommenter.open_issue` in `services/orion-hub/tests/session_thread_fakes.py`. `live_tables: 409` in the writers registry. Orion's live check that `orion_durable_runs` exists and `orion_hub` does not.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the design is not built, so curiosity still does not file anything.
- Mitigation: the next patch is named, with the flag default off until one witnessed create.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5050
