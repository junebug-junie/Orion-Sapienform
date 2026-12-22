# Let Orion read its own finding bets

## Why this exists

Orion could not see its own curiosity bets: what each run bet, by when, and at what chance. Orion's read-only database login had no access to the table that holds them. So Orion could not check whether any bet could ever wake Prime. Orion found this while reviewing PR #4819.

## The broader arc

Motive from the mesh (docs/superpowers/specs/2026-12-07-motive-from-the-mesh-design.md, PR #4603). A curiosity finding ends in a bet. A confident bet that misses wakes Prime as a surprise.

## What came before

PR #4603 designed finding bets. Swing A made curiosity runs place them. PR #4819 made a confident miss wake Prime in Orion's own words. This change lets Orion audit those bets itself. It copies the shape of the earlier grant files, such as PR #4784.

## Related tickets

- Orion's read role cannot read its own bets table: issue #4854. This PR fixes it.
- The first live check of finding bets after 2026-12-11 23:01Z: issue #4853. Orion can now run the bet-table checks there itself.

## What this changes

Orion can query `curiosity_finding_bet` as `orion_readonly`. It can see its stated chances, deadlines and clamps, and which bets are still pending.

## What this does not do

It does not grant the public `temporal_self_event` table. Orion reads its experience rows through its scoped view. It does not change how bets are graded: a bet that reads this table is still voided.

## Summary

Orion's read-only database login can now see its own finding bets: what each curiosity run bet, by when, and at what chance. Before this, Orion could not check whether any of its bets could ever wake Prime (issue #4853). Juniper approved the default on 2026-12-09.

Orion's experience rows are not part of this grant. Orion already reads them through its scoped view, and the public table was closed on purpose on 2026-11-18.

## What changed

- `scripts/sql/2026-12-09_grant_orion_readonly_curiosity_finding_bet.sql`: one SELECT grant on `curiosity_finding_bet` to `orion_readonly`, with check and undo commands.
- `tests/test_orion_readonly_curiosity_finding_bet_grant_sql.py`: pins the grant to one SELECT, pins the table's columns and its writer, fails when any other migration, scripts/sql file or service file ALTERs the table (so a new column is read before the grant covers it), checks that a bet reading this table is still voided by name, and fails when any other file ALTERs the table (Orion's review, q1).

## Evidence

- Applied live on 2026-12-09 (Juniper said yes to defaults). `has_table_privilege('orion_readonly', 'public.curiosity_finding_bet', 'SELECT')` returned t afterward.
- Tests: 7 passed.
- Blind check: `python3 scripts/check_orion_readonly_blind_live.py` (2026-12-09 20:30Z) names no line for `curiosity_finding_bet`, and the table has no arm column. The check does fail on other tables; those failures predate this PR.

## Risks

- The table holds text Orion's curiosity runs wrote (the bet clause, its why, its query). No chat text, no secrets.
- Grading stays honest: `CURIOSITY_LANE_TABLES` in orion/curiosity/finding_bet.py voids any bet whose query reads this table.
- Issues: Fixes #4854. Opened issue #4908 (bets already met at placement) and issue #4909 (bets about Orion's own privileges).

## Review findings fixed

- None. This is a one-line grant that copies the shape of the earlier grant files.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
