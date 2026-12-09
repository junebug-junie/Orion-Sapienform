# Let Orion read its own finding bets

## Plain-language brief

Orion's read-only database login can now see its own finding bets: what each curiosity run bet, by when, and at what chance. Before this, Orion could not check whether any of its bets could ever wake Prime (issue #4853). Juniper approved the default on 2026-12-09.

Orion's experience rows are not part of this grant. Orion already reads them through its scoped view, and the public table was closed on purpose on 2026-11-18.

## What changed

- `scripts/sql/2026-12-09_grant_orion_readonly_curiosity_finding_bet.sql`: one SELECT grant on `curiosity_finding_bet` to `orion_readonly`, with check and undo commands.
- `tests/test_orion_readonly_curiosity_finding_bet_grant_sql.py`: pins the grant to one SELECT, pins the table's columns and its writer, and checks that a bet reading this table is still voided by name.

## Evidence

- Applied live on 2026-12-09 (Juniper said yes to defaults). `has_table_privilege('orion_readonly', 'public.curiosity_finding_bet', 'SELECT')` returned t afterward.
- Tests: 6 passed.

## Risks

- The table holds text Orion's curiosity runs wrote (the bet clause, its why, its query). No chat text, no secrets.
- Grading stays honest: `CURIOSITY_LANE_TABLES` in orion/curiosity/finding_bet.py voids any bet whose query reads this table.
- Issues: Fixes #4854.

## Review findings fixed

- None. This is a one-line grant that copies the shape of the earlier grant files.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
