# Access

Who can reach what, and through which door. This repo is public: no passwords, tokens or home details belong here.

## Who may do what

| Act | Orion | Coding session | Unattended session | Juniper |
|---|---|---|---|---|
| Look at containers and logs | yes, through the Docker door | yes | not through `docker` | yes |
| Start, stop, build or restart a live service | no | only after her yes to that one | no | yes |
| Read the live database | as `orion_readonly` | yes | `scripts/orion_sql_read.py` | yes |
| Write the live database by hand | no | only after her yes. She gave a standing one for [Orion's read grants](#grants-to-orion_readonly) | no | yes |
| Open a pull request | yes | as a draft | as a draft | yes |
| Merge a pull request | no | **no** | **no** | yes |
| Run `sudo` | no | no, print it for her | no | yes |

"Unattended" means `claude -p` and the review keep-up runs. They have nobody to ask, so they leave the act undone and say so.

## Hosts

Last checked live: 2026-12-16 UTC (the circe, carbon-x1 and pan-1 logins and paths). Dates on this page are UTC, the clock the hosts run on. Change the date when you check again.

| Host | Login | Repo path |
|---|---|---|
| athena | local | `/mnt/scripts/Orion-Sapienform` (primary checkout) |
| circe | `ssh circe@circe` (plain `ssh circe` is refused) | `/mnt/scripts/Orion-Sapienform` |
| carbon-x1 | `ssh juniper@carbon-x1` | under the home folder, not `/mnt/scripts` |
| pan-1 | `ssh pan-1@pan-1` | sensor boards |

- hecate is on demand. Off is normal for it.
- `config/biometrics/node_catalog.yaml` is the record of hosts. Read GPU facts live; notes go stale.
- ssh lands in the home folder. Use `git -C <path>`.
- The deploy permission hook is on athena only (circe checked 2026-12-16 UTC; issue #5144). The rule is the same on every host: ask first.

## Database

- **Evidence reads:** `python3 scripts/orion_sql_read.py "<one SELECT>"`. It sees exactly what Orion sees, so Orion can rerun your number.
- **"Permission denied"** means Orion cannot see that table. Report it as "cannot check" and name the grant that would open it. Do not switch to a wider role to get around it.
- **New stored data** goes over the bus to `orion-sql-writer`. A service that writes to Postgres directly needs a stated reason.

- **A service's own login** gets its missing rights from the pull, from the merged registry (`scripts/apply_service_grants.py`). Juniper's merge is the yes. Everything below is about Orion's own read login. The pull never grants to it: a coding session applies the merged file.

### Grants to `orion_readonly`

Juniper gave a standing yes on 2026-12-23: a coding session applies merged read grants for Orion without asking her each time. It covers a header that says only "WAITS FOR JUNIPER'S YES". Any other condition in the header still holds, such as "apply after" another file. If the header gives a reason to wait for her, ask. The checks still come first.

1. Search `scripts/sql` for the table. Look for a note or a `REVOKE` that keeps it closed ("NOT granted", "stays closed").
2. Check that it is not blind: read `orion/blind_registry.py`. It lists every randomized experiment and the columns that tell its arm. Then look at the table itself: a column nobody listed may still give an arm away. A new experiment goes on that list in the same pull request. `tests/test_blind_registry.py` fails for most new random draws until they are on it, but not for all, so do not wait for it.
3. Grant named columns, not the whole table.
4. Wait until the file is merged. Then apply it: `python3 scripts/apply_orion_readonly_grant.py scripts/sql/<file>.sql`. A ticket's table list is not a review.
5. Read the next line of the full blind check. It runs every 2 hours from cron and at each deploy; its lines are `BLIND_GATE ...` in `/mnt/scripts/Orion-Sapienform/logs/orion-readonly-blind-gate.log`, and in `~/.orion/post_pull_rebuild.log`. What the line means is below. A newest line over 2.5 hours old means the check is not running. If a line says `failed`, read what that means below, and tell Juniper. Taking the grant back is a separate write and needs her yes. Do not run the full check by hand while she chats: it reads the whole database and may slow the GPU pool.
6. Tell Juniper what Orion can read now.

`.venv/bin/python scripts/apply_service_grants.py --readonly-report`, in the primary checkout, lists the merged files that are not live, however old.

**Stop and ask her first** when the file:

- touches a blind experiment: its arms, or anything step 2 names. If you are not sure whether it is blind, ask;
- opens something that a note or a `REVOKE` keeps closed;
- does more than let `orion_readonly` read. A new view with named columns, made only for this read, is fine. Replacing a view that exists, a whole-table grant, a write right, a grant to another login, or any other statement is not.

The apply script refuses the third kind by itself. It also refuses anything that reads a table on the list in step 2, directly or through a view, even an `orion_scope` view that hides the blind part. It does not see a blind column that is not on the list, or a note that keeps something closed, so read the file. It goes by table on purpose: columns nobody listed have given the arm away before. When an experiment ends, take its table off the list.

For a refused file, first run it without the flag: that prints the reason and changes nothing. Then ask her through the prompt: `ORION_DEPLOY_ASK="<what Orion could read, and why it was refused>" python3 scripts/apply_orion_readonly_grant.py <file> --ask-juniper`. The deploy permission hook then shows her a yes/no question, as for a deploy. A question counts for one run: the script refuses unless the hook can read the file and the sentence in the command that is running, so an earlier question does not carry over. Outside a Claude session she types `yes` at a terminal; a session never types it for her. A cron job or any other runner is refused. Her yes runs the file as written, with two limits. A file that would let Orion select a listed blind column under its own name is still undone. So is one that opens a table whole: name the columns. Four things are not caught: a view that renames a blind column; a listed column on a view that has another name than its table; a view that stops hiding an arm inside a JSON column (`meta`, `payload_json`, `features_at_close`); and a view that stops blanking a column on an experiment's own rows (`by_row` in the registry). The live check sees the last two within 2 hours, after Orion could read them. A file that puts work off until after the last check is refused where the script can see it; it looks again right after the commit, and exit code 4 means the file opened something blind to Orion: tell Juniper at once. It names only what was not readable before the file; what was is printed as a note. Code 5 means the file was applied and that look could not be done: run `scripts/check_orion_readonly_blind_live.py --columns`. Codes 1 and 3 mean nothing was granted. The look comes after every file, also under the standing yes. The live check also fails on any `SECURITY DEFINER` function Orion's login can call, whoever made it (`owner_rights_function`). A file that makes a `SECURITY DEFINER` function is refused too, because it can hand out a blind value under any name. The last check reads the catalog for one, so building the words inside a `DO` block does not get past it. Say so in the question when the file makes or replaces a view. Leave `$` and backticks out of the sentence: the shell changes them, and the script then refuses. Some files are refused even with her yes, because the script cannot keep them in one transaction it can undo: psql commands, their own transaction control beyond one `BEGIN;` and `COMMIT;`, and quoting it cannot follow. A file that takes a read away from Orion is refused too.

**A file that is not merged yet** goes only through her prompt. Use it when a service in an open pull request reads a new `orion_scope` view, because the view must be live before the merge. Push the branch, then add `--pr <n>` after `--ask-juniper`. The question tells her that the file is not merged, and names the pull request and the version of the file. The script takes only the copy that is on that open pull request in this repo. Every refusal above still holds, and the standing yes never covers it. If the file changes afterwards, apply it again: `gh pr ready` is refused while the live version is another one. If the pull request closes without a merge, Orion keeps the read until someone takes it back. `python3 scripts/check_ready_to_pull.py` names such a grant ("Left open") with the commands. The session that owned the pull request is told, and so are new sessions. Taking it back is a live write: Juniper's yes first.

Each applied file leaves a row in `orion_read_grant_applied`: the file, its text id, the time, and by whose yes. Orion can read it since 2026-12-26 05:30Z (issue #5870). The question Juniper was asked is not in it, because it may describe something blind; it is in `~/.orion/applied_grants.log`. A grant applied by hand with `psql` leaves no row.

The standing yes covers nothing else: no other database write, migration, merge or deploy. An unattended session does not use it.

#### What a `BLIND_GATE` line means

`ok` means: no blind column or arm key **with a name the check knows** is readable, and every grant is written in a file. It does not mean that nothing blind is readable. A blind value that is not in `orion/blind_registry.py` does not turn it red. It also skips JSON kept in text columns.

`known_open` counts names that are listed as blind and that a view shows today, waiting on a decision of Juniper's (`KNOWN_OPEN` in the script). There are none now. Three experiments whose arm Orion can read are in `OPEN_EXPERIMENTS` in the registry, each with the reason. The line names them in `arms_known`, with any experiment whose view hides the arm but whose rule still gives it away. `ok` does not make Orion blind to those: do not treat Orion as blind when you compare their two sides. `known_arms()` in the registry says how each is known.

- `columns`: JSON columns Orion can read, searched for arm keys. `rows_read`: rows searched, a sample and not the whole table.
- `hidden`: columns of closed tables that no read view shows. `uncovered`: closed tables a view uses only as a filter. Both are known gaps in what Orion sees, not leaks, and neither fails the check.
- `retried`: columns that needed a second try. The second try gets 70 seconds instead of 20, because a busy disk can make the first one too slow. No read starts, first or second, unless it fits in 480 seconds in all, so these reads end in time. The few reads after them are not counted. `assessed`: view definitions it could read.

`failed` stops the standing yes when a label may be readable, or when the check could not tell. These kinds stop it (`LABEL_KINDS` in the check script): `arm_column`, `arm_key`, `blind_mark`, `fallback_text`, `fallback_view`, `new_column`, `owner_rights_function`, `row_mark`, `table_reopened`, `unswept`, `view_unstripped`. One of them in `kinds=` is enough. A line that is not `ok` and has no `kinds=` stops it too: `reason=db_unreadable`, a crashed check, or `skipped`. So does a line over 2.5 hours old. A `failed` line with only other kinds, such as `grant_missing` or `unnamed_grant`, does not stop it. Most of those are about grants. Four are not: `choice_view`, `naming_view`, `reading_view` and `reading_values` can also mean that a view could not be checked. The next run is at most 2 hours away.

- `grant_missing`: a table that a grant file opens is closed. `grant_column_missing`: the table is open, but a column its grant file names is not. Apply the file again.
- `new_column`: a table that is open whole got a column nobody has looked at (issue #5869). If it tells no arm, add it to `config/orion_readonly_open_columns.txt`. If it does, close the table and tell Juniper.
- `arm_column`, `arm_key`, `table_reopened`, `view_unstripped`, `row_mark`, `blind_mark` or `fallback_text` anywhere in `kinds`: Orion may be reading a label now. The next session start reports it after one line. Tell Juniper at once.
- `unnamed_grant`: Orion can read a table that no grant file in the checkout names. Often the grant is newer than the last pull: look for its file on `origin/main` first. If no merged file names it, tell Juniper.
- `unswept`: a column was not finished in time, twice, or the 480 seconds ran out before it was read. `--columns` says which; the line does too when `unswept` is its `reason`. It says nothing about a leak. Session start reports it after two such lines in a row. One alone reaches nobody unless a session reads the log.

A table over 1 GB gets a smaller sample, in up to 70 seconds: about 12 MB of its newest rows (at least 300, at most 5,000; none on purpose when the check finds no time column it can use) and 300 sampled ones. A smaller table gets up to 7,000 rows in 20 seconds. So growth makes the check thinner, not red: `rows_read` drops. **Past 1 GB an `ok` line says only this about a table: those rows held no label.** `orion_turn_step` passes 1 GB in January 2027. Its rows are light, so it still gets 5,000, more than arrive between two runs. A table with heavy rows gets 300, and most of its new rows may go unread: `--columns` prints the rows read for each column, and `newest_by`: the time column it went by, or `none`. `cognition_traces` and `orion_biometrics_summary` have `none`, so an `ok` speaks for 300 sampled rows of each of their columns.

Who may write the line: the cron runner and the deploy script. Nothing signs it. The apply script believes the newest `BLIND_GATE` line in `~/.orion/post_pull_rebuild.log`, or in the file `ORION_REBUILD_LOG` names, so any process of the host user could write a false `ok`. That folder is not mounted in Orion's containers. A false `ok` skips only this one test: the file must still be merged, and the apply script still looks for blind columns before and after the commit. Orion's copy of the lines is `/mnt/scripts/Orion-Sapienform/logs/orion-readonly-blind-gate.log`. Nothing decides from the copy.

A whole-table grant on 2026-12-09 showed Orion the hidden arms of the dream experiment (issue #4914). That cannot be undone.

## Docker, from Orion's side

Orion reaches Docker only through the door, `services/orion-docker-door`. Looking passes. Changing containers is refused. Every request and decision is recorded where Orion can read it and cannot change it. If the door refuses, do not look for a way around it. If the door is down, Orion has no Docker at all (issue #4775).

## The bus

`ORION_BUS_URL` uses the Tailscale form, never a container name. See [config.md](config.md).

## Secrets and personal details

- Never commit `.env`, keys, tokens or model weights.
- Names of people close to Juniper, her home place and her contact details stay out of the repo. CI checks this with `tests/test_no_personal_terms.py`. What Orion writes on GitHub is checked before it is public (`orion/privacy/public_text.py`): Hub leaves the name out of the comments and issues it posts for them, and their own `gh` writes and `git push` are refused until the name is gone. It also knows the people in the `person` table. In a push, their names are looked for in commit messages, new authors, branch, tag and file names, tag messages, and Markdown and text files (`.md`, `.txt`, `.rst`). The lines of any other file are checked against the hashed list only, because test data is full of ordinary first names. For a push, git's pre-push hook is the only check before it is public: a push typed to skip it is refused, one that skips it inside a script is not seen, and CI reads only the files, against the hashed list, afterwards. The same writes are checked for Juniper's chat (`MeshEdgeGuard.public_hits` in `orion/memory/mesh_edge.py`): eight or more words in a row from one of her messages, or a whole topic of three or more words read out of one. Hub leaves that sentence out; Orion's own writes and pushes are refused. In a push, commit and tag messages and prose files are read, code is not. If the chat log cannot be read, GitHub writes are held and nothing else is. It cannot see a private fact reworded with no name in it, or a topic of one or two words.
- A coding session's own `gh` posts and its `git push` pass a check too (`scripts/hooks/public_text_gate.py`, issue #6053): private names, and words from Juniper's chat, her card answers or Orion's memories. In a push it looks for those words in commit messages, for chat words in Markdown and text files, and for names in both. Git's pre-push hook runs it; `scripts/install_git_safety_hooks.sh .` puts that hook in place. It leaves Orion's pushes to their own check. Words that only files and coding sessions must not hold are in `config/privacy/personal_terms_files.sha256`; the main list also cleans Orion's town memory and notes. Words that already stand in a file on main are let through. Put the text in a file and use `--body-file`: text built when the command runs is refused. It does not see what Juniper types to a coding session, reworded text, or a post made inside a script, so read what you post. Override, Juniper's call only: `ORION_ALLOW_PUBLIC_TEXT=1 gh ...`.
- An edit on GitHub keeps the old version where readers can open it. Only the web page can delete it, one version at a time.
- Never send project or personal details to an outside service unless Juniper asks.
