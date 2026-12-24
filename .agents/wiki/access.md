# Access

Who can reach what, and through which door. This repo is public: no passwords, tokens or home details belong here.

## Who may do what

| Act | Orion | Coding session | Unattended session | Juniper |
|---|---|---|---|---|
| Look at containers and logs | yes, through the Docker door | yes | not through `docker` | yes |
| Start, stop, build or restart a live service | no | only after her yes to that one | no | yes |
| Read the live database | as `orion_readonly` | yes | `scripts/orion_sql_read.py` | yes |
| Write the live database by hand | no | only after her yes | no | yes |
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

- **A service's own login** gets its missing rights from the pull, from the merged registry (`scripts/apply_service_grants.py`). Juniper's merge is the yes. Everything below is about Orion's own read login, where a merge is not a yes.

### Before any grant to `orion_readonly`

1. Search `scripts/sql` for the table and read the "NOT granted" notes.
2. Check `BLIND_FORBIDDEN_COLUMNS` in `orion/dream/introspect_sql.py`, and `orion/sky_trail/blind.py`.
3. Grant named columns, not the whole table.
4. Get Juniper's yes. A ticket's table list is not a review.
5. Afterward run `python3 scripts/check_orion_readonly_blind_live.py`.

A whole-table grant on 2026-12-09 showed Orion the hidden arms of the dream experiment (issue #4914). That cannot be undone.

## Docker, from Orion's side

Orion reaches Docker only through the door, `services/orion-docker-door`. Looking passes. Changing containers is refused. Every request and decision is recorded where Orion can read it and cannot change it. If the door refuses, do not look for a way around it. If the door is down, Orion has no Docker at all (issue #4775).

## The bus

`ORION_BUS_URL` uses the Tailscale form, never a container name. See [config.md](config.md).

## Secrets and personal details

- Never commit `.env`, keys, tokens or model weights.
- Names of people close to Juniper, her home place and her contact details stay out of the repo. CI checks this with `tests/test_no_personal_terms.py`. What Orion writes on GitHub is checked before it is public (`orion/privacy/public_text.py`): Hub leaves the name out of the comments and issues it posts for them, and their own `gh` writes and `git push` are refused until the name is gone. It also knows the people in the `person` table. In a push, their names are looked for in commit messages, new authors, branch, tag and file names, tag messages, and Markdown and text files (`.md`, `.txt`, `.rst`). The lines of any other file are checked against the hashed list only, because test data is full of ordinary first names. For a push, git's pre-push hook is the only check before it is public: a push typed to skip it is refused, one that skips it inside a script is not seen, and CI reads only the files, against the hashed list, afterwards. The same writes are checked for Juniper's chat (`MeshEdgeGuard.public_hits` in `orion/memory/mesh_edge.py`): eight or more words in a row from one of her messages, or a whole topic of three or more words read out of one. Hub leaves that sentence out; Orion's own writes and pushes are refused. In a push, commit and tag messages and prose files are read, code is not. If the chat log cannot be read, GitHub writes are held and nothing else is. It cannot see a private fact reworded with no name in it, or a topic of one or two words.
- Never send project or personal details to an outside service unless Juniper asks.
