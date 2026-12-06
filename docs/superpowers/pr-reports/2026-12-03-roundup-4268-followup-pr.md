# PR report: Orion round 4 on PR #4268 (follow-up, PR #4268 is merged and live)

## Summary

- The read-only GitHub guard's refuse message now names the rule that fired: api-tail scan, unknown subcommand, non-allowlisted group, non-allowlisted verb, git push, curl write, or another client (Q5).
- A round-up turn may now grep or cat text that quotes gh commands. A command made only of plain text readers (cat, head, tail, grep, egrep, fgrep, rg, wc, nl, cut, uniq, ls) skips the gh scan, but only when it holds no shell syntax that could run code (Q5).
- Each `durable_run_sweep_window` line also logs the pool's free connections at the sweep's start, and how much queueing happened between the last sweep and this one (Q4).
- Issue #4269's live check gets absolute UTC times, a Hub-restart rule, a curl-free health recipe, and a journald retention warning (Q1-Q3, issue comments).
- Issue #4296 now lists only the escaped / quoted / variable gh forms; `bash -c` and `eval` are covered on main. New issue #4362: no alarm watches the checkpoint pool (Q6).
- Orion's first review of this PR (r1): a read-only round-up turn now refuses common shell writes to protected paths (the gh shim, system and PATH directories, /app where this hook lives, .git and shell dotfiles, devices like /dev/tcp, and paths built at run time). Reader flags on the fast path are now an allowlist per reader. The shim mount is tested to stay read-only. Commits e5c8735d0 and 0e839f9b6.
- Orion's second review (r2): the write rule no longer refuses ordinary round-up commands. `cd` only moves the directory a relative path is read against. The protected set is narrowed to what outlives a turn: the hook's own directory (/app/orion/fcc) and code it imports, PATH and library directories, /etc, home dotfiles, .ssh, gh and git config, Claude settings files, .git/hooks and .git/config. Symlinks are followed. patch, git apply, git config, tar -x and the symlink swap are now seen. Heredoc bodies are data; a body fed to a shell is checked.
- 1475 Bash commands from 188 live round-up turns are a test fixture (`orion/fcc/tests/fixtures/roundup_bash_commands.json`, tokens and addresses redacted, checked against the mesh-edge guard). Replayed from the turn's own directory, none is refused except 4 named ones: 3 python snippets that hold gh command strings, and `gh co` (an alias for `gh pr checkout`).
- gh's global flags (-R, --repo, --hostname) are read before the subcommand; `gh auth status` and `gh alias list` are allowed. echo/grep/diff/git-read arguments are data, not calls. The gh api write scan stops where bash ends the command (r2 Q6).
- Harness-governor logs `fcc_mesh_edge_refused corr=... rule=...` for every refusal (r2 Q5).

## Outcome moved

- A refused round-up turn learns which rule refused it, so it can change the command instead of guessing.
- Orion's round-up turns can read the guard's own test file again (live 2026-12-03 a grep of it was refused).
- Round-up turns stop being refused for notes in /tmp, probes of the hook in /tmp, SQL heredocs, and labelled echo output (r2 corpus: 107 refusals under r1, 4 now).
- A refusal is now visible on the harness side: `docker logs orion-athena-harness-governor | grep fcc_mesh_edge_refused` (after deploy).
- Off-sweep pool queueing (all 25 live queue events were outside the sweep windows) gets a number per window.

## Current architecture

`orion/fcc/mesh_edge_hook.py` runs before every Bash call in FCC turns. In read-only mode (session round-up turns) it refused any command where a `gh` word appeared outside its read allowlist, or where `gh api` was followed anywhere later by a write method or field. The refusal text was one fixed sentence. `services/orion-durable-runs/app/runner.py` logged each sweep's pool counter growth and end state only.

## Architecture touched

- `orion/fcc/mesh_edge_hook.py`: `read_only_reason()` (rule name), `_reads_text_only()` (fast path, read-only mode only). `is_github_write` is unchanged, so normal turns still run the mesh-edge text check.
- `services/orion-durable-runs/app/runner.py`: `sweep_window(..., previous_end)` adds `pool_available_start`, `requests_waiting_start`, `requests_queued_between`, `requests_wait_ms_between`.

## Files changed

- `orion/fcc/mesh_edge_hook.py`: rule names, text-reader fast path.
- `orion/fcc/tests/test_mesh_edge_hook.py`: allowed reader cases, bypass cases from review, rule-name cases.
- `tests/test_roundup_github_read_only_contract.py`: refusal message now has a rule suffix.
- `services/orion-durable-runs/app/runner.py`: start and between-sweep fields.
- `services/orion-durable-runs/tests/test_resume_sweep_own_saver.py`: new fields, first sweep, rebuilt pool.
- `tests/test_gh_shim.py`: the gh shim bind mount must stay `:ro` in Hub and harness-governor (r1 Q1).
- `orion/fcc/tests/fixtures/roundup_bash_commands.json`: the live round-up corpus (r2 Q2).
- `orion/harness/fcc_motor.py`: `_log_mesh_edge_refusals` (r2 Q5).
- `orion/harness/tests/test_fcc_motor_mesh_edge_refusal_log.py`: the log line carries rule and corr id.
- `_GH_KNOWN_GROUPS` gains `agent-task` and `preview`, so PR #4366's cross-check passes whichever PR lands second.

## Schema / bus / API changes

- Added: log fields on `durable_run_sweep_window` (`*_start`, `*_between`). No schema, bus or API change.
- Behavior changed: read-only refuse message ends with `Rule: <name>.`. Plain text-reader commands are no longer refused in read-only mode.
- Compatibility notes: nothing parses the refuse text except tests (checked with a repo search).

## Env/config changes

- None. No `.env_example` changed.

## Tests run

```text
pytest orion/fcc/tests/test_mesh_edge_hook.py orion/harness/tests/test_fcc_motor_mesh_edge_refusal_log.py tests/test_gh_shim.py tests/test_roundup_github_read_only_contract.py -q -> 449 passed (r2)
pytest orion/harness/tests -q                                                       -> 978 passed
pytest orion/fcc/tests -q -> 2 failures, both outside this PR (test_claude_spawn_sites_inventory: scripts/check_cortex_routing.py on main; test_fcc_agents_json_...: agents json on main)
Live corpus replay (1823 unique round-up commands, cwd /mnt/orion-fcc/repo, HOME=/root): r1 code refused 107, this branch refuses 4 (named in the fixture)
cd services/orion-durable-runs && pytest tests/test_resume_sweep_own_saver.py -q                 -> 8 passed
Reviewer's bash probe (21 commands run in real bash with stub gh/git/curl): 0 regressions vs main
```

## Evals run

```text
None. The guard has no eval harness; its tests are the gate. The sweep fields are judged live by issue #4269.
```

## Docker/build/smoke checks

```text
Not run. Log-only and hook-only change; durable-runs and Hub pick it up on their next deploy.
```

## Review findings fixed

- Finding: the first fast path could be passed while bash still ran gh, git push or curl: `$'..'` quoting, a `#` comment hiding a quote, heredoc bodies, and a separator glued to a redirect (`;<`, `;>grep`). All five were refused on main, so they were regressions.
  - Fix: the fast path refuses any `$`, backslash, `#`, `<`, braces, backtick, `!` or control character before it tokenizes; a separator glued to a redirect; and a command that starts with a redirect. Commit ab94213bd.
  - Evidence: each bypass is a refuse case in `test_text_reader_fast_path_never_hides_a_call` / `..._push_or_curl`; the reviewer's probe reports 0 regressions.
- Finding: `is_github_write` took the fast path too, so the bypasses also skipped the mesh-edge memory-text check in normal turns.
  - Fix: only `read_only_reason` takes the fast path. Commit ab94213bd.
  - Evidence: `is_github_write` is byte-for-byte main's logic.
- Finding (second review): `rg --hostname-bin gh --hyperlink-format default x .` passed the fast path and ripgrep ran the named program; `> /dev/tcp/host/port` opened a socket; `> .git/hooks/x` could write gh text a later shell runs; `rg -z` starts decompressors.
  - Fix: the fast path rejects every redirect except `2>&1` and `2>/dev/null`, and rejects rg's `--pre`, `--hostname-bin`, `--search-zip` and any short-flag cluster holding `z`. Commit b2a7912d5.
  - Evidence: `test_fast_path_refuses_readers_that_start_programs_or_write_files`; the reviewer ran the hostname-bin case against a stub gh with no real binary on PATH.
- Not fixed, noted: a shell function or alias named `cat`/`grep` in the turn's environment would be trusted by name. Round-up turns run non-interactive bash with no aliases; main has the same trust for every command word.
- Finding (Orion r1 Q1): `cat notes.md > /usr/local/bin/gh`, `> .git/hooks/pre-commit`, `> /root/.ssh/authorized_keys` ran in a read-only turn.
  - Fix: `_protected_write_target` refuses redirects, tee, mv, rm, chmod, touch, cp/install/ln targets, dd of=, sed -i / perl -i, curl -o, wget -O, sort -o, tar -C and git -C into protected paths. It runs before the fast path. Commit e5c8735d0. The shim and gh.real mounts were already `:ro` (live `docker inspect`: rw=false); a test now keeps the shim mount `:ro`.
  - Evidence: `test_read_only_refuses_a_write_to_a_protected_path`, `test_orions_containers_mount_the_real_gh_beside_the_shim`.
- Finding (Orion r1 Q4): naming rg's dangerous flags one by one would miss the next one.
  - Fix: default-deny: each reader has a flag allowlist; any other flag leaves the fast path. Commit e5c8735d0.
  - Evidence: `test_reader_flags_are_default_deny`, `test_reader_flags_on_the_allowlist_keep_the_fast_path`.
- Finding (code review of r1): the write rule missed quoted command names (`t''ee`), prefixes (`sudo`, `env`, `timeout 5`, `X=1`, `if ...; then`, `{ ...; }`, `xargs`), `sh -c` / `eval` strings, `-t` glued and cluster forms, `//`, `/./` and `..` paths, `cd` before a relative write, globs and braces, and curl -o / wget -O / sort -o / tar -C / git -C. It falsely refused `sed -i 's/a$/b/' notes.md` and `rm -rf .pytest_cache`.
  - Fix: always tokenize; skip prefix words; check nested shell strings; read every `-t` form; normalize paths; treat a relative target after cd as unknown; refuse glob characters; skip the sed/perl script; protect a named set of dot paths. Commit 0e839f9b6.
  - Evidence: `test_protected_write_rule_sees_through_common_shell_forms`, `test_protected_write_rule_allows_ordinary_workspace_writes`.
- Not fixed, ticketed: the rule reads only command text, so a write from inside a program (python `open()`) or by `find -exec` is not seen. The turn runs as root and /app is writable. Issue #4374 (make the container the wall).
- Finding: a rebuilt pool restarts its counters, so a between-sweep gap could go negative.
  - Fix: a negative gap is left out. Commit ab94213bd.
  - Evidence: `test_sweep_window_reports_start_state_and_queueing_between_sweeps`.
- Finding (Orion r2 Q2): the r1 rule refused `cd /tmp && touch note.md`, `git -C /app status`, `tar -czf /tmp/x.tgz -C /app orion`, `touch /tmp/gh`; it treated every relative path after cd as protected and all of /app as protected.
  - Fix: cd resolves paths; the protected set is narrowed; git -C and tar -c -C are reads. Commit a49a259e1.
  - Evidence: `test_live_roundup_commands_are_not_refused` (1475-command fixture), `test_protected_write_rule_allows_ordinary_workspace_writes`.
- Finding (Orion r2 Q3, Q4, Q5, Q6): gh -R read as a subcommand; patch, git apply and the symlink swap passed; refusals left no harness-side record; the api scan ran past the command's end.
  - Fix: commit a49a259e1 (global flags, auth status, patch/git apply/ln/realpath, fcc_mesh_edge_refused log line, per-command api scan).
  - Evidence: `test_read_only_refusal_names_the_rule`, `test_patch_and_git_apply_read_the_files_the_diff_names`, `test_a_symlink_planted_earlier_is_followed`, `test_refusal_is_logged_with_rule_and_corr`.
- Finding (code review of r2): a49a259e1 opened bypasses: a comment ending in a backslash, an escaped space before #, odd heredoc end words, printf -v / echo > file / echo | cat | sh, ${x//;/} in a gh api call, a named pipe blocking git apply, tar -C<dir>, cd $(...).
  - Fix: commit 4e15cfa09. Also closed pre-existing forms: gh 'pr', \gh, gh 2>/dev/null pr, -X 'DELETE', curl DELETE/--request/--data-ascii, git "push", uniq IN OUT, git --output, sed -i -e<script>, curl --output-dir, tar -P.
  - Evidence: `test_read_only_refuses_reviewed_bypasses`, `test_protected_write_rule_reviewed_forms`, `test_a_named_pipe_does_not_block_the_hook`.
- Not fixed, ticketed: a command word held in a variable (`$G pr merge`), `git -c alias.p=push p` (issue #4296 comment); `sed 'w FILE'`, python open(), docker cp through the mounted socket, Write/Edit tools, normal turns (issue #4374 comment).

## Restart required

```bash
# Hub and harness-governor both run this hook; a recreate is a deploy, after merge only.
# After merge, from the primary main checkout (agent does the deploy after Juniper merges):
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

A durable-runs or Hub redeploy inside issue #4269's window does not reset it (journald keeps the lines); see the issue comment.

## Risks / concerns

- Severity: medium. Concern: the fast path is a new way past a security guard. Mitigation: it is an allowlist of readers that cannot run programs, it refuses any character where shlex and bash disagree, it is used only in read-only mode, and it has the reviewer's bypasses as tests.

## Risks / concerns

- Severity: medium. Concern: the fast path and the excused echo/grep text are ways past a security guard. Mitigation: both are allowlists, refuse any text the scanners cannot model (ANSI-C quoting, ${...} with separators, unbalanced quotes), and the gh shim refuses non-read gh calls at run time anyway.
- Severity: medium. Concern: the protected-write rule is a speed bump, not a wall. Mitigation: the shim mounts are `:ro`; /app is baked into the image, so a rewrite lasts until the container is recreated. The wall is issue #4374.
- Severity: low. Concern: 3 python snippets in the corpus that quote gh commands are still refused. The hook cannot tell a test string from a subprocess call; writing the probe with cat > file first works.
- Issues opened: issue #4362 (no alarm on the checkpoint pool), issue #4374 (round-up turns can rewrite the hook), issue #4399 (a GitHub token sits in plain text in harness-governor transcripts; needs Juniper to revoke). Comments: issue #4362 (sweep traffic cannot be excluded without a separate pool), issue #4374 (normal turns, Write/Edit, docker socket), issue #4296 (forms still open).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4364

🤖 Generated with [Claude Code](https://claude.com/claude-code)
