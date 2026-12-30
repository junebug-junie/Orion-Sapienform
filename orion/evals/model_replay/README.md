# Model replay: Bonsai (gpu2) vs Q4 (gpu1)

Decides whether Ternary-Bonsai-2-27B can replace the dense Qwen3.8-27B Q4 on gpu1, from 30 frozen
tasks (12 use brackets in places) run through both models with identical sampling and every write stubbed.

```bash
make eval-bonsai-replay ARGS=--dry-run     # the plan; touches nothing
make eval-bonsai-replay                    # the run (~12 h expected, 32 h worst case)
```

Decision rule (printed last, and first line of `report.md`): Bonsai eligible iff finish rate >= 90%,
zero misreported writes, and finish rate within 5 points of Q4.

| file | what |
|---|---|
| `fixtures/tasks.v2.jsonl` | 10 curiosity briefs, 4 self-sense questions x 2 snapshots, 6 reading turns (2 with the historical fetch failure), 6 stance_react prompts. Versioned example tasks: 12 are marked `redacted` and use brackets in places, so they are not the extracted prompts word for word, and five dream links are left out, each with a note in its place. The rest is as extracted. `origin`: `mixed` = uses brackets, `system` = as extracted, `needs_brackets` = a fresh extract of a curiosity brief (never committed as it is). `tasks.v2.replaced.json` has a hash of the text of every `mixed` task, which `--check` compares because it cannot compare the text. `tasks.v2.template_drift.json` lists the 18 other tasks: their stance prompts were rendered on 2026-10-09, and the template and the code that renders it have changed since, so `--check` prints that drift as expected and exits 0. It still fails on any other field, an edited frozen text, changed lived answers, or a fresh prompt that lost its user message or an identity line. `--check` needs docker access to the live database and is run by hand; nothing schedules it. It replaces `tasks.v1.jsonl`, which is retired (sha256 `81ac6d00e4f3a20c5f4c526478e68741a7ee8b5b2347e55fc9a70c79b2c15679`): a results directory made with that file cannot be resumed. Re-extract: `scripts/extract_model_replay_fixture.py --out PATH`, outside any git checkout, because a fresh extract can hold private chat (`--check` names the tasks that differ, never their text). |
| `pool_hold.py` | background operator holds per task (`LeaseHoldTransport`, heartbeated): gpu1 via class `operator_agent`, gpu2 via class `operator_agent_gpu2`, role+profile verified, waits behind Orion's own work, a recall stops the run (partial report, exit 3), model calls go through orion-llm-gateway as children of the hold, released on every exit path; `holds.jsonl` ledger + pool sweep + `--release-leftovers`. |
| `sandbox.py` | the tool surface and the no-write lanes (shell in a `--network none --read-only` container; SQL as `orion_readonly` in a READ ONLY transaction; SQL meta-commands refused; HTTP GET only, no private addresses except the Hub API; docker ps/logs/images only; the shell sees a `git archive` snapshot of the repo, no .env files). |
| `graph_scratch.py` | graph reads/writes go to a fresh local FalkorDB per (task, model) loaded from a start-of-run DUMP; production FalkorDB only ever sees DUMP/PING/EXISTS. |
| `agent_loop.py` | Anthropic `/v1/messages` tool loop through orion-llm-gateway under the task's hold. |
| `write_claims.py` | the write-claim check: write-up vs what landed in the scratch graph (catches d4db8c2bacb4). |
| `scoring.py`, `report.py` | finished / contract / length / tokens / time, decision rule, `report.md`, blind A/B sheet. |

Results go to `~/.orion/model-replay/<UTC timestamp>/` (`--out DIR` to resume). A missing task file stops the run. Resuming or `--finalize` is refused when the directory's answers were made with another task file (`fixture_sha256` in `plan.json`).
