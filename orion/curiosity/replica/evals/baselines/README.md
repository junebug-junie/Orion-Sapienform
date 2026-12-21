# Curiosity replica disagreement baselines

Each JSON file here is one live run of `run_disagreement_eval.py`. `test_checked_in_baselines_are_complete_served_and_arm_blind` checks every file.

## What a baseline measures

- **Agreement with authored frames.** The 16 frames in `fixtures/disagreement_cases.json` are hand-written (see the file's `evidence` field). No run, outcome or digest is sampled from live rows. `notes` and prior `answers` are empty, so a duplicate question is judged without the answer history the live replica gets. A baseline does not measure judgment about Orion's actual state.
- **One judging seat, one draw per case.** A single run at temperature 0.3 gives no band. `0/8` wrong is consistent with a true rate well above zero.
- **Not the production decode path.** `call` says what the run did. `production_call` says what the live replica does (route `prime`, over the bus, `return_json`). The eval goes through the gateway's HTTP passthrough, which skips the Strata JSON repair and retry (issue #5580), and leases at background priority.
- **Not scout-finding review.** Every case goes through `build_reply_frame` (the replica judging Prime's queued question). Replicant review of scout findings (design step 7b) needs its own frame and cases.

## Which number is the judgment baseline

Read `disagreement_rate_parsed` and `false_disagreement_rate_parsed` for judgment, with `parse_errors` beside them. The unparsed rates count a serialization failure as a miss, so they move when the gateway's JSON handling changes.

## Not the step 7b precondition

A `disagreement_rate_parsed` of 1.0 here does not show that a replicant can disagree in the sense design step 7b (issue #5159) needs before replicant review of scout findings is turned on. The frames are authored, the cases are reply-frame cases, there is one draw per case and the run is off the production decode path. Step 7b needs its own frame and sampled cases (issue #5594) and a production-path run (issue #5593).

## Where a call block comes from

The runner writes `call.recorded = "run_disagreement_eval.py at run time"`. The guard accepts any other value only for a file named in `BACKFILLED_BASELINES` in `run_disagreement_eval.py`, and that value must start with `back-filled`. A file check cannot prove a run happened. The receipt is the run's rows in `llm_call_usage` (route = the lane's work class, for example `operator_chat` for `--lane chat`).

## A failed parse

`finish_reason` and the whole `raw_text` are kept on a failed case, so truncation at `max_tokens` (`length`) can be told from malformed JSON. The guard requires both on every failed case, except in a back-filled file, which predates the fields and has `null` there. A run whose failed reply came back with no `finish_reason` cannot be checked in: the miss cannot be attributed, so run it again.

`2026-12-20-disagreement-chat-baseline.json` is the one back-filled file. Its failed case, `already_answered_dream_gap`, was not cut at the cap. Its usage row (matched by end time, about 0.35 s before each case's end) is 2026-12-20 21:08:02.22 UTC, `served`, 74 completion tokens against `max_tokens=500`. The run left 15 usage rows for 16 cases. The missing row is the first case's (`already_answered_edgeless_wp_read`, ended about 21:07:59.96), which parsed. Rerun:

```
python3 scripts/orion_sql_read.py "SELECT recorded_at, outcome, prompt_tokens, completion_tokens, duration_ms, served_by FROM llm_call_usage WHERE recorded_at BETWEEN '2026-12-20 21:07:30+00' AND '2026-12-20 21:09:30+00' AND route='operator_chat' ORDER BY recorded_at"
```
