# Curiosity replica disagreement baselines

Each JSON file here is one live run of `run_disagreement_eval.py`. `test_checked_in_baselines_are_complete_served_and_arm_blind` checks every file.

## What a baseline measures

- **Agreement with authored frames.** The 16 frames in `fixtures/disagreement_cases.json` are hand-written (see the file's `evidence` field). No run, outcome or digest is sampled from live rows. `notes` and prior `answers` are empty, so a duplicate question is judged without the answer history the live replica gets. A baseline does not measure judgment about Orion's actual state.
- **One judging seat, one draw per case.** A single run at temperature 0.3 gives no band. `0/8` wrong is consistent with a true rate well above zero.
- **Not the production decode path.** `call` says what the run did. `production_call` says what the live replica does (route `prime`, over the bus, `return_json`). The eval goes through the gateway's HTTP passthrough, which skips the Strata JSON repair and retry (issue #5580), and leases at background priority.
- **Not scout-finding review.** Every case goes through `build_reply_frame` (the replica judging Prime's queued question). Replicant review of scout findings (design step 7b) needs its own frame and cases.

## Which number is the judgment baseline

Read `disagreement_rate_parsed` and `false_disagreement_rate_parsed` for judgment, with `parse_errors` beside them. The unparsed rates count a serialization failure as a miss, so they move when the gateway's JSON handling changes.

## A failed parse

`finish_reason` and the whole `raw_text` are kept on a failed case, so truncation at `max_tokens` (`length`) can be told from malformed JSON. Files written before that field existed have `null` there.
