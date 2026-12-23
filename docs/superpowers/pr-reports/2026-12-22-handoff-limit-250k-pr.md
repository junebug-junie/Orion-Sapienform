## Why this exists

Claude coding sessions are told to hand off so early that each new one spends much of its room re-reading what the last one knew. Juniper had 70 handoffs to follow on 2026-12-22, and one piece of work went through 19 sessions. The limit is one number in `orion/dev_universe/control/budget.py`.

## The broader arc

Claude Prime universe: a map and control plane for the many Claude sessions on athena, so long work passes from one session to the next without losing the thread (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`).

## What came before

- PR #5238 set the limit at 160,000 tokens and checked it after every tool call. This keeps the check and moves the number.
- PR #4807 built the handoff pages, the control plane and the hook. This does not change them.

## Related tickets

- Long sessions compacted before anyone told them to hand off: issue #5229, closed. It chose 160,000 from the lowest compaction seen, without separating idle sessions from working ones.
- A week after the deploy, someone checks how many idle sessions compacted without a note, with a number that says when to lower the limit: issue #5733.
- Blocking a compaction once, so a session can hand off first: issue #5255. This does not build it, but it would cover the cases listed below.

## What this changes

Coding tools only. A session is told to hand off at 250,000 tokens of context, not 160,000. Juniper should see fewer, longer sessions; roughly 40 to 50% fewer handoffs is an estimate, not a measurement. Nothing Orion runs changes.

## What this does not do

- It does not reach a session started in an older worktree. The hook reads the limit from its own checkout, so that worktree and its successors keep 160,000 until the branch merges main. 121 checkouts had the old number at review time. This was read from the code, not tested live.
- It does not warn a session that sits idle for about 54 minutes between 200,000 and 250,000 tokens. That session compacts with no context note.
- It does not change the typed-prompt budgets.
- It does not show that work quality improves. Re-reading and cost were measured; quality was not.
- It is not verified on the running system.

## Summary

- `CONTEXT_LIMIT_TOKENS` goes from 160,000 to 250,000.
- The reason and its evidence are in the comment beside it.
- Tests, the wiki, the README and the design spec name the new limit.

## Outcome moved

Room for work per session. Measured in transcripts from the last 7 to 8 days:

- Working sessions compacted at 362,864 tokens or more. Every lower compaction (201,192 and up) came after about 54 minutes idle.
- Since 2026-12-16, 29 idle compactions fell between 200,000 and 250,000 tokens. 22 of those sessions had already handed off. Under the new limit such a session gets no context note first.
- A successor starts at about 41,000 tokens. The median successor made its first edit at about 117,000.
- About two thirds of the first files a successor opened (median) were files its predecessor had already opened.
- A rough cost model puts 250,000 between 20% cheaper and 4% dearer than 160,000 for the same work, depending on how much is re-read.

## Current architecture

A hook runs on each typed prompt and after each tool call. Past the limit it adds a note that asks the session to hand off. It never blocks.

## Architecture touched

The one constant. The hook and the control plane both import it.

## Files changed

- `orion/dev_universe/control/budget.py`: the limit, and why
- `orion/dev_universe/tests/test_control_budget.py`, `test_control_server.py`: the new number, with room checked against the lowest working compaction
- `orion/dev_universe/evals/run_handoff_eval.py`, `tests/test_handoff_eval.py`: mean context tokens per kind of session; each compaction listed with its tokens, idle time and the line before it; idle compactions that lost a handoff counted apart, each judged by its own checkout's limit
- `orion/dev_universe/README.md`, `.agents/wiki/workflow.md`, `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`: the new number

## Schema / bus / API changes

- Added / removed / renamed: none
- Behavior changed: the note comes later. `context_share` on a context-triggered handoff now reads about 0.25, where it read 0.8 or more, because the guessed window is 1,000,000 past 200,000 tokens. It triggers nothing, but `mean_context_share` in `run_handoff_eval.py` does not compare across this change, so the eval now also prints `mean_context_tokens`. After the control plane restarts, a handoff from an older worktree between 160,000 and 250,000 tokens is recorded with its true token count but a blank `reason`, because the control plane judges it by its own limit.
- Compatibility notes: saved session state needs no migration.

## Env/config changes

None.

## Tests run

```text
pytest -q orion/dev_universe/tests
317 passed in 73.16s (0:01:13)
```

## Evals run

The count to compare after the deploy, `run_handoff_eval.py --compactions-since 2026-12-16T18:00:00Z`, under the old limit:

```text
{"compactions": 33, "sessions": 27, "told_by_context": 28, "told_by_prompts_only": 2, "untold": 3, "untold_sessions": 2, "missed_idle": 0, "missed_idle_unknown": 1, "told_but_ran_out": 0, "no_tokens": 0, "state_unknown": 0}
```

It says nothing about the new limit until sessions have run on it. The proposed line for lowering the limit is more than 10 `missed_idle` in the 7 days after the deploy (issue #5733).

Every automatic compaction of an interactive session since 2026-12-08, lowest first. Idle minutes run from the last message line of any kind, tool results included, not from the last typed prompt.

<details><summary>108 compactions</summary>

```text
2026-12-16T15:11:30.433Z 31ae9b31 tokens=201192 highest=371222 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=None handed_off=False
2026-12-09T12:38:42.236Z 32c9e361 tokens=201591 highest=201591 limit=160000 idle minutes=54.6 line_before=assistant:end_turn told=None handed_off=False
2026-12-17T03:49:31.958Z c8065a60 tokens=202430 highest=202430 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T02:00:38.783Z c73b8038 tokens=202617 highest=367562 limit=None idle minutes=54.4 line_before=assistant:end_turn told=None handed_off=False
2026-12-09T11:34:52.724Z 7a692377 tokens=203329 highest=203329 limit=160000 idle minutes=54.5 line_before=assistant:end_turn told=None handed_off=False
2026-12-08T09:30:41.039Z 448d7bff tokens=203493 highest=203493 limit=160000 idle minutes=54.5 line_before=assistant:end_turn told=None handed_off=False
2026-12-16T21:44:45.634Z ff9cfcbb tokens=203603 highest=203603 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T23:06:41.476Z f9ca1003 tokens=203821 highest=203821 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-22T09:46:54.844Z d16e5255 tokens=204627 highest=204627 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=False
2026-12-17T03:36:20.399Z 04b23ac4 tokens=204877 highest=204877 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T23:28:51.240Z 9bb84d94 tokens=205448 highest=367670 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=None handed_off=False
2026-12-09T12:15:25.905Z c8f11bc9 tokens=206279 highest=232026 limit=160000 idle minutes=54.7 line_before=assistant:end_turn told=None handed_off=False
2026-12-09T06:19:22.916Z 7333bdc7 tokens=206909 highest=206909 limit=160000 idle minutes=54.6 line_before=assistant:end_turn told=None handed_off=False
2026-12-15T04:53:13.850Z b9d7e58d tokens=207979 highest=207979 limit=160000 idle minutes=54.5 line_before=assistant:end_turn told=context handed_off=True
2026-12-09T16:25:46.422Z cf05e222 tokens=208094 highest=366987 limit=160000 idle minutes=54.7 line_before=assistant:end_turn told=None handed_off=False
2026-12-16T13:33:01.074Z 284f4869 tokens=208396 highest=208396 limit=160000 idle minutes=54.5 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T11:58:46.049Z dfaa3b94 tokens=208952 highest=208952 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-15T10:55:31.614Z 91508ce7 tokens=209158 highest=366245 limit=None idle minutes=54.5 line_before=assistant:end_turn told=prompts handed_off=True
2026-12-17T04:01:18.407Z 15cb786a tokens=209798 highest=209798 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T19:27:16.315Z e773f2a1 tokens=209897 highest=209897 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-09T09:54:11.997Z 1304500b tokens=209990 highest=209990 limit=160000 idle minutes=54.7 line_before=assistant:end_turn told=None handed_off=False
2026-12-16T18:09:23.985Z 744d11af tokens=210777 highest=210777 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-09T12:06:50.354Z f4ae0b0a tokens=210824 highest=210824 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=None handed_off=False
2026-12-22T19:52:20.871Z 60c14e76 tokens=210960 highest=210960 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T19:03:04.742Z ef9d060d tokens=211096 highest=211096 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-22T20:49:06.237Z 70349946 tokens=211584 highest=211584 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-09T16:36:01.916Z f97831cb tokens=214197 highest=214197 limit=160000 idle minutes=54.8 line_before=assistant:end_turn told=None handed_off=False
2026-12-15T21:46:05.149Z 39e04b4f tokens=217718 highest=217718 limit=None idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T17:44:28.484Z e1317b61 tokens=217966 highest=217966 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T21:56:22.800Z a8f47a45 tokens=218746 highest=218746 limit=None idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-22T19:58:40.723Z a59770bd tokens=220017 highest=220017 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-09T03:37:27.676Z 8e46b581 tokens=220549 highest=247094 limit=160000 idle minutes=54.9 line_before=assistant:end_turn told=None handed_off=False
2026-12-16T21:51:00.813Z cf5c0d8d tokens=220920 highest=220920 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-09T09:26:43.632Z 662b6180 tokens=221218 highest=221218 limit=160000 idle minutes=54.5 line_before=assistant:end_turn told=None handed_off=False
2026-12-09T16:31:59.877Z 1304500b tokens=221262 highest=221262 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=None handed_off=False
2026-12-17T00:34:59.811Z cf5c0d8d tokens=222561 highest=222561 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-22T06:54:19.954Z 4a191e3c tokens=223090 highest=223090 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T03:43:00.407Z 44638511 tokens=224821 highest=373376 limit=None idle minutes=54.5 line_before=assistant:end_turn told=None handed_off=False
2026-12-15T20:57:55.684Z 7753d4c4 tokens=227825 highest=370864 limit=None idle minutes=54.4 line_before=assistant:end_turn told=None handed_off=False
2026-12-16T21:05:56.424Z 0b6e6ade tokens=228810 highest=228810 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-09T16:57:08.825Z 6e4021a9 tokens=231886 highest=366984 limit=160000 idle minutes=54.6 line_before=assistant:end_turn told=None handed_off=False
2026-12-08T22:06:07.685Z c8f11bc9 tokens=232026 highest=232026 limit=160000 idle minutes=54.7 line_before=assistant:end_turn told=None handed_off=False
2026-12-09T12:54:28.717Z 46f7af64 tokens=233265 highest=233265 limit=160000 idle minutes=54.7 line_before=assistant:end_turn told=None handed_off=False
2026-12-17T03:33:00.703Z 7f8e50d6 tokens=236668 highest=236668 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T18:50:09.177Z b5cef4af tokens=236719 highest=236719 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T11:25:54.497Z b92b0958 tokens=237047 highest=372283 limit=160000 idle minutes=54.6 line_before=assistant:end_turn told=None handed_off=False
2026-12-22T10:32:13.031Z a4d2fd42 tokens=237601 highest=237601 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T23:53:17.279Z f1a0da01 tokens=243183 highest=369203 limit=None idle minutes=54.5 line_before=assistant:end_turn told=None handed_off=False
2026-12-08T10:00:39.900Z feb242e9 tokens=245858 highest=245858 limit=160000 idle minutes=54.8 line_before=assistant:end_turn told=None handed_off=False
2026-12-08T09:30:06.421Z 8e46b581 tokens=247094 highest=247094 limit=160000 idle minutes=54.5 line_before=assistant:end_turn told=None handed_off=False
2026-12-15T08:56:15.447Z b92b0958 tokens=248163 highest=372283 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=None handed_off=False
2026-12-16T12:58:44.692Z ab591f31 tokens=248521 highest=248521 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T05:11:15.724Z f4ebb969 tokens=252279 highest=371472 limit=None idle minutes=54.5 line_before=assistant:end_turn told=None handed_off=False
2026-12-22T10:01:05.199Z c1a46d6d tokens=253146 highest=253146 limit=160000 idle minutes=54.4 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T18:21:08.063Z 1e8a6cc3 tokens=257307 highest=257307 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T04:33:13.062Z 8725f6e0 tokens=262536 highest=369608 limit=None idle minutes=54.8 line_before=assistant:end_turn told=context handed_off=True
2026-12-08T10:08:50.447Z d7b06987 tokens=264420 highest=264420 limit=160000 idle minutes=54.6 line_before=assistant:end_turn told=None handed_off=False
2026-12-16T11:26:59.298Z f1a0da01 tokens=264705 highest=369203 limit=None idle minutes=54.5 line_before=assistant:end_turn told=None handed_off=False
2026-12-15T13:12:23.491Z 3a7f2cc4 tokens=273687 highest=273687 limit=160000 idle minutes=54.3 line_before=assistant:end_turn told=None handed_off=False
2026-12-16T08:58:33.788Z 8725f6e0 tokens=287523 highest=369608 limit=None idle minutes=54.6 line_before=assistant:end_turn told=context handed_off=True
2026-12-15T21:21:44.468Z 0288a6a9 tokens=290546 highest=369940 limit=None idle minutes=54.4 line_before=assistant:end_turn told=prompts handed_off=True
2026-12-22T11:18:12.027Z a09b8cbe tokens=293509 highest=293509 limit=160000 idle minutes=54.5 line_before=assistant:end_turn told=context handed_off=True
2026-12-15T11:51:26.692Z 0288a6a9 tokens=297751 highest=297751 limit=None idle minutes=54.5 line_before=assistant:end_turn told=None handed_off=False
2026-12-22T22:04:59.988Z ce7e0374 tokens=308906 highest=308906 limit=160000 idle minutes=54.5 line_before=assistant:end_turn told=context handed_off=True
2026-12-16T08:53:36.816Z 25e052a4 tokens=309926 highest=369266 limit=None idle minutes=54.5 line_before=assistant:end_turn told=None handed_off=False
2026-12-16T06:07:43.338Z 44638511 tokens=321759 highest=373376 limit=None idle minutes=54.6 line_before=assistant:end_turn told=None handed_off=False
2026-12-09T05:13:41.455Z 07abd0e8 tokens=323472 highest=323472 limit=160000 idle minutes=53.9 line_before=assistant:end_turn told=None handed_off=False
2026-12-09T12:42:16.124Z 420f6570 tokens=326435 highest=326435 limit=160000 idle minutes=53.9 line_before=assistant:end_turn told=None handed_off=False
2026-12-08T06:50:54.309Z 4c41bfbb tokens=333500 highest=333500 limit=160000 idle minutes=53.9 line_before=assistant:end_turn told=None handed_off=False
2026-12-15T21:22:53.264Z 25e052a4 tokens=334363 highest=334363 limit=None idle minutes=53.9 line_before=assistant:end_turn told=None handed_off=False
2026-12-09T11:40:25.458Z e9ffa97c tokens=341492 highest=341492 limit=160000 idle minutes=53.9 line_before=assistant:end_turn told=None handed_off=False
2026-12-09T02:21:32.283Z 9288ab0e tokens=355772 highest=355772 limit=160000 idle minutes=53.8 line_before=assistant:end_turn told=None handed_off=False
2026-12-16T05:55:58.144Z 8725f6e0 tokens=362864 highest=369608 limit=None busy minutes=0.0 line_before=user:tool_result told=context handed_off=True
2026-12-15T06:05:20.877Z ad76fa9d tokens=363801 highest=381126 limit=None busy minutes=0.0 line_before=user:text told=None handed_off=False
2026-12-16T13:29:07.913Z 31ae9b31 tokens=363988 highest=371222 limit=160000 idle minutes=53.9 line_before=assistant:end_turn told=None handed_off=False
2026-12-15T04:38:53.875Z 6fbe3992 tokens=365141 highest=365141 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-10T08:42:49.334Z 71534717 tokens=365469 highest=365469 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-17T03:14:48.885Z a8f47a45 tokens=365762 highest=365762 limit=None idle minutes=53.9 line_before=assistant:end_turn told=context handed_off=True
2026-12-10T04:01:23.287Z 27240fc7 tokens=366039 highest=367028 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-15T09:33:12.696Z 91508ce7 tokens=366245 highest=366245 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-15T18:42:36.717Z 7753d4c4 tokens=366385 highest=370864 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-09T08:47:40.453Z 6e4021a9 tokens=366984 highest=366984 limit=160000 busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-09T09:01:54.177Z cf05e222 tokens=366987 highest=366987 limit=160000 busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-09T21:11:27.293Z 27240fc7 tokens=367028 highest=367028 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-17T18:25:25.474Z b8bd2556 tokens=367325 highest=367325 limit=160000 busy minutes=0.0 line_before=user:tool_result told=context handed_off=True
2026-12-17T18:05:25.784Z 3e184e52 tokens=367337 highest=368256 limit=160000 busy minutes=0.0 line_before=user:tool_result told=prompts handed_off=True
2026-12-15T20:32:46.472Z c73b8038 tokens=367562 highest=367562 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-16T20:18:54.883Z 9bb84d94 tokens=367670 highest=367670 limit=160000 busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-15T18:04:53.957Z 44638511 tokens=367999 highest=373376 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-17T08:44:30.143Z 3e184e52 tokens=368256 highest=368256 limit=160000 busy minutes=0.0 line_before=user:tool_result told=prompts handed_off=True
2026-12-16T08:09:00.524Z f1a0da01 tokens=369203 highest=369203 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-16T05:17:34.958Z 25e052a4 tokens=369266 highest=369266 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-22T17:39:52.756Z a09b8cbe tokens=369272 highest=369272 limit=160000 busy minutes=0.0 line_before=user:tool_result told=context handed_off=True
2026-12-22T21:14:16.911Z a09b8cbe tokens=369347 highest=369347 limit=160000 busy minutes=0.0 line_before=user:tool_result told=context handed_off=True
2026-12-15T18:32:10.726Z 8725f6e0 tokens=369608 highest=369608 limit=None busy minutes=0.0 line_before=user:tool_result told=context handed_off=True
2026-12-15T18:26:55.613Z 0288a6a9 tokens=369940 highest=369940 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-15T04:29:01.378Z ad76fa9d tokens=369942 highest=381126 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-16T01:09:42.611Z f4ebb969 tokens=370000 highest=370000 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-15T17:29:30.348Z 7753d4c4 tokens=370864 highest=370864 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-16T09:34:08.512Z 31ae9b31 tokens=371222 highest=371222 limit=160000 busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-15T04:43:27.345Z ad76fa9d tokens=371228 highest=381126 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-16T02:24:04.531Z f4ebb969 tokens=371472 highest=371472 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-15T20:42:47.608Z 44638511 tokens=371514 highest=373376 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-16T01:56:05.741Z 44638511 tokens=371894 highest=373376 limit=None busy minutes=0.1 line_before=user:tool_result told=None handed_off=False
2026-12-15T04:23:56.375Z b92b0958 tokens=372283 highest=372283 limit=160000 busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-16T01:18:31.401Z 44638511 tokens=373191 highest=373376 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-15T17:44:13.676Z 44638511 tokens=373376 highest=373376 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
2026-12-15T03:33:44.924Z ad76fa9d tokens=381126 highest=381126 limit=None busy minutes=0.0 line_before=user:tool_result told=None handed_off=False
{"compactions": 108, "sessions": 68, "told_by_context": 38, "told_by_prompts_only": 4, "untold": 66, "untold_sessions": 36, "missed_idle": 0, "missed_idle_unknown": 10, "told_but_ran_out": 0, "no_tokens": 0, "state_unknown": 0}
```

</details>

## Docker/build/smoke checks

None. No service image contains this.

## Review findings fixed

- Finding: the comment said sessions go at most about 60,000 tokens past the limit. False: the median is 30,000, the 90th percentile 66,000, and two went past 114,000.
  - Fix: the comment gives those figures, and the test uses the 90th percentile.
  - Evidence: 161 handoffs since 2026-12-16 18:00Z.
- Finding: the test named an idle compaction (363,988) as the lowest working one.
  - Fix: the review gave 363,801. Orion then asked about three compactions with no known cause. They are copies of lines in other transcripts: two were idle and one, at 362,864, was a working session. The test uses 362,864.
  - Evidence: compaction lines in the transcripts.
- Finding: the comment capped idle compactions at 310,000; they reach 365,762.
  - Fix: reworded.
  - Evidence: the same lines.
- Finding: older worktrees keep the old limit, and the docs did not say so.
  - Fix: said in the README and above.
  - Evidence: `.claude/settings.json` runs the hook from the session's own checkout.
- Finding: the old-latch test covered only the 120,000 limit.
  - Fix: it now uses 200,000, which was over the last limit and is under this one.
  - Evidence: the test passes.

## Restart required

After merge, each needs Juniper's yes: a pull on the primary checkout, which makes the limit live for sessions started there, and a restart of the control plane, so handoff records use the new number:

```bash
systemctl --user restart orion-dev-universe-control
```

## Risks / concerns

- Severity: low
- Concern: a session that runs far past the note could compact before it hands off. Two of 161 went far enough.
- Mitigation: `told_but_ran_out` counts exactly that (0 so far). The note repeats every 20,000 tokens. The number is one line to lower, and issue #5733 says when.
