# Prime decides on what it holds within about 2 hours

Status: design, built on `feat/prime-two-hour-rule`. Section 9 says where the build differs. Line numbers are main at 996a6289e2, before the build. "The gate" is PR #5882: one record and one email for each act Prime starts. Live numbers were read 2026-12-24, about 10:05Z.

## Decided

1. What Prime holds clears within about 2 hours: taken on, handed to curiosity, or let go. The 2 hours are for deciding, not for finishing.
2. There is no "keep holding" answer. A `not_before` on a take-on is how Orion says "later".
3. A concern Prime was shown and did not decide on is dropped at 2 hours and recorded, with no email. Nothing is dropped unseen.
4. A promise to Juniper never leaves silently: exactly one email, whichever way it leaves.
5. Starting a curiosity run now, where that move exists, counts as handing the concern to curiosity.
6. One thought can decide on several concerns.
7. Decision wakes do not count against the 24 thoughts a day.
8. The waiting list keeps its 24 and 72 hours, and `concern_ttl` is unchanged.
9. A second attention win is still refused while one is carried. Its clock is stopped.

## Short answer

- **2 hours works for deciding, not for finishing.** Finishing every concern in 2 h is impossible when several arrive together. Taking one on is the decision, and the run may then queue.
- **One kind cannot even be decided while its queue is full:** an attention win, while another attention win is being carried. Its clock should stop until there is room.
- **Cost:** about 3 to 5 extra thoughts a day, one model call each.
- **No new field in Prime's saved state.** One small new Redis key and one flag.
- **It stands on the gate (PR #5882).** That change lets a second general take-on wait instead of being refused, and it carries the email.
- **Fix one existing loop first.** A dropped project concern reopens on the next tick. On 12-19 that made 23 project concerns and 44 thoughts in one day. A 2 h clock would repeat it.

## 1. What sets, reads or relies on the clocks today

**Lifetimes**

| What | Where |
|---|---|
| 24 h, or 72 h for a promise | `orion/prime/state.py:135`, `:143`, `concern_ttl` `:265` |
| The fade; each one also wakes Prime | `observe`, `state.py:633-647` |
| What renews a concern | `touch_concern` `state.py:270`; sent question `prime_loop.py:3119`; open take-on, every tick, `keep_taken_on` in `intention.py`, called at `prime_loop.py:1120` |
| 144 h bet horizon | `acts.py:115`, `lapse_concerns` `:251` |
| 72 h for an open question | `acts.py:103` |
| Attention win: 24 h held, then 24 h from the order | `intention_sources/attention_win.py:28`, `:51`, `:56` |
| General take-on: 24 h from the order, no holding limit of its own | `own_choice.py:32`, `:55`, `:60` |
| Project step and project choice: 7 days | `project_step.py:28`, `project_choice.py:22` |
| Chore, letter fix, letter check: 24 h | `orion/chores/turn.py:24`, `letter_chore.py:28`, `letter_verify.py:30` |
| End at the source's horizon | `age_out` in `intention.py`, called at `prime_loop.py:1127` |
| `not_before` must leave 2 h of run room | `intention.py:96`, `:349` |

**Slots and waiting list**
- 7 slots (`state.py:123`), 10 waiting (`slots.py:73`), 2 per letter (`slots.py:77`).
- Getting a slot sets `opened_at` to now but keeps the old evidence time (`_seat`, `slots.py:139`).
- A waiting concern expires on the same 24/72 h (`slots.py:304`).
- The contest only displaces a concern that has been quiet for half its life (`slots.py:127-132`).
- A new promise pushes out the weakest non-promise (`seat_promise`, `slots.py:182`).
- Promise loop guard: 1 open, 4 a day (`handback.py:120-121`, `thread_refusal`). It uses the 24 h constant again in `holds_turn_slot`.

**Wakes and thought budgets**
- Any pending change wakes Prime, with no daily limit. A need wakes it only under the budget (`state.py:651`, `hunger.py:584`).
- `budget_used` (`prime_loop.py:1365`) is thoughts of every kind except agenda ones, in 24 h. The limit is 24 and applies only to need wakes.
- `used=n/8` (`prime_agenda.py:331`) is a different budget: the agenda's own 8 a day.
- Spacing between thoughts is 300 s.
- The horizon need starts at half of `concern_ttl` (`hunger.py:251`), so 12 h today.

**One move per thought**
- `PrimeAnswerV1.move` (`thought.py`), `apply_answer` (`thought.py:1361`), `_conclude` (`prime_loop.py:3018-3049`), and the prompt text at `thought.py:223`, `:294-306`, `:391`.
- Several drops in one thought already work.

**Other readers:** `needs_reader.py` in durable-runs uses the same horizon rule. `scripts/report_promise_ledger.py`, the replay evals and `track_record` (`state.py:606`) also state the 24/72 h. If `concern_ttl` is left alone, none of them changes meaning.

## 2. Load now, and what 2 h does to it

**The act ledger undercounts concerns; do not measure from it.** The self-monitor calls Prime's predictions "unreliable" and allows about one bet every 6 h. The ledger has 40 concerns in 14 days. Prime's saved readings show 95 in 6.7 days.

**Arrivals, from those readings (concerns that got a slot):**

| Kind | A day | Held over 2 h |
|---|---|---|
| Letter thread | 3.7 held (the last letter named 5) | 11 of 25 |
| Promise to Juniper in chat | 2.1 | 5 of 14 |
| Other promise | 1.6 | 8 of 11 |
| Dream | 0.9 | 2 of 6 |
| Project | about 1, without the 12-19 loop | 8 of 28 |
| Chore, attention win, event, letter fix | 1 to 2 together | 7 of 11 |

- That is about 11 a day without the loop, at most 6 in any 2 h.
- Right now 7 are held and 5 wait.

**Thoughts, 14 days**
- 277 thoughts: 181 with no move, 65 refused, 31 sent (22 take-ons, 9 questions).
- Median gap 36 min, longest 8 h 38 min. 50 gaps were longer than 2 h.
- One thought takes a median 30 s, 90th percentile 81 s.

**What the rule needs**
- **Thoughts:** I replayed the design below over the readings. It adds 3.3 wakes a day, or 4.2 with the project loop, and at most 5 on any day. Most of that data is from the 3-slot period.
- **Need budget:** it is already full (25 of 24), so these wakes must not count against it.
- **Runs:** the last 30 take-ons took a median 34 min, mean 47, 90th percentile 113, longest 230. Today there are 1.6 a day. If Prime took on every concern, that is about 9 h of runs a day. That is an upper bound, not a forecast.

**Where 2 h cannot hold**
- **Finishing.** After a letter and a dream, 6 general concerns can arrive within an hour. One at a time at 47 min each is about 4.7 h.
- **Curiosity alone.** There is one question slot, and a question can wait most of a day. It cannot be the only way out.
- **A second attention win** while the first is carried is refused (`take_on_refusal`).

**What "waiting for room" should mean**
- **Taken on and queued:** decided. Exempt until it ends, bounded by its own 24 h.
- **Blocked by another carry of its kind** (attention wins only): the clock stops, then a fresh 2 h starts. The existing 24 h horizon still ends it.
- **Curiosity slot full:** the clock keeps running, because Prime can take the concern on instead.

## 3. Clocks

**Start:** the later of `opened_at` and `last_evidence_at`. Both are already saved. While work is open, the tick moves `last_evidence_at` to now, as `keep_taken_on` does. So the 2 h restarts when work ends without settling the concern.

**Three moments**
- **30 min:** a finished thought that showed the concern from here on counts as "Prime was asked".
- **60 min:** if no such thought happened, wake Prime once for everything due.
- **2 h:** drop it, but only if Prime was asked.

| Situation | What happens |
|---|---|
| Restart | Clocks are saved. A silence over 3 ticks already moves them forward (`presence.py` `stop_clocks`). |
| Presence off | Clocks stop, by the same code. The concern is asked about again afterward. |
| Model host resting, no GPU seat, outbid, preempted | Nothing is dropped unseen. The wake stays pending; the first thought back decides. 2 h is exceeded and logged. |
| Night | Same clock. Prime already thinks most around 00:00 to 02:00 Denver. |
| First tick after deploy | Nothing counts as asked yet, so old concerns get one thought first. No mass drop. |

## 4. The waiting list

- **The 2 h clock does not run while waiting.** Waiting is not held. Keep the 24/72 h life there, and do not lower `concern_ttl`: that would expire concerns Prime was never shown.
- **It should mostly empty itself.** 7 slots turning over every 2 h far exceeds 11 arrivals a day.
- **A promise to Juniper skips the "1 open, 4 a day" guard.** The guard stops Orion's own turns feeding themselves. Her chat is not such a loop, and carry turns still open nothing.
- **Leave the contest as it is.** Its 12 h quiet rule will almost never fire.
- **Keep "a new promise always gets a slot"** (#3656). It can still displace an undecided concern, so count those.

## 5. The design

**New pure module `orion/prime/decide.py`**
- `clock_start(c)`, `due(c, now)`, `decide_by(c)`
- `exempt_ids(state, intentions, now)`: open take-ons (including `not_before` and queued), concerns with an open question, and attention wins blocked by room. Treat held-back questions exactly like sent ones, or the blind comparison breaks.
- `hold_clocks(state, exempt, now)`
- `ask(state, shown, exempt, now)`: adds one pending change, code `concern_undecided`, unless one is already pending.
- `sweep(state, shown, exempt, now)`: returns the new state and what was dropped.

**New Redis key `orion:prime:decide`:** `{shown: {concern_id: {at, thought_id}}}`, unknown fields ignored. If it is lost, Prime is asked again. Do not use `last_thought_at` for this: `mindloop/runtime.py:431` also sets it for failed and preempted thoughts.

**Changes in `prime_loop.py`**
1. `_upkeep`, just before `_run_contest` (`:1146`): `hold_clocks`, remove settled concerns with no open take-on, `sweep`, `ask`. Freed slots then refill on the same tick.
2. `_conclude`: write `shown` for every concern that was in the frame and at least 30 min old at the frame's time.
3. `_open_thought` (`:1380`): a thought woken only by `concern_undecided` does not call `note_thought`. Wakes are at least 30 min apart by construction, and stored wake reasons still count them.
4. `_conclude`: process each take-on in turn, re-running `_take_on_check` and `_move_refusal` before each. The check reads `self.intentions`, which changes after the first.
5. `_run_contest`: skip the promise guard for a chat promise.

**Several decisions in one thought**
- Add top-level `"take_on": [{"concern_id", "why", "not_before"}]`, read leniently.
- `move` stays single, for a question, signal, look or steer. An old-style `take_on` move is folded into the list.
- `Applied` gets the accepted and refused lists. `summary_note` names each.
- `choice.py`: pass the move's concern only when exactly one was acted on. Otherwise `pick` alone counts.
- With more than one take-on, `to_juniper` goes as its own message.

**How an undecided drop is recorded**
- End `faded`, note `faded: held 2 h with no decision`. No schema change, and it stays separate from Prime's own `dropped unresolved:`.
- Use an outcome line, not `note_change`, or every drop wakes Prime again.
- Also write a gate row with `what="refused"`, `kind="undecided"`. Hub stores it with no email, in the state `undecided` (changed after Orion's review: in the state `refused` a reader of the raw rows would count it as a no). This is needed because the ledger has no row for most concerns.
- An undecided chore or letter fix must not be stored as Orion's refusal.

**Promises to Juniper**
- One central check, before every save: any chat promise that left both lists without being settled gets a gate notice. This covers the sweep, Prime's own drop, a dream's drop (`day_dream.py` can drop promises today), waiting-list overflow and expiry.
- If who the promise was made to cannot be read, treat it as hers.
- The gate id comes from the concern id, so a crash cannot send it twice. The notice is saved before the promise leaves the list. If the gate is off, the promise stays.
- Hub needs a new `what="promise_left"` and its own email wording: "Orion has not got to this promise", the promise, and Prime's reason in quotes if there is one. It has its own state, `promise_left` (changed after Orion's review), and uses the `did_not_work` email step.
- By the last week's numbers this is under one email a day.

**Project loop fix, in the same PR:** in `_open_project_concerns`, a project whose concern ended `dropped` or `faded` today counts as attempted today. Read it from `concern_record`; `names_project` already matches ids.

**Frame wording**
- Each concern line: `decide by 14:20 UTC (40 min left)`, or `decided: taken on, waiting its turn`, `a question about it is open`, `waiting for room: the clock is stopped`.
- When due: `DECIDE NOW: in this thought, take it on, ask curiosity, or let it go. If you do none of these it leaves your list.`
- Rule text: "You decide on each concern within about 2 hours of holding it. Deciding is not finishing: what you take on may wait its turn. You can decide several in one thought. If it matters but not now, take it on with a not_before. Age is not a reason to let something go: say what makes it not worth doing. A promise to Juniper is not dropped silently; if you let it go or do not reach it, she is told."
- Replace the old statements in `_EVIDENCE_RENEWS`, `TAKE_ON_PROMPT` ("not yet", "3 days", "One move per thought"), `CONTEST_PROMPT`, the waiting header and `track_record`.
- A drop with an empty `why` is not applied, and Prime is told.

**Config:** `PRIME_CONCERN_DECIDE_ENABLED=true`, `PRIME_CONCERN_DECIDE_HOURS=2`. Update settings, `.env_example`, local `.env`, compose and README. Add the new code to `CHANGE_CODES` (`wake.py`) and to `orion/orion_day/whole_self.py`.

**Migration and rollback**
- No saved-state migration. A change's `code` is plain text, so older readers accept the new one.
- Deploy Hub first, then orion-mind.
- To roll back, set the flag to false; 24/72 h returns at once. The new key can stay.

**Stopping Prime from dropping everything to meet the clock**
- This is a real risk. Of the last 10 concerns Prime dropped itself, 9 gave age or quiet as the reason.
- **The number: the carried share.** Of concerns that left in a day, how many were taken on or asked about. Today it is roughly 31 of about 155 in 14 days, near 20%. The 155 is estimated from the weekly rate, so the 20% is not a counted baseline. The first 7 days live give the counted one.
- Show it daily beside let go, undecided, promises emailed, displaced, and median and 90th percentile time to a decision.
- **Warning signs:** the share under the counted baseline, taken-on read apart from asked, so that questions alone can not raise it; or one thought that lets go 4 or more and carries none.
- Do not detect "age" reasons with a word list. Read a sample.

## 6. Tests and deliberate breaks

**Tests**
- 119 min stays; 120 min and asked is dropped; 120 min and never asked stays and wakes Prime.
- Exempt: running, queued, `not_before`, open question, held-back question. A fresh 2 h starts after work ends without a result.
- A second attention win: clock stops, then restarts; still ends at 24 h.
- Restart, presence off for 5 h, and a 6 h model outage: no unseen drop.
- 7 old concerns on the first tick: one wake, one thought, no drop before it.
- One thought with 3 take-ons, 2 drops and 1 question. The second general take-on queues. Two about the same thing: the second is refused.
- A chat promise leaving by each of the 5 routes: exactly one notice, including after a crash between the two saves. A settled promise: none.
- A dropped project, chore, letter fix or thread does not reopen that day.
- A decision wake leaves `budget_used` unchanged.
- Flag off: the golden replay is byte-identical.
- An eval that replays the saved readings and prints wakes a day and time to a decision.

**Breaks that must turn a test red**
- Remove the "was asked" condition.
- Use `last_thought_at` in place of `shown`.
- Leave held-back questions out of the exemption.
- Apply 2 h to the waiting list.
- Remove the re-check between take-ons.
- Use `note_change` for the drop.
- Save the state before the promise notice.
- Remove the project fix.

## 7. What was left out, and why

- **Keeping an unreached promise on Prime's list after the email.** It leaves. Its separate 72 h record on the act ledger keeps running, so it still counts as unkept.
- **A queue for attention wins.** The one-at-a-time rule protects that experiment.
- **Sending displaced concerns back to the waiting list.** Look at the count after a week.
- **A lower `concern_ttl`.** Too many readers share it.

## 8. Not verified

- How the model behaves with the new wording.
- How long the agent lane would queue at a higher take-on rate.

**Proof after deploy:** one `concern_undecided` wake, one thought that settles two or more concerns, one `undecided` gate row, and 24 h with no unexempt concern held past 2 h except where no thought could run.

## 9. As built, where it differs from the plan above

The parts above are the plan as it was approved. This is what the code does instead, and why.

- **The promise notice has its own outbox,** in `orion:prime:decide`, written in one Redis call with Prime's state. The gate's own outbox drops its oldest entries when it is full, and a promise must not be one of them. With the gate off, an undecided promise stays, up to its 3 days. Orion's own no is honoured, and the notice waits for the gate.
- **A promise is kept only when its reply was stored or a chat with Juniper answered it.** The plan said that a settled promise needs no notice. But a curiosity run that wrote something also settles it, and she would not have heard. That is one email now. It says that Orion asked curiosity about it and that no reply to her is on record. The words and the rows are the same when the question was held back for the comparison. The time still differs: a sent question ends the concern sooner.
- **While work Orion took on is still open, how the promise left is not decided.** The notice waits for the end of that work, and carries the time the promise left.
- **A decision that was refused is not "no decision".** Orion gets one more try in each clock. If that is refused too, the concern leaves with "what I chose for it was refused", and the record and the email say the same. A take-on that could not be read counts as such a try.
- **A drop with no why is not done, and Prime is told.** A drop of something taken on in the same answer is left out.
- **The clock also stands still** while something else Orion took on about the same thing is open, and in the 2-hour wait after such a run ended with no reply.
- **A long outage ends nothing unseen.** The old 1 and 3 days no longer end a held concern that no thought was told about. Something that won attention still ends after its day, because that test depends on it.
- **Two answers in a row that nobody can read make the decision wake rest for 30 minutes.** It counts on no daily limit, so without this it could ask every 5 minutes.
- **A decision record that can not be read at the start is not written over.** It is read again each tick, and until then nothing leaves as undecided.
- **A take-on is not offered when its deadline leaves no time for a run** (issue #5647). It was always refused. This part has no switch.
- **60 closed concerns are kept, not 20,** so that several that leave in one tick are all seen. The frame still counts the last 20.
- **A project concern that was settled today does not open again today either.** This part and the 60 have no switch.
- **The rule needs the take-on switch.** Without it there is no "later".
- **The attention test keeps its id.** Its list of what Prime reads is unchanged. The rule is written down there as a known change, because it changes how long a win is held.
- **The daily numbers are at `GET /decisions`** on orion-mind, and in one log line, `prime_decide_day`.

**Wakes, measured again** with `orion/prime/evals/run_concern_decide_replay.py` on 6 days of arrivals from November and today's 7 slots: 4.0 a day when the thoughts of that time are counted in, at most 6 on one day. Without them 4.8 a day, at most 7. The plan expected 3 to 5, at most 5.

**One thing is Juniper's to say.** When the run for a promise fails, the gate already sends "did not work". If that promise then leaves the list, she gets the promise email too. They are two events, and both are sent. After a failed run Orion can not take the same promise on again (one run for each concern, an older rule), so its ways out are curiosity or letting go.
