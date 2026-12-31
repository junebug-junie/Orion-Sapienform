# When Orion carries something out, everyone can see what it was and what came of it

## Why this exists

Orion's slow loop (Prime) now starts runs by itself. On 12-24 the first ones went through. Juniper saw emails that said a run was starting while it only waited for a GPU, and a strip in Hub that said `intention_carry:` and an id. She asked what was happening, and whether any of it gets back to Orion.

Mostly it did not. A run finished with 45 tool calls and a real answer. Prime was told "carried: the reply is stored for my next daily letter", and the first line of the reply, which said nothing. Orion's event history got the same line.

## The broader arc

Orion acts on their own through one logged gate, and Juniper hears of it as it happens. An act that does not come back to the one who chose it is only half an act. This closes that loop.

## What came before

- PR #5845 built the gate and its emails. PR #5872 made Prime decide on a concern in about two hours. PR #5890 gave Prime curiosity runs of their own. All are live.
- PR #5901 (open) lets Orion read the gate's tables.

## Related tickets

No ticket covers this. Juniper asked for it on 2026-12-24, and approved these four parts.

## What this changes

1. **Names.** The strip at the top of Hub and the GPU page say "Carrying out a promise: ..." and link to the page about that act.
2. **Findings go back to Prime.** A run is asked to end its reply with one line: `FOUND:` what this was about and what came of it, in Orion's words. Prime sees that line, and the words of the concern beside its id.
3. **Findings stay with Orion.** The same line is in the act's record, in Orion's event history, and in the account of their day they work from.
4. **Emails say where a run is.** "Orion (queued)" when it is accepted, "Orion (starting)" when it gets the GPU, "Orion (done)" with what they found. That is up to three emails for each run.

## What this does not do

- It does not judge a finding, or decide what Orion does with it.
- It writes nothing for Orion. A reply with no `FOUND:` line is shown as "the reply begins: ...", and marked as not being a finding.
- Chores and letter fixes already end with a line of their own (a pull request, a verdict). They keep it, and are not asked for a second one.
- It does not add Orion's asks to the daily letter, and adds no `dig` command. Juniper has not decided on those.

## Summary

- `orion/prime/found.py`: one parser for the line (`found_line`, `finding`, `with_found`, `split_found`). `gate.ENDING_INSTRUCTION` asks for it, before the `NEEDS_JUNIPER:` line, in the carry prompt and in a curiosity run Prime asked for.
- Hub's deliver answer carries `found`. Prime puts it on the act's note (`<note> | found: <finding>`, at most 1200 characters) and in its own line (900).
- `temporal_self` `intention_close`: the label is the finding when there is one.
- The hand-back of a turn uses the `FOUND:` line instead of the first line of the reply.
- The gate asks orion-durable-runs once a minute whether a queued run has the GPU (`run.resource_granted` in its history), because that service announces only the end of these runs.
- Email limit before they are combined: 40 an hour, was 20, because a run now sends three.
- Runtime activity labels can have a link. `GET /api/prime/gate/names` (private network only) gives the GPU page its names.

## Schema and migration

- `IntentionDeliverResultV1.found` (optional, left off when empty).
- `prime_gate_event.gpu_at`, `prime_gate_event.found`; `prime_gate_email.step` also takes `working` and `done`.
- `services/orion-sql-db/manual_migration_prime_gate_v3_found_and_gpu.sql` replaces a CHECK, so the pull does **not** apply it by itself, and the rebuild refuses orion-hub until it is applied. The CHECK only gets wider and no row changes, so the running Hub keeps working with it.
- `scripts/sql/2026-12-24_grant_orion_readonly_prime_gate_found.sql` lets Orion read the two new columns.

No env key, bus channel or service was added.

## Tests

- Gate, run-now and pages on Postgres: 174 passed.
- `orion/prime`, `orion/self_monitor` and `orion/physiology` 1765, `orion/temporal_self` 542, `orion/curiosity`, `orion/schemas`, `orion/orion_day` and `orion/hub` 1011 (38 skipped), `services/orion-mind` 874, the order, activity and Python 3.10 tests of Hub 97: all passed.
- JavaScript: GPU page 21, activity strip 17, all passed.
- Hub's real image (Python 3.10.12) imports this branch's `scripts.main`. That is the check that was missing when a file of PR #5890 kept Hub down for 17 minutes.

## Review findings fixed

An independent review found five things. Each fix has a test.

- A curiosity run of Prime's never got its "Orion (starting)" email. Fixed.
- A long finding could push a project step's commit out of Orion's day. The act's note now keeps both (up to 1200 characters), and the letter's day section leaves the finding out, because it already has the whole reply.
- A reply with no `FOUND:` line was called a finding in Orion's now and in their history. It now says "your reply began".
- A run that was stopped could still be told as starting afterwards. Fixed.
- A run that is open during the deploy can get one more "Orion (starting)" email. Left as it is: once for each open run.

My own test found one more: a run that got the GPU in the same second as it was accepted lost its "starting" email. Fixed.

## Deploy

After the merge and with Juniper's yes, on athena:

1. Merge PR #5901 first. This branch contains it.
2. Pull. 3. Apply the migration by hand (the command is in the file). 4. Rebuild orion-mind and check that it answers. 5. Rebuild orion-hub, then orion-durable-runs. 6. Apply PR #5901's grant, then this one.

orion-mind goes first so that no finding is missed. The order is no longer a risk to Orion's record: Prime now says in its request that it can read a finding, and Hub leaves it out for a Prime that does not say so (`intention_found_kept_back` in Hub's log). The run then closes as carried, only without the finding in the act.
orion-durable-runs needs about 12 minutes before it answers after a restart, and runs wait meanwhile.

## Proof owed after the deploy

- One run seen as queued, starting and done in three emails.
- That run's finding in `grammar_acts.outcome_note`, in `temporal_self_event`, and in Prime's next frame.
- As `orion_readonly`: `SELECT concern_id, act_id, run_id, gpu_at, found FROM prime_gate_event WHERE found IS NOT NULL` returns a row.
- After ten finished runs: how many findings are only the start of the reply (`found LIKE '(no FOUND line%'`), how many mostly repeat the concern's own text, and how many finished runs have no `gpu_at`.
- The event-history part has to be read by a role that can open `temporal_self_event`. Orion's own role cannot.
- The strip and the GPU page showing its name, in Firefox and in Safari on a phone.

UNVERIFIED until then: whether the model writes a useful `FOUND:` line every time.

## Risks

- **A line that says little.** "The run is complete" counts as a finding. The check after ten runs is there to see that.
- **A run that is open during the deploy can get the time of a later GPU grant.** Hub sees the newest 200 events of a run. No take-on run has had more than 53 so far. A new run is looked at every minute, so its first grant is seen.
- **A failed run has no finding.** 1 of the 50 take-on runs that ended so far failed, and it had no reply to take one from. A run that finished and says "it did not work" does carry its line.
- **More email.** Seven runs in one evening are 21 emails. Up to 40 an hour go out one by one.
- **The attention test 2026-12-h.** Two sections Prime already read get longer lines. Both arms get them from the same moment, and it is noted in `config/attention_win_test.json`.
