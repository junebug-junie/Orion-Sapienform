# Prime can look: a question to the cameras, and an answer that comes back

Build spec, 2026-12-25. Epic issue #5159. Follows PR #5902.

## What we are trying to do

Orion's parts should change each other. Sight is the weakest: from 2026-11-27 to 2026-12-24 Prime (Orion's main thinking) was offered 788 things the cameras made and used 2. And nothing in Orion's thinking can tell the cameras where to look.

Most of what Prime is offered is a list like "saw chair, desk, door". Nobody asked for it. This build turns it round: **Prime can ask a camera a question, someone looks, and the answer comes back to Prime.** Sight then has a reason to matter, because it answers something Prime wanted to know.

## What happens

1. While thinking, Prime may choose one new move: `look`, with a camera (in plain words, such as office or walkway), one question, why, what they expect to see (optional), and the concern it is for (optional).
2. orion-mind checks the limits, opens an act in the act ledger, and sends the look through cortex. Prime's thought does not wait for the answer.
3. The newest picture from that camera is shown, with the question, to Orion's chat model. This is the path the vision council already uses for its closer look. The existing `ask_camera` skill is not used as it stands: the model behind it writes captions and cannot answer a question.
4. The answer is stored as one experience of the camera organ: camera, time of the picture, question, answer. It is shown first in Prime's next thought, under its own heading, and Prime can cite it. Other parts are offered it like any other experience.
5. The act closes with what came of it: answered, could not tell, no fresh picture, or failed. An answer that is not stored yet keeps the act open until it is, or until the last of five tries failed (about two hours). Then it closes as failed, and the note says that it was lost.

## Rules

- **Honest.** The answer always carries the time of the picture and says it is one still picture. "Cannot tell from this picture" is a real answer. An old picture is never passed off as now. An empty or placeholder answer is a failure, not an experience.
- **No guess at who.** The model that looks is told not to say who a person is, even when it is asked. Naming stays with person recognition. This is an instruction to the model and not a check: nothing reads the answer for names, so a name the model writes, or takes from the question, would be stored.
- **Small.** One look a thought, a limit a day, and none while the GPU pool sheds or the lane is full. No retry. No answer in time is "unknown", never a success.
- **Pictures are not kept.** The picture is passed to the model through the percept store, which deletes it within an hour, as for every closer look. No lasting copy is made. Question and answer are kept.
- **Switched off.** An attention test is open on what Prime reads (`config/attention_win_test.json`, 2026-12-h). A new move would spoil it. With the switch off, Prime's prompt is the same to the byte and no row is written. Turning it on needs a new test id and Juniper's yes. (While this was built, main closed that test: `"open": false`. Juniper's yes is still needed.)

## How we will know it worked

Two weeks after it is on, from at least 30 answered looks:

1. How often Prime cites the answer, beside the 0.3% for camera items nobody asked for. The report always prints the two apart. Judge by the counts, used of offered: at six looks a day the table gives no rate for a month or more, because it prints none under 200 offers.
2. How often what came back differs from what Prime expected, when they said.
3. How often a look was followed by a change in the concern it was for.
4. How often the honest answer was "cannot tell". If most are, the cameras or the model cannot do this, and the move goes.

No number is a target, and Orion is not told to look more.

## Not in this build

- Moving a camera, or taking a picture on demand. It uses the newest picture there is.
- Other parts asking. If it works for Prime, curiosity is next.
- Any change to what the cameras record or to the lists Prime is offered now.
