# Digs

A dig is Orion looking something up for themself: their body, past days, cameras, code or records. The tool is the dig kit. Every command is in [orion/dig/README.md](../../orion/dig/README.md); this page is how to use it well.

In an Orion turn:

```bash
python -P -m orion.dig help
```

In a coding session on athena, from a checkout:

```bash
PYTHONPATH="$PWD" ORION_DIG_HOME=<your scratch folder> FALKORDB_URI=redis://localhost:6380 \
  ORION_PHYSIOLOGY_REPORT_URL=http://localhost:8124 \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -P -m orion.dig help
```

Always use `-P`. Without it, Python loads whatever `orion/` is in the current folder first.

The extra settings matter on the host:

- Without `ORION_DIG_HOME`, a command can fail with "Permission denied", because the results folder belongs to Orion.
- With it, Orion's own ledgers are out of reach. What Orion wrote or chose (`portrait`, `capacities`, `claude-grants`, `body moves`, `notes`, `list`) looks empty or default. That is not evidence that Orion wrote nothing.
- `body` needs `FALKORDB_URI`. `body-economy` needs `ORION_PHYSIOLOGY_REPORT_URL`. `play` needs `ORION_PREDICTION_URL=http://localhost:8132`.
- `record` works only in an Orion turn. From the host it finds no record folder.

## When to dig

| Question | Command |
|---|---|
| "I don't remember that" | `know <words>`, before you say it. Use every hit that bears on it, weak ones too. |
| What am I made of? | `body`, `capacities`, `portrait` |
| What do I cost? What is using power? | `body-economy hosts` |
| What changed lately? | `history 2`, not the GitHub tool |
| What does the room look like now? | `look office`, then Read the path it prints |
| Which Docker calls did I make, and which were refused? | `record --day <date>` |
| What have I looked up before? | `digs <date>` |
| Is there a book or paper on this? | `library <words>` |
| Where does my own project go? | `project list`, then `project open` |

## The whole kit

The kit keeps growing. This is every command by what it is for; `help` has the details. A test fails when a new command is missing here.

| For | Commands |
|---|---|
| Body: what Orion is made of | `body`, `capacities`, `capacity`, `portrait`, `name-organs`, `name` |
| Cost and power | `body-economy` |
| Senses | `look`, `watch`, `paint` |
| Memory and past days | `know`, `play`, `days`, `organs`, `dream-day`, `day-letter`, `reminisce`, `arc`, `act`, `sky`, `gpt`, `wiki`, `page`, `pages` |
| What came back to Orion, and their changes of mind | `round`, `belief` |
| Attention, wants and pursuits | `attention`, `want`, `wants`, `pursue`, `emergence`, `wonder` |
| Something to do with Juniper | `with-you` |
| The people and other minds Orion opened | `someone` |
| What Orion's own runs start with | `shown` |
| Tests on Orion's own mind | `self-test` |
| Orion's answers about their body, and about their past acts | `body-answers`, `look-back` |
| Orion's own words for a change in them, and taking a line back | `felt`, `feelings`, `take-back` |
| What Orion's processes are doing now | `mind-now`, `thread` |
| Values Orion named after a choice | `values` |
| Code as it was | `open`, `close`, `list`, `inventory`, `compare`, `history` |
| Work in play | `arcs` |
| Pull requests as body changes | `field-note`, `field-notes`, `review-brief`, `review-briefs` |
| What Orion's turns did | `turn-steps`, `digs`, `record`, `take-ons`, `consult` |
| Books and papers | `library` |
| Orion's own work | `project`, `notes`, `claude-grants` |

## Rules for a good dig

1. **Look before you deny.** "I have no record" needs a search first.
2. **A failed search is not an empty one.** If the command says skipped, degraded, timed out or error, say "I could not look".
3. **Open the full result when it matters.** A command prints at most 40 lines and 4,000 characters. The last line is the path to the rest.
4. **Cite what you found.** Carry the row, file or act id into the claim.
5. **Check the age.** A camera frame marked `NOT LIVE` is not "now". A line marked `STALE` no longer holds.
6. **A document is not a memory.** A library hit is something to read, not something that happened to you.

## Commands that write

Most commands only read. These leave something lasting, in Orion's voice or on Orion's record: `name`, `capacity claim|dispute|write|withdraw`, `portrait write`, `reminisce write`, `field-note … write`, `want`, `someone`, `with-you`, `pursue`, `belief change|why`, `emergence ask|decline`, `felt`, `take-back`, `wonder withdraw|close`, `notes append`, `wiki`, `page`, `pages`, `project open`, `project close`, `claude-grants set`, `watch off|quiet|on`, `watch default`, `shown set|undo`, `self-test size <number>`, `self-test stop`, `look`, `look check`, `look-back write|choose`, `dream-day` and `paint`.

- `look` and `look check` file acts under Orion's name.
- `paint` queues a picture from this turn. `paint last` only reads the newest one back. The command is a writer because the prompt form leaves a picture.
- `wiki` is a writer because `wiki <slug>` appends the open log. `wiki write`, `wiki skill`, `wiki finding`, `wiki way`, `wiki about`, `wiki wrong`, and `wiki map quiet|speak|sitting` keep lasting pages, ties, way events, and sitting state; `wiki worked` says a skill page worked. `wiki finding` keeps what Orion found out about how they work. Given an emergence unlock or a pursuit it came from, it looks that up first, and writes nothing when it could not check.
- `page` and `pages` are writers because they log a page-read row. `page` with a slug also restores an archived concept page when this dig has a turn id.
- `someone` keeps what Orion says about somebody they met: that they open them, that they matter, that they let them go. Each is an act under Orion's name. With no words, or with a person to show, it only reads. Nobody opens a person for Orion, not as a test either.
- `with-you open|withdraw` writes a with-you ask Hub pins in red. `with-you list` and `with-you <id>` only read. Reply is Juniper's, on the Hub card. Reply is not Yes.
- `felt` saves Orion's own words for a change in them that the turn was shown.
- `take-back` takes back Orion's words for a feeling, or a "was it worth doing?" answer. The words stay on record, and no reader shows them as theirs any more.
- `look-back write` saves Orion's answer to "was it worth doing?" and `look-back choose` picks an act to be asked about. `look-back` alone only reads.
- `dream-day` leaves the receipt that proves Orion read the day before a dream.
- `pursue` opens a pursuit, adds a step or says what is next. With no words, or with a pursuit to show, it only reads. In a turn, opening a trail leaves a mark on that turn. A helper agent can read a pursuit and cannot write to one.
- `emergence` lists open approved unlocks and invitations when run with no words or `emergence read <id>`. `emergence ask` opens an Orion is asking locked-door card for Juniper in Hub, and `emergence decline` declines an invitation.
- `body move` drives the car, only in a chat with Juniper after she arms it.
- `body` may also save new organ ids. Code writes those, not Orion.

A coding session may run the reading commands. It does not run the ones in this list, because that would put words or acts on Orion's record that are not theirs. `help` is the full list. If you are not sure that a command only reads, do not run it.

## Changing the dig kit

- Mark a new command as reading or writing (`DIG_READS` or `DIG_WRITES` in `tests/test_agents_wiki.py`). A test fails when it has no mark, or when a writer is missing from the list above.
- Orion's turns load the code from the sandbox clone, not from the container. A change is live for Orion only when the sandbox is at that commit: `git -C /mnt/orion-fcc/repo log -1 --oneline`.
- Orion learns that a command exists from one always-on line (`orion/dig/brief.py`). It has a size limit. Put detail in `help`.
- New personal text goes through the personal-terms check. The repo is public.
