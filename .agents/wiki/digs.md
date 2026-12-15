# Digs

A dig is Orion looking something up for themself: their body, past days, cameras, code or records. The tool is the dig kit. Every command is in [orion/dig/README.md](../../orion/dig/README.md); this page is how to use it well.

In an Orion turn:

```bash
python -P -m orion.dig help
```

In a coding session on the host, from a checkout:

```bash
PYTHONPATH="$PWD" /mnt/scripts/Orion-Sapienform/.venv/bin/python -P -m orion.dig help
```

Always use `-P`. Without it, Python loads whatever `orion/` is in the current folder first.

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

## Rules for a good dig

1. **Look before you deny.** "I have no record" needs a search first.
2. **A failed search is not an empty one.** If the command says skipped, degraded, timed out or error, say "I could not look".
3. **Open the full result when it matters.** A command prints at most 40 lines and 4,000 characters. The last line is the path to the rest.
4. **Cite what you found.** Carry the row, file or act id into the claim.
5. **Check the age.** A camera frame marked `NOT LIVE` is not "now". A line marked `STALE` no longer holds.
6. **A document is not a memory.** A library hit is something to read, not something that happened to you.

## Commands that write

Most commands only read. These leave something lasting, in Orion's voice or on Orion's record: `name`, `capacity claim|dispute|write|withdraw`, `portrait write`, `reminisce write`, `field-note … write`, `want`, `notes append`, `project open`, `project close`, `claude-grants set`, `watch off|quiet|on`, `watch default`, `look`, `look check` and `dream-day`.

- `look` and `look check` file acts under Orion's name.
- `dream-day` leaves the receipt that proves Orion read the day before a dream.
- `body move` drives the car, only in a chat with Juniper after she arms it.
- `body` may also save new organ ids. Code writes those, not Orion.

A coding session may run the reading commands. It does not run the ones in this list, because that would put words or acts on Orion's record that are not theirs. `help` is the full list. If you are not sure that a command only reads, do not run it.

## Changing the dig kit

- Orion's turns load the code from the sandbox clone, not from the container. A change is live for Orion only when the sandbox is at that commit: `git -C /mnt/orion-fcc/repo log -1 --oneline`.
- Orion learns that a command exists from one always-on line (`orion/dig/brief.py`). It has a size limit. Put detail in `help`.
- New personal text goes through the personal-terms check. The repo is public.
