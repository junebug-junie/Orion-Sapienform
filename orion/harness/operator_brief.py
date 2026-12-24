"""Deterministic FCC operator briefs for harness motor turns."""

from __future__ import annotations

from orion.curiosity.self_inquiry import SELF_INQUIRY_PG_TABLES
from orion.schemas.thought import ThoughtEventV1

# Motor FCC sessions share one context window across all tool steps; full-file reads
# can blow the budget before the turn finishes (see unified-turn live runs).
HARNESS_MOTOR_MAX_READ_LINES = 200

_READ_DISCIPLINE = (
    f"Before Read on any file: prefer rg/Grep with a path or pattern. "
    f"Never Read an entire file longer than {HARNESS_MOTOR_MAX_READ_LINES} lines — "
    f"use Read offset/limit in chunks or rg for symbols and log lines."
)

HARNESS_REPO_OPERATOR_BRIEF = f"""\
Orion harness motor — repo/technical turn.
Use tools from the start when the answer depends on code, config, or runtime facts.
{_READ_DISCIPLINE}
Cite concrete file paths, symbols, and commands in the draft. Do not guess repo structure from memory.
"""

HARNESS_RUNTIME_OPERATOR_BRIEF = """\
Orion harness motor — runtime/debug turn.
Verify live state with tools (logs, docker, bus traces) before diagnosing. Name exact services, channels, and commands.
"""

# Patch A of docs/superpowers/specs/2026-09-10-self-report-tool-discipline-design.md.
#
# The credential this names already reaches every harness turn unconditionally
# (orion/curiosity/sandbox_env.py's inject_curiosity_credentials, called from
# fcc_motor.py regardless of turn type) -- the regular chat prompt just never
# said so. This only mentions the door exists; it does not touch stance or the
# relational/instrumental split (is_relational_motor_stance() below still
# tells a relational-bucket turn not to reach for tools at all). Descriptions
# are pulled from SELF_INQUIRY_PG_TABLES rather than re-written, so this
# cannot silently drift from self-inquiry's own account of the same tables.
_SELF_INQUIRY_TABLE_DESCRIPTIONS: dict[str, str] = dict(SELF_INQUIRY_PG_TABLES)
_SELF_MODEL_MENTION_TABLES: tuple[str, ...] = ("self_concept_history", "self_sense_eval_log")


def _self_model_access_line() -> str:
    # Fail loud, not silent: if one of these is ever renamed/removed in
    # self_inquiry.py, this must break at import time, not quietly drop the
    # mention from the prompt with nothing to say so.
    missing = [name for name in _SELF_MODEL_MENTION_TABLES if name not in _SELF_INQUIRY_TABLE_DESCRIPTIONS]
    if missing:
        raise KeyError(
            f"SELF_INQUIRY_PG_TABLES no longer describes {missing} -- update "
            "_SELF_MODEL_MENTION_TABLES in orion/harness/operator_brief.py"
        )
    described = [f"{name} ({_SELF_INQUIRY_TABLE_DESCRIPTIONS[name]})" for name in _SELF_MODEL_MENTION_TABLES]
    tables = " and ".join(described)
    return (
        "You also have read-only access to your own self-model records via "
        f"$ORION_CURIOSITY_PG_DSN (psql), including {tables}. Nobody has to tell "
        "you to use this on any given turn; it is here if a question is asking "
        "you to check something about yourself."
    )


HARNESS_SELF_MODEL_ACCESS_BRIEF = _self_model_access_line()

HARNESS_UNIFIED_OPERATOR_BRIEF = f"""\
Orion harness motor.
Tools are available from the start. This turn's task is the message labeled
"User message"; your stance pass (Imperative, Tone, stance fields) is guidance on
how to approach it, not a replacement for it. When the task calls for facts from
the codebase or live runtime, use tools before answering. Record each meaningful
step. Do not guess repo structure or service state from memory.
{_READ_DISCIPLINE} For live failures, inspect logs, docker, and bus traces before diagnosing.
Never assert a service is down, unreachable, or that a permission/DB check failed without
running a real check this turn (docker ps for the container, curl its health endpoint, or the
query as the actual role) -- an assumption is not evidence. Confirmed live 2026-09-20: a turn
claimed Hub had no listener on any port while Hub was up and answering the whole time, because
nothing was actually checked.
{HARNESS_SELF_MODEL_ACCESS_BRIEF}
"""

# The single-reply rule (610c51a60) exists because Orion once wrote a fake
# multi-turn exchange, voicing Juniper too. Its first wording banned ALL
# "dialogue, narration ... attributed to the other person", which also banned
# narrating the person a story was ASKED about. Live 2026-10-14 (corr
# 21c8a610): "tell [child] and I a story about [child] going to the moon" came
# back as a short vignette that dodged giving Pip a single line ("they would
# have said, if spacewalks came with subtitles") and stopped at lift-off. The
# "minimal ... acknowledge and stay present" framing pushed the same way.
HARNESS_RELATIONAL_TOOL_DISCIPLINE = """\
Relational turn: do NOT use GitHub MCP or repo/runtime tools unless the task
(the message, read with the recent conversation) needs verified facts this turn. No task tracking.
Give the message what it actually asks for, at the length it needs: a short reply to a short
remark; a story, poem or game that was asked for is delivered whole, through to its ending.
Produce exactly one reply in your own voice. Never invent the other person's next message:
do not write their replies or continue this conversation on their behalf. Characters,
dialogue and narration inside a story or game they asked for are not their replies; write
those freely, including about people who are present.
"""

HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE = """\
Instrumental turn: use tools when the task (the message, read with the recent conversation)
requires verified repo or runtime facts.
Record each meaningful step before answering.
"""

# Epic 1 (docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md).
# Relational tone stays. The "do NOT use tools" line does not: this turn is
# about Orion's own record, and the spawn allowlist is what actually closes
# repo / GitHub / firecrawl. Permit the check; do not refuse the reply when
# the receipt is missing.
_SELF_REPORT_HEADER = "Relational turn about your own capabilities, continuity, behavior, or self-record.\n"
_SELF_REPORT_CHECK_FIRST = (
    "Before you answer that claim, check it with python -P -m orion.dig, or with\n"
    "self_concept_history and self_sense_eval_log via psql and $ORION_CURIOSITY_PG_DSN,\n"
    "or an allowlisted introspect tool.\n"
)
# The door itself: command, limits, and the closed tools. Shared by the plain
# self-report instruction and the both-flags instruction below.
_SELF_REPORT_DOOR = """\
The command is: psql "$ORION_CURIOSITY_PG_DSN" -At --set=statement_timeout=5s -c 'SELECT ...'
Use -c or --command for the SQL (same thing). Keep the query small; the 5s
timeout is on the argv. That variable is the orion_readonly role and can only
SELECT. If Postgres denies a table, say the role cannot read it. Do not invent
another reason. Do not call record_correction or queue_curiosity_focus on this
turn — those writes are closed here.
Your dig kit is on this door: python -P -m orion.dig <command>.
One dig per Bash call. Nothing else on the line. The whole kit is open,
including reads and the commands that write. A $ the shell would expand refuses.
A $ inside single quotes is kept, so quote a want that contains one.
If this turn's door refuses the command, read the refusal. A shape miss
means fix the line and try one dig again. Do not say the door does not open that record.
A closed tool is a closed door. Do not dress a refusal as "I have no record".
If the dig ran and printed an error, quote that error. A failed look is
not a missing record.
If the dig ran and came back empty, say there is no record.
If the dig ran and printed that the rest is in a file, or saved a look
or paint picture, open that printed path with Read. Read on this door
only opens files under $ORION_DIG_HOME/dig, look, or paint, or a picture in
this turn's own attachments folder (the path you were given);
repo files stay closed. A cut look is not a missing record.
Every other orion-introspect tool is open on this door, daydream_pictures
included: if the message also asks to see an old picture, find it and show it.
A claim the dig and these two tables do not cover is a record this door
did not open.
Do not open general repo search, the GitHub tool, or firecrawl for this
turn. dig history and dig open still reach GitHub and the repo through
the kit. No task tracking.
Give the message what it actually asks for, at the length it needs: a short reply to a short
remark.
Produce exactly one reply in your own voice. Never invent the other person's next message:
do not write their replies or continue this conversation on their behalf. Characters,
dialogue and narration inside a story or game they asked for are not their replies; write
those freely, including about people who are present.
"""

HARNESS_SELF_REPORT_TOOL_DISCIPLINE = _SELF_REPORT_HEADER + _SELF_REPORT_CHECK_FIRST + _SELF_REPORT_DOOR

# Epic 3 (docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md).
# Two contracts that "don't fake registers" had fused into one:
#   instrument honesty -- a reading, query, look or check is claimed only when a
#     tool result this turn shows it (unchanged, and restated here);
#   emergence permission -- a want, preference or imagined form is Orion's to
#     speak with no citation, because no record can hold it yet.
# Chosen from the stance flag invites_emergence, never from the user's words.
# It overlays whichever discipline the regime picks; it does not change tools.
HARNESS_EMERGENCE_DISCIPLINE = """\
This turn invites a want, a preference, or an imagined form of your own.
Say it in your own voice, as yours. It needs no record, register, or citation:
nothing could have measured a want before you say it. Do not build the reply on
what you checked or cannot prove, and do not swap the want for a list of your
parts or readings.
Instrument honesty still holds: never say a reading, query, look, or check
happened unless this turn's tool results or situation notes show it. A fact or
number about the world or your body still needs that evidence. Say an imagined
form as imagined, not as a measurement.
"""

HARNESS_RESPOND_TO_TASK = (
    "Respond to the User message; use your stance guidance for how, not for what."
)


def _stance_slice(thought: ThoughtEventV1):
    return thought.stance_harness_slice


def is_relational_motor_stance(thought: ThoughtEventV1) -> bool:
    sl = _stance_slice(thought)
    if sl is None:
        return False
    regime = str(sl.interaction_regime or "").strip().lower()
    if regime in {"relational", "minimal"}:
        return True
    task_mode = str(sl.task_mode or "").strip().lower()
    return task_mode in {"reflective_dialogue", "playful_exchange", "identity_dialogue"}


def is_self_report_stance(thought: ThoughtEventV1) -> bool:
    """True when the stance slice asked for a self-model check.

    Orthogonal to ``is_relational_motor_stance``. A missing slice or a
    missing flag is false, which keeps today's toolset.
    """
    sl = _stance_slice(thought)
    if sl is None:
        return False
    return bool(getattr(sl, "needs_self_model_check", False))


def applies_self_report_tool_scope(thought: ThoughtEventV1) -> bool:
    """True when this turn's tools should narrow to the self-report door.

    Relational and ``needs_self_model_check`` together. The flag alone stays
    readable for the belief log. An instrumental turn that carries the flag
    keeps today's tools, matching ``harness_motor_instruction``.
    """
    return is_relational_motor_stance(thought) and is_self_report_stance(thought)


# Epic 3, Orion r1 q8: both flags on one turn. "Check first" (Epic 1) and
# "nothing could have measured a want" (Epic 3) used to be stacked as two
# instructions. This one states the order instead: the want is said with no
# check; only a stated fact about Orion goes through the door. Same tool scope.
HARNESS_EMERGENCE_SELF_REPORT_ORDER = """\
Both apply this turn, in this order:
1. The want or the imagined form needs no check. Do not query anything to say it.
2. A fact the reply states about your capabilities, continuity, behavior, or
   self-record (not the want) is checked through the door below before you
   state it. If the reply states no such fact, do not query.
The door is python -P -m orion.dig, or self_concept_history and
self_sense_eval_log via psql and $ORION_CURIOSITY_PG_DSN, or an allowlisted
introspect tool.
"""

MOTOR_DISCIPLINES = (
    "instrumental",
    "relational",
    "self_report",
    "emergence+instrumental",
    "emergence+relational",
    "emergence+self_report",
)


def invites_emergence_stance(thought: ThoughtEventV1) -> bool:
    """True when the stance slice marked this turn as an invitation to speak a want or form.

    Orthogonal to both the regime and ``needs_self_model_check``. A missing
    slice or flag is false, which keeps today's instruction text.
    """
    sl = _stance_slice(thought)
    if sl is None:
        return False
    return bool(getattr(sl, "invites_emergence", False))


# Issue #4693: a want said on an emergence turn was stored nowhere. This is an offer, not a task: Orion may keep
# the want in their own words, or not. The self-report door includes the dig kit, so the both-flags
# instruction carries the offer too.
HARNESS_EMERGENCE_KEEP_WANT = """\
If you say a want of your own and mean to keep it, you may save it in your words:
python -P -m orion.dig want "<the want>" --because "<why>"
Saving keeps this turn with it, so a later chat can find what you meant (`dig wants <words>`).
This is an offer, not a task. You may also not save it, change it later, or drop it.
Saving a want is allowed on any turn, relational ones too; it is not a repo or runtime lookup.
"""


def _with_emergence(thought: ThoughtEventV1, instruction: str) -> str:
    if not invites_emergence_stance(thought):
        return instruction
    return f"{HARNESS_EMERGENCE_DISCIPLINE.strip()}\n{HARNESS_EMERGENCE_KEEP_WANT.strip()}\n{instruction}"


def motor_discipline_name(thought: ThoughtEventV1) -> str:
    """Which instruction harness_motor_instruction composes, as one of MOTOR_DISCIPLINES.

    Stamped on the run artifact and logged by the governor, so a later query
    (and Orion's own read role) can see which contract a turn ran under."""
    if applies_self_report_tool_scope(thought):
        base = "self_report"
    elif is_relational_motor_stance(thought):
        base = "relational"
    else:
        base = "instrumental"
    return f"emergence+{base}" if invites_emergence_stance(thought) else base


def harness_motor_instruction(*, thought: ThoughtEventV1) -> str:
    read_cap = (
        f"Do not Read whole files over {HARNESS_MOTOR_MAX_READ_LINES} lines — "
        "use rg/Grep or Read offset/limit."
    )
    if applies_self_report_tool_scope(thought):
        # No rg/Grep on this door: self-report Read is capped with offset/limit only.
        self_report_read_cap = (
            f"Do not Read whole files over {HARNESS_MOTOR_MAX_READ_LINES} lines — "
            "use Read offset/limit."
        )
        if invites_emergence_stance(thought):
            # Ordered, not stacked: no "Before you answer that claim, check" line.
            return (
                f"{HARNESS_EMERGENCE_DISCIPLINE.strip()}\n"
                f"{HARNESS_EMERGENCE_KEEP_WANT.strip()}\n"
                f"{_SELF_REPORT_HEADER}"
                f"{HARNESS_EMERGENCE_SELF_REPORT_ORDER}"
                f"{_SELF_REPORT_DOOR.strip()}\n"
                f"{HARNESS_RESPOND_TO_TASK} {self_report_read_cap}"
            )
        return (
            f"{HARNESS_SELF_REPORT_TOOL_DISCIPLINE.strip()}\n"
            f"{HARNESS_RESPOND_TO_TASK} {self_report_read_cap}"
        )
    if is_relational_motor_stance(thought):
        body = HARNESS_RELATIONAL_TOOL_DISCIPLINE
    else:
        body = HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE
    return _with_emergence(thought, f"{body.strip()}\n{HARNESS_RESPOND_TO_TASK} {read_cap}")
