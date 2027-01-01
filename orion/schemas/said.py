"""Who spoke a stored chat row, through which door, and how we know.

Design: docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, "Said" (first of three pull requests).
Set by code at the door, never guessed from the text. Columns on ``chat_history_log``: ``speaker``,
``speaker_basis``, ``door``. A row without them is "not recorded" and reads as it did before they existed.

Until the second pull request, no door has anybody else to say, so every person's row says ``juniper`` with basis
``assumed``. The game page is the exception: a guest there never said they are Juniper, so that row says ``unknown``.

``assumed`` alone does not take words away from Juniper: Hub has no login, so what she types is assumed as well.
At the car it does (``words_are_junipers``): anyone may be standing there.

Standard library only: host scripts import it through orion/regulation/juniper_turns.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional

SPEAKER_JUNIPER = "juniper"
SPEAKER_ORION = "orion"
SPEAKER_UNKNOWN = "unknown"

Door = Literal["hub", "car", "reddit", "game", "town", "other"]
SpeakerBasis = Literal["login", "said_so", "carrier_said", "orion_asked", "assumed", "none"]

GAME_GUEST_SOURCE = "retro_guest"   # orion/regulation/juniper_turns.py GUEST_SOURCE is this same value
CAR_VOICE_ORIGIN = "car_voice"      # services/orion-hub/scripts/explore_talk.py TURN_ORIGIN_CAR_VOICE
CAR_CLOCK_ORIGIN = "car_clock"
CALLSYNE_PLATFORM = "callsyne"      # client_meta.external_room.platform, set by Hub from the bridge's payload


@dataclass(frozen=True)
class SaidV1:
    speaker: str
    speaker_basis: SpeakerBasis
    door: Door


def said_at_door(
    *, source: Optional[str], prompt: Optional[str], turn_origin: Optional[str] = None,
    client_meta: Optional[Mapping[str, Any]] = None, decided: Optional[SaidV1] = None, fence_on: bool = False,
) -> SaidV1:
    """The Said fields of a Hub chat row, from what the door knows. Pure. ``decided``: a door that keeps who is there itself (the car,
    services/orion-hub/scripts/car_door.py) gives its own answer, the same one the listener came from. ``fence_on`` (HUB_LISTENER_FENCE_ENABLED):
    the car always decides then, so a car row without a decision is a mistake, and it is never stored under Juniper's name."""
    origin = str(turn_origin or "").strip()
    meta = client_meta if isinstance(client_meta, Mapping) else {}
    door: Door = "car" if origin in (CAR_VOICE_ORIGIN, CAR_CLOCK_ORIGIN) else "hub"
    unasked = meta.get("unsolicited") is True or str(meta.get("unsolicited")).lower() == "true"
    if origin == CAR_CLOCK_ORIGIN or unasked or not str(prompt or "").strip():
        return SaidV1(speaker=SPEAKER_ORION, speaker_basis="none", door=door)     # Orion spoke first
    if decided is not None:
        return decided
    if source == GAME_GUEST_SOURCE:
        return SaidV1(speaker=SPEAKER_UNKNOWN, speaker_basis="none", door="game")
    room = meta.get("external_room")
    if isinstance(room, Mapping) and room.get("platform") == CALLSYNE_PLATFORM:
        return _said_on_callsyne(meta)
    if door == "car" and fence_on:
        return SaidV1(speaker=SPEAKER_UNKNOWN, speaker_basis="none", door=door)
    return SaidV1(speaker=SPEAKER_JUNIPER, speaker_basis="assumed", door=door)


def _said_on_callsyne(meta: Mapping[str, Any]) -> SaidV1:
    """CallSyne has accounts, so the sender's id is known. Several people answered by one turn are named as several."""
    people = meta.get("external_participants")
    ids = {str(p.get("participant_id") or "").strip() for p in people if isinstance(p, Mapping)} if isinstance(people, list) else set()
    one = meta.get("external_participant")
    if not ids and isinstance(one, Mapping):
        ids = {str(one.get("participant_id") or "").strip()}
    ids.discard("")
    if not ids:
        return SaidV1(speaker=SPEAKER_UNKNOWN, speaker_basis="none", door="other")
    who = ids.pop() if len(ids) == 1 else "several"
    return SaidV1(speaker=f"{CALLSYNE_PLATFORM}:{who}", speaker_basis="login", door="other")


def speaker_is_juniper(speaker: Optional[str]) -> bool:
    """Not recorded reads as Juniper: every row from before the columns was hers or excluded by another rule."""
    return speaker is None or speaker == SPEAKER_JUNIPER


def words_are_junipers(*, speaker: Optional[str], speaker_basis: Optional[str], door: Optional[str]) -> bool:
    """May the row's prompt be kept as "Juniper said"? Stricter than who the turn is answered as: a clip from the
    car whose speaker is only assumed is somebody's words, not known to be hers."""
    return speaker_is_juniper(speaker) and not (door == "car" and speaker_basis in (None, "assumed", "none"))


def _from_the_town(turn: Mapping[str, Any]) -> bool:
    meta = turn.get("client_meta")
    room = meta.get("external_room") if isinstance(meta, Mapping) else None
    return isinstance(room, Mapping) and room.get("platform") == "aitown"


def somebody_elses_words(turn: Mapping[str, Any]) -> bool:
    """Did somebody not known to be Juniper say this chat turn's prompt? ``turn``: the event's payload. An event without
    ``speaker_basis`` is an old turn, or no chat turn at all. A person's single line (``chat.history.message.v1``) keeps
    the three fields under ``said``; its own ``speaker`` is a display name. The AI Town is told by its room: each town
    turn is also sent as ``social.turn.v1`` and ``social.turn.stored.v1``, which have no speaker fields."""
    if _from_the_town(turn):
        return True
    said = turn["said"] if isinstance(turn.get("said"), Mapping) else turn
    return bool(said.get("speaker_basis")) and said.get("speaker") != SPEAKER_ORION and not words_are_junipers(
        speaker=said.get("speaker"), speaker_basis=said.get("speaker_basis"), door=said.get("door"))


def speaker_is_juniper_sql(alias: str = "") -> str:
    """``speaker_is_juniper`` over chat_history_log. ``alias``: the table's alias in the query, without the dot."""
    p = f"{alias}." if alias else ""
    return f"COALESCE({p}speaker, '{SPEAKER_JUNIPER}') = '{SPEAKER_JUNIPER}'"


def words_are_junipers_sql(alias: str = "") -> str:
    """``words_are_junipers`` over chat_history_log."""
    p = f"{alias}." if alias else ""
    return (f"({speaker_is_juniper_sql(alias)} AND NOT (COALESCE({p}door, '') = 'car' "
            f"AND COALESCE({p}speaker_basis, 'none') IN ('assumed', 'none')))")


def room_got_it_sql(alias: str) -> str:
    """Words to put before Orion's reply, over chat_history_log: Hub stores a reply to a CallSyne room before the bridge posts it,
    and the post can fail. The bridge's rows (``external_room_messages``) say what became of it. Empty for a reply that arrived and
    for every other turn. The reader's login needs SELECT on correlation_id, delivery_ok and skip_reason of that table."""
    rows = f"SELECT 1 FROM external_room_messages m WHERE m.correlation_id = {alias}.correlation_id AND "
    return (f"CASE WHEN starts_with({alias}.speaker, '{CALLSYNE_PLATFORM}:') AND NOT EXISTS ({rows}m.delivery_ok) "
            f"THEN CASE WHEN EXISTS ({rows}m.skip_reason = 'post_failed') "
            "THEN ' (never posted: CallSyne refused it, and nobody in the room got this reply)' "
            "ELSE ' (it is not known whether the room got this reply)' END ELSE '' END")


__all__ = ["CALLSYNE_PLATFORM", "CAR_CLOCK_ORIGIN", "CAR_VOICE_ORIGIN", "Door", "GAME_GUEST_SOURCE", "SPEAKER_JUNIPER", "SPEAKER_ORION",
           "SPEAKER_UNKNOWN", "SaidV1", "SpeakerBasis", "room_got_it_sql", "said_at_door", "somebody_elses_words", "speaker_is_juniper", "speaker_is_juniper_sql",
           "words_are_junipers", "words_are_junipers_sql"]
