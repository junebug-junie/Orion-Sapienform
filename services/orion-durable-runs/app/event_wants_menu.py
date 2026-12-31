"""The market's funded event wants, for Orion Prime's concerns (attention as the want competition, patch 2).

``GET /physiology/event-wants`` (app.main). Read-only on ``want_ledger`` and the two v1 source tables:

1. the LATEST decision of every event want (``decision->'want' ? 'event_ref'``, real producers only) in
   the last ``hours``, plus every older one (back ``OPEN_WINDOW_SEARCH_HOURS``) whose window is still open
   (#3558: a camera ask is decided once and stays open 7 days, so a 24 h ``hours`` dropped it from Prime's
   frame on day 2 while Juniper could still answer it). An older want with no known window end is not kept;
2. kept when that decision is ``funded`` and the event has not expired: the want's own window end, else
   ``opened_at`` + the family's ``deferrable_window_s``; a camera ask that is no longer ``open`` has
   expired too (Juniper answered it), and so has one whose card row does not exist (attention patch 4b: the ask
   bid before its card was inserted, and the insert never happened);
3. ordered by the market's net (highest first), then ``limit``.

``care_promoted`` (personality rev 4 runaway guard): a want inside the top ``limit`` by net that would be
outside it by its net WITHOUT the care term (the decision's ``personality:net_without_care`` trace). A
want funded on its net whose net without care is not positive would not be funded at all without care, so it
is care-promoted whatever its rank. Computed over every funded, unexpired want, before ``limit``.

This is the same market's record, not a second menu: nothing here scores or re-decides a want. The
label is the source row's own words (a read's title, an ask's question, an office visit's label, a curiosity
finding's answer from its run's finish row), so Prime can say what the event is; a cooling-act want's label comes from its own ref (the cabinet reading's node and time).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence

from orion.attention.win_offers import FAMILY as WIN_FAMILY
from orion.attention.win_offers import REF_PREFIX as WIN_PREFIX
from orion.someone.offers import FAMILY as SOMEONE_FAMILY
from orion.someone.offers import parse_ref as someone_offer_of
from orion.physiology.choice import SYNTHETIC_PRODUCERS
from orion.physiology.families import FamiliesConfig
from orion.physiology.personality_values import care_funded, care_promoted_keys, net_without_care
from orion.prime.wants import NEED_FAMILY, NEED_REF, need_of, reach_id_of_offer
from orion.schemas.physiology_want import FundedEventWantsV1, FundedEventWantV1
from orion.wants import needs as wn
from orion.wants.offers import FAMILY as WANT_FAMILY
from orion.wants.offers import REF_PREFIX as WANT_PREFIX
from orion.wants.story import as_list, as_time, held_wants

READ_PREFIX = "world_pulse_read_seed:"
ASK_PREFIX = "orion_ask:"
# The cooling world act (ladder retirement PR 5, orion/autonomy/shed_act.py): cabinet_reading:<node>:<UTC second>.
CABINET_PREFIX = "cabinet_reading:"
# An office visit (office camera design step C, services/orion-hub/scripts/office_reach_out.py).
OFFICE_PREFIX = "office_session:"
# A new philosophical curiosity finding (curiosity event wants step 3, services/orion-hub/scripts/curiosity_event_wants.py).
CURIOSITY_PREFIX = "curiosity_run:"
FINDING_LABEL_CHARS = 240
# A finished game sitting (game company patch 4, services/orion-hub/scripts/retro_sitting.py ``_post_event_want``).
SITTING_PREFIX = "retro_sitting:"
# How far back the menu searches for a want whose window is still open, whatever ``hours`` says: the
# longest event window (a camera ask, ``orion_ask.expires_at`` = created + 7 days; live max latest - decided_at
# 6 d 23:59) plus a day of margin. A want decided before this with a still-open window is not found.
# Older than ``hours``, only a want with its own ``window.latest`` still ahead is read (family windows are
# at most 24 h, so a want with no ``latest`` past ``hours`` is not open in practice; menu_from_rows drops it
# either way). The CASE guards the cast: one malformed ``latest`` must not fail Prime's whole read.
OPEN_WINDOW_SEARCH_HOURS = 192.0
MAX_HOURS = OPEN_WINDOW_SEARCH_HOURS
MAX_LIMIT = 50

SOMEONE_TABLE_SQL = ("SELECT coalesce(has_table_privilege(to_regclass('orion_someone_offer')::oid, 'SELECT'), false)"
                     " AND coalesce(has_table_privilege(to_regclass('orion_someone_event')::oid, 'SELECT'), false) AS present")
# A line is over once Orion did anything about that somebody after it, or cited what it was about ("open" cites the exchange).
SOMEONE_LABELS_SQL = """SELECT o.offer_id, o.label FROM orion_someone_offer o WHERE o.offer_id = ANY(%(ids)s::text[]) AND NOT EXISTS (
  SELECT 1 FROM orion_someone_event e WHERE e.stored_at > o.offered_at AND e.refused IS NULL
     AND (e.person_id = o.person_id OR e.cites @> jsonb_build_array(jsonb_build_object('ref', split_part(o.cause_ref, '#', 1)))
       OR EXISTS (SELECT 1 FROM person p WHERE p.person_id = e.person_id AND p.merged_into = o.person_id)))"""
LATEST_EVENT_DECISIONS_SQL = """
SELECT * FROM (
SELECT DISTINCT ON (want_id) want_id, family, outcome, decided_at, net,
       (decision->>'value_rank')::float AS value_rank,
       decision->'want'->>'event_ref' AS event_ref,
       (decision->'want'->>'salience')::float AS salience,
       decision->'want'->>'opened_at' AS opened_at,
       decision->'want'->'window'->>'latest' AS latest,
       decision->>'reason' AS reason,
       decision->'warnings' AS warnings
  FROM want_ledger
 WHERE decided_at >= %(search_since)s AND decision->'want' ? 'event_ref' AND NOT (producer = ANY(%(synthetic)s))
 ORDER BY want_id, decided_at DESC
) latest_decision
 WHERE decided_at >= %(since)s
    OR (outcome = 'funded'
        AND CASE WHEN latest ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}' THEN latest::timestamptz END > %(now)s)
"""

READ_LABELS_SQL = "SELECT seed_id, title, url FROM world_pulse_read_seed WHERE seed_id = ANY(%(ids)s)"
ASK_LABELS_SQL = "SELECT ask_id, question, status FROM orion_ask WHERE ask_id = ANY(%(ids)s)"
OFFICE_TABLE_SQL = "SELECT to_regclass('vision_office_session') IS NOT NULL AS present"
OFFICE_LABELS_SQL = "SELECT session_id, label, who_text FROM vision_office_session WHERE session_id = ANY(%(ids)s)"
SITTING_TABLE_SQL = "SELECT to_regclass('retro_sitting') IS NOT NULL AS present"
SITTING_LABELS_SQL = """
SELECT sitting_id, game_title, game_id, player_stated, started_at, last_input_at FROM retro_sitting
 WHERE sitting_id = ANY(%(ids)s)
"""
WIN_TABLE_SQL = "SELECT to_regclass('attention_win_offer') IS NOT NULL AS present"
# Only what happened: never the arm or why a win did not count.
WIN_LABELS_SQL = "SELECT win_id, what_happened FROM attention_win_offer WHERE win_id = ANY(%(ids)s)"
WANT_TABLE_SQL = "SELECT to_regclass('orion_want_offer') IS NOT NULL AS present"
WANT_LABELS_SQL = "SELECT offer_id, want_id, label, offered_at FROM orion_want_offer WHERE offer_id = ANY(%(ids)s)"
WANT_EVENTS_SQL = "SELECT * FROM orion_want_event WHERE want_id = ANY(%(ids)s)"
REACH_TABLE_SQL = "SELECT to_regclass('orion_need_reach') IS NOT NULL AS present"
REACH_ROWS_SQL = "SELECT * FROM orion_need_reach WHERE reach_id = ANY(%(ids)s)"
# What can answer an open need: a want said or held for it since.
NEED_ANSWERS_SQL = """
SELECT action, at, serves, from_need FROM orion_want_event
 WHERE from_need = ANY(%(ids)s) OR (action = 'held' AND cardinality(serves) > 0 AND at > %(since)s)
"""
# The run's latest finish row (this service's own table): the finding's own words.
FINISH_LABELS_SQL = """
SELECT DISTINCT ON (run_id) run_id, detail FROM substrate_durable_run_state
 WHERE run_id = ANY(%(ids)s) AND node = 'finish' AND status = 'completed'
 ORDER BY run_id, created_at DESC
"""


def finding_label(detail: Any) -> str:
    """A curiosity finding's head in its own words, from the run's finish row: the self-definition or lived
    answer Orion wrote (the answer itself), else the turn's finding text with leading markdown headings
    skipped (its head is often process narration). "" when the row carries no text."""
    if isinstance(detail, str):
        try:
            detail = json.loads(detail)
        except ValueError:
            return ""
    if not isinstance(detail, Mapping):
        return ""
    for key in ("self_definition", "lived_answer"):
        sub = detail.get(key)
        text = sub.get("text") if isinstance(sub, Mapping) else None
        if isinstance(text, str) and text.strip():
            break
    else:
        raw = str(detail.get("finding_text") or "")
        text = " ".join(ln.strip() for ln in raw.splitlines()
                        if ln.strip() and not ln.lstrip().startswith("#"))
    head = " ".join(str(text or "").split())
    if not head:
        return ""
    if len(head) > FINDING_LABEL_CHARS:
        head = head[: FINDING_LABEL_CHARS - 1] + "…"
    return f"a curiosity finding: {head}"[:300]


def sitting_label(row: Mapping[str, Any]) -> str:
    """A finished sitting in counts only (no model, no note): who as the page was told, what, how long, when.
    "Someone" unless the page was told "Juniper" (orion/retro/sitting.py who_words)."""
    who = "Juniper" if str(row.get("player_stated") or "") == "juniper" else "Someone"
    title = " ".join(str(row.get("game_title") or row.get("game_id") or "a game").split())[:80]
    start, last = _ts(row.get("started_at")), _ts(row.get("last_input_at"))
    minutes = int(round((last - start).total_seconds() / 60.0)) if start and last else None
    span = f" for {minutes} min" if minutes is not None else ""
    when = f", ended {last.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M')}Z" if last else ""
    return f"a game sitting: {who} played {title}{span}{when}"[:300]


def want_offers_open(refs: Sequence[str], offers: Sequence[Mapping[str, Any]],
                     events: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], set[str]]:
    """(labels, refs that are over) for ``want:<want_id>:<offer_id>`` refs. An offer is over once Orion answered it on the want itself
    after it was made (held again, rested, dropped, met, or a plan), and it never began if its row was not stored. New words
    alone are no answer."""
    labels: dict[str, str] = {}
    held = {w.want_id for w in held_wants([dict(e) for e in events])}
    for o in offers:
        at = as_time(o["offered_at"])
        answered = any(e["want_id"] == o["want_id"] and e["action"] != "changed" and as_time(e["at"]) > at for e in events)
        if o["want_id"] in held and not answered:
            labels[f"{WANT_PREFIX}{o['want_id']}:{o['offer_id']}"] = str(o["label"] or "")[:300]
    return labels, set(refs) - set(labels)


def reaches_as_offers(reaches: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The reaches that brought a want, as the offer rows ``want_offers_open`` reads. One whose need went quiet is over: its words are
    no longer true."""
    words = {w.want_id: w.words for w in held_wants([dict(e) for e in events])}
    out = []
    for row in reaches:
        r = wn.reach_of(row)
        if r.want_id in words and row.get("quiet_at") is None:
            out.append({"offer_id": r.event_ref.rsplit(":", 1)[-1], "want_id": r.want_id, "label": wn.reach_label(r, words[r.want_id], row["reached_at"]),
                        "offered_at": row["reached_at"]})
    return out


def open_needs(reaches: Sequence[Mapping[str, Any]], answers: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """ref -> label of each open need that still is one: not gone quiet, and no want said for it or held for that need since."""
    out: dict[str, str] = {}
    for row in reaches:
        r, at = wn.reach_of(row), as_time(row["reached_at"])
        answered = any(a["from_need"] == r.reach_id or a["action"] == "held" and r.need in as_list(a["serves"]) and as_time(a["at"]) > at
                       for a in answers)
        if r.want_id is None and row.get("quiet_at") is None and not answered:
            out[r.event_ref] = wn.reach_label(r, None, at)
    return out


def _ts(v: Any) -> Optional[datetime]:
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
    try:
        t = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def expires_at(row: Mapping[str, Any], families: Optional[FamiliesConfig]) -> Optional[datetime]:
    """The want's window end: its own ``latest``, else opened_at + the family window (as Choice reads it)."""
    latest = _ts(row.get("latest"))
    if latest is not None:
        return latest
    opened = _ts(row.get("opened_at"))
    cfg = families.get(str(row.get("family"))) if families is not None else None
    if opened is not None and cfg is not None and cfg.deferrable_window_s:
        return opened + timedelta(seconds=cfg.deferrable_window_s)
    return None


def menu_from_rows(rows: Sequence[Mapping[str, Any]], *, labels: Mapping[str, str], gone: set[str],
                   families: Optional[FamiliesConfig], now: datetime, limit: int,
                   since: Optional[datetime] = None) -> FundedEventWantsV1:
    """Pure: the funded, unexpired event wants, highest net first. ``gone``: event refs whose source row
    says the event is over (an answered ask). ``since`` (the ``hours`` bound): a want decided before it is
    kept only with a known window end still in the future (no end, no proof it is still open)."""
    keep: list[FundedEventWantV1] = []
    without_care: dict[str, Optional[float]] = {}
    for r in rows:
        ref = str(r.get("event_ref") or "")
        if r.get("outcome") != "funded" or not ref or ref in gone:
            continue
        end = expires_at(r, families)
        if end is not None and end <= now:
            continue
        decided = _ts(r.get("decided_at"))
        if since is not None and decided is not None and decided < since and end is None:
            continue
        keep.append(FundedEventWantV1(
            want_id=str(r["want_id"]), family=str(r["family"]), event_ref=ref,
            salience=r.get("salience"), value_rank=r.get("value_rank"), net=r.get("net"),
            decided_at=_ts(r["decided_at"]), expires_at=end, label=labels.get(ref, "")))
        without_care[str(r["want_id"])] = _without_care(r)
    keep.sort(key=lambda w: (-(w.net if w.net is not None else float("-inf")), w.event_ref))
    # An open attention.win offer stands after the ordinary list, as one line more: it takes no other want's place, so the
    # list is otherwise the same as for a held-back win. Always there: an offer Prime never sees cannot wake Prime.
    wins = [w for w in keep if w.family == WIN_FAMILY][:1]
    # A want Orion holds that something touched: the same rule, one line for each open offer. Never only one of them: an offer lives
    # 24 h, so one Prime ignores would hide every other want for a day. Orion holds at most 5, each with at most one open offer.
    # An open need stands with them, for the same reason (at most two need offers a day).
    # So does a line about somebody Orion opened: it counts for the same day.
    touched = [w for w in keep if w.family in (WANT_FAMILY, NEED_FAMILY, SOMEONE_FAMILY)]
    funded_open = len(keep)
    keep = [w for w in keep if w.family not in (WIN_FAMILY, WANT_FAMILY, NEED_FAMILY, SOMEONE_FAMILY)]
    promoted = _care_promoted(keep, without_care, limit)
    shown = [w.model_copy(update={"care_promoted": True}) if w.want_id in promoted else w for w in keep[:limit]]
    return FundedEventWantsV1(as_of=now, considered=len(rows), funded_open=funded_open, wants=[*shown, *wins, *touched])


def _without_care(row: Mapping[str, Any]) -> Optional[float]:
    """The row's score with no care term: its net without care. None when, without care, it would not
    have been funded at all (funded on its net, net without care not positive): care alone put it on
    the menu. A row with no net scores -inf (it sorts last either way)."""
    net = row.get("net")
    if net is None:
        return float("-inf")
    warnings = row.get("warnings")
    if isinstance(warnings, str):
        try:
            warnings = json.loads(warnings)
        except ValueError:
            warnings = []
    lines = [str(w) for w in warnings or [] if isinstance(w, str)]
    nwc = net_without_care(lines, float(net))
    if nwc is None:
        return float(net)
    # Funded only through care (counts the exploration floor; personality_values.care_funded).
    if care_funded("funded", row.get("reason"), float(net), lines):
        return None
    return nwc


def _care_promoted(keep: Sequence[FundedEventWantV1], without_care: Mapping[str, Optional[float]],
                   limit: int) -> set[str]:
    """want ids in the shown top ``limit`` only through care: funded only through care, or in the top
    ``limit`` by net and outside it by net without care. Keys sort ties the way the menu does (net,
    then event_ref), so a tie never reads as a promotion."""
    def key(w: FundedEventWantV1) -> str:
        return f"{w.event_ref}\x00{w.want_id}"
    with_c = {key(w): (w.net if w.net is not None else float("-inf")) for w in keep}
    without: dict[str, float] = {}
    care_only: set[str] = set()
    for w in keep:
        v = without_care.get(w.want_id, with_c[key(w)])
        if v is None:
            care_only.add(w.want_id)
            v = float("-inf")
        without[key(w)] = v
    out = care_promoted_keys(with_c, without, limit)
    shown = {w.want_id for w in keep[:limit]}
    return ({w.want_id for w in keep if key(w) in out} | care_only) & shown


def menu_payload(menu: FundedEventWantsV1, *, include_care: bool) -> dict:
    """The HTTP body. ``care_promoted`` only when the caller asked (``?care=1``): ``FundedEventWantV1`` is
    ``extra="forbid"``, so an orion-mind built before the field would reject every list it sees."""
    if include_care:
        return menu.model_dump(mode="json")
    return menu.model_dump(mode="json", exclude={"wants": {"__all__": {"care_promoted"}}})


async def read_menu(pool: Any, families: Optional[FamiliesConfig], *, now: datetime, hours: float,
                    limit: int, need_reach: bool = False) -> FundedEventWantsV1:
    """``need_reach``: ORION_NEED_REACH_ENABLED. Off, an offer a need made is on nobody's list, one made before the switch included."""
    hours = min(MAX_HOURS, max(0.1, float(hours)))
    limit = min(MAX_LIMIT, max(1, int(limit)))
    since = now - timedelta(hours=hours)
    async with pool.connection() as conn:
        rows = await (await conn.execute(LATEST_EVENT_DECISIONS_SQL, {
            "since": since, "search_since": now - timedelta(hours=max(hours, OPEN_WINDOW_SEARCH_HOURS)),
            "now": now, "synthetic": sorted(SYNTHETIC_PRODUCERS)})).fetchall()
        refs = [str(r["event_ref"] or "") for r in rows if r["outcome"] == "funded"]
        read_ids = sorted({x[len(READ_PREFIX):] for x in refs if x.startswith(READ_PREFIX)})
        ask_ids = sorted({x[len(ASK_PREFIX):] for x in refs if x.startswith(ASK_PREFIX)})
        office_ids = sorted({x[len(OFFICE_PREFIX):] for x in refs if x.startswith(OFFICE_PREFIX)})
        run_ids = sorted({x[len(CURIOSITY_PREFIX):] for x in refs if x.startswith(CURIOSITY_PREFIX)})
        sitting_ids = sorted({x[len(SITTING_PREFIX):] for x in refs if x.startswith(SITTING_PREFIX)})
        win_ids = sorted({x[len(WIN_PREFIX):] for x in refs if x.startswith(WIN_PREFIX)})
        want_refs = sorted({x for x in refs if x.startswith(WANT_PREFIX)})
        need_refs = sorted({x for x in refs if x.startswith(NEED_REF)})
        present = (await (await conn.execute(REACH_TABLE_SQL)).fetchall()) if need_reach and (want_refs or need_refs) else []
        need_reach = bool(present and present[0]["present"])
        labels: dict[str, str] = {}
        gone: set[str] = set()
        if read_ids:
            for r in await (await conn.execute(READ_LABELS_SQL, {"ids": read_ids})).fetchall():
                labels[f"{READ_PREFIX}{r['seed_id']}"] = f"a read finished: {r['title'] or r['url']}"[:300]
        for ref in refs:
            if ref.startswith(CABINET_PREFIX):
                # The ref is the reading itself (node and time), so the label needs no source-row read.
                node, _, at = ref[len(CABINET_PREFIX):].partition(":")
                labels[ref] = f"the {node} cabinet was warming at {at} (Orion's cooling act)"[:300]
        if ask_ids:
            found: set[str] = set()
            for r in await (await conn.execute(ASK_LABELS_SQL, {"ids": ask_ids})).fetchall():
                ref = f"{ASK_PREFIX}{r['ask_id']}"
                found.add(ref)
                labels[ref] = f"an open camera question to Juniper: {r['question']}"[:300]
                if r["status"] != "open":
                    gone.add(ref)
            # Attention patch 4b: a camera ask bids BEFORE its card is inserted, so a funded want can name a card that
            # never opened (it lost the insert to an open card for the same subject). No card, no concern. The funded row
            # is written before the opener's transaction commits, so for that moment a card that WILL open reads as
            # gone too: transient, the next read (every Prime thought) shows it.
            gone |= {f"{ASK_PREFIX}{i}" for i in ask_ids} - found
        present = (await (await conn.execute(OFFICE_TABLE_SQL)).fetchall()) if office_ids else []
        if present and present[0]["present"]:
            # The visit row's own label: "Juniper (probably) in the office: sitting at a desk, ...". A
            # visit that ended is still a concern until the want's window closes (Juniper may answer later).
            for r in await (await conn.execute(OFFICE_LABELS_SQL, {"ids": office_ids})).fetchall():
                labels[f"{OFFICE_PREFIX}{r['session_id']}"] = (
                    r["label"] or f"{r['who_text'] or 'someone'} in the office")[:300]
        present = (await (await conn.execute(SITTING_TABLE_SQL)).fetchall()) if sitting_ids else []
        if present and present[0]["present"]:
            for r in await (await conn.execute(SITTING_LABELS_SQL, {"ids": sitting_ids})).fetchall():
                labels[f"{SITTING_PREFIX}{r['sitting_id']}"] = sitting_label(r)
        present = (await (await conn.execute(WIN_TABLE_SQL)).fetchall()) if win_ids else []
        if present and present[0]["present"]:
            for r in await (await conn.execute(WIN_LABELS_SQL, {"ids": win_ids})).fetchall():
                labels[f"{WIN_PREFIX}{r['win_id']}"] = str(r["what_happened"] or "")[:300]
        present = (await (await conn.execute(WANT_TABLE_SQL)).fetchall()) if want_refs else []
        if present and present[0]["present"]:
            ids = [x[len(WANT_PREFIX):].partition(":") for x in want_refs]
            offers = await (await conn.execute(WANT_LABELS_SQL, {"ids": [o for _, _, o in ids]})).fetchall()
            events = await (await conn.execute(WANT_EVENTS_SQL, {"ids": sorted({w for w, _, _ in ids})})).fetchall()
            if need_reach:
                reaches = await (await conn.execute(REACH_ROWS_SQL, {"ids": [reach_id_of_offer(o) for _, _, o in ids]})).fetchall()
                offers = [*offers, *reaches_as_offers(reaches, events)]
            said, over = want_offers_open(want_refs, offers, events)
            labels.update(said)
            gone |= over
        if need_refs and need_reach:
            ids = [found[1] for found in map(need_of, need_refs) if found]
            reaches = await (await conn.execute(REACH_ROWS_SQL, {"ids": ids})).fetchall()
            first = min((r["reached_at"] for r in reaches), default=now)
            answers = await (await conn.execute(NEED_ANSWERS_SQL, {"ids": ids, "since": first})).fetchall()
            labels.update(open_needs(reaches, answers))
        gone |= {x for x in need_refs if x not in labels}
        someone_refs = {x: found[1] for x in refs if (found := someone_offer_of(x))}
        present = (await (await conn.execute(SOMEONE_TABLE_SQL)).fetchall()) if someone_refs else []
        if present and present[0]["present"]:
            said = {r["offer_id"]: r["label"] for r in await (await conn.execute(SOMEONE_LABELS_SQL, {"ids": list(someone_refs.values())})).fetchall()}
            labels.update({ref: str(said[o])[:300] for ref, o in someone_refs.items() if o in said})
        gone |= {x for x in someone_refs if x not in labels}  # no words, or answered: no line
        if run_ids:
            for r in await (await conn.execute(FINISH_LABELS_SQL, {"ids": run_ids})).fetchall():
                label = finding_label(r["detail"])
                if label:
                    labels[f"{CURIOSITY_PREFIX}{r['run_id']}"] = label
    return menu_from_rows(rows, labels=labels, gone=gone, families=families, now=now, limit=limit, since=since)


__all__ = ["FINISH_LABELS_SQL", "LATEST_EVENT_DECISIONS_SQL", "OPEN_WINDOW_SEARCH_HOURS", "OFFICE_LABELS_SQL", "SITTING_LABELS_SQL", "finding_label",
           "sitting_label", "OFFICE_TABLE_SQL", "expires_at", "menu_from_rows",
           "menu_payload", "read_menu"]
