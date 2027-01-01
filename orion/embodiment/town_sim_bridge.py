"""Trusted town bridge: event inject, forecast poll, outbox publish (design §7).

Mirror/weather belongs in PR 5. This module never writes chat/memory rails.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any
from uuid import uuid4

from orion.core.bus.bus_schemas import BaseEnvelope
from orion.core.bus.resilience import publish_with_reconnect, run_subscription
from orion.embodiment import aitown_client
from orion.embodiment import town_mirror
from orion.embodiment.town_weather import (
    forecast_skip_reason,
    observation_from_forecast,
    reject_reason,
)
from orion.weather import openmeteo
from orion.schemas.town_sim import (
    TownSimEventRequestV1,
    TownSimEventResultV1,
    TownSimPredictionScoreV1,
    TownSimSceneResolvedV1,
    TownSimStoredV1,
)

log = logging.getLogger(__name__)

REQUEST = "orion:town:sim:event:request"
RESULT = "orion:town:sim:event:result"
STORED = "orion:town:sim:stored"
DIGEST = "orion:world_pulse:digest:item"

KINDS = {
    "town.sim.scene.resolved.v1": ("orion:town:sim:scene:resolved", TownSimSceneResolvedV1),
    "town.sim.prediction.scored.v1": ("orion:town:sim:prediction:scored", TownSimPredictionScoreV1),
}

# Envelope source.name -> allowed request.source
SOURCES = {
    "orion-hub": "juniper",
    "orion-cortex-exec": "orion",
    "orion-embodiment": "mirror",
}


class TownSimBridge:
    def __init__(self, worker: Any) -> None:
        self.worker = worker
        self.bus = worker._bus
        self.settings = worker._settings
        self.tasks: list[asyncio.Task] = []
        self._day_counts: dict[str, dict[str, int]] = {}
        # Witnesses for the open-quest gate (PR #6127). This bridge has no store of
        # its own and the refusal's result envelope is not persisted anywhere in this
        # repo, so the counts live here in-process and are served by GET /health
        # (worker.town_open_quest_snapshot); they reset on restart, like the town
        # session timer's own block. See open_quest_gate_status().
        self._gate_checks = 0
        self._gate_refusals = 0
        self._gate_unreadable = 0
        self._gate_last_open: int | None = None
        self._gate_last_check_ts: float | None = None
        self._gate_last_refusal_ts: float | None = None
        self._logged_weather_off = False
        self._logged_weather_url_half = False

    def start(self) -> None:
        if not getattr(self.settings, "town_sim_enabled", False):
            log.info("town sim bridge disabled")
            return
        self.tasks = [
            asyncio.create_task(
                run_subscription(
                    self.bus, REQUEST, self.handle, stop_event=self.worker._stop, name="town-sim-requests",
                )
            ),
            asyncio.create_task(
                run_subscription(
                    self.bus, STORED, self.stored, stop_event=self.worker._stop, name="town-sim-stored",
                )
            ),
            asyncio.create_task(
                run_subscription(
                    self.bus, DIGEST, self.digest, stop_event=self.worker._stop, name="town-sim-digest",
                )
            ),
            asyncio.create_task(self.poll()),
            asyncio.create_task(self.proposal_loop()),
            asyncio.create_task(self.weather_loop()),
        ]

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks = []

    async def _emit(self, channel: str, kind: str, payload: dict, correlation_id=None) -> BaseEnvelope:
        env = BaseEnvelope(
            kind=kind,
            source=self.worker._service_ref(),
            correlation_id=correlation_id or uuid4(),
            payload=payload,
        )
        await publish_with_reconnect(self.bus, channel, env, log_label="town_sim")
        return env

    def _game_day(self) -> str:
        # Wall-day bucket for caps (Convex minute is not always available here).
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _count(self, source: str) -> int:
        day = self._game_day()
        return self._day_counts.setdefault(day, {}).get(source, 0)

    def _bump(self, source: str) -> None:
        day = self._game_day()
        bucket = self._day_counts.setdefault(day, {})
        bucket[source] = bucket.get(source, 0) + 1

    async def _open_quest_count(self) -> int:
        # Town truth, not a local tally: every open quest on the board, not just
        # Orion's. A Quest record (core.ts:56-68) carries no source, so the
        # snapshot cannot say who opened one; core.ts:654 counts this same set
        # against its own MAX_OPEN_QUESTS, so this gate stays consistent with it.
        # Resolved quests (succeeded/failed/abandoned) stay in the state and must
        # not count. An empty board and an unreadable board are different answers,
        # so the three outcomes are named apart rather than collapsed by `or {}`:
        #   snapshot is null -> no default world (state.ts:32). sim/events:inject
        #                       throws 'no default world' on that same condition
        #                       (events.ts:27), so refusing here refuses exactly
        #                       what the write would have refused, and says which.
        #   state is absent  -> the world exists but has no state document yet;
        #                       sim/events:inject calls ensureState (events.ts:28)
        #                       and creates one with quests = {} (core.ts:231), so
        #                       zero open quests is the true count, not a failure.
        #   the read raises  -> refused (fail closed): refusing without proof is
        #                       safe, posting into a world you cannot see is not.
        snap = await asyncio.to_thread(
            aitown_client.convex_query, "sim/state:snapshot", {"events": 0},
        )
        self._gate_checks += 1
        self._gate_last_check_ts = time.time()
        if not isinstance(snap, dict):
            self._gate_unreadable += 1
            raise ValueError("town state unreadable: snapshot returned no default world")
        state = snap.get("state")
        if not isinstance(state, dict):
            log.info("orion quest gate: world has no state document yet, counting 0 open quests")
            return 0
        quests = state.get("quests") or {}
        return sum(
            1 for q in quests.values()
            if isinstance(q, dict) and q.get("status") == "open"
        )

    def open_quest_gate_status(self) -> dict[str, Any]:
        """What the open-quest gate costs and when it bit, for GET /health.

        In-process counters only: this bridge writes no row of its own, and the
        refusal's TownSimEventResultV1 on orion:town:sim:event:result is published
        and dropped -- nothing in this repo subscribes to persist it. So a shut
        quest lane was previously countable only from a container log that rolls in
        roughly 14 h. These counters reset when the bridge restarts.
        """
        return {
            "max": int(getattr(self.settings, "town_orion_open_quests_max", 2)),
            "checks": self._gate_checks,
            "refusals_at_cap": self._gate_refusals,
            "refusals_unreadable_board": self._gate_unreadable,
            "last_open_count": self._gate_last_open,
            "last_check_ts": self._gate_last_check_ts,
            "last_refusal_ts": self._gate_last_refusal_ts,
        }

    async def inject(self, request: TownSimEventRequestV1, producer: str) -> dict:
        if SOURCES.get(producer) != request.source:
            raise ValueError("producer/source mismatch")
        if self.worker._world_id and request.world_id not in (self.worker._world_id, "default"):
            # Allow "default" when caller does not know the Convex id yet.
            if request.world_id != self.worker._world_id:
                raise ValueError("wrong world")
        if request.source == "orion":
            cap = int(getattr(self.settings, "town_orion_events_per_day", 5))
            if self._count("orion") >= cap:
                raise ValueError(f"orion daily event cap ({cap})")
            if request.quest is not None:
                # EMBODIMENT_TOWN_ORION_OPEN_QUESTS_MAX, read here at last. Checked
                # before any write, so a refused quest spends no daily event slot.
                # Counts every open quest on the board, not just Orion's: the quest
                # record has no source, so the board is the unit of the limit, and a
                # full board closes Orion's quest lane until one resolves. The town's
                # own MAX_OPEN_QUESTS (core.ts) still bounds everyone at 10; this
                # check-then-write can only be pushed past up to that town cap.
                max_open = int(getattr(self.settings, "town_orion_open_quests_max", 2))
                # One bounded query per attempt (events: 0, census opt-in), and only
                # on a quest request. It is not self-limiting: a refusal returns
                # before _bump(), so it spends no daily event slot, which means a
                # shut lane can pay this read again on every attempt. The counts
                # below are what make that cost visible instead of guessed.
                open_now = await self._open_quest_count()
                self._gate_last_open = open_now
                if open_now >= max_open:
                    # The snapshot read above succeeded, so this is a full board, not
                    # a missing AITOWN_CONVEX_URL: name it so the two are not
                    # confused in the logs, and so the cost is countable.
                    self._gate_refusals += 1
                    self._gate_last_refusal_ts = time.time()
                    log.warning(
                        "orion quest refused at open-quest cap: %d open on the board, limit %d",
                        open_now, max_open,
                    )
                    raise ValueError(
                        f"orion open quest limit ({max_open}): {open_now} already open"
                    )
        if request.source == "mirror":
            cap = int(getattr(self.settings, "town_mirror_per_day", 3))
            if self._count("mirror") >= cap:
                raise ValueError(f"mirror daily event cap ({cap})")
        event = {
            "source": request.source,
            "kind": request.kind,
            "title": request.title,
            "place": request.place,
            "effects": [e.model_dump(exclude_none=True) for e in request.effects],
        }
        if request.quest:
            event["quest"] = request.quest.model_dump(mode="json")
        if request.source == "mirror" and request.source_ref is not None:
            # correlationId is the retain snapshotId (sha256). sourceRefId is the
            # external digest item_id or weather snapshot id for A9 audit rows.
            # Convex looks up the snapshot by correlationId (see mirror_keys.ts).
            event["sourceRefId"] = request.source_ref.id
            event["sourceRefKind"] = request.source_ref.kind
            event["correlationId"] = request.correlation_id
        result = await asyncio.to_thread(aitown_client.convex_mutation, "sim/events:inject", {"event": event})
        if not result or not result.get("accepted"):
            raise ValueError((result or {}).get("reason") or "inject refused")
        self._bump(request.source)
        if request.source == "mirror":
            self._bump(f"mirror:{request.kind}")
        if request.quest:
            # Open a quest forecast slot (legal = success). State/beliefs for the
            # cortex call are attached at forecast() time from sim/state:snapshot.
            await asyncio.to_thread(
                aitown_client.convex_mutation,
                "sim/predict:open",
                {
                    "targetId": result["eventId"],
                    "request": {
                        "kind": "quest",
                        "purpose": "quest_step",
                        "legal": ["success"],
                        "legal_meanings": {
                            "success": "quest goal conditions hold before deadline",
                            "none": "quest fails, is abandoned, or misses deadline",
                        },
                        "participants": list(request.quest.participants),
                        "title": request.title,
                        "place": request.place,
                        "goal": [c.model_dump(mode="json") for c in request.quest.goal],
                        # 3 min: poll is 5 s and cortex forecast gets 15 s; 30 s
                        # expired before a slow/refused attempt could submit.
                        "deadline": __import__("time").time() * 1000 + 180_000,
                    },
                },
            )
        return result

    async def handle(self, raw: dict) -> None:
        decoded = self.bus.codec.decode(raw.get("data"))
        if not decoded.ok:
            return
        env = decoded.envelope
        if env.kind != "town.sim.event.request.v1":
            return
        try:
            request = TownSimEventRequestV1.model_validate(env.payload)
        except Exception:
            log.warning("invalid town request")
            return
        try:
            result = await self.inject(request, env.source.name)
            payload = TownSimEventResultV1(
                correlation_id=request.correlation_id,
                world_id=request.world_id,
                accepted=True,
                reason="accepted",
                event_id=result.get("eventId"),
            )
        except Exception as exc:
            payload = TownSimEventResultV1(
                correlation_id=request.correlation_id,
                world_id=request.world_id,
                accepted=False,
                reason=str(exc)[:300],
            )
        await self._emit(RESULT, "town.sim.event.result.v1", payload.model_dump(mode="json"), env.correlation_id)

    async def forecast(self, row: dict) -> None:
        from orion.cognition.cortex_payload_extract import extract_cortex_payload_text
        from orion.cognition.plan_loader import build_plan_for_verb
        from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

        correlation = str(uuid4())
        request = dict(row.get("request") or {})
        brief = await asyncio.to_thread(self._forecast_state_brief, request)
        req = PlanExecutionRequest(
            plan=build_plan_for_verb("town_forecast", mode="quick"),
            args=PlanExecutionArgs(
                request_id=correlation,
                trigger_source="orion-embodiment",
                extra={"llm_route": "quick_background"},
            ),
            context={
                "user_message": json.dumps(brief),
                "metadata": {"surface": "aitown", "simulation": True},
                "structured_output_method": "json_object_only",
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        reply = f"{self.settings.cortex_result_prefix}:{uuid4()}"
        env = BaseEnvelope(
            kind=req.kind,
            source=self.worker._service_ref(),
            correlation_id=correlation,
            reply_to=reply,
            payload=req.model_dump(mode="json"),
        )
        result = await self.bus.rpc_request(
            self.settings.cortex_request_channel, env, reply_channel=reply, timeout_sec=15,
        )
        decoded = self.bus.codec.decode(result.get("data")) if isinstance(result, dict) and "data" in result else None
        payload = decoded.envelope.payload if decoded and decoded.ok else getattr(result, "payload", result)
        result_body = payload.get("result") if isinstance(payload, dict) else None
        text = extract_cortex_payload_text(result_body if isinstance(result_body, dict) else (payload or {}))
        probabilities = json.loads(text)
        await asyncio.to_thread(
            aitown_client.convex_mutation,
            "sim/predict:submit",
            {"targetId": row["targetId"], "probabilities": probabilities},
        )

    def _town_state_slice(self) -> dict[str, Any]:
        """Compact live town facts shared by propose + forecast prompts."""
        snap = aitown_client.convex_query("sim/state:snapshot", {"events": 5}) or {}
        state = snap.get("state") or {}
        characters = state.get("characters") or {}
        places = list((state.get("places") or {}).keys())[:20]
        stock = state.get("stock") or {}
        stock_keys = list(stock.keys())[:30] if isinstance(stock, dict) else []
        events = snap.get("events") or []
        recent = [
            {"kind": e.get("kind"), "title": e.get("title"), "place": e.get("place")}
            for e in events[:5]
            if isinstance(e, dict)
        ]
        beliefs: list[dict[str, Any]] = []
        if isinstance(characters, dict):
            for name, card in list(characters.items())[:12]:
                if not isinstance(card, dict):
                    continue
                held = card.get("beliefs") or card.get("facts") or {}
                if isinstance(held, dict) and held:
                    beliefs.append({"who": name, "held": dict(list(held.items())[:8])})
                elif isinstance(held, list) and held:
                    beliefs.append({"who": name, "held": held[:8]})
        return {
            "people": sorted(characters.keys()) if isinstance(characters, dict) else [],
            "places": places,
            "stock_keys": stock_keys,
            "recent_events": recent,
            "beliefs": beliefs,
            "minute": state.get("minute"),
        }

    def _proposal_state_brief(self) -> dict[str, Any]:
        """Compact town facts for town_add_event (entity rule needs real names)."""
        return {
            "note": "propose one modest town event from this state only",
            **self._town_state_slice(),
        }

    def _forecast_state_brief(self, request: dict[str, Any]) -> dict[str, Any]:
        """Design §6 inputs for town_forecast: request + state + belief slice."""
        legal = list(request.get("legal") or [])
        meanings = request.get("legal_meanings") or {}
        if not isinstance(meanings, dict):
            meanings = {}
        # Always explain none; fill missing legal labels with plain stubs.
        legal_meanings = {
            **{str(k): f"labelled result {k}" for k in legal if str(k) not in meanings},
            **{str(k): str(v) for k, v in meanings.items()},
            "none": str(meanings.get("none") or "no labelled result occurs"),
        }
        return {
            "note": (
                "forecast probabilities for each legal result id and none; "
                "use only the supplied state and beliefs"
            ),
            "request": {
                "kind": request.get("kind"),
                "purpose": request.get("purpose"),
                "legal": legal,
                "legal_meanings": legal_meanings,
                "participants": request.get("participants") or [],
                "title": request.get("title"),
                "place": request.get("place"),
                "goal": request.get("goal"),
                "deadline": request.get("deadline"),
            },
            **self._town_state_slice(),
        }

    async def propose_event(self) -> None:
        """Background path: ask cortex for one town_add_event proposal (design default)."""
        from orion.cognition.plan_loader import build_plan_for_verb
        from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

        if self._count("orion") >= int(getattr(self.settings, "town_orion_events_per_day", 5)):
            return
        correlation = str(uuid4())
        brief = await asyncio.to_thread(self._proposal_state_brief)
        req = PlanExecutionRequest(
            plan=build_plan_for_verb("town_add_event", mode="quick"),
            args=PlanExecutionArgs(
                request_id=correlation,
                trigger_source="orion-embodiment",
                extra={"llm_route": "quick_background"},
            ),
            context={
                "user_message": json.dumps(brief),
                "town_world_id": self.worker._world_id or "default",
                "town_request_id": f"background:{self._game_day()}:{correlation}",
                "metadata": {"surface": "aitown", "simulation": True},
                "structured_output_method": "json_object_only",
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        reply = f"{self.settings.cortex_result_prefix}:{uuid4()}"
        env = BaseEnvelope(
            kind=req.kind,
            source=self.worker._service_ref(),
            correlation_id=correlation,
            reply_to=reply,
            payload=req.model_dump(mode="json"),
        )
        await self.bus.rpc_request(
            self.settings.cortex_request_channel, env, reply_channel=reply, timeout_sec=30,
        )

    async def poll_once(self) -> None:
        pending = await asyncio.to_thread(aitown_client.convex_query, "sim/predict:pendingOutbox", {})
        for row in pending or []:
            channel, model = KINDS[row["kind"]]
            payload = model.model_validate(row["payload"]).model_dump(mode="json")
            await self._emit(channel, row["kind"], payload)
            # Ack only after sql-writer confirms (STORED). Publish alone does not retire.
        # Terminal-expire open forecasts past deadline so they do not sit forever.
        await asyncio.to_thread(aitown_client.convex_mutation, "sim/predict:expireOverdue", {})
        opens = await asyncio.to_thread(aitown_client.convex_query, "sim/predict:openList", {})
        for row in opens or []:
            try:
                await self.forecast(row)
            except Exception:
                log.info("town forecast missed/refused target=%s", row.get("targetId"), exc_info=True)

    async def stored(self, raw: dict) -> None:
        decoded = self.bus.codec.decode(raw.get("data"))
        if not decoded.ok:
            return
        env = decoded.envelope
        if env.kind != "town.sim.stored.v1" or env.source.name != "orion-sql-writer":
            return
        record = TownSimStoredV1.model_validate(env.payload)
        await asyncio.to_thread(
            aitown_client.convex_mutation,
            "sim/predict:acknowledge",
            {"eventId": record.event_id, "kind": record.record_kind},
        )

    async def proposal_loop(self) -> None:
        while not self.worker._stop.is_set():
            try:
                if getattr(self.settings, "town_orion_propose_enabled", False) and self.worker._world_id:
                    await self.propose_event()
            except Exception:
                log.warning("town event proposal failed", exc_info=True)
            try:
                await asyncio.wait_for(self.worker._stop.wait(), timeout=300)
            except asyncio.TimeoutError:
                pass

    async def poll(self) -> None:
        while not self.worker._stop.is_set():
            try:
                if self.worker._world_id:
                    await self.poll_once()
            except Exception:
                log.warning("town simulation bridge unavailable", exc_info=True)
            try:
                await asyncio.wait_for(self.worker._stop.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass

    async def _publish_mirror(self, request) -> None:
        """Publish a mirror request as embodiment so inject accepts source=mirror."""
        # Envelope correlation_id must be a UUID; mirror snapshot ids are sha256 hex
        # and stay on the payload (request.correlation_id / source_ref).
        env = BaseEnvelope(
            kind="town.sim.event.request.v1",
            source=self.worker._service_ref(),
            correlation_id=str(uuid4()),
            payload=request.model_dump(mode="json"),
        )
        await publish_with_reconnect(self.bus, REQUEST, env, log_label="town_mirror")

    async def digest(self, raw: dict) -> None:
        decoded = self.bus.codec.decode(raw.get("data"))
        if not decoded.ok:
            return
        env = decoded.envelope
        if env.kind != "world.pulse.digest.item.v1":
            return
        payload = env.payload if isinstance(env.payload, dict) else {}
        world_id = self.worker._world_id or "default"
        request = town_mirror.digest_request(payload, world_id)
        if request is None:
            return
        if self._count("mirror") >= int(getattr(self.settings, "town_mirror_per_day", 3)):
            log.info(
                "mirror daily cap reached; dropping digest %s count=%s parts=%s",
                request.source_ref.id if request.source_ref else "",
                self._count("mirror"),
                self._mirror_parts(),
            )
            return
        # Retain digest provenance before inject. created:false = already mirrored.
        retained = await asyncio.to_thread(
            aitown_client.convex_mutation,
            "sim/mirror:retainSnapshot",
            {
                "snapshotId": request.correlation_id,
                "kind": "digest",
                "providerUrl": None,
                "region": None,
                "observedAt": None,
                "fields": {"item_id": request.source_ref.id if request.source_ref else "", "category": payload.get("category")},
                "sourceRefId": request.source_ref.id if request.source_ref else "",
            },
        )
        # Skip only when retain already succeeded AND inject already accepted.
        # created:false with no acceptedEventId means a prior publish failed — retry.
        if retained and retained.get("created") is False and retained.get("acceptedEventId"):
            log.info(
                "mirror digest already accepted; skipping republish %s event=%s",
                request.correlation_id,
                retained.get("acceptedEventId"),
            )
            return
        await self._publish_mirror(request)

    def _weather_coords(self) -> tuple[float, float] | None:
        def coord(name: str) -> float | None:
            text = str(getattr(self.settings, name, "") or "").strip()
            if not text:
                return None
            try:
                return float(text)
            except ValueError:
                return None

        lat = coord("town_weather_lat")
        lon = coord("town_weather_lon")
        if lat is None or lon is None:
            return None
        return lat, lon

    def _weather_observation(self) -> tuple[dict, str, str] | None:
        """Public observation plus the provider and region labels.

        A configured URL is the old path. Otherwise use the chat forecast
        coordinates. Mild hours and a failed fetch return None.
        """
        url = str(getattr(self.settings, "town_weather_provider_url", "") or "").strip()
        region = str(getattr(self.settings, "town_weather_region", "") or "").strip()
        if url and not region:
            if not self._logged_weather_url_half:
                log.info("town weather off; url without region")
                self._logged_weather_url_half = True
            return None
        if url and region:
            import urllib.request
            try:
                with urllib.request.urlopen(url, timeout=10) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except Exception:
                log.info("town weather fetch failed", exc_info=True)
                return None
            if not isinstance(body, dict):
                return None
            return body, url, region
        coords = self._weather_coords()
        if coords is None:
            if not self._logged_weather_off:
                log.info("town weather off; no coordinates")
                self._logged_weather_off = True
            return None
        lat, lon = coords
        try:
            payload = openmeteo.forecast(
                lat, lon,
                current=("temperature_2m", "weather_code"),
                tz="UTC",
                timeout=10,
                temperature_unit="fahrenheit",
                forecast_days=1,
            )
        except Exception:
            log.info("town weather fetch failed", exc_info=True)
            return None
        body = observation_from_forecast(payload if isinstance(payload, dict) else {})
        if body is None:
            log.info(
                "town weather no spell reason=%s",
                forecast_skip_reason(payload if isinstance(payload, dict) else {}),
            )
            return None
        if not region:
            region = f"{lat:.4f},{lon:.4f}"
        return body, openmeteo.FORECAST_URL, region

    def _mirror_parts(self) -> str:
        bucket = self._day_counts.get(self._game_day(), {})
        parts = [
            f"{key.split(':', 1)[1]}={value}"
            for key, value in sorted(bucket.items())
            if key.startswith("mirror:")
        ]
        return ",".join(parts) or "none"

    async def weather_once(self) -> None:
        count = self._count("mirror")
        if count >= int(getattr(self.settings, "town_mirror_per_day", 3)):
            log.info(
                "town weather skipped reason=cap count=%s parts=%s",
                count,
                self._mirror_parts(),
            )
            return
        found = self._weather_observation()
        if found is None:
            return
        body, provider, region = found
        world_id = self.worker._world_id or "default"
        built = town_mirror.weather_request(body, world_id, provider, region)
        if built is None:
            log.info(
                "town weather observation rejected reason=%s",
                reject_reason(body) or "unknown",
            )
            return
        request, snapshot = built
        retained = await asyncio.to_thread(
            aitown_client.convex_mutation,
            "sim/mirror:retainSnapshot",
            {
                "snapshotId": snapshot["snapshot_id"],
                "kind": "weather",
                "providerUrl": snapshot.get("provider_url"),
                "region": snapshot.get("region"),
                "observedAt": snapshot.get("observed_at"),
                "fields": {k: snapshot[k] for k in ("condition", "observed_at", "region", "provider") if k in snapshot},
                "sourceRefId": snapshot["snapshot_id"],
            },
        )
        # Design §5: skip only when the same observation already produced an event.
        if retained and retained.get("created") is False and retained.get("acceptedEventId"):
            log.info(
                "mirror weather already accepted; skipping republish %s event=%s",
                snapshot["snapshot_id"],
                retained.get("acceptedEventId"),
            )
            return
        await self._publish_mirror(request)

    async def weather_loop(self) -> None:
        while not self.worker._stop.is_set():
            try:
                if self.worker._world_id:
                    await self.weather_once()
            except Exception:
                log.warning("town weather loop error", exc_info=True)
            try:
                await asyncio.wait_for(self.worker._stop.wait(), timeout=900)
            except asyncio.TimeoutError:
                pass
