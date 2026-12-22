"""Thought-path recorder for the mind atlas (Patch 1).

Pure in-memory state. The mirror feeds it one message at a time. A segment is
kept only after the correlation id has one cross-organ hop. It closes after
`idle_sec` with no message, or on shutdown. A later message with the same id
starts a new segment.

A step is a change of (organ, channel). The same pair again only refreshes the
idle clock. The stored list is capped at `max_steps`: the first `max_steps - 1`
steps stay, and the last slot is the newest step. `step_count` is the real count.

Before the first cross-organ hop the recorder keeps only the first step and the
latest step. Same-organ channel changes in between are not stored. That is the
memory bound in the design: full step lists exist only for ids that already hopped.
When any of those steps were dropped, `step_count` still counts them and
`truncated` is true, so the row does not read as a complete path.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

from orion.schemas.bus_traffic import (
    BUS_TRACT_CHANNEL,
    BusTractStepV1,
    BusTractV1,
)

DEFAULT_TRACT_IDLE_SEC = 120.0
DEFAULT_TRACT_MAX_STEPS = 200


@dataclass
class _Step:
    organ: str
    channel: str
    node: str | None
    epoch: float

    @property
    def key(self) -> tuple[str, str]:
        return (self.organ, self.channel)


@dataclass
class _Open:
    correlation_id: str
    last_epoch: float
    first: _Step
    latest: _Step
    promoted: bool = False
    started_at: float = 0.0
    steps: list[_Step] = field(default_factory=list)
    step_count: int = 0
    # (organ, channel) changes seen before the first hop, including the first.
    pre_hop_steps: int = 1
    organs: set[str] = field(default_factory=set)
    truncated: bool = False


def _to_wire(step: _Step, started_at: float) -> BusTractStepV1:
    return BusTractStepV1(
        organ=step.organ,
        channel=step.channel,
        node=step.node,
        offset_ms=max(0, int(round((step.epoch - started_at) * 1000))),
    )


class TractRecorder:
    def __init__(
        self,
        *,
        idle_sec: float = DEFAULT_TRACT_IDLE_SEC,
        max_steps: int = DEFAULT_TRACT_MAX_STEPS,
        skip_channel: str = BUS_TRACT_CHANNEL,
    ) -> None:
        if max_steps < 2:
            raise ValueError("max_steps must keep a first step and a last step")
        self._idle_sec = idle_sec
        self._max_steps = max_steps
        self._skip_channel = skip_channel
        self._open: dict[str, _Open] = {}

    def __len__(self) -> int:
        return len(self._open)

    def observe(
        self,
        *,
        correlation_id: str | None,
        organ: str,
        channel: str,
        node: str | None,
        now_epoch: float,
    ) -> None:
        if not correlation_id or channel == self._skip_channel or not organ:
            return
        step = _Step(organ=organ, channel=channel, node=node, epoch=now_epoch)
        current = self._open.get(correlation_id)
        if current is None:
            self._open[correlation_id] = _Open(
                correlation_id=correlation_id,
                last_epoch=now_epoch,
                first=step,
                latest=step,
            )
            return
        current.last_epoch = now_epoch
        if step.key == current.latest.key:
            current.latest = step
            if current.promoted and current.steps:
                # The last stored step is this same pair. Move its time so the
                # segment end matches the last message, without adding a step.
                current.steps[-1] = step
            return
        if not current.promoted:
            if step.organ == current.first.organ:
                current.latest = step
                current.pre_hop_steps += 1
                return
            self._promote(current, step)
            return
        current.latest = step
        self._append(current, step)

    def sweep(self, now_epoch: float) -> list[BusTractV1]:
        """Close segments quiet for `idle_sec`. Ids that never hopped are dropped."""
        return self._close(now_epoch, closed_by="idle", only_idle=True)

    def flush_shutdown(self, now_epoch: float) -> list[BusTractV1]:
        """Close every hopped segment, idle or not. `closed_by` is shutdown."""
        return self._close(now_epoch, closed_by="shutdown", only_idle=False)

    def _promote(self, current: _Open, hop: _Step) -> None:
        current.promoted = True
        current.started_at = current.first.epoch
        current.steps = []
        current.step_count = 0
        current.organs = set()
        kept = 1
        self._append(current, current.first)
        if current.latest.key != current.first.key:
            self._append(current, current.latest)
            kept = 2
        left_out = current.pre_hop_steps - kept
        if left_out > 0:
            current.step_count += left_out
            current.truncated = True
        if hop.key != current.latest.key:
            self._append(current, hop)
        current.latest = hop

    def _append(self, current: _Open, step: _Step) -> None:
        current.step_count += 1
        current.organs.add(step.organ)
        if len(current.steps) < self._max_steps:
            current.steps.append(step)
            return
        current.steps[-1] = step
        current.truncated = True

    def _close(self, now_epoch: float, *, closed_by: str, only_idle: bool) -> list[BusTractV1]:
        out: list[BusTractV1] = []
        for cid in list(self._open):
            current = self._open[cid]
            idle = now_epoch - current.last_epoch >= self._idle_sec
            if only_idle and not idle:
                continue
            del self._open[cid]
            if not current.promoted or current.step_count < 2:
                continue
            started = datetime.fromtimestamp(current.started_at, tz=timezone.utc)
            ended = datetime.fromtimestamp(current.last_epoch, tz=timezone.utc)
            out.append(
                BusTractV1(
                    correlation_id=cid,
                    segment_started_at=started,
                    ended_at=ended,
                    closed_by=closed_by,  # type: ignore[arg-type]
                    steps=[_to_wire(step, current.started_at) for step in current.steps],
                    step_count=current.step_count,
                    organ_count=len(current.organs),
                    truncated=current.truncated,
                )
            )
        return out


def enqueue_segments(pending: "deque[BusTractV1]", segments: list[BusTractV1], *, maxlen: int) -> int:
    """Append closed segments. When the queue is full, drop the oldest and count it."""
    dropped = 0
    for segment in segments:
        if maxlen > 0 and len(pending) >= maxlen:
            pending.popleft()
            dropped += 1
        pending.append(segment)
    return dropped


def take_batch(pending: "deque[BusTractV1]", limit: int) -> list[BusTractV1]:
    out: list[BusTractV1] = []
    while pending and len(out) < limit:
        out.append(pending.popleft())
    return out


def restore_batch(pending: "deque[BusTractV1]", batch: list[BusTractV1]) -> None:
    """Put a failed publish back at the front, in the same order."""
    for segment in reversed(batch):
        pending.appendleft(segment)
