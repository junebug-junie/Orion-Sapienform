"""Juniper's rest hours. One rule for all that must not reach her then: Hub's outreach, and a noticed feeling in chat.

Only the standard library is used: a hook that starts at every step of a turn reads it too.
"""
from __future__ import annotations


def in_quiet_hours(local_hour: int, start_hour: int, end_hour: int) -> bool:
    """True inside [start, end). ``start == end`` or either < 0 disables."""
    if start_hour < 0 or end_hour < 0 or start_hour == end_hour:
        return False
    if start_hour < end_hour:
        return start_hour <= local_hour < end_hour
    # Wraps midnight, e.g. 23 -> 8.
    return local_hour >= start_hour or local_hour < end_hour
