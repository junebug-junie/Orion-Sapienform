"""A fake SkyDb: each rule is (substring of the SQL, handler(params) -> rows or raises). First match wins."""
from __future__ import annotations

from typing import Any, Callable, Mapping

from orion.sky_trail.db import NoGrant

Rule = tuple[str, Callable[[Mapping[str, Any]], list[dict[str, Any]]]]


class FakeDb:
    def __init__(self, rules: list[Rule]) -> None:
        self.rules = rules
        self.sql: list[str] = []

    def query(self, sql: str, params: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        self.sql.append(sql)
        for needle, fn in self.rules:
            if needle in sql:
                return fn(params or {})
        return []


def rows(*r: dict[str, Any]) -> Callable[[Mapping[str, Any]], list[dict[str, Any]]]:
    return lambda _p: [dict(x) for x in r]


def denied(table: str) -> Callable[[Mapping[str, Any]], list[dict[str, Any]]]:
    def fn(_p: Mapping[str, Any]) -> list[dict[str, Any]]:
        raise NoGrant(table)
    return fn


def pk(col: str, typ: str = "text") -> Rule:
    return ("pg_catalog.pg_index", rows({"col": col, "typ": typ}))


ORGAN_OF = {"gpu_wait": "body", "metacog_observation": "metacognition", "action_outcome": "act",
            "curiosity_run": "curiosity", "chat_turn": "chat"}
ORGANS = ("body", "metacognition", "act", "curiosity", "chat")
NOW = 1764500000.0
