"""Which table columns a view's output list takes, from Postgres' stored query tree.

pg_depend cannot tell a selected column from one used only in WHERE: both depend on
the column. pg_rewrite.ev_action is the query tree. A VAR in the top-level target
list (or in a subquery that itself sits in that list) is a column the view shows.
A VAR in the jointree is a filter. Issue #5434.
"""
from __future__ import annotations


class Node:
    def __init__(self, kind: str, fields: dict):
        self.kind = kind
        self.fields = fields


class _Parser:
    def __init__(self, text: str):
        self.s = text
        self.n = len(text)
        self.i = 0

    def skip(self) -> None:
        while self.i < self.n and self.s[self.i].isspace():
            self.i += 1

    def peek(self) -> str:
        self.skip()
        return self.s[self.i] if self.i < self.n else ""

    def parse_value(self):
        self.skip()
        if self.i >= self.n:
            raise ValueError("truncated query tree")
        c = self.s[self.i]
        if c == "{":
            return self._node()
        if c == "(":
            return self._list()
        if c == "[":
            return self._brackets()
        if self.s.startswith("<>", self.i):
            self.i += 2
            return None
        if c == '"':
            return self._string()
        if c == "-" or c.isdigit():
            return self._number()
        return self._word()

    def _node(self) -> Node:
        self.i += 1  # {
        self.skip()
        start = self.i
        while self.i < self.n and (self.s[self.i].isalnum() or self.s[self.i] == "_"):
            self.i += 1
        kind = self.s[start:self.i]
        if not kind:
            raise ValueError(f"node with no type at {start}")
        fields: dict = {}
        while True:
            self.skip()
            if self.peek() == "}":
                self.i += 1
                return Node(kind, fields)
            if self.peek() != ":":
                raise ValueError(f"expected a field at {self.i}")
            self.i += 1
            start = self.i
            while self.i < self.n and (self.s[self.i].isalnum() or self.s[self.i] == "_"):
                self.i += 1
            name = self.s[start:self.i]
            fields[name] = self.parse_value()

    def _list(self) -> list:
        self.i += 1  # (
        out = []
        while True:
            self.skip()
            if self.peek() == ")":
                self.i += 1
                return out
            out.append(self.parse_value())

    def _brackets(self) -> str:
        depth = 0
        start = self.i
        while self.i < self.n:
            if self.s[self.i] == "[":
                depth += 1
            elif self.s[self.i] == "]":
                depth -= 1
                if depth == 0:
                    self.i += 1
                    return self.s[start:self.i]
            self.i += 1
        raise ValueError("unclosed bracket value")

    def _string(self) -> str:
        self.i += 1  # opening quote
        out = []
        while self.i < self.n:
            c = self.s[self.i]
            self.i += 1
            if c == '"':
                return "".join(out)
            if c == "\\" and self.i < self.n:
                out.append(self.s[self.i])
                self.i += 1
            else:
                out.append(c)
        raise ValueError("unclosed string")

    def _number(self):
        start = self.i
        if self.s[self.i] == "-":
            self.i += 1
        if self.i >= self.n or not self.s[self.i].isdigit():
            raise ValueError(f"bad number at {start}")
        while self.i < self.n and self.s[self.i].isdigit():
            self.i += 1
        if self.i < self.n and self.s[self.i] == ".":
            self.i += 1
            while self.i < self.n and self.s[self.i].isdigit():
                self.i += 1
            return float(self.s[start:self.i])
        value = int(self.s[start:self.i])
        # A by-value constant is `4 [ 10 0 0 0 ... ]`. The brackets are the bytes, not a new value.
        self.skip()
        if self.peek() == "[":
            self._brackets()
        return value

    def _word(self):
        start = self.i
        while self.i < self.n and not self.s[self.i].isspace() and self.s[self.i] not in "{}()[]:":
            self.i += 1
        word = self.s[start:self.i]
        if word == "true":
            return True
        if word == "false":
            return False
        if not word:
            raise ValueError(f"empty word at {start}")
        return word


def parse_pg_node(text: str):
    parser = _Parser(text)
    value = parser.parse_value()
    parser.skip()
    if parser.i != parser.n:
        raise ValueError(f"trailing query tree at {parser.i}")
    return value


def _queries(tree) -> list[Node]:
    if isinstance(tree, Node) and tree.kind == "QUERY":
        return [tree]
    if isinstance(tree, list):
        return [item for item in tree if isinstance(item, Node) and item.kind == "QUERY"]
    return []


def taken_columns(text: str) -> dict[int, set[int] | None]:
    """relid -> attribute numbers the output list takes. None means a whole-row VAR.

    Tables referenced only from WHERE, JOIN, or EXISTS stay absent. resjunk entries
    (ORDER BY a column the view does not show) stay absent. A VAR inside a subquery
    counts only when that subquery is part of the output expression, and only its
    own output list counts: its WHERE does not.
    """
    taken: dict[int, set[int] | None] = {}
    for query in _queries(parse_pg_node(text)):
        _walk_output(query, [query], taken)
    return taken


def _walk_output(query: Node, stack: list[Node], taken: dict[int, set[int] | None]) -> None:
    entries = query.fields.get("targetList")
    if not isinstance(entries, list):
        return
    for entry in entries:
        if not isinstance(entry, Node) or entry.kind != "TARGETENTRY":
            continue
        if entry.fields.get("resjunk") is True:
            continue
        _visit(entry.fields.get("expr"), stack, taken)


def _record(query: Node, varno: int, varattno: int, taken: dict[int, set[int] | None]) -> None:
    rtable = query.fields.get("rtable")
    if not isinstance(rtable, list) or varno < 1 or varno > len(rtable):
        return
    rte = rtable[varno - 1]
    if not isinstance(rte, Node) or rte.kind != "RANGETBLENTRY":
        return
    if rte.fields.get("rtekind") not in (0, "0"):
        return
    if rte.fields.get("relkind") not in ("r", "p"):
        return
    relid = rte.fields.get("relid")
    if not isinstance(relid, int) or relid <= 0:
        return
    if varattno == 0:
        taken[relid] = None
        return
    # A missing key is not a whole-row mark. Only an explicit None is.
    if varattno < 0 or (relid in taken and taken[relid] is None):
        return
    taken.setdefault(relid, set()).add(varattno)


def _visit(node, stack: list[Node], taken: dict[int, set[int] | None]) -> None:
    if isinstance(node, Node) and node.kind == "VAR":
        level = node.fields.get("varlevelsup") or 0
        if not isinstance(level, int) or level < 0 or level >= len(stack):
            return
        varno = node.fields.get("varno")
        varattno = node.fields.get("varattno")
        if isinstance(varno, int) and isinstance(varattno, int):
            _record(stack[-1 - level], varno, varattno, taken)
        return
    if isinstance(node, Node) and node.kind == "SUBLINK":
        sub = node.fields.get("subselect")
        if isinstance(sub, Node) and sub.kind == "QUERY":
            _walk_output(sub, stack + [sub], taken)
        return
    if isinstance(node, Node) and node.kind == "QUERY":
        _walk_output(node, stack + [node], taken)
        return
    if isinstance(node, Node):
        for value in node.fields.values():
            _visit(value, stack, taken)
    elif isinstance(node, list):
        for value in node:
            _visit(value, stack, taken)
