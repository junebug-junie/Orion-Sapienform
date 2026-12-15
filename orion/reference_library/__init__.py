"""Reference shelf: documents Juniper chose, searched by her and by Orion."""

from orion.reference_library.shelf import (
    Document,
    Hit,
    Passage,
    SearchResult,
    ShelfError,
    library_gate,
    load_shelf,
    open_passage,
    search,
)

__all__ = [
    "Document",
    "Hit",
    "Passage",
    "SearchResult",
    "ShelfError",
    "library_gate",
    "load_shelf",
    "open_passage",
    "search",
]
