"""Views: stored documents that say how the explorer draws an object or a review, as a tree of host primitives or a
script that returns such trees."""

from agent_env.view.schema import (
    PRIMITIVES,
    VIEW_FORMAT,
    ViewDocument,
    ViewDocumentError,
    ViewInput,
    parse_view_document,
    tree_problems,
)

__all__ = [
    "PRIMITIVES",
    "VIEW_FORMAT",
    "ViewDocument",
    "ViewDocumentError",
    "ViewInput",
    "parse_view_document",
    "tree_problems",
]
