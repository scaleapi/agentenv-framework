"""Views: what an environment can draw of its data for a person, as pages of panels. A server declares each view with
``@view``; ``views`` lists them and ``render`` draws one page, under ``RENDER_EXTENSION_URI``."""
from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator

from .transfers import RelativePath

#: ``views`` (GET) answers a ``ViewList``; ``render`` (POST) takes a ``RenderRequest`` and answers a ``RenderReply``.
RENDER_EXTENSION_URI = "urn:agentenv:render/v1"
DEFAULT_RENDER_LIMIT = 100


class View(BaseModel):
    """A view a server can draw; ``parameters`` is a JSON Schema object whose every property is an ``enum``."""

    name: str
    title: str
    parameters: dict


class ViewList(BaseModel):
    views: list[View]


class RenderRequest(BaseModel):
    """One page of ``view``: ``cursor`` is the one the page before it answered, None for the first."""

    view: str
    params: dict[str, str] = {}
    cursor: Optional[str] = None
    limit: int = Field(default=DEFAULT_RENDER_LIMIT, ge=1, strict=True)


class TableColumn(BaseModel):
    key: str
    label: str


class TablePanel(BaseModel):
    """Each row maps a column's ``key`` to its cell."""

    kind: Literal["table"] = "table"
    title: Optional[str] = None
    columns: list[TableColumn]
    rows: list[dict[str, Any]]


class KeyValueItem(BaseModel):
    key: str
    value: Any


class KeyValuePanel(BaseModel):
    kind: Literal["key_value"] = "key_value"
    title: Optional[str] = None
    items: list[KeyValueItem]


class TextPanel(BaseModel):
    kind: Literal["text"] = "text"
    title: Optional[str] = None
    text: str
    markdown: bool = False


class FramePanel(BaseModel):
    """A picture the environment drew, inline as base64."""

    kind: Literal["frame"] = "frame"
    title: Optional[str] = None
    data: str
    media_type: str
    alt: str


class FilePanel(BaseModel):
    """One of the loaded Universe's files by its ``path`` there, or a recording the run stored by its ``recording``
    name."""

    kind: Literal["file"] = "file"
    title: Optional[str] = None
    path: Optional[RelativePath] = None
    recording: Optional[str] = None

    @model_validator(mode="after")
    def _names_one(self) -> FilePanel:
        if (self.path is None) == (self.recording is None):
            raise ValueError("a file panel names a path or a recording, one of them")
        return self


Panel = Annotated[Union[TablePanel, KeyValuePanel, TextPanel, FramePanel, FilePanel], Field(discriminator="kind")]


class RenderReply(BaseModel):
    """A page of panels; ``cursor`` asks for the next page, and None means this page is the last."""

    panels: list[Panel]
    cursor: Optional[str] = None
