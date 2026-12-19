"""ViewArtifact — a view document (``agentenv-view/v1``) and the files it ships, as a versioned artifact.

A view is a folder: ``entry`` (``view.json`` by default) holds the document, and a scripted view names its script among
the folder's files. Every file goes in one FileArtifactUniverse under one object-store prefix per write, as a CLI's do.
The document is checked against the format before anything is stored, so a broken view fails when it's written and
not when someone opens it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Mapping, Optional

from pydantic import Field

from agent_env.artifact.artifact import Artifact
from agent_env.store.ids import derive_id
from agent_env.view.schema import ViewDocument, ViewDocumentError, parse_view_document

if TYPE_CHECKING:
    from agent_env.artifact.artifacts.file_artifact_universe import FileArtifactUniverse
    from agent_env.bundle.authoring import AuthoringContext
    from agent_env.entity.export import ExportContext

DEFAULT_ENTRY = "view.json"


class ViewArtifact(Artifact):
    type: Literal["view"] = "view"

    title: str = Field(description="The document's title, kept here so a listing needn't read every document")
    view_files_id: str = Field(description="ID of the FileArtifactUniverse bundling every file of the view")
    view_files_version: int = Field(description="The version of that universe this version of the view wrote")
    view_object_url: str = Field(description="Object-store prefix where the view's files live")
    entry: str = Field(default=DEFAULT_ENTRY, description="The file among the view's files holding its document")

    toml_keys: ClassVar[dict[str, type]] = {"entry": str}

    @classmethod
    def put(
        cls,
        id: str,
        *,
        view_dir: Optional[Path] = None,
        files: Optional[Mapping[str, Path]] = None,
        entry: str = DEFAULT_ENTRY,
    ) -> "ViewArtifact":
        """Write the view in ``view_dir``, or the ``files`` given by their paths in the view, ``entry`` among them.
        Raises ViewDocumentError when the document breaks the format."""
        from agent_env.artifact.artifacts.file_artifact_universe import FileArtifactUniverse
        from agent_env.artifact.store import get_artifact_store

        if (view_dir is None) == (files is None):
            raise ValueError("specify exactly one of view_dir or files")
        if view_dir is not None:
            if not view_dir.is_dir():
                raise ValueError(f"view_dir {view_dir} is not a directory")
            files = {p.relative_to(view_dir).as_posix(): p for p in sorted(view_dir.rglob("*")) if p.is_file()}
        if entry not in files:
            raise ValueError(f"entry {entry!r} isn't among the view's files")
        document = parse_view_document(Path(files[entry]).read_bytes(), files=set(files), entry=entry)

        store = get_artifact_store()
        prefix = store.attempt_prefix(cls.model_fields["type"].default, id)
        universe = FileArtifactUniverse.put_bundled(id=derive_id(id, "files"), files=dict(files), prefix_url=prefix)
        instance = cls(id=id, title=document.title, view_files_id=universe.id, view_files_version=universe.version,
                       view_object_url=prefix, entry=entry)
        return store.put_document(instance)

    @classmethod
    def accept_toml(cls, data: dict, ctx: AuthoringContext) -> dict:
        """The keys of ``data``, an artifact.toml, a view takes, with its document checked against the format. Raises
        BundleError listing every problem."""
        files = ctx.try_files(empty_ok=True)
        problems = [ctx.no_files("a view document")] if files == {} else []
        fields, more = ctx.accepted(data, **cls.toml_keys)
        problems += more
        entry = fields.get("entry", DEFAULT_ENTRY)
        if files:
            if entry not in files:
                problems.append(ctx.config_problem(f"entry {entry!r} isn't one of this folder's files"))
            else:
                try:
                    parse_view_document(files[entry].read_bytes(), files=set(files), entry=entry)
                except ViewDocumentError as e:
                    problems += [f"{entry}: {problem}" for problem in e.problems]
        if problems:
            ctx.refuse(problems)
        return fields

    @classmethod
    def from_toml(cls, data: dict, ctx: AuthoringContext) -> "ViewArtifact":
        """Write the view in the bundle folder: every file its folder walk lists."""
        fields = cls.accept_toml(data, ctx)
        return cls.put(ctx.id, files=ctx.files(), entry=fields.get("entry", DEFAULT_ENTRY))

    def to_toml(self, out: ExportContext) -> dict:
        """The artifact.toml of a folder holding the view's files, as this version wrote them under its own prefix."""
        out.tree(self.view_object_url)
        toml: dict[str, Any] = {"type": self.type}
        if self.entry != DEFAULT_ENTRY:
            toml["entry"] = self.entry
        return toml

    def get_view_files(self) -> "FileArtifactUniverse":
        from agent_env.artifact.artifacts.file_artifact_universe import FileArtifactUniverse
        return FileArtifactUniverse.get(self.view_files_id, self.view_files_version)

    def document(self) -> dict[str, Any]:
        """The view document as the explorer serves it: ``entry``'s JSON, with a scripted view's script inlined in
        place of its file name."""
        files = self.get_view_files().get_file_artifacts()
        raw = files[self.entry].load()
        parsed: ViewDocument = parse_view_document(raw, files=set(files), entry=self.entry)
        document = json.loads(raw)
        if parsed.script is not None:
            document["script"] = files[parsed.script].load().decode("utf-8")
        return document
