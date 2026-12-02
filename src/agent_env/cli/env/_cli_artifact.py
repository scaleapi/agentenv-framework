"""Resolve an existing CLI artifact before attaching it to an env."""

import click

from agent_env.artifact import Artifact, CliArtifact
from agent_env.store.base import NotFoundError


def cli_artifact_ref(ref: str) -> dict:
    artifact_id, version = ref, None
    id_part, separator, version_part = ref.rpartition("@")
    if separator and id_part:
        if not version_part.isdecimal() or int(version_part) < 1:
            raise click.BadParameter("Expected ID or ID@VERSION with a positive integer version",
                                     param_hint="--cli-artifact")
        artifact_id, version = id_part, int(version_part)
    if not artifact_id:
        raise click.BadParameter("Artifact ID must be non-empty", param_hint="--cli-artifact")
    try:
        artifact = Artifact.get(artifact_id, version)
    except NotFoundError:
        raise click.ClickException(f"Artifact {ref!r} not found")
    if not isinstance(artifact, CliArtifact):
        raise click.ClickException(f"Artifact {artifact_id!r} is type {artifact.type!r}, expected 'cli'")
    return {"id": artifact.id, "version": artifact.version}
