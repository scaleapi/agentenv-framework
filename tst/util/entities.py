"""A small stored world for tests of what runs read: images, MCP servers, an office (a multi env of servers) and an
agent, each put in the configured stores. Every call puts a new version, so a test publishes one by calling again."""

from agent_env.a2a_agent import A2AAgent
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.artifact.store import get_artifact_store
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv


def image(image_id: str, **fields) -> DockerImageArtifact:
    """An image held as a tarball unless ``fields`` say otherwise (``source_digest``, ``image_digest``)."""
    return get_artifact_store().put_document(DockerImageArtifact(**{
        "id": image_id, "description": image_id, "image_name": f"registry.example/{image_id}:v1",
        "tar_gz_s3_url": f"s3://bucket/{image_id}.tar.gz", **fields}))


def server(env_id: str, **image_fields) -> MCPServerEnv:
    """An MCP server env on a new version of its image ``<env_id>-image``."""
    return MCPServerEnv.put(id=env_id, docker_image_artifact=image(f"{env_id}-image", **image_fields),
                            environment_name=env_id)


def agent(agent_id: str, **image_fields) -> A2AAgent:
    """An agent on a new version of its image ``<agent_id>-image``."""
    return A2AAgent.put(id=agent_id, docker_image_artifact=image(f"{agent_id}-image", **image_fields))


def office(children=("crm", "desk"), *, env_id: str = "office", agent_id: str | None = "solver",
           **image_fields) -> MultiEnv:
    """``office``, a multi env holding a new version of each server in ``children``, their images taking
    ``image_fields``, and a new version of the agent ``agent_id`` unless it's None."""
    env = MultiEnv.put(id=env_id, mcp_server_envs=[server(child, **image_fields) for child in children])
    if agent_id:
        agent(agent_id)
    return env
