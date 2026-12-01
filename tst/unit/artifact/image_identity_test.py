"""An image's identity is what it is, whichever build of it ran: its build context's content hash, else the registry
digest it is pinned to; an image held only as a tarball has none beyond its artifact version."""

import pytest

from agent_env.artifact.artifacts.docker_image import DockerImageArtifact

SOURCE, DIGEST = "sha256:" + "a" * 64, "sha256:" + "b" * 64


@pytest.mark.parametrize("fields, identity", [
    ({"source_digest": SOURCE, "image_digest": DIGEST}, f"source:{SOURCE}"),
    ({"image_digest": DIGEST}, f"registry:{DIGEST}"),
    ({"image_name": f"registry.example/img:v1@{DIGEST}"}, f"registry:{DIGEST}"),
    ({"tar_gz_s3_url": "s3://bucket/img.tar.gz"}, None),
])
def test_an_images_identity(fields, identity):
    image = DockerImageArtifact(**{"id": "img", "description": "d", "image_name": "registry.example/img:v1", **fields})

    assert image.image_identity == identity
