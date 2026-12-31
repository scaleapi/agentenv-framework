# Mistral Vibe, Mistral's own coding-agent CLI, behind agent-env's A2A agent framework.
FROM public.ecr.aws/docker/library/python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
# Vibe at a pinned release, in a virtualenv of its own so its pinned dependencies never meet the agent's; ripgrep and
# git are what its file and search tools call.
ARG VIBE_VERSION=3.2.10
# Two layers rather than one, so neither blob is large to push.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git ripgrep \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/vibe \
      && /opt/vibe/bin/pip install --no-cache-dir "mistral-vibe==${VIBE_VERSION}" \
      && ln -s /opt/vibe/bin/vibe /usr/local/bin/vibe \
      && vibe --version
WORKDIR /opt/agent
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# The model relay that counts the turn's model calls and adds the endpoint's credentials (shared_sources.toml).
COPY a2a_server.py entrypoint.sh ./
COPY model_relay/model_relay.py ./
# The CLI's cwd, /app, and its state under /data, fixed so neither follows the uid.
RUN useradd --create-home --uid 10001 agent && mkdir -p /app /data \
    && chown agent:agent /app /data && chmod 0755 entrypoint.sh
ENV A2A_PORT=8000 PYTHONPATH=/opt/agent HOME=/data VIBE_AGENT_DATA=/data/vibe-a2a
USER agent
WORKDIR /app
EXPOSE 8000
# CMD rather than ENTRYPOINT: Modal passes a sandbox's env to the image's CMD only.
CMD ["/opt/agent/entrypoint.sh"]
