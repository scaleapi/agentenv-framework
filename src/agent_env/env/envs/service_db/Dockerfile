FROM public.ecr.aws/docker/library/postgres:16-alpine@sha256:721873c34ceb9f8d8fc265984940dc982404c105f19ad51be9fdc5970a6080ea

# ServiceDBEnv - PostgreSQL database for MCP services
#
# Configuration via environment variables:
# - POSTGRES_USER (default: agentenv)
# - POSTGRES_PASSWORD (default: agentenv)
# - POSTGRES_DB (default: agentenv)
#
# MCP servers connect via DATABASE_URL:
# postgresql://agentenv:agentenv@servicedb:5432/agentenv

ENV POSTGRES_USER=agentenv
ENV POSTGRES_PASSWORD=agentenv
ENV POSTGRES_DB=agentenv

HEALTHCHECK --interval=5s --timeout=5s --retries=5 \
    CMD pg_isready -U ${POSTGRES_USER} -d ${POSTGRES_DB} || exit 1

EXPOSE 5432

# Every MCP server and website of a deploy connects to this one database. A deploy passes the same command
# (LocalPostgresStateProvider's SERVICE_DB_COMMAND); this is for the image started without one.
CMD ["postgres", "-c", "max_connections=300"]
