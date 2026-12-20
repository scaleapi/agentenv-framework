# The env's clock: the egress proxy, one static Go binary, and agent-env's libfaketime and its TLS shim, taken from
# agent-env's sources as clock/ and egress/ (shared_sources.toml) and built for this image's libc (Debian bookworm) in
# stages of their own, so no toolchain is left in the image.
FROM public.ecr.aws/docker/library/golang:1.26.11-bookworm@sha256:dc40a13b61304647ed7e5d581d246b86413dfc29d63c6d018310feb93cd98fc0 AS egress
COPY egress/ /egress/
RUN cd /egress && go vet ./... && go test -count=1 ./... \
    && CGO_ENABLED=0 GOFLAGS=-mod=readonly go build -trimpath -ldflags=-s -o /out/egress .

FROM public.ecr.aws/docker/library/python:3.11-slim@sha256:c20888b6acdd1e63e1c433a185bf3ad162c0288fe484616ce062e0d28add2900 AS clock
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential patch curl ca-certificates
COPY clock/ /clock/
RUN sh /clock/build.sh /out

# The Prime Agent CLI for this machine's platform: Prime Intellect's release tarball, the glibc binary with the Python
# runtime and bundled skills it finds beside it, fetched from GitHub by version and checked against the sha256 the
# release's SHA256SUMS publishes, in a stage of its own; never the installer, which is piped into a shell. And uv, which
# builds the CLI's Python kernel, checked against its published sha256. install.sh brings the same builds.
FROM public.ecr.aws/docker/library/python:3.11-slim@sha256:c20888b6acdd1e63e1c433a185bf3ad162c0288fe484616ce062e0d28add2900 AS prime
ARG PRIME_AGENT_VERSION=0.10.10
ARG PRIME_AGENT_SHA256_X64=e9296ca88b4a452d2557b43121d9ef13854ea879cf64cb4bd2a92adc73c2a8e2
ARG PRIME_AGENT_SHA256_ARM64=b4e87d833e01f18b890d3d49a8f5a1ba2b69a3ddd5b1591b19b9873a60f85527
ARG UV_VERSION=0.13.1
ARG UV_SHA256_X64=6c86040a8f045ab9adc9e3ec4cdafa03fd00e9a988ed2bf28971c7fc2d0debd0
ARG UV_SHA256_ARM64=345a8308e4d1835cdfaadf692836fd3137a6d45864773f05ad7bf59442b1ba16
RUN set -eu; \
    apt-get update && apt-get install -y --no-install-recommends ca-certificates curl; \
    case "$(uname -m)" in x86_64) cpu=x64 uv_cpu=x86_64 sha256=$PRIME_AGENT_SHA256_X64 uv_sha256=$UV_SHA256_X64 ;; \
      aarch64) cpu=arm64 uv_cpu=aarch64 sha256=$PRIME_AGENT_SHA256_ARM64 uv_sha256=$UV_SHA256_ARM64 ;; \
      *) echo "Prime Agent has no build for $(uname -m)" >&2; exit 1 ;; esac; \
    archive=prime-agent-$PRIME_AGENT_VERSION-linux-$cpu.tar.gz; \
    curl -fsSL --proto '=https' --tlsv1.2 --retry 3 -o "/tmp/$archive" \
      "https://github.com/PrimeIntellect-ai/prime-agent/releases/download/v$PRIME_AGENT_VERSION/$archive"; \
    echo "$sha256  /tmp/$archive" | sha256sum -c -; \
    mkdir -p /out/prime-agent; \
    tar -xzf "/tmp/$archive" -C /out/prime-agent --no-same-owner; \
    uv_archive=uv-$uv_cpu-unknown-linux-musl.tar.gz; \
    curl -fsSL --proto '=https' --tlsv1.2 --retry 3 -o "/tmp/$uv_archive" \
      "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$uv_archive"; \
    echo "$uv_sha256  /tmp/$uv_archive" | sha256sum -c -; \
    tar -xzf "/tmp/$uv_archive" -C /tmp; \
    install -m 0755 "/tmp/uv-$uv_cpu-unknown-linux-musl/uv" /out/uv

FROM public.ecr.aws/docker/library/python:3.11-slim@sha256:c20888b6acdd1e63e1c433a185bf3ad162c0288fe484616ce062e0d28add2900
# poppler-utils: pdftoppm, for the pages of a PDF a task attaches. ripgrep: rg, which the model's commands reach for.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl poppler-utils ripgrep \
    && rm -rf /var/lib/apt/lists/*
COPY --from=prime /out/prime-agent /opt/prime-agent
COPY --from=prime /out/uv /usr/local/bin/uv
RUN ln -s /opt/prime-agent/prime-agent /usr/local/bin/prime-agent
WORKDIR /opt/agent
COPY requirements.txt model-requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r model-requirements.txt
# install.sh and run.sh are install/v1's: in the image, so they stay in its build context.
COPY a2a_server.py prime_bridge.py prime_kit.py prime_agent_atif.py entrypoint.sh install.sh run.sh ./
# Every clocked agent's egress rule, which the bridge imports, the clock page's format it reads, the model relay each
# CLI run calls the endpoint through, and the follower that feeds the atif/1 adapter (shared_sources.toml).
COPY agent_clock/agent_egress.py clock/clockpage.py model_relay/model_relay.py tail_follow/tail_follow.py ./
# The CLI's cwd, /app, and the agent's home, which holds each context's CLI state and the skills, fixed so neither
# follows the uid.
RUN useradd --create-home --uid 10001 agent && mkdir -p /app && chown agent:agent /app && chmod 0755 entrypoint.sh
# The CLI's Python kernel, which runs the model's code: a venv on uv's own Python 3.11 holding the CLI's runtime, its
# bundled skills' packages and the model's file readers, built by the CLI's own install step, as the agent's user,
# whose it stays so the kernel may add a skill's packages, and before the clock's preload is in place. Under /opt,
# where the egress proxy's boot adds its CA to certifi's bundle. No cache, and no agent dir of the build's, is left.
ENV PRIME_AGENT_KERNEL_VENV=/opt/prime-kernel/venv
RUN install -d -o agent -g agent /opt/prime-kernel \
    && runuser -u agent -- env HOME=/home/agent UV_CACHE_DIR=/tmp/prime-uv-cache PI_PACKAGE_DIR=/opt/prime-agent \
        PRIME_AGENT_CODING_AGENT_DIR=/tmp/prime-bootstrap prime-agent --prime-agent-bootstrap \
    && runuser -u agent -- env HOME=/home/agent UV_CACHE_DIR=/tmp/prime-uv-cache \
        uv pip install --no-config --quiet --python /opt/prime-kernel/venv/bin/python -r model-requirements.txt \
    && rm -rf /tmp/prime-uv-cache /tmp/prime-bootstrap
# The env's clock: the follower and the egress proxy, each as its own user, under root's supervisord (root.conf), and
# agent-env's libfaketime and its TLS shim preloaded into every process, faking only the agent's (clock.conf). The
# follower's config is the agent's user's to write (agentenv_protocol.a2a_agent.clock) and the follower's to read.
RUN pip install --no-cache-dir supervisor==4.2.5 \
    && useradd --system --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin agentenv-clock \
    && useradd --system --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin agentenv-egress \
    && mkdir -p /usr/local/lib/agentenv-clock /usr/local/lib/agentenv-egress /etc/agentenv \
    && install -d -o agent -g agentenv-clock -m 2750 /etc/agentenv/clock \
    && touch /etc/agentenv/ca.pem \
    && cp /etc/ssl/certs/ca-certificates.crt /etc/agentenv/ca-bundle.pem \
    && cp /etc/ssl/certs/ca-certificates.crt /usr/local/lib/agentenv-egress/roots.pem
COPY --from=clock /out/libfaketimeMT.so.1 /out/libtls_realtime.so /usr/local/lib/agentenv-clock/
COPY --from=egress /out/egress /usr/local/lib/agentenv-egress/egress
COPY clock/clockpage.py clock/clock-follower /usr/local/lib/agentenv-clock/
COPY clock/clock.conf /etc/agentenv/clock.conf
COPY root.conf /etc/agentenv/root.conf
COPY start-agent /usr/local/bin/start-agent
RUN sed -i -e "s/^AGENTENV_SESSION_UID=.*/AGENTENV_SESSION_UID=$(id -u agent)/" \
        -e "s/^AGENTENV_CLOCK_PAGE_UID=.*/AGENTENV_CLOCK_PAGE_UID=$(id -u agentenv-clock)/" /etc/agentenv/clock.conf \
    && chmod 0755 /usr/local/lib/agentenv-clock/clock-follower /usr/local/bin/start-agent \
    && printf '%s\n' /usr/local/lib/agentenv-clock/libfaketimeMT.so.1 /usr/local/lib/agentenv-clock/libtls_realtime.so \
        > /etc/ld.so.preload
# Whichever process starts the CLI, it finds its runtime beside it, never checks for a release, fetches no catalog and
# reports nothing home; prime_bridge sets the same for every run.
ENV A2A_PORT=8000 PYTHONPATH=/opt/agent HOME=/home/agent PI_PACKAGE_DIR=/opt/prime-agent PI_OFFLINE=1 \
    PI_SKIP_VERSION_CHECK=1 DO_NOT_TRACK=1 PRIME_AGENT_TELEMETRY=0
WORKDIR /app
EXPOSE 8000
# Starts as root, which start-agent needs for the clock; the A2A server and the CLI run as the agent's user. CMD rather
# than ENTRYPOINT: Modal passes a sandbox's env to the image's CMD only.
CMD ["/usr/local/bin/start-agent"]
