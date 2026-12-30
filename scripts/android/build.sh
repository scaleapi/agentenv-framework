#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

HELPER=src/agent_env/drivers/envs/android/helper/helper.apk
ENV_TOML=src/agent_env/drivers/envs/android/env.toml
LATENCY=packages/agentenv-protocol/src/agentenv_protocol/computer/bench/fixtures/android/latency/latency.apk
GRADLE=(gradle --no-daemon --no-watch-fs -q assembleRelease)
if [ "${1:-}" = --write ]; then GRADLE+=(--write-verification-metadata sha256); fi

docker build --platform linux/amd64 -q -t agentenv-android-build scripts/android > /dev/null
docker run --platform linux/amd64 --rm --user "$(id -u):$(id -g)" -e HOME=/repo/scripts/android/.gradle-home \
    -e GRADLE_USER_HOME=/repo/scripts/android/.gradle-home -v "$PWD:/repo" -w /repo/scripts/android agentenv-android-build "${GRADLE[@]}"

cp scripts/android/build/helper/outputs/apk/release/helper-release-unsigned.apk "$HELPER"
cp scripts/android/build/latency/outputs/apk/release/latency-release-unsigned.apk "$LATENCY"
if [ "${1:-}" = --write ]; then
    shasum -a 256 "$HELPER" "$LATENCY" > scripts/android/apks.sha256
    # The driver installs the helper by the sha256 its env.toml pins, so the pin follows the new build.
    pinned=$(sed -n 's/.*path = "helper\/helper.apk", sha256 = "\([0-9a-f]*\)".*/\1/p' "$ENV_TOML")
    [ -n "$pinned" ] || { echo "build.sh: $ENV_TOML pins no helper/helper.apk" >&2; exit 1; }
    built=$(shasum -a 256 "$HELPER" | cut -d' ' -f1)
    sed -i.bak "s/$pinned/$built/" "$ENV_TOML" && rm "$ENV_TOML.bak"
fi
shasum -a 256 -c scripts/android/apks.sha256
