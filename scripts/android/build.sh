#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

HELPER=src/agent_env/drivers/envs/android/helper/helper.apk
LATENCY=packages/agentenv-protocol/src/agentenv_protocol/computer/bench/fixtures/android/latency/latency.apk
GRADLE=(gradle --no-daemon --no-watch-fs -q assembleRelease)
if [ "${1:-}" = --write ]; then GRADLE+=(--write-verification-metadata sha256); fi

docker build --platform linux/amd64 -q -t agentenv-android-build scripts/android > /dev/null
docker run --platform linux/amd64 --rm --user "$(id -u):$(id -g)" -e HOME=/repo/scripts/android/.gradle-home \
    -e GRADLE_USER_HOME=/repo/scripts/android/.gradle-home -v "$PWD:/repo" -w /repo/scripts/android agentenv-android-build "${GRADLE[@]}"

cp scripts/android/build/helper/outputs/apk/release/helper-release-unsigned.apk "$HELPER"
cp scripts/android/build/latency/outputs/apk/release/latency-release-unsigned.apk "$LATENCY"
if [ "${1:-}" = --write ]; then shasum -a 256 "$HELPER" "$LATENCY" > scripts/android/apks.sha256; fi
shasum -a 256 -c scripts/android/apks.sha256
