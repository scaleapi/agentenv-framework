# Android apps

| App | Source | What it does |
|---|---|---|
| `dev.agentenv.helper` | `src/agent_env/drivers/envs/android/helper/` | A keyboard with no on-screen keys that types what the driver sends it, any text |
| `dev.agentenv.latency` | `packages/agentenv-protocol/.../computer/bench/fixtures/android/latency/` | A screen that flips black ⇄ green on each touch or key and logs when it arrived, for `computer.bench` |

Both use only Android's own APIs (no AndroidX) and run on API 33 and later.

## Build

`scripts/android/build.sh` builds both in Docker, copies the APKs beside their sources and checks them against
`apks.sha256`. `--write` records new hashes, the helper's also as its pin in the android driver's `env.toml`, and
Gradle's dependency checksums (`gradle/verification-metadata.xml`). Docker is the only requirement: the image pins the JDK by digest, Gradle and
Google's SDK tools by sha256, and runs as `linux/amd64` because the SDK's build tools are x86 only.

The APKs are committed unsigned, so they rebuild to the same bytes. Whatever installs them signs them first.

## The helper's socket

The helper listens on the abstract socket `agentenv-helper` (reach it with
`adb forward tcp:<port> localabstract:agentenv-helper`) and accepts root and the adb shell user only.

- Request: the hold and the delay in ms, then the text's UTF-8 length, each a big-endian int32, then the text.
- It types each character into the focused field in order: as key events, held and spaced by the two times, when
  the virtual key map has the character, with `commitText` otherwise.
- Reply, after the last character: int32 `0`, or `1` when no editable field has focus.

Select it with `adb shell ime enable dev.agentenv.helper/.HelperIme` and `adb shell ime set dev.agentenv.helper/.HelperIme`.

## The latency fixture

Start it with `adb shell am start -n dev.agentenv.latency/.LatencyActivity`. Each touch-down and key logs
`<touch|key> event_ms=<event time> received_ns=<System.nanoTime()> lit=<bool>` under the tag `agentenv-latency`,
and a spinner turns every frame so a stalled screen shows.
