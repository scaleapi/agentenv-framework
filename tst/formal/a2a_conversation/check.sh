#!/usr/bin/env bash
# Check every config of ConversationLifecycle.tla against every rule, one rule per TLC run, and compare with EXPECTED.
#
#   tst/formal/a2a_conversation/check.sh
#
# Exits nonzero when any result differs. Needs Java 11+ and, on the first run, the network to fetch tla2tools.jar
# v1.7.4, unless TLA2TOOLS names a copy; either jar must match the pinned sha256. JAVA names the java binary when it
# is not on PATH.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
TLA_VERSION=1.7.4
TLA_SHA256=936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88
TLA_URL=https://github.com/tlaplus/tlaplus/releases/download/v$TLA_VERSION/tla2tools.jar
java=${JAVA:-java}
out=${OUT:-$(mktemp -d "${TMPDIR:-/tmp}/conversation-lifecycle-tlc.XXXXXX")}

RULES=(EndedStepLeavesConversationClosed ClosedConversationGainsNoTask CompletedTaskWasNotAFailedTurn
       StepTurnRefusedOnlyAfterOthersClose ReplyEndsItsOwnTask StepThatSentNothingFails)
# config: the rules it must break; every other rule must hold.
EXPECTED=(
  "before-fix: EndedStepLeavesConversationClosed ClosedConversationGainsNoTask CompletedTaskWasNotAFailedTurn ReplyEndsItsOwnTask"
  "fixed:"
  "mutant-no-finally: EndedStepLeavesConversationClosed"
  "mutant-close-after-live-end: EndedStepLeavesConversationClosed"
  "mutant-no-guard: ClosedConversationGainsNoTask"
  "mutant-no-guard-no-peer-close: ClosedConversationGainsNoTask"
  "mutant-no-end-state: CompletedTaskWasNotAFailedTurn"
  "mutant-no-reopen: StepTurnRefusedOnlyAfterOthersClose ReplyEndsItsOwnTask"
  "mutant-reopen-keeps-left-tasks: ReplyEndsItsOwnTask"
  "mutant-no-first-turn-failure: StepThatSentNothingFails"
  "known-gap-late-peer-record: ReplyEndsItsOwnTask"
)

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

jar=${TLA2TOOLS:-}
if [[ -z $jar ]]; then
  cache=${XDG_CACHE_HOME:-$HOME/.cache}/agentenv-formal
  jar=$cache/tla2tools-$TLA_VERSION.jar
  if [[ ! -f $jar || $(sha256 "$jar") != "$TLA_SHA256" ]]; then
    mkdir -p "$cache"
    part=$(mktemp "$cache/tla2tools.XXXXXX")
    curl -fsSL -o "$part" "$TLA_URL" || { rm -f "$part"; exit 2; }
    [[ $(sha256 "$part") == "$TLA_SHA256" ]] || { rm -f "$part"; echo "tla2tools.jar sha256 mismatch" >&2; exit 2; }
    mv -f "$part" "$jar"
  fi
elif [[ $(sha256 "$jar") != "$TLA_SHA256" ]]; then
  echo "TLA2TOOLS=$jar is not tla2tools.jar v$TLA_VERSION (sha256 $TLA_SHA256)" >&2
  exit 2
fi
jar=$(cd "$(dirname "$jar")" && pwd)/$(basename "$jar")

status=0
for line in "${EXPECTED[@]}"; do
  config=${line%%:*}
  breaks=" ${line#*:} "
  for rule in "${RULES[@]}"; do
    dir=$out/$config-$rule
    mkdir -p "$dir"
    cp "$here/ConversationLifecycle.tla" "$dir/"
    sed -e '/^INVARIANTS/,$d' "$here/$config.cfg" > "$dir/run.cfg"
    printf 'INVARIANT %s\n' "$rule" >> "$dir/run.cfg"
    (cd "$dir" && "$java" -XX:+UseParallelGC -cp "$jar" tlc2.TLC -workers 1 -metadir meta -config run.cfg \
      ConversationLifecycle.tla > tlc.out 2>&1) || true
    if grep -q "Invariant $rule is violated" "$dir/tlc.out"; then got=breaks
    elif grep -q 'Model checking completed. No error has been found.' "$dir/tlc.out"; then got=holds
    else got=error; fi
    [[ $breaks == *" $rule "* ]] && want=breaks || want=holds
    states=$(grep -Eo '[0-9,]+ distinct states found' "$dir/tlc.out" | tail -1 || true)
    if [[ $got == "$want" ]]; then mark=ok; else mark=UNEXPECTED; status=1; fi
    printf '%-11s %-30s %-36s %-7s %s\n' "$mark" "$config" "$rule" "$got" "$states"
  done
done
echo "TLC $TLA_VERSION; specs, configs and tlc.out in $out"
exit $status
