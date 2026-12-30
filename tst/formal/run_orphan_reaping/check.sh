#!/usr/bin/env bash
# Model-check RunOrphanReaping.tla with TLC and compare every config with its recorded outcome.
#
#   tst/formal/run_orphan_reaping/check.sh            every config
#   tst/formal/run_orphan_reaping/check.sh one CFG    one run, no expectation
#
# Exits nonzero when any run differs from its expectation, or TLC errors (a deadlock is a modeling error).
# Needs Java 11+ and, on the first run, the network to fetch the pinned TLC jar. Set TLA2TOOLS to use a jar you
# already have (its sha256 must match) and JAVA to pick the java binary.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
TLA_VERSION=1.7.4
TLA_SHA256=936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88
TLA_URL=https://github.com/tlaplus/tlaplus/releases/download/v$TLA_VERSION/tla2tools.jar
cache=${AGENTENV_TLA_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/agentenv-formal}
[[ $cache == /* ]] || cache=$PWD/$cache
jar=${TLA2TOOLS:-$cache/tla2tools-$TLA_VERSION.jar}
[[ $jar == /* ]] || jar=$PWD/$jar
java=${JAVA:-java}
out=${OUT:-$(mktemp -d "${TMPDIR:-/tmp}/run-orphan-reaping-tlc.XXXXXX")}

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

die() { echo "check.sh: $*" >&2; exit 2; }

fetch_tlc() {
  if [[ -f $jar && $(sha256 "$jar") == "$TLA_SHA256" ]]; then return; fi
  [[ -z ${TLA2TOOLS:-} ]] || die "TLA2TOOLS=$TLA2TOOLS is not tla2tools.jar v$TLA_VERSION (sha256 $TLA_SHA256)"
  mkdir -p "$cache"
  local part got; part=$(mktemp "$cache/tla2tools.XXXXXX")
  curl -fsSL -o "$part" "$TLA_URL" || { rm -f "$part"; exit 2; }
  got=$(sha256 "$part")
  if [[ $got != "$TLA_SHA256" ]]; then
    rm -f "$part"
    echo "tla2tools.jar sha256 $got, expected $TLA_SHA256" >&2
    exit 2
  fi
  mv -f "$part" "$jar"
}

run() {
  local name=$1 cfg=$2 dir=$out/$1
  mkdir -p "$dir"
  cp "$here/RunOrphanReaping.tla" "$here/$cfg" "$dir/"
  (cd "$dir" && "$java" -XX:+UseParallelGC -cp "$jar" tlc2.TLC -workers 1 -metadir meta \
    -config "$cfg" RunOrphanReaping.tla > tlc.out 2>&1) || true
  local states violated outcome
  states=$(grep -Eo '[0-9,]+ distinct states found' "$dir/tlc.out" | tail -1 || true)
  violated=$(grep -Eo 'Invariant [A-Za-z]+ is violated' "$dir/tlc.out" | head -1 | awk '{print $2}' || true)
  if [[ -n $violated ]]; then outcome="violates $violated"
  elif grep -q 'Temporal properties were violated' "$dir/tlc.out"; then outcome="violates DeadRunsEnd"
  elif grep -q 'Model checking completed. No error has been found.' "$dir/tlc.out"; then outcome=holds
  else outcome=error; fi
  printf '%s\t%s\n' "$outcome" "${states:-no states}"
}

failed=0
expect() {
  local cfg=$1 want=$2 name=${1%.cfg} outcome states mark=ok
  IFS=$'\t' read -r outcome states < <(run "$name" "$cfg")
  if [[ $outcome != "$want" ]]; then mark=UNEXPECTED; failed=1; fi
  printf '%-11s %-16s %-34s %s\n' "$mark" "$name" "$outcome" "$states"
  if [[ $mark != ok ]]; then echo "            expected: $want; TLC output: $out/$name/tlc.out"; fi
}

command -v "$java" >/dev/null || die "$java not found; TLC needs Java 11 or later"
fetch_tlc
case ${1:-all} in
  all)
    expect resume.cfg         holds
    expect episode.cfg        holds
    expect shared-host.cfg    holds
    expect stall.cfg          holds
    expect stall-episode.cfg  holds
    expect other-task.cfg     holds
    expect old-episode.cfg    holds
    expect prefix-resume.cfg  "violates InstanceEndsWithItsRuns"
    expect prefix-episode.cfg "violates DeadRunsEnd"
    expect run-first.cfg      "violates InstanceEndsWithItsRuns"
    expect unchecked.cfg      "violates NoLiveAttemptEnded"
    expect task-scoped.cfg    "violates NoLiveAttemptEnded"
    expect unrechecked.cfg    "violates NoLiveRunFailed"
    expect pid-only.cfg       "violates NoLiveRunFailed"
    expect unseen.cfg         "violates NoLiveRunFailed"
    expect unmarked.cfg       "violates NoLiveRunFailed"
    ;;
  one)
    cfg=${2:?config file}
    IFS=$'\t' read -r outcome states < <(run one "$cfg")
    echo "$outcome, $states; TLC output: $out/one/tlc.out"
    if [[ $outcome == error ]]; then exit 2; fi
    exit 0
    ;;
  *) echo "usage: $0 [all|one CFG]" >&2; exit 2 ;;
esac
echo "TLC $TLA_VERSION; configs and output in $out"
exit $failed
