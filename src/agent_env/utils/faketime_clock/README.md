# The computer's clock: agent-env's libfaketime

Every program on a computer reads its own clock, so a computer can't ask the gateway for universe time the way an MCP
server does. Instead each session program loads agent-env's build of [libfaketime](https://github.com/wolfcw/libfaketime)
(through `/etc/ld.so.preload`), which answers clock reads with universe time from a page a follower process keeps in
step with the gateway.

Each image that runs it takes this folder into its build context through its `shared_sources.toml` (the ubuntu-24.04
and ubuntu-24.04-browser bases, and the Claude Code agent image) and builds the library and the shim for its own libc
in a stage of its Dockerfile. A base starts as root: its root start (`computers/artifacts/ubuntu-24.04/root/init`) sets
the zone, makes the clock page and file for the follower's user, `agentenv-clock`, and starts root's supervisord
(`root.conf` beside it), which runs the follower (`clock-follower`) as that user and the session's supervisord as the
session user. The session user can read the clock but neither write, replace nor stop it.

The follower long-polls the gateway's `/clock/watch`, writes each state it answers to the page and acknowledges it with
its next watch. Core writes its config, the gateway's watch URL as the computer reaches it, the computer's name and its
read token (for now its control token), through the sandbox's root channel when a multi env deploys the computer, and
again after a reset; root and the follower alone can read it. The follower reads it every quarter second and reports in
a status file that holds no token, which the driver's `clock/v1` `sync_time` reads: the computer's card serving
`sync_time` is what tells core and the gateway that it follows the clock (`agentenv_protocol.computer.clock`).

What follows the universe, and what doesn't:

- **Universe time:** clock reads (`CLOCK_REALTIME`, `_COARSE`, `_ALARM`, `CLOCK_TAI`, `gettimeofday`, `time`) and waits
  for a set realtime clock time (`clock_nanosleep` with `TIMER_ABSTIME`, realtime futex waits, `sem_timedwait` and
  `sem_clockwait`, realtime condition variables, absolute realtime timerfds and POSIX timers). A wait is planned in real
  time and planned again whenever the page changes, so a jump past its deadline ends it at the jump. Where the kernel
  has no `futex_waitv` (before 5.16, or gVisor), realtime futex and semaphore waits read the page between slices of
  `AGENTENV_WAIT_SLICE_MS` (100 ms by default) instead, so they see a change within a slice.
- **Real time:** the monotonic and boot clocks, CPU-time clocks, and every relative sleep and timeout, at any rate.
- **Certificates:** OpenSSL checks a peer's certificates against real time, through the TLS shim (`tls_realtime.c`,
  preloaded after the library), so a client that reaches a live site without the computer's egress proxy still
  verifies it months from real time, and still refuses an expired or untrusted one. The shim sets
  `X509_verify_cert`'s check time unless the caller set one, and calls the caller's own libcrypto. TLS stacks of
  their own (Chromium's BoringSSL, GnuTLS, NSS, Java's) and static binaries aren't covered.
- **Who:** only the session user's processes (`AGENTENV_SESSION_UID`). A program started with `AGENTENV_REAL_TIME=1`
  stays real; the marker is taken out of its environment block, so its children are faked.
- **Init:** a clock read made while the library initializes (an allocator `dlsym` calls, say) reads the kernel's
  clock rather than wait on the initialization it is part of; Claude Code's CLI never started without it.
- **File times:** real, in the default build: what a program reads through `stat` and the times it sets are the disk's.
  The file-times build (`build.sh --file-times`, `agentenv_file_times.c`), which Hermes tuned's image runs, puts them on
  the universe's clock for a program started with `AGENTENV_FILE_TIMES=1` (kept in its environment, so its children
  inherit it), as the neutral harness's shell has them with stock libfaketime's `FAKE_STAT` and `FAKE_UTIME=1`: what
  it reads through the stat, lstat, fstat, fstatat and statx families (and statx through `syscall()`, as libuv calls
  it) is moved forward by the clock's offset, to the nanosecond, and the times it sets (utimensat,
  futimens, utime, utimes, lutimes, futimes, futimesat) back by it, so `touch -d` and `cp -p` work on that clock and
  the disk keeps real times. Upstream's stat faking stays out: it maps each time through the clock as a moment, which
  the page clamps to its anchor for anything earlier. Programs that call the kernel themselves (Go's, static binaries)
  aren't covered. A process without the marker, on real time, or with an unarmed page sees real file times.
- **Settings:** read once as the library loads, from `/etc/agentenv/clock.conf` (`clock.conf` is the default), or from
  the environment where there is no such file. While the file exists the environment changes none of them; the marker
  above is the one switch a program's environment has. No `getenv()` runs once the program has started: a `getenv()`
  racing a program's own `setenv()` made stock libfaketime crash Chromium on about one launch in five.

## Files

| File | What it is | License |
|---|---|---|
| `libfaketime.patch` | agent-env's changes to upstream 0.9.12's `src/` (applied with `patch -p1`) | GPL-2.0-only |
| `agentenv_clock_page.c` | settings, who is faked, the clock page reader; included by the patched `libfaketime.c` | GPL-2.0-only |
| `agentenv_clock_waits.c` | universe-time reads and waits, the per-process helper thread; included the same way | GPL-2.0-only |
| `agentenv_file_times.c` | the file-times build's file times on the universe's clock; included by `agentenv_clock_waits.c` with `-DAGENTENV_FILE_TIMES` | GPL-2.0-only |
| `COPYING` | the GNU General Public License version 2, libfaketime's license | |
| `build.sh` | builds `libfaketimeMT.so.1` from upstream's sha256-pinned tarball and the files above, and the shim's `libtls_realtime.so` | Apache-2.0 |
| `tls_realtime.c` | the TLS shim: OpenSSL's certificate checks on real time, preloaded after the library | Apache-2.0 |
| `clockpage.py` | the clock page's writer, which the follower uses | Apache-2.0 |
| `clock-follower` | the follower: the gateway's watch, the page written, the status reported | Apache-2.0 |
| `clock.conf` | the library's default settings | Apache-2.0 |

Build it on x86_64 or aarch64 Linux with a C toolchain, make, patch and curl:

    src/agent_env/utils/faketime_clock/build.sh [--file-times] OUT [TARBALL]

Without `--file-times` the library is the same, byte for byte, as before that build existed.

## The clock page

An 80-byte page (default `/dev/shm/agentenv-clock`, version 2) that `clockpage.py` rewrites in place: `seq` odd, the
fields and their check, `seq` even, then `FUTEX_WAKE` on `seq`, which wakes every wait the library has planned and its
helper threads. Readers never cache it and never see a torn value: they wait on `seq` while it is odd and retry when it
changed or the check doesn't match. A write that would step the universe back by less than a second (a rate change
computed from a read a moment earlier) continues from where the page has it instead.

## Tests

`tst/clock` (`make clock-test`) builds this library and stock 0.9.12 in an Ubuntu 24.04 container and runs its gates
there: every wait API in C, Python, Java and Node at several rates, jumps, cancelled waits, timerfd duplicates,
condition-variable and semaphore stress, the waits again in a container that refuses `futex_waitv` (as kernels before
5.16 and gVisor do), a stalled writer, one that died mid-write, torn reads, the marker, the environment race, forks
while another thread closes a timerfd, the file-times build (coreutils, Python, Node and Java read and set file times
on the clock with the marker and real times without it or in the default build, the disk real), the TLS shim (curl, Python and `openssl s_client` with the clock 182 days back:
live sites verify, two local servers show the check is on real time and expired and untrusted certificates are still
refused, and two copies of OpenSSL in one process, the system's 3.0 and a 1.1, each check with their own), and
Chromium launches. `.github/workflows/clock.yml` runs them on x86_64 and arm64. The gates hold correctness strictly
(no wait ends early, every wait returns what it should, nothing is lost or torn) and lateness to
`tst/clock/bounds.py`, a bound a broken library misses by seconds and a slow machine doesn't reach.
`tst/integration/computer/clock_desktop_test.py` composes the library into a real computer (the ubuntu-24.04 desktop,
the reference driver and agentenv's chromium, every process preloading it), which must pass the conformance probe at
full; then, its page written as root, a shell, Chrome's JavaScript and the driver's input follow the universe through
30 jumps, a rate change and a freeze, with Chrome, Xvfb and the desktop's panel running on.
