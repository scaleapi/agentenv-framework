/* SPDX-License-Identifier: GPL-2.0-only */
/*
 * agent-env's additions to libfaketime 0.9.12, part 3, included at the end of part 2 (agentenv_clock_waits.c) and
 * compiled only into the file-times build (build.sh --file-times, -DAGENTENV_FILE_TIMES): file times on the
 * universe's clock for a process started with AGENTENV_FILE_TIMES=1 in its environment, as the neutral harness's
 * shell has them with stock libfaketime's FAKE_STAT and FAKE_UTIME=1. Upstream's stat and utime faking stays compiled
 * out: it maps each file time through the clock as a moment, which the page clamps to the anchor's universe time for
 * any earlier one, so every file older than the clock's last change would read as that change.
 * Derived from libfaketime, so licensed as it is, under the GNU General Public License version 2 (COPYING).
 */
/*
 * A file time is moved by the clock's offset as it is now: the universe's realtime less the real one, to the
 * nanosecond, read from the page at each call, so it follows every change of the clock and a new file reads the
 * clock's time as it was made, never a later one. What a process reads through stat (the stat, lstat, fstat and fstatat families, their
 * glibc-2.33 and LFS names, the __xstat compat names older binaries call, and statx) is moved forward by it, and the
 * times it sets with utime, utimes, futimes, lutimes, futimesat, utimensat and futimens back by it, so a file's time
 * on disk stays a real one and every faked program sees it on the universe's clock: touch, touch -d and cp -p work on
 * that clock. UTIME_NOW, UTIME_OMIT and a null times (the kernel's now) pass as they are. A time set in seconds or
 * microseconds (utime, utimes and their kin) is rounded up to them on disk, so it reads back as set.
 *
 * The marker is read once, from the environment block as the library loads, and kept there, so what the process
 * starts inherits it. A process on real time (another user's, or one started with AGENTENV_REAL_TIME=1), one inside
 * libfaketime, and one with no page or an unarmed one see and set real times. statx through syscall(), as libuv
 * (Node) calls it, is moved too; programs that call the kernel themselves (Go's, static binaries) aren't covered.
 */
#ifndef AGENTENV_FILE_TIMES
#error agentenv_file_times.c belongs to the file-times build: compile with -DAGENTENV_FILE_TIMES
#endif
#if defined(FAKE_STAT) || defined(FAKE_FILE_TIMESTAMPS)
#error the file-times build replaces the stat and utime faking of upstream: compile with -UFAKE_STAT -UFAKE_UTIME
#endif
#include <sys/time.h>
#include <utime.h>

#if defined(__x86_64__)
#define FT_XSTAT_VERSION "GLIBC_2.2.5"
#elif defined(__aarch64__)
#define FT_XSTAT_VERSION "GLIBC_2.17"
#endif

static bool ft_files_marked = false;

/* AGENTENV_FILE_TIMES=1 in the environment block as the library loads, before main(); never with getenv() later. */
static void __attribute__((constructor)) ft_files_marker(void)
{
  extern char **environ;
  for (char **e = environ; e != NULL && *e != NULL; e++)
  {
    if (strcmp(*e, "AGENTENV_FILE_TIMES=1") == 0)
    {
      ft_files_marked = true;
      return;
    }
  }
}

/* the clock's offset now, in nanoseconds; 0 where file times stay real. */
static int64_t ft_files_offset(void)
{
  struct ft_clock_page s;
  int64_t real;
  if (!ft_files_marked || ftpl_initializing) return 0;
  ftpl_init();
  if (ft_disabled || dont_fake) return 0;
  if (ft_page == NULL)
  { /* a faked clock read looks for the page (once a second), as every clock read does until it is found */
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    if (ft_page == NULL) return 0;
  }
  if (!ft_snap(&s) || !s.armed) return 0;
  real = ft_real_rt();
  return ft_page_rt(&s, real) - real;
}

/* a time in seconds and nanoseconds moved by ``off`` nanoseconds, its nanoseconds kept in [0, 1e9) */
#define FT_FILES_MOVE(sec, nsec, off)                         \
  do                                                          \
  {                                                           \
    int64_t ft_ns_ = (int64_t) (nsec) + (off) % FT_NS;        \
    (sec) += (off) / FT_NS;                                   \
    if (ft_ns_ >= FT_NS) { ft_ns_ -= FT_NS; (sec) += 1; }     \
    else if (ft_ns_ < 0) { ft_ns_ += FT_NS; (sec) -= 1; }     \
    (nsec) = ft_ns_;                                          \
  } while (0)

/* ``ns`` divided by ``unit`` (1 or 1000 or FT_NS), rounded up: a time set in a coarser unit reads back as set */
static inline int64_t ft_files_div_up(int64_t ns, int64_t unit)
{
  return ns / unit + (ns % unit > 0);
}

/* ``units`` (of ``per`` a second) as whole seconds and the rest, the rest in [0, per) */
static inline int64_t ft_files_split(int64_t units, int64_t per, int64_t *rest)
{
  int64_t sec = units / per;
  if (units % per < 0) sec -= 1;
  *rest = units - sec * per;
  return sec;
}

/* the real function, looked up once (a race looks it up twice, to the same value); compat names by their version
   first, which glibc 2.33 and later keep only as hidden symbols an unversioned lookup doesn't find. */
static void *ft_files_real(void *volatile *slot, const char *name, bool compat)
{
  void *f = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
  if (f != NULL) return f;
#ifdef FT_XSTAT_VERSION
  if (compat) f = dlvsym(RTLD_NEXT, name, FT_XSTAT_VERSION);
#else
  (void) compat;
#endif
  if (f == NULL) f = dlsym(RTLD_NEXT, name);
  if (f != NULL) __atomic_store_n(slot, f, __ATOMIC_RELEASE);
  return f;
}

#define FT_FILES_REAL(params, name, compat)                                              \
  static void *volatile ft_real_slot_##name = NULL;                                      \
  int (*real_f) params = (int (*) params) ft_files_real(&ft_real_slot_##name, #name, compat); \
  if (real_f == NULL)                                                                     \
  {                                                                                       \
    errno = ENOSYS;                                                                       \
    return -1;                                                                            \
  }

static inline void ft_files_stat_moved(struct stat *buf, int64_t off)
{
  FT_FILES_MOVE(buf->st_atim.tv_sec, buf->st_atim.tv_nsec, off);
  FT_FILES_MOVE(buf->st_mtim.tv_sec, buf->st_mtim.tv_nsec, off);
  FT_FILES_MOVE(buf->st_ctim.tv_sec, buf->st_ctim.tv_nsec, off);
}

static inline void ft_files_stat64_moved(struct stat64 *buf, int64_t off)
{
  FT_FILES_MOVE(buf->st_atim.tv_sec, buf->st_atim.tv_nsec, off);
  FT_FILES_MOVE(buf->st_mtim.tv_sec, buf->st_mtim.tv_nsec, off);
  FT_FILES_MOVE(buf->st_ctim.tv_sec, buf->st_ctim.tv_nsec, off);
}

#define FT_FILES_STAT(sttype, moved, name, compat, params, args, buf)                     \
  int name params                                                                         \
  {                                                                                       \
    int result;                                                                           \
    int64_t off;                                                                          \
    FT_FILES_REAL(params, name, compat)                                                  \
    result = real_f args;                                                                 \
    if (result == 0 && (off = ft_files_offset()) != 0) moved((sttype *) (buf), off);      \
    return result;                                                                        \
  }

FT_FILES_STAT(struct stat, ft_files_stat_moved, stat, false, (const char *path, struct stat *buf), (path, buf), buf)
FT_FILES_STAT(struct stat, ft_files_stat_moved, lstat, false, (const char *path, struct stat *buf), (path, buf), buf)
FT_FILES_STAT(struct stat, ft_files_stat_moved, fstat, false, (int fd, struct stat *buf), (fd, buf), buf)
FT_FILES_STAT(struct stat, ft_files_stat_moved, fstatat, false,
              (int dirfd, const char *path, struct stat *buf, int flags), (dirfd, path, buf, flags), buf)
FT_FILES_STAT(struct stat64, ft_files_stat64_moved, stat64, false, (const char *path, struct stat64 *buf),
              (path, buf), buf)
FT_FILES_STAT(struct stat64, ft_files_stat64_moved, lstat64, false, (const char *path, struct stat64 *buf),
              (path, buf), buf)
FT_FILES_STAT(struct stat64, ft_files_stat64_moved, fstat64, false, (int fd, struct stat64 *buf), (fd, buf), buf)
FT_FILES_STAT(struct stat64, ft_files_stat64_moved, fstatat64, false,
              (int dirfd, const char *path, struct stat64 *buf, int flags), (dirfd, path, buf, flags), buf)

/* glibc before 2.33 compiled stat() and its kin to these, so binaries built against it call them still */
int __xstat(int ver, const char *path, struct stat *buf);
int __lxstat(int ver, const char *path, struct stat *buf);
int __fxstat(int ver, int fd, struct stat *buf);
int __fxstatat(int ver, int dirfd, const char *path, struct stat *buf, int flags);
int __xstat64(int ver, const char *path, struct stat64 *buf);
int __lxstat64(int ver, const char *path, struct stat64 *buf);
int __fxstat64(int ver, int fd, struct stat64 *buf);
int __fxstatat64(int ver, int dirfd, const char *path, struct stat64 *buf, int flags);
FT_FILES_STAT(struct stat, ft_files_stat_moved, __xstat, true, (int ver, const char *path, struct stat *buf),
              (ver, path, buf), buf)
FT_FILES_STAT(struct stat, ft_files_stat_moved, __lxstat, true, (int ver, const char *path, struct stat *buf),
              (ver, path, buf), buf)
FT_FILES_STAT(struct stat, ft_files_stat_moved, __fxstat, true, (int ver, int fd, struct stat *buf), (ver, fd, buf),
              buf)
FT_FILES_STAT(struct stat, ft_files_stat_moved, __fxstatat, true,
              (int ver, int dirfd, const char *path, struct stat *buf, int flags), (ver, dirfd, path, buf, flags), buf)
FT_FILES_STAT(struct stat64, ft_files_stat64_moved, __xstat64, true, (int ver, const char *path, struct stat64 *buf),
              (ver, path, buf), buf)
FT_FILES_STAT(struct stat64, ft_files_stat64_moved, __lxstat64, true, (int ver, const char *path, struct stat64 *buf),
              (ver, path, buf), buf)
FT_FILES_STAT(struct stat64, ft_files_stat64_moved, __fxstat64, true, (int ver, int fd, struct stat64 *buf),
              (ver, fd, buf), buf)
FT_FILES_STAT(struct stat64, ft_files_stat64_moved, __fxstatat64, true,
              (int ver, int dirfd, const char *path, struct stat64 *buf, int flags), (ver, dirfd, path, buf, flags),
              buf)

#ifdef STATX_TYPE
static inline void ft_files_statx_moved(struct statx *buf, int64_t off)
{
  if (buf->stx_mask & STATX_ATIME) FT_FILES_MOVE(buf->stx_atime.tv_sec, buf->stx_atime.tv_nsec, off);
  if (buf->stx_mask & STATX_BTIME) FT_FILES_MOVE(buf->stx_btime.tv_sec, buf->stx_btime.tv_nsec, off);
  if (buf->stx_mask & STATX_CTIME) FT_FILES_MOVE(buf->stx_ctime.tv_sec, buf->stx_ctime.tv_nsec, off);
  if (buf->stx_mask & STATX_MTIME) FT_FILES_MOVE(buf->stx_mtime.tv_sec, buf->stx_mtime.tv_nsec, off);
}
FT_FILES_STAT(struct statx, ft_files_statx_moved, statx, false,
              (int dirfd, const char *path, int flags, unsigned int mask, struct statx *buf),
              (dirfd, path, flags, mask, buf), buf)
#endif

#ifdef SYS_statx
/* statx through syscall() (agentenv_clock_waits.c's syscall()): the kernel's answer, moved as statx()'s is */
static long ft_files_syscall_statx(const long a[6])
{
  long result = ft_raw_syscall6(SYS_statx, a[0], a[1], a[2], a[3], a[4], a[5]);
#ifdef STATX_TYPE
  int64_t off;
  if (result == 0 && a[4] != 0 && (off = ft_files_offset()) != 0) ft_files_statx_moved((struct statx *) a[4], off);
#endif
  return result;
}
#endif

/* the times a call sets, moved back by the offset; UTIME_NOW and UTIME_OMIT as they are */
static inline void ft_files_timespec_back(const struct timespec in[2], struct timespec out[2], int64_t off)
{
  for (int i = 0; i < 2; i++)
  {
    out[i] = in[i];
    if (in[i].tv_nsec != UTIME_NOW && in[i].tv_nsec != UTIME_OMIT) FT_FILES_MOVE(out[i].tv_sec, out[i].tv_nsec, -off);
  }
}

static inline const struct timeval *ft_files_timeval_back(const struct timeval in[2], struct timeval out[2])
{
  int64_t off, us;
  if (in == NULL || (off = ft_files_offset()) == 0) return in;
  for (int i = 0; i < 2; i++)
  {
    int64_t rest;
    us = ft_files_div_up((int64_t) in[i].tv_sec * FT_NS + (int64_t) in[i].tv_usec * 1000 - off, 1000);
    out[i].tv_sec = ft_files_split(us, 1000000, &rest);
    out[i].tv_usec = rest;
  }
  return out;
}

int utimensat(int dirfd, const char *path, const struct timespec times[2], int flags)
{
  struct timespec moved[2];
  int64_t off;
  FT_FILES_REAL((int, const char *, const struct timespec *, int), utimensat, false)
  if (times != NULL && (off = ft_files_offset()) != 0)
  {
    ft_files_timespec_back(times, moved, off);
    times = moved;
  }
  return real_f(dirfd, path, times, flags);
}

int futimens(int fd, const struct timespec times[2])
{
  struct timespec moved[2];
  int64_t off;
  FT_FILES_REAL((int, const struct timespec *), futimens, false)
  if (times != NULL && (off = ft_files_offset()) != 0)
  {
    ft_files_timespec_back(times, moved, off);
    times = moved;
  }
  return real_f(fd, times);
}

int utime(const char *path, const struct utimbuf *times)
{
  struct utimbuf moved;
  int64_t off;
  FT_FILES_REAL((const char *, const struct utimbuf *), utime, false)
  if (times != NULL && (off = ft_files_offset()) != 0)
  {
    moved.actime = ft_files_div_up((int64_t) times->actime * FT_NS - off, FT_NS);
    moved.modtime = ft_files_div_up((int64_t) times->modtime * FT_NS - off, FT_NS);
    times = &moved;
  }
  return real_f(path, times);
}

int utimes(const char *path, const struct timeval times[2])
{
  struct timeval moved[2];
  FT_FILES_REAL((const char *, const struct timeval *), utimes, false)
  return real_f(path, ft_files_timeval_back(times, moved));
}

int lutimes(const char *path, const struct timeval times[2])
{
  struct timeval moved[2];
  FT_FILES_REAL((const char *, const struct timeval *), lutimes, false)
  return real_f(path, ft_files_timeval_back(times, moved));
}

int futimes(int fd, const struct timeval times[2])
{
  struct timeval moved[2];
  FT_FILES_REAL((int, const struct timeval *), futimes, false)
  return real_f(fd, ft_files_timeval_back(times, moved));
}

int futimesat(int dirfd, const char *path, const struct timeval times[2])
{
  struct timeval moved[2];
  FT_FILES_REAL((int, const char *, const struct timeval *), futimesat, false)
  return real_f(dirfd, path, ft_files_timeval_back(times, moved));
}
