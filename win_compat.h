#ifndef SPMVBENCH_WIN_COMPAT_H
#define SPMVBENCH_WIN_COMPAT_H
/*
 * Minimal POSIX compatibility shims for building upstream csrspmv/ellspmv
 * with MinGW-w64 on Windows. Included via -include win_compat.h.
 */
#ifdef _WIN32
#ifndef _SC_LINE_MAX
#define _SC_LINE_MAX 0
#endif
static __inline long spmvbench_sysconf(int name)
{
    (void)name;
    return 4096; /* line buffer size assumed by the callers */
}
#define sysconf(x) spmvbench_sysconf(x)
#endif
#endif /* SPMVBENCH_WIN_COMPAT_H */
