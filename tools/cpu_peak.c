/*
 * cpu_peak.c - double-precision FMA throughput microbenchmark
 * for the SpMV/CSR course project (Roofline compute ceiling).
 *
 * Measures the sustainable peak of:
 *   - scalar double FMA, single thread (8 independent accumulators)
 *   - AVX2 4-wide double FMA (``_mm256_fmadd_pd``), single thread
 *   - AVX2 4-wide double FMA, OpenMP across ``--threads N`` threads
 *
 * The loop bodies are written with intrinsics / explicit independent chains
 * so the compiler cannot collapse them, and every result is folded into a
 * volatile sink so nothing is dead-code eliminated.  One JSON object is
 * printed per run.  Gflops = 2 * flops per FMA (a*b + c counts as two).
 *
 * Build: mingw32-make peak  (needs -O3 -march=native -mfma -fopenmp)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define HAVE_AVX2_FMA 1
#else
#define HAVE_AVX2_FMA 0
#endif

#define PEAK_VERSION "1.0.0"
#define NACC 8

static volatile double g_sink = 0.0;

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_of(const double *samples, int repeat, double *scratch)
{
    memcpy(scratch, samples, (size_t)repeat * sizeof(double));
    qsort(scratch, (size_t)repeat, sizeof(double), cmp_double);
    return (repeat % 2) ? scratch[repeat / 2]
                        : 0.5 * (scratch[repeat / 2 - 1] + scratch[repeat / 2]);
}

static double rel_std_pct(const double *samples, int repeat)
{
    if (repeat <= 1) {
        return 0.0;
    }
    double mean = 0.0;
    for (int i = 0; i < repeat; ++i) {
        mean += samples[i];
    }
    mean /= (double)repeat;
    if (mean <= 0.0) {
        return 0.0;
    }
    double var = 0.0;
    for (int i = 0; i < repeat; ++i) {
        double d = samples[i] - mean;
        var += d * d;
    }
    var /= (double)(repeat - 1);
    return 100.0 * sqrt(var) / mean;
}

/*
 * Scalar double FMA chain: NACC independent accumulators, each updated with
 *   acc[j] = acc[j] * b + a;
 * The multiply-add is written as a separate statement on purpose: at -O3 with
 * -mfma GCC contracts it to vfmadd; the asm barrier-free explicit expression
 * keeps the dependency chain one FMA long per accumulator.
 */
static double kernel_scalar(int64_t iter, double a, double b)
{
    double acc[NACC];
    for (int j = 0; j < NACC; ++j) {
        acc[j] = 0.0;
    }
    for (int64_t i = 0; i < iter; ++i) {
        for (int j = 0; j < NACC; ++j) {
            /* __builtin_fma with -mfma lowers to a single vfmadd, independent
             * of -ffp-contract (strict -std=c11 would otherwise emit mul+add). */
            acc[j] = __builtin_fma(acc[j], b, a);
        }
    }
    double s = 0.0;
    for (int j = 0; j < NACC; ++j) {
        s += acc[j];
    }
    return s;
}

#if HAVE_AVX2_FMA
/* AVX2 4-wide double FMA, NACC independent vector chains per thread. */
static double kernel_avx2(int64_t iter, double a, double b)
{
    __m256d va = _mm256_set1_pd(a);
    __m256d vb = _mm256_set1_pd(b);
    __m256d acc[NACC];
    for (int j = 0; j < NACC; ++j) {
        acc[j] = _mm256_setzero_pd();
    }
    for (int64_t i = 0; i < iter; ++i) {
        for (int j = 0; j < NACC; ++j) {
            acc[j] = _mm256_fmadd_pd(acc[j], vb, va);
        }
    }
    __m256d s = _mm256_setzero_pd();
    for (int j = 0; j < NACC; ++j) {
        s = _mm256_add_pd(s, acc[j]);
    }
    double out[4];
    _mm256_storeu_pd(out, s);
    return out[0] + out[1] + out[2] + out[3];
}
#endif

static void usage(void)
{
    fprintf(stderr,
            "cpu_peak " PEAK_VERSION "\n"
            "usage: cpu_peak [--iter N] [--warmup W] [--repeat R]\n"
            "                [--threads T] [--id NAME] [--self-test]\n"
            "  N       FMA iterations per accumulator chain (default 8388608)\n"
            "  W, R    warmup passes (default 2) and timed passes (default 10)\n"
            "  T       OpenMP threads for the multi-thread run (default: all)\n"
            "  --self-test  verify all three kernels on tiny inputs and exit\n");
}

static int self_test(void)
{
    const int64_t it = 1000;
    const double a = 1.0, b = 1.0;
    int ok = 1;

    /* scalar: each of the 8 accumulators reaches it, sum = 8*it */
    double s = kernel_scalar(it, a, b);
    if (fabs(s - 8.0 * (double)it) > 1e-9) {
        ok = 0;
    }
#if HAVE_AVX2_FMA
    /* AVX2: 8 chains x 4 lanes = 32 lanes, each reaches it, sum = 32*it */
    double v = kernel_avx2(it, a, b);
    if (fabs(v - 32.0 * (double)it) > 1e-9) {
        ok = 0;
    }
    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
#endif
    double total = 0.0;
#pragma omp parallel for reduction(+ : total) schedule(static, 1)
    for (int t = 0; t < nth; ++t) {
        total += kernel_avx2(it, a, b);
    }
    if (fabs(total - 32.0 * (double)it * (double)nth) > 1e-6) {
        ok = 0;
    }
#else
    fprintf(stderr, "cpu_peak: AVX2/FMA not enabled at compile time\n");
    ok = 0;
#endif
    printf("%s\n", ok ? "SELF-TEST PASS" : "SELF-TEST FAIL");
    return ok ? 0 : 1;
}

static void sanitize_id(const char *in, char *out, size_t outsz)
{
    size_t j = 0;
    for (size_t i = 0; in && in[i] && j + 1 < outsz; ++i) {
        unsigned char ch = (unsigned char)in[i];
        if (ch == '"' || ch == '\\' || ch < 0x20) {
            out[j++] = '_';
        } else {
            out[j++] = (char)ch;
        }
    }
    out[j] = '\0';
}

int main(int argc, char **argv)
{
    int64_t iter = 1LL << 23;
    int warmup = 2, repeat = 10, threads = 0;
    const char *id = "cpu_peak_default";

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--iter") && i + 1 < argc) {
            iter = (int64_t)atoll(argv[++i]);
        } else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) {
            repeat = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--id") && i + 1 < argc) {
            id = argv[++i];
        } else if (!strcmp(argv[i], "--self-test")) {
            return self_test();
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            usage();
            return 0;
        } else {
            fprintf(stderr, "cpu_peak: unknown or incomplete option '%s'\n",
                    argv[i]);
            usage();
            return 2;
        }
    }
    if (iter < 1 || warmup < 0 || repeat < 1 || threads < 0) {
        fprintf(stderr, "cpu_peak: iter>=1, warmup>=0, repeat>=1, threads>=0\n");
        return 2;
    }

#ifdef _OPENMP
    int max_t = omp_get_max_threads();
#else
    int max_t = 1;
#endif
    if (threads == 0) {
        threads = max_t;
    }
    if (threads < 1) {
        threads = 1;
    }

    const double a = 1.0, b = 1.0;

    double *samples = (double *)malloc((size_t)repeat * sizeof(double));
    double *scratch = (double *)malloc((size_t)repeat * sizeof(double));
    if (!samples || !scratch) {
        free(samples);
        free(scratch);
        char sid[160];
        sanitize_id(id, sid, sizeof(sid));
        printf("{\"bench\":\"cpu_peak\",\"version\":\"" PEAK_VERSION
               "\",\"id\":\"%s\",\"status\":\"error\",\"error\":\"out of memory\"}\n",
               sid);
        return 1;
    }

    double checksum = 0.0;
    double med_ms[3] = {0.0, 0.0, 0.0};
    double gflops[3] = {0.0, 0.0, 0.0};
    double std_pct[3] = {0.0, 0.0, 0.0};

    /* --- 0: scalar double FMA, single thread (2 flops per FMA) --- */
    double flops_scalar = 2.0 * (double)NACC * (double)iter;
    for (int r = 0; r < warmup; ++r) {
        checksum += kernel_scalar(iter, a, b);
    }
    for (int r = 0; r < repeat; ++r) {
        double t0 = now_sec();
        checksum += kernel_scalar(iter, a, b);
        double t1 = now_sec();
        samples[r] = (t1 - t0) * 1e3;
    }
    med_ms[0] = median_of(samples, repeat, scratch);
    std_pct[0] = rel_std_pct(samples, repeat);
    gflops[0] = (med_ms[0] > 0.0) ? flops_scalar / (med_ms[0] * 1e-3) / 1e9 : 0.0;

#if HAVE_AVX2_FMA
    /* --- 1: AVX2 4-wide double FMA, single thread (8 flops per FMA) --- */
    double flops_avx2 = 8.0 * (double)NACC * (double)iter;
    for (int r = 0; r < warmup; ++r) {
        checksum += kernel_avx2(iter, a, b);
    }
    for (int r = 0; r < repeat; ++r) {
        double t0 = now_sec();
        checksum += kernel_avx2(iter, a, b);
        double t1 = now_sec();
        samples[r] = (t1 - t0) * 1e3;
    }
    med_ms[1] = median_of(samples, repeat, scratch);
    std_pct[1] = rel_std_pct(samples, repeat);
    gflops[1] = (med_ms[1] > 0.0) ? flops_avx2 / (med_ms[1] * 1e-3) / 1e9 : 0.0;

    /* --- 2: AVX2 4-wide double FMA, OpenMP across `threads` threads --- */
    double total_avx2 = 0.0;
    for (int r = 0; r < warmup; ++r) {
#pragma omp parallel for reduction(+ : total_avx2) schedule(static, 1) num_threads(threads)
        for (int t = 0; t < threads; ++t) {
            total_avx2 += kernel_avx2(iter, a, b);
        }
    }
    for (int r = 0; r < repeat; ++r) {
        double t0 = now_sec();
#pragma omp parallel for reduction(+ : total_avx2) schedule(static, 1) num_threads(threads)
        for (int t = 0; t < threads; ++t) {
            total_avx2 += kernel_avx2(iter, a, b);
        }
        double t1 = now_sec();
        samples[r] = (t1 - t0) * 1e3;
    }
    checksum += total_avx2;
    med_ms[2] = median_of(samples, repeat, scratch);
    std_pct[2] = rel_std_pct(samples, repeat);
    double flops_mt = 8.0 * (double)NACC * (double)iter * (double)threads;
    gflops[2] = (med_ms[2] > 0.0) ? flops_mt / (med_ms[2] * 1e-3) / 1e9 : 0.0;
#else
    med_ms[1] = med_ms[2] = 0.0;
    gflops[1] = gflops[2] = 0.0;
    std_pct[1] = std_pct[2] = 0.0;
#endif

    g_sink = checksum;

    char sid[160];
    sanitize_id(id, sid, sizeof(sid));
#if HAVE_AVX2_FMA
    printf("{\"bench\":\"cpu_peak\",\"version\":\"" PEAK_VERSION "\",\"id\":\"%s\","
           "\"iter\":%lld,\"warmup\":%d,\"repeat\":%d,\"threads\":%d,"
           "\"scalar_st_ms\":%.6f,\"scalar_st_gflops\":%.3f,\"scalar_st_std_pct\":%.3f,"
           "\"avx2_st_ms\":%.6f,\"avx2_st_gflops\":%.3f,\"avx2_st_std_pct\":%.3f,"
           "\"avx2_mt_ms\":%.6f,\"avx2_mt_gflops\":%.3f,\"avx2_mt_std_pct\":%.3f,"
           "\"status\":\"ok\"}\n",
           sid, (long long)iter, warmup, repeat, threads,
           med_ms[0], gflops[0], std_pct[0],
           med_ms[1], gflops[1], std_pct[1],
           med_ms[2], gflops[2], std_pct[2]);
#else
    printf("{\"bench\":\"cpu_peak\",\"version\":\"" PEAK_VERSION "\",\"id\":\"%s\","
           "\"iter\":%lld,\"warmup\":%d,\"repeat\":%d,\"threads\":%d,"
           "\"scalar_st_ms\":%.6f,\"scalar_st_gflops\":%.3f,\"scalar_st_std_pct\":%.3f,"
           "\"avx2_st_ms\":0,\"avx2_st_gflops\":0,\"avx2_st_std_pct\":0,"
           "\"avx2_mt_ms\":0,\"avx2_mt_gflops\":0,\"avx2_mt_std_pct\":0,"
           "\"status\":\"no_avx2\"}\n",
           sid, (long long)iter, warmup, repeat, threads,
           med_ms[0], gflops[0], std_pct[0]);
#endif

    free(samples);
    free(scratch);
    return 0;
}
