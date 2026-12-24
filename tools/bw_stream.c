/*
 * bw_stream.c - STREAM-style sustainable memory bandwidth benchmark
 * for the SpMV/CSR course project (Roofline bandwidth ceiling).
 *
 * Measures four kernels (Copy, Scale, Add, Triad) on three double arrays
 * sized well beyond the last-level cache. Prints one JSON object per run.
 *
 * Build: mingw32-make stream  (or: gcc -O3 -march=native -funroll-loops ...)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define STREAM_VERSION "1.0.0"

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

typedef enum { K_COPY = 0, K_SCALE, K_ADD, K_TRIAD } kind_id;
static const char *kind_names[4] = {"Copy", "Scale", "Add", "Triad"};

static void run_kernel(kind_id k, int64_t n, double *restrict a,
                       double *restrict b, double *restrict c, double scalar)
{
    switch (k) {
    case K_COPY:
        for (int64_t i = 0; i < n; ++i) {
            c[i] = a[i];
        }
        break;
    case K_SCALE:
        for (int64_t i = 0; i < n; ++i) {
            b[i] = scalar * c[i];
        }
        break;
    case K_ADD:
        for (int64_t i = 0; i < n; ++i) {
            c[i] = a[i] + b[i];
        }
        break;
    case K_TRIAD:
        for (int64_t i = 0; i < n; ++i) {
            a[i] = b[i] + scalar * c[i];
        }
        break;
    }
}

static double median_of(const double *samples, int repeat, double *scratch)
{
    memcpy(scratch, samples, (size_t)repeat * sizeof(double));
    qsort(scratch, (size_t)repeat, sizeof(double), cmp_double);
    return (repeat % 2) ? scratch[repeat / 2]
                        : 0.5 * (scratch[repeat / 2 - 1] + scratch[repeat / 2]);
}

static double rel_std_pct(const double *samples, int repeat, double mean)
{
    if (repeat <= 1 || mean <= 0.0) {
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

static void usage(void)
{
    fprintf(stderr,
            "bw_stream " STREAM_VERSION "\n"
            "usage: bw_stream [--n N] [--warmup W] [--repeat R] [--id NAME]\n"
            "                 [--self-test]\n"
            "  N        doubles per array (default 16000000 -> 3 x 128 MiB)\n"
            "  W, R     warmup passes (default 3) and timed passes (default 20)\n"
            "  --self-test  verify kernel results on a small array and exit\n");
}

static int self_test(void)
{
    enum { N = 8 };
    double a[N], b[N], c[N];
    for (int i = 0; i < N; ++i) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 0.0;
    }
    const double scalar = 3.0;
    run_kernel(K_COPY, N, a, b, c, scalar);   /* c = 1 */
    int ok = 1;
    for (int i = 0; i < N; ++i) ok &= (fabs(c[i] - 1.0) <= 1e-12);
    run_kernel(K_SCALE, N, a, b, c, scalar);  /* b = 3 */
    for (int i = 0; i < N; ++i) ok &= (fabs(b[i] - 3.0) <= 1e-12);
    run_kernel(K_ADD, N, a, b, c, scalar);    /* c = 4 */
    for (int i = 0; i < N; ++i) ok &= (fabs(c[i] - 4.0) <= 1e-12);
    run_kernel(K_TRIAD, N, a, b, c, scalar);  /* a = 15 */
    for (int i = 0; i < N; ++i) ok &= (fabs(a[i] - 15.0) <= 1e-12);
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
    int64_t n = 16000000;
    int warmup = 3, repeat = 20;
    const char *id = "stream_default";

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--n") && i + 1 < argc) {
            n = (int64_t)atoll(argv[++i]);
        } else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) {
            repeat = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--id") && i + 1 < argc) {
            id = argv[++i];
        } else if (!strcmp(argv[i], "--self-test")) {
            return self_test();
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            usage();
            return 0;
        } else {
            fprintf(stderr, "bw_stream: unknown or incomplete option '%s'\n",
                    argv[i]);
            usage();
            return 2;
        }
    }
    if (n < 1 || warmup < 0 || repeat < 1) {
        fprintf(stderr, "bw_stream: n>=1, warmup>=0, repeat>=1 required\n");
        return 2;
    }

    const double scalar = 3.0;
    const size_t bytes = (size_t)n * sizeof(double);
    double *a = (double *)malloc(bytes);
    double *b = (double *)malloc(bytes);
    double *c = (double *)malloc(bytes);
    double *samples = (double *)malloc((size_t)repeat * sizeof(double));
    double *scratch = (double *)malloc((size_t)repeat * sizeof(double));
    if (!a || !b || !c || !samples || !scratch) {
        free(a); free(b); free(c); free(samples); free(scratch);
        char sid[160];
        sanitize_id(id, sid, sizeof(sid));
        printf("{\"bench\":\"stream\",\"version\":\"" STREAM_VERSION
               "\",\"id\":\"%s\",\"status\":\"error\",\"error\":\"out of memory\"}\n",
               sid);
        return 1;
    }
    for (int64_t i = 0; i < n; ++i) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 0.0;
    }

    double med_ms[4] = {0}, gbs[4] = {0}, std_pct[4] = {0};
    for (int k = 0; k < 4; ++k) {
        /* Copy/Scale stream 2 arrays (16 B/elem), Add/Triad 3 arrays (24 B/elem). */
        const double bytes_per_pass =
            (k == K_COPY || k == K_SCALE) ? 16.0 * (double)n : 24.0 * (double)n;
        for (int r = 0; r < warmup; ++r) {
            run_kernel((kind_id)k, n, a, b, c, scalar);
        }
        for (int r = 0; r < repeat; ++r) {
            double t0 = now_sec();
            run_kernel((kind_id)k, n, a, b, c, scalar);
            double t1 = now_sec();
            samples[r] = (t1 - t0) * 1e3; /* milliseconds */
        }
        med_ms[k] = median_of(samples, repeat, scratch);
        double mean_ms = 0.0;
        for (int r = 0; r < repeat; ++r) {
            mean_ms += samples[r];
        }
        mean_ms /= (double)repeat;
        std_pct[k] = rel_std_pct(samples, repeat, mean_ms);
        double sec = med_ms[k] * 1e-3;
        gbs[k] = (sec > 0.0) ? bytes_per_pass / sec / 1e9 : 0.0;
    }

    int best = 0;
    for (int k = 1; k < 4; ++k) {
        if (gbs[k] > gbs[best]) {
            best = k;
        }
    }

    /* Consume the arrays so the compiler cannot elide the kernels. */
    double checksum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        checksum += a[i] + b[i] + c[i];
    }
    g_sink = checksum;

    char sid[160];
    sanitize_id(id, sid, sizeof(sid));
    printf("{\"bench\":\"stream\",\"version\":\"" STREAM_VERSION "\",\"id\":\"%s\","
           "\"n\":%lld,\"warmup\":%d,\"repeat\":%d,\"scalar\":%.1f,"
           "\"copy_ms\":%.6f,\"copy_gbs\":%.3f,\"copy_std_pct\":%.3f,"
           "\"scale_ms\":%.6f,\"scale_gbs\":%.3f,\"scale_std_pct\":%.3f,"
           "\"add_ms\":%.6f,\"add_gbs\":%.3f,\"add_std_pct\":%.3f,"
           "\"triad_ms\":%.6f,\"triad_gbs\":%.3f,\"triad_std_pct\":%.3f,"
           "\"best_kernel\":\"%s\",\"best_gbs\":%.3f,\"status\":\"ok\"}\n",
           sid, (long long)n, warmup, repeat, scalar,
           med_ms[K_COPY], gbs[K_COPY], std_pct[K_COPY],
           med_ms[K_SCALE], gbs[K_SCALE], std_pct[K_SCALE],
           med_ms[K_ADD], gbs[K_ADD], std_pct[K_ADD],
           med_ms[K_TRIAD], gbs[K_TRIAD], std_pct[K_TRIAD],
           kind_names[best], gbs[best]);

    free(a); free(b); free(c); free(samples); free(scratch);
    return 0;
}
