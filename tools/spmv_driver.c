#include "csr.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DRIVER_VERSION "0.3.0"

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

/* L0..L3 operate on CSR; ELL/SELL/BCSR are the L4 alternative formats. */
typedef enum { K_L0 = 0, K_L1, K_L2, K_L3, K_ELL, K_SELL, K_BCSR } kernel_id;

static int parse_config(const char *s, kernel_id *out)
{
    if (!strcmp(s, "L0")) { *out = K_L0; return 0; }
    if (!strcmp(s, "L1")) { *out = K_L1; return 0; }
    if (!strcmp(s, "L2")) { *out = K_L2; return 0; }
    if (!strcmp(s, "L3")) { *out = K_L3; return 0; }
    if (!strcmp(s, "ELL")) { *out = K_ELL; return 0; }
    if (!strcmp(s, "SELL")) { *out = K_SELL; return 0; }
    if (!strcmp(s, "BCSR")) { *out = K_BCSR; return 0; }
    return -1;
}

static void run_kernel(kernel_id k, const csr_t *A, const ell_t *E, const sell_t *S,
                       const bcsr_t *B, const double *x, double *y, int threads)
{
    switch (k) {
    case K_L0: csr_spmv_l0(A, x, y); break;
    case K_L1: csr_spmv_l1(A, x, y); break;
    case K_L2: csr_spmv_l2(A, x, y); break;
    case K_L3: csr_spmv_l3(A, x, y, threads); break;
    case K_ELL: ell_spmv(E, x, y); break;
    case K_SELL: sell_spmv(S, x, y); break;
    case K_BCSR: bcsr_spmv(B, x, y); break;
    }
}

static void usage(void)
{
    fprintf(stderr,
            "spmv_driver " DRIVER_VERSION "\n"
            "usage: spmv_driver --mtx FILE [--config L0|L1|L2|L3|ELL|SELL|BCSR]\n"
            "                   [--threads N] [--warmup N] [--repeat N] [--batch N] [--id NAME]\n"
            "L4 formats (ELL, SELL-C chunk=%d, BCSR 4x4) are single-threaded and\n"
            "build their storage from the CSR matrix once; convert_ms reports the\n"
            "conversion time and fill_ratio_pct the padded-vs-original nnz ratio.\n",
            SELL_DEFAULT_CHUNK);
}

static void sanitize_id(const char *in, char *out, size_t outsz)
{
    size_t j = 0;
    for (size_t i = 0; in && in[i] && j + 1 < outsz; ++i) {
        unsigned char c = (unsigned char)in[i];
        if (c == '"' || c == '\\' || c < 0x20) {
            out[j++] = '_';
        } else {
            out[j++] = (char)c;
        }
    }
    out[j] = '\0';
}

static const char *base_name(const char *path)
{
    const char *b = path;
    for (const char *p = path; *p; ++p) {
        if (*p == '/' || *p == '\\') {
            b = p + 1;
        }
    }
    return b;
}

static void json_error(const char *id, const char *cfg, const char *msg)
{
    char sid[160];
    sanitize_id(id, sid, sizeof(sid));
    printf("{\"matrix_id\":\"%s\",\"config\":\"%s\",\"status\":\"error\",\"error\":\"%s\"}\n",
           sid, cfg, msg);
}

int main(int argc, char **argv)
{
    const char *mtx = NULL;
    const char *cfg = "L0";
    const char *id = NULL;
    int threads = 1, warmup = 5, repeat = 30, batch = 1;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--mtx") && i + 1 < argc) {
            mtx = argv[++i];
        } else if (!strcmp(argv[i], "--config") && i + 1 < argc) {
            cfg = argv[++i];
        } else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) {
            repeat = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--batch") && i + 1 < argc) {
            batch = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--id") && i + 1 < argc) {
            id = argv[++i];
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            usage();
            return 0;
        } else {
            fprintf(stderr, "spmv_driver: unknown or incomplete option '%s'\n", argv[i]);
            usage();
            return 2;
        }
    }
    if (!mtx) {
        usage();
        return 2;
    }
    if (warmup < 0 || repeat < 1 || batch < 1 || threads < 0) {
        fprintf(stderr, "spmv_driver: warmup>=0, repeat>=1, batch>=1, threads>=0 required\n");
        return 2;
    }

    kernel_id kid;
    if (parse_config(cfg, &kid) != 0) {
        json_error(id ? id : base_name(mtx), cfg,
                   "unknown config (expect L0/L1/L2/L3/ELL/SELL/BCSR)");
        return 2;
    }

    const char *mid = id ? id : base_name(mtx);
    const char *errmsg = NULL;

    csr_t A;
    char err[256] = {0};
    if (csr_from_mtx(&A, mtx, err, sizeof(err)) != 0) {
        json_error(mid, cfg, err);
        return 1;
    }
    int chk = csr_check(&A);
    if (chk != 0) {
        csr_free(&A);
        json_error(mid, cfg, "csr_check failed");
        return 1;
    }

    const int64_t n = A.n, m = A.m, nnz = A.nnz;
    double *x = (double *)malloc((size_t)(m ? m : 1) * sizeof(double));
    double *y = (double *)malloc((size_t)(n ? n : 1) * sizeof(double));
    double *yref = (double *)malloc((size_t)(n ? n : 1) * sizeof(double));
    double *samples = (double *)malloc((size_t)repeat * sizeof(double));
    double *sorted = (double *)malloc((size_t)repeat * sizeof(double));
    ell_t E;
    sell_t S;
    bcsr_t B;
    memset(&E, 0, sizeof(E));
    memset(&S, 0, sizeof(S));
    memset(&B, 0, sizeof(B));
    if (!x || !y || !yref || !samples || !sorted) {
        free(x); free(y); free(yref); free(samples); free(sorted);
        csr_free(&A);
        json_error(mid, cfg, "out of memory");
        return 1;
    }

    csr_fill_x(m, x);
    csr_spmv_l0(&A, x, yref);

    /*
     * Accounting for the JSON metrics:
     *   - CSR configs: bytes_moved = 12*nnz + 8*(n+1) + 8*m + 8*n (as before).
     *   - L4 formats: bytes_moved counts the padded storage actually streamed
     *     plus x and y, so padding shows up as extra traffic.
     *   - gflops always uses useful flops 2*nnz; fill_ratio_pct = stored/nnz*100.
     *   - convert_ms is the wall time of the one-off CSR -> format conversion
     *     (excluded from the timed kernel runs).
     */
    double convert_ms = 0.0;
    double fill_ratio = 100.0;
    double bytes_moved = (double)nnz * (8.0 + 4.0) + (double)(n + 1) * 8.0 +
                         (double)m * 8.0 + (double)n * 8.0;
    double stored = (double)nnz;

    if (kid == K_ELL) {
        double t0 = now_sec();
        int rc = csr_to_ell(&A, &E);
        convert_ms = (now_sec() - t0) * 1e3;
        if (rc != 0) {
            errmsg = (rc == -2) ? "ELL padded storage exceeds memory limit"
                                : "ELL conversion out of memory";
            goto cleanup;
        }
        stored = (double)E.stored;
        bytes_moved = 12.0 * stored + 8.0 * (double)m + 8.0 * (double)n;
    } else if (kid == K_SELL) {
        double t0 = now_sec();
        int rc = csr_to_sell(&A, SELL_DEFAULT_CHUNK, &S);
        convert_ms = (now_sec() - t0) * 1e3;
        if (rc != 0) {
            errmsg = (rc == -2) ? "SELL padded storage exceeds memory limit"
                                : "SELL conversion out of memory";
            goto cleanup;
        }
        stored = (double)S.stored;
        bytes_moved = 12.0 * stored + 8.0 * (double)(S.n_slices + 1) +
                      8.0 * (double)m + 8.0 * (double)n;
    } else if (kid == K_BCSR) {
        double t0 = now_sec();
        int rc = csr_to_bcsr(&A, 4, 4, &B);
        convert_ms = (now_sec() - t0) * 1e3;
        if (rc != 0) {
            errmsg = "BCSR conversion out of memory";
            goto cleanup;
        }
        stored = (double)B.nblocks * 16.0;
        bytes_moved = 8.0 * stored + 4.0 * (double)B.nblocks +
                      8.0 * (double)(B.nb_rows + 1) + 8.0 * (double)m + 8.0 * (double)n;
    }
    if (kid >= K_ELL) {
        fill_ratio = nnz > 0 ? 100.0 * stored / (double)nnz : 0.0;
    }

    for (int r = 0; r < warmup; ++r) {
        run_kernel(kid, &A, &E, &S, &B, x, y, threads);
    }
    for (int r = 0; r < repeat; ++r) {
        double t0 = now_sec();
        for (int b = 0; b < batch; ++b) {
            run_kernel(kid, &A, &E, &S, &B, x, y, threads);
        }
        double t1 = now_sec();
        samples[r] = (t1 - t0) * 1e3 / (double)batch; /* milliseconds per call */
    }

    memcpy(sorted, samples, (size_t)repeat * sizeof(double));
    qsort(sorted, (size_t)repeat, sizeof(double), cmp_double);

    double median = (repeat % 2) ? sorted[repeat / 2]
                                 : 0.5 * (sorted[repeat / 2 - 1] + sorted[repeat / 2]);
    int p95_idx = (int)ceil(0.95 * (double)repeat) - 1;
    if (p95_idx < 0) { p95_idx = 0; }
    if (p95_idx >= repeat) { p95_idx = repeat - 1; }
    double p95 = sorted[p95_idx];

    double mean = 0.0;
    for (int r = 0; r < repeat; ++r) {
        mean += samples[r];
    }
    mean /= (double)repeat;
    double var = 0.0;
    for (int r = 0; r < repeat; ++r) {
        double d = samples[r] - mean;
        var += d * d;
    }
    var = (repeat > 1) ? var / (double)(repeat - 1) : 0.0;
    double std_rel_pct = (mean > 0.0) ? 100.0 * sqrt(var) / mean : 0.0;

    double max_rel_err = csr_rel_err(y, yref, n);
    double sec = median * 1e-3;
    double gflops = (sec > 0.0) ? (2.0 * (double)nnz) / sec / 1e9 : 0.0;
    double bw_gbs = (sec > 0.0) ? bytes_moved / sec / 1e9 : 0.0;

    char sid[160];
    sanitize_id(mid, sid, sizeof(sid));
    printf("{\"matrix_id\":\"%s\",\"config\":\"%s\",\"threads\":%d,"
           "\"n\":%lld,\"m\":%lld,\"nnz\":%lld,"
           "\"warmup\":%d,\"repeat\":%d,\"batch\":%d,"
           "\"bytes_moved\":%.0f,\"median_ms\":%.6f,\"p95_ms\":%.6f,"
           "\"std_rel_pct\":%.3f,\"gflops\":%.4f,\"bw_gbs\":%.3f,"
           "\"max_rel_err\":%.3e,\"convert_ms\":%.3f,\"fill_ratio_pct\":%.1f,"
           "\"status\":\"ok\"}\n",
           sid, cfg, kid == K_L3 ? (threads > 0 ? threads : csr_omp_max_threads()) : 1,
           (long long)n, (long long)m, (long long)nnz,
           warmup, repeat, batch,
           bytes_moved, median, p95,
           std_rel_pct, gflops, bw_gbs,
           max_rel_err, convert_ms, fill_ratio);

cleanup:
    ell_free(&E);
    sell_free(&S);
    bcsr_free(&B);
    free(x); free(y); free(yref); free(samples); free(sorted);
    csr_free(&A);
    if (errmsg) {
        json_error(mid, cfg, errmsg);
        return 1;
    }
    return 0;
}
