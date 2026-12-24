#include "csr.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Hand-computed golden test for every kernel.
 *
 *   A = [ 1 0 2 0 ]        x = (1, 2, 1, 1)
 *       [ 0 3 0 0 ]
 *       [ 4 0 5 0 ]
 *       [ 0 0 0 6 ]
 *
 *   y = (3, 6, 9, 6)
 */
static int build_matrix(csr_t *A)
{
    if (csr_alloc(A, 4, 4, 6) != 0) {
        return -1;
    }
    const int64_t rp[5] = {0, 2, 3, 5, 6};
    const int32_t ci[6] = {0, 2, 1, 0, 2, 3};
    const double vv[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    memcpy(A->rowptr, rp, sizeof(rp));
    memcpy(A->colidx, ci, sizeof(ci));
    memcpy(A->val, vv, sizeof(vv));
    return csr_check(A);
}

typedef void (*kernel_fn)(const csr_t *, const double *, double *);

static int check_one(const char *name, kernel_fn fn, const csr_t *A,
                     const double *x, const double *golden)
{
    double y[4] = {0};
    fn(A, x, y);
    double e = csr_rel_err(y, golden, A->n);
    int ok = e <= 1e-12;
    printf("%-4s y = (%.1f, %.1f, %.1f, %.1f)  rel_err = %.3e  %s\n",
           name, y[0], y[1], y[2], y[3], e, ok ? "ok" : "FAIL");
    return ok;
}

static int check_threads(const csr_t *A, const double *x, const double *golden, int threads)
{
    double y[4] = {0};
    csr_spmv_l3(A, x, y, threads);
    double e = csr_rel_err(y, golden, A->n);
    int ok = e <= 1e-12;
    printf("L3/%d y = (%.1f, %.1f, %.1f, %.1f)  rel_err = %.3e  %s\n",
           threads, y[0], y[1], y[2], y[3], e, ok ? "ok" : "FAIL");
    return ok;
}

/*
 * Structured 70 x 50 test matrix that exercises the L4 edge cases:
 *   - empty rows, short rows (3 nnz) and long rows (20 nnz) in one matrix
 *   - 70 rows => 3 SELL-C slices (last slice only 6 rows)
 *   - 70 x 50 => BCSR has a partial block row and a partial block column
 */
static int build_structured(csr_t *A)
{
    const int64_t n = 70, m = 50;
    int64_t nnz = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t len = (i % 17 == 0) ? 20 : ((i % 5 == 0) ? 0 : 3);
        nnz += len;
    }
    if (csr_alloc(A, n, m, nnz) != 0) {
        return -1;
    }
    A->rowptr[0] = 0;
    int64_t k = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t len = (i % 17 == 0) ? 20 : ((i % 5 == 0) ? 0 : 3);
        for (int64_t j = 0; j < len; ++j) {
            A->colidx[k] = (int32_t)((i * 3 + j * 11 + 2) % m);
            A->val[k] = 0.25 + 0.5 * (double)((i * 7 + j * 3) % 13);
            ++k;
        }
        A->rowptr[i + 1] = k;
    }
    return csr_check(A);
}

/* Convert to ELL / SELL-C / BCSR, run their kernels and compare with L0. */
static int check_formats(const csr_t *A, const char *tag)
{
    const int64_t n = A->n, m = A->m;
    double *x = (double *)malloc((size_t)m * sizeof(double));
    double *yref = (double *)malloc((size_t)n * sizeof(double));
    double *y = (double *)malloc((size_t)n * sizeof(double));
    if (!x || !yref || !y) {
        free(x); free(yref); free(y);
        printf("formats/%s: out of memory FAIL\n", tag);
        return 0;
    }
    csr_fill_x(m, x);
    csr_spmv_l0(A, x, yref);

    int ok = 1;

    ell_t E;
    int rc = csr_to_ell(A, &E);
    if (rc != 0) {
        printf("ELL /%-5s conversion failed rc=%d  FAIL\n", tag, rc);
        ok = 0;
    } else {
        ell_spmv(&E, x, y);
        double e = csr_rel_err(y, yref, n);
        int good = e <= 1e-12;
        printf("ELL /%-5s stored=%-7lld fill=%7.1f%%  rel_err=%.3e  %s\n",
               tag, (long long)E.stored,
               A->nnz ? 100.0 * (double)E.stored / (double)A->nnz : 0.0,
               e, good ? "ok" : "FAIL");
        ok &= good;
        ell_free(&E);
    }

    sell_t S;
    rc = csr_to_sell(A, SELL_DEFAULT_CHUNK, &S);
    if (rc != 0) {
        printf("SELL/%-5s conversion failed rc=%d  FAIL\n", tag, rc);
        ok = 0;
    } else {
        sell_spmv(&S, x, y);
        double e = csr_rel_err(y, yref, n);
        int good = e <= 1e-12;
        printf("SELL/%-5s stored=%-7lld fill=%7.1f%%  rel_err=%.3e  %s\n",
               tag, (long long)S.stored,
               A->nnz ? 100.0 * (double)S.stored / (double)A->nnz : 0.0,
               e, good ? "ok" : "FAIL");
        ok &= good;
        sell_free(&S);
    }

    bcsr_t B;
    rc = csr_to_bcsr(A, 4, 4, &B);
    if (rc != 0) {
        printf("BCSR/%-5s conversion failed rc=%d  FAIL\n", tag, rc);
        ok = 0;
    } else {
        bcsr_spmv(&B, x, y);
        double e = csr_rel_err(y, yref, n);
        int good = e <= 1e-12;
        const int64_t stored = B.nblocks * 16;
        printf("BCSR/%-5s stored=%-7lld fill=%7.1f%%  rel_err=%.3e  %s\n",
               tag, (long long)stored,
               A->nnz ? 100.0 * (double)stored / (double)A->nnz : 0.0,
               e, good ? "ok" : "FAIL");
        ok &= good;
        bcsr_free(&B);
    }

    free(x); free(yref); free(y);
    return ok;
}

int main(void)
{
    csr_t A;
    if (build_matrix(&A) != 0) {
        fprintf(stderr, "matrix setup failed\n");
        return 1;
    }
    const double x[4] = {1.0, 2.0, 1.0, 1.0};
    const double golden[4] = {3.0, 6.0, 9.0, 6.0};

    int ok = 1;
    ok &= check_one("L0", csr_spmv_l0, &A, x, golden);
    ok &= check_one("L1", csr_spmv_l1, &A, x, golden);
    ok &= check_one("L2", csr_spmv_l2, &A, x, golden);
    ok &= check_threads(&A, x, golden, 1);
    ok &= check_threads(&A, x, golden, 4);
    ok &= check_threads(&A, x, golden, 0);
    ok &= check_formats(&A, "4x4");

    csr_free(&A);

    csr_t S;
    if (build_structured(&S) != 0) {
        fprintf(stderr, "structured matrix setup failed\n");
        return 1;
    }
    ok &= check_formats(&S, "70x50");
    csr_free(&S);

    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
