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

    csr_free(&A);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
