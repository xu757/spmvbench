#include "csr.h"

#include <omp.h>

/*
 * L3: OpenMP parallel SpMV. Rows are split across threads so that every
 * thread owns roughly the same number of nonzeros (balanced by the nnz
 * prefix sum, not by row count). Uses the L1 scalar row kernel.
 */

static void spmv_rows(const csr_t *restrict A, const double *restrict x, double *restrict y,
                      int64_t r0, int64_t r1)
{
    const int64_t *restrict rowptr = A->rowptr;
    const int32_t *restrict colidx = A->colidx;
    const double *restrict val = A->val;

    for (int64_t i = r0; i < r1; ++i) {
        const int64_t s = rowptr[i];
        const int64_t e = rowptr[i + 1];
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int64_t k = s;
        for (; k + 3 < e; k += 4) {
            s0 += val[k] * x[colidx[k]];
            s1 += val[k + 1] * x[colidx[k + 1]];
            s2 += val[k + 2] * x[colidx[k + 2]];
            s3 += val[k + 3] * x[colidx[k + 3]];
        }
        double sum = (s0 + s1) + (s2 + s3);
        for (; k < e; ++k) {
            sum += val[k] * x[colidx[k]];
        }
        y[i] = sum;
    }
}

/* Smallest row r in [0, n] with rowptr[r] >= target. */
static int64_t row_for_nnz(const int64_t *rowptr, int64_t n, int64_t target)
{
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (rowptr[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

void csr_spmv_l3(const csr_t *restrict A, const double *restrict x, double *restrict y, int threads)
{
    int nt = threads > 0 ? threads : omp_get_max_threads();
    if (nt <= 1 || A->n <= 1 || A->nnz == 0) {
        spmv_rows(A, x, y, 0, A->n);
        return;
    }

#pragma omp parallel num_threads(nt)
    {
        const int tid = omp_get_thread_num();
        const int nth = omp_get_num_threads();
        const int64_t t0 = (A->nnz * (int64_t)tid) / (int64_t)nth;
        const int64_t t1 = (A->nnz * (int64_t)(tid + 1)) / (int64_t)nth;
        const int64_t r0 = row_for_nnz(A->rowptr, A->n, t0);
        const int64_t r1 = (tid == nth - 1) ? A->n : row_for_nnz(A->rowptr, A->n, t1);
        if (r0 < r1) {
            spmv_rows(A, x, y, r0, r1);
        }
    }
}

int csr_omp_max_threads(void)
{
    return omp_get_max_threads();
}
