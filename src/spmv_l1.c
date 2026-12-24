#include "csr.h"

/*
 * L1: scalar kernel, compiled with -O3 -march=native -funroll-loops.
 * Differences from L0:
 *   - restrict-qualified pointers (no aliasing between y, x and A arrays)
 *   - four independent accumulators break the floating-point add chain
 *   - 4-way unrolled main loop for rows with >= 4 nonzeros
 */
void csr_spmv_l1(const csr_t *restrict A, const double *restrict x, double *restrict y)
{
    const int64_t n = A->n;
    const int64_t *restrict rowptr = A->rowptr;
    const int32_t *restrict colidx = A->colidx;
    const double *restrict val = A->val;

    for (int64_t i = 0; i < n; ++i) {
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
