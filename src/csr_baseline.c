#include "csr.h"

/*
 * L0 baseline: textbook scalar CSR SpMV, compiled with -O2 only.
 * This is the fixed reference for every speedup number in the report.
 */
void csr_spmv_l0(const csr_t *A, const double *x, double *y)
{
    const int64_t n = A->n;
    const int64_t *rowptr = A->rowptr;
    const int32_t *colidx = A->colidx;
    const double *val = A->val;

    for (int64_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int64_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
            sum += val[k] * x[colidx[k]];
        }
        y[i] = sum;
    }
}
