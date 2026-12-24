#include "csr.h"

/*
 * L2: AVX2 + FMA kernel using hardware gather for x[colidx[k]].
 * Compiled with -O3 -march=native -mavx2 -mfma. If AVX2 is not enabled at
 * compile time this file simply forwards to the L1 kernel.
 */
#if defined(__AVX2__)
#include <immintrin.h>
#endif

void csr_spmv_l2(const csr_t *restrict A, const double *restrict x, double *restrict y)
{
#if defined(__AVX2__)
    const int64_t n = A->n;
    const int64_t *restrict rowptr = A->rowptr;
    const int32_t *restrict colidx = A->colidx;
    const double *restrict val = A->val;

    for (int64_t i = 0; i < n; ++i) {
        const int64_t s = rowptr[i];
        const int64_t e = rowptr[i + 1];
        __m256d a0 = _mm256_setzero_pd();
        __m256d a1 = _mm256_setzero_pd();
        int64_t k = s;
        for (; k + 7 < e; k += 8) {
            __m256d v0 = _mm256_loadu_pd(val + k);
            __m256d v1 = _mm256_loadu_pd(val + k + 4);
            __m128i i0 = _mm_loadu_si128((const __m128i *)(colidx + k));
            __m128i i1 = _mm_loadu_si128((const __m128i *)(colidx + k + 4));
            __m256d x0 = _mm256_i32gather_pd(x, i0, 8);
            __m256d x1 = _mm256_i32gather_pd(x, i1, 8);
            a0 = _mm256_fmadd_pd(v0, x0, a0);
            a1 = _mm256_fmadd_pd(v1, x1, a1);
        }
        for (; k + 3 < e; k += 4) {
            __m256d v0 = _mm256_loadu_pd(val + k);
            __m128i i0 = _mm_loadu_si128((const __m128i *)(colidx + k));
            __m256d x0 = _mm256_i32gather_pd(x, i0, 8);
            a0 = _mm256_fmadd_pd(v0, x0, a0);
        }
        __m256d a = _mm256_add_pd(a0, a1);
        double tmp[4];
        _mm256_storeu_pd(tmp, a);
        double sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        for (; k < e; ++k) {
            sum += val[k] * x[colidx[k]];
        }
        y[i] = sum;
    }
#else
    csr_spmv_l1(A, x, y);
#endif
}
